import pickle
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import numpy as np
import pytest
from alembic import command
from alembic.config import Config
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import StandardScaler
from sqlalchemy import create_engine, inspect, select
from sqlalchemy.orm import Session

from app.api.routes import datasets, deployment
from app.core import database
from app.models.dataset import ARCHIVED_DATASET_STATUS, Dataset
from app.models.deployed_model import APIKey, DeployedModel, PredictionLog
from app.models.job import Job
from app.models.user import User
from app.schemas.deployment import DeployRequest, PredictRequest
from app.services import storage
from app.workers import tasks
from ml.agents import _summarize_shap


@pytest.fixture
def engine(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'autolab.db'}")
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture
def training_job(engine, tmp_path, monkeypatch):
    database.Base.metadata.create_all(engine)
    monkeypatch.setattr(tasks, "SessionLocal", lambda: Session(engine))

    dataset_path = tmp_path / "training.csv"
    dataset_path.write_text("age,target\n20,0\n30,1\n")
    with Session(engine) as db:
        user = User(email="test@example.com", hashed_password="unused")
        dataset = Dataset(user=user, name="training", file_path=str(dataset_path), file_size=20)
        job = Job(user=user, dataset=dataset)
        db.add(job)
        db.commit()

        package_path = tmp_path / "training.pkl"
        features = pd.DataFrame({"age": [20, 30]})
        scaler = StandardScaler().fit(features)
        model = DummyClassifier(strategy="constant", constant=1)
        model.fit(scaler.transform(features), [0, 1])
        package_path.write_bytes(pickle.dumps({
            "model": model,
            "scaler": scaler,
            "features": ["age"],
            "target": "target",
            "model_name": "Dummy",
            "problem_type": "classification",
        }))
        monkeypatch.setattr(tasks, "run_agentic_pipeline", lambda **kwargs: {
            "model_path": str(package_path), "features": ["age"], "best_model": "Dummy",
        })
        yield db, user, job.id, package_path


def test_s3_artifact_survives_local_eviction_and_both_routes_log_predictions(
    training_job, tmp_path, monkeypatch,
):
    db, user, job_id, package_path = training_job
    monkeypatch.setattr(storage.settings, "MODEL_S3_BUCKET", "test-models")
    monkeypatch.setattr(storage, "MODELS_DIR", str(tmp_path / "cache"))
    objects = {}
    client = Mock()
    client.upload_file.side_effect = lambda filename, bucket, key: objects.update({
        (bucket, key): Path(filename).read_bytes(),
    })
    client.download_file.side_effect = lambda bucket, key, filename: Path(filename).write_bytes(
        objects[bucket, key]
    )
    monkeypatch.setattr(storage, "_model_s3_client", lambda: client)
    monkeypatch.setattr(deployment, "_check_rate_limit", Mock())
    monkeypatch.setattr(deployment, "_compute_shap", Mock(return_value=[]))
    monkeypatch.setattr(deployment, "_generate_plain_english", Mock(return_value="Prediction"))

    tasks._run_training(job_id)
    db.expire_all()
    job = db.get(Job, job_id)
    assert job.status == "completed"
    assert job.model_blob is None
    key = job.result["model_path"]
    assert storage.is_model_object_key(key)
    assert objects["test-models", key] == package_path.read_bytes()
    package_path.unlink()

    response = deployment.deploy_model(DeployRequest(job_id=job_id, name="Test"), db, user)
    deployed = db.get(DeployedModel, response["deployed_model_id"])
    assert deployed.model_path == key
    assert deployed.model_blob is None
    datasets.delete_dataset(job.dataset_id, db, user)
    assert job.dataset.status == ARCHIVED_DATASET_STATUS
    assert datasets.get_datasets(db, user) == []
    cache_path = Path(storage.MODELS_DIR) / key
    cache_path.unlink()

    request = PredictRequest(data={"age": 35})
    assert deployment.predict(deployed.id, request, db, user).prediction == 1
    assert deployment.public_predict(request, response["api_key"], db)["prediction"] == 1
    assert client.upload_file.call_count == 1
    assert client.download_file.call_count == 2

    api_key = db.scalars(select(APIKey).where(APIKey.deployed_model_id == deployed.id)).one()
    logs = db.scalars(select(PredictionLog).order_by(PredictionLog.id)).all()
    assert [(log.source, log.api_key_id) for log in logs] == [("ui", None), ("api", api_key.id)]
    for log in logs:
        assert log.deployed_model_id == deployed.id and log.user_id == user.id
        assert log.inputs == {"age": 35}
        assert log.prediction == {"value": 1}
        assert log.probability == 1.0 and log.latency_ms >= 0
        assert log.created_at is not None
    assert deployed.call_count == 2 and api_key.call_count == 1


def test_archived_dataset_stays_archived_when_training_completes(training_job, monkeypatch):
    db, user, job_id, _ = training_job
    job = db.get(Job, job_id)
    datasets.delete_dataset(job.dataset_id, db, user)
    monkeypatch.setattr(storage.settings, "MODEL_S3_BUCKET", "")
    monkeypatch.setattr(tasks, "upload_legacy_model_artifact", Mock(return_value=None))

    tasks._run_training(job_id)
    db.expire_all()
    job = db.get(Job, job_id)
    assert job.status == "completed"
    assert job.dataset.status == ARCHIVED_DATASET_STATUS
    assert datasets.get_datasets(db, user) == []


def test_training_upload_failure_does_not_complete_job(training_job, monkeypatch):
    db, _, job_id, _ = training_job
    monkeypatch.setattr(storage.settings, "MODEL_S3_BUCKET", "test-models")
    monkeypatch.setattr(tasks, "upload_model_artifact", Mock(side_effect=OSError("upload failed")))

    tasks._run_training(job_id)
    db.expire_all()
    job = db.get(Job, job_id)
    assert job.status == "failed"
    assert job.result is None and job.model_blob is None


def test_training_shap_summary_accepts_current_and_legacy_classifier_outputs():
    positive_class = np.array([[0.4, -0.1], [-0.2, 0.1]])
    legacy_values = [-positive_class, positive_class]
    current_values = np.stack(legacy_values, axis=-1)
    expected = [
        {"feature": "age", "mean_shap": 0.3, "sample_values": [0.4, -0.2]},
        {"feature": "tenure", "mean_shap": 0.1, "sample_values": [-0.1, 0.1]},
    ]
    assert _summarize_shap(legacy_values, ["age", "tenure"], "classification") == expected
    assert _summarize_shap(current_values, ["age", "tenure"], "classification") == expected
    assert _summarize_shap(positive_class, ["age", "tenure"], "regression") == expected


@pytest.mark.parametrize("already_created", [False, True])
def test_prediction_log_migration_upgrades_existing_database(engine, monkeypatch, already_created):
    tables = database.Base.metadata.sorted_tables
    if not already_created:
        tables = [table for table in tables if table.name != "prediction_logs"]
    database.Base.metadata.create_all(engine, tables=tables)
    monkeypatch.setattr(database, "engine", engine)
    config = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))

    if not already_created:
        command.upgrade(config, "head")

    with Session(engine) as db:
        user = User(email="migration@example.com", hashed_password="unused")
        dataset = Dataset(user=user, name="training", file_path="training.csv", file_size=20)
        model = DeployedModel(
            user=user, dataset=dataset, job=Job(user=user, dataset=dataset),
            name="Migration test", model_name="Dummy", problem_type="classification",
            features=["age"], target_column="target", model_path="training.pkl",
        )
        db.add(PredictionLog(deployed_model=model, user=user, inputs={"age": 35}))
        db.commit()

    for revision in ("head", "base", "head"):
        if revision == "head":
            command.upgrade(config, revision)
        else:
            command.downgrade(config, revision)
        columns = {column["name"] for column in inspect(engine).get_columns("prediction_logs")}
        assert columns == {column.name for column in PredictionLog.__table__.columns}
        indexes = {index["name"] for index in inspect(engine).get_indexes("prediction_logs")}
        assert indexes == {index.name for index in PredictionLog.__table__.indexes}
        with Session(engine) as db:
            assert db.scalars(select(PredictionLog)).one().inputs == {"age": 35}
