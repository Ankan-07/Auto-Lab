from datetime import datetime, timedelta, timezone
from unittest.mock import Mock

import pandas as pd
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.api.routes import deployment
from app.core.database import Base
from app.models.dataset import Dataset
from app.models.deployed_model import DeployedModel, PredictionLog
from app.models.job import Job
from app.models.user import User
from app.workers import drift
from ml.drift import build_training_distribution


def test_daily_check_publishes_drift_and_distinguishes_missing_data(tmp_path, monkeypatch):
    data = pd.DataFrame({"age": range(100), "constant": [5] * 100, "category": ["01"] * 100})
    baseline = build_training_distribution(data, list(data.columns))
    assert set(baseline) == {"age", "constant"}
    checked_at = datetime.now(timezone.utc)
    engine = create_engine(f"sqlite:///{tmp_path / 'drift.db'}")
    Base.metadata.create_all(engine)
    monkeypatch.setattr(drift, "SessionLocal", lambda: Session(engine))
    monkeypatch.setattr(drift, "ensure_dataset_on_disk", Mock(side_effect=FileNotFoundError))

    with Session(engine) as db:
        user = User(email="drift@example.com", hashed_password="unused")
        dataset = Dataset(user=user, name="Training", file_path="missing.csv", file_size=10, target_column="target")
        job = Job(user=user, dataset=dataset, result={"training_distribution": baseline})
        legacy_job = Job(user=user, dataset=dataset, result={})

        def deploy(name, training_job=job, active=True):
            model = DeployedModel(
                user=user, dataset=dataset, job=training_job, name=name, model_name="Dummy",
                problem_type="classification", features=["age", "constant"], target_column="target",
                model_path="unused.pkl", is_active=active,
            )
            db.add(model)
            return model

        shifted = deploy("Shifted")
        stable = deploy("Stable")
        sparse = deploy("Sparse")
        unavailable = deploy("Missing baseline", legacy_job)
        inactive = deploy("Inactive", active=False)

        def log(model, age, value=5, source="api", days_ago=0):
            db.add(PredictionLog(
                deployed_model=model, source=source,
                inputs={"age": age, "constant": value, "category": "01"},
                created_at=checked_at - timedelta(days=days_ago),
            ))

        for age in range(100):
            log(stable, age)
            log(shifted, 99, value=8)
            log(stable, 99, value=8, source="ui")
            log(stable, 99, value=8, days_ago=8)
            log(stable, 99, value=8, days_ago=-1)
        for _ in range(30):
            log(sparse, None, value=None)
        for age in range(29):
            log(sparse, age, value=None)
        db.commit()

        results = drift.check_drift_for_all_models()
        assert inactive.id not in {result["model_id"] for result in results}
        db.expire_all()
        assert shifted.drift_detected is True
        assert shifted.drift_report["drifted_features"] == ["age", "constant"]
        assert stable.drift_detected is False
        assert stable.drift_report["psi"] == {"age": 0, "constant": 0}
        assert stable.drift_report["samples_checked"] == 100
        assert sparse.drift_report["status"] == "insufficient_samples"
        assert sparse.drift_report["feature_samples"] == {"age": 29, "constant": 0}
        assert unavailable.drift_report["status"] == "baseline_unavailable"
        assert all(model.drift_last_checked for model in [shifted, stable, sparse, unavailable])

        app = FastAPI()
        app.include_router(deployment.router)

        def get_test_db():
            with Session(engine) as session:
                yield session

        app.dependency_overrides[deployment.get_db] = get_test_db
        user_id = user.id
        app.dependency_overrides[deployment.get_current_user] = lambda: User(id=user_id)
        with TestClient(app) as client:
            response = client.get("/deploy/models")
        assert response.status_code == 200
        models = {model["name"]: model for model in response.json()}
        assert models["Shifted"]["drift_detected"] is True
        assert models["Sparse"]["drift_report"]["status"] == "insufficient_samples"
    engine.dispose()


def test_legacy_baseline_is_saved_from_original_upload_and_reused(tmp_path, monkeypatch):
    path = tmp_path / "legacy.tsv"
    path.write_text("income\tignored\ttarget\n10\t1\t0\n20\t2\t1\n")
    restore = Mock(return_value=str(path))
    monkeypatch.setattr(drift, "ensure_dataset_on_disk", restore)
    dataset = Dataset(file_path="legacy.tsv", target_column="target")
    job = Job(dataset=dataset, result={"cleaning_report": {"raw_feature_columns": ["income"]}})
    model = DeployedModel(job=job)

    original = drift._training_distribution(model)
    assert set(original) == {"income"}
    assert job.result["training_distribution"] == original
    path.unlink()
    assert drift._training_distribution(model) == original
    assert restore.call_count == 1
