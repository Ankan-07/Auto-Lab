import asyncio
import os
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi import HTTPException, UploadFile
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.api.routes.datasets import (
    delete_dataset, get_dashboard_stats, get_dataset, get_datasets, retrain_dataset, upload_dataset,
)
from app.core.database import Base
from app.models.dataset import ARCHIVED_DATASET_STATUS, Dataset
from app.models.job import Job
from app.models.user import User
from app.services import storage
from app.services.storage import (
    is_supabase_configured,
    save_file_bytes,
    ensure_dataset_on_disk,
    delete_file,
    ensure_model_on_disk,
)

@pytest.fixture(autouse=True)
def isolated_storage(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setattr(storage, "MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(storage.settings, "SUPABASE_URL", "")
    monkeypatch.setattr(storage.settings, "SUPABASE_SERVICE_ROLE_KEY", "")


@pytest.fixture
def dataset_session():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        user = User(email="dataset@example.com", hashed_password="unused", is_pro=True)
        db.add(user)
        db.commit()
        yield db, user
    engine.dispose()


def test_supabase_configured_flag():
    assert not is_supabase_configured()

def test_save_and_retrieve_dataset_locally():
    filename = "test_sample_dataset.csv"
    content = b"col1,col2\n1,2\n3,4\n"

    file_path, uploaded = save_file_bytes(filename, content)
    assert not uploaded
    assert os.path.exists(file_path)

    # Test ensure_dataset_on_disk returns existing path
    resolved_path = ensure_dataset_on_disk(file_path)
    assert resolved_path == file_path
    assert os.path.exists(resolved_path)

    # Clean up
    delete_file(file_path)
    assert not os.path.exists(file_path)

def test_ensure_dataset_fallback_to_content():
    filename = "test_fallback_dataset.csv"
    fallback_content = b"a,b\n10,20\n"
    non_existent_path = os.path.join(storage.UPLOAD_DIR, filename)

    if os.path.exists(non_existent_path):
        os.remove(non_existent_path)

    resolved_path = ensure_dataset_on_disk(non_existent_path, fallback_content=fallback_content)
    assert os.path.exists(resolved_path)
    with open(resolved_path, "rb") as f:
        assert f.read() == fallback_content

    # Clean up
    delete_file(resolved_path)

def test_ensure_model_fallback_to_blob():
    filename = "test_model_artifact.pkl"
    fallback_blob = b"dummy_model_bytes_123"
    non_existent_path = os.path.join(storage.MODELS_DIR, filename)

    if os.path.exists(non_existent_path):
        os.remove(non_existent_path)

    resolved_path = ensure_model_on_disk(non_existent_path, fallback_blob=fallback_blob)
    assert os.path.exists(resolved_path)
    with open(resolved_path, "rb") as f:
        assert f.read() == fallback_blob

    # Clean up
    if os.path.exists(resolved_path):
        os.remove(resolved_path)

def test_ensure_dataset_not_found_raises():
    with pytest.raises(FileNotFoundError):
        ensure_dataset_on_disk("non_existent_file_nowhere.csv")


@pytest.mark.parametrize("upload_fails", [True, False])
def test_dataset_upload_keeps_database_copy_on_storage_failure(dataset_session, monkeypatch, upload_fails):
    from app.workers.tasks import train_model_task

    db, user = dataset_session
    client = Mock()
    bucket = client.storage.from_.return_value
    if upload_fails:
        bucket.upload.side_effect = OSError("storage unavailable")
        bucket.download.side_effect = OSError("storage unavailable")
    monkeypatch.setattr(storage, "is_supabase_configured", lambda: True)
    monkeypatch.setattr(storage, "get_supabase", lambda: client)
    monkeypatch.setattr(train_model_task, "delay", Mock())

    content = b"age,target\n20,0\n30,1\n"
    with BytesIO(content) as stream:
        result = asyncio.run(upload_dataset(UploadFile(stream, filename="dataset.csv"), "target", True, db, user))

    dataset = db.get(Dataset, result.dataset.id)
    bucket.upload.assert_called_once()
    assert dataset.file_content == (content if upload_fails else None)
    if upload_fails:
        Path(dataset.file_path).unlink()
        restored = ensure_dataset_on_disk(dataset.file_path, dataset.file_content)
        assert Path(restored).read_bytes() == content


def test_failed_dispatch_keeps_dataset_for_retraining(dataset_session, monkeypatch):
    from app.workers.tasks import train_model_task
    from app.api.routes.datasets import retrain_dataset

    db, user = dataset_session
    publish = Mock(side_effect=ConnectionError("broker offline"))
    monkeypatch.setattr(train_model_task, "delay", publish)
    with pytest.raises(HTTPException) as error:
        file = UploadFile(BytesIO(b"age,target\n20,0\n30,1\n"), filename="data.csv")
        asyncio.run(upload_dataset(file, "target", False, db, user))
    assert error.value.status_code == 503
    job = db.query(Job).one()
    assert job.status == "failed"
    assert job.error == error.value.detail
    assert Path(job.dataset.file_path).is_file()

    publish.side_effect = None
    result = retrain_dataset(job.dataset_id, db, user)
    assert db.get(Job, result["job_id"]).status == "queued"
    assert db.query(Dataset).count() == 1
    assert publish.call_count == 2


@pytest.mark.parametrize("has_job", [True, False])
def test_delete_dataset_preserves_training_history(dataset_session, tmp_path, monkeypatch, has_job):
    db, user = dataset_session
    file_path = tmp_path / "dataset.csv"
    file_path.write_bytes(b"age,target\n20,0\n")
    dataset = Dataset(user=user, name="dataset.csv", file_path=str(file_path), file_size=file_path.stat().st_size)
    db.add(dataset)
    if has_job:
        db.add(Job(user=user, dataset=dataset))
    db.commit()
    dataset_id = dataset.id

    client = Mock()
    bucket = client.storage.from_.return_value
    monkeypatch.setattr(storage, "is_supabase_configured", lambda: True)
    monkeypatch.setattr(storage, "get_supabase", lambda: client)
    delete_dataset(dataset_id, db, user)
    if has_job:
        assert db.get(Dataset, dataset_id).status == ARCHIVED_DATASET_STATUS
        assert db.query(Job).filter_by(dataset_id=dataset_id).count() == 1
        assert get_datasets(db, user) == []
        assert get_dashboard_stats(db, user)["total_datasets"] == 0
        for operation in (get_dataset, retrain_dataset):
            with pytest.raises(HTTPException) as error:
                operation(dataset_id, db, user)
            assert error.value.status_code == 404
        delete_dataset(dataset_id, db, user)
        assert file_path.is_file()
        bucket.remove.assert_not_called()
    else:
        assert db.get(Dataset, dataset_id) is None
        assert not file_path.exists()
        bucket.remove.assert_called_once_with([file_path.name])


def test_upload_after_archiving_creates_new_dataset(dataset_session, monkeypatch):
    from app.workers.tasks import train_model_task

    db, user = dataset_session
    monkeypatch.setattr(train_model_task, "delay", Mock())
    content = b"age,target\n20,0\n30,1\n"

    first = asyncio.run(upload_dataset(UploadFile(BytesIO(content), filename="dataset.csv"), "target", False, db, user))
    job = db.get(Job, first.job_id)
    job.status = "completed"
    db.commit()
    delete_dataset(first.dataset.id, db, user)

    second = asyncio.run(upload_dataset(UploadFile(BytesIO(content), filename="dataset.csv"), "target", False, db, user))
    assert second.dataset.id != first.dataset.id
    assert not second.cached
    assert [dataset.id for dataset in get_datasets(db, user)] == [second.dataset.id]
    assert db.get(Job, first.job_id).status == "completed"
