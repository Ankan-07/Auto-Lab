import os
from app.workers.celery_app import celery_app
from app.core.config import settings
from app.core.database import SessionLocal
from app.models.job import Job
from app.models.dataset import ARCHIVED_DATASET_STATUS, Dataset
from datetime import datetime
from app.services.storage import ensure_dataset_on_disk, upload_legacy_model_artifact, upload_model_artifact


def run_agentic_pipeline(**kwargs):
    # The API imports this task to enqueue jobs. Load the training stack only in the worker.
    from ml.graph import run_agentic_pipeline as run_pipeline

    return run_pipeline(**kwargs)


def update_job(db, job_id: int, **kwargs):
    db.query(Job).filter(Job.id == job_id).update(kwargs)
    db.commit()


def _run_training(job_id: int):
    db = SessionLocal()
    try:
        job     = db.query(Job).filter(Job.id == job_id).first()
        if not job:
            return
        dataset = db.query(Dataset).filter(
            Dataset.id == job.dataset_id
        ).first()

        if not dataset:
            return

        local_dataset_path = ensure_dataset_on_disk(dataset.file_path, dataset.file_content)

        logs = ["🚀 Training job started..."]

        def log_and_save(message: str):
            logs.append(message)
            db.query(Job).filter(Job.id == job_id).update({
                "logs": list(logs)
            })
            db.commit()

        stage_map = {
            "DataCleanerAgent":     ("cleaning",     15),
            "FeatureEngineerAgent": ("engineering",  35),
            "ModelSelectorAgent":   ("training",     55),
            "TunerAgent":           ("tuning",       80),
            "ExplainerAgent":       ("importance",   90),
        }

        def smart_log(message: str):
            for agent_name, (stage, progress) in stage_map.items():
                if agent_name in message:
                    db.query(Job).filter(Job.id == job_id).update({
                        "stage":    stage,
                        "progress": progress,
                    })
                    db.commit()
                    break
            log_and_save(message)

        update_job(db, job_id,
            status="running",
            stage="loading",
            progress=5,
            logs=logs,
            started_at=datetime.utcnow()
        )

        results = run_agentic_pipeline(
            file_path=local_dataset_path,
            target_column=dataset.target_column,
            log_callback=smart_log
        )

        model_path = results.get("model_path") if results else None
        model_blob = None
        if settings.MODEL_S3_BUCKET:
            if not model_path or not os.path.isfile(model_path):
                raise FileNotFoundError("Training did not produce a model artifact.")
            results["model_path"] = upload_model_artifact(model_path)
        elif model_path and os.path.isfile(model_path):
            storage_key = upload_legacy_model_artifact(model_path)
            if storage_key:
                results["model_storage_key"] = storage_key
            else:
                with open(model_path, "rb") as f:
                    model_blob = f.read()

        update_job(db, job_id,
            status="completed",
            stage="completed",
            progress=100,
            result=results,
            model_blob=model_blob,
            completed_at=datetime.utcnow()
        )

        db.query(Dataset).filter(
            Dataset.id == dataset.id,
            Dataset.status.is_distinct_from(ARCHIVED_DATASET_STATUS),
        ).update({"status": "ready"}, synchronize_session=False)
        db.commit()
        log_and_save("🎉 Training complete!")

    except Exception as e:
        db.rollback()
        db.query(Job).filter(Job.id == job_id).update({
            "status": "failed",
            "stage":  "failed",
            "error":  str(e),
        })
        db.commit()

    finally:
        db.close()


@celery_app.task(bind=True, name="train_model")
def train_model_task(self, job_id: int):
    _run_training(job_id)
