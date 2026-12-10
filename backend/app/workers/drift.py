"""Compare each active model's recent public API traffic to its training inputs."""

import logging
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.database import SessionLocal
from app.models.deployed_model import DeployedModel, PredictionLog
from app.services.storage import ensure_dataset_on_disk
from app.workers.celery_app import celery_app
from ml.agents import load_dataset
from ml.drift import bucket_counts, build_training_distribution, finite_values, population_stability_index

logger = logging.getLogger(__name__)

PSI_THRESHOLD = 0.2
LOOKBACK_DAYS = 7
MIN_RECENT_SAMPLES = 30


def _training_distribution(model: DeployedModel) -> dict | None:
    job = model.job
    if job is None:
        return None

    result = job.result or {}
    if "training_distribution" in result:
        return result["training_distribution"]

    # Backfill older jobs once when their original upload is still readable.
    dataset = job.dataset
    if not dataset or not dataset.file_path:
        return None
    try:
        path = ensure_dataset_on_disk(dataset.file_path, dataset.file_content)
        data = load_dataset(path)
        features = (result.get("cleaning_report") or {}).get("raw_feature_columns")
        if features is None:
            target = dataset.target_column or model.target_column
            features = [name for name in data.columns if name != target] if target else model.features
        distribution = build_training_distribution(data, features)
    except Exception:
        logger.exception("Cannot backfill drift baseline for job %s", job.id)
        return None

    job.result = {**result, "training_distribution": distribution}
    return distribution


def _recent_counts(db: Session, model_id: int, distribution: dict, checked_at: datetime):
    query = select(PredictionLog.inputs).where(
        PredictionLog.deployed_model_id == model_id,
        PredictionLog.source == "api",
        PredictionLog.created_at >= checked_at - timedelta(days=LOOKBACK_DAYS),
        PredictionLog.created_at <= checked_at,
    ).execution_options(yield_per=1000)
    counts = {
        name: np.zeros(len(baseline["counts"]), dtype=int)
        for name, baseline in distribution.items()
    }
    samples = 0
    result = db.scalars(query)
    try:
        for batch in result.partitions():
            rows = [inputs for inputs in batch if isinstance(inputs, dict)]
            samples += len(rows)
            recent = pd.DataFrame.from_records(rows, columns=list(distribution))
            for name, baseline in distribution.items():
                counts[name] += bucket_counts(finite_values(recent[name]), baseline["edges"])
    finally:
        result.close()
    return counts, samples


def _check_model_drift(db: Session, model: DeployedModel, checked_at: datetime) -> dict:
    distribution = _training_distribution(model)
    report = {
        "status": "baseline_unavailable",
        "threshold": PSI_THRESHOLD,
        "samples_checked": None,
        "required": MIN_RECENT_SAMPLES,
        "feature_samples": {},
        "psi": {},
        "drifted_features": [],
        "computed_at": checked_at.isoformat(),
    }
    if distribution:
        counts, report["samples_checked"] = _recent_counts(db, model.id, distribution, checked_at)
        for name, actual in counts.items():
            report["feature_samples"][name] = int(actual.sum())
            if actual.sum() < MIN_RECENT_SAMPLES:
                continue
            expected = np.asarray(distribution[name]["counts"])
            psi = population_stability_index(expected, actual)
            report["psi"][name] = round(psi, 4)
            if psi > PSI_THRESHOLD:
                report["drifted_features"].append(name)
        report["status"] = "ok" if report["psi"] else "insufficient_samples"

    model.drift_detected = bool(report["drifted_features"])
    model.drift_last_checked = checked_at
    model.drift_report = report
    db.commit()
    return report


@celery_app.task(name="check_drift_for_all_models")
def check_drift_for_all_models():
    checked_at = datetime.now(timezone.utc)
    results = []
    with SessionLocal() as db:
        model_ids = db.scalars(select(DeployedModel.id).where(DeployedModel.is_active.is_(True))).all()
        for model_id in model_ids:
            try:
                model = db.get(DeployedModel, model_id)
                if model and model.is_active:
                    report = _check_model_drift(db, model, checked_at)
                    results.append({"model_id": model_id, "status": report["status"]})
            except Exception:
                db.rollback()
                logger.exception("Drift check failed for model %s", model_id)
                results.append({"model_id": model_id, "status": "error"})
    return results
