import os
import logging
import re
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional
from uuid import uuid4
from app.core.config import settings

logger = logging.getLogger(__name__)

UPLOAD_DIR = os.getenv("UPLOAD_DIR", "/app/uploads" if os.path.exists("/app") else os.path.abspath("uploads"))
MODELS_DIR = os.getenv("MODELS_DIR", "/app/models" if os.path.exists("/app") else os.path.abspath("models"))

_supabase_client = None

def is_supabase_configured() -> bool:
    return bool(settings.SUPABASE_URL and settings.SUPABASE_SERVICE_ROLE_KEY)

def get_supabase():
    global _supabase_client
    if _supabase_client is None and is_supabase_configured():
        from supabase import create_client
        _supabase_client = create_client(settings.SUPABASE_URL, settings.SUPABASE_SERVICE_ROLE_KEY)
    return _supabase_client

def ensure_upload_dir():
    os.makedirs(UPLOAD_DIR, exist_ok=True)

def ensure_models_dir():
    os.makedirs(MODELS_DIR, exist_ok=True)

def save_file_bytes(filename: str, content: bytes) -> tuple[str, bool]:
    """Return the local file path and whether Supabase stored the dataset."""
    ensure_upload_dir()
    file_path = os.path.join(UPLOAD_DIR, filename)

    with open(file_path, "wb") as buffer:
        buffer.write(content)

    if is_supabase_configured():
        try:
            client = get_supabase()
            client.storage.from_(settings.SUPABASE_DATASETS_BUCKET).upload(
                path=filename,
                file=content,
                file_options={"content-type": "application/octet-stream", "upsert": "true"}
            )
            logger.info(f"Uploaded dataset bytes {filename} to Supabase bucket '{settings.SUPABASE_DATASETS_BUCKET}'")
            return file_path, True
        except Exception as e:
            logger.warning(f"Failed to upload dataset {filename} to Supabase: {e}")

    return file_path, False

def ensure_dataset_on_disk(file_path: str, fallback_content: Optional[bytes] = None) -> str:
    """
    Ensures the dataset file exists on disk.
    If missing, attempts to download from Supabase Storage, then falls back to fallback_content.
    Returns local file path if successful, else raises FileNotFoundError.
    """
    if os.path.exists(file_path):
        return file_path

    filename = os.path.basename(file_path)
    ensure_upload_dir()
    local_path = os.path.join(UPLOAD_DIR, filename)

    if os.path.exists(local_path):
        return local_path

    # Try downloading from Supabase
    if is_supabase_configured():
        try:
            client = get_supabase()
            data = client.storage.from_(settings.SUPABASE_DATASETS_BUCKET).download(filename)
            if data:
                with open(local_path, "wb") as f:
                    f.write(data)
                logger.info(f"Restored dataset {filename} from Supabase Storage.")
                return local_path
        except Exception as e:
            logger.warning(f"Could not download dataset {filename} from Supabase: {e}")

    # Fallback to DB blob if provided
    if fallback_content:
        with open(local_path, "wb") as f:
            f.write(fallback_content)
        logger.info(f"Restored dataset {filename} from DB fallback bytes.")
        return local_path

    raise FileNotFoundError(f"Dataset {filename} not found on disk, Supabase, or DB.")

def delete_file(file_path: str):
    """
    Deletes file from local disk and Supabase Storage.
    """
    if os.path.exists(file_path):
        try:
            os.remove(file_path)
        except Exception as e:
            logger.warning(f"Failed to remove local file {file_path}: {e}")

    if is_supabase_configured():
        try:
            filename = os.path.basename(file_path)
            client = get_supabase()
            client.storage.from_(settings.SUPABASE_DATASETS_BUCKET).remove([filename])
            logger.info(f"Deleted dataset {filename} from Supabase bucket.")
        except Exception as e:
            logger.warning(f"Failed to delete {file_path} from Supabase: {e}")

# --- ML Model Artifacts (.pkl) ---

@lru_cache(maxsize=1)
def _model_s3_client():
    import boto3
    from botocore.config import Config

    endpoint = settings.MODEL_S3_ENDPOINT_URL or None
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        region_name=settings.MODEL_S3_REGION,
        aws_access_key_id=settings.MODEL_S3_ACCESS_KEY_ID or None,
        aws_secret_access_key=settings.MODEL_S3_SECRET_ACCESS_KEY or None,
        config=Config(
            signature_version="s3v4",
            s3={"addressing_style": "path"} if endpoint else None,
            request_checksum_calculation="when_required" if endpoint else None,
            response_checksum_validation="when_required" if endpoint else None,
        ),
    )


def is_model_object_key(model_path: str) -> bool:
    return re.fullmatch(r"artifacts/[0-9a-f]{32}\.pkl", model_path) is not None


def upload_model_artifact(local_model_path: str) -> str:
    key = f"artifacts/{uuid4().hex}.pkl"
    _model_s3_client().upload_file(local_model_path, settings.MODEL_S3_BUCKET, key)
    return key


def upload_legacy_model_artifact(local_model_path: str) -> Optional[str]:
    """
    Uploads trained model .pkl to Supabase models bucket.
    Returns remote storage path (filename) or None if Supabase not configured.
    """
    if not is_supabase_configured() or not os.path.exists(local_model_path):
        return None

    filename = os.path.basename(local_model_path)
    try:
        client = get_supabase()
        with open(local_model_path, "rb") as f:
            content = f.read()
        client.storage.from_(settings.SUPABASE_MODELS_BUCKET).upload(
            path=filename,
            file=content,
            file_options={"content-type": "application/octet-stream", "upsert": "true"}
        )
        logger.info(f"Uploaded model artifact {filename} to Supabase bucket '{settings.SUPABASE_MODELS_BUCKET}'")
        return filename
    except Exception as e:
        logger.warning(f"Failed to upload model artifact {filename} to Supabase: {e}")
        return None

def ensure_model_on_disk(model_path: str, fallback_blob: Optional[bytes] = None) -> str:
    """Resolve an object key to the local cache or restore a legacy model path."""
    if is_model_object_key(model_path):
        cache_path = Path(MODELS_DIR) / model_path
        if not cache_path.is_file():
            if not settings.MODEL_S3_BUCKET:
                raise FileNotFoundError("Model object storage is not configured.")
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=cache_path.parent) as directory:
                download_path = Path(directory) / cache_path.name
                _model_s3_client().download_file(
                    settings.MODEL_S3_BUCKET, model_path, str(download_path)
                )
                download_path.replace(cache_path)
        return str(cache_path)

    if os.path.isfile(model_path):
        return model_path

    filename = os.path.basename(model_path)
    ensure_models_dir()
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)

    # Try Supabase download
    if is_supabase_configured():
        try:
            client = get_supabase()
            data = client.storage.from_(settings.SUPABASE_MODELS_BUCKET).download(filename)
            if data:
                with open(model_path, "wb") as f:
                    f.write(data)
                logger.info(f"Restored model artifact {filename} from Supabase Storage.")
                return model_path
        except Exception as e:
            logger.warning(f"Could not download model {filename} from Supabase: {e}")

    # Fallback to DB blob
    if fallback_blob:
        with open(model_path, "wb") as f:
            f.write(fallback_blob)
        logger.info(f"Restored model {filename} from DB fallback blob.")
        return model_path

    raise FileNotFoundError(f"Model artifact {filename} not found on disk, Supabase, or DB.")
