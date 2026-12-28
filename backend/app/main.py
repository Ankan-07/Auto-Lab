import logging
from contextlib import asynccontextmanager
from threading import Lock

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from redis import Redis
from redis.exceptions import RedisError
from sqlalchemy import inspect, text
from sqlalchemy.exc import OperationalError, SQLAlchemyError

from app.api.routes import auth, datasets, deployment, payments, marketplace
from app.core.config import settings
from app.core.database import engine, Base
from app.models import user, dataset, job, deployed_model, payment

logger = logging.getLogger("uvicorn.error")
_schema_lock = Lock()
_schema_ready = False


def ensure_runtime_columns():
    additions = {
        "datasets": {
            "file_content": "BYTEA" if engine.dialect.name == "postgresql" else "BLOB",
        },
        "jobs": {
            "model_blob": "BYTEA" if engine.dialect.name == "postgresql" else "BLOB",
        },
        "deployed_models": {
            "model_blob": "BYTEA" if engine.dialect.name == "postgresql" else "BLOB",
        },
        "api_keys": {
            "key_hash": "VARCHAR",
        },
    }

    inspector = inspect(engine)
    with engine.begin() as conn:
        for table, columns in additions.items():
            existing = {col["name"] for col in inspector.get_columns(table)}
            for name, col_type in columns.items():
                if name not in existing:
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {col_type}"))


def initialize_schema():
    global _schema_ready
    with _schema_lock:
        if not _schema_ready:
            Base.metadata.create_all(bind=engine)
            ensure_runtime_columns()
            _schema_ready = True


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        await run_in_threadpool(initialize_schema)
    except OperationalError:
        logger.warning("Database unavailable at startup. Will retry on the next request.", exc_info=True)
    yield


app = FastAPI(
    title="AutoLab API",
    description="AutoML Platform API",
    lifespan=lifespan,
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in settings.CORS_ORIGINS.split(",") if origin.strip()],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.exception_handler(OperationalError)
async def database_unavailable(request, exc):
    logger.error("Database operation failed on %s", request.url.path, exc_info=exc)
    return JSONResponse(
        status_code=503,
        content={"detail": "Database temporarily unavailable. Please try again shortly."},
    )


for router in (auth.router, datasets.router, deployment.router, payments.router, marketplace.router):
    app.include_router(router, dependencies=[Depends(initialize_schema)])

@app.get("/")
def health_check():
    return {"status": "AutoLab API is running 🚀"}


@app.get("/health")
def liveness_check():
    return {"status": "ok"}


@app.get("/ready", dependencies=[Depends(initialize_schema)])
def readiness_check():
    redis_url = settings.REDIS_URL
    redis_options = {"ssl_cert_reqs": None} if redis_url.startswith("rediss://") else {}

    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))

        with Redis.from_url(
            redis_url, socket_connect_timeout=2, socket_timeout=2, **redis_options
        ) as redis_client:
            if not redis_client.ping():
                raise RedisError("Unexpected Redis PING response")
    except (SQLAlchemyError, RedisError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Service not ready"
        ) from exc

    return {"status": "ready"}
