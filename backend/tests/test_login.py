from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app import main
from app.core import database


def test_login_recovers_after_database_outage(monkeypatch):
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    monkeypatch.setattr(main, "engine", engine)
    monkeypatch.setattr(database, "SessionLocal", sessionmaker(bind=engine))
    monkeypatch.setattr(main, "_schema_ready", False)
    account = {"email": "login@example.com", "password": "test-only-123"}
    origin = "http://localhost:5173"
    failure = OperationalError(None, None, OSError("could not translate host name"))
    try:
        with patch.object(main.Base.metadata, "create_all", wraps=main.Base.metadata.create_all) as create:
            create.side_effect = failure
            with TestClient(main.app, headers={"Origin": origin}) as client:
                assert client.get("/health").status_code == 200
                assert client.get("/ready").status_code == 503
                unavailable = client.post("/auth/login", json=account)
                assert unavailable.status_code == 503
                assert unavailable.headers["access-control-allow-origin"] == origin
                assert "host name" not in unavailable.text
                create.side_effect = None
                assert client.post("/auth/register", json=account).status_code == 201
                bad = client.post("/auth/login", json={**account, "password": "incorrect"})
                assert bad.status_code == 401
                login = client.post("/auth/login", json=account)
                assert login.status_code == 200
                token = login.json()["access_token"]
                me = client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
                assert me.json()["email"] == account["email"]
                assert create.call_count == 4
    finally:
        engine.dispose()
