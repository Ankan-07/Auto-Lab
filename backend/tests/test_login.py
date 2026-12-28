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


def test_change_password_requires_current_password_and_accepts_new_login(monkeypatch):
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    monkeypatch.setattr(main, "engine", engine)
    monkeypatch.setattr(database, "SessionLocal", sessionmaker(bind=engine))
    monkeypatch.setattr(main, "_schema_ready", False)
    account = {"email": "settings@example.com", "password": "original-password"}
    change = {"current_password": account["password"], "new_password": "updated-password"}
    try:
        with TestClient(main.app) as client:
            assert client.post("/auth/register", json=account).status_code == 201
            tokens = client.post("/auth/login", json=account).json()
            headers = {"Authorization": f"Bearer {tokens['access_token']}"}
            refresh_headers = {"Authorization": f"Bearer {tokens['refresh_token']}"}
            assert client.post("/auth/change-password", json=change).status_code in (401, 403)
            assert client.post("/auth/change-password", json=change, headers=refresh_headers).status_code == 401
            for invalid in (
                {**change, "current_password": "wrong"},
                {**change, "new_password": "short"},
                {**change, "new_password": "é" * 37},
                {**change, "new_password": "invalid\x00password"},
            ):
                assert client.post("/auth/change-password", json=invalid, headers=headers).status_code == 400
            assert client.post("/auth/login", json=account).status_code == 200
            assert client.post("/auth/change-password", json=change, headers=headers).status_code == 200
            assert client.post("/auth/login", json=account).status_code == 401
            assert client.post("/auth/login", json={**account, "password": change["new_password"]}).status_code == 200
    finally:
        engine.dispose()
