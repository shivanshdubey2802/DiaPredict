"""Authentication and session lifecycle tests for DiaPredict (SQLite and PostgreSQL modes)."""
import os
import secrets
import sqlite3
from fastapi.testclient import TestClient

from backend import auth as auth_mod
from backend.main import app


def test_register_login_me_logout_and_no_auto_dataset(tmp_path, monkeypatch):
    db_file = tmp_path / "test_users.db"
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("DIAPREDICT_AUTH_DB", str(db_file))
    auth_mod._INIT_DONE_TARGETS.clear()

    with TestClient(app) as client:
        # Unauthenticated /me is rejected
        assert client.get("/api/auth/me").status_code == 401

        # Invalid password length rejected
        bad_reg = client.post(
            "/api/auth/register",
            json={"email": "researcher@example.com", "password": "short", "full_name": "Dr. Test"},
        )
        assert bad_reg.status_code == 422

        # Register valid user
        reg = client.post(
            "/api/auth/register",
            json={"email": "researcher@example.com", "password": "StrongPassword123", "full_name": "Dr. Test"},
        )
        assert reg.status_code == 200
        reg_data = reg.json()
        assert reg_data["user"]["email"] == "researcher@example.com"
        assert reg_data["user"]["full_name"] == "Dr. Test"
        assert "password" not in reg_data["user"]
        token1 = reg_data["access_token"]

        # Duplicate email rejected
        dup = client.post(
            "/api/auth/register",
            json={"email": "researcher@example.com", "password": "StrongPassword123", "full_name": "Dr. Test"},
        )
        assert dup.status_code == 409

        # Wrong password rejected
        bad_login = client.post(
            "/api/auth/login",
            json={"email": "researcher@example.com", "password": "WrongPassword999"},
        )
        assert bad_login.status_code == 401

        # Valid login works
        login = client.post(
            "/api/auth/login",
            json={"email": "researcher@example.com", "password": "StrongPassword123"},
        )
        assert login.status_code == 200
        token2 = login.json()["access_token"]

        # Session /me works
        me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token2}"})
        assert me.status_code == 200
        assert me.json()["user"]["email"] == "researcher@example.com"

        # Dataset is NOT automatically loaded after login
        assert client.get("/api/dataset/status").json()["status"] == "no_dataset"

        # Logout revokes session token
        out = client.post("/api/auth/logout", headers={"Authorization": f"Bearer {token2}"})
        assert out.status_code == 200
        assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {token2}"}).status_code == 401
        assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {token1}"}).status_code == 200

    # Simulate application restart: account and active token1 survive
    auth_mod._INIT_DONE_TARGETS.clear()
    with TestClient(app) as restarted:
        me_after = restarted.get("/api/auth/me", headers={"Authorization": f"Bearer {token1}"})
        assert me_after.status_code == 200
        assert me_after.json()["user"]["email"] == "researcher@example.com"
        login_after = restarted.post(
            "/api/auth/login",
            json={"email": "researcher@example.com", "password": "StrongPassword123"},
        )
        assert login_after.status_code == 200


class _PgCompatConnection:
    """Test adapter translating PostgreSQL DDL/queries (%s, RETURNING id) onto a local SQLite test DB."""

    def __init__(self, db_path):
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row

    def execute(self, sql: str, params=()):
        translated = (
            sql.replace("BIGSERIAL PRIMARY KEY", "INTEGER PRIMARY KEY AUTOINCREMENT")
            .replace("BIGINT NOT NULL REFERENCES users (id) ON DELETE CASCADE", "INTEGER NOT NULL REFERENCES users (id)")
            .replace("%s", "?")
        )
        return self._conn.execute(translated, params)

    def commit(self):
        self._conn.commit()

    def close(self):
        self._conn.close()


def test_postgres_mode_lifecycle_and_restart_persistence(tmp_path, monkeypatch):
    real_pg = os.getenv("TEST_DATABASE_URL", "").strip()
    has_real_pg = bool(real_pg)
    valid_pg_uri = real_pg.startswith(("postgresql://", "postgres://"))
    mode = "real_postgresql" if has_real_pg else "sqlite_compat_adapter"
    print(f"[auth-test] TEST_DATABASE_URL_configured={has_real_pg} valid_postgres_uri={valid_pg_uri} mode={mode}")
    auth_mod._INIT_DONE_TARGETS.clear()

    if has_real_pg:
        assert valid_pg_uri, (
            "TEST_DATABASE_URL is set but is not a valid postgresql:// or postgres:// URI "
            "(remove any placeholder text or 'psql' prefix)."
        )
        monkeypatch.setenv("DATABASE_URL", real_pg)
    else:
        pg_sim_file = tmp_path / "pg_test.db"
        monkeypatch.setenv("DATABASE_URL", "postgres://testuser:testpass@db.example.internal:5432/diapredict_test")
        import psycopg

        monkeypatch.setattr(psycopg, "connect", lambda *_a, **_kw: _PgCompatConnection(pg_sim_file))

    assert auth_mod.is_postgres_enabled() is True
    test_email = f"pguser_{secrets.token_hex(4)}@example.com"

    with TestClient(app) as client:
        reg = client.post(
            "/api/auth/register",
            json={"email": test_email, "password": "PgStrongPassword123", "full_name": "PG Researcher"},
        )
        assert reg.status_code == 200
        tok = reg.json()["access_token"]

        me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {tok}"})
        assert me.status_code == 200
        assert me.json()["user"]["email"] == test_email

    # Simulate application restart: account and session survive in PostgreSQL mode
    auth_mod._INIT_DONE_TARGETS.clear()
    with TestClient(app) as restarted:
        me2 = restarted.get("/api/auth/me", headers={"Authorization": f"Bearer {tok}"})
        assert me2.status_code == 200
        login2 = restarted.post(
            "/api/auth/login",
            json={"email": test_email, "password": "PgStrongPassword123"},
        )
        assert login2.status_code == 200
        tok2 = login2.json()["access_token"]
        assert restarted.post("/api/auth/logout", headers={"Authorization": f"Bearer {tok2}"}).status_code == 200
        assert restarted.get("/api/auth/me", headers={"Authorization": f"Bearer {tok2}"}).status_code == 401


def test_postgres_connection_failure_sanitizes_credentials(monkeypatch):
    secret_pw = "UltraSecretDbPassword987"
    monkeypatch.setenv("DATABASE_URL", f"postgresql://secretuser:{secret_pw}@db.secret-host.internal:5432/prod")
    auth_mod._INIT_DONE_TARGETS.clear()

    import psycopg

    def _fail_connect(*_a, **_kw):
        raise psycopg.OperationalError(f"could not connect to db.secret-host.internal with {secret_pw}")

    monkeypatch.setattr(psycopg, "connect", _fail_connect)

    with TestClient(app) as client:
        # App still boots and serves /api/health
        assert client.get("/api/health").status_code == 200

        r_login = client.post(
            "/api/auth/login",
            json={"email": "anyone@example.com", "password": "SomePassword123"},
        )
        assert r_login.status_code == 503
        detail = r_login.json()["detail"]
        assert secret_pw not in detail
        assert "secretuser" not in detail
        assert "db.secret-host.internal" not in detail
