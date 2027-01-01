"""Authentication and session lifecycle tests for DiaPredict."""
from fastapi.testclient import TestClient

from backend.main import app


def test_register_login_me_logout_and_no_auto_dataset(tmp_path, monkeypatch):
    db_file = tmp_path / "test_users.db"
    monkeypatch.setenv("DIAPREDICT_AUTH_DB", str(db_file))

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

        # Session /me works (simulating page refresh validation)
        me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token2}"})
        assert me.status_code == 200
        assert me.json()["user"]["email"] == "researcher@example.com"

        # Dataset is NOT automatically loaded after login
        assert client.get("/api/dataset/status").json()["status"] == "no_dataset"

        # Logout revokes session token
        out = client.post("/api/auth/logout", headers={"Authorization": f"Bearer {token2}"})
        assert out.status_code == 200
        assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {token2}"}).status_code == 401
        # Earlier token1 still valid until revoked
        assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {token1}"}).status_code == 200
