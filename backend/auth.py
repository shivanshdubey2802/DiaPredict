"""Secure user authentication and session management backed by SQLite."""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.config import MODELS_DIR

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
SESSION_TTL_HOURS = 24
_INIT_DONE_PATHS: set[Path] = set()


def _db_path() -> Path:
    override = os.getenv("DIAPREDICT_AUTH_DB", "").strip()
    p = Path(override) if override else (MODELS_DIR / "users.db")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def init_auth_db() -> None:
    path = _db_path()
    with closing(sqlite3.connect(path, timeout=10.0, check_same_thread=False)) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE NOT NULL,
                full_name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                created_at_utc TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                created_at_utc TEXT NOT NULL,
                expires_at_utc TEXT NOT NULL,
                revoked INTEGER NOT NULL DEFAULT 0,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
            """
        )
        conn.commit()
    _INIT_DONE_PATHS.add(path)


def _connect() -> sqlite3.Connection:
    path = _db_path()
    if path not in _INIT_DONE_PATHS:
        init_auth_db()
    conn = sqlite3.connect(path, timeout=10.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _hash_password(password: str, salt_hex: str) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt_hex),
        200_000,
    ).hex()


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _user_dict(row: sqlite3.Row) -> dict:
    return {
        "id": int(row["id"]),
        "email": row["email"],
        "full_name": row["full_name"],
        "created_at_utc": row["created_at_utc"],
    }


def register_user(email: str, password: str, full_name: str) -> tuple[dict, str]:
    clean_email = email.strip().lower()
    clean_name = full_name.strip()
    if not _EMAIL_RE.match(clean_email):
        raise ValueError("Please enter a valid email address.")
    if len(clean_name) < 2:
        raise ValueError("Full name must be at least 2 characters.")
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters long.")

    salt_hex = secrets.token_hex(16)
    pw_hash = _hash_password(password, salt_hex)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    with closing(_connect()) as conn:
        existing = conn.execute("SELECT id FROM users WHERE email = ?", (clean_email,)).fetchone()
        if existing is not None:
            raise FileExistsError("An account with this email already exists.")
        cur = conn.execute(
            "INSERT INTO users (email, full_name, password_hash, salt, created_at_utc) VALUES (?, ?, ?, ?, ?)",
            (clean_email, clean_name, pw_hash, salt_hex, now),
        )
        user_id = cur.lastrowid
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        token = _create_session(conn, int(user_id))
        conn.commit()
    return _user_dict(row), token


def _create_session(conn: sqlite3.Connection, user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    now = datetime.now(timezone.utc)
    expires = now + timedelta(hours=SESSION_TTL_HOURS)
    conn.execute(
        "INSERT INTO sessions (token_hash, user_id, created_at_utc, expires_at_utc, revoked) VALUES (?, ?, ?, ?, 0)",
        (_hash_token(token), user_id, now.isoformat(timespec="seconds"), expires.isoformat(timespec="seconds")),
    )
    return token


def authenticate_user(email: str, password: str) -> tuple[dict, str]:
    clean_email = email.strip().lower()
    with closing(_connect()) as conn:
        row = conn.execute("SELECT * FROM users WHERE email = ?", (clean_email,)).fetchone()
        if row is None:
            raise PermissionError("Invalid email or password.")
        candidate = _hash_password(password, row["salt"])
        if not hmac.compare_digest(candidate, row["password_hash"]):
            raise PermissionError("Invalid email or password.")
        token = _create_session(conn, int(row["id"]))
        conn.commit()
    return _user_dict(row), token


def get_user_by_token(token: str) -> dict | None:
    if not token:
        return None
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with closing(_connect()) as conn:
        row = conn.execute(
            """
            SELECT u.* FROM sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token_hash = ? AND s.revoked = 0 AND s.expires_at_utc > ?
            """,
            (_hash_token(token), now_iso),
        ).fetchone()
    return _user_dict(row) if row is not None else None


def revoke_token(token: str) -> None:
    if not token:
        return
    with closing(_connect()) as conn:
        conn.execute("UPDATE sessions SET revoked = 1 WHERE token_hash = ?", (_hash_token(token),))
        conn.commit()
