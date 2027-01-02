"""Secure user authentication and session management backed by PostgreSQL or SQLite."""
from __future__ import annotations

import hashlib
import hmac
import logging
import os
import re
import secrets
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from src.config import MODELS_DIR

logger = logging.getLogger("diapredict.auth")

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
SESSION_TTL_HOURS = 24
_INIT_DONE_TARGETS: set[str] = set()


class AuthDatabaseError(RuntimeError):
    """Raised when the authentication database cannot be reached or initialized."""


def _database_url() -> str:
    url = os.getenv("DATABASE_URL", "").strip()
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://") :]
    return url


def is_postgres_enabled() -> bool:
    return bool(_database_url())


def _db_path() -> Path:
    override = os.getenv("DIAPREDICT_AUTH_DB", "").strip()
    p = Path(override) if override else (MODELS_DIR / "users.db")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _target_key() -> str:
    db_url = _database_url()
    if db_url:
        return "pg:" + hashlib.sha256(db_url.encode("utf-8")).hexdigest()[:16]
    return f"sqlite:{_db_path()}"


def _sql(query: str, use_pg: bool) -> str:
    return query.replace("?", "%s") if use_pg else query


def _pg_connect():
    try:
        import psycopg
        from psycopg.rows import dict_row
    except ImportError as exc:
        raise AuthDatabaseError("PostgreSQL driver (psycopg) is not installed.") from exc

    db_url = _database_url()
    try:
        return psycopg.connect(db_url, row_factory=dict_row, connect_timeout=10)
    except Exception as exc:
        logger.error("PostgreSQL authentication connection failed (%s).", type(exc).__name__)
        raise AuthDatabaseError("Authentication database is temporarily unavailable. Please try again later.") from exc


def init_auth_db() -> None:
    target = _target_key()
    if _database_url():
        try:
            with closing(_pg_connect()) as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS users (
                        id BIGSERIAL PRIMARY KEY,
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
                        user_id BIGINT NOT NULL REFERENCES users (id) ON DELETE CASCADE,
                        created_at_utc TEXT NOT NULL,
                        expires_at_utc TEXT NOT NULL,
                        revoked INTEGER NOT NULL DEFAULT 0
                    )
                    """
                )
                conn.commit()
        except AuthDatabaseError:
            raise
        except Exception as exc:
            logger.error("PostgreSQL auth schema initialization failed (%s).", type(exc).__name__)
            raise AuthDatabaseError("Authentication database initialization failed.") from exc
    else:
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
    _INIT_DONE_TARGETS.add(target)


def _connect() -> tuple[Any, bool]:
    target = _target_key()
    if target not in _INIT_DONE_TARGETS:
        init_auth_db()
    if _database_url():
        return _pg_connect(), True
    path = _db_path()
    conn = sqlite3.connect(path, timeout=10.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn, False


def _hash_password(password: str, salt_hex: str) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt_hex),
        200_000,
    ).hex()


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _user_dict(row: Any) -> dict:
    return {
        "id": int(row["id"]),
        "email": row["email"],
        "full_name": row["full_name"],
        "created_at_utc": row["created_at_utc"],
    }


def _create_session(conn: Any, user_id: int, use_pg: bool) -> str:
    token = secrets.token_urlsafe(32)
    now = datetime.now(timezone.utc)
    expires = now + timedelta(hours=SESSION_TTL_HOURS)
    conn.execute(
        _sql(
            "INSERT INTO sessions (token_hash, user_id, created_at_utc, expires_at_utc, revoked) VALUES (?, ?, ?, ?, 0)",
            use_pg,
        ),
        (_hash_token(token), user_id, now.isoformat(timespec="seconds"), expires.isoformat(timespec="seconds")),
    )
    return token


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

    conn, use_pg = _connect()
    try:
        with closing(conn):
            existing = conn.execute(
                _sql("SELECT id FROM users WHERE email = ?", use_pg),
                (clean_email,),
            ).fetchone()
            if existing is not None:
                raise FileExistsError("An account with this email already exists.")
            if use_pg:
                cur = conn.execute(
                    "INSERT INTO users (email, full_name, password_hash, salt, created_at_utc) "
                    "VALUES (%s, %s, %s, %s, %s) RETURNING id",
                    (clean_email, clean_name, pw_hash, salt_hex, now),
                )
                user_id = cur.fetchone()["id"]
            else:
                cur = conn.execute(
                    "INSERT INTO users (email, full_name, password_hash, salt, created_at_utc) VALUES (?, ?, ?, ?, ?)",
                    (clean_email, clean_name, pw_hash, salt_hex, now),
                )
                user_id = cur.lastrowid
            row = conn.execute(
                _sql("SELECT * FROM users WHERE id = ?", use_pg),
                (user_id,),
            ).fetchone()
            token = _create_session(conn, int(user_id), use_pg)
            conn.commit()
    except (FileExistsError, AuthDatabaseError):
        raise
    except Exception as exc:
        if "unique" in str(exc).lower():
            raise FileExistsError("An account with this email already exists.") from exc
        if use_pg:
            logger.error("PostgreSQL register_user failed (%s).", type(exc).__name__)
            raise AuthDatabaseError("Authentication database error during registration.") from exc
        raise
    return _user_dict(row), token


def authenticate_user(email: str, password: str) -> tuple[dict, str]:
    clean_email = email.strip().lower()
    conn, use_pg = _connect()
    try:
        with closing(conn):
            row = conn.execute(
                _sql("SELECT * FROM users WHERE email = ?", use_pg),
                (clean_email,),
            ).fetchone()
            if row is None:
                raise PermissionError("Invalid email or password.")
            candidate = _hash_password(password, row["salt"])
            if not hmac.compare_digest(candidate, row["password_hash"]):
                raise PermissionError("Invalid email or password.")
            token = _create_session(conn, int(row["id"]), use_pg)
            conn.commit()
    except (PermissionError, AuthDatabaseError):
        raise
    except Exception as exc:
        if use_pg:
            logger.error("PostgreSQL authenticate_user failed (%s).", type(exc).__name__)
            raise AuthDatabaseError("Authentication database error during login.") from exc
        raise
    return _user_dict(row), token


def get_user_by_token(token: str) -> dict | None:
    if not token:
        return None
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    conn, use_pg = _connect()
    try:
        with closing(conn):
            row = conn.execute(
                _sql(
                    """
                    SELECT u.* FROM sessions s
                    JOIN users u ON u.id = s.user_id
                    WHERE s.token_hash = ? AND s.revoked = 0 AND s.expires_at_utc > ?
                    """,
                    use_pg,
                ),
                (_hash_token(token), now_iso),
            ).fetchone()
    except AuthDatabaseError:
        raise
    except Exception as exc:
        if use_pg:
            logger.error("PostgreSQL get_user_by_token failed (%s).", type(exc).__name__)
            raise AuthDatabaseError("Authentication database error during session lookup.") from exc
        raise
    return _user_dict(row) if row is not None else None


def revoke_token(token: str) -> None:
    if not token:
        return
    conn, use_pg = _connect()
    try:
        with closing(conn):
            conn.execute(
                _sql("UPDATE sessions SET revoked = 1 WHERE token_hash = ?", use_pg),
                (_hash_token(token),),
            )
            conn.commit()
    except AuthDatabaseError:
        raise
    except Exception as exc:
        if use_pg:
            logger.error("PostgreSQL revoke_token failed (%s).", type(exc).__name__)
            raise AuthDatabaseError("Authentication database error during logout.") from exc
        raise
