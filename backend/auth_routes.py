"""FastAPI authentication endpoints for DiaPredict."""
from __future__ import annotations

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

from .auth import AuthDatabaseError, authenticate_user, get_user_by_token, register_user, revoke_token

auth_router = APIRouter(prefix="/api/auth", tags=["auth"])


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=200)
    password: str = Field(..., min_length=1, max_length=200)
    full_name: str = Field(..., min_length=1, max_length=120)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=200)
    password: str = Field(..., min_length=1, max_length=200)


def _extract_bearer(authorization: str | None) -> str:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Authentication required.")
    return authorization.split(" ", 1)[1].strip()


@auth_router.post("/register")
def register(body: RegisterRequest):
    try:
        user, token = register_user(body.email, body.password, body.full_name)
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except AuthDatabaseError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"user": user, "access_token": token, "token_type": "bearer"}


@auth_router.post("/login")
def login(body: LoginRequest):
    try:
        user, token = authenticate_user(body.email, body.password)
    except PermissionError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    except AuthDatabaseError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"user": user, "access_token": token, "token_type": "bearer"}


@auth_router.get("/me")
def me(authorization: str | None = Header(None)):
    token = _extract_bearer(authorization)
    try:
        user = get_user_by_token(token)
    except AuthDatabaseError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if user is None:
        raise HTTPException(status_code=401, detail="Invalid or expired session token.")
    return {"user": user}


@auth_router.post("/logout")
def logout(authorization: str | None = Header(None)):
    token = _extract_bearer(authorization)
    try:
        revoke_token(token)
    except AuthDatabaseError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"logged_out": True}
