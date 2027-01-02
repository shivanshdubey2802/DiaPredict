"""FastAPI application entrypoint for DiaPredict."""
from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from src.config import DATA_PATH, FEATURES, PROJECT_ROOT, TARGET
from src.predict import load_all_models
from src.preprocessing import dataset_sha256, feature_ranges, load_data, split_data
from src.train import ensure_models, read_training_report

from .agent_routes import agent_router
from .auth import AuthDatabaseError, init_auth_db
from .auth_routes import auth_router
from .routes import router
from .vision_routes import vision_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("diapredict.api")


def empty_assets() -> dict:
    """Clean initial state with no preloaded dataset or trained models."""
    return {
        "df": None,
        "dataset_id": None,
        "dataset_name": None,
        "source_file": None,
        "dataset_sha256": None,
        "features": [],
        "target": TARGET,
        "is_sample": False,
        "uploaded_at_utc": None,
        "activated_at_utc": None,
        "models": {},
        "X_train": None,
        "X_test": None,
        "y_train": None,
        "y_test": None,
        "report": None,
        "ranges": {},
        "cache": {},
    }


def load_assets() -> dict:
    df = load_data()
    ensure_models()
    models = load_all_models()
    X_train, X_test, y_train, y_test = split_data(df)
    report = read_training_report()
    ds_sha = dataset_sha256()
    return {
        "df": df,
        "dataset_id": f"ds-{ds_sha[:12]}",
        "dataset_name": "Pima Indians Diabetes Database (NIDDK)",
        "source_file": str(DATA_PATH.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "dataset_sha256": ds_sha,
        "features": list(FEATURES),
        "target": TARGET,
        "is_sample": True,
        "uploaded_at_utc": None,
        "activated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "models": models,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "report": report,
        "ranges": feature_ranges(df),
        "cache": {},
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.startup_phase = "starting"
    try:
        init_auth_db()
    except AuthDatabaseError as exc:
        logger.warning("Auth database initialization deferred: %s", exc)
    if os.getenv("DIAPREDICT_PRELOAD_SAMPLE", "0") == "1":
        app.state.assets = load_assets()
    elif (
        os.getenv("DIAPREDICT_PRELOAD_BRFSS", "0") == "1"
        or (os.getenv("RENDER", "").lower() == "true" and not os.getenv("PYTEST_CURRENT_TEST"))
    ):
        try:
            from src import brfss

            app.state.assets = brfss.populate_brfss_state(empty_assets(), feature_ranges)
            logger.info(
                "Preloaded BRFSS dataset (%s) with %d models.",
                app.state.assets.get("dataset_id"),
                len(app.state.assets.get("models") or {}),
            )
        except Exception as exc:
            logger.warning("BRFSS startup preload skipped (%s); starting with empty state.", exc)
            app.state.assets = empty_assets()
    else:
        app.state.assets = empty_assets()
    app.state.startup_phase = "ready"
    yield


app = FastAPI(
    title="DiaPredict Research API",
    description="Explainable Diabetes Risk Prediction & Health Analytics REST API",
    version="2.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def timing_middleware(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    logger.info("%s %s -> %s (%.1f ms)", request.method, request.url.path, response.status_code, elapsed_ms)
    return response

raw_origins = os.getenv(
    "CORS_ORIGINS",
    "https://diapredict-health-analytics.vercel.app,http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173",
)
allowed_origins = [o.strip() for o in raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)
app.include_router(router)
app.include_router(vision_router)
app.include_router(agent_router)
