"""FastAPI application entry point for EchoCare."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.databases.connection import check_database_connection, ensure_database_indexes
from app.ml.emosense import EmoSenseEngine
from app.routes.analysis import get_emosense_engine, router as analysis_router
from app.routes.history import router as history_router
from app.routes.journal import router as journal_router


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize database indexes safely without blocking startup if DB is offline."""
    try:
        check_database_connection()
        ensure_database_indexes()
    except Exception:
        pass
    yield


app = FastAPI(
    title="EchoCare API",
    description=(
        "AI-Powered Speech Emotion Recognition and Vocal Wellbeing Platform "
        "(EmoSense SVM & CNN + MoodMirror Timeline)."
    ),
    version=settings.APP_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

app.include_router(analysis_router)
app.include_router(history_router)
app.include_router(journal_router)


@app.get("/", tags=["System"])
def home(
    engine: Annotated[EmoSenseEngine, Depends(get_emosense_engine)],
) -> dict:
    """Service welcome and API overview."""
    model_status = engine.get_status()
    return {
        "message": "Welcome to EchoCare!",
        "status": "Running",
        "version": settings.APP_VERSION,
        "environment": settings.ENVIRONMENT,
        "models_ready": model_status["any_ready"],
        "docs_url": "/docs",
    }


@app.get("/health", tags=["System"])
def health_check(
    engine: Annotated[EmoSenseEngine, Depends(get_emosense_engine)],
) -> dict:
    """Check MongoDB connectivity and EmoSense model readiness."""
    model_status = engine.get_status()
    try:
        check_database_connection()
        return {
            "status": "healthy",
            "database": "connected",
            "models": {
                "svm_ready": model_status["svm"]["available"],
                "cnn_ready": model_status["cnn"]["available"],
                "any_ready": model_status["any_ready"],
            },
        }
    except Exception as error:
        return {
            "status": "unhealthy",
            "database": "disconnected",
            "error": str(error),
            "models": {
                "svm_ready": model_status["svm"]["available"],
                "cnn_ready": model_status["cnn"]["available"],
                "any_ready": model_status["any_ready"],
            },
        }
