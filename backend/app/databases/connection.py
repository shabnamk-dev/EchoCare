"""MongoDB connection management for EchoCare (local MongoDB and MongoDB Atlas)."""

from __future__ import annotations

import certifi
from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.database import Database

from app.config import settings


def _build_mongo_client() -> MongoClient:
    """Create MongoClient with Atlas CA bundle when TLS/SRV is enabled."""
    url = (settings.MONGODB_URL or "").strip() or "mongodb://127.0.0.1:27017/"
    kwargs: dict[str, object] = {"serverSelectionTimeoutMS": 5000}
    lowered = url.lower()
    if lowered.startswith("mongodb+srv://") or "tls=true" in lowered or "ssl=true" in lowered:
        kwargs["tlsCAFile"] = certifi.where()
    return MongoClient(url, **kwargs)


client = _build_mongo_client()
db: Database = client[settings.DATABASE_NAME]


def get_database() -> Database:
    """Return the active MongoDB database instance."""
    return db


def check_database_connection() -> bool:
    """Ping MongoDB and raise on connectivity failure."""
    client.admin.command("ping")
    return True


def ensure_database_indexes(database: Database | None = None) -> None:
    """Create indexes for recordings, emotion_results, emotion_segments, and journal."""
    target_db = database if database is not None else db
    target_db["recordings"].create_index([("created_at", DESCENDING)])
    target_db["emotion_results"].create_index([("recording_id", ASCENDING)], unique=True)
    target_db["emotion_results"].create_index([("created_at", DESCENDING)])
    target_db["emotion_segments"].create_index(
        [("recording_id", ASCENDING), ("segment_index", ASCENDING)],
        unique=True,
    )
    target_db["journal"].create_index([("created_at", DESCENDING)])
