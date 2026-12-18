"""Integration tests for FastAPI endpoints, MongoDB persistence, validation, and safe deletion."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import settings  # noqa: E402
from app.databases.connection import check_database_connection, client  # noqa: E402
from app.databases.repository import EchoCareRepository  # noqa: E402
from app.main import app  # noqa: E402
from app.ml.cnn_model import train_cnn_model  # noqa: E402
from app.ml.constants import CNN_TARGET_FRAMES, N_MELS, TARGET_EMOTIONS, TARGET_SAMPLE_RATE  # noqa: E402
from app.ml.emosense import EmoSenseEngine  # noqa: E402
from app.ml.features import get_svm_feature_names  # noqa: E402
from app.ml.svm_model import train_svm_model  # noqa: E402
from app.routes.analysis import get_emosense_engine, get_repository  # noqa: E402


def _make_wav_bytes(duration_sec: float = 3.2, freq_hz: float = 240.0) -> bytes:
    sr = TARGET_SAMPLE_RATE
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    wave = (0.3 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, wave, sr, format="WAV")
    buf.seek(0)
    return buf.read()


@pytest.fixture()
def test_db():
    """Provide an isolated MongoDB test database and clean it up after each test."""
    check_database_connection()
    db_name = "echocare_pytest_db"
    database = client[db_name]
    yield database
    client.drop_database(db_name)


@pytest.fixture()
def temp_trained_engine(tmp_path: Path) -> EmoSenseEngine:
    """Create temporary SVM and CNN artifacts in tmp_path for API workflow testing."""
    rng = np.random.default_rng(7)
    feat_dim = len(get_svm_feature_names())

    def make_split(n: int):
        sx, cx, y = [], [], []
        for i in range(n):
            c = i % len(TARGET_EMOTIONS)
            sx.append(np.full(feat_dim, float(c), dtype=np.float32) + rng.normal(0, 0.2, feat_dim).astype(np.float32))
            cx.append(np.full((1, N_MELS, CNN_TARGET_FRAMES), float(c) * 0.3, dtype=np.float32) + rng.normal(0, 0.1, (1, N_MELS, CNN_TARGET_FRAMES)).astype(np.float32))
            y.append(TARGET_EMOTIONS[c])
        return np.stack(sx), np.stack(cx), np.array(y)

    sx_tr, cx_tr, y_tr = make_split(24)
    sx_va, cx_va, y_va = make_split(12)
    sx_te, cx_te, y_te = make_split(12)

    svm_path = tmp_path / "svm.joblib"
    svm_meta = tmp_path / "svm.json"
    cnn_path = tmp_path / "cnn.pt"
    cnn_meta = tmp_path / "cnn.json"
    reports = tmp_path / "reports"

    train_svm_model(sx_tr, y_tr, sx_va, y_va, sx_te, y_te, svm_path, svm_meta, reports, c_candidates=(1.0,))
    train_cnn_model(cx_tr, y_tr, cx_va, y_va, cx_te, y_te, cnn_path, cnn_meta, reports, epochs=2, batch_size=12)

    return EmoSenseEngine(
        svm_model_path=svm_path,
        svm_metadata_path=svm_meta,
        cnn_model_path=cnn_path,
        cnn_metadata_path=cnn_meta,
    )


def test_root_and_health_endpoints() -> None:
    with TestClient(app) as client_http:
        res_root = client_http.get("/")
        assert res_root.status_code == 200
        assert res_root.json()["status"] == "Running"

        res_health = client_http.get("/health")
        assert res_health.status_code == 200
        payload = res_health.json()
        assert payload["status"] == "healthy"
        assert payload["database"] == "connected"


def test_invalid_upload_and_missing_models_rejected_honestly(test_db, tmp_path: Path, monkeypatch) -> None:
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    monkeypatch.setattr(settings, "UPLOAD_DIR", upload_dir)

    untrained_engine = EmoSenseEngine(
        svm_model_path=tmp_path / "no_svm.joblib",
        svm_metadata_path=tmp_path / "no_svm.json",
        cnn_model_path=tmp_path / "no_cnn.pt",
        cnn_metadata_path=tmp_path / "no_cnn.json",
    )

    app.dependency_overrides[get_emosense_engine] = lambda: untrained_engine
    app.dependency_overrides[get_repository] = lambda: EchoCareRepository(test_db)

    try:
        with TestClient(app) as client_http:
            # 1. Invalid extension rejected
            res_bad_ext = client_http.post(
                "/api/analyze",
                files={"file": ("script.txt", b"hello world", "text/plain")},
            )
            assert res_bad_ext.status_code == 400

            # 2. Corrupted wav rejected
            res_corrupt = client_http.post(
                "/api/analyze",
                files={"file": ("fake.wav", b"not-real-wav-data", "audio/wav")},
            )
            assert res_corrupt.status_code == 400

            # 2b. Silent wav rejected
            buf_silent = io.BytesIO()
            sf.write(buf_silent, np.zeros(TARGET_SAMPLE_RATE * 2, dtype=np.float32), TARGET_SAMPLE_RATE, format="WAV")
            buf_silent.seek(0)
            res_silent = client_http.post(
                "/api/analyze",
                files={"file": ("silent.wav", buf_silent, "audio/wav")},
            )
            assert res_silent.status_code == 400
            assert "silent" in res_silent.json()["detail"].lower()

            # 3. Valid wav when models are missing returns honest 503 (never fake predictions)
            wav_bytes = _make_wav_bytes(2.0)
            res_untrained = client_http.post(
                "/api/analyze",
                files={"file": ("voice.wav", wav_bytes, "audio/wav")},
            )
            assert res_untrained.status_code == 503
            assert "not available" in res_untrained.json()["detail"].lower()

            # Verify no orphaned upload files left behind
            assert list(upload_dir.iterdir()) == []
    finally:
        app.dependency_overrides.clear()


def test_full_analyze_history_audio_and_cascade_delete(
    test_db, temp_trained_engine: EmoSenseEngine, tmp_path: Path, monkeypatch
) -> None:
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    monkeypatch.setattr(settings, "UPLOAD_DIR", upload_dir)

    repo = EchoCareRepository(test_db)
    app.dependency_overrides[get_emosense_engine] = lambda: temp_trained_engine
    app.dependency_overrides[get_repository] = lambda: repo

    try:
        with TestClient(app) as client_http:
            wav_bytes = _make_wav_bytes(duration_sec=4.0)
            res_analyze = client_http.post(
                "/api/analyze",
                files={"file": ("../../traversal_attempt.wav", wav_bytes, "audio/wav")},
                data={"title": "Morning Check-In", "source_type": "recording", "notes": "Testing flow"},
            )
            assert res_analyze.status_code == 200
            body = res_analyze.json()

            rec_id = body["recording"]["recording_id"]
            assert body["recording"]["title"] == "Morning Check-In"
            assert body["analysis"]["segment_count"] >= 2
            assert body["analysis"]["svm_summary"]["model"] == "SVM"
            assert body["analysis"]["cnn_summary"]["model"] == "CNN"

            # Verify uploaded file exists inside upload_dir under UUID name (not traversal name)
            stored_files = list(upload_dir.iterdir())
            assert len(stored_files) == 1
            assert stored_files[0].name == f"{rec_id}.wav"

            # History listing
            res_hist = client_http.get("/api/history")
            assert res_hist.status_code == 200
            assert res_hist.json()["total"] == 1
            assert res_hist.json()["items"][0]["recording_id"] == rec_id

            # Detail lookup
            res_detail = client_http.get(f"/api/history/{rec_id}")
            assert res_detail.status_code == 200
            assert len(res_detail.json()["analysis"]["segments"]) == body["analysis"]["segment_count"]

            # Audio playback stream
            res_audio = client_http.get(f"/api/history/{rec_id}/audio")
            assert res_audio.status_code == 200
            assert len(res_audio.content) == len(wav_bytes)

            # Journal CRUD
            res_j_create = client_http.post(
                "/api/journal",
                json={"title": "Reflection", "reflection_text": "Feeling grounded.", "recording_id": rec_id},
            )
            assert res_j_create.status_code == 201
            entry_id = res_j_create.json()["entry_id"]

            res_j_list = client_http.get("/api/journal")
            assert res_j_list.status_code == 200
            assert len(res_j_list.json()) == 1

            # Safe cascade delete removes audio file AND MongoDB records
            res_del = client_http.delete(f"/api/history/{rec_id}")
            assert res_del.status_code == 200
            assert list(upload_dir.iterdir()) == []
            assert test_db["recordings"].count_documents({"recording_id": rec_id}) == 0
            assert test_db["emotion_results"].count_documents({"recording_id": rec_id}) == 0
            assert test_db["emotion_segments"].count_documents({"recording_id": rec_id}) == 0

            # Deleted ID returns 404
            assert client_http.get(f"/api/history/{rec_id}").status_code == 404

            # Clean up journal entry
            assert client_http.delete(f"/api/journal/{entry_id}").status_code == 200
    finally:
        app.dependency_overrides.clear()


def test_api_status_health_and_analyze_under_svm_only_pytorch_fallback(
    test_db, temp_trained_engine: EmoSenseEngine, tmp_path: Path, monkeypatch
) -> None:
    import builtins

    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    monkeypatch.setattr(settings, "UPLOAD_DIR", upload_dir)

    real_import = builtins.__import__

    def import_without_torch(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "torch" or name.startswith("torch."):
            raise ModuleNotFoundError("No module named 'torch'", name="torch")
        return real_import(name, globals, locals, fromlist, level)

    svm_path = temp_trained_engine.svm.model_path
    svm_meta = temp_trained_engine.svm.metadata_path
    cnn_path = temp_trained_engine._cnn_model_path
    cnn_meta = temp_trained_engine._cnn_metadata_path

    # 1. Dual-model API check
    repo = EchoCareRepository(test_db)
    app.dependency_overrides[get_emosense_engine] = lambda: temp_trained_engine
    app.dependency_overrides[get_repository] = lambda: repo
    try:
        with TestClient(app) as client_http:
            h_both = client_http.get("/health").json()
            s_both = client_http.get("/api/models/status").json()
            assert h_both["models"] == {"svm_ready": True, "cnn_ready": True, "any_ready": True}
            assert s_both["both_ready"] is True
    finally:
        app.dependency_overrides.clear()

    # 2. PyTorch unavailable + CNN checkpoint present -> SVM-only API still operational
    with monkeypatch.context() as mp:
        mp.setattr(builtins, "__import__", import_without_torch)
        svm_only_engine = EmoSenseEngine(svm_path, svm_meta, cnn_path, cnn_meta)

    app.dependency_overrides[get_emosense_engine] = lambda: svm_only_engine
    app.dependency_overrides[get_repository] = lambda: repo
    try:
        with TestClient(app) as client_http:
            h_svm = client_http.get("/health").json()
            s_svm = client_http.get("/api/models/status").json()
            assert h_svm["status"] == "healthy"
            assert h_svm["models"] == {"svm_ready": True, "cnn_ready": False, "any_ready": True}
            assert s_svm["any_ready"] is True
            assert s_svm["both_ready"] is False
            assert s_svm["svm"]["available"] is True
            assert s_svm["cnn"]["available"] is False

            wav_bytes = _make_wav_bytes(duration_sec=2.8)
            res = client_http.post(
                "/api/analyze",
                files={"file": ("svm_only.wav", wav_bytes, "audio/wav")},
                data={"title": "SVM Only Fallback"},
            )
            assert res.status_code == 200, res.text
            body = res.json()
            assert body["analysis"]["svm_summary"]["model"] == "SVM"
            assert body["analysis"]["cnn_summary"] is None
            assert body["analysis"]["model_comparison"]["both_available"] is False

            rec_id = body["recording"]["recording_id"]
            assert client_http.delete(f"/api/history/{rec_id}").status_code == 200
    finally:
        app.dependency_overrides.clear()
