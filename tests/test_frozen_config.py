import importlib
import sys
from pathlib import Path

import utils.config as cfg_mod


def test_frozen_config_paths_and_whisper_model_env(monkeypatch, tmp_path):
    fake_exe = tmp_path / "dist" / "AI Video Editor Studio.exe"
    fake_exe.parent.mkdir(parents=True, exist_ok=True)
    fake_meipass = tmp_path / "dist" / "_internal"
    fake_meipass.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_exe))
    monkeypatch.setattr(sys, "_MEIPASS", str(fake_meipass), raising=False)
    monkeypatch.delenv("WHISPER_MODEL_SIZE", raising=False)
    monkeypatch.setenv("WHISPER_MODEL", "medium")
    monkeypatch.delenv("TEMP_DIR", raising=False)
    monkeypatch.delenv("OUTPUT_DIR", raising=False)

    reloaded = importlib.reload(cfg_mod)
    try:
        reloaded.get_config.cache_clear()
        cfg = reloaded.get_config()
        assert cfg.project_root == fake_exe.parent.resolve()
        assert cfg.bundle_dir == fake_meipass.resolve()
        assert cfg.db_path == fake_exe.parent.resolve() / "database" / "app.db"
        assert cfg.temp_dir == fake_exe.parent.resolve() / "temp"
        assert cfg.output_dir == fake_exe.parent.resolve() / "output"
        assert cfg.whisper_model_size == "medium"
    finally:
        monkeypatch.delattr(sys, "frozen", raising=False)
        monkeypatch.delattr(sys, "_MEIPASS", raising=False)
        importlib.reload(cfg_mod)
        cfg_mod.get_config.cache_clear()


def test_subtitle_engine_caches_translation_between_ass_and_srt(tmp_path, monkeypatch):
    from services.subtitle_engine import SubtitleEngine
    from services.transcriber import TranscriptionResult, TranscriptionSegment

    calls = {"count": 0}

    def fake_translate(segments, gemini_api_key=None, source_language="ur", audio_path=None, progress_cb=None):
        calls["count"] += 1
        return [
            TranscriptionSegment(start=s.start, end=s.end, text="Translated English line")
            for s in segments
        ]

    monkeypatch.setattr("services.subtitle_engine.translate_and_sanitize_to_english", fake_translate)

    res = TranscriptionResult(
        audio_path=tmp_path / "dummy.mp3",
        audio_hash="abc",
        language="ur",
        full_text="یہ ٹیسٹ ہے",
        segments=[TranscriptionSegment(start=0.0, end=2.0, text="یہ ٹیسٹ ہے")],
        model_used="small",
        elapsed_seconds=1.0,
    )
    engine = SubtitleEngine(ensure_english=True)
    ass_path = tmp_path / "out.ass"
    srt_path = tmp_path / "out.srt"

    engine.generate_ass(res, ass_path)
    engine.generate_srt(res, srt_path)

    assert calls["count"] == 1
    assert ass_path.exists()
    assert srt_path.exists()


def test_gemini_resolver_filters_non_text_models():
    from services.gemini_resolver import is_valid_text_vision_model

    assert is_valid_text_vision_model("gemini-3-flash-preview") is True
    assert is_valid_text_vision_model("gemini-3-pro-image") is False
    assert is_valid_text_vision_model("gemini-robotics-er-2-preview") is False
    assert is_valid_text_vision_model("gemini-2.5-computer-use-preview-10-2025") is False


def test_flushing_file_handler_writes_immediately(tmp_path):
    import logging
    from utils.config import _FlushingFileHandler

    log_file = tmp_path / "logs" / "app.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    handler = _FlushingFileHandler(log_file, encoding="utf-8")
    test_logger = logging.getLogger("test_flush_logger")
    test_logger.setLevel(logging.INFO)
    test_logger.addHandler(handler)
    try:
        test_logger.info("Immediate crash-safe entry")
        content = log_file.read_text(encoding="utf-8")
        assert "Immediate crash-safe entry" in content
    finally:
        test_logger.removeHandler(handler)
        handler.close()


def test_video_render_worker_emit_video_progress(tmp_path):
    from ui.workers.video_worker import VideoRenderWorker

    worker = VideoRenderWorker(
        audio_path=tmp_path / "a.mp3",
        images_dir=tmp_path,
        videos_path=tmp_path,
        output_path=tmp_path / "out.mp4",
    )
    received = []
    worker.render_progress.connect(received.append)
    worker._emit_video_progress(2)
    worker._emit_video_progress(150)
    assert received == [2, 100]


def test_subtitle_sanitize_preserves_short_cue_timestamps():
    from services.subtitle_engine import _sanitize_segment_list
    from services.transcriber import TranscriptionSegment

    segs = [
        TranscriptionSegment(start=1.0, end=1.08, text="Hello"),
        TranscriptionSegment(start=1.10, end=1.40, text="world"),
    ]
    cleaned = _sanitize_segment_list(segs)
    assert len(cleaned) == 2
    assert cleaned[0].start == 1.0
    assert cleaned[0].end == 1.08
    assert cleaned[1].start == 1.10


def test_db_transcription_cache_checks_model_and_pipeline_version(tmp_path, monkeypatch):
    import database.db as db_mod
    monkeypatch.setattr(db_mod, "_get_db_path", lambda: tmp_path / "cache_test.db")
    db_mod.init_db()
    pid = db_mod.create_project("cache_test", "template_1")

    db_mod.insert_transcription(
        pid, "hash_xyz", "hello world", "[]",
        language="en", model_used="small", task="transcribe", pipeline_version="v1",
    )
    assert db_mod.get_cached_transcription("hash_xyz", task="transcribe", model_used="medium", pipeline_version="v2") is None
    assert db_mod.get_cached_transcription("hash_xyz", task="transcribe", model_used="small", pipeline_version="v1") is not None


def test_gemini_translation_rejects_duplicate_ids_and_retries_missing(monkeypatch):
    from types import SimpleNamespace
    from services.subtitle_engine import _translate_segments_with_gemini
    from services.transcriber import TranscriptionSegment

    segs = [
        TranscriptionSegment(start=0.0, end=1.0, text="پہلا جملہ"),
        TranscriptionSegment(start=1.0, end=2.0, text="دوسرا جملہ"),
    ]
    calls = {"n": 0}

    def fake_gen(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            # Missing index 1 -> triggers bounded 1-time retry for index 1 only
            return SimpleNamespace(text='[{"i": 0, "start": 0.0, "end": 1.0, "text": "First sentence"}]'), "gemini-3-flash-preview"
        return SimpleNamespace(text='[{"i": 1, "text": "Second sentence"}]'), "gemini-3-flash-preview"

    monkeypatch.setattr("services.gemini_resolver.generate_content_with_fallback", fake_gen)
    out = _translate_segments_with_gemini(segs, api_key="AIzaDummyKey1234567890", source_language="ur")
    assert calls["n"] == 2
    assert [s.text for s in out] == ["First sentence", "Second sentence"]
    assert out[0].start == 0.0 and out[1].end == 2.0

