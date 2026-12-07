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

