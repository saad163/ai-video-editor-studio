import types
from pathlib import Path
from unittest.mock import MagicMock, patch

from utils.hardware import detect_hardware, _probe_ffmpeg_encoder


def test_hardware_detection_caches_profile_and_probes_encoders(monkeypatch):
    import utils.hardware as hw_mod
    hw_mod._CACHED_PROFILE = None

    monkeypatch.setattr(hw_mod, "_detect_cuda", lambda: (True, 1))
    monkeypatch.setattr(hw_mod, "_detect_nvidia_gpu_info", lambda: ("NVIDIA GeForce RTX 2070", 8192))
    monkeypatch.setattr(hw_mod, "_probe_ffmpeg_encoder", lambda ff, enc, out: enc == "h264_nvenc")
    monkeypatch.setattr(
        hw_mod.subprocess,
        "run",
        lambda *a, **kw: types.SimpleNamespace(returncode=0, stdout="h264_nvenc h264_qsv libx264"),
    )

    p1 = detect_hardware(ffmpeg_bin="ffmpeg", compute_device_pref="auto", force_refresh=True)
    assert p1.cuda_available is True
    assert p1.nvenc_functional is True
    assert p1.selected_encoder == "h264_nvenc"
    assert p1.whisper_device == "cuda"
    assert p1.whisper_compute_type == "float16"

    # Second call returns cached profile without re-probing
    p2 = detect_hardware(ffmpeg_bin="ffmpeg", compute_device_pref="auto", force_refresh=False)
    assert p2 is p1
    hw_mod._CACHED_PROFILE = None


def test_hardware_detection_intel_qsv_fallback_to_libx264(monkeypatch):
    import utils.hardware as hw_mod
    hw_mod._CACHED_PROFILE = None

    monkeypatch.setattr(hw_mod, "_detect_cuda", lambda: (False, 0))
    monkeypatch.setattr(hw_mod, "_detect_nvidia_gpu_info", lambda: ("Integrated / CPU", 0))
    monkeypatch.setattr(hw_mod, "_probe_ffmpeg_encoder", lambda ff, enc, out: enc == "h264_qsv")
    monkeypatch.setattr(
        hw_mod.subprocess,
        "run",
        lambda *a, **kw: types.SimpleNamespace(returncode=0, stdout="h264_qsv libx264"),
    )

    p = detect_hardware(ffmpeg_bin="ffmpeg", compute_device_pref="auto", force_refresh=True)
    assert p.cuda_available is False
    assert p.nvenc_functional is False
    assert p.qsv_functional is True
    assert p.selected_encoder == "libx264"
    assert p.whisper_device == "cpu"
    assert p.whisper_compute_type == "int8"
    hw_mod._CACHED_PROFILE = None


def test_whisper_cuda_init_failure_falls_back_to_cpu(tmp_path, monkeypatch):
    import services.transcriber as tr_mod
    tr_mod._WHISPER_MODEL_POOL.clear()

    monkeypatch.setenv("TEMP_DIR", str(tmp_path / "temp"))
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "output"))
    from utils.config import reload_config
    reload_config()

    monkeypatch.setattr(tr_mod, "_resolve_device_and_compute_type", lambda pref: ("cuda", "float16"))

    calls = []

    def fake_whisper_model(model_size, device="cpu", compute_type="int8", **kwargs):
        calls.append((model_size, device, compute_type, kwargs.get("download_root")))
        if device == "cuda":
            raise RuntimeError("CUDA cublas64_12.dll missing")
        return MagicMock()

    fake_fw = types.SimpleNamespace(WhisperModel=fake_whisper_model)
    monkeypatch.setitem(__import__("sys").modules, "faster_whisper", fake_fw)

    svc = tr_mod.TranscriptionService(model_size="medium", compute_device="auto")
    svc._load_model()

    assert svc._device == "cpu"
    assert svc._compute_type == "int8"
    assert any(c[1] == "cpu" for c in calls)
    tr_mod._WHISPER_MODEL_POOL.clear()


def test_whisper_model_env_switch_small_to_medium(monkeypatch):
    from utils.config import get_config

    monkeypatch.delenv("WHISPER_MODEL_SIZE", raising=False)
    monkeypatch.setenv("WHISPER_MODEL", "small")
    get_config.cache_clear()
    assert get_config().whisper_model_size == "small"

    monkeypatch.setenv("WHISPER_MODEL", "medium")
    get_config.cache_clear()
    assert get_config().whisper_model_size == "medium"
    get_config.cache_clear()


def test_gemini_resolver_403_fails_fast_without_probing_all_models(monkeypatch):
    import google.generativeai as genai
    from services.gemini_resolver import generate_content_with_fallback

    calls = {"n": 0}

    class FakeModel:
        def __init__(self, *a, **kw):
            pass

        def generate_content(self, *a, **kw):
            calls["n"] += 1
            raise RuntimeError("403 Received http2 header with status: 403")

    monkeypatch.setattr(genai, "configure", lambda **kw: None)
    monkeypatch.setattr(genai, "GenerativeModel", FakeModel)
    try:
        generate_content_with_fallback("AIzaFakeKey123", "hello")
        assert False, "Expected RuntimeError"
    except RuntimeError as exc:
        assert "403" in str(exc)
    assert calls["n"] == 1
