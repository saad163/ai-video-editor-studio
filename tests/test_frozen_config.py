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
