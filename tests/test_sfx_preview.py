"""
Regression Tests — Sound Effect & Transition Audio Preview
==========================================================
Covers:
  - SFXPreviewBar initialization, Play / Stop / Replay, single-stream non-overlapping playback
  - Separation of preview vs explicit selection (previewing never checks/overwrites selection)
  - Preview volume (0-100%, mute, Match Project Vol) independent of project render SFX volume
  - Missing, empty, unsupported, and corrupted WAV error handling
  - Frozen bundle asset path resolution & paths with spaces
  - Coordination with InterviewSelectorDialog & render start
"""

from pathlib import Path
from unittest.mock import patch

from PySide6.QtMultimedia import QMediaPlayer

from services.sfx_manager import (
    CURATED_SFX_CATALOG,
    SFXManager,
    get_sfx_duration_sec,
    validate_sfx_file,
)
from ui.widgets.sfx_preview_panel import SFXPreviewBar


def test_sfx_preview_bar_play_stop_replay_and_single_stream(qapp):
    """Verify Play, Stop, Replay, switching sounds, and EndOfMedia reset."""
    mgr = SFXManager()
    p1 = mgr.get_sfx_path("whoosh_fast")
    p2 = mgr.get_sfx_path("whoosh_deep")
    assert p1 is not None and p1.is_file()
    assert p2 is not None and p2.is_file()

    bar = SFXPreviewBar()
    assert bar.preview_sfx("whoosh_fast", "Fast Whoosh", p1, auto_play=True) is True
    assert bar._current_sfx_id == "whoosh_fast"
    assert bar._current_duration_sec > 0.1
    assert bar.btn_stop.isEnabled() is True

    # Switching to second sound immediately stops first and loads second
    assert bar.preview_sfx("whoosh_deep", "Deep Swoosh", p2, auto_play=True) is True
    assert bar._current_sfx_id == "whoosh_deep"

    # EndOfMedia resets state; replay works cleanly
    bar._on_media_status_changed(QMediaPlayer.MediaStatus.EndOfMedia)
    assert bar.progress_bar.value() == 0
    bar.replay()
    bar.stop()
    assert bar.progress_bar.value() == 0
    bar.close()


def test_preview_does_not_auto_select_and_volume_is_independent(qapp):
    """
    Previewing an unchecked SFX must NOT check it or overwrite existing selection.
    Adjusting preview volume must NOT change project render SFX volume.
    Explicitly clicking Select applies it cleanly.
    """
    from ui.views.studio_view import StudioView

    view = StudioView()
    # Select only whoosh_fast; uncheck whoosh_deep
    view.set_selected_sfx_ids(["whoosh_fast"])
    view.slider_sfx_vol.setValue(35)
    assert view.get_selected_sfx_ids() == ["whoosh_fast"]

    # Preview whoosh_deep -> selection MUST stay ["whoosh_fast"]!
    view._preview_sfx_by_id("whoosh_deep")
    assert view.get_selected_sfx_ids() == ["whoosh_fast"]
    assert view._sfx_checkboxes["whoosh_deep"].isChecked() is False

    # Change preview volume & mute -> project slider_sfx_vol MUST stay 35%!
    view.sfx_preview_bar.slider_preview_vol.setValue(90)
    view.sfx_preview_bar.btn_mute.setChecked(True)
    view.sfx_preview_bar._toggle_mute(True)
    assert view.slider_sfx_vol.value() == 35

    # Match Project Vol copies 35% into preview slider without altering project slider
    view.sfx_preview_bar._match_project_volume()
    assert view.sfx_preview_bar.slider_preview_vol.value() == 35
    assert view.slider_sfx_vol.value() == 35

    # Explicit select applies whoosh_deep
    view.sfx_preview_bar.btn_apply_selected.click()
    assert "whoosh_deep" in view.get_selected_sfx_ids()
    assert "whoosh_fast" in view.get_selected_sfx_ids()

    # Opening Interview Selector Dialog stops preview playback
    view.sfx_preview_bar._is_playing = True
    with patch.object(view.sfx_preview_bar, "stop") as mock_stop, \
         patch("ui.views.studio_view.QMessageBox.information"):
        view._open_interview_selector_dialog()
        mock_stop.assert_called_once()

    view.sfx_preview_bar.cleanup()
    view.close()


def test_missing_corrupted_and_unsupported_sfx_handled_gracefully(qapp, tmp_path):
    """Missing, unsupported, and corrupted WAV files fail gracefully without crashing."""
    missing = tmp_path / "does_not_exist.wav"
    ok, msg = validate_sfx_file(missing)
    assert ok is False and "not found" in msg.lower()

    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("hello", encoding="utf-8")
    ok2, msg2 = validate_sfx_file(bad_ext)
    assert ok2 is False and "unsupported" in msg2.lower()

    corrupt_wav = tmp_path / "corrupt audio file.wav"
    corrupt_wav.write_bytes(b"RIFF_CORRUPT_HEADER_" + b"\x00" * 64)
    ok3, msg3 = validate_sfx_file(corrupt_wav)
    assert ok3 is False

    bar = SFXPreviewBar()
    errors = []
    bar.previewError.connect(errors.append)
    assert bar.preview_sfx("bad", "Bad", corrupt_wav, auto_play=True) is False
    assert len(errors) == 1
    bar.close()


def test_frozen_sfx_bundle_resolution_and_duration_with_spaces(tmp_path):
    """SFXManager resolves all 16 distinct bundled SFX in frozen mode & paths with spaces."""
    import hashlib
    import struct
    import wave

    spaced_dir = tmp_path / "My SFX Library"
    mgr = SFXManager(sfx_dir=spaced_dir)
    assert len(CURATED_SFX_CATALOG) >= 16

    seen_hashes = set()
    for item in CURATED_SFX_CATALOG:
        p = mgr.get_sfx_path(item["id"])
        assert p is not None and p.is_file()
        dur = get_sfx_duration_sec(p)
        assert 0.20 <= dur <= 1.20
        with wave.open(str(p), "rb") as wf:
            assert wf.getframerate() == 48000
            assert wf.getsampwidth() == 2
            raw = wf.readframes(wf.getnframes())
            samples = struct.unpack(f"<{len(raw)//2}h", raw)
            assert max(abs(s) for s in samples) <= 32767
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        assert h not in seen_hashes, f"Duplicate WAV content found for {item['id']}"
        seen_hashes.add(h)


def test_sfx_ui_no_text_clipping_across_resolutions(qapp):
    """Verify Play/Stop/Replay/Mute/Volume labels have >=34px height and unclipped widths."""
    from ui.views.studio_view import StudioView

    view = StudioView()
    for w, h in ((1366, 768), (1920, 1080), (2560, 1440)):
        view.resize(w, h)
        view.box_sfx.adjustSize()
        bar = view.sfx_preview_bar
        bar.slider_preview_vol.setValue(100)
        assert bar.lbl_preview_vol.text() == "100%"

        for btn_name in ("btn_play", "btn_stop", "btn_replay", "btn_apply_selected", "btn_match_proj_vol"):
            btn = getattr(bar, btn_name)
            assert btn.minimumHeight() >= 34
            text_w = btn.fontMetrics().horizontalAdvance(btn.text())
            assert btn.minimumWidth() >= text_w + 16, f"{btn_name} clipped at {w}x{h}"

        assert bar.btn_mute.minimumWidth() >= 34
        assert bar.btn_mute.minimumHeight() >= 34
        vol_w = bar.lbl_preview_vol.fontMetrics().horizontalAdvance("100%")
        assert bar.lbl_preview_vol.minimumWidth() >= vol_w + 8

    view.sfx_preview_bar.cleanup()
    view.close()
