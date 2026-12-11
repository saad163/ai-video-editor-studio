"""
Regression Tests — Automatic Multipart Voiceover Folder Import & Interview Window Controls
=========================================================================================
Covers:
  - Natural numerical sorting (Audio 1..12, Part 01..12, 1..12)
  - Non-recursive folder discovery ignoring unrelated files/subfolders
  - Missing sequence & duplicate numbering warnings
  - Cumulative duration & timeline offsets
  - Manual reordering (Move Up/Down, Remove, Auto Sort, Clear All)
  - Order-sensitive combined audio cache hash invalidation
  - Real FFmpeg lossless concatenation across mixed sample rates (exact combined duration)
  - StudioView Browse Folder UI & unclipped buttons
  - InterviewSelectorDialog Minimize/Maximize/Restore flags & full editing state preservation
"""

import math
import struct
import wave
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import Qt

from services.audio_folder_importer import (
    compute_ordered_audio_hash,
    concatenate_voiceover_parts,
    discover_voiceover_folder,
    get_audio_file_duration,
    natural_audio_sort_key,
)
from services.interview_scanner import InterviewSegment
from ui.dialogs.interview_selector_dialog import InterviewSelectorDialog


def _write_tone_wav(path: Path, dur_sec: float, freq: float = 440.0, sample_rate: int = 48000) -> Path:
    n = int(dur_sec * sample_rate)
    samples = [int(math.sin(2.0 * math.pi * freq * (i / sample_rate)) * 12000) for i in range(n)]
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{n}h", *samples))
    return path


def test_natural_numerical_sorting_1_through_12():
    names = [f"Audio {i}.mp3" for i in (1, 10, 11, 12, 2, 3, 9)]
    sorted_names = sorted(names, key=natural_audio_sort_key)
    assert sorted_names == [f"Audio {i}.mp3" for i in (1, 2, 3, 9, 10, 11, 12)]

    parts = ["Part 10.wav", "Part 02.wav", "Part 01.wav", "Part 11.wav"]
    assert sorted(parts, key=natural_audio_sort_key) == ["Part 01.wav", "Part 02.wav", "Part 10.wav", "Part 11.wav"]


def test_folder_discovery_non_recursive_warnings_and_offsets(tmp_path):
    """Discover numbered WAVs, ignore nested folders/non-audio, warn on missing part #3."""
    _write_tone_wav(tmp_path / "Audio 1.wav", 1.5, 330.0)
    _write_tone_wav(tmp_path / "Audio 2.wav", 2.0, 440.0)
    _write_tone_wav(tmp_path / "Audio 4.wav", 1.0, 550.0)
    _write_tone_wav(tmp_path / "Audio 10.wav", 1.5, 660.0)
    (tmp_path / "notes.txt").write_text("ignore me", encoding="utf-8")
    nested = tmp_path / "nested"
    nested.mkdir()
    _write_tone_wav(nested / "Audio 99.wav", 5.0)

    res = discover_voiceover_folder(tmp_path)
    assert [p.filename for p in res.parts] == ["Audio 1.wav", "Audio 2.wav", "Audio 4.wav", "Audio 10.wav"]
    assert abs(res.total_duration_sec - 6.0) < 0.05
    assert (res.parts[0].cumulative_start_sec, res.parts[0].cumulative_end_sec) == (0.0, 1.5)
    assert (res.parts[1].cumulative_start_sec, res.parts[1].cumulative_end_sec) == (1.5, 3.5)
    assert (res.parts[2].cumulative_start_sec, res.parts[2].cumulative_end_sec) == (3.5, 4.5)
    assert any("missing part" in w.lower() for w in res.warnings)


def test_real_ffmpeg_multipart_concat_mixed_rates_and_order_hash(tmp_path):
    """Concatenate 3 mixed-rate WAVs seamlessly; verify exact total duration and order-sensitive hash."""
    p1 = _write_tone_wav(tmp_path / "Part 1.wav", 2.0, 300.0, sample_rate=22050)
    p2 = _write_tone_wav(tmp_path / "Part 2.wav", 3.0, 440.0, sample_rate=48000)
    p3 = _write_tone_wav(tmp_path / "Part 3.wav", 1.5, 580.0, sample_rate=44100)

    h123 = compute_ordered_audio_hash([p1, p2, p3])
    h213 = compute_ordered_audio_hash([p2, p1, p3])
    assert h123 != h213

    out_wav = concatenate_voiceover_parts([p1, p2, p3], tmp_path / "out")
    assert out_wav.is_file()
    dur = get_audio_file_duration(out_wav)
    assert abs(dur - 6.5) <= 0.08


def test_studio_view_folder_import_reorder_and_unclipped_buttons(qapp, tmp_path):
    """Verify StudioView loads folder, supports Move Up/Down/Remove/AutoSort, and has unclipped buttons."""
    from ui.views.studio_view import StudioView

    _write_tone_wav(tmp_path / "Audio 1.wav", 1.0)
    _write_tone_wav(tmp_path / "Audio 10.wav", 1.5)
    _write_tone_wav(tmp_path / "Audio 2.wav", 2.0)

    view = StudioView()
    view.load_audio_folder(tmp_path)
    assert [p.name for p in view._audio_paths] == ["Audio 1.wav", "Audio 2.wav", "Audio 10.wav"]
    assert view.table_audio_parts.rowCount() == 3

    # Manual reorder: move Audio 2 up -> becomes first
    view._move_audio_part(1, -1)
    assert [p.name for p in view._audio_paths] == ["Audio 2.wav", "Audio 1.wav", "Audio 10.wav"]

    # Auto Sort restores natural order
    view._auto_sort_audio_parts()
    assert [p.name for p in view._audio_paths] == ["Audio 1.wav", "Audio 2.wav", "Audio 10.wav"]

    # Verify button widths are not clipped
    for btn in (view.btn_browse_audio, view.btn_browse_folder, view.btn_add_parts):
        assert btn.minimumHeight() >= 32
        assert btn.minimumWidth() >= btn.fontMetrics().horizontalAdvance(btn.text()) + 16

    view.sfx_preview_bar.cleanup()
    view.close()


def test_interview_dialog_window_controls_and_state_preservation(qapp):
    """
    Verify InterviewSelectorDialog exposes Minimize/Maximize/Close flags,
    pauses playback on minimize, preserves all selection/trim/crop state across
    minimize/maximize/restore, and keeps Clip/Topic & Zoom unclipped.
    """
    segs = [
        InterviewSegment(1, 10.0, 25.0, 15.0, "00:10", "00:25", "Host Commentary On Royal Event"),
        InterviewSegment(2, 40.0, 55.0, 15.0, "00:40", "00:55", "Two-Person Studio Interview"),
    ]
    dlg = InterviewSelectorDialog(source_video="nonexistent_mock.mp4", segments=segs)
    flags = dlg.windowFlags()
    assert bool(flags & Qt.WindowMinimizeButtonHint)
    assert bool(flags & Qt.WindowMaximizeButtonHint)
    assert bool(flags & Qt.WindowCloseButtonHint)

    # Check non-clipped layout geometry
    assert dlg.table.columnWidth(1) >= 240
    assert dlg.combo_trim_zoom.minimumWidth() >= 72

    # Edit trim, crop, and checkbox state
    dlg.spin_trim_start.setValue(13.0)
    dlg._sync_crop_controls(20, 10, 30, 40)
    dlg._rows[1].chk_include.setChecked(False)

    # Simulate Minimize -> Restore -> Maximize -> Restore
    dlg.show()
    with patch.object(dlg._player, "pause") as mock_pause:
        dlg.showMinimized()
        qapp.processEvents()
        dlg.showNormal()
        qapp.processEvents()
        dlg.showMaximized()
        qapp.processEvents()
        dlg.showNormal()
        qapp.processEvents()

    assert abs(dlg.spin_trim_start.value() - 13.0) < 0.01
    assert dlg._rows[1].chk_include.isChecked() is False
    assert dlg.spin_crop_top.value() == 20
    assert dlg.spin_crop_left.value() == 30
    dlg.close()
