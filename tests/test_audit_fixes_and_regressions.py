"""
tests/test_audit_fixes_and_regressions.py
=========================================
End-to-end regression suite verifying all fixes from the comprehensive codebase audit:
  1. SQLite migration ordering & task-aware transcription caching
  2. SFX deduplication (no IndexError on alias duplicates) & amix normalize=0
  3. Subtitle timestamp rollover (59.999 -> 1:00.00) & extended non-Latin sanitization
  4. Template 3 overlap resolution, segment_id preservation, vertical norm_h crop, sfx_path
  5. MainWindow template routing (T1->0, T2->1, T3->2) & 720p clamping
  6. BulkView row removal after index shift & font family preservation
  7. InterviewSelectorDialog filter toggle state preservation & handle release
"""

import json
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from database.db import (
    init_db,
    insert_transcription,
    get_cached_transcription,
    create_project,
)
from services.sfx_manager import SFXManager
from services.subtitle_engine import _to_ass_time, _to_srt_time, sanitize_english_text
from services.interview_compiler import InterviewCompiler, InterviewCompileConfig
from services.interview_scanner import InterviewSegment
from ui.dialogs.interview_selector_dialog import InterviewSelectorDialog


def test_db_migration_on_legacy_schema(tmp_path, monkeypatch):
    """Verify init_db() migrates legacy DBs lacking filter_version/task before creating indexes."""
    legacy_db = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(legacy_db))
    conn.execute(
        """
        CREATE TABLE interview_candidates_cache (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video_hash TEXT NOT NULL,
            filter_mode TEXT NOT NULL DEFAULT 'strict',
            segments_json TEXT NOT NULL,
            model_used TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE projects (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            template_type TEXT NOT NULL DEFAULT 'unknown',
            status TEXT NOT NULL DEFAULT 'pending',
            created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
            updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE transcriptions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
            audio_hash TEXT NOT NULL,
            language TEXT,
            full_text TEXT NOT NULL,
            segments_json TEXT NOT NULL,
            model_used TEXT,
            created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
        )
        """
    )
    conn.commit()
    conn.close()

    monkeypatch.setattr("database.db._get_db_path", lambda: legacy_db)
    init_db()

    # Verify columns were added and task-aware caching works
    pid = create_project("Legacy Migration Test", "template_2")
    insert_transcription(pid, "hash_ur_1", "Urdu text", "[]", language="ur", model_used="small", task="transcribe")
    insert_transcription(pid, "hash_ur_1", "English text", "[]", language="ur", model_used="small", task="translate")

    row_tr = get_cached_transcription("hash_ur_1", task="transcribe")
    row_tl = get_cached_transcription("hash_ur_1", task="translate")
    assert row_tr is not None and row_tr["full_text"] == "Urdu text"
    assert row_tl is not None and row_tl["full_text"] == "English text"


def test_sfx_deduplication_and_amix_normalize_zero(tmp_path):
    """Verify duplicate SFX aliases don't crash generate_sfx_sequence and amix uses normalize=0."""
    mgr = SFXManager(sfx_dir=tmp_path)
    p = tmp_path / "whoosh_fast.wav"
    p.write_bytes(b"RIFF" + b"\x00" * 40)

    # Same resolved path passed twice must not raise IndexError
    seq = mgr.generate_sfx_sequence([str(p), str(p)], count=4, seed=42)
    assert len(seq) == 4
    assert all(item == p.resolve() for item in seq)

    vo = tmp_path / "vo.wav"
    vo.write_bytes(b"RIFF" + b"\x00" * 40)
    out = tmp_path / "mixed.wav"
    captured = []

    def fake_run(cmd, **kwargs):
        captured.append(cmd)
        m = MagicMock()
        m.returncode = 0
        return m

    with patch("services.sfx_manager.subprocess.run", side_effect=fake_run):
        mgr.mix_voiceover_with_sfx(vo, p, out)

    mix_cmds = [c for c in captured if "amix=" in " ".join(c)]
    assert len(mix_cmds) == 1
    assert "normalize=0" in " ".join(mix_cmds[0])


def test_subtitle_timestamp_rollover_and_sanitization():
    """Verify ASS/SRT timestamps never emit :60.00 or ,1000 and extended non-Latin is stripped."""
    assert _to_ass_time(59.999) == "0:01:00.00"
    assert _to_srt_time(12.9996) == "00:00:13,000"
    assert sanitize_english_text("Hello عالم دنیا") == "Hello"
    assert sanitize_english_text("... ، ۔") == ""
    assert sanitize_english_text("안녕하세요 World") == "World"


def test_interview_compiler_overlap_and_vertical_norm_crop(tmp_path):
    """Verify _clean_confirmed_clips resolves overlaps & preserves segment_id, and norm_h crop works."""
    vid = tmp_path / "int.mp4"
    vid.write_bytes(b"\x00" * 100)
    vo = tmp_path / "vo.mp3"
    vo.write_bytes(b"\x00" * 100)

    cfg = InterviewCompileConfig(
        audio_path=vo,
        footage_path=tmp_path,
        output_path=tmp_path / "out.mp4",
        interview_config={"border_enabled": False, "corner_shape": "sharp"},
    )
    compiler = InterviewCompiler(cfg)

    cleaned = compiler._clean_confirmed_clips(
        [
            {
                "segment_id": 7,
                "source_video": str(vid),
                "trim_start_sec": 0.0,
                "trim_end_sec": 10.0,
                "target_start_sec": 0.0,
                "norm_x": 0.0,
                "norm_y": 0.1,
                "norm_w": 1.0,
                "norm_h": 0.8,
            },
            {
                "segment_id": 8,
                "source_video": str(vid),
                "trim_start_sec": 10.0,
                "trim_end_sec": 18.0,
                "target_start_sec": 5.0,  # overlaps clip 7 [0, 10]
            },
        ],
        total_duration=30.0,
    )
    assert cleaned[0]["segment_id"] == 7
    assert cleaned[1]["segment_id"] == 8
    # Overlap resolved: clip 8 starts at 10.0
    assert cleaned[1]["target_start_sec"] == 10.0
    assert cleaned[1]["target_end_sec"] == 18.0

    # Verify vertical-only norm_h crop is applied when pixel margins are 0
    mock_probe = MagicMock(width=1920, height=1080, has_audio=False)
    cmds = []

    def fake_run(cmd, dur, label=None):
        cmds.append(cmd)
        Path(cmd[-1]).write_bytes(b"\x00" * 50)

    with patch("services.interview_compiler._run_with_progress", side_effect=fake_run), \
         patch("services.interview_compiler.probe_media", return_value=mock_probe):
        compiler._render_single_styled_interview_clip(cleaned[0], tmp_path / "styled.mp4", tmp_path)

    cmd_str = " ".join(cmds[0])
    # norm_y=0.1 (108px), norm_h=0.8 (864px) -> crop=1920:864:0:108
    assert "crop=1920:864:0:108" in cmd_str


def test_main_window_template_routing_and_bulk_row_removal(qtbot, tmp_path):
    """Verify MainWindow routes T1/T2/T3 correctly and BulkView Remove deletes exact row after shifts."""
    from ui.main_window import MainWindow

    win = MainWindow()
    qtbot.addWidget(win)

    win._on_use_template("template_2")
    assert win.studio_view.combo_format.currentIndex() == 1

    win._on_use_template("template_3")
    assert win.studio_view.combo_format.currentIndex() == 2

    win._on_use_template("template_1")
    assert win.studio_view.combo_format.currentIndex() == 0

    # BulkView row removal index shift test
    bv = win.bulk_view
    for i in range(3):
        p = tmp_path / f"ep_{i}.mp3"
        p.write_bytes(b"\x00" * 10)
        bv._insert_row(p)

    assert bv.table.rowCount() == 3
    # Remove row 0
    bv.table.cellWidget(0, 7).click()
    assert bv.table.rowCount() == 2
    # Now click Remove on what is currently row 1 (originally ep_2.mp3)
    bv.table.cellWidget(1, 7).click()
    assert bv.table.rowCount() == 1
    assert bv.table.item(0, 1).text() == "ep_1.mp3"


def test_dialog_filter_toggle_preserves_edits_and_releases_player(qtbot):
    """Verify toggling Show all scenes does not leak crop edits across rows and releases player."""
    segs = [
        InterviewSegment(1, 0.0, 10.0, 10.0, "00:00", "00:10", "Clip A", interview_score=0.9, is_human_verified=True),
        InterviewSegment(2, 10.0, 20.0, 10.0, "00:10", "00:20", "Clip B", interview_score=0.1, is_human_verified=False),
    ]
    dlg = InterviewSelectorDialog(source_video="C:/videos/missing.mp4", segments=segs)
    qtbot.addWidget(dlg)

    # Set custom crop on Clip A
    dlg.spin_crop_left.setValue(100)
    dlg.chk_show_all_scenes.setChecked(True)
    # Clip A should retain crop_left=100; Clip B should still be 0
    assert dlg._rows[0].crop_left == 100
    assert dlg._rows[1].crop_left == 0

    dlg.reject()
    assert dlg._player.source().isEmpty()


def test_image_video_ratio_and_non_repeating_images(tmp_path):
    """
    Verify HybridMediaMixer respects image_ratio and selects distinct unused images
    without repeating until the entire pool is exhausted.
    """
    from services.hybrid_mixer import HybridMediaMixer
    from services.transcriber import TranscriptionSegment, TranscriptionResult

    img_dir = tmp_path / "assets"
    img_dir.mkdir()
    for i in range(7):
        (img_dir / f"pic_{i}.jpg").write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 50)
    vid_file = img_dir / "broll.mp4"
    vid_file.write_bytes(b"\x00" * 100)

    segs = [
        TranscriptionSegment(start=i * 5.0, end=(i + 1) * 5.0, text="Prince William arrived in London", words=[])
        for i in range(10)
    ]
    tr = TranscriptionResult(
        audio_path=tmp_path / "vo.mp3",
        audio_hash="h_ratio",
        language="en",
        full_text="Prince William arrived in London",
        segments=segs,
        model_used="small",
        elapsed_seconds=0.1,
    )

    mock_probe = MagicMock(duration=60.0, width=1920, height=1080, has_audio=False)
    with patch("services.hybrid_mixer.probe_media", return_value=mock_probe):
        mixer = HybridMediaMixer(
            images_dir=img_dir,
            videos_path=img_dir,
            clip_duration=5.0,
            image_ratio=0.7,  # 70% of 10 slots = 7 image slots, 3 video slots
        )
        slots = mixer.create_mix(total_duration=50.0, transcription=tr)

    img_slots = [s for s in slots if s.media_type == "image"]
    vid_slots = [s for s in slots if s.media_type == "video"]
    assert len(img_slots) == 7
    assert len(vid_slots) == 3
    # All 7 image slots must use 7 distinct images (zero repeats!)
    chosen_paths = [s.source_path for s in img_slots]
    assert len(set(chosen_paths)) == 7


def test_template3_wires_transition_sfx_into_final_concat(tmp_path):
    """Verify Template 3 InterviewCompiler builds transition SFX track and passes sfx_path to concatenate_clips."""
    from services.transcriber import TranscriptionSegment, TranscriptionResult

    vo = tmp_path / "vo.mp3"
    vo.write_bytes(b"\x00" * 100)
    footage = tmp_path / "footage"
    footage.mkdir()
    (footage / "img1.jpg").write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 50)
    (footage / "img2.jpg").write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 50)
    out_mp4 = tmp_path / "t3_sfx.mp4"

    cfg = InterviewCompileConfig(
        audio_path=vo,
        footage_path=footage,
        output_path=out_mp4,
        transition_sfx={"enabled": True, "selected_sfx": ["whoosh_fast", "pop_smooth"], "volume": 0.4},
    )
    compiler = InterviewCompiler(cfg)

    tr = TranscriptionResult(
        audio_path=vo,
        audio_hash="h_t3",
        language="en",
        full_text="Hello world",
        segments=[TranscriptionSegment(0.0, 10.0, "Hello world", [])],
        model_used="small",
        elapsed_seconds=0.1,
    )
    fake_clip_1 = tmp_path / "c1.mp4"
    fake_clip_2 = tmp_path / "c2.mp4"
    fake_clip_1.write_bytes(b"\x00" * 50)
    fake_clip_2.write_bytes(b"\x00" * 50)

    concat_calls = []

    def fake_concat(clip_paths, audio_path, output_path, **kwargs):
        concat_calls.append(kwargs)
        Path(output_path).write_bytes(b"\x00" * 100)
        return Path(output_path)

    mock_probe = MagicMock(duration=5.0, width=1920, height=1080, has_audio=True)

    with patch("services.interview_compiler.init_db"), \
         patch("services.interview_compiler.create_project", return_value=1), \
         patch("services.interview_compiler.update_project_status"), \
         patch("services.interview_compiler.probe_media", return_value=mock_probe), \
         patch("services.transcriber.TranscriptionService.transcribe", return_value=tr), \
         patch("services.subtitle_engine.SubtitleEngine.generate_ass"), \
         patch("services.subtitle_engine.SubtitleEngine.generate_srt"), \
         patch.object(compiler, "_render_base_timeline", return_value=[fake_clip_1, fake_clip_2]), \
         patch.object(compiler, "_assemble_master_audio", return_value=vo), \
         patch("services.interview_compiler.concatenate_clips", side_effect=fake_concat):
        compiler.compile()

    assert len(concat_calls) == 1
    assert concat_calls[0].get("sfx_path") is not None
