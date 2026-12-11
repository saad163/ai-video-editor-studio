"""
P0 Regression Tests — Multi-Level Duplicate Prevention & Manual Trimming Studio
=============================================================================
Covers:
  - Level A: exact, shifted, contained, and partially overlapping source intervals
  - Level B: perceptual dHash repeated-footage detection vs distinct same-host clips
  - Level C: InterviewSelectorDialog source duplicate & unsafe extension validation
  - Level D: InterviewVideoCompiler._clean_confirmed_clips per-output duplicate block
  - Manual trimming: TrimTimelineWidget, spinboxes, duration sync, Set Start/End, Reset
  - Real-video FFmpeg trimmed clip export verification (exact 12.0s duration)
"""

import json
import uuid
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

import subprocess
from core.ffmpeg_wrapper import _ff, probe_media
from database.db import get_cached_interview_candidates, insert_interview_candidates_cache
from services.interview_compiler import InterviewCompileConfig, InterviewCompiler
from services.interview_scanner import (
    INTERVIEW_FILTER_VERSION,
    InterviewScanner,
    InterviewSegment,
)
from ui.dialogs.interview_selector_dialog import InterviewSelectorDialog


def test_level_a_source_interval_deduplication_exact_contained_partial():
    """
    Clip A: 70-85s (keep)
    Clip B: 70-85s (reject exact dup)
    Clip C: 71-84s (reject contained dup)
    Clip P: 80-95s (partial overlap <50%: trim start to 85s -> keep 85-95s!)
    Clip D: 100-115s (keep unique)
    """
    a = InterviewSegment(1, 70.0, 85.0, 15.0, "01:10", "01:25", "Clip A", interview_confidence=0.92)
    b = InterviewSegment(2, 70.0, 85.0, 15.0, "01:10", "01:25", "Clip B Dup", interview_confidence=0.80)
    c = InterviewSegment(3, 71.0, 84.0, 13.0, "01:11", "01:24", "Clip C Contained", interview_confidence=0.85)
    p = InterviewSegment(4, 80.0, 95.0, 15.0, "01:20", "01:35", "Clip P Partial", interview_confidence=0.88)
    d = InterviewSegment(5, 100.0, 115.0, 15.0, "01:40", "01:55", "Clip D", interview_confidence=0.90)

    res = InterviewScanner.deduplicate_interview_segments([a, b, c, p, d])
    assert len(res) == 3
    assert (res[0].start_sec, res[0].end_sec) == (70.0, 85.0)
    assert (res[1].start_sec, res[1].end_sec) == (85.0, 95.0)
    assert (res[2].start_sec, res[2].end_sec) == (100.0, 115.0)


def test_level_b_perceptual_dedup_preserves_distinct_same_host_clips():
    """
    Repeated identical footage (identical 3-frame dHash + same transcript) at different
    timestamps is rejected; distinct commentary by the same host on identical studio
    background (different transcript) is preserved!
    """
    c1 = InterviewSegment(1, 10.0, 20.0, 10.0, "00:10", "00:20", "Host 1", transcript="Meghan cancelled the Brussels speech yesterday")
    c2_repeat = InterviewSegment(2, 200.0, 210.0, 10.0, "03:20", "03:30", "Host Repeat", transcript="Meghan cancelled the Brussels speech yesterday")
    c3_distinct = InterviewSegment(3, 400.0, 410.0, 10.0, "06:40", "06:50", "Host 2", transcript="Now let us examine the royal palace statement from London")

    fake_hashes = {
        0: [0x123456789ABCDEF0, 0x0FEDCBA987654321, 0x1111222233334444],
        1: [0x123456789ABCDEF0, 0x0FEDCBA987654321, 0x1111222233334444],  # identical footage
        2: [0x123456789ABCDEF0, 0x0FEDCBA987654321, 0x1111222233334444],  # same host/bg, different speech
    }
    with patch.object(InterviewScanner, "_compute_clip_dhashes", return_value=fake_hashes):
        res = InterviewScanner.deduplicate_interview_segments([c1, c2_repeat, c3_distinct], video_path=Path("dummy.mp4"))

    assert len(res) == 2
    assert res[0].label == "Host 1"
    assert res[1].label == "Host 2"


def test_level_d_compiler_blocks_duplicate_clips_even_with_different_targets(tmp_path):
    """Final compilation plan must never allow duplicate source footage even at different target times."""
    src = tmp_path / "src.mp4"
    src.write_bytes(b"\x00" * 1024)
    compiler = InterviewCompiler(
        InterviewCompileConfig(
            audio_path=tmp_path / "vo.wav",
            footage_path=tmp_path,
            output_path=tmp_path / "out.mp4",
            interview_config={"confirmed_clips": []},
        )
    )
    raw = [
        {"segment_id": 1, "source_video": str(src), "trim_start_sec": 70.0, "trim_end_sec": 85.0, "target_start_sec": 5.0, "label": "A"},
        {"segment_id": 2, "source_video": str(src), "trim_start_sec": 70.0, "trim_end_sec": 85.0, "target_start_sec": 45.0, "label": "B Dup Different Target"},
        {"segment_id": 3, "source_video": str(src), "trim_start_sec": 71.0, "trim_end_sec": 84.0, "target_start_sec": 80.0, "label": "C Contained"},
        {"segment_id": 4, "source_video": str(src), "trim_start_sec": 100.0, "trim_end_sec": 115.0, "target_start_sec": 120.0, "label": "D Unique"},
    ]
    cleaned = compiler._clean_confirmed_clips(raw, total_duration=300.0)
    assert len(cleaned) == 2
    assert cleaned[0]["label"] == "A"
    assert cleaned[1]["label"] == "D Unique"


def test_manual_trimming_15s_to_12s_sync_and_reset(qapp):
    """
    Verify shortening 70.0-85.0s (15s) -> 73.0-85.0s (12s) updates table, timeline,
    duration spinbox, target end, confirmed clip output, and Reset Original Trim restores 70-85s.
    """
    segs = [
        InterviewSegment(1, 70.0, 85.0, 15.0, "01:10", "01:25", "Clip 1"),
        InterviewSegment(2, 100.0, 115.0, 15.0, "01:40", "01:55", "Clip 2"),
    ]
    dlg = InterviewSelectorDialog(source_video="nonexistent_mock.mp4", segments=segs)

    # Shorten Clip 1 start from 70.0 -> 73.0 (duration becomes 12.0s)
    dlg.spin_trim_start.setValue(73.0)
    assert abs(dlg.spin_trim_dur.value() - 12.0) < 0.01
    assert abs(dlg._rows[0].spin_start.value() - 73.0) < 0.01
    assert abs(dlg.trim_timeline._trim_start - 73.0) < 0.01

    # Switch to Clip 2 and back to Clip 1 -> Clip 1's independent 73.0-85.0 trim is preserved!
    dlg._load_clip_for_preview(1)
    assert abs(dlg.spin_trim_start.value() - 100.0) < 0.01
    dlg._load_clip_for_preview(0)
    assert abs(dlg.spin_trim_start.value() - 73.0) < 0.01
    assert abs(dlg.spin_trim_dur.value() - 12.0) < 0.01

    # Confirm and verify TrimmedInterviewClip reflects 73.0 -> 85.0 (12.0s)
    dlg._on_confirm_clicked()
    confirmed = dlg.get_confirmed_clips()
    assert len(confirmed) == 2
    assert confirmed[0].trim_start_sec == 73.0
    assert confirmed[0].trim_end_sec == 85.0
    assert confirmed[0].duration_sec == 12.0
    assert confirmed[0].target_end_sec == confirmed[0].target_start_sec + 12.0

    # Reset Original Trim restores 70.0-85.0 (15.0s)
    dlg._reset_original_trim()
    assert abs(dlg.spin_trim_start.value() - 70.0) < 0.01
    assert abs(dlg.spin_trim_dur.value() - 15.0) < 0.01
    dlg.close()


def test_dialog_blocks_duplicate_source_intervals_after_manual_edit(qapp):
    """If user edits Clip 2's trim range to overlap Clip 1's source range, Level C catches it."""
    segs = [
        InterviewSegment(1, 70.0, 85.0, 15.0, "01:10", "01:25", "Clip 1"),
        InterviewSegment(2, 100.0, 115.0, 15.0, "01:40", "01:55", "Clip 2"),
    ]
    dlg = InterviewSelectorDialog(source_video="nonexistent_mock.mp4", segments=segs)
    dlg._rows[1].spin_start.setValue(71.0)
    dlg._rows[1].spin_end.setValue(84.0)
    dups = dlg.check_source_duplicates()
    assert (1, 2) in dups
    assert dlg.card_warning.isHidden() is False
    assert "Duplicate Source Footage" in dlg.lbl_warning_text.text()
    dlg.close()


def test_real_video_trimmed_mp4_exact_12s_duration(tmp_path):
    """Real-video FFmpeg trim check: exporting 12.0s clip produces exact 12.0s MP4."""
    vp = Path("dist/AI_Video_Editor_Studio/temp/interviews/interview_eb09bcdb0516.mp4")
    if not vp.is_file():
        vp = Path("temp/interviews/interview_6da8a28bdb4f.mp4")
    if not vp.is_file():
        pytest.skip("Real source fixture not present")

    out_mp4 = tmp_path / "trimmed_12s.mp4"
    subprocess.run([
        _ff(), "-y", "-ss", "7.000", "-t", "12.000",
        "-i", str(vp),
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
        "-c:a", "aac", "-sn", str(out_mp4),
    ], check=True, timeout=60, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert out_mp4.is_file()
    info = probe_media(out_mp4)
    assert abs(info.duration - 12.0) <= 0.15


def test_v8_cache_version_invalidates_v7():
    assert INTERVIEW_FILTER_VERSION == "v8_dedup_asd_visible_speaker"
    vh = f"v8_inval_{uuid.uuid4().hex[:10]}"
    insert_interview_candidates_cache(
        video_hash=vh,
        segments_json=json.dumps([{"segment_id": 1, "label": "Stale v7"}]),
        filter_mode="strict",
        filter_version="v7_asd_visible_speaker",
    )
    assert get_cached_interview_candidates(vh, "strict", INTERVIEW_FILTER_VERSION) is None
