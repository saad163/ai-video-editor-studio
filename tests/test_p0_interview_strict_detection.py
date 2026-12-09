"""
P0 Regression Tests — Template 3 Strict Two-Person Interview Detection
=====================================================================
Covers:
  1. Single-frame two-person fluke rejection (1-of-7 frames, red-carpet/B-roll pattern)
  2. Crowd / multi-participant (>= 3 faces) rejection
  3. Static 2-face photo / slideshow rejection (zero frame-to-frame motion)
  4. Sub-interval trimming when B-roll/crowd contaminates segment start/end
  5. Zero-clip empty return (no random fallback when strict mode finds 0 clips)
  6. SQLite cache version invalidation (v5_strict_twoperson_multistage vs older versions)
"""

import json
import uuid
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from database.db import (
    get_cached_interview_candidates,
    insert_interview_candidates_cache,
)
from services.interview_scanner import (
    INTERVIEW_FILTER_VERSION,
    STRICT_FILTER_VERSION,
    InterviewScanner,
    InterviewSegment,
)
from services.scene_detector import evaluate_interview_framing


def _make_2p_frame(offset: int = 0) -> np.ndarray:
    """Create a synthetic two-person interview frame with subtle motion offset."""
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    frame[:] = [30, 30, 35]
    # Left speaker
    cv2.rectangle(frame, (70 + offset, 190), (250 + offset, 360), (180, 80, 40), -1)
    cv2.ellipse(frame, (160 + offset, 140), (50, 70), 0, 0, 360, (140, 170, 220), -1)
    # Right speaker
    cv2.rectangle(frame, (390 - offset, 190), (570 - offset, 360), (60, 60, 150), -1)
    cv2.ellipse(frame, (480 - offset, 140), (50, 70), 0, 0, 360, (140, 170, 220), -1)
    return frame


def _make_crowd_frame() -> np.ndarray:
    """Create a synthetic crowd / red-carpet frame with 4 faces."""
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    frame[:] = [30, 30, 35]
    for cx in (90, 230, 390, 530):
        cv2.ellipse(frame, (cx, 140), (35, 48), 0, 0, 360, (140, 170, 220), -1)
    return frame


def _make_broll_frame() -> np.ndarray:
    """Create a synthetic B-roll / scenery frame with zero faces."""
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    frame[:] = [20, 90, 30]
    cv2.rectangle(frame, (0, 0), (640, 140), (160, 110, 50), -1)
    return frame


def test_single_frame_two_person_fluke_rejected():
    """
    Reproduce the 19.1s-37.1s failure pattern:
    crowd + solo/B-roll + only 1 frame with 2 faces -> MUST be rejected in strict mode.
    """
    crowd = _make_crowd_frame()
    broll = _make_broll_frame()
    two_p = _make_2p_frame(0)

    # 7 sampled frames: 2 crowd, 4 B-roll, 1 two-person fluke at the end
    sequence = [
        crowd.copy(),
        broll.copy(),
        broll.copy(),
        broll.copy(),
        broll.copy(),
        crowd.copy(),
        two_p.copy(),
    ]
    idx = [0]

    def fake_extract(_path, _ts):
        f = sequence[idx[0]]
        idx[0] += 1
        return f

    scanner = InterviewScanner(api_key="mock_key")
    seg = InterviewSegment(1, 19.1, 37.1, 18.0, "00:19", "00:37", "Public Appearance Walk")

    with patch("services.interview_scanner.extract_video_frame", side_effect=fake_extract), \
         patch("pathlib.Path.is_file", return_value=True):
        verified = scanner._verify_segments_framing(Path("mock.mp4"), [seg], filter_mode="strict")

    assert verified == []


def test_three_face_crowd_rejected_strictly():
    """Verify >= 3 faces is marked is_crowd=True, is_two_person=False, and rejected."""
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    frame[:] = [30, 30, 35]
    for cx in (110, 320, 530):
        cv2.ellipse(frame, (cx, 140), (40, 55), 0, 0, 360, (140, 170, 220), -1)

    res = evaluate_interview_framing(frame)
    assert res["face_count"] >= 3
    assert res["is_crowd"] is True
    assert res["is_two_person"] is False

    frames = [frame.copy() for _ in range(7)]
    idx = [0]

    def fake_extract(_path, _ts):
        f = frames[idx[0]]
        idx[0] += 1
        return f

    scanner = InterviewScanner(api_key="mock_key")
    seg = InterviewSegment(1, 0.0, 15.0, 15.0, "00:00", "00:15", "Three-Person Panel")

    with patch("services.interview_scanner.extract_video_frame", side_effect=fake_extract), \
         patch("pathlib.Path.is_file", return_value=True):
        verified = scanner._verify_segments_framing(Path("mock.mp4"), [seg], filter_mode="strict")

    assert verified == []


def test_static_two_face_photo_slideshow_rejected():
    """
    Verify a static 2-person photograph (distinct decoded frame objects with zero
    frame-to-frame motion) is rejected as a static slideshow in strict mode.
    """
    static_2p = _make_2p_frame(0)
    # Use .copy() so each frame is a distinct ndarray object (like real VideoCapture)
    frames = [static_2p.copy() for _ in range(7)]
    idx = [0]

    def fake_extract(_path, _ts):
        f = frames[idx[0]]
        idx[0] += 1
        return f

    scanner = InterviewScanner(api_key="mock_key")
    seg = InterviewSegment(1, 0.0, 20.0, 20.0, "00:00", "00:20", "Static Photo")

    with patch("services.interview_scanner.extract_video_frame", side_effect=fake_extract), \
         patch("pathlib.Path.is_file", return_value=True):
        verified = scanner._verify_segments_framing(Path("mock.mp4"), [seg], filter_mode="strict")

    assert verified == []


def test_subinterval_trimming_excludes_leading_broll():
    """
    Verify when B-roll contaminates the beginning of a segment (first 2 of 7 frames)
    and a real 2-person interview occupies the rest (last 5 frames with motion),
    strict mode trims the segment start forward to exclude the B-roll.
    """
    broll = _make_broll_frame()
    sequence = [
        broll.copy(),
        broll.copy(),
        _make_2p_frame(0),
        _make_2p_frame(12),
        _make_2p_frame(-10),
        _make_2p_frame(15),
        _make_2p_frame(-8),
    ]
    idx = [0]

    def fake_extract(_path, _ts):
        f = sequence[idx[0]]
        idx[0] += 1
        return f

    scanner = InterviewScanner(api_key="mock_key")
    seg = InterviewSegment(1, 10.0, 30.0, 20.0, "00:10", "00:30", "Interview After B-roll")

    with patch("services.interview_scanner.extract_video_frame", side_effect=fake_extract), \
         patch("pathlib.Path.is_file", return_value=True):
        verified = scanner._verify_segments_framing(Path("mock.mp4"), [seg], filter_mode="strict")

    assert len(verified) == 1
    assert verified[0].start_sec > 10.0
    assert verified[0].duration_sec >= 5.0
    assert verified[0].is_man_to_man_interview is True


def test_zero_clips_returns_empty_never_random_fallback():
    """Verify strict mode returns [] when all candidates are B-roll/crowd (never random fallback)."""
    broll = _make_broll_frame()
    crowd = _make_crowd_frame()
    scanner = InterviewScanner(api_key="mock_key")
    segs = [
        InterviewSegment(1, 0.0, 12.0, 12.0, "00:00", "00:12", "Scenery"),
        InterviewSegment(2, 15.0, 28.0, 13.0, "00:15", "00:28", "Red Carpet"),
    ]
    seq = [broll.copy() for _ in range(7)] + [crowd.copy() for _ in range(7)]
    idx = [0]

    def fake_extract(_path, _ts):
        f = seq[idx[0]]
        idx[0] += 1
        return f

    with patch("services.interview_scanner.extract_video_frame", side_effect=fake_extract), \
         patch("pathlib.Path.is_file", return_value=True):
        verified = scanner._verify_segments_framing(Path("mock.mp4"), segs, filter_mode="strict")

    assert verified == []


def test_v5_cache_version_invalidates_v4_and_v3():
    """Verify v5_strict_twoperson_multistage invalidates older v4/v3 cache rows."""
    assert INTERVIEW_FILTER_VERSION == "v6_visible_speaker_multistage"
    assert STRICT_FILTER_VERSION == "v6_visible_speaker_multistage"

    video_hash = f"v5_inval_{uuid.uuid4().hex[:10]}"
    for old_ver in ("v3_strict_man_to_man", "v4_strict_man_to_man_dialogue"):
        insert_interview_candidates_cache(
            video_hash=video_hash,
            segments_json=json.dumps([{"segment_id": 1, "label": f"Stale {old_ver}"}]),
            filter_mode="strict",
            filter_version=old_ver,
        )

    assert get_cached_interview_candidates(video_hash, "strict", STRICT_FILTER_VERSION) is None

    insert_interview_candidates_cache(
        video_hash=video_hash,
        segments_json=json.dumps([{"segment_id": 1, "label": "Fresh v5"}]),
        filter_mode="strict",
        filter_version=STRICT_FILTER_VERSION,
    )
    row = get_cached_interview_candidates(video_hash, "strict", STRICT_FILTER_VERSION)
    assert row is not None
    assert json.loads(row["segments_json"])[0]["label"] == "Fresh v5"
