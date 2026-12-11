"""
P0 Regression Tests — v7 Active Speaker Detection (ASD) & Zero-Overlap Timeline
=============================================================================
Covers:
  - Clip #2 (48.0s-54.1s public-event walking B-roll) rejection via bg_motion & head_shift
  - Landmark-stabilized mouth articulation for genuine host & interview speakers
  - Timeline overlap resolution (_resolve_timeline_overlaps) eliminating #16 & #17 overlaps
  - v7_asd_visible_speaker cache invalidation against v6 and older versions
  - Real-video verification on interview_eb09bcdb0516.mp4 / interview_6da8a28bdb4f.mp4
"""

import json
import uuid
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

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
from services.scene_detector import (
    VALID_DISCUSSION_CATEGORIES,
    classify_discussion_frame,
)


def _mock_yunet_pair(faces_f1, faces_f2=None):
    """Build a mock YuNet detector returning 15-col rows for f1 and f2."""
    det = MagicMock()
    def _to_arr(flist):
        if not flist:
            return None
        arr = np.zeros((len(flist), 15), dtype=np.float32)
        for i, item in enumerate(flist):
            x, y, w, h, conf = item[:5]
            nx, ny = item[5], item[6]
            arr[i, 0], arr[i, 1], arr[i, 2], arr[i, 3] = x, y, w, h
            arr[i, 8], arr[i, 9] = nx, ny
            arr[i, 14] = conf
        return arr

    a1 = _to_arr(faces_f1)
    a2 = _to_arr(faces_f2 if faces_f2 is not None else faces_f1)
    det.detect.side_effect = [(1, a1), (1, a2)]
    return det


def test_clip2_public_event_elevated_bg_motion_rejected():
    """Reproduce Clip #2 (48.0-54.1s): two faces with bg_motion=6.8 must be rejected as PUBLIC_EVENT."""
    det = _mock_yunet_pair([
        (156, 83, 119, 165, 0.93, 210, 155),
        (403, 184, 95, 186, 0.90, 450, 260),
    ])
    f1 = np.full((360, 640, 3), 30, dtype=np.uint8)
    f2 = np.full((360, 640, 3), 37, dtype=np.uint8)  # bg_motion = 7.0 >= 5.2
    f1[83:248, 156:275] = 120
    f2[83:248, 156:275] = 132

    res = classify_discussion_frame(f1, f2, det=det, audio_rms=0.05)
    assert res["category"] == "PUBLIC_EVENT"
    assert res["is_valid_discussion"] is False


def test_walking_subject_large_landmark_shift_rejected():
    """Two people walking with large nose-landmark translation (>= 8.5px) -> WALKING_FOOTAGE rejected."""
    det = _mock_yunet_pair(
        [(150, 90, 100, 140, 0.92, 200.0, 150.0)],
        [(162, 92, 100, 140, 0.92, 212.0, 152.0)],  # shift = 12.2px
    )
    f1 = np.full((360, 640, 3), 30, dtype=np.uint8)
    f2 = np.full((360, 640, 3), 34, dtype=np.uint8)  # bg_motion = 4.0 >= 3.8
    res = classify_discussion_frame(f1, f2, det=det, audio_rms=0.04)
    assert res["category"] == "WALKING_FOOTAGE"
    assert res["is_valid_discussion"] is False


def test_timeline_overlap_resolution_eliminates_clip16_17_overlap():
    """Verify _resolve_timeline_overlaps eliminates overlapping and duplicate clips."""
    c16 = InterviewSegment(16, 536.1, 539.7, 3.6, "08:56", "08:59", "Clip 16", interview_confidence=0.88)
    c17 = InterviewSegment(17, 539.5, 549.7, 10.2, "08:59", "09:09", "Clip 17", interview_confidence=0.90)
    dup = InterviewSegment(18, 540.0, 549.5, 9.5, "09:00", "09:09", "Dup 17", interview_confidence=0.70)

    resolved = InterviewScanner._resolve_timeline_overlaps([c17, dup, c16])
    for i in range(len(resolved) - 1):
        assert resolved[i].end_sec <= resolved[i + 1].start_sec
    assert all(c.duration_sec >= 3.5 for c in resolved)
    assert [c.segment_id for c in resolved] == list(range(1, len(resolved) + 1))


def test_v7_cache_version_invalidates_v6_and_v5():
    """Verify v7_asd_visible_speaker invalidates v6/v5/v4 cache entries."""
    assert INTERVIEW_FILTER_VERSION == "v8_dedup_asd_visible_speaker"
    assert STRICT_FILTER_VERSION == "v8_dedup_asd_visible_speaker"

    vh = f"v7_inval_{uuid.uuid4().hex[:10]}"
    for old_ver in ("v5_strict_twoperson_multistage", "v6_visible_speaker_multistage"):
        insert_interview_candidates_cache(
            video_hash=vh,
            segments_json=json.dumps([{"segment_id": 1, "label": f"Stale {old_ver}"}]),
            filter_mode="strict",
            filter_version=old_ver,
        )
    assert get_cached_interview_candidates(vh, "strict", STRICT_FILTER_VERSION) is None


def test_real_source_rejects_clip2_48_54s_and_has_zero_overlaps():
    """
    Real-video fixture check on interview_eb09bcdb0516.mp4 / interview_6da8a28bdb4f.mp4:
      - Clip #2 (48.0-54.1s public event) MUST be rejected.
      - Host-with-article (6.9-17.4s) MUST be accepted.
      - Adjacent clips (e.g. 536.1-539.7 & 539.5-549.7) MUST have zero overlap.
    """
    vp = Path("dist/AI_Video_Editor_Studio/temp/interviews/interview_eb09bcdb0516.mp4")
    if not vp.is_file():
        vp = Path("temp/interviews/interview_6da8a28bdb4f.mp4")
    if not vp.is_file():
        pytest.skip("Real source fixture not present")

    scanner = InterviewScanner(api_key="mock_key")
    segs = [
        InterviewSegment(1, 6.9, 17.4, 10.5, "00:06", "00:17", "Host With Article"),
        InterviewSegment(2, 48.0, 54.1, 6.1, "00:48", "00:54", "Clip 2 Public Event"),
        InterviewSegment(3, 536.1, 539.7, 3.6, "08:56", "08:59", "Clip 16"),
        InterviewSegment(4, 539.5, 549.7, 10.2, "08:59", "09:09", "Clip 17"),
    ]
    verified = scanner._verify_segments_framing(vp, segs, filter_mode="strict")
    # Clip 2 (48.0-54.1s) MUST NOT appear in verified results
    assert not any(46.0 <= v.start_sec <= 55.0 for v in verified)
    # Host-with-article MUST be accepted
    assert any(v.category in VALID_DISCUSSION_CATEGORIES and v.start_sec < 18.0 for v in verified)
    # Zero overlaps
    for i in range(len(verified) - 1):
        assert verified[i].end_sec <= verified[i + 1].start_sec
