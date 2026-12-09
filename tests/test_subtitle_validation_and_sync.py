import json
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from database.db import get_cached_transcription, init_db, insert_transcription
from services.subtitle_engine import (
    SubtitleEngine,
    _translate_segments_with_gemini,
    translate_and_sanitize_to_english,
)
from services.transcriber import (
    TRANSCRIPTION_PIPELINE_VERSION,
    TranscriptionResult,
    TranscriptionSegment,
    _resolve_device_and_compute_type,
)


def _make_urdu_segments(n: int = 4) -> list[TranscriptionSegment]:
    return [
        TranscriptionSegment(start=i * 2.0, end=i * 2.0 + 1.8, text=f"یہ جملہ نمبر {i} ہے")
        for i in range(n)
    ]


def test_gemini_50_percent_partial_response_is_retried_and_never_silently_accepted():
    segs = _make_urdu_segments(4)
    calls = {"n": 0}

    def fake_gen(api_key, contents, generation_config=None, timeout=45.0):
        calls["n"] += 1
        if calls["n"] == 1:
            # Returns only 50% (IDs 0 and 1)
            payload = [
                {"i": 0, "start": 0.0, "end": 1.8, "text": "This is sentence zero"},
                {"i": 1, "start": 2.0, "end": 3.8, "text": "This is sentence one"},
            ]
        else:
            # Retry recovers IDs 2 and 3
            payload = [
                {"i": 2, "text": "This is sentence two"},
                {"i": 3, "text": "This is sentence three"},
            ]
        return types.SimpleNamespace(text=json.dumps(payload)), "gemini-3-flash-preview"

    with patch("services.gemini_resolver.generate_content_with_fallback", side_effect=fake_gen):
        out = _translate_segments_with_gemini(segs, "AIzaFakeValidKey12345678901234567890", "ur")

    assert calls["n"] == 2
    assert len(out) == 4
    assert [s.text for s in out] == [
        "This is sentence zero",
        "This is sentence one",
        "This is sentence two",
        "This is sentence three",
    ]
    # Source timestamps must remain unchanged
    for orig, got in zip(segs, out):
        assert got.start == orig.start
        assert got.end == orig.end


def test_gemini_partial_response_still_missing_after_retry_raises():
    segs = _make_urdu_segments(4)

    def fake_gen(api_key, contents, generation_config=None, timeout=45.0):
        # Always returns only 50%
        payload = [
            {"i": 0, "text": "Sentence zero"},
            {"i": 1, "text": "Sentence one"},
        ]
        return types.SimpleNamespace(text=json.dumps(payload)), "gemini-3-flash-preview"

    with patch("services.gemini_resolver.generate_content_with_fallback", side_effect=fake_gen):
        with pytest.raises(ValueError, match="unexpected segment ID|missing segments"):
            _translate_segments_with_gemini(segs, "AIzaFakeValidKey12345678901234567890", "ur")


def test_gemini_duplicate_and_unexpected_ids_rejected():
    segs = _make_urdu_segments(2)

    dup_resp = types.SimpleNamespace(
        text=json.dumps([{"i": 0, "text": "A"}, {"i": 0, "text": "B"}])
    )
    with patch("services.gemini_resolver.generate_content_with_fallback", return_value=(dup_resp, "gemini")):
        with pytest.raises(ValueError, match="duplicate"):
            _translate_segments_with_gemini(segs, "AIzaFakeValidKey12345678901234567890", "ur")

    oob_resp = types.SimpleNamespace(
        text=json.dumps([{"i": 0, "text": "A"}, {"i": 99, "text": "Z"}])
    )
    with patch("services.gemini_resolver.generate_content_with_fallback", return_value=(oob_resp, "gemini")):
        with pytest.raises(ValueError, match="out-of-range"):
            _translate_segments_with_gemini(segs, "AIzaFakeValidKey12345678901234567890", "ur")


def test_no_placeholder_text_on_untranslatable_segments():
    segs = [TranscriptionSegment(start=1.0, end=3.0, text="یہ ناقابل ترجمہ متن ہے")]
    out = translate_and_sanitize_to_english(segs, gemini_api_key="", source_language="ur", audio_path=None)
    for s in out:
        assert "Scene event" not in s.text


def test_english_audio_skips_gemini_rewriting(tmp_path):
    segs = [TranscriptionSegment(start=0.5, end=2.5, text="Exact spoken English words.")]
    res = TranscriptionResult(
        audio_path=tmp_path / "en.mp3",
        audio_hash="hash_en",
        language="en",
        full_text="Exact spoken English words.",
        segments=segs,
        model_used="small",
        elapsed_seconds=0.5,
    )
    engine = SubtitleEngine(gemini_api_key="AIzaFakeValidKey12345678901234567890", ensure_english=True)
    with patch("services.gemini_resolver.generate_content_with_fallback") as mock_gem:
        ass_path = engine.generate_ass(res, tmp_path / "en.ass")
        srt_path = engine.generate_srt(res, tmp_path / "en.srt")
    mock_gem.assert_not_called()
    assert "Exact spoken English words." in ass_path.read_text(encoding="utf-8-sig")
    assert "Exact spoken English words." in srt_path.read_text(encoding="utf-8")


def test_stale_transcription_cache_invalidated_by_model_and_pipeline_version(tmp_path, monkeypatch):
    monkeypatch.setenv("TEMP_DIR", str(tmp_path / "temp"))
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "output"))
    init_db()

    h = "stale_cache_hash_001"
    insert_transcription(
        project_id=None,
        audio_hash=h,
        full_text="Old small model text",
        segments_json="[]",
        language="en",
        model_used="small",
        task="transcribe",
        pipeline_version="v1",
    )

    assert get_cached_transcription(h, task="transcribe", model_used="medium", pipeline_version=TRANSCRIPTION_PIPELINE_VERSION) is None
    assert get_cached_transcription(h, task="transcribe", model_used="small", pipeline_version=TRANSCRIPTION_PIPELINE_VERSION) is None


def test_ass_and_srt_share_identical_validated_cues(tmp_path):
    segs = [
        TranscriptionSegment(start=0.2, end=1.8, text="First spoken line."),
        TranscriptionSegment(start=1.8, end=3.5, text="Second spoken line."),
    ]
    res = TranscriptionResult(
        audio_path=tmp_path / "a.mp3",
        audio_hash="h1",
        language="en",
        full_text="First spoken line. Second spoken line.",
        segments=segs,
        model_used="small",
        elapsed_seconds=0.1,
    )
    engine = SubtitleEngine(ensure_english=True)
    ass_txt = engine.generate_ass(res, tmp_path / "out.ass").read_text(encoding="utf-8-sig")
    srt_txt = engine.generate_srt(res, tmp_path / "out.srt").read_text(encoding="utf-8")

    assert "First spoken line." in ass_txt and "First spoken line." in srt_txt
    assert "Second spoken line." in ass_txt and "Second spoken line." in srt_txt


def test_cuda_detection_via_ctranslate2_without_torch(monkeypatch):
    fake_ct2 = types.SimpleNamespace(get_cuda_device_count=lambda: 1)
    monkeypatch.setitem(__import__("sys").modules, "ctranslate2", fake_ct2)
    dev, comp = _resolve_device_and_compute_type("auto")
    assert (dev, comp) == ("cuda", "float16")
