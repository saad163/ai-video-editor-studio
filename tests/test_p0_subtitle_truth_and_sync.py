from pathlib import Path
from unittest.mock import patch

from database.db import get_cached_transcription, init_db, insert_transcription
from services.subtitle_engine import SubtitleEngine
from services.transcriber import (
    TRANSCRIPTION_PIPELINE_VERSION,
    TranscriptionResult,
    TranscriptionSegment,
)


def test_mismatched_script_never_overrides_audio_subtitles(tmp_path):
    """Subtitles must come strictly from spoken audio, never from an unrelated script."""
    spoken_segs = [
        TranscriptionSegment(
            start=0.0,
            end=2.5,
            text="Today we are going to discuss artificial intelligence.",
            segment_id="hash123_0000",
            source_audio_hash="hash123",
            original_text="Today we are going to discuss artificial intelligence.",
            source_language="en",
        )
    ]
    res = TranscriptionResult(
        audio_path=tmp_path / "voice.mp3",
        audio_hash="hash123",
        language="en",
        full_text="Today we are going to discuss artificial intelligence.",
        segments=spoken_segs,
        model_used="small",
        elapsed_seconds=0.2,
    )
    unrelated_script = "Totally unrelated script about ancient Roman ships and oceans."

    engine = SubtitleEngine(ensure_english=True)
    ass_path = engine.generate_ass(res, tmp_path / "out.ass")
    srt_path = engine.generate_srt(res, tmp_path / "out.srt")

    ass_txt = ass_path.read_text(encoding="utf-8-sig")
    srt_txt = srt_path.read_text(encoding="utf-8")

    ass_norm = ass_txt.replace("\\N", " ")
    srt_norm = " ".join(srt_txt.splitlines())
    assert "Today we are going to discuss artificial intelligence." in ass_norm
    assert "Today we are going to discuss artificial intelligence." in srt_norm
    assert "Roman" not in ass_txt and "Roman" not in srt_txt
    assert unrelated_script not in ass_txt


def test_different_audio_with_identical_filename_never_shares_cache(tmp_path):
    init_db()
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()

    from utils.file_helpers import compute_file_hash

    fa = dir_a / "voiceover.mp3"
    fb = dir_b / "voiceover.mp3"
    fa.write_bytes(b"AUDIO_STREAM_A_12345")
    fb.write_bytes(b"AUDIO_STREAM_B_67890")

    ha = compute_file_hash(fa)
    hb = compute_file_hash(fb)
    assert ha != hb

    insert_transcription(
        project_id=None,
        audio_hash=ha,
        full_text="Audio A spoken words",
        segments_json="[]",
        language="en",
        model_used="small",
        task="transcribe",
        pipeline_version=f"{TRANSCRIPTION_PIPELINE_VERSION}_vad1_b2_wt1",
    )

    assert get_cached_transcription(ha, task="transcribe", model_used="small") is not None
    assert get_cached_transcription(hb, task="transcribe", model_used="small") is None


def test_legacy_v1_v2_cache_invalidated_by_v4_pipeline_version():
    init_db()
    h = "legacy_v2_hash_999"
    insert_transcription(
        project_id=None,
        audio_hash=h,
        full_text="Legacy v2 text",
        segments_json="[]",
        language="en",
        model_used="small",
        task="transcribe",
        pipeline_version="v2",
    )
    assert (
        get_cached_transcription(
            h,
            task="transcribe",
            model_used="small",
            language="en",
            pipeline_version=f"{TRANSCRIPTION_PIPELINE_VERSION}_vad1_b2_wt1",
        )
        is None
    )


def test_acoustic_language_guard_overrides_wrong_non_english_setting(tmp_path, monkeypatch):
    """If audio is acoustically English (prob>=0.75), requesting language='ur' must switch to en/transcribe."""
    import types
    from unittest.mock import MagicMock
    from services.transcriber import TranscriptionService

    audio_file = tmp_path / "english_clip.wav"
    audio_file.write_bytes(b"RIFF0000WAVEfmt ")

    svc = TranscriptionService(model_size="small", compute_device="cpu")
    fake_model = MagicMock()
    fake_model.detect_language.return_value = ("en", 0.99, [])
    fake_info = types.SimpleNamespace(language="en", duration=2.0)
    fake_seg = types.SimpleNamespace(
        start=0.0,
        end=2.0,
        text="Prince William arrived in London.",
        words=[],
        avg_logprob=-0.05,
        no_speech_prob=0.01,
    )
    fake_model.transcribe.return_value = ([fake_seg], fake_info)

    # Make type(fake_model).__name__ == "WhisperModel" so the guard runs
    FakeWhisperCls = type("WhisperModel", (), {
        "detect_language": lambda self, arr: ("en", 0.99, []),
        "transcribe": fake_model.transcribe,
    })
    inst = FakeWhisperCls()

    monkeypatch.setattr(svc, "_load_model", lambda: setattr(svc, "_model", inst) or setattr(svc, "_device", "cpu"))
    monkeypatch.setattr("faster_whisper.audio.decode_audio", lambda *a, **kw: [0.0] * 32000)

    # Patch BatchedInferencePipeline so it falls through to inst.transcribe cleanly
    with patch("faster_whisper.BatchedInferencePipeline", side_effect=RuntimeError("skip batched")):
        res = svc.transcribe(audio_file, language="ur", task="transcribe", force_retranscribe=True)

    assert res.language == "en"
    assert "Prince William arrived in London." in res.full_text
    call_kw = fake_model.transcribe.call_args.kwargs
    assert call_kw["language"] == "en"
    assert call_kw["task"] == "transcribe"
