"""
services/subtitle_engine.py
============================
Phase 2 & Phase 3 — High-Impact ASS / SRT Subtitle Generator for AI Video Editor Studio.

Converts TranscriptionResult into custom-styled ASS or plain SRT subtitles calibrated
for 2K (2560x1440) and 1080p video outputs.

Features:
  • Accurate RGB Hex to ASS (&HAABBGGRR) color conversion.
  • Outline Mode (BorderStyle=1) with solid black 3.5px stroke.
  • Background Box Mode (BorderStyle=3) with solid or semi-transparent background
    (YouTube / CapCut style) ensuring 100% legibility over any footage.
  • Word-level karaoke highlighting (\\kN tags) when word timestamps are available.
  • Non-overlapping, monotonic dialogue event timestamps.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence, Any

from services.transcriber import TranscriptionResult, TranscriptionSegment
from utils.logger import get_logger

logger = get_logger(__name__)

# Output resolution canvas map
SUBTITLE_RESOLUTIONS: dict[str, tuple[int, int]] = {
    "720p":  (1280, 720),
    "1080p": (1920, 1080),
    "2k":    (2560, 1440),
    "4k":    (3840, 2160),
}

_PLAY_RES_X = 2560
_PLAY_RES_Y = 1440


# ─────────────────────────────────────────────────────────────────────────────
# ASS Color Conversion Helpers (&HAABBGGRR byte order)
# ─────────────────────────────────────────────────────────────────────────────

def to_ass_color(color_input: str, alpha: int = 0) -> str:
    """
    Convert a color name or RGB hex string (#RRGGBB) into standard ASS format:
    &HAABBGGRR

    Parameters
    ----------
    color_input : Color name ('white', 'yellow', 'cyan', etc.) or hex string ('#FFFF00', '#FFFFFF')
    alpha       : 0 = completely opaque, 128 (0x80) = 50% semi-transparent, 255 (0xFF) = fully transparent.
    """
    if not color_input:
        return f"&H{alpha:02X}FFFFFF"

    color_str = color_input.strip()

    # Already formatted ASS color code
    if color_str.startswith(("&H", "&h")):
        return color_str

    named_colors: dict[str, tuple[int, int, int]] = {
        "white":        (255, 255, 255),
        "yellow":       (255, 255, 0),
        "cyan":         (0, 255, 255),
        "green":        (74, 222, 128),
        "light_green":  (0, 255, 128),
        "orange":       (255, 128, 0),
        "purple":       (192, 132, 252),
        "amber":        (245, 158, 11),
        "black":        (0, 0, 0),
        "dark":         (15, 23, 42),
    }

    low = color_str.lower()
    if low in named_colors:
        r, g, b = named_colors[low]
        return f"&H{alpha:02X}{b:02X}{g:02X}{r:02X}"

    # Parse hex #RRGGBB or RRGGBB
    clean_hex = color_str.lstrip("#").strip()
    if len(clean_hex) == 3:
        clean_hex = "".join(c * 2 for c in clean_hex)

    if len(clean_hex) >= 6:
        try:
            r = int(clean_hex[0:2], 16)
            g = int(clean_hex[2:4], 16)
            b = int(clean_hex[4:6], 16)
            return f"&H{alpha:02X}{b:02X}{g:02X}{r:02X}"
        except ValueError:
            pass

    return f"&H{alpha:02X}FFFFFF"


# ─────────────────────────────────────────────────────────────────────────────
# ASS Timestamp Formatting
# ─────────────────────────────────────────────────────────────────────────────

def _to_ass_time(seconds: float) -> str:
    """Convert seconds (float) to ASS timestamp format H:MM:SS.cc with safe rollover."""
    total_cs = int(round(max(0.0, float(seconds)) * 100))
    total_s, cs = divmod(total_cs, 100)
    h, rem = divmod(total_s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02}:{s:02}.{cs:02}"


def _to_srt_time(seconds: float) -> str:
    """Convert seconds to SRT timestamp format HH:MM:SS,mmm with safe rollover."""
    total_ms = int(round(max(0.0, float(seconds)) * 1000))
    total_s, ms = divmod(total_ms, 1000)
    h, rem = divmod(total_s, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


# ─────────────────────────────────────────────────────────────────────────────
# Subtitle Style Model
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SubtitleStyle:
    """
    ASS style configuration for crisp 2K video rendering.
    """
    primary_colour: str = "&H00FFFFFF"    # Main text color
    secondary_colour: str = "&H0000FFFF"  # Active karaoke word highlight
    outline_colour: str = "&H00000000"    # Stroke or box padding border
    back_colour: str = "&H00000000"       # Background box color or shadow
    bold: bool = True
    italic: bool = False
    font_name: str = "Arial"
    font_size: int = 58                   # Tuned for 2K (2560x1440)
    outline_width: float = 14.0           # Stroke width or Box padding
    shadow_depth: float = 0.0             # 0 for modern clean flat look
    alignment: int = 2                    # 2 = Bottom-Center (numpad layout)
    margin_l: int = 120
    margin_r: int = 120
    margin_v: int = 90                    # 90px above bottom
    borderstyle: int = 1                  # 1 = Outline, 3 = Background Box

    def to_ass_style_line(self, name: str = "Default") -> str:
        """Serialise to a single ASS [V4+ Styles] line."""
        bold_val = "-1" if self.bold else "0"
        italic_val = "-1" if self.italic else "0"
        return (
            f"Style: {name},"
            f"{self.font_name},"
            f"{self.font_size},"
            f"{self.primary_colour},"
            f"{self.secondary_colour},"
            f"{self.outline_colour},"
            f"{self.back_colour},"
            f"{bold_val},"     # Bold
            f"{italic_val},"   # Italic
            f"0,"              # Underline
            f"0,"              # StrikeOut
            f"100,"            # ScaleX
            f"100,"            # ScaleY
            f"0,"              # Spacing
            f"0,"              # Angle
            f"{self.borderstyle},"
            f"{self.outline_width:.1f},"
            f"{self.shadow_depth:.1f},"
            f"{self.alignment},"
            f"{self.margin_l},"
            f"{self.margin_r},"
            f"{self.margin_v},"
            f"1"               # Encoding (1 = Unicode)
        )


# ─────────────────────────────────────────────────────────────────────────────
# Subtitle Translation & Sanitization Helpers (Always-English Subtitles)
# ─────────────────────────────────────────────────────────────────────────────

URDU_TO_ENGLISH_FALLBACK: dict[str, str] = {
    "بادشاہ": "The King",
    "ملکہ": "The Queen",
    "شہزادہ": "The Prince",
    "شہزادی": "The Princess",
    "شاہی": "Royal",
    "محل": "palace",
    "سلامت": "Majesty",
    "تشریف": "arrived",
    "لائے": "came",
    "وزیر": "The Minister",
    "اعلان": "announcement",
    "کہانی": "story",
    "ایک": "a",
    "اور": "and",
    "تھا": "was",
    "تھی": "was",
    "تھے": "were",
    "ہے": "is",
    "ہیں": "are",
    "میں": "in",
    "پر": "on",
    "سے": "from",
    "کو": "to",
    "کا": "of",
    "کی": "of",
    "کے": "of",
    "نے": "has",
    "کیا": "made",
    "یہ": "This",
    "وہ": "That",
    "سب": "all",
    "جھک": "bowed",
    "کر": "and",
    "جنگ": "war",
    "خبر": "news",
    "سنائی": "shared",
    "لوگ": "people",
    "وقت": "time",
    "دن": "day",
    "رات": "night",
    "شہر": "city",
    "زندگی": "life",
}


_NON_LATIN_RE = re.compile(
    r"[\u0370-\u03FF\u0400-\u04FF\u0590-\u05FF\u0600-\u06FF\u0750-\u077F"
    r"\u08A0-\u08FF\u0900-\u097F\u0E00-\u0E7F\u3040-\u30FF\u4E00-\u9FFF"
    r"\uAC00-\uD7AF\uFB50-\uFDFF\uFE70-\uFEFF]"
)


def has_non_latin_script(text: str) -> bool:
    """Detect if string contains Arabic/Urdu, Devanagari, Cyrillic, CJK, Kana, Hangul, Hebrew, Thai, Greek."""
    return bool(_NON_LATIN_RE.search(text))


def has_non_latin_script_in_segments(segments: Sequence[TranscriptionSegment]) -> bool:
    """Check if any segment (text or word-level tokens) contains non-Latin or Arabic/Urdu script."""
    for s in segments:
        if has_non_latin_script(s.text):
            return True
        for w in (getattr(s, "words", None) or []):
            if has_non_latin_script(getattr(w, "word", "")):
                return True
    return False


def sanitize_english_text(text: str) -> str:
    """Strictly strip any non-Latin or Arabic/Urdu characters and normalize whitespace."""
    cleaned = _NON_LATIN_RE.sub("", text)
    # Collapse duplicate whitespace
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    # Drop pure punctuation leftovers with no alphanumeric characters
    if cleaned and not re.search(r"[A-Za-z0-9]", cleaned):
        return ""
    return cleaned


def enforce_non_overlapping_cues(segments: list[TranscriptionSegment]) -> list[TranscriptionSegment]:
    """
    Guarantee strictly non-overlapping subtitle cues (next.start >= prev.end)
    and merge/deduplicate simultaneous or back-to-back identical lines.
    At most ONE subtitle cue is ever active at any timestamp.
    """
    if not segments:
        return []

    ordered = sorted(segments, key=lambda s: (max(0.0, float(s.start)), max(0.0, float(s.end))))
    result: list[TranscriptionSegment] = []

    for seg in ordered:
        start_t = max(0.0, float(seg.start))
        end_t = max(start_t + 0.05, float(seg.end))
        text = seg.text.strip()
        if not text:
            continue

        if result:
            prev = result[-1]
            # Merge/skip duplicate or near-duplicate overlapping cues
            if text.lower() == prev.text.lower() and start_t <= prev.end + 0.15:
                result[-1] = TranscriptionSegment(
                    start=prev.start,
                    end=max(prev.end, end_t),
                    text=prev.text,
                    words=prev.words or getattr(seg, "words", []),
                    avg_logprob=prev.avg_logprob,
                    no_speech_prob=prev.no_speech_prob,
                )
                continue

            # Clamp earlier cue's end_sec so it never overlaps next.start_sec
            if prev.end > start_t:
                clamped_prev_end = round(start_t, 3)
                if clamped_prev_end - prev.start < 0.08:
                    # Previous cue was completely overlapped/subsumed; replace it
                    result.pop()
                else:
                    result[-1] = TranscriptionSegment(
                        start=prev.start,
                        end=clamped_prev_end,
                        text=prev.text,
                        words=prev.words,
                        avg_logprob=prev.avg_logprob,
                        no_speech_prob=prev.no_speech_prob,
                    )

        result.append(
            TranscriptionSegment(
                start=round(start_t, 3),
                end=round(end_t, 3),
                text=text,
                words=getattr(seg, "words", []) or [],
                avg_logprob=getattr(seg, "avg_logprob", 0.0),
                no_speech_prob=getattr(seg, "no_speech_prob", 0.0),
                segment_id=getattr(seg, "segment_id", ""),
                source_audio_hash=getattr(seg, "source_audio_hash", ""),
                original_text=getattr(seg, "original_text", ""),
                source_language=getattr(seg, "source_language", ""),
                model_used=getattr(seg, "model_used", ""),
                task_used=getattr(seg, "task_used", ""),
                pipeline_version=getattr(seg, "pipeline_version", "v4"),
            )
        )

    return result


def _sanitize_segment_list(segments: list[TranscriptionSegment]) -> list[TranscriptionSegment]:
    """Sanitize segment text, clamp timestamps, deduplicate, and enforce zero overlap."""
    sanitized: list[TranscriptionSegment] = []
    prev_text = ""
    for s in segments:
        clean_text = sanitize_english_text(s.text)
        if not clean_text:
            continue
        # Avoid exact duplicate back-to-back lines
        if clean_text.lower() == prev_text.lower():
            continue
        start_t = max(0.0, s.start)
        end_t = max(start_t + 0.05, s.end)
        sanitized_words = []
        for w in (getattr(s, "words", None) or []):
            w_clean = sanitize_english_text(getattr(w, "word", ""))
            if w_clean:
                sanitized_words.append(
                    type(w)(word=w_clean, start=w.start, end=w.end, probability=getattr(w, "probability", 1.0))
                )
        sanitized.append(
            TranscriptionSegment(
                start=start_t,
                end=end_t,
                text=clean_text,
                words=sanitized_words,
                avg_logprob=s.avg_logprob,
                no_speech_prob=s.no_speech_prob,
                segment_id=getattr(s, "segment_id", ""),
                source_audio_hash=getattr(s, "source_audio_hash", ""),
                original_text=getattr(s, "original_text", ""),
                source_language=getattr(s, "source_language", ""),
                model_used=getattr(s, "model_used", ""),
                task_used=getattr(s, "task_used", ""),
                pipeline_version=getattr(s, "pipeline_version", "v4"),
            )
        )
        prev_text = clean_text
    return enforce_non_overlapping_cues(sanitized)
    return sanitized


def _translate_segments_with_gemini(
    segments: list[TranscriptionSegment],
    api_key: str,
    source_language: str,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> list[TranscriptionSegment]:
    from services.gemini_resolver import generate_content_with_fallback

    BATCH_SIZE = 25
    translated: list[TranscriptionSegment] = []
    total_batches = max(1, (len(segments) + BATCH_SIZE - 1) // BATCH_SIZE)

    for batch_idx, batch_start in enumerate(range(0, len(segments), BATCH_SIZE), start=1):
        if progress_cb:
            try:
                progress_cb(f"Translating subtitles to English (batch {batch_idx}/{total_batches})...")
            except Exception:
                pass
        batch = segments[batch_start : batch_start + BATCH_SIZE]
        batch_payload = [
            {"i": idx, "start": round(s.start, 2), "end": round(s.end, 2), "text": s.text}
            for idx, s in enumerate(batch)
        ]
        prompt = (
            f"You are an expert film translator and subtitle editor. "
            f"Translate the following timestamped subtitle segments from {source_language} into concise, "
            "accurate, natural English subtitles for video overlay.\n\n"
            "Rules:\n"
            "1. Output strictly valid JSON format: a list of objects with keys 'i', 'start', 'end', and 'text'.\n"
            "2. The 'text' MUST be strictly in English only. NEVER include any Urdu or foreign non-Latin characters.\n"
            "3. Preserve the exact 'start' and 'end' timestamps for each segment 'i' (1-to-1 alignment).\n"
            "4. Keep each subtitle line concise (5 to 7 words where possible).\n\n"
            f"Input Segments ({source_language}):\n{json.dumps(batch_payload, separators=(',', ':'), ensure_ascii=False)}"
        )

        resp, _ = generate_content_with_fallback(
            api_key=api_key,
            contents=prompt,
            generation_config={"response_mime_type": "application/json", "temperature": 0.2},
            timeout=45.0,
        )

        raw_text = (resp.text or "").strip()
        if "```json" in raw_text:
            raw_text = raw_text.split("```json", 1)[1].split("```", 1)[0].strip()
        elif "```" in raw_text:
            raw_text = raw_text.split("```", 1)[1].split("```", 1)[0].strip()

        data = json.loads(raw_text)
        if not isinstance(data, list):
            raise ValueError(f"Gemini translation batch {batch_idx} did not return a JSON list.")

        mapping: dict[int, str] = {}
        seen_ids: set[int] = set()
        for item in data:
            if not isinstance(item, dict) or "i" not in item or "text" not in item:
                continue
            seg_id = int(item["i"])
            if seg_id < 0 or seg_id >= len(batch):
                raise ValueError(f"Gemini translation batch {batch_idx} returned out-of-range segment ID {seg_id}.")
            if seg_id in seen_ids:
                raise ValueError(f"Gemini translation batch {batch_idx} returned duplicate segment ID {seg_id}.")
            seen_ids.add(seg_id)
            mapping[seg_id] = str(item["text"]).strip()

        missing_ids = [idx for idx in range(len(batch)) if idx not in mapping or not mapping[idx]]
        if missing_ids:
            # Bounded 1-time retry for only the invalid/missing segments
            retry_payload = [
                {"i": idx, "start": round(batch[idx].start, 2), "end": round(batch[idx].end, 2), "text": batch[idx].text}
                for idx in missing_ids
            ]
            retry_prompt = (
                f"Translate ONLY these missing segments from {source_language} to concise, faithful English. "
                "Output strictly valid JSON list of objects with keys 'i' and 'text', preserving exact 'i' values.\n\n"
                f"{json.dumps(retry_payload, separators=(',', ':'), ensure_ascii=False)}"
            )
            retry_resp, _ = generate_content_with_fallback(
                api_key=api_key,
                contents=retry_prompt,
                generation_config={"response_mime_type": "application/json", "temperature": 0.1},
                timeout=30.0,
            )
            retry_raw = (retry_resp.text or "").strip()
            if "```json" in retry_raw:
                retry_raw = retry_raw.split("```json", 1)[1].split("```", 1)[0].strip()
            elif "```" in retry_raw:
                retry_raw = retry_raw.split("```", 1)[1].split("```", 1)[0].strip()
            retry_data = json.loads(retry_raw)
            if not isinstance(retry_data, list):
                raise ValueError(f"Gemini retry batch {batch_idx} did not return a JSON list.")
            retry_seen: set[int] = set()
            for item in retry_data:
                if not isinstance(item, dict) or "i" not in item or "text" not in item:
                    raise ValueError(f"Gemini retry batch {batch_idx} returned malformed item: {item!r}")
                rid = int(item["i"])
                if rid not in missing_ids:
                    raise ValueError(f"Gemini retry batch {batch_idx} returned unexpected segment ID {rid}.")
                if rid in retry_seen:
                    raise ValueError(f"Gemini retry batch {batch_idx} returned duplicate segment ID {rid}.")
                retry_seen.add(rid)
                cleaned_retry = sanitize_english_text(str(item["text"]))
                if cleaned_retry:
                    mapping[rid] = str(item["text"]).strip()

        still_missing = [idx for idx in range(len(batch)) if idx not in mapping or not mapping[idx]]
        if still_missing:
            raise ValueError(f"Gemini translation batch {batch_idx} missing segments after retry: {still_missing}")

        for idx, s in enumerate(batch):
            t_text = mapping[idx]
            translated.append(
                TranscriptionSegment(
                    start=s.start,
                    end=s.end,
                    text=t_text,
                    words=[],
                    avg_logprob=s.avg_logprob,
                    no_speech_prob=s.no_speech_prob,
                )
            )

    return translated


def translate_and_sanitize_to_english(
    segments: list[TranscriptionSegment],
    gemini_api_key: Optional[str] = None,
    source_language: str = "ur",
    audio_path: Optional[Path] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> list[TranscriptionSegment]:
    """
    Translates non-English subtitle segments to English and sanitizes the output.
    Ensures timestamps stay strictly aligned and zero non-English characters leak.
    """
    if not segments:
        return []

    # If all segments are already English, sanitize and return
    if not has_non_latin_script_in_segments(segments) and source_language.lower() in ("en", "english"):
        return _sanitize_segment_list(segments)

    # 1. Try Google Gemini batch translation if key is available
    api_key = gemini_api_key or os.getenv("GEMINI_API_KEY")
    if api_key:
        from services.gemini_matcher import SmartSceneMatcher
        if SmartSceneMatcher.is_api_key_valid(api_key):
            try:
                translated = _translate_segments_with_gemini(
                    segments, api_key, source_language, progress_cb=progress_cb
                )
                if translated and len(translated) == len(segments):
                    # Retry any individual segments that still contain non-Latin script
                    leftover_idxs = [i for i, seg in enumerate(translated) if has_non_latin_script(seg.text)]
                    if leftover_idxs:
                        try:
                            retry_input = [segments[i] for i in leftover_idxs]
                            retried = _translate_segments_with_gemini(
                                retry_input, api_key, source_language, progress_cb=progress_cb
                            )
                            for pos, orig_i in enumerate(leftover_idxs):
                                if pos < len(retried) and not has_non_latin_script(retried[pos].text):
                                    translated[orig_i] = retried[pos]
                        except Exception:
                            pass
                    return _sanitize_segment_list(translated)
            except Exception as e:
                logger.warning("Gemini subtitle translation failed (%s), falling back to offline translator", e)

    # 2. Reliable Whisper speech-to-English translation fallback (uses cached result or pooled model)
    if audio_path and Path(audio_path).exists():
        try:
            from database.db import get_cached_transcription
            from utils.file_helpers import compute_file_hash
            from utils.config import get_config
            from services.transcriber import (
                TRANSCRIPTION_PIPELINE_VERSION,
                TranscriptionService,
                _segments_from_json,
            )

            cfg = get_config()
            file_hash = compute_file_hash(Path(audio_path))
            cached_tl = get_cached_transcription(
                file_hash,
                task="translate",
                model_used=cfg.whisper_model_size,
                pipeline_version=TRANSCRIPTION_PIPELINE_VERSION,
            )
            if cached_tl and cached_tl["segments_json"]:
                cached_segs = _segments_from_json(cached_tl["segments_json"])
                if cached_segs:
                    return _sanitize_segment_list(cached_segs)

            if progress_cb:
                try:
                    progress_cb("Falling back to offline Whisper English translation...")
                except Exception:
                    pass
            ts = TranscriptionService()
            whisper_res = ts.transcribe(
                Path(audio_path),
                language=source_language,
                task="translate",
                word_timestamps=True,
                chunk_subtitles=True,
                max_words_per_chunk=6,
                use_cache=True,
            )
            if whisper_res and whisper_res.segments:
                return _sanitize_segment_list(whisper_res.segments)
        except Exception as we:
            logger.warning("Whisper translation fallback failed: %s", we)

    # 3. Deterministic offline translation dictionary & sanitization fallback (when no audio_path)
    fallback_segments = []
    untranslated_count = 0
    for s in segments:
        eng_words = []
        for word in s.text.split():
            clean_w = word.strip("،؛؟۔.,!?:;")
            trailing = word[len(word.rstrip("،؛؟۔.,!?:;")):]
            punct = trailing if all(ch in ".,!?:;" for ch in trailing) else ""
            if clean_w in URDU_TO_ENGLISH_FALLBACK:
                eng_words.append(URDU_TO_ENGLISH_FALLBACK[clean_w] + punct)
            else:
                latin = sanitize_english_text(clean_w)
                if latin:
                    eng_words.append(latin + punct)

        translated_text = " ".join(eng_words).strip()
        if not translated_text:
            untranslated_count += 1
            continue

        fallback_segments.append(
            TranscriptionSegment(
                start=s.start,
                end=s.end,
                text=translated_text,
                words=[],
                avg_logprob=s.avg_logprob,
                no_speech_prob=s.no_speech_prob,
            )
        )

    if untranslated_count > 0:
        logger.warning(
            "Offline translation fallback flagged %d/%d untranslatable non-Latin segment(s) for review (omitted instead of inventing text).",
            untranslated_count, len(segments),
        )

    return _sanitize_segment_list(fallback_segments)


# ─────────────────────────────────────────────────────────────────────────────
# Subtitle Engine
# ─────────────────────────────────────────────────────────────────────────────

class SubtitleEngine:
    """
    Converts TranscriptionResult → clean, high-impact 2K ASS or SRT subtitle file.
    Supports dynamic colors, outline mode, and solid/semi-transparent background box.
    Enforces strictly English-only subtitles regardless of narration language.
    """

    def __init__(
        self,
        color: str = "#FFFFFF",
        text_color: Optional[str] = None,
        highlight_color: str = "#FFFF00",
        has_bg_box: bool = False,
        bg_style: str = "outline",
        bg_color: str = "#000000",
        bg_opacity: float = 0.5,
        box_padding: float = 14.0,
        stroke_color: str = "#000000",
        stroke_thickness: float = 3.5,
        word_highlight: bool = False,
        font_size: int = 58,
        font_name: str = "Arial",
        bold: bool = True,
        italic: bool = False,
        alignment: int = 2,
        vertical_margin: int = 90,
        max_chars_per_line: int = 38,
        resolution: str = "2k",
        gemini_api_key: Optional[str] = None,
        ensure_english: bool = True,
        **kwargs: Any,
    ) -> None:
        self.resolution = resolution.lower()
        res_pair = SUBTITLE_RESOLUTIONS.get(self.resolution, (_PLAY_RES_X, _PLAY_RES_Y))
        self.play_res_x, self.play_res_y = res_pair
        self.gemini_api_key = gemini_api_key or os.getenv("GEMINI_API_KEY")
        self.ensure_english = ensure_english

        effective_text_color = text_color if text_color is not None else color
        primary_ass = to_ass_color(effective_text_color, alpha=0)
        secondary_ass = to_ass_color(highlight_color, alpha=0)

        # Check whether background box mode is requested
        use_box = has_bg_box or bg_style in ("solid_black", "semi_transparent_black", "solid_box", "transparent_box")

        if use_box:
            borderstyle = 3  # Opaque/semi-transparent bounding box
            outline_width = max(4.0, min(float(box_padding), 35.0))  # Box padding margin around text
            # Determine alpha for background box
            if bg_style == "solid_black" or bg_opacity >= 0.95:
                alpha_val = 0      # Fully solid
            else:
                alpha_val = int(round((1.0 - bg_opacity) * 255))
            back_ass = to_ass_color(bg_color, alpha=alpha_val)
            outline_ass = back_ass
        else:
            borderstyle = 1  # Standard high-contrast solid outline
            outline_width = stroke_thickness
            outline_ass = to_ass_color(stroke_color, alpha=0)
            back_ass = "&H00000000"

        self.style = SubtitleStyle(
            primary_colour=primary_ass,
            secondary_colour=secondary_ass,
            outline_colour=outline_ass,
            back_colour=back_ass,
            borderstyle=borderstyle,
            outline_width=outline_width,
            shadow_depth=0.0,
            font_name=font_name,
            font_size=font_size,
            bold=bold,
            italic=italic,
            alignment=alignment,
            margin_v=vertical_margin,
        )

        self.word_highlight = word_highlight
        self.max_chars_per_line = max_chars_per_line
        self._english_cache: dict[tuple[int, int, str, bool], list[TranscriptionSegment]] = {}

        logger.info(
            "SubtitleEngine configured: Font=%s (%dpt), Primary=%s, BorderStyle=%d (Box=%s), Alignment=%d",
            font_name, font_size, primary_ass, borderstyle, use_box, alignment
        )

    # ── Public API ─────────────────────────────────────────────────────────────

    def _prepare_segments(
        self,
        transcription: TranscriptionResult,
        do_english: bool,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> list[TranscriptionSegment]:
        cache_key = (
            id(transcription),
            len(transcription.segments),
            (transcription.language or "").lower(),
            bool(do_english),
        )
        if cache_key in self._english_cache:
            return list(self._english_cache[cache_key])

        segments = list(transcription.segments)
        if do_english and (
            has_non_latin_script_in_segments(segments)
            or (transcription.language and transcription.language.lower() not in ("en", "english"))
        ):
            segments = translate_and_sanitize_to_english(
                segments,
                gemini_api_key=self.gemini_api_key,
                source_language=transcription.language or "ur",
                audio_path=getattr(transcription, "audio_path", None),
                progress_cb=progress_cb,
            )
        if do_english:
            segments = _sanitize_segment_list(list(segments))
        else:
            segments = enforce_non_overlapping_cues(list(segments))

        self._english_cache[cache_key] = list(segments)
        return segments

    def generate_ass(
        self,
        transcription: TranscriptionResult,
        output_path: Path,
        ensure_english: Optional[bool] = None,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> Path:
        """
        Write an ASS subtitle file from *transcription* to *output_path*.
        If ensure_english is True (default), automatically translates any Urdu or
        non-English script to clean, aligned English subtitles before writing.
        """
        output_path = Path(output_path).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        do_english = self.ensure_english if ensure_english is None else ensure_english
        segments = self._prepare_segments(transcription, do_english, progress_cb=progress_cb)

        if progress_cb:
            try:
                progress_cb("Writing ASS subtitle styling file...")
            except Exception:
                pass
        content = self._build_ass(segments)
        output_path.write_text(content, encoding="utf-8-sig")

        logger.info(
            "ASS subtitles written: %d events → %s (English guaranteed)",
            len(segments), output_path.name,
        )
        return output_path

    def generate_srt(
        self,
        transcription: TranscriptionResult,
        output_path: Path,
        ensure_english: Optional[bool] = None,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> Path:
        """Write a plain SRT subtitle file (strictly English). Returns *output_path*."""
        output_path = Path(output_path).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        do_english = self.ensure_english if ensure_english is None else ensure_english
        segments = self._prepare_segments(transcription, do_english, progress_cb=progress_cb)

        lines: list[str] = []
        for idx, seg in enumerate(segments, start=1):
            text = self._wrap_text(seg.text.strip()).replace("\\N", "\n")
            lines.append(str(idx))
            lines.append(f"{_to_srt_time(seg.start)} --> {_to_srt_time(seg.end)}")
            lines.append(text)
            lines.append("")

        output_path.write_text("\n".join(lines), encoding="utf-8")
        logger.info("SRT subtitles written: %d events → %s (English guaranteed)", len(segments), output_path.name)
        return output_path

    # ── ASS Document Builder ───────────────────────────────────────────────────

    def _build_ass(self, segments: list[TranscriptionSegment]) -> str:
        """Assemble the full ASS document string."""
        header = self._ass_header()
        styles = self._ass_styles()
        events = self._ass_events(segments)
        return "\n".join([header, styles, events])

    def _ass_header(self) -> str:
        return "\n".join([
            "[Script Info]",
            "ScriptType: v4.00+",
            "WrapStyle: 0",
            f"PlayResX: {self.play_res_x}",
            f"PlayResY: {self.play_res_y}",
            "ScaledBorderAndShadow: yes",
            "YCbCr Matrix: TV.601",
        ])

    def _ass_styles(self) -> str:
        lines = [
            "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
            "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
            "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding",
            self.style.to_ass_style_line("Default"),
        ]
        return "\n".join(lines)

    def _ass_events(self, segments: list[TranscriptionSegment]) -> str:
        lines = [
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
        safe_segments = enforce_non_overlapping_cues(list(segments))
        for idx, seg in enumerate(safe_segments):
            start_t = max(0.0, seg.start)
            next_start = safe_segments[idx + 1].start if (idx + 1) < len(safe_segments) else None
            end_t = max(seg.end, start_t + 0.08)
            if next_start is not None and end_t > next_start:
                end_t = max(start_t + 0.04, next_start)

            text = self._segment_to_ass_text(seg)
            if not text.strip():
                continue

            lines.append(
                f"Dialogue: 0,{_to_ass_time(start_t)},{_to_ass_time(end_t)},Default,,0,0,0,,{text}"
            )

        return "\n".join(lines)

    # ── Text Processing ────────────────────────────────────────────────────────

    def _segment_to_ass_text(self, seg: TranscriptionSegment) -> str:
        """
        Convert a segment to ASS dialogue text.
        If word_highlight is enabled, wraps each word in {\\kN} karaoke tags.
        """
        if self.word_highlight and seg.words:
            return self._build_karaoke_text(seg)
        return self._wrap_text(seg.text.strip())

    def _build_karaoke_text(self, seg: TranscriptionSegment) -> str:
        """Build ASS karaoke text with {\\kN} tags per word."""
        parts: list[str] = []
        for word_obj in seg.words:
            duration_cs = int(round((word_obj.end - word_obj.start) * 100))
            duration_cs = max(duration_cs, 1)
            raw_w = sanitize_english_text(word_obj.word) if self.ensure_english else word_obj.word
            if not raw_w.strip():
                continue
            word_text = raw_w.replace("{", "(").replace("}", ")")
            parts.append(f"{{\\k{duration_cs}}}{word_text.strip()}")
        return " ".join(parts)

    def _wrap_text(self, text: str) -> str:
        """
        Wrap subtitle text with ASS line break (\\N).
        Balances 2-line wraps so neither line looks awkward or overflows the box margin.
        """
        text = text.strip()
        if not text or len(text) <= self.max_chars_per_line:
            return text

        words = text.split()
        if len(words) <= 1:
            return text

        # If it fits within 2 lines, balance split point near the center
        if len(text) <= self.max_chars_per_line * 2:
            best_idx = 1
            min_diff = float("inf")
            for i in range(1, len(words)):
                l1 = " ".join(words[:i])
                l2 = " ".join(words[i:])
                if len(l1) <= self.max_chars_per_line and len(l2) <= self.max_chars_per_line:
                    diff = abs(len(l1) - len(l2))
                    if diff < min_diff:
                        min_diff = diff
                        best_idx = i
            if min_diff != float("inf"):
                return f"{' '.join(words[:best_idx])}\\N{' '.join(words[best_idx:])}"

        # Fallback greedy wrap for 3+ lines
        lines: list[str] = []
        current = ""

        for word in words:
            test = (current + " " + word).strip()
            if len(test) > self.max_chars_per_line and current:
                lines.append(current)
                current = word
            else:
                current = test

        if current:
            lines.append(current)

        return r"\N".join(lines)
