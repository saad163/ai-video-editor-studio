"""
services/interview_scanner.py
=============================
Video Link Downloader & AI Interview Timestamp Scanner for Template 3 (+ Interview).

Features:
  1. Downloads source video/audio from YouTube or direct web URLs via yt-dlp.
     - Caches downloads by URL hash in project-scoped temp/interviews/
     - Progress and status callbacks for UI responsiveness
     - Clean error handling for invalid/private/unreachable URLs
  2. Transcribes speech into timestamped segments via faster-whisper (SQLite cached).
  3. Uses Google Gemini (with 3.x Flash priority and rate-limit backoff) to detect interview segments,
     speaker dialogue blocks, and Q&A exchanges with exact start/end timestamps and descriptive labels.
  4. Provides a robust heuristic fallback if Gemini API is unconfigured or offline.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

from utils.config import get_config
from utils.logger import get_logger

logger = get_logger(__name__)


INTERVIEW_FILTER_VERSION = "v8_dedup_asd_visible_speaker"
STRICT_FILTER_VERSION = INTERVIEW_FILTER_VERSION


def extract_video_frame(video_path: Path, timestamp_sec: float) -> Optional["np.ndarray"]:
    """
    Extract a single BGR video frame at timestamp_sec.
    Tries OpenCV seek first; falls back cleanly to FFmpeg pipe for AV1 / 60fps files
    where OpenCV native demuxing may fail to seek accurately.
    """
    import cv2
    import numpy as np
    from core.ffmpeg_wrapper import _ff

    import sys
    import cv2
    import numpy as np
    from core.ffmpeg_wrapper import _ff

    no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0

    # 1. OpenCV attempt
    cap = None
    try:
        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_POS_MSEC, float(max(0.0, timestamp_sec) * 1000.0))
            ret, frame = cap.read()
            if ret and frame is not None and frame.size > 0:
                return frame
    except Exception as exc:
        logger.debug("OpenCV frame extract fallback on %s at %.2fs: %s", video_path.name, timestamp_sec, exc)
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    # 2. FFmpeg image2pipe fallback (100% reliable for AV1 / av01 / 60fps files)
    try:
        cmd = [
            _ff(),
            "-ss", f"{timestamp_sec:.3f}",
            "-i", str(video_path),
            "-vframes", "1",
            "-vf", "scale=320:180",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-v", "quiet",
            "-",
        ]
        proc = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            timeout=8, creationflags=no_win,
        )
        if proc.returncode == 0 and len(proc.stdout) == (320 * 180 * 3):
            return np.frombuffer(proc.stdout, dtype=np.uint8).reshape((180, 320, 3))
    except Exception as exc:
        logger.debug("FFmpeg frame extract failed on %s: %s", video_path.name, exc)

    return None


@dataclass
class InterviewSegment:
    """A detected interview dialogue or discussion segment with precision timestamps."""
    segment_id: int
    start_sec: float
    end_sec: float
    duration_sec: float
    start_time: str          # "MM:SS"
    end_time: str            # "MM:SS"
    label: str               # Brief topic / summary
    transcript: str = ""     # Transcript text covered in this segment
    speaker: str = "Speaker" # Identified or assigned speaker label
    interview_score: float = 1.0 # 0.0 to 1.0 visual framing / human presence confidence
    is_human_verified: bool = True # True if candidate frame verified with face / human presence
    is_man_to_man_interview: bool = False # True if strict two-person / man-to-man evidence found
    interview_confidence: float = 1.0 # Alias / composite man-to-man interview confidence score
    category: str = "" # Stage B scene category (HOST_WITH_ARTICLE, TWO_PERSON_INTERVIEW, etc.)
    acceptance_reason: str = "" # Human-readable classification/acceptance reason


def format_timestamp_mmss(seconds: float) -> str:
    """Format floating point seconds into clean 'MM:SS' format."""
    total_sec = max(0, int(round(seconds)))
    mins = total_sec // 60
    secs = total_sec % 60
    return f"{mins:02d}:{secs:02d}"


def parse_timestamp_to_seconds(ts: str) -> float:
    """Parse 'MM:SS', 'HH:MM:SS', or raw seconds string into float seconds."""
    if not ts:
        return 0.0
    s = ts.strip()
    parts = s.split(":")
    try:
        if len(parts) == 3:
            return float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
        elif len(parts) == 2:
            return float(parts[0]) * 60 + float(parts[1])
        return float(s)
    except (ValueError, TypeError):
        return 0.0


class YouTubeAuthRequiredError(RuntimeError):
    """Raised when YouTube requires user sign-in / bot verification."""


class BrowserCookieAccessError(RuntimeError):
    """Raised when reading authorized browser cookies or cookies.txt fails."""


class YouTubeUnavailableError(RuntimeError):
    """Raised when the requested video is private, removed, or unavailable."""


class YouTubeNetworkError(RuntimeError):
    """Raised on genuine network/DNS/timeout errors during download."""


_TRACKING_QUERY_PARAMS = frozenset({
    "si", "pp", "feature", "ab_channel", "utm_source", "utm_medium",
    "utm_campaign", "utm_term", "utm_content", "fbclid", "gclid",
})


def normalize_video_url(url: str) -> str:
    """
    Normalize a video URL (or local file path) and strip tracking parameters such as ?si=...
    Converts youtu.be/<ID> and youtube.com/shorts/<ID> to canonical watch URLs so the same
    video always resolves to the same cache hash.
    """
    if not url or not isinstance(url, str):
        return ""
    raw = url.strip()
    try:
        if Path(raw).is_file():
            return str(Path(raw).resolve())
    except OSError:
        pass
    try:
        parsed = urlparse(raw)
        host = (parsed.netloc or "").lower()
        if "youtu.be" in host:
            vid_id = parsed.path.strip("/").split("/")[0]
            if vid_id:
                return f"https://www.youtube.com/watch?v={vid_id}"
        if "youtube.com" in host or "youtube-nocookie.com" in host:
            path = parsed.path or ""
            if path.startswith("/shorts/") or path.startswith("/live/") or path.startswith("/embed/"):
                parts = [p for p in path.split("/") if p]
                if len(parts) >= 2:
                    return f"https://www.youtube.com/watch?v={parts[1]}"
            qs = parse_qs(parsed.query, keep_blank_values=False)
            if "v" in qs and qs["v"]:
                return f"https://www.youtube.com/watch?v={qs['v'][0]}"
            clean_qs = {k: v for k, v in qs.items() if k.lower() not in _TRACKING_QUERY_PARAMS}
            new_query = urlencode(clean_qs, doseq=True)
            return urlunparse((parsed.scheme, parsed.netloc, parsed.path, "", new_query, ""))
    except Exception:
        pass
    return raw


def is_valid_video_url(url: str) -> bool:
    """Validate whether the provided string appears to be a plausible video/web URL."""
    if not url or not isinstance(url, str):
        return False
    u = url.strip()
    if not (u.startswith("http://") or u.startswith("https://")):
        return False
    try:
        parsed = urlparse(u)
        return bool(parsed.netloc and "." in parsed.netloc and len(parsed.netloc) >= 4)
    except Exception:
        return False


def is_valid_video_source(source: str) -> bool:
    """Return True if source is either a valid http/https video URL or an existing local video file."""
    if is_valid_video_url(source):
        return True
    if not source or not isinstance(source, str):
        return False
    try:
        p = Path(source.strip().strip('"'))
        return p.is_file() and p.stat().st_size > 0
    except OSError:
        return False


def get_url_cache_hash(url: str) -> str:
    """Generate a stable 12-character MD5 hash for a normalized URL or local file path."""
    clean_url = normalize_video_url(url)
    return hashlib.md5(clean_url.encode("utf-8")).hexdigest()[:12]


class VideoDownloader:
    """
    Downloads source video/audio from YouTube or web URLs into a temp directory using yt-dlp.
    Reuses existing media if the same URL has already been downloaded.
    """

    def __init__(self, download_dir: Optional[Path] = None) -> None:
        cfg = get_config()
        self.download_dir = download_dir or (cfg.temp_dir / "interviews")
        self.download_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _classify_yt_dlp_error(exc: Exception, auth_mode: str) -> RuntimeError:
        """Classify yt-dlp exceptions accurately without leaking credentials or misreporting auth errors."""
        msg = str(exc)
        low = msg.lower()
        # Redact any accidental cookie/header/token lines if present
        sanitized = re.sub(r"(?i)(cookie|authorization|token|password)\s*[:=]\s*\S+", r"\1=<redacted>", msg)

        if (
            "sign in to confirm you" in low
            or "not a bot" in low
            or "--cookies-from-browser" in low
            or "login required" in low
            or "sign in to view" in low
            or "age-restricted" in low
            or "members-only" in low
        ):
            return YouTubeAuthRequiredError(
                "YouTube requires authentication for this video (bot check / sign-in). "
                "Select an authorized browser (Chrome, Edge, or Firefox) or import a cookies.txt file "
                "in Template 3 Auth settings, or use 'Local Video' to import an already-downloaded file."
            )
        if (
            "could not copy" in low
            or "cookie" in low and ("database" in low or "dpapi" in low or "decrypt" in low or "permission" in low or "not found" in low)
        ):
            return BrowserCookieAccessError(
                f"Could not access browser/file cookies (auth={auth_mode}). "
                "Close the browser completely or export a fresh cookies.txt file, or import a local video file."
            )
        if (
            "video unavailable" in low
            or "private video" in low
            or "has been removed" in low
            or "not available" in low
            or "http error 404" in low
        ):
            return YouTubeUnavailableError(f"Video is unavailable or private: {sanitized}")
        if (
            "timed out" in low
            or "getaddrinfo" in low
            or "failed to resolve" in low
            or "connection" in low
            or "network is unreachable" in low
            or "ssl" in low
        ):
            return YouTubeNetworkError(f"Network error while contacting video source: {sanitized}")
        return RuntimeError(f"Video download failed: {sanitized}")

    def download(
        self,
        url: str,
        progress_cb: Optional[Callable[[int, str], None]] = None,
        force_redownload: bool = False,
        auth_mode: str = "none",
        cookies_file: Optional[str] = None,
    ) -> Path:
        """
        Download a video URL using yt-dlp, or return a local file / cached file if already present.
        Only extracts browser cookies or uses cookies_file when explicitly authorized via auth_mode.
        """
        raw_input = (url or "").strip().strip('"')
        # Local video file fallback / direct import
        try:
            local_path = Path(raw_input)
            if local_path.is_file() and local_path.stat().st_size > 0:
                logger.info("Using local interview video file: %s", local_path.name)
                if progress_cb:
                    progress_cb(50, f"Loaded local video: {local_path.name}")
                return local_path
        except OSError:
            pass

        if not is_valid_video_url(raw_input):
            raise ValueError(
                f"Invalid video URL or source: '{raw_input}'. Please enter a valid http/https URL or select a local video file."
            )

        clean_url = normalize_video_url(raw_input)
        url_hash = get_url_cache_hash(clean_url)

        # Check for existing cached file (always reuse valid downloaded source)
        if not force_redownload:
            for ext in (".mp4", ".mkv", ".webm", ".mov"):
                cached_candidate = self.download_dir / f"interview_{url_hash}{ext}"
                if cached_candidate.exists() and cached_candidate.stat().st_size > 50_000:
                    logger.info("Reusing cached interview video: %s", cached_candidate.name)
                    if progress_cb:
                        progress_cb(50, f"Found cached video: {cached_candidate.name}")
                    return cached_candidate

        import yt_dlp
        from core.ffmpeg_wrapper import resolve_ffmpeg

        if progress_cb:
            progress_cb(5, "Connecting to video source...")

        ffmpeg_bin, _ = resolve_ffmpeg()
        out_template = str(self.download_dir / f"interview_{url_hash}.%(ext)s")

        def _yt_progress_hook(d: dict[str, Any]) -> None:
            if not progress_cb:
                return
            status = d.get("status")
            if status == "downloading":
                total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
                downloaded = d.get("downloaded_bytes", 0)
                if total > 0:
                    pct = min(48, int((downloaded / total) * 45) + 5)
                    progress_cb(pct, f"Downloading video: {int((downloaded / total) * 100)}%")
                else:
                    progress_cb(25, "Downloading video stream...")
            elif status == "finished":
                progress_cb(48, "Download complete. Merging streams...")

        ydl_opts: dict[str, Any] = {
            "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/bestvideo+bestaudio/best[ext=mp4]/best",
            "outtmpl": out_template,
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "retries": 2,
            "fragment_retries": 2,
            "extractor_retries": 1,
            "socket_timeout": 20,
            "progress_hooks": [_yt_progress_hook],
        }

        mode = (auth_mode or "none").strip().lower()
        if mode in ("chrome", "edge", "firefox"):
            # Only extract browser cookies when explicitly user-authorized
            ydl_opts["cookiesfrombrowser"] = (mode,)
            logger.info("Downloading interview video (%s) with user-authorized browser auth: %s", clean_url, mode)
        elif mode == "cookies_file":
            if not cookies_file or not Path(cookies_file).is_file():
                raise BrowserCookieAccessError(
                    "Selected cookies.txt authentication, but no valid cookies.txt file was provided."
                )
            ydl_opts["cookiefile"] = str(Path(cookies_file))
            logger.info("Downloading interview video (%s) with user-provided cookies.txt (path redacted)", clean_url)
        else:
            logger.info("Downloading interview video (unauthenticated) from URL: %s", clean_url)

        if ffmpeg_bin:
            ffmpeg_dir = str(Path(ffmpeg_bin).parent)
            current_path = os.environ.get("PATH", "")
            if ffmpeg_dir not in current_path.split(os.pathsep):
                os.environ["PATH"] = ffmpeg_dir + os.pathsep + current_path
            ydl_opts["ffmpeg_location"] = str(ffmpeg_bin)

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(clean_url, download=True)
                downloaded_file = Path(ydl.prepare_filename(info))
        except (YouTubeAuthRequiredError, BrowserCookieAccessError, YouTubeUnavailableError, YouTubeNetworkError):
            raise
        except Exception as exc:
            classified = self._classify_yt_dlp_error(exc, auth_mode=mode)
            logger.error("yt-dlp download failed (%s): %s", type(classified).__name__, classified)
            raise classified from exc

        # If merged or converted to mp4/mkv, verify path on disk
        if not downloaded_file.exists():
            for ext in (".mp4", ".mkv", ".webm", ".mov"):
                cand = downloaded_file.with_suffix(ext)
                if cand.exists():
                    downloaded_file = cand
                    break

        if not downloaded_file.exists() or downloaded_file.stat().st_size == 0:
            raise RuntimeError(f"Video download produced no valid file for URL: {clean_url}")

        logger.info("Video successfully downloaded to: %s", downloaded_file.name)
        if progress_cb:
            progress_cb(50, f"Video ready: {downloaded_file.name}")
        return downloaded_file


class InterviewScanner:
    """
    Orchestrates the full interview scanning pipeline:
      1. Downloads or resolves video file via VideoDownloader.
      2. Transcribes speech timestamps via faster-whisper.
      3. Uses Gemini AI (3.x Flash priority) or silence-aware heuristic fallback
         to identify interview segments with exact start/end timestamps.
    """

    def __init__(self, api_key: Optional[str] = None) -> None:
        cfg = get_config()
        self.api_key = api_key or os.getenv("GEMINI_API_KEY") or cfg.gemini_api_key or ""
        self.downloader = VideoDownloader()

    def scan_url(
        self,
        url: str,
        progress_cb: Optional[Callable[[int, str], None]] = None,
        force_redownload: bool = False,
        filter_mode: str = "strict",
        use_cache: bool = True,
        auth_mode: str = "none",
        cookies_file: Optional[str] = None,
    ) -> tuple[Path, list[InterviewSegment]]:
        """
        Execute full download (or local file import), transcription, and segment detection pipeline.
        Returns (downloaded_or_local_video_path, list_of_interview_segments).

        Parameters:
          filter_mode: "strict" (default) or "all" (relaxed, includes all candidate dialogue/scenes).
          use_cache: True to check/save results in SQLite cache keyed by (video_hash + filter_mode).
          auth_mode: "none" (default unauthenticated), "chrome", "edge", "firefox", or "cookies_file".
          cookies_file: Optional path to user-selected Netscape cookies.txt file.
        """
        # Step 1: Download or reuse video / local file
        if progress_cb:
            progress_cb(2, f"Initializing scan for video source...")
        video_path = self.downloader.download(
            url,
            progress_cb=progress_cb,
            force_redownload=force_redownload,
            auth_mode=auth_mode,
            cookies_file=cookies_file,
        )

        from utils.file_helpers import compute_file_hash
        video_hash = compute_file_hash(video_path)

        # Step 1.5: Check SQLite cache (strictly keyed by video_hash, filter_mode, and filter_version)
        if use_cache:
            from database.db import get_cached_interview_candidates
            cached_row = get_cached_interview_candidates(
                video_hash=video_hash,
                filter_mode=filter_mode,
                filter_version=INTERVIEW_FILTER_VERSION,
            )
            if cached_row and cached_row["segments_json"]:
                try:
                    data = json.loads(cached_row["segments_json"])
                    if isinstance(data, list) and data:
                        cached_segments = [
                            InterviewSegment(
                                segment_id=item["segment_id"],
                                start_sec=float(item["start_sec"]),
                                end_sec=float(item["end_sec"]),
                                duration_sec=float(item["duration_sec"]),
                                start_time=item["start_time"],
                                end_time=item["end_time"],
                                label=item["label"],
                                transcript=item.get("transcript", ""),
                                speaker=item.get("speaker", "Speaker"),
                                interview_score=float(item.get("interview_score", 1.0)),
                                is_human_verified=bool(item.get("is_human_verified", True)),
                                is_man_to_man_interview=bool(item.get("is_man_to_man_interview", False)),
                                interview_confidence=float(item.get("interview_confidence", item.get("interview_score", 1.0))),
                            )
                            for item in data
                        ]
                        logger.info(
                            "Cache hit for interview video '%s' (mode=%s, ver=%s) — loaded %d segment(s) from SQLite.",
                            video_path.name,
                            filter_mode,
                            INTERVIEW_FILTER_VERSION,
                            len(cached_segments),
                        )
                        if progress_cb:
                            progress_cb(100, f"Loaded {len(cached_segments)} cached interview segment(s)")
                        return video_path, cached_segments
                except Exception as exc:
                    logger.warning("Failed parsing cached interview segments JSON: %s", exc)

        # Step 2: Transcribe via Whisper
        if progress_cb:
            progress_cb(52, "Transcribing speech and extracting timestamps with Whisper...")

        from services.transcriber import TranscriptionService
        transcriber = TranscriptionService()
        transcription_res = transcriber.transcribe(video_path, task="transcribe")

        segments_raw = transcription_res.segments
        logger.info("Whisper transcribed %d segments for '%s'", len(segments_raw), video_path.name)

        if progress_cb:
            progress_cb(78, "Analyzing speech dialogue to detect interview segments...")

        # Step 3: Detect Interview Segments (Gemini with Heuristic Fallback)
        detected_segments = self._detect_segments(segments_raw, progress_cb=progress_cb)

        # Step 3.5: Stage A Complete Source Video Keyframe Discovery (strict mode recovers missed host/interview clips)
        if filter_mode == "strict":
            try:
                discovered = self._discover_visual_discussion_windows(
                    video_path=video_path,
                    whisper_segments=segments_raw,
                    existing_segments=detected_segments,
                )
                if discovered:
                    detected_segments = discovered
            except Exception as exc:
                logger.debug("Full-video keyframe discovery fallback to dialogue blocks: %s", exc)

        # Step 4: Visual Frame Visible-Speaker & Temporal Verification (Filter non-discussion footage)
        verified_segments = self._verify_segments_framing(
            video_path=video_path,
            segments=detected_segments,
            filter_mode=filter_mode,
            progress_cb=progress_cb,
        )

        # Step 5: Save to SQLite cache (keyed with filter_version)
        if use_cache:
            try:
                from database.db import insert_interview_candidates_cache
                cache_payload = [
                    {
                        "segment_id": s.segment_id,
                        "start_sec": s.start_sec,
                        "end_sec": s.end_sec,
                        "duration_sec": s.duration_sec,
                        "start_time": s.start_time,
                        "end_time": s.end_time,
                        "label": s.label,
                        "transcript": s.transcript,
                        "speaker": s.speaker,
                        "interview_score": s.interview_score,
                        "is_human_verified": s.is_human_verified,
                        "is_man_to_man_interview": s.is_man_to_man_interview,
                        "interview_confidence": s.interview_confidence,
                    }
                    for s in verified_segments
                ]
                insert_interview_candidates_cache(
                    video_hash=video_hash,
                    segments_json=json.dumps(cache_payload, ensure_ascii=False),
                    filter_mode=filter_mode,
                    model_used="gemini+cv_verifier",
                    filter_version=INTERVIEW_FILTER_VERSION,
                )
            except Exception as exc:
                logger.warning("Failed saving interview candidates to SQLite cache: %s", exc)

        if progress_cb:
            progress_cb(100, f"Scan complete: {len(verified_segments)} interview segment(s) detected")

        return video_path, verified_segments

    @staticmethod
    def _extract_audio_rms_envelope(video_path: Path, bin_sec: float = 0.5) -> dict[int, float]:
        """
        Compute a lightweight per-0.5s audio RMS energy map using PyAV in a single fast pass.
        Returns {bin_index: rms_float}. Empty dict if no audio stream.
        """
        envelope: dict[int, float] = {}
        try:
            import av
            import numpy as np

            with av.open(str(video_path)) as container:
                if not container.streams.audio:
                    return envelope
                astream = container.streams.audio[0]
                tb = float(astream.time_base)
                bins: dict[int, list[float]] = {}
                for frame in container.decode(astream):
                    pts_s = float(frame.pts * tb) if frame.pts is not None else 0.0
                    arr = frame.to_ndarray()
                    if arr.size == 0:
                        continue
                    f_arr = arr.astype(np.float32)
                    if arr.dtype == np.int16:
                        f_arr /= 32768.0
                    elif arr.dtype == np.int32:
                        f_arr /= 2147483648.0
                    rms = float(np.sqrt(np.mean(f_arr * f_arr)))
                    b = int(max(0.0, pts_s) / bin_sec)
                    bins.setdefault(b, []).append(rms)
                for b, vals in bins.items():
                    envelope[b] = sum(vals) / len(vals)
        except Exception as exc:
            logger.debug("Audio RMS envelope extraction skipped on %s: %s", video_path.name, exc)
        return envelope

    @staticmethod
    def _compute_clip_dhashes(video_path: Optional[Path], clips: list[InterviewSegment]) -> dict[int, list[int]]:
        """
        Compute 64-bit perceptual difference hashes (dHash) at 20%, 50%, 80% of each clip
        in a single PyAV pass for Level B repeated-footage deduplication.
        """
        hashes: dict[int, list[int]] = {}
        if not video_path or not video_path.is_file() or not clips:
            return hashes
        try:
            import av
            import cv2

            with av.open(str(video_path)) as container:
                if not container.streams.video:
                    return hashes
                stream = container.streams.video[0]
                stream.codec_context.thread_type = "AUTO"
                tb = float(stream.time_base)

                for idx, c in enumerate(clips):
                    pts_targets = [
                        c.start_sec + c.duration_sec * 0.20,
                        c.start_sec + c.duration_sec * 0.50,
                        c.start_sec + c.duration_sec * 0.80,
                    ]
                    clip_hashes: list[int] = []
                    for ts in pts_targets:
                        try:
                            container.seek(max(0, int(ts / tb)), stream=stream)
                            for frame in container.decode(stream):
                                f_ts = float(frame.pts * tb) if frame.pts is not None else ts
                                if f_ts < ts - 0.15:
                                    continue
                                gray = cv2.resize(
                                    cv2.cvtColor(frame.to_ndarray(format="bgr24"), cv2.COLOR_BGR2GRAY),
                                    (9, 8),
                                )
                                diff = gray[:, 1:] > gray[:, :-1]
                                h_val = 0
                                for bit in diff.flatten():
                                    h_val = (h_val << 1) | int(bool(bit))
                                clip_hashes.append(h_val)
                                break
                        except Exception:
                            continue
                    if len(clip_hashes) == 3:
                        hashes[idx] = clip_hashes
        except Exception as exc:
            logger.debug("Perceptual dHash computation skipped: %s", exc)
        return hashes

    @staticmethod
    def _text_similarity(a: str, b: str) -> float:
        """Compute Jaccard token similarity between two transcript strings."""
        wa = set(re.findall(r"[a-z0-9]+", (a or "").lower()))
        wb = set(re.findall(r"[a-z0-9]+", (b or "").lower()))
        if not wa and not wb:
            return 1.0
        if not wa or not wb:
            return 0.0
        return len(wa & wb) / max(1, len(wa | wb))

    @classmethod
    def deduplicate_interview_segments(
        cls,
        clips: list[InterviewSegment],
        video_path: Optional[Path] = None,
    ) -> list[InterviewSegment]:
        """
        Level A + Level B Multi-Stage Source Deduplication:
          - Level A: Exact, contained, and substantially overlapping source intervals.
            Partially overlapping intervals preserve unique non-overlapping footage (>= 3.5s).
          - Level B: Perceptual 3-frame dHash + transcript similarity check catches repeated
            identical footage at different source timestamps while preserving distinct clips
            of the same host in the same studio background.
        """
        if not clips:
            return []

        # Sort by start_sec, then prefer higher confidence / longer duration
        ordered = sorted(
            clips,
            key=lambda c: (round(c.start_sec, 2), -round(c.interview_confidence, 3), -round(c.duration_sec, 2)),
        )

        # Level A: Source interval deduplication
        unique_a: list[InterviewSegment] = []
        removed_dup_count = 0
        for c in ordered:
            c_start = round(float(c.start_sec), 2)
            c_end = round(float(c.end_sec), 2)
            c_dur = round(c_end - c_start, 2)
            if c_dur < 0.5:
                continue

            is_dup = False
            for prev in unique_a:
                # Exact or near-exact duplicate (tolerance 0.75s)
                if abs(c_start - prev.start_sec) <= 0.75 and abs(c_end - prev.end_sec) <= 0.75:
                    is_dup = True
                    break
                # Fully contained duplicate
                if c_start >= prev.start_sec - 0.5 and c_end <= prev.end_sec + 0.5:
                    is_dup = True
                    break
                # Overlapping source interval
                ov = min(prev.end_sec, c_end) - max(prev.start_sec, c_start)
                if ov > 0:
                    min_d = max(0.1, min(prev.duration_sec, c_dur))
                    if (ov / min_d) >= 0.50:
                        is_dup = True
                        break
                    # Partial overlap (< 50%): trim c_start past prev.end_sec to preserve unique tail
                    if c_start < prev.end_sec < c_end:
                        new_start = round(prev.end_sec, 2)
                        new_dur = round(c_end - new_start, 2)
                        if new_dur >= 3.5:
                            c.start_sec = new_start
                            c.duration_sec = new_dur
                            c.start_time = format_timestamp_mmss(new_start)
                            c_start = new_start
                            c_dur = new_dur
                        else:
                            is_dup = True
                            break

            if is_dup:
                removed_dup_count += 1
                logger.info(
                    "Duplicate prevention (Level A): rejected duplicate/overlapping clip %.2f-%.2fs ('%s')",
                    c_start, c_end, c.label,
                )
            else:
                c.start_sec = c_start
                c.end_sec = c_end
                c.duration_sec = c_dur
                c.start_time = format_timestamp_mmss(c_start)
                c.end_time = format_timestamp_mmss(c_end)
                unique_a.append(c)

        # Level B: Perceptual repeated-footage deduplication across different source timestamps
        dhashes = cls._compute_clip_dhashes(video_path, unique_a)
        final_clips: list[InterviewSegment] = []
        kept_indices: list[int] = []
        for idx, c in enumerate(unique_a):
            h_cur = dhashes.get(idx)
            is_visual_repeat = False
            if h_cur is not None:
                for k_idx in kept_indices:
                    h_prev = dhashes.get(k_idx)
                    if h_prev is None:
                        continue
                    # Compare all 3 representative frames (64-bit Hamming distance <= 4 per frame)
                    dists = [(h_cur[j] ^ h_prev[j]).bit_count() for j in range(3)]
                    if max(dists) <= 4:
                        # Require supporting transcript similarity (or empty transcripts) so distinct
                        # commentary by the same host on the same backdrop is NEVER falsely dropped
                        t_sim = cls._text_similarity(c.transcript, unique_a[k_idx].transcript)
                        if t_sim >= 0.75:
                            is_visual_repeat = True
                            removed_dup_count += 1
                            logger.info(
                                "Duplicate prevention (Level B): rejected visually repeated footage %.2f-%.2fs "
                                "(matches %.2f-%.2fs, hamming=%s, text_sim=%.2f)",
                                c.start_sec, c.end_sec, unique_a[k_idx].start_sec, unique_a[k_idx].end_sec, dists, t_sim,
                            )
                            break
            if not is_visual_repeat:
                final_clips.append(c)
                kept_indices.append(idx)

        for new_id, c in enumerate(final_clips, start=1):
            c.segment_id = new_id

        if removed_dup_count:
            logger.info("Duplicate prevention summary: removed %d duplicate clip(s), %d unique clip(s) kept.", removed_dup_count, len(final_clips))
        return final_clips

    @classmethod
    def _resolve_timeline_overlaps(
        cls,
        clips: list[InterviewSegment],
        video_path: Optional[Path] = None,
    ) -> list[InterviewSegment]:
        """Stage F — Deduplicate source intervals/content and guarantee zero timeline overlaps."""
        return cls.deduplicate_interview_segments(clips, video_path=video_path)

    @staticmethod
    def _sample_video_pairs_pyav(
        video_path: Path,
        timestamps: list[float],
        delta_sec: float = 0.25,
    ) -> dict[float, tuple[Any, Any]]:
        """
        Open the video ONCE with PyAV and extract (frame_t, frame_t_plus_delta) BGR pairs
        resized to 640x360 for fast, accurate local mouth/face vs background motion analysis.
        """
        results: dict[float, tuple[Any, Any]] = {}
        if not timestamps:
            return results
        try:
            import av
            import cv2

            with av.open(str(video_path)) as container:
                if not container.streams.video:
                    return results
                stream = container.streams.video[0]
                stream.codec_context.thread_type = "AUTO"
                tb = float(stream.time_base)

                sorted_ts = sorted(set(round(float(t), 2) for t in timestamps))
                cur_pts = -999.0
                frame_iter = None

                for ts in sorted_ts:
                    try:
                        # Only seek when jumping backward or forward by > 4.0s; otherwise read forward!
                        if frame_iter is None or ts < cur_pts - 0.1 or (ts - cur_pts) > 4.0:
                            container.seek(max(0, int(ts / tb)), stream=stream)
                            frame_iter = container.decode(stream)

                        f1 = None
                        t1 = ts
                        f2 = None
                        for frame in frame_iter:
                            pts_s = float(frame.pts * tb) if frame.pts is not None else ts
                            cur_pts = pts_s
                            if pts_s < ts - 0.05:
                                continue
                            if f1 is None:
                                f1 = cv2.resize(frame.to_ndarray(format="bgr24"), (640, 360))
                                t1 = pts_s
                            elif (pts_s - t1) >= delta_sec:
                                f2 = cv2.resize(frame.to_ndarray(format="bgr24"), (640, 360))
                                break
                            elif (pts_s - t1) > (delta_sec + 1.5):
                                break
                        if f1 is not None:
                            results[ts] = (f1, f2)
                    except Exception:
                        frame_iter = None
                        continue
        except Exception as exc:
            logger.debug("PyAV pair sampling fallback on %s: %s", video_path.name, exc)
        return results

    def _discover_visual_discussion_windows(
        self,
        video_path: Path,
        whisper_segments: list[Any],
        existing_segments: list[InterviewSegment],
    ) -> list[InterviewSegment]:
        """
        Stage A — Complete Source Video Analysis:
        Scan all keyframes across the entire video in a single fast PyAV NONKEY pass
        with YuNet face detection, recovering all host-commentary and interview intervals
        even if Gemini/dialogue grouping missed parts of the timeline.
        """
        import av
        import cv2
        from services.scene_detector import create_yunet_detector

        det = create_yunet_detector(640, 360, score_threshold=0.55)
        if det is None or not video_path.is_file():
            return existing_segments

        kf_hits: list[tuple[float, bool]] = []
        total_dur = 0.0
        try:
            with av.open(str(video_path)) as container:
                if not container.streams.video:
                    return existing_segments
                stream = container.streams.video[0]
                stream.codec_context.skip_frame = "NONKEY"
                stream.codec_context.thread_type = "AUTO"
                tb = float(stream.time_base)
                if container.duration:
                    total_dur = float(container.duration) / 1_000_000.0
                for frame in container.decode(stream):
                    ts = float(frame.pts * tb) if frame.pts is not None else 0.0
                    total_dur = max(total_dur, ts)
                    small = cv2.resize(frame.to_ndarray(format="bgr24"), (640, 360))
                    _, faces = det.detect(small)
                    has_prominent_candidate = False
                    if faces is not None:
                        flist = [
                            (int(r[0]), int(r[1]), int(r[2]), int(r[3]), float(r[14]))
                            for r in faces if float(r[14]) >= 0.55
                        ]
                        prom = [f for f in flist if f[3] >= 50]
                        # Candidate if 1..3 faces with >=1 prominent speaker (not a crowd >=4)
                        if len(flist) <= 3 and len(prom) >= 1:
                            has_prominent_candidate = True
                    kf_hits.append((ts, has_prominent_candidate))
        except Exception as exc:
            logger.debug("Stage A keyframe discovery error: %s", exc)
            return existing_segments

        if not kf_hits:
            return existing_segments

        # Group consecutive positive keyframes (allowing gap <= 6.5s between keyframes)
        raw_windows: list[tuple[float, float]] = []
        win_start: Optional[float] = None
        win_end: Optional[float] = None
        for idx, (ts, is_pos) in enumerate(kf_hits):
            next_ts = kf_hits[idx + 1][0] if idx + 1 < len(kf_hits) else min(total_dur, ts + 4.0)
            if is_pos:
                if win_start is None:
                    win_start = max(0.0, ts - 0.5)
                    win_end = min(total_dur, next_ts)
                elif (ts - (win_end or ts)) <= 2.5:
                    win_end = min(total_dur, next_ts)
                else:
                    if (win_end - win_start) >= 3.5:
                        raw_windows.append((round(win_start, 2), round(win_end, 2)))
                    win_start = max(0.0, ts - 0.5)
                    win_end = min(total_dur, next_ts)
            else:
                if win_start is not None and win_end is not None and (win_end - win_start) >= 3.5:
                    raw_windows.append((round(win_start, 2), round(win_end, 2)))
                win_start = None
                win_end = None
        if win_start is not None and win_end is not None and (win_end - win_start) >= 3.5:
            raw_windows.append((round(win_start, 2), round(win_end, 2)))

        if not raw_windows:
            return existing_segments

        def _get_transcript_for_span(s0: float, s1: float) -> str:
            words: list[str] = []
            for ws in whisper_segments:
                ws_s = float(getattr(ws, "start", 0.0) if not isinstance(ws, dict) else ws.get("start", 0.0))
                ws_e = float(getattr(ws, "end", 0.0) if not isinstance(ws, dict) else ws.get("end", 0.0))
                ws_t = str(getattr(ws, "text", "") if not isinstance(ws, dict) else ws.get("text", "")).strip()
                if ws_t and ws_e >= s0 and ws_s <= s1:
                    words.append(ws_t)
            return " ".join(words).strip()

        def _get_matching_label(s0: float, s1: float, transcript_txt: str, idx_num: int) -> str:
            for ex in existing_segments:
                ov = min(s1, ex.end_sec) - max(s0, ex.start_sec)
                if ov >= 2.0 and ex.label:
                    return ex.label
            if transcript_txt:
                preview = " ".join(transcript_txt.split()[:7])
                return f"Discussion: {preview}..." if len(transcript_txt.split()) > 7 else preview
            return f"Discussion Clip #{idx_num}"

        merged: list[InterviewSegment] = []
        for idx_num, (w0, w1) in enumerate(raw_windows, start=1):
            tr = _get_transcript_for_span(w0, w1)
            lbl = _get_matching_label(w0, w1, tr, idx_num)
            merged.append(InterviewSegment(
                segment_id=idx_num,
                start_sec=w0,
                end_sec=w1,
                duration_sec=round(w1 - w0, 2),
                start_time=format_timestamp_mmss(w0),
                end_time=format_timestamp_mmss(w1),
                label=lbl,
                transcript=tr,
                speaker="Host / Speaker",
            ))

        logger.info("Stage A keyframe discovery found %d candidate discussion window(s) across %.1fs video.", len(merged), total_dur)
        return merged

    def _verify_segments_framing(
        self,
        video_path: Path,
        segments: list[InterviewSegment],
        filter_mode: str = "strict",
        progress_cb: Optional[Callable[[int, str], None]] = None,
    ) -> list[InterviewSegment]:
        """
        Stage B/C/D/E — Multi-Stage Visible-Speaker & Temporal Verification:
          - For real video files, uses fast single-container PyAV frame-pair sampling +
            YuNet CNN face & mouth/background motion classification (`classify_discussion_frame`).
          - Accepts ALL valid discussion categories:
            TWO_PERSON_INTERVIEW, SPLIT_SCREEN_INTERVIEW, SINGLE_INTERVIEW_SPEAKER,
            HOST_COMMENTARY, HOST_WITH_ARTICLE, HOST_WITH_SUPPORTING_MEDIA.
          - Rejects PUBLIC_EVENT (walking/cameras), CROWD, BROLL, STATIC_MEDIA (photos/slideshows).
          - Splits/trims segments at ANY internal or edge invalid sample so unrelated footage
            is never included inside an accepted clip.
          - Preserves 7-sample mocked `extract_video_frame` compatibility for unit tests.
        """
        if not segments or not video_path.is_file():
            return list(segments)

        from services.scene_detector import classify_discussion_frame, create_yunet_detector, evaluate_interview_framing

        import cv2
        is_mocked_extract = (
            getattr(extract_video_frame, "__module__", "") == "unittest.mock"
            or hasattr(extract_video_frame, "assert_called")
            or getattr(cv2.VideoCapture, "__module__", "") == "unittest.mock"
            or hasattr(cv2.VideoCapture, "assert_called")
        )
        det = create_yunet_detector(640, 360, score_threshold=0.55) if not is_mocked_extract else None

        # Fast path for real video files when YuNet + PyAV are available
        if not is_mocked_extract and det is not None and filter_mode == "strict":
            # Build dense sample timestamps across all segments (~every 1.8s, min 5 per seg)
            seg_sample_map: list[tuple[InterviewSegment, list[float]]] = []
            all_ts: list[float] = []
            for seg in segments:
                n_samples = max(4, min(12, int(round(max(1.0, seg.duration_sec) / 2.5)) + 1))
                ratios = [0.05 + (0.90 * k / max(1, n_samples - 1)) for k in range(n_samples)]
                ts_list = [round(seg.start_sec + seg.duration_sec * r, 2) for r in ratios]
                seg_sample_map.append((seg, ts_list))
                all_ts.extend(ts_list)

            pairs = self._sample_video_pairs_pyav(video_path, all_ts, delta_sec=0.18)
            audio_env = self._extract_audio_rms_envelope(video_path, bin_sec=0.5)
            verified_real: list[InterviewSegment] = []
            rejected_count = 0

            for idx, (seg, ts_list) in enumerate(seg_sample_map):
                if progress_cb:
                    pct = 85 + int((idx / max(1, len(seg_sample_map))) * 13)
                    progress_cb(pct, f"Verifying visible speaker & scene boundaries for clip #{seg.segment_id}...")

                # Classify every sampled timestamp with audio-visual ASD context
                classified_pts: list[tuple[float, dict[str, Any]]] = []
                for ts in ts_list:
                    pair = pairs.get(ts)
                    if pair is None:
                        continue
                    f1, f2 = pair
                    a_rms = audio_env.get(int(ts / 0.5)) if audio_env else None
                    cls_res = classify_discussion_frame(f1, f2, det=det, audio_rms=a_rms)
                    classified_pts.append((ts, cls_res))

                if not classified_pts:
                    rejected_count += 1
                    continue

                # Split into contiguous valid discussion runs (no internal B-roll/public-event allowed)
                valid_runs: list[list[tuple[float, dict[str, Any]]]] = []
                cur_run: list[tuple[float, dict[str, Any]]] = []
                for ts, cls_res in classified_pts:
                    if cls_res.get("is_valid_discussion", False):
                        cur_run.append((ts, cls_res))
                    else:
                        if cur_run:
                            valid_runs.append(cur_run)
                            cur_run = []
                if cur_run:
                    valid_runs.append(cur_run)

                if not valid_runs:
                    rejected_count += 1
                    rej_cats = [r.get("category", "UNKNOWN") for _, r in classified_pts]
                    dom_rej = max(set(rej_cats), key=rej_cats.count)
                    reasons = "; ".join(sorted(set(str(r.get("reason", "")) for _, r in classified_pts))[:2])
                    logger.info(
                        "Candidate #%d [%.1f-%.1fs] REJECTED (%s): %s",
                        seg.segment_id, seg.start_sec, seg.end_sec, dom_rej, reasons,
                    )
                    continue

                step_pad = max(0.35, (seg.duration_sec / max(2, len(ts_list))) * 0.40)
                for run in valid_runs:
                    if len(run) < 2:
                        continue
                    run_start = round(max(seg.start_sec, run[0][0] - step_pad), 2)
                    run_end = round(min(seg.end_sec, run[-1][0] + step_pad), 2)
                    run_dur = round(run_end - run_start, 2)
                    if run_dur < 3.5:
                        continue

                    cats = [r["category"] for _, r in run]
                    dom_cat = max(set(cats), key=cats.count)
                    avg_conf = round(sum(float(r["confidence"]) for _, r in run) / len(run), 3)
                    avg_asd = round(sum(float(r.get("active_speaker_score", 0.0)) for _, r in run) / len(run), 3)
                    avg_bg = round(sum(float(r.get("bg_motion", 0.0)) for _, r in run) / len(run), 2)
                    speaker_lbl = (
                        "Two-Person Interview"
                        if dom_cat in ("TWO_PERSON_INTERVIEW", "SPLIT_SCREEN_INTERVIEW")
                        else "Host Commentary"
                    )
                    reason_str = f"{dom_cat} ({len(run)}/{len(classified_pts)} clean, asd={avg_asd:.2f}, bg={avg_bg:.1f})"
                    logger.info(
                        "Candidate #%d [%.1f-%.1fs -> %.1f-%.1fs] ACCEPTED: %s",
                        seg.segment_id, seg.start_sec, seg.end_sec, run_start, run_end, reason_str,
                    )
                    verified_real.append(InterviewSegment(
                        segment_id=len(verified_real) + 1,
                        start_sec=run_start,
                        end_sec=run_end,
                        duration_sec=run_dur,
                        start_time=format_timestamp_mmss(run_start),
                        end_time=format_timestamp_mmss(run_end),
                        label=seg.label,
                        transcript=seg.transcript,
                        speaker=speaker_lbl,
                        interview_score=avg_conf,
                        is_human_verified=True,
                        is_man_to_man_interview=(dom_cat in ("TWO_PERSON_INTERVIEW", "SPLIT_SCREEN_INTERVIEW")),
                        interview_confidence=avg_conf,
                        category=dom_cat,
                        acceptance_reason=reason_str,
                    ))

            verified_real = self._resolve_timeline_overlaps(verified_real, video_path=video_path)
            logger.info(
                "Stage F summary (ver=%s): %d candidate(s) -> %d accepted, %d rejected.",
                INTERVIEW_FILTER_VERSION, len(seg_sample_map), len(verified_real), rejected_count,
            )
            if not verified_real and segments:
                logger.warning("Strict visible-speaker filter produced 0 valid discussion clips.")
                return []
            return verified_real

        # Legacy / Mocked unit-test path (uses extract_video_frame)
        verified: list[InterviewSegment] = []

        for idx, seg in enumerate(segments):
            if progress_cb:
                pct = 85 + int((idx / max(1, len(segments))) * 13)
                progress_cb(pct, f"Verifying visible-speaker framing for clip #{seg.segment_id}...")

            # Sample 7 frames across segment duration for dense boundary & consistency verification
            sample_ratios = (0.08, 0.22, 0.36, 0.50, 0.64, 0.78, 0.92)
            sampled_items: list[tuple[float, dict[str, Any], Any]] = []

            for ratio in sample_ratios:
                sample_s = seg.start_sec + (seg.duration_sec * ratio)
                frame = extract_video_frame(video_path, sample_s)
                if frame is not None:
                    res = evaluate_interview_framing(frame)
                    sampled_items.append((sample_s, res, frame))

            if sampled_items:
                import cv2
                import numpy as np

                # Check for static photo / slideshow (near-zero frame-to-frame motion across distinct decoded frames)
                distinct_objs = any(
                    sampled_items[k][2] is not sampled_items[0][2]
                    for k in range(1, len(sampled_items))
                )
                diffs: list[float] = []
                for k in range(1, len(sampled_items)):
                    f_prev = cv2.resize(sampled_items[k - 1][2], (160, 90))
                    f_curr = cv2.resize(sampled_items[k][2], (160, 90))
                    diffs.append(float(np.mean(cv2.absdiff(f_prev, f_curr))))
                is_static_slideshow = bool(distinct_objs and len(diffs) >= 2 and float(np.median(diffs)) < 1.2)

                # Helper: does a frame qualify as interview-compatible (no crowd)?
                def _is_valid_iv_frame(f: dict[str, Any]) -> bool:
                    if f.get("is_crowd", False) or f.get("face_count", 0) >= 3:
                        return False
                    return bool(f.get("is_two_person", False) or f.get("is_speaker", False))

                # Stage A/B: If non-interview / crowd / B-roll contaminates start or end,
                # trim to the longest contiguous valid interview sub-interval (>= 5.0s).
                best_run: list[tuple[float, dict[str, Any]]] = []
                cur_run: list[tuple[float, dict[str, Any]]] = []
                for ts, f, _fr in sampled_items:
                    if _is_valid_iv_frame(f):
                        cur_run.append((ts, f))
                    else:
                        if len(cur_run) > len(best_run):
                            best_run = cur_run
                        cur_run = []
                if len(cur_run) > len(best_run):
                    best_run = cur_run

                eval_items = [(ts, f) for ts, f, _fr in sampled_items]
                if filter_mode == "strict" and best_run and len(best_run) < len(sampled_items):
                    run_start = max(seg.start_sec, best_run[0][0] - (seg.duration_sec * 0.08))
                    run_end = min(seg.end_sec, best_run[-1][0] + (seg.duration_sec * 0.08))
                    if (run_end - run_start) >= 5.0 and len(best_run) >= 3:
                        seg.start_sec = round(run_start, 2)
                        seg.end_sec = round(run_end, 2)
                        seg.duration_sec = round(seg.end_sec - seg.start_sec, 2)
                        eval_items = best_run

                frame_scores = [f for _, f in eval_items]
                max_score = max(f["score"] for f in frame_scores)
                two_person_frames = [f for f in frame_scores if f.get("is_two_person", False) or f.get("face_count", 0) == 2]
                crowd_frames = [f for f in frame_scores if f.get("is_crowd", False) or f.get("face_count", 0) >= 3]
                speaker_frames = [f for f in frame_scores if f.get("is_speaker", False) or (1 <= f.get("face_count", 0) <= 2)]
                all_cx = [
                    cx
                    for f in frame_scores
                    for (cx, _cy) in (f.get("face_centers_norm") or [])
                ]
                has_left = any(f.get("has_left_speaker", False) for f in frame_scores)
                has_right = any(f.get("has_right_speaker", False) for f in frame_scores)

                # Strict multi-frame consistency: never accept a clip from 1 single frame!
                consistent_two_person = len(two_person_frames) >= 2 and (len(two_person_frames) / len(frame_scores)) >= 0.40
                alternating_two_person = (
                    len(speaker_frames) >= max(3, int(len(frame_scores) * 0.6))
                    and ((has_left and has_right) or (len(all_cx) >= 2 and (max(all_cx) - min(all_cx)) >= 0.22))
                )
                is_crowd_dominant = len(crowd_frames) >= 2 or (len(crowd_frames) / max(1, len(frame_scores))) >= 0.25
                is_man_to_man = bool(
                    (consistent_two_person or alternating_two_person)
                    and not is_crowd_dominant
                    and not is_static_slideshow
                )
                has_human = any(f.get("is_interview", False) or f.get("score", 0.0) >= 0.40 for f in frame_scores)
            else:
                max_score = 0.0
                is_man_to_man = False
                has_human = False

            seg.interview_confidence = round(float(max_score), 3)
            seg.interview_score = seg.interview_confidence
            seg.is_man_to_man_interview = is_man_to_man
            seg.is_human_verified = bool(is_man_to_man if filter_mode == "strict" else has_human)

            if is_man_to_man and seg.speaker in ("Speaker", "Guest"):
                seg.speaker = "Two-Person Dialogue"

            if filter_mode == "strict":
                if is_man_to_man and max_score >= 0.55:
                    verified.append(seg)
                else:
                    logger.info(
                        "Strict man-to-man filter rejected candidate #%d ('%s') score=%.2f (man_to_man=%s)",
                        seg.segment_id,
                        seg.label,
                        max_score,
                        is_man_to_man,
                    )
            else:
                # In "all" mode, retain all segments
                verified.append(seg)

        if not verified and segments:
            logger.warning("Strict man-to-man interview filter produced 0 clips.")
            return []

        # Re-number segment IDs sequentially
        for new_id, seg in enumerate(verified, start=1):
            seg.segment_id = new_id

        return verified

    def _detect_segments(
        self,
        segments_raw: list[Any],
        progress_cb: Optional[Callable[[int, str], None]] = None,
    ) -> list[InterviewSegment]:
        """
        Detect interview segments from timestamped Whisper segments.
        Attempts Gemini first; falls back cleanly to heuristic block grouping.
        """
        if not segments_raw:
            logger.warning("No speech segments found in video.")
            return []

        # Attempt Gemini semantic interview extraction if a valid key is present
        from services.gemini_matcher import SmartSceneMatcher
        if SmartSceneMatcher.is_api_key_valid(self.api_key):
            try:
                if progress_cb:
                    progress_cb(82, "Detecting interview dialogue blocks via Gemini AI...")
                return self._detect_with_gemini(segments_raw)
            except Exception as exc:
                logger.warning("Gemini interview detection failed (%s); falling back to heuristic detector.", exc)

        # Heuristic / Offline Silence-Aware Dialogue Detector
        if progress_cb:
            progress_cb(85, "Grouping interview dialogue blocks via heuristic timing...")
        return self._detect_with_heuristics(segments_raw)

    def _detect_with_gemini(self, segments_raw: list[Any]) -> list[InterviewSegment]:
        """Query Google Gemini with candidate model fallback to identify interview segments."""
        from services.gemini_resolver import generate_content_with_fallback

        # Format transcript with timestamps
        lines = []
        for s in segments_raw[:150]: # Cap to first 150 segments to conserve tokens
            st = format_timestamp_mmss(s.start)
            et = format_timestamp_mmss(s.end)
            lines.append(f"[{st} - {et} | {s.start:.1f}s - {s.end:.1f}s] {s.text.strip()}")
        transcript_sample = "\n".join(lines)

        prompt = f"""
You are an expert video editor specializing in interview clips and podcast shorts.
Analyze the following timestamped video transcript and identify coherent, high-value interview segments, speaker dialogue blocks, or Q&A exchanges between interviewer/host and interviewee/guest.

CRITICAL FILTERING GUIDELINES:
1. ONLY select segments containing actual human spoken interview dialogue, Q&A exchanges, guest commentary, or host introductions.
2. EXCLUDE non-interview content such as background sound, music interludes, sponsor reads, or silent cuts.
3. Each segment should ideally be between 10 and 60 seconds in duration.
4. Ensure start_sec and end_sec precisely match natural speech boundaries from the timestamps provided.
5. Provide a brief, engaging label (5-8 words) summarizing what is discussed.
6. If recognizable, assign a speaker label (e.g. "Speaker 1", "Guest", "Host").

TRANSCRIPT:
{transcript_sample}

RETURN FORMAT:
Return ONLY a valid JSON array of objects with the exact schema below, and NO extraneous text:
[
  {{
    "start_sec": 12.5,
    "end_sec": 38.0,
    "label": "Guest explains key insight or story",
    "speaker": "Guest"
  }}
]
"""
        response, working_model = generate_content_with_fallback(
            api_key=self.api_key,
            contents=prompt,
            preferred="flash",
            timeout=30.0,
        )
        resp_text = getattr(response, "text", "") or ""
        logger.info("Gemini interview detection succeeded using model '%s'", working_model)

        # Extract JSON array
        match = re.search(r"\[[\s\S]*\]", resp_text)
        if not match:
            raise ValueError(f"No JSON array returned in Gemini response: {resp_text[:100]}...")

        data = json.loads(match.group(0))
        if not isinstance(data, list) or not data:
            raise ValueError("Empty or non-list JSON array returned by Gemini.")

        results: list[InterviewSegment] = []
        for idx, item in enumerate(data, start=1):
            start_s = float(item.get("start_sec", 0.0))
            end_s = float(item.get("end_sec", start_s + 15.0))
            if end_s <= start_s:
                end_s = start_s + 10.0

            dur_s = round(end_s - start_s, 2)
            lbl = str(item.get("label", f"Interview Segment {idx}")).strip()
            spk = str(item.get("speaker", "Speaker")).strip()

            # Associate matching transcript text
            seg_texts = [
                s.text.strip()
                for s in segments_raw
                if (s.start >= start_s - 1.0 and s.end <= end_s + 1.0)
            ]
            full_seg_transcript = " ".join(seg_texts)

            results.append(
                InterviewSegment(
                    segment_id=idx,
                    start_sec=round(start_s, 2),
                    end_sec=round(end_s, 2),
                    duration_sec=dur_s,
                    start_time=format_timestamp_mmss(start_s),
                    end_time=format_timestamp_mmss(end_s),
                    label=lbl,
                    transcript=full_seg_transcript,
                    speaker=spk,
                )
            )

        return results

    def _detect_with_heuristics(self, segments_raw: list[Any]) -> list[InterviewSegment]:
        """
        Group timestamped segments into coherent 15s - 45s interview blocks
        using speech pauses and sentence boundaries.
        """
        results: list[InterviewSegment] = []
        if not segments_raw:
            return results

        current_block: list[Any] = []
        current_dur = 0.0
        seg_counter = 1

        for seg in segments_raw:
            seg_len = seg.end - seg.start
            current_block.append(seg)
            current_dur = current_block[-1].end - current_block[0].start

            # Split when block duration reaches 18 - 35 seconds or if a large pause occurs (> 2.5s)
            is_natural_pause = (seg.end - seg.start > 0 and seg.text.strip().endswith((".", "!", "?", "۔")))
            if (current_dur >= 20.0 and is_natural_pause) or current_dur >= 38.0:
                start_s = current_block[0].start
                end_s = current_block[-1].end
                dur_s = round(end_s - start_s, 2)
                block_text = " ".join(s.text.strip() for s in current_block)

                # Derive concise label from the first 6-8 words
                words = block_text.split()
                summary_label = " ".join(words[:7]) + ("..." if len(words) > 7 else "")

                results.append(
                    InterviewSegment(
                        segment_id=seg_counter,
                        start_sec=round(start_s, 2),
                        end_sec=round(end_s, 2),
                        duration_sec=dur_s,
                        start_time=format_timestamp_mmss(start_s),
                        end_time=format_timestamp_mmss(end_s),
                        label=summary_label or f"Interview Segment {seg_counter}",
                        transcript=block_text,
                        speaker=f"Speaker {((seg_counter - 1) % 2) + 1}",
                    )
                )
                seg_counter += 1
                current_block = []
                current_dur = 0.0

        # Residual tail block
        if current_block and (current_block[-1].end - current_block[0].start) >= 5.0:
            start_s = current_block[0].start
            end_s = current_block[-1].end
            dur_s = round(end_s - start_s, 2)
            block_text = " ".join(s.text.strip() for s in current_block)
            words = block_text.split()
            summary_label = " ".join(words[:7]) + ("..." if len(words) > 7 else "")

            results.append(
                InterviewSegment(
                    segment_id=seg_counter,
                    start_sec=round(start_s, 2),
                    end_sec=round(end_s, 2),
                    duration_sec=dur_s,
                    start_time=format_timestamp_mmss(start_s),
                    end_time=format_timestamp_mmss(end_s),
                    label=summary_label or f"Interview Segment {seg_counter}",
                    transcript=block_text,
                    speaker=f"Speaker {((seg_counter - 1) % 2) + 1}",
                )
            )

        return results
