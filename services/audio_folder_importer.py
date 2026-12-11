"""
services/audio_folder_importer.py
=================================
Automatic Multipart Voiceover Folder Import, Natural Numerical Sorting,
Sequence Validation, and Lossless Continuous Audio Concatenation.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

from core.ffmpeg_wrapper import _ff, probe_media
from utils.logger import get_logger

logger = get_logger(__name__)

SUPPORTED_VOICEOVER_EXTENSIONS = (".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg")


def natural_audio_sort_key(path_or_name: Path | str) -> list[tuple[int, int | str]]:
    """
    Strict natural numerical sort key so:
      Audio 1.mp3, Audio 2.mp3, Audio 10.mp3 -> (1, 2, 10)
      Part 01.wav, Part 02.wav -> (1, 2)
      1.mp3, 2.mp3, 11.mp3 -> (1, 2, 11)
    """
    name = path_or_name.name if isinstance(path_or_name, Path) else str(path_or_name)
    stem = Path(name).stem
    tokens = re.split(r"(\d+)", stem.lower())
    key: list[tuple[int, int | str]] = []
    for tok in tokens:
        if not tok:
            continue
        if tok.isdigit():
            key.append((0, int(tok)))
        else:
            key.append((1, tok))
    return key


def extract_sequence_number(path_or_name: Path | str) -> Optional[int]:
    """Extract the primary trailing/part integer from a filename if present."""
    stem = path_or_name.stem if isinstance(path_or_name, Path) else Path(str(path_or_name)).stem
    nums = re.findall(r"\d+", stem)
    if not nums:
        return None
    # Prefer the last numeric group (e.g., "Episode 2 Part 10" -> 10, "Audio 3" -> 3)
    return int(nums[-1])


def get_audio_file_duration(path: Path) -> float:
    """Return validated audio duration in seconds (0.0 if unreadable/corrupted)."""
    try:
        if not path.is_file() or path.stat().st_size < 64:
            return 0.0
        if path.suffix.lower() == ".wav":
            try:
                with wave.open(str(path), "rb") as wf:
                    rate = wf.getframerate()
                    if rate > 0 and wf.getnframes() > 0:
                        return round(wf.getnframes() / float(rate), 3)
            except Exception:
                return 0.0
        info = probe_media(path)
        dur = float(getattr(info, "duration", 0.0))
        return round(dur, 3) if dur > 0.0 else 0.0
    except Exception:
        return 0.0


@dataclass
class AudioPartInfo:
    seq_num: int
    path: Path
    filename: str
    duration_sec: float
    cumulative_start_sec: float
    cumulative_end_sec: float
    extracted_number: Optional[int] = None


@dataclass
class AudioFolderDiscoveryResult:
    parts: list[AudioPartInfo] = field(default_factory=list)
    total_duration_sec: float = 0.0
    warnings: list[str] = field(default_factory=list)
    skipped_files: list[str] = field(default_factory=list)


def build_audio_parts_summary(
    paths: Sequence[Path],
    check_sequence_warnings: bool = True,
) -> AudioFolderDiscoveryResult:
    """
    Validate an ordered list of voiceover paths, compute cumulative timeline offsets,
    and detect duplicate/missing/ambiguous numbering warnings.
    """
    result = AudioFolderDiscoveryResult()
    seen_resolved: set[str] = set()
    cum_t = 0.0
    extracted_nums: list[int] = []

    for idx, raw_p in enumerate(paths, start=1):
        p = Path(raw_p)
        try:
            res_key = str(p.resolve())
        except OSError:
            res_key = str(p)

        if res_key in seen_resolved:
            result.warnings.append(f"Duplicate audio file skipped: {p.name}")
            continue
        seen_resolved.add(res_key)

        if p.suffix.lower() not in SUPPORTED_VOICEOVER_EXTENSIONS:
            result.skipped_files.append(p.name)
            continue

        dur = get_audio_file_duration(p)
        if dur <= 0.0:
            result.skipped_files.append(p.name)
            result.warnings.append(f"Unreadable or corrupted audio skipped: {p.name}")
            continue

        num = extract_sequence_number(p)
        if num is not None:
            extracted_nums.append(num)

        start_s = round(cum_t, 3)
        end_s = round(cum_t + dur, 3)
        cum_t = end_s

        result.parts.append(AudioPartInfo(
            seq_num=len(result.parts) + 1,
            path=p,
            filename=p.name,
            duration_sec=dur,
            cumulative_start_sec=start_s,
            cumulative_end_sec=end_s,
            extracted_number=num,
        ))

    result.total_duration_sec = round(cum_t, 3)

    if check_sequence_warnings and len(result.parts) > 1 and extracted_nums:
        # Check for duplicate sequence numbers (e.g. two "Part 2" files)
        counts: dict[int, int] = {}
        for n in extracted_nums:
            counts[n] = counts.get(n, 0) + 1
        dups = sorted(n for n, cnt in counts.items() if cnt > 1)
        if dups:
            result.warnings.append(f"Duplicate part numbering detected: {', '.join(str(d) for d in dups)}")

        # Check for gaps in consecutive numbering (e.g. 1, 2, 4 -> missing 3)
        uniq = sorted(set(extracted_nums))
        if len(uniq) >= 2 and (uniq[-1] - uniq[0]) <= 200:
            missing = [n for n in range(uniq[0], uniq[-1] + 1) if n not in counts]
            if missing:
                preview_miss = ", ".join(str(m) for m in missing[:5])
                if len(missing) > 5:
                    preview_miss += "..."
                result.warnings.append(f"Possible missing part number(s) in sequence: {preview_miss}")

    return result


def discover_voiceover_folder(folder_path: Path | str) -> AudioFolderDiscoveryResult:
    """
    Scan a single folder (non-recursive) for supported voiceover audio files,
    sort them using strict natural numerical sorting, validate readability,
    and return AudioFolderDiscoveryResult.
    """
    folder = Path(folder_path)
    if not folder.is_dir():
        return AudioFolderDiscoveryResult(warnings=[f"Selected folder does not exist: {folder}"])

    candidates: list[Path] = []
    skipped: list[str] = []
    for entry in folder.iterdir():
        if not entry.is_file():
            continue
        if entry.suffix.lower() in SUPPORTED_VOICEOVER_EXTENSIONS:
            candidates.append(entry)
        else:
            skipped.append(entry.name)

    if not candidates:
        return AudioFolderDiscoveryResult(
            skipped_files=skipped,
            warnings=[f"No supported audio files ({', '.join(SUPPORTED_VOICEOVER_EXTENSIONS)}) found in '{folder.name}'."],
        )

    ordered = sorted(candidates, key=natural_audio_sort_key)
    res = build_audio_parts_summary(ordered, check_sequence_warnings=True)
    res.skipped_files = skipped + res.skipped_files
    return res


def compute_ordered_audio_hash(part_paths: Sequence[Path]) -> str:
    """
    Compute an order-sensitive SHA-256 key across all ordered audio parts.
    Reordering, replacing, or removing any part produces a distinct hash.
    """
    h = hashlib.sha256()
    for idx, p in enumerate(part_paths):
        resolved = Path(p).resolve()
        st = resolved.stat()
        h.update(f"{idx}:{resolved.name}:{st.st_size}:{int(st.st_mtime_ns)}|".encode("utf-8"))
    return h.hexdigest()[:16]


def concatenate_voiceover_parts(
    part_paths: Sequence[Path],
    output_dir: Path,
) -> Path:
    """
    Concatenate ordered voiceover audio files seamlessly into one continuous
    48kHz stereo PCM WAV without modifying originals, introducing artificial pauses,
    or altering speed. Caches by ordered part hash.
    """
    clean_paths = [Path(p).resolve() for p in part_paths if Path(p).is_file()]
    if not clean_paths:
        raise FileNotFoundError("No valid voiceover audio parts provided for concatenation.")
    if len(clean_paths) == 1:
        return clean_paths[0]

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    order_hash = compute_ordered_audio_hash(clean_paths)
    out_wav = output_dir / f"combined_vo_{order_hash}.wav"
    if out_wav.is_file() and out_wav.stat().st_size > 1000:
        logger.info("Reusing cached combined multipart WAV (%d parts): %s", len(clean_paths), out_wav.name)
        return out_wav

    ff = _ff()
    cmd: list[str] = [ff, "-y"]
    filter_inputs = []
    for i, p in enumerate(clean_paths):
        cmd.extend(["-i", str(p)])
        # Normalize sample rate, channel layout, and timestamps per part before concat
        filter_inputs.append(f"[{i}:a]aresample=48000,aformat=sample_fmts=s16:channel_layouts=stereo,asetpts=PTS-STARTPTS[a{i}]")

    concat_pads = "".join(f"[a{i}]" for i in range(len(clean_paths)))
    filter_complex = ";".join(filter_inputs) + f";{concat_pads}concat=n={len(clean_paths)}:v=0:a=1[aout]"
    cmd.extend([
        "-filter_complex", filter_complex,
        "-map", "[aout]",
        "-c:a", "pcm_s16le",
        "-ar", "48000",
        "-ac", "2",
        str(out_wav),
    ])

    no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    res = subprocess.run(cmd, capture_output=True, text=True, creationflags=no_win)
    if res.returncode != 0 or not out_wav.is_file():
        raise RuntimeError(f"Failed concatenating multipart voiceover audio: {res.stderr[:400]}")

    logger.info("Combined %d voiceover parts seamlessly -> %s", len(clean_paths), out_wav.name)
    return out_wav
