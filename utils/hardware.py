"""
utils/hardware.py
=================
Centralized hardware capability detection and performance profile manager.
Probes CPU cores, system RAM, CUDA GPU/VRAM, NVIDIA NVENC, and Intel Quick Sync
(h264_qsv) once per session and caches the verified HardwareProfile.
"""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass
from typing import Optional

from utils.logger import get_logger

logger = get_logger(__name__)

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
_HW_LOCK = threading.Lock()
_CACHED_PROFILE: Optional["HardwareProfile"] = None


@dataclass(frozen=True)
class HardwareProfile:
    cpu_arch: str
    cpu_name: str
    physical_cores: int
    logical_cores: int
    total_ram_gb: float
    cuda_available: bool
    cuda_device_count: int
    gpu_name: str
    gpu_vram_mb: int
    nvenc_functional: bool
    qsv_functional: bool
    selected_encoder: str
    whisper_device: str
    whisper_compute_type: str
    whisper_cpu_threads: int
    recommended_ffmpeg_workers: int


def _detect_total_ram_gb() -> float:
    """Return total physical RAM in GB using Windows GlobalMemoryStatusEx (zero deps)."""
    if sys.platform == "win32":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024 ** 3), 1)
        except Exception:
            pass
    return 0.0


def _detect_cuda() -> tuple[bool, int]:
    """Detect CUDA device count via ctranslate2 first (no torch required), then torch."""
    try:
        import ctranslate2
        if hasattr(ctranslate2, "get_cuda_device_count"):
            cnt = int(ctranslate2.get_cuda_device_count())
            if cnt > 0:
                return True, cnt
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            return True, int(torch.cuda.device_count())
    except Exception:
        pass
    return False, 0


def _detect_nvidia_gpu_info() -> tuple[str, int]:
    """Query GPU name and VRAM (MB) via nvidia-smi if present."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return "Integrated / CPU", 0
    try:
        res = subprocess.run(
            [smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            creationflags=_NO_WINDOW,
        )
        if res.returncode == 0 and res.stdout.strip():
            first = res.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first.split(",")]
            name = parts[0] if parts else "NVIDIA GPU"
            vram = int(float(parts[1])) if len(parts) > 1 and parts[1].replace(".", "", 1).isdigit() else 0
            return name, vram
    except Exception:
        pass
    return "Integrated / CPU", 0


def _probe_ffmpeg_encoder(ffmpeg_bin: str, encoder_name: str, encoders_stdout: str) -> bool:
    """Actively test whether an FFmpeg encoder initializes and encodes a 1-frame stream."""
    if encoder_name not in encoders_stdout:
        return False
    try:
        probe = subprocess.run(
            [
                ffmpeg_bin, "-v", "quiet",
                "-f", "lavfi", "-i", "nullsrc=s=128x128:d=0.04",
                "-c:v", encoder_name,
                "-f", "null", "-",
            ],
            capture_output=True,
            timeout=8,
            check=False,
            creationflags=_NO_WINDOW,
        )
        return probe.returncode == 0
    except Exception:
        return False


def detect_hardware(
    ffmpeg_bin: Optional[str] = None,
    compute_device_pref: str = "auto",
    force_refresh: bool = False,
) -> HardwareProfile:
    """Detect and cache hardware capabilities once per session."""
    global _CACHED_PROFILE
    with _HW_LOCK:
        if _CACHED_PROFILE is not None and not force_refresh:
            return _CACHED_PROFILE

        logical_cores = os.cpu_count() or 4
        physical_cores = max(1, logical_cores // 2) if logical_cores >= 4 else logical_cores
        total_ram_gb = _detect_total_ram_gb()
        cpu_arch = platform.machine() or "AMD64"
        cpu_name = platform.processor() or "Unknown CPU"

        cuda_ok, cuda_count = _detect_cuda()
        gpu_name, gpu_vram_mb = _detect_nvidia_gpu_info()

        nvenc_ok = False
        qsv_ok = False
        if ffmpeg_bin:
            try:
                enc_list = subprocess.run(
                    [ffmpeg_bin, "-encoders", "-v", "quiet"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                    creationflags=_NO_WINDOW,
                ).stdout
                nvenc_ok = _probe_ffmpeg_encoder(ffmpeg_bin, "h264_nvenc", enc_list)
                qsv_ok = _probe_ffmpeg_encoder(ffmpeg_bin, "h264_qsv", enc_list)
            except Exception:
                pass

        pref = (compute_device_pref or "auto").lower()
        use_cuda = (pref == "cuda") or (pref == "auto" and cuda_ok)
        if use_cuda and not cuda_ok and pref == "auto":
            use_cuda = False

        whisper_device = "cuda" if (use_cuda and cuda_ok) else "cpu"
        whisper_compute_type = "float16" if whisper_device == "cuda" else "int8"
        whisper_cpu_threads = max(1, min(physical_cores, 8))

        # NVENC is preferred when functional and not forced to CPU; otherwise libx264
        # (benchmarked faster on short Ken Burns clips than h264_qsv MFX init overhead).
        selected_encoder = "h264_nvenc" if (nvenc_ok and pref != "cpu") else "libx264"
        recommended_workers = min(3, max(1, physical_cores // 2 + 1))

        profile = HardwareProfile(
            cpu_arch=cpu_arch,
            cpu_name=cpu_name,
            physical_cores=physical_cores,
            logical_cores=logical_cores,
            total_ram_gb=total_ram_gb,
            cuda_available=cuda_ok,
            cuda_device_count=cuda_count,
            gpu_name=gpu_name,
            gpu_vram_mb=gpu_vram_mb,
            nvenc_functional=nvenc_ok,
            qsv_functional=qsv_ok,
            selected_encoder=selected_encoder,
            whisper_device=whisper_device,
            whisper_compute_type=whisper_compute_type,
            whisper_cpu_threads=whisper_cpu_threads,
            recommended_ffmpeg_workers=recommended_workers,
        )
        _CACHED_PROFILE = profile
        logger.info(
            "Hardware profile: CPU=%dP/%dL cores | RAM=%.1fGB | GPU=%s (%dMB) | CUDA=%s | NVENC=%s | QSV=%s | Encoder=%s | Whisper=%s/%s (%d threads)",
            profile.physical_cores,
            profile.logical_cores,
            profile.total_ram_gb,
            profile.gpu_name,
            profile.gpu_vram_mb,
            profile.cuda_available,
            profile.nvenc_functional,
            profile.qsv_functional,
            profile.selected_encoder,
            profile.whisper_device,
            profile.whisper_compute_type,
            profile.whisper_cpu_threads,
        )
        return profile
