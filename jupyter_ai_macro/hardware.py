"""Hardware detection and automatic Ollama model profile recommendation."""

from __future__ import annotations

import ctypes
import os
import platform
import subprocess
from dataclasses import dataclass
from pathlib import Path


DEFAULT_MODEL_GPU_HIGH = "qwen2.5-coder:7b"
DEFAULT_MODEL_STANDARD = "qwen2.5:3b"
DEFAULT_MODEL_LIGHTWEIGHT = "qwen2.5:1.5b"


@dataclass(frozen=True, slots=True)
class HardwareProfile:
    """Detected host hardware capabilities for local LLM selection."""

    os_name: str
    ram_gb: float | None
    gpu_vram_gb: float | None
    has_display_session: bool

    @property
    def recommended_model(self) -> str:
        """Select optimal offline Qwen model for available VRAM and RAM."""
        if self.gpu_vram_gb is not None and self.gpu_vram_gb >= 7.5:
            return DEFAULT_MODEL_GPU_HIGH
        if self.ram_gb is not None and self.ram_gb < 12.0:
            return DEFAULT_MODEL_LIGHTWEIGHT
        return DEFAULT_MODEL_STANDARD


def detect_ram_gb() -> float | None:
    """Return total system RAM in gigabytes, or None if unavailable."""
    system = platform.system().lower()
    if system == "windows":
        return _detect_windows_ram_gb()
    if system == "linux":
        return _detect_linux_ram_gb()
    if system == "darwin":
        return _detect_macos_ram_gb()
    return None


def _detect_windows_ram_gb() -> float | None:
    class _MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    try:
        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return round(status.ullTotalPhys / (1024**3), 1)
    except (AttributeError, OSError):
        return None
    return None


def _detect_linux_ram_gb() -> float | None:
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return None
    try:
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                return round(kb / (1024**2), 1)
    except (OSError, ValueError, IndexError):
        return None
    return None


def _detect_macos_ram_gb() -> float | None:
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", "hw.memsize"],
            text=True,
            timeout=3,
            stderr=subprocess.DEVNULL,
        ).strip()
        return round(int(out) / (1024**3), 1)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def detect_nvidia_vram_gb() -> float | None:
    """Return maximum single NVIDIA GPU VRAM in gigabytes via nvidia-smi."""
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    vram_values: list[float] = []
    for line in output.splitlines():
        token = line.strip()
        if not token:
            continue
        try:
            vram_values.append(float(token) / 1024.0)
        except ValueError:
            continue
    return round(max(vram_values), 1) if vram_values else None


def detect_display_session() -> bool:
    """Check whether an interactive desktop display session is likely present."""
    system = platform.system().lower()
    if system == "windows":
        return bool(os.environ.get("SESSIONNAME") != "Services")
    if system == "darwin":
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def detect_hardware() -> HardwareProfile:
    """Inspect current host OS, RAM, NVIDIA VRAM, and GUI display availability."""
    return HardwareProfile(
        os_name=platform.system(),
        ram_gb=detect_ram_gb(),
        gpu_vram_gb=detect_nvidia_vram_gb(),
        has_display_session=detect_display_session(),
    )
