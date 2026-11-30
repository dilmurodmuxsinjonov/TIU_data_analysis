"""Background daemon lifecycle management (PID tracking, start/stop/status/logs)."""

from __future__ import annotations

import ctypes
import os
import platform
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from .config import DEFAULT_CONFIG_PATH, MacroConfig


_WIN_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_WIN_STILL_ACTIVE = 259


@dataclass(frozen=True, slots=True)
class DaemonStatus:
    """Snapshot of the background agent process state."""

    running: bool
    pid: int | None
    pid_file: Path
    log_file: Path


def read_pid(pid_file: Path) -> int | None:
    """Read integer PID from pid_file, or return None if missing/corrupt."""
    if not pid_file.exists():
        return None
    try:
        raw = pid_file.read_text(encoding="utf-8").strip()
        pid = int(raw)
        return pid if pid > 0 else None
    except (OSError, ValueError):
        return None


def write_pid(pid_file: Path, pid: int) -> None:
    """Atomically write current PID to pid_file."""
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    pid_file.write_text(f"{pid}\n", encoding="utf-8")


def remove_pid(pid_file: Path) -> None:
    """Remove stale PID file if present."""
    try:
        pid_file.unlink(missing_ok=True)
    except OSError:
        pass


def is_process_running(pid: int) -> bool:
    """Cross-platform check whether a process with the given PID is alive."""
    if pid <= 0:
        return False
    if platform.system().lower() == "windows":
        return _is_windows_process_running(pid)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _is_windows_process_running(pid: int) -> bool:
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(_WIN_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return False
    try:
        exit_code = ctypes.c_ulong()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
            return False
        return exit_code.value == _WIN_STILL_ACTIVE
    finally:
        kernel32.CloseHandle(handle)


def get_daemon_status(config: MacroConfig) -> DaemonStatus:
    """Inspect PID file and verify whether the daemon process is running."""
    pid_file = config.resolved_pid_path
    log_file = config.resolved_log_path
    pid = read_pid(pid_file)
    if pid is None:
        return DaemonStatus(running=False, pid=None, pid_file=pid_file, log_file=log_file)
    if is_process_running(pid):
        return DaemonStatus(running=True, pid=pid, pid_file=pid_file, log_file=log_file)
    remove_pid(pid_file)
    return DaemonStatus(running=False, pid=None, pid_file=pid_file, log_file=log_file)


def _resolve_background_python() -> str:
    """Prefer pythonw.exe on Windows to avoid spawning a visible console window."""
    executable = Path(sys.executable)
    if platform.system().lower() == "windows" and executable.name.lower() == "python.exe":
        pythonw = executable.with_name("pythonw.exe")
        if pythonw.exists():
            return str(pythonw)
    return str(executable)


def start_daemon(
    config: MacroConfig,
    config_path: Path = DEFAULT_CONFIG_PATH,
    *,
    startup_wait_s: float = 0.8,
) -> DaemonStatus:
    """Launch the agent as a detached background process surviving terminal exit."""
    current = get_daemon_status(config)
    if current.running:
        return current

    config.resolved_log_path.parent.mkdir(parents=True, exist_ok=True)
    config.resolved_pid_path.parent.mkdir(parents=True, exist_ok=True)

    python_bin = _resolve_background_python()
    repo_root = Path(__file__).resolve().parent.parent
    cmd = [
        python_bin,
        "-m",
        "jupyter_ai_macro",
        "--config",
        str(config_path.expanduser().resolve()),
        "run",
    ]

    env = os.environ.copy()
    existing_py_path = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{repo_root}{os.pathsep}{existing_py_path}" if existing_py_path else str(repo_root)
    )

    with open(config.resolved_log_path, "a", encoding="utf-8") as log_handle:
        if platform.system().lower() == "windows":
            flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
            proc = subprocess.Popen(
                cmd,
                cwd=str(repo_root),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_handle,
                stderr=log_handle,
                creationflags=flags,
                close_fds=True,
            )
        else:
            proc = subprocess.Popen(
                cmd,
                cwd=str(repo_root),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_handle,
                stderr=log_handle,
                start_new_session=True,
                close_fds=True,
            )

    write_pid(config.resolved_pid_path, proc.pid)
    time.sleep(startup_wait_s)
    return get_daemon_status(config)


def stop_daemon(config: MacroConfig, *, wait_timeout_s: float = 4.0) -> bool:
    """Terminate the running background agent and clean up its PID file."""
    status = get_daemon_status(config)
    if not status.running or status.pid is None:
        remove_pid(config.resolved_pid_path)
        return False

    pid = status.pid
    if platform.system().lower() == "windows":
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

    deadline = time.monotonic() + wait_timeout_s
    while time.monotonic() < deadline and is_process_running(pid):
        time.sleep(0.1)

    if is_process_running(pid) and platform.system().lower() != "windows":
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass

    remove_pid(config.resolved_pid_path)
    return True


def tail_log(log_file: Path, lines: int = 40) -> str:
    """Return the last N lines of the agent log file."""
    if not log_file.exists():
        return ""
    content = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(content[-max(1, lines) :])
