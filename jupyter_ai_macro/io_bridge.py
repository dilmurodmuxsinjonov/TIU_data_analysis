"""Cross-platform clipboard and keyboard I/O adapters with test-friendly protocols."""

from __future__ import annotations

import ctypes
import platform
import time
from typing import Callable, Protocol


class ClipboardError(RuntimeError):
    """Raised when reading or writing the OS clipboard fails after retries."""


class ClipboardPort(Protocol):
    """Abstract clipboard interface for dependency injection and testing."""

    def read(self) -> str: ...

    def write(self, text: str) -> None: ...


class KeyboardPort(Protocol):
    """Abstract keyboard controller interface for dependency injection and testing."""

    def wait_modifiers_released(self, min_delay_s: float, timeout_s: float = 1.5) -> None: ...

    def send_copy(self) -> None: ...

    def send_right_arrow(self) -> None: ...

    def type_text(self, text: str) -> None: ...


class PyperclipClipboard:
    """Clipboard adapter using pyperclip with retry handling for OS lock contention."""

    def __init__(
        self,
        retries: int = 4,
        retry_delay_s: float = 0.05,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._retries = max(1, retries)
        self._retry_delay_s = max(0.0, retry_delay_s)
        self._sleep = sleep_fn

    def read(self) -> str:
        import pyperclip

        last_error: Exception | None = None
        for attempt in range(self._retries):
            try:
                value = pyperclip.paste()
                return "" if value is None else str(value)
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt + 1 < self._retries:
                    self._sleep(self._retry_delay_s)
        raise ClipboardError(f"Buferdan o'qib bo'lmadi: {last_error}") from last_error

    def write(self, text: str) -> None:
        import pyperclip

        last_error: Exception | None = None
        for attempt in range(self._retries):
            try:
                pyperclip.copy(text)
                return
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt + 1 < self._retries:
                    self._sleep(self._retry_delay_s)
        raise ClipboardError(f"Buferga yozib bo'lmadi: {last_error}") from last_error


# Win32 Virtual-Key codes for modifier release polling and layout-independent Ctrl+C.
_WIN_MODIFIER_VKS = (0x10, 0x11, 0x12, 0x5B, 0x5C)  # Shift, Ctrl, Alt, LWin, RWin
_WIN_VK_C = 0x43


def _are_windows_modifiers_pressed() -> bool:
    """Return True if any physical modifier key is currently held down on Windows."""
    try:
        get_key_state = ctypes.windll.user32.GetAsyncKeyState
        return any(bool(get_key_state(vk) & 0x8000) for vk in _WIN_MODIFIER_VKS)
    except (AttributeError, OSError):
        return False


class PynputKeyboard:
    """Keyboard simulator using pynput with layout-safe copy and Unicode typing."""

    def __init__(self, sleep_fn: Callable[[float], None] = time.sleep) -> None:
        from pynput import keyboard

        self._keyboard = keyboard
        self._controller = keyboard.Controller()
        self._system = platform.system().lower()
        self._sleep = sleep_fn

    def wait_modifiers_released(self, min_delay_s: float, timeout_s: float = 1.5) -> None:
        """Wait until hotkey modifiers are released so Ctrl+C does not become Ctrl+Alt+C."""
        if self._system == "windows":
            deadline = time.monotonic() + max(timeout_s, min_delay_s)
            while time.monotonic() < deadline and _are_windows_modifiers_pressed():
                self._sleep(0.025)
            if min_delay_s > 0:
                self._sleep(min(min_delay_s, 0.1))
            return

        if min_delay_s > 0:
            self._sleep(min_delay_s)

    def send_copy(self) -> None:
        """Simulate OS copy shortcut (Ctrl+C on Windows/Linux, Cmd+C on macOS)."""
        kb = self._keyboard
        if self._system == "darwin":
            modifier = kb.Key.cmd
            c_key = "c"
        elif self._system == "windows":
            modifier = kb.Key.ctrl_l
            c_key = kb.KeyCode.from_vk(_WIN_VK_C)
        else:
            modifier = kb.Key.ctrl
            c_key = "c"

        with self._controller.pressed(modifier):
            self._controller.tap(c_key)

    def send_right_arrow(self) -> None:
        """Collapse active text selection to its end without deleting selected text."""
        self._controller.tap(self._keyboard.Key.right)

    def type_text(self, text: str) -> None:
        """Emit literal Unicode characters regardless of active keyboard layout."""
        if text:
            self._controller.type(text)
