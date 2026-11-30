"""Core offline macro agent orchestrating hotkey -> Ollama -> clipboard -> ready_key."""

from __future__ import annotations

import logging
import signal
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

from .config import MacroConfig
from .io_bridge import ClipboardError, ClipboardPort, KeyboardPort
from .ollama_client import OllamaClient, OllamaResponseError
from .text_processing import clean_model_response, to_pynput_hotkey


TriggerStatus = Literal["ok", "busy", "empty", "error"]
QuestionSource = Literal["selection", "clipboard"]


@dataclass(frozen=True, slots=True)
class TriggerResult:
    """Outcome summary of a single hotkey trigger execution."""

    status: TriggerStatus
    question: str = ""
    answer: str = ""
    source: QuestionSource | None = None
    elapsed_s: float = 0.0
    error: str = ""


def configure_logging(log_path: Path, *, also_console: bool = False) -> logging.Logger:
    """Configure dedicated file (and optional console) logger for the macro agent."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("jupyter_ai_macro")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    if also_console:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    return logger


class MacroAgent:
    """Coordinates safe text capture, local Ollama generation, and ready-key signaling."""

    def __init__(
        self,
        config: MacroConfig,
        client: OllamaClient,
        clipboard: ClipboardPort,
        keyboard: KeyboardPort,
        *,
        logger: logging.Logger | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self.client = client
        self.clipboard = clipboard
        self.keyboard = keyboard
        self.logger = logger or logging.getLogger("jupyter_ai_macro")
        self._sleep = sleep_fn
        self._lock = threading.Lock()
        self._last_answer: str | None = None

    def trigger_once(self) -> TriggerResult:
        """Execute one full macro cycle with concurrency protection and clipboard rollback."""
        if not self._lock.acquire(blocking=False):
            self.logger.warning("Oldingi so'rov hali yakunlanmagan — takroriy triger o'tkazib yuborildi.")
            return TriggerResult(status="busy", error="Agent hozir band")

        started = time.monotonic()
        previous_clipboard: str | None = None
        try:
            previous_clipboard = self._safe_read_clipboard()
            question, source = self._capture_question(previous_clipboard)
            if not question or source is None:
                self._safe_restore_clipboard(previous_clipboard)
                self.logger.warning("Savol topilmadi (matn belgilanmagan va zaxira bufer bo'sh).")
                return TriggerResult(
                    status="empty",
                    elapsed_s=round(time.monotonic() - started, 3),
                    error="Savol topilmadi",
                )

            preview = question.replace("\n", " ")[:90]
            self.logger.info("So'rov yuborildi [%s] (%s): %r", source, self.config.model, preview)

            raw_answer = self.client.generate(question)
            answer = clean_model_response(
                raw_answer,
                strip_markdown_fences=self.config.strip_markdown_fences,
                strip_think_tags=self.config.strip_think_tags,
            )
            if not answer:
                raise OllamaResponseError("Tozalangandan keyin javob bo'sh bo'lib qoldi")

            self.clipboard.write(answer)
            self._last_answer = answer
            self._emit_ready_signal(source)

            elapsed = round(time.monotonic() - started, 3)
            self.logger.info(
                "Javob tayyor (%.2fs, %d belgi). '%s' signali yuborildi.",
                elapsed,
                len(answer),
                self.config.ready_key,
            )
            return TriggerResult(
                status="ok",
                question=question,
                answer=answer,
                source=source,
                elapsed_s=elapsed,
            )
        except Exception as exc:  # noqa: BLE001
            elapsed = round(time.monotonic() - started, 3)
            self.logger.error("Generatsiya xatosi (%.2fs): %s", elapsed, exc)
            self._safe_restore_clipboard(previous_clipboard)
            return TriggerResult(
                status="error",
                elapsed_s=elapsed,
                error=str(exc),
            )
        finally:
            self._lock.release()

    def _capture_question(
        self,
        previous_clipboard: str | None,
    ) -> tuple[str, QuestionSource | None]:
        """Capture selected text via sentinel + copy; fall back to prior clipboard if enabled."""
        self.keyboard.wait_modifiers_released(self.config.hotkey_release_delay_ms / 1000.0)

        sentinel = f"__JUPYTER_AI_MACRO_SENTINEL_{uuid.uuid4().hex}__"
        self.clipboard.write(sentinel)
        self._sleep(0.03)
        self.keyboard.send_copy()
        self._sleep(self.config.copy_wait_ms / 1000.0)

        copied = self.clipboard.read()
        if copied != sentinel and copied.strip():
            return copied.strip(), "selection"

        # Immediately remove sentinel so user never sees internal marker while model runs.
        self._safe_restore_clipboard(previous_clipboard)

        if (
            self.config.allow_clipboard_fallback
            and previous_clipboard is not None
            and previous_clipboard.strip()
            and previous_clipboard != self._last_answer
        ):
            return previous_clipboard.strip(), "clipboard"

        return "", None

    def _emit_ready_signal(self, source: QuestionSource) -> None:
        """Pause briefly after clipboard write and emit configured ready key safely."""
        if not self.config.ready_key:
            return
        if self.config.ready_key_delay_ms > 0:
            self._sleep(self.config.ready_key_delay_ms / 1000.0)
        if self.config.deselect_before_ready_key and source == "selection":
            self.keyboard.send_right_arrow()
            self._sleep(0.02)
        self.keyboard.type_text(self.config.ready_key)

    def _safe_read_clipboard(self) -> str | None:
        try:
            return self.clipboard.read()
        except ClipboardError as exc:
            self.logger.warning("Oldingi buferni o'qishda ogohlantirish: %s", exc)
            return None

    def _safe_restore_clipboard(self, original: str | None) -> None:
        if original is None:
            return
        try:
            self.clipboard.write(original)
        except ClipboardError as exc:
            self.logger.warning("Oldingi buferni tiklab bo'lmadi: %s", exc)

    def run_forever(self) -> None:
        """Listen for the configured global hotkey until interrupted."""
        from pynput import keyboard

        pynput_combo = to_pynput_hotkey(self.config.hotkey)
        stop_event = threading.Event()

        def _on_hotkey() -> None:
            worker = threading.Thread(
                target=self.trigger_once,
                name="macro-worker",
                daemon=True,
            )
            worker.start()

        def _handle_signal(signum: int, _frame: object) -> None:
            self.logger.info("To'xtatish signali olindi (%s). Agent yopilmoqda...", signum)
            stop_event.set()

        for sig_name in ("SIGINT", "SIGTERM"):
            sig = getattr(signal, sig_name, None)
            if sig is not None:
                try:
                    signal.signal(sig, _handle_signal)
                except (OSError, ValueError):
                    pass

        self.logger.info(
            "Jupyter AI Macro ishga tushdi | hotkey=%s (%s) | model=%s | ready_key=%s",
            self.config.hotkey,
            pynput_combo,
            self.config.model,
            self.config.ready_key,
        )

        with keyboard.GlobalHotKeys({pynput_combo: _on_hotkey}) as listener:
            try:
                while listener.is_alive() and not stop_event.is_set():
                    stop_event.wait(timeout=0.5)
            except KeyboardInterrupt:
                self.logger.info("Foydalanuvchi tomonidan to'xtatildi (Ctrl+C).")
            finally:
                listener.stop()
        self.logger.info("Jupyter AI Macro to'xtatildi.")
