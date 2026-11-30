"""Configuration model, validation, and JSON persistence for jupyter_ai_macro."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit


DEFAULT_CONFIG_DIR = Path.home() / ".jupyter_ai_macro"
DEFAULT_CONFIG_PATH = DEFAULT_CONFIG_DIR / "config.json"

DEFAULT_SYSTEM_PROMPT = (
    "Siz o'zbek tilidagi savol va masalalarga aniq, to'g'ri va amaliy javob "
    "beruvchi yordamchisiz. Agar kod so'ralsa, faqat ishlaydigan toza "
    "Python/SQL kodini bering, ortiqcha kirish va yakuniy matnlarsiz."
)


class ConfigError(ValueError):
    """Raised when configuration values are invalid or malformed."""


@dataclass(slots=True)
class MacroConfig:
    """Runtime settings for the offline Jupyter AI macro agent."""

    ollama_url: str = "http://127.0.0.1:11434/api/chat"
    model: str = "qwen2.5:3b"
    hotkey: str = "ctrl+alt+a"
    ready_key: str = "A"
    deselect_before_ready_key: bool = True
    allow_clipboard_fallback: bool = True
    strip_markdown_fences: bool = True
    strip_think_tags: bool = True
    temperature: float = 0.2
    keep_alive: str = "30m"
    timeout_seconds: int = 120
    hotkey_release_delay_ms: int = 250
    copy_wait_ms: int = 150
    ready_key_delay_ms: int = 100
    log_file: str = "~/.jupyter_ai_macro/agent.log"
    pid_file: str = "~/.jupyter_ai_macro/agent.pid"
    system_prompt: str = DEFAULT_SYSTEM_PROMPT

    def validate(self) -> None:
        """Validate configuration invariants and raise ConfigError on problems."""
        parsed = urlsplit(self.ollama_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ConfigError("ollama_url must start with http:// or https://")
        if parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ConfigError(
                "ollama_url faqat lokal (127.0.0.1 / localhost) manzil bo'lishi shart (NFR-4)"
            )
        if not self.model.strip():
            raise ConfigError("model must be a non-empty Ollama model name")
        if not self.hotkey.strip():
            raise ConfigError("hotkey must be a non-empty shortcut string")
        if self.timeout_seconds <= 0:
            raise ConfigError("timeout_seconds must be positive")
        if not 0.0 <= self.temperature <= 2.0:
            raise ConfigError("temperature must be between 0.0 and 2.0")
        for delay_field in (
            "hotkey_release_delay_ms",
            "copy_wait_ms",
            "ready_key_delay_ms",
        ):
            if getattr(self, delay_field) < 0:
                raise ConfigError(f"{delay_field} must be non-negative")

    @property
    def resolved_log_path(self) -> Path:
        return Path(self.log_file).expanduser()

    @property
    def resolved_pid_path(self) -> Path:
        return Path(self.pid_file).expanduser()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> MacroConfig:
        valid_fields = set(cls.__dataclass_fields__.keys())
        filtered = {key: value for key, value in raw.items() if key in valid_fields}
        try:
            config = cls(**filtered)
        except TypeError as exc:
            raise ConfigError(f"Invalid configuration fields: {exc}") from exc
        config.validate()
        return config


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> MacroConfig:
    """Load MacroConfig from JSON file, falling back to defaults if absent."""
    config_path = Path(path).expanduser()
    if not config_path.exists():
        config = MacroConfig()
        config.validate()
        return config

    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Failed to read config {config_path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise ConfigError(f"Config root in {config_path} must be a JSON object")
    return MacroConfig.from_dict(raw)


def save_config(
    config: MacroConfig,
    path: Path | str = DEFAULT_CONFIG_PATH,
    *,
    overwrite: bool = True,
) -> Path:
    """Persist MacroConfig as formatted UTF-8 JSON."""
    config.validate()
    config_path = Path(path).expanduser()
    if config_path.exists() and not overwrite:
        return config_path

    config_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(config.to_dict(), indent=2, ensure_ascii=False) + "\n"
    config_path.write_text(payload, encoding="utf-8")
    return config_path
