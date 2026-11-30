"""Offline Uzbek AI macro agent for local Jupyter environments."""

from __future__ import annotations

from .agent import MacroAgent, TriggerResult
from .config import DEFAULT_CONFIG_PATH, ConfigError, MacroConfig, load_config, save_config
from .hardware import HardwareProfile, detect_hardware
from .ollama_client import (
    OllamaClient,
    OllamaConnectionError,
    OllamaError,
    OllamaModelNotFoundError,
    OllamaResponseError,
    OllamaTimeoutError,
)
from .text_processing import clean_model_response, to_pynput_hotkey

__all__ = [
    "ConfigError",
    "DEFAULT_CONFIG_PATH",
    "HardwareProfile",
    "MacroAgent",
    "MacroConfig",
    "OllamaClient",
    "OllamaConnectionError",
    "OllamaError",
    "OllamaModelNotFoundError",
    "OllamaResponseError",
    "OllamaTimeoutError",
    "TriggerResult",
    "clean_model_response",
    "detect_hardware",
    "load_config",
    "save_config",
    "to_pynput_hotkey",
]
__version__ = "1.1.0"
