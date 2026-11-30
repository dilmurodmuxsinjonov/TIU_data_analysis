"""Post-processing helpers for cleaning LLM responses and normalizing shortcuts."""

from __future__ import annotations

import re


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(
    r"```(?:[a-zA-Z0-9_+-]*)[ \t]*\r?\n(.*?)```",
    flags=re.DOTALL,
)

_MODIFIER_MAP: dict[str, str] = {
    "ctrl": "<ctrl>",
    "control": "<ctrl>",
    "alt": "<alt>",
    "option": "<alt>",
    "shift": "<shift>",
    "cmd": "<cmd>",
    "win": "<cmd>",
    "super": "<cmd>",
    "meta": "<cmd>",
    "enter": "<enter>",
    "return": "<enter>",
    "space": "<space>",
    "tab": "<tab>",
    "esc": "<esc>",
    "escape": "<esc>",
}


def strip_think_blocks(text: str) -> str:
    """Remove <think>...</think> reasoning sections emitted by reasoning models."""
    return _THINK_BLOCK_RE.sub("", text).strip()


def extract_code_from_fences(text: str) -> str:
    """Extract clean code when markdown fences exist, otherwise return trimmed text."""
    blocks = [match.group(1).strip("\r\n") for match in _CODE_FENCE_RE.finditer(text)]
    non_empty = [block for block in blocks if block.strip()]
    if non_empty:
        return "\n\n".join(non_empty).strip()
    return text.strip()


def clean_model_response(
    raw_text: str,
    *,
    strip_markdown_fences: bool = True,
    strip_think_tags: bool = True,
) -> str:
    """Clean raw LLM output according to user formatting flags."""
    cleaned = raw_text.strip()
    if strip_think_tags:
        cleaned = strip_think_blocks(cleaned)
    if strip_markdown_fences:
        cleaned = extract_code_from_fences(cleaned)
    return cleaned.strip()


def to_pynput_hotkey(shortcut: str) -> str:
    """Convert human shortcut syntax ('ctrl+alt+a') to pynput ('<ctrl>+<alt>+a')."""
    raw_tokens = [token.strip().lower() for token in shortcut.split("+") if token.strip()]
    if not raw_tokens:
        raise ValueError("Hotkey cannot be empty")

    converted: list[str] = []
    for token in raw_tokens:
        if token.startswith("<") and token.endswith(">"):
            converted.append(token)
        elif token in _MODIFIER_MAP:
            converted.append(_MODIFIER_MAP[token])
        elif re.fullmatch(r"f([1-9]|1[0-2])", token):
            converted.append(f"<{token}>")
        elif len(token) == 1:
            converted.append(token)
        else:
            raise ValueError(f"Unsupported hotkey token: {token!r}")

    return "+".join(converted)
