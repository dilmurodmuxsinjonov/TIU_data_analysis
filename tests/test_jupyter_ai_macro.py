"""Unit and integration tests for jupyter_ai_macro."""

from __future__ import annotations

import json
import logging
import os
import shutil
import threading
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import requests

from jupyter_ai_macro.agent import MacroAgent, configure_logging
from jupyter_ai_macro.cli import main as cli_main
from jupyter_ai_macro.config import ConfigError, MacroConfig, load_config, save_config
from jupyter_ai_macro.daemon import (
    get_daemon_status,
    is_process_running,
    read_pid,
    remove_pid,
    start_daemon,
    stop_daemon,
    tail_log,
    write_pid,
)
from jupyter_ai_macro.hardware import HardwareProfile, detect_hardware
from jupyter_ai_macro.io_bridge import ClipboardError, PyperclipClipboard
from jupyter_ai_macro.ollama_client import (
    OllamaClient,
    OllamaConnectionError,
    OllamaModelNotFoundError,
    OllamaResponseError,
    OllamaTimeoutError,
)
from jupyter_ai_macro.text_processing import (
    clean_model_response,
    extract_code_from_fences,
    strip_think_blocks,
    to_pynput_hotkey,
)


# ---------------------------------------------------------------------------
# Fixtures & Test doubles
# ---------------------------------------------------------------------------


@pytest.fixture
def sandbox_dir() -> Iterator[Path]:
    """Workspace-local temp dir avoiding locked OS temp folders on Windows."""
    base = Path(".pytest_cache") / "tmp_macro" / uuid.uuid4().hex
    base.mkdir(parents=True, exist_ok=True)
    try:
        yield base
    finally:
        logger = logging.getLogger("jupyter_ai_macro")
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)
        shutil.rmtree(base, ignore_errors=True)


@dataclass
class FakeClipboard:
    content: str = ""
    history: list[str] = field(default_factory=list)
    fail_on_write: bool = False

    def read(self) -> str:
        return self.content

    def write(self, text: str) -> None:
        if self.fail_on_write:
            raise ClipboardError("Simulated clipboard lock")
        self.content = text
        self.history.append(text)


@dataclass
class FakeKeyboard:
    clipboard: FakeClipboard
    selected_text: str | None = None
    events: list[str] = field(default_factory=list)

    def wait_modifiers_released(self, min_delay_s: float, timeout_s: float = 1.5) -> None:
        self.events.append("wait_modifiers")

    def send_copy(self) -> None:
        self.events.append("copy")
        if self.selected_text is not None:
            self.clipboard.write(self.selected_text)

    def send_right_arrow(self) -> None:
        self.events.append("right")

    def type_text(self, text: str) -> None:
        self.events.append(f"type:{text}")


class FakeOllamaClient:
    def __init__(
        self,
        responses: list[str] | None = None,
        error: Exception | None = None,
        delay_s: float = 0.0,
    ) -> None:
        self.responses = list(responses or ["```python\nprint('salom')\n```"])
        self.error = error
        self.delay_s = delay_s
        self.calls: list[str] = []

    def generate(self, question: str) -> str:
        self.calls.append(question)
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        if self.error is not None:
            raise self.error
        return self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]


@dataclass
class FakeResponse:
    status_code: int = 200
    payload: dict[str, Any] | None = None
    text: str = ""

    def json(self) -> dict[str, Any]:
        if self.payload is None:
            raise ValueError("not json")
        return self.payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


class FakeSession:
    def __init__(self, *, get_resp: Any = None, post_resp: Any = None) -> None:
        self.get_resp = get_resp
        self.post_resp = post_resp
        self.last_post_url: str = ""
        self.last_post_json: dict[str, Any] = {}

    def get(self, url: str, timeout: float = 5.0) -> Any:
        if isinstance(self.get_resp, Exception):
            raise self.get_resp
        return self.get_resp

    def post(self, url: str, json: dict[str, Any], timeout: float = 120.0) -> Any:
        self.last_post_url = url
        self.last_post_json = json
        if isinstance(self.post_resp, Exception):
            raise self.post_resp
        return self.post_resp


# ---------------------------------------------------------------------------
# Config & Hardware tests
# ---------------------------------------------------------------------------


def test_config_roundtrip_and_no_overwrite(sandbox_dir: Path) -> None:
    cfg_path = sandbox_dir / "config.json"
    default_cfg = load_config(cfg_path)
    assert default_cfg.model == "qwen2.5:3b"
    assert default_cfg.ready_key == "A"

    custom = MacroConfig(model="qwen2.5-coder:7b", hotkey="alt+q", ready_key="A")
    save_config(custom, cfg_path)
    loaded = load_config(cfg_path)
    assert loaded.model == "qwen2.5-coder:7b"
    assert loaded.hotkey == "alt+q"

    # overwrite=False must keep original config intact
    save_config(MacroConfig(model="qwen2.5:1.5b"), cfg_path, overwrite=False)
    assert load_config(cfg_path).model == "qwen2.5-coder:7b"


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"ollama_url": "ftp://127.0.0.1:11434"},
        {"ollama_url": "https://api.example.com/api/chat"},
        {"model": "   "},
        {"hotkey": ""},
        {"timeout_seconds": 0},
        {"temperature": 2.5},
        {"copy_wait_ms": -10},
    ],
)
def test_config_validation_rejects_invalid_values(bad_kwargs: dict[str, Any]) -> None:
    with pytest.raises(ConfigError):
        MacroConfig.from_dict(bad_kwargs)


def test_hardware_model_recommendation() -> None:
    high_gpu = HardwareProfile("Windows", ram_gb=32.0, gpu_vram_gb=8.0, has_display_session=True)
    mid_cpu = HardwareProfile("Linux", ram_gb=16.0, gpu_vram_gb=None, has_display_session=True)
    low_ram = HardwareProfile("Windows", ram_gb=8.0, gpu_vram_gb=None, has_display_session=True)

    assert high_gpu.recommended_model == "qwen2.5-coder:7b"
    assert mid_cpu.recommended_model == "qwen2.5:3b"
    assert low_ram.recommended_model == "qwen2.5:1.5b"

    detected = detect_hardware()
    assert detected.os_name
    assert detected.recommended_model in {"qwen2.5-coder:7b", "qwen2.5:3b", "qwen2.5:1.5b"}


# ---------------------------------------------------------------------------
# Text processing & Hotkey tests
# ---------------------------------------------------------------------------


def test_clean_model_response_extracts_code_and_strips_prose_and_think() -> None:
    raw = (
        "<think>Avval pandas kerakligini o'ylayman.</think>\n"
        "Mana yechim:\n"
        "```python\n"
        "import pandas as pd\n"
        "df = df.dropna()\n"
        "```\n"
        "Ushbu kod bo'sh qiymatlarni o'chiradi."
    )
    cleaned = clean_model_response(raw, strip_markdown_fences=True, strip_think_tags=True)
    assert cleaned == "import pandas as pd\ndf = df.dropna()"


def test_clean_model_response_keeps_plain_uzbek_explanation() -> None:
    raw = "Mean — arifmetik o'rtacha, median esa tartiblangan qiymatlar o'rtasi."
    assert clean_model_response(raw) == raw
    assert extract_code_from_fences(raw) == raw


def test_clean_model_response_joins_multiple_code_blocks() -> None:
    raw = "```python\nx = 1\n```\nKeyin:\n```python\nprint(x)\n```"
    assert clean_model_response(raw) == "x = 1\n\nprint(x)"


def test_strip_think_blocks_preserves_fences_when_strip_fences_disabled() -> None:
    raw = "<think>Ichki fikr</think>\n```python\nx = 42\n```"
    assert strip_think_blocks(raw) == "```python\nx = 42\n```"
    assert (
        clean_model_response(raw, strip_markdown_fences=False, strip_think_tags=True)
        == "```python\nx = 42\n```"
    )


def test_to_pynput_hotkey_conversions() -> None:
    assert to_pynput_hotkey("ctrl+alt+a") == "<ctrl>+<alt>+a"
    assert to_pynput_hotkey("Ctrl+Shift+F9") == "<ctrl>+<shift>+<f9>"
    assert to_pynput_hotkey("<ctrl>+<alt>+q") == "<ctrl>+<alt>+q"
    with pytest.raises(ValueError):
        to_pynput_hotkey("ctrl+unknownkey")


# ---------------------------------------------------------------------------
# OllamaClient tests
# ---------------------------------------------------------------------------


def test_ollama_client_chat_and_generate_payloads() -> None:
    session = FakeSession(
        post_resp=FakeResponse(200, {"message": {"role": "assistant", "content": "x = 10"}})
    )
    client = OllamaClient(
        endpoint_url="http://127.0.0.1:11434/api/chat",
        model="qwen2.5:3b",
        system_prompt="O'zbekcha yordamchi",
        session=session,
    )
    assert client.generate("10 ga teng o'zgaruvchi yarating") == "x = 10"
    assert session.last_post_json["stream"] is False
    assert session.last_post_json["messages"][0]["role"] == "system"
    assert session.last_post_json["messages"][1]["content"] == "10 ga teng o'zgaruvchi yarating"

    gen_session = FakeSession(post_resp=FakeResponse(200, {"response": "y = 20"}))
    gen_client = OllamaClient(
        endpoint_url="http://127.0.0.1:11434/api/generate",
        model="qwen2.5:3b",
        system_prompt="System",
        session=gen_session,
    )
    assert gen_client.generate("Savol") == "y = 20"
    assert gen_session.last_post_json["prompt"] == "Savol"
    assert gen_session.last_post_json["system"] == "System"


def test_ollama_client_tags_and_errors() -> None:
    tags_session = FakeSession(
        get_resp=FakeResponse(200, {"models": [{"name": "qwen2.5:3b"}, {"name": "llama3:latest"}]})
    )
    client = OllamaClient("http://127.0.0.1:11434/api/chat", "qwen2.5:3b", "sys", session=tags_session)
    assert client.is_server_ready() is True
    assert client.has_model("qwen2.5:3b") is True
    assert client.has_model("llama3") is True
    assert client.has_model("missing:7b") is False

    conn_client = OllamaClient(
        "http://127.0.0.1:11434/api/chat",
        "qwen2.5:3b",
        "sys",
        session=FakeSession(post_resp=requests.ConnectionError("refused")),
    )
    with pytest.raises(OllamaConnectionError):
        conn_client.generate("test")

    timeout_client = OllamaClient(
        "http://127.0.0.1:11434/api/chat",
        "qwen2.5:3b",
        "sys",
        session=FakeSession(post_resp=requests.Timeout("slow")),
    )
    with pytest.raises(OllamaTimeoutError):
        timeout_client.generate("test")

    not_found_client = OllamaClient(
        "http://127.0.0.1:11434/api/chat",
        "missing:3b",
        "sys",
        session=FakeSession(post_resp=FakeResponse(404, {"error": "model 'missing:3b' not found"})),
    )
    with pytest.raises(OllamaModelNotFoundError):
        not_found_client.generate("test")

    empty_client = OllamaClient(
        "http://127.0.0.1:11434/api/chat",
        "qwen2.5:3b",
        "sys",
        session=FakeSession(post_resp=FakeResponse(200, {"message": {"content": "   "}})),
    )
    with pytest.raises(OllamaResponseError):
        empty_client.generate("test")


# ---------------------------------------------------------------------------
# MacroAgent end-to-end tests
# ---------------------------------------------------------------------------


def _build_agent(
    sandbox_dir: Path,
    *,
    clipboard: FakeClipboard,
    keyboard: FakeKeyboard,
    client: FakeOllamaClient,
    deselect: bool = True,
) -> MacroAgent:
    cfg = MacroConfig(
        ready_key="A",
        deselect_before_ready_key=deselect,
        hotkey_release_delay_ms=0,
        copy_wait_ms=0,
        ready_key_delay_ms=0,
        log_file=str(sandbox_dir / "agent.log"),
        pid_file=str(sandbox_dir / "agent.pid"),
    )
    logger = configure_logging(cfg.resolved_log_path)
    return MacroAgent(
        config=cfg,
        client=client,  # type: ignore[arg-type]
        clipboard=clipboard,
        keyboard=keyboard,
        logger=logger,
        sleep_fn=lambda _: None,
    )


def test_agent_selection_flow_writes_clean_code_and_emits_deselect_then_A(sandbox_dir: Path) -> None:
    clipboard = FakeClipboard(content="eski bufer")
    keyboard = FakeKeyboard(
        clipboard=clipboard,
        selected_text="NumPy massiv o'rtachasini hisoblang",
    )
    client = FakeOllamaClient(["Mana kod:\n```python\nnp.mean(arr)\n```"])
    agent = _build_agent(sandbox_dir, clipboard=clipboard, keyboard=keyboard, client=client, deselect=True)

    result = agent.trigger_once()

    assert result.status == "ok"
    assert result.source == "selection"
    assert result.answer == "np.mean(arr)"
    assert clipboard.content == "np.mean(arr)"
    assert keyboard.events == ["wait_modifiers", "copy", "right", "type:A"]


def test_agent_can_disable_deselect_before_ready_key(sandbox_dir: Path) -> None:
    clipboard = FakeClipboard()
    keyboard = FakeKeyboard(clipboard=clipboard, selected_text="Savol matni")
    client = FakeOllamaClient(["print(123)"])
    agent = _build_agent(sandbox_dir, clipboard=clipboard, keyboard=keyboard, client=client, deselect=False)

    result = agent.trigger_once()
    assert result.status == "ok"
    assert keyboard.events == ["wait_modifiers", "copy", "type:A"]


def test_agent_clipboard_fallback_and_prevents_resending_previous_answer(sandbox_dir: Path) -> None:
    clipboard = FakeClipboard(content="Pandas DataFrame dublikatlarini o'chirish kodi")
    keyboard = FakeKeyboard(clipboard=clipboard, selected_text=None)
    client = FakeOllamaClient(["```python\ndf = df.drop_duplicates()\n```"])
    agent = _build_agent(sandbox_dir, clipboard=clipboard, keyboard=keyboard, client=client)

    first = agent.trigger_once()
    assert first.status == "ok"
    assert first.source == "clipboard"
    assert clipboard.content == "df = df.drop_duplicates()"
    assert keyboard.events == ["wait_modifiers", "copy", "type:A"]

    # Second trigger with no selection must NOT re-send the previous AI answer
    keyboard.events.clear()
    second = agent.trigger_once()
    assert second.status == "empty"
    assert clipboard.content == "df = df.drop_duplicates()"
    assert len(client.calls) == 1
    assert "type:A" not in keyboard.events


def test_agent_preserves_clipboard_and_skips_A_on_ollama_error(sandbox_dir: Path) -> None:
    clipboard = FakeClipboard(content="muhim eski matn")
    keyboard = FakeKeyboard(clipboard=clipboard, selected_text="Xato beruvchi savol")
    client = FakeOllamaClient(error=OllamaTimeoutError("timeout"))
    agent = _build_agent(sandbox_dir, clipboard=clipboard, keyboard=keyboard, client=client)

    result = agent.trigger_once()
    assert result.status == "error"
    assert clipboard.content == "muhim eski matn"
    assert "type:A" not in keyboard.events


def test_agent_blocks_concurrent_triggers_with_lock(sandbox_dir: Path) -> None:
    clipboard = FakeClipboard()
    keyboard = FakeKeyboard(clipboard=clipboard, selected_text="Sekin savol")
    client = FakeOllamaClient(["javob"], delay_s=0.15)
    agent = _build_agent(sandbox_dir, clipboard=clipboard, keyboard=keyboard, client=client)

    results: list[Any] = []
    t1 = threading.Thread(target=lambda: results.append(agent.trigger_once()))
    t1.start()
    time.sleep(0.03)
    second_result = agent.trigger_once()
    t1.join(timeout=2)

    assert second_result.status == "busy"
    assert len(results) == 1 and results[0].status == "ok"
    assert keyboard.events.count("type:A") == 1


def test_agent_five_consecutive_questions_from_qbank(sandbox_dir: Path) -> None:
    qbank_path = Path("savollar_bazasi/savollar_bazasi.json")
    assert qbank_path.exists()
    questions = [item["question"] for item in json.loads(qbank_path.read_text(encoding="utf-8"))[:5]]

    clipboard = FakeClipboard()
    keyboard = FakeKeyboard(clipboard=clipboard)
    client = FakeOllamaClient([f"```python\n# yechim {i}\n```" for i in range(1, 6)])
    agent = _build_agent(sandbox_dir, clipboard=clipboard, keyboard=keyboard, client=client)

    for idx, question in enumerate(questions, start=1):
        keyboard.selected_text = question
        res = agent.trigger_once()
        assert res.status == "ok"
        assert res.answer == f"# yechim {idx}"
        assert clipboard.content == f"# yechim {idx}"

    assert len(client.calls) == 5
    assert keyboard.events.count("type:A") == 5


# ---------------------------------------------------------------------------
# Clipboard retry, Daemon & CLI tests
# ---------------------------------------------------------------------------


def test_pyperclip_clipboard_retries_transient_error(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = {"count": 0}

    def flaky_copy(text: str) -> None:
        attempts["count"] += 1
        if attempts["count"] < 2:
            raise RuntimeError("busy")

    import pyperclip

    monkeypatch.setattr(pyperclip, "copy", flaky_copy)
    cb = PyperclipClipboard(retries=3, retry_delay_s=0.0, sleep_fn=lambda _: None)
    cb.write("salom")
    assert attempts["count"] == 2


def test_daemon_pid_and_log_helpers(sandbox_dir: Path) -> None:
    pid_file = sandbox_dir / "agent.pid"
    log_file = sandbox_dir / "agent.log"

    write_pid(pid_file, os.getpid())
    assert read_pid(pid_file) == os.getpid()
    assert is_process_running(os.getpid()) is True

    cfg = MacroConfig(pid_file=str(pid_file), log_file=str(log_file))
    status = get_daemon_status(cfg)
    assert status.running is True and status.pid == os.getpid()

    remove_pid(pid_file)
    assert read_pid(pid_file) is None

    log_file.write_text("line1\nline2\nline3\n", encoding="utf-8")
    assert tail_log(log_file, lines=2) == "line2\nline3"


def test_daemon_start_status_and_stop_lifecycle(sandbox_dir: Path) -> None:
    cfg_path = sandbox_dir / "daemon_config.json"
    cfg = MacroConfig(
        pid_file=str(sandbox_dir / "daemon.pid"),
        log_file=str(sandbox_dir / "daemon.log"),
    )
    save_config(cfg, cfg_path)

    started = start_daemon(cfg, cfg_path, startup_wait_s=1.0)
    try:
        assert started.running is True
        assert started.pid is not None
        assert "Jupyter AI Macro ishga tushdi" in tail_log(cfg.resolved_log_path, lines=20)
    finally:
        stopped = stop_daemon(cfg)

    assert stopped is True
    assert get_daemon_status(cfg).running is False


def test_cli_init_config_and_ask(sandbox_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    cfg_path = sandbox_dir / "config.json"
    exit_code = cli_main(["--config", str(cfg_path), "init-config", "--model", "qwen2.5:3b"])
    assert exit_code == 0
    assert cfg_path.exists()

    monkeypatch.setattr(
        OllamaClient,
        "generate",
        lambda self, q: "```python\nprint('ok')\n```",
    )
    ask_code = cli_main(["--config", str(cfg_path), "ask", "Salom chiqaruvchi kod"])
    assert ask_code == 0
    captured = capsys.readouterr()
    assert "print('ok')" in captured.out
