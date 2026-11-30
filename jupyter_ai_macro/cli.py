"""Command-line interface for managing and testing jupyter_ai_macro."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Sequence

from .agent import MacroAgent, configure_logging
from .config import DEFAULT_CONFIG_PATH, MacroConfig, load_config, save_config
from .daemon import (
    get_daemon_status,
    read_pid,
    remove_pid,
    start_daemon,
    stop_daemon,
    tail_log,
    write_pid,
)
from .hardware import detect_hardware
from .io_bridge import PynputKeyboard, PyperclipClipboard
from .ollama_client import OllamaClient, OllamaError
from .text_processing import clean_model_response


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--config",
        type=Path,
        default=argparse.SUPPRESS,
        help=f"Konfiguratsiya fayli yo'li (standart: {DEFAULT_CONFIG_PATH})",
    )

    parser = argparse.ArgumentParser(
        prog="python -m jupyter_ai_macro",
        description="Jupyter muhitida offline o'zbekcha AI makro agenti boshqaruvi",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=f"Konfiguratsiya fayli yo'li (standart: {DEFAULT_CONFIG_PATH})",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    init_p = sub.add_parser("init-config", parents=[common], help="Standart config.json yaratish")
    init_p.add_argument("--model", default="auto", help="Ollama modeli nomi yoki 'auto'")
    init_p.add_argument("--hotkey", default="ctrl+alt+a", help="Triger tugmalar ketma-ketligi")
    init_p.add_argument("--ready-key", default="A", help="Tayyorlik signali belgisi")
    init_p.add_argument("--force", action="store_true", help="Mavjud config.json ni qayta yozish")

    sub.add_parser("start", parents=[common], help="Fon agentini ishga tushirish (detached daemon)")
    sub.add_parser("stop", parents=[common], help="Fon agentini to'xtatish")
    sub.add_parser("restart", parents=[common], help="Fon agentini qayta ishga tushirish")
    sub.add_parser("status", parents=[common], help="Fon agenti holatini ko'rish")

    run_p = sub.add_parser("run", parents=[common], help="Agentni foreground rejimda ishga tushirish")
    run_p.add_argument("--console", action="store_true", help="Loglarni terminalga ham chiqarish")

    logs_p = sub.add_parser("logs", parents=[common], help="Oxirgi log yozuvlarini ko'rish")
    logs_p.add_argument("--lines", type=int, default=40, help="Chiqariladigan satrlar soni")

    sub.add_parser("doctor", parents=[common], help="OS, display, Ollama, model va paketlar diagnostikasi")

    ask_p = sub.add_parser("ask", parents=[common], help="Lokal Ollama modeliga sinov savoli yuborish")
    ask_p.add_argument("question", help="O'zbek tilidagi savol matni")
    ask_p.add_argument("--raw", action="store_true", help="Markdown tozalashsiz xom javobni chiqarish")

    qbank_p = sub.add_parser(
        "test-qbank",
        parents=[common],
        help="savollar_bazasi.json dan N ta savolda offline javob sifatini tekshirish",
    )
    qbank_p.add_argument(
        "--file",
        type=Path,
        default=Path("savollar_bazasi/savollar_bazasi.json"),
        help="Savollar JSON fayli",
    )
    qbank_p.add_argument("--limit", type=int, default=10, help="Sinov savollari soni")

    return parser


def _cmd_init_config(args: argparse.Namespace) -> int:
    hw = detect_hardware()
    selected_model = hw.recommended_model if args.model == "auto" else args.model
    cfg = MacroConfig(
        model=selected_model,
        hotkey=args.hotkey,
        ready_key=args.ready_key,
    )
    path = save_config(cfg, args.config, overwrite=args.force)
    print(f"Config tayyor: {path}")
    print(f"Model: {cfg.model} | Hotkey: {cfg.hotkey} | Ready key: {cfg.ready_key}")
    return 0


def _cmd_start(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    status = start_daemon(cfg, args.config)
    if status.running:
        print(f"Agent ishga tushdi (PID={status.pid}). Log: {status.log_file}")
        return 0
    print(f"XATO: Agent fon jarayonida saqlanmadi. Loglarni tekshiring: {status.log_file}", file=sys.stderr)
    return 1


def _cmd_stop(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    stopped = stop_daemon(cfg)
    if stopped:
        print("Agent to'xtatildi.")
    else:
        print("Agent ishlamayotgan edi.")
    return 0


def _cmd_restart(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    stop_daemon(cfg)
    status = start_daemon(cfg, args.config)
    if status.running:
        print(f"Agent qayta ishga tushdi (PID={status.pid}).")
        return 0
    print(f"XATO: Agent qayta ishga tushmadi. Log: {status.log_file}", file=sys.stderr)
    return 1


def _cmd_status(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    status = get_daemon_status(cfg)
    if status.running:
        print(f"HOLAT: RUNNING (PID={status.pid}) | Model: {cfg.model} | Hotkey: {cfg.hotkey}")
        return 0
    print(f"HOLAT: STOPPED | Config: {args.config.expanduser()}")
    return 1


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    logger = configure_logging(cfg.resolved_log_path, also_console=args.console)
    write_pid(cfg.resolved_pid_path, os.getpid())
    try:
        agent = MacroAgent(
            config=cfg,
            client=OllamaClient.from_config(cfg),
            clipboard=PyperclipClipboard(),
            keyboard=PynputKeyboard(),
            logger=logger,
        )
        agent.run_forever()
    finally:
        if read_pid(cfg.resolved_pid_path) == os.getpid():
            remove_pid(cfg.resolved_pid_path)
    return 0


def _cmd_logs(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    output = tail_log(cfg.resolved_log_path, lines=args.lines)
    if not output:
        print(f"Log fayli topilmadi yoki bo'sh: {cfg.resolved_log_path}")
        return 0
    print(output)
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    hw = detect_hardware()
    client = OllamaClient.from_config(cfg)
    status = get_daemon_status(cfg)

    ok = True
    print("=== Jupyter AI Macro Diagnostika ===")
    print(f"OS             : {hw.os_name}")
    print(f"RAM            : {hw.ram_gb if hw.ram_gb is not None else 'noma`lum'} GB")
    print(f"NVIDIA VRAM    : {hw.gpu_vram_gb if hw.gpu_vram_gb is not None else 'yo`q'} GB")
    print(f"Tavsiya model  : {hw.recommended_model}")
    print(f"Display sessiya: {'OK' if hw.has_display_session else 'YO`Q (headless — hotkey ishlamaydi!)'}")
    if not hw.has_display_session:
        ok = False

    print(f"Config fayli   : {args.config.expanduser()} ({'mavjud' if args.config.expanduser().exists() else 'standart'})")
    print(f"Tanlangan model: {cfg.model}")
    print(f"Hotkey         : {cfg.hotkey} -> ready_key='{cfg.ready_key}'")
    print(f"Fon agenti     : {'RUNNING (PID=' + str(status.pid) + ')' if status.running else 'STOPPED'}")

    if client.is_server_ready():
        models = client.list_models()
        has_target = client.has_model(cfg.model)
        print(f"Ollama server  : OK ({client.base_url})")
        print(f"Model mavjud   : {'OK' if has_target else f'YO`Q -> ollama pull {cfg.model}'}")
        if models:
            print(f"O'rnatilganlar : {', '.join(models)}")
        if not has_target:
            ok = False
    else:
        print(f"Ollama server  : ULANMADI ({client.base_url}) -> `ollama serve` ni tekshiring")
        ok = False

    return 0 if ok else 1


def _cmd_ask(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    client = OllamaClient.from_config(cfg)
    try:
        raw = client.generate(args.question)
    except (OllamaError, ValueError) as exc:
        print(f"XATO: {exc}", file=sys.stderr)
        return 1

    output = (
        raw
        if args.raw
        else clean_model_response(
            raw,
            strip_markdown_fences=cfg.strip_markdown_fences,
            strip_think_tags=cfg.strip_think_tags,
        )
    )
    print(output)
    return 0


def _cmd_test_qbank(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    client = OllamaClient.from_config(cfg)
    qbank_path = Path(args.file)
    if not qbank_path.exists():
        print(f"XATO: Fayl topilmadi: {qbank_path}", file=sys.stderr)
        return 1

    data = json.loads(qbank_path.read_text(encoding="utf-8"))
    questions = data if isinstance(data, list) else data.get("savollar", [])
    subset = questions[: max(1, args.limit)]

    passed = 0
    for idx, item in enumerate(subset, start=1):
        prompt = (
            item.get("question") or item.get("savol") or ""
            if isinstance(item, dict)
            else str(item)
        )
        if not prompt.strip():
            continue
        try:
            raw = client.generate(prompt)
            ans = clean_model_response(
                raw,
                strip_markdown_fences=cfg.strip_markdown_fences,
                strip_think_tags=cfg.strip_think_tags,
            )
            ok = bool(ans.strip())
            passed += int(ok)
            print(f"[{idx}/{len(subset)}] {'OK' if ok else 'EMPTY'} | {prompt[:60]}...")
        except OllamaError as exc:
            print(f"[{idx}/{len(subset)}] FAIL | {exc}", file=sys.stderr)

    print(f"\nNatija: {passed}/{len(subset)} savolga muvaffaqiyatli javob olindi.")
    return 0 if passed == len(subset) else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    dispatch = {
        "init-config": _cmd_init_config,
        "start": _cmd_start,
        "stop": _cmd_stop,
        "restart": _cmd_restart,
        "status": _cmd_status,
        "run": _cmd_run,
        "logs": _cmd_logs,
        "doctor": _cmd_doctor,
        "ask": _cmd_ask,
        "test-qbank": _cmd_test_qbank,
    }
    return dispatch[args.command](args)
