#!/usr/bin/env bash
# Jupyter AI Macro — Linux/macOS uchun bitta buyruqli o'rnatuvchi (Ollama + Model + Fon agenti)
set -euo pipefail

MODEL="auto"
HOTKEY="ctrl+alt+a"
READY_KEY="A"
FORCE_CONFIG="0"
NO_START="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --hotkey) HOTKEY="$2"; shift 2 ;;
    --ready-key) READY_KEY="$2"; shift 2 ;;
    --force-config) FORCE_CONFIG="1"; shift ;;
    --no-start) NO_START="1"; shift ;;
    *) echo "Noma'lum parametr: $1" >&2; exit 1 ;;
  esac
done

step() {
  printf "\n==> %s\n" "$1"
}

step "1/6: Muhit va Python tekshirilmoqda"
PYTHON_BIN="$(command -v python3 || command -v python || true)"
if [[ -z "$PYTHON_BIN" ]]; then
  echo "XATO: Python 3 topilmadi." >&2
  exit 1
fi

OS_NAME="$(uname -s)"
if [[ "$OS_NAME" == "Linux" ]]; then
  if [[ -z "${DISPLAY:-}" && -z "${WAYLAND_DISPLAY:-}" ]]; then
    echo "OGOHLANTIRISH: DISPLAY/WAYLAND_DISPLAY topilmadi (headless/server muhit)."
    echo "Global hotkey va bufer faqat desktop sessiyada ishlaydi; serverda 'ask' buyrug'idan foydalaning."
  fi
  if ! command -v xclip >/dev/null 2>&1 && ! command -v xsel >/dev/null 2>&1 && ! command -v wl-copy >/dev/null 2>&1; then
    echo "OGOHLANTIRISH: xclip/xsel/wl-copy topilmadi. Linux buferi uchun 'sudo apt install xclip' talab qilinishi mumkin."
  fi
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" 2>/dev/null && pwd || true)"
if [[ -n "$SCRIPT_DIR" && -f "$SCRIPT_DIR/agent.py" ]]; then
  REPO_ROOT="$(dirname "$SCRIPT_DIR")"
else
  REPO_ROOT="$HOME/.jupyter_ai_macro/repo"
  if [[ ! -f "$REPO_ROOT/jupyter_ai_macro/agent.py" ]]; then
    step "Repozitoriy yuklab olinmoqda: $REPO_ROOT"
    mkdir -p "$(dirname "$REPO_ROOT")"
    git clone --depth 1 https://github.com/dilmurodmuxsinjonov/TIU_data_analysis.git "$REPO_ROOT"
  fi
fi

export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
echo "Repo   : $REPO_ROOT"
echo "Python : $PYTHON_BIN"

step "2/6: Python kutubxonalari o'rnatilmoqda"
"$PYTHON_BIN" -m pip install --quiet -r "$REPO_ROOT/jupyter_ai_macro/requirements.txt"

step "3/6: Ollama tekshirilmoqda / o'rnatilmoqda"
if ! command -v ollama >/dev/null 2>&1; then
  if [[ "$OS_NAME" == "Darwin" ]] && command -v brew >/dev/null 2>&1; then
    brew install ollama
  else
    curl -fsSL https://ollama.com/install.sh | sh
  fi
fi

is_ollama_ready() {
  curl -fsS --max-time 2 http://127.0.0.1:11434/api/tags >/dev/null 2>&1
}

if ! is_ollama_ready; then
  echo "Ollama serveri fon rejimda ishga tushirilmoqda..."
  mkdir -p "$HOME/.jupyter_ai_macro"
  nohup ollama serve >>"$HOME/.jupyter_ai_macro/ollama.log" 2>&1 &
  READY="0"
  for _ in $(seq 1 30); do
    sleep 1
    if is_ollama_ready; then
      READY="1"
      break
    fi
  done
  if [[ "$READY" != "1" ]]; then
    echo "XATO: Ollama serveri 30 soniya ichida 127.0.0.1:11434 portida ko'tarilmadi." >&2
    exit 1
  fi
fi
echo "Ollama serveri tayyor (http://127.0.0.1:11434)."

step "4/6: Uskuna profili va lokal model yuklab olinmoqda"
SELECTED_MODEL="$MODEL"
if [[ "$SELECTED_MODEL" == "auto" ]]; then
  SELECTED_MODEL="$("$PYTHON_BIN" -c 'from jupyter_ai_macro.hardware import detect_hardware; print(detect_hardware().recommended_model)')"
fi
echo "Tanlangan model: $SELECTED_MODEL"
ollama pull "$SELECTED_MODEL"

step "5/6: Konfiguratsiya yaratilmoqda (~/.jupyter_ai_macro/config.json)"
INIT_ARGS=(-m jupyter_ai_macro init-config --model "$SELECTED_MODEL" --hotkey "$HOTKEY" --ready-key "$READY_KEY")
if [[ "$FORCE_CONFIG" == "1" ]]; then
  INIT_ARGS+=(--force)
fi
"$PYTHON_BIN" "${INIT_ARGS[@]}"

if [[ "$NO_START" != "1" ]]; then
  step "6/6: Fon agenti ishga tushirilmoqda va tekshirilmoqda"
  "$PYTHON_BIN" -m jupyter_ai_macro restart
  "$PYTHON_BIN" -m jupyter_ai_macro doctor || true
else
  step "6/6: --no-start berilgan — fon agenti ishga tushirilmadi"
fi

cat <<EOF

O'rnatish yakunlandi!
Foydalanish:
  1. Jupyter yacheykasida o'zbekcha savolni belgilang.
  2. [$HOTKEY] bosing -> javob tayyor bo'lgach '$READY_KEY' chiqadi.
  3. Kerakli joyda [Ctrl+V] bosib javobni qo'ying.

Boshqaruv buyruqlari:
  $PYTHON_BIN -m jupyter_ai_macro status | stop | restart | logs | doctor
EOF
