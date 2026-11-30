# Jupyter AI Macro — Offline O‘zbekcha AI Yordamchi (`A` + `Ctrl+V`)

Lokal **Ollama** modeli yordamida Jupyter (JupyterLab / Jupyter Notebook / VS Code Jupyter) muhitida **o‘zbek tilidagi savollarga 100% internetsiz** javob (kod yoki yechim) generatsiya qiluvchi, tayyor javobni tizim buferiga yozib **`A`** belgisi bilan signal beruvchi fon agenti.

To‘liq texnik spetsifikatsiya: [TZ.md](./TZ.md)

---

## Bitta buyruq bilan o‘rnatish (Jupyter terminalidan)

### Windows (PowerShell)
```powershell
.\jupyter_ai_macro\install.ps1
```
Aniq model ko‘rsatish (masalan, yengil `qwen2.5:3b`):
```powershell
.\jupyter_ai_macro\install.ps1 -Model "qwen2.5:3b"
```

### Linux / macOS (Bash)
```bash
bash jupyter_ai_macro/install.sh
```
Aniq model ko‘rsatish:
```bash
bash jupyter_ai_macro/install.sh --model qwen2.5:3b
```

O‘rnatuvchi avtomatik ravishda quyidagilarni bajaradi:
1. Python paketlarini (`requests`, `pyperclip`, `pynput`) o‘rnatadi.
2. `ollama` ni tekshiradi / o‘rnatadi va `127.0.0.1:11434` servisini ko‘taradi.
3. Uskunaga qarab optimal modelni tanlaydi (`>= 7.5 GB NVIDIA VRAM` -> `qwen2.5-coder:7b`, `>= 12 GB RAM` -> `qwen2.5:3b`, `< 12 GB RAM` -> `qwen2.5:1.5b`) va yuklab oladi.
4. `~/.jupyter_ai_macro/config.json` yaratadi va fon agentini detached rejimda ishga tushiradi.

---

## Ishlash tartibi

1. Jupyter yacheykasida (**Edit mode**) o‘zbek tilidagi savolni yozing va **belgilang** (yoki savolni oldindan `Ctrl+C` qiling).
2. **`Ctrl+Alt+A`** bosing va tugmalarni qo‘yib yuboring.
3. Agent lokal Ollama modelidan javobni oladi, markdown ramkalarini tozalab buferga yozadi va belgilangan matnni o‘chirmasdan oxiriga **`A`** harfini chiqaradi.
4. Kerakli yacheykada **`Ctrl+V`** bosib tayyor javobni qo‘ying.

> **Eslatma:** `A` tugmasi Jupyter’da **Command mode** (yacheyka tashqarisi) da "yuqoridan yangi cell qo‘shish" vazifasini bajaradi. Shu bois signalni **Edit mode** ichida kutish tavsiya etiladi.

---

## Boshqaruv buyruqlari (CLI)

```powershell
# Holat va tizim diagnostikasi (OS, RAM/VRAM, Ollama, model, daemon)
python -m jupyter_ai_macro doctor
python -m jupyter_ai_macro status

# Fon agentini boshqarish
python -m jupyter_ai_macro start
python -m jupyter_ai_macro stop
python -m jupyter_ai_macro restart
python -m jupyter_ai_macro logs --lines 50

# Terminalda to'g'ridan-to'g'ri sinov savoli (hotkey'siz)
python -m jupyter_ai_macro ask "Pandas DataFrame ichidagi NaN qiymatlarni ustun medianasi bilan to'ldiruvchi kod yozing"

# savollar_bazasi.json dan 10 ta savolda sifat sinovi
python -m jupyter_ai_macro test-qbank --limit 10
```

---

## Konfiguratsiya (`~/.jupyter_ai_macro/config.json`)

| Parametr | Standart | Tavsif |
|---|---|---|
| `ollama_url` | `http://127.0.0.1:11434/api/chat` | Lokal Ollama API manzili (`/api/generate` ham qo‘llanadi) |
| `model` | `qwen2.5:3b` (yoki `auto`) | Lokal Ollama modeli |
| `hotkey` | `ctrl+alt+a` | Global triger tugmalar kombinatsiyasi |
| `ready_key` | `A` | Bufer tayyorligini bildiruvchi belgi |
| `deselect_before_ready_key` | `true` | `A` yuborishdan oldin `Right` bosib savol o‘chib ketishini oldini olish |
| `allow_clipboard_fallback` | `true` | Matn belgilanmagan bo‘lsa oldingi buferdagi savoldan foydalanish |
| `strip_markdown_fences` | `true` | Javobdagi ```` ```python ... ``` ```` kod blokini toza ajratib olish |
| `strip_think_tags` | `true` | `<think>...</think>` fikrlash teglarini olib tashlash |
| `keep_alive` | `30m` | Modelni xotirada issiq ushlab turish vaqti |
| `timeout_seconds` | `120` | Ollama javob kutish limiti |
