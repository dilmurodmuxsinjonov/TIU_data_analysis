# TEXNIK TOPSHIRIQ (TZ)

**Loyiha nomi:** Jupyter muhitida o‘zbek tilidagi savollarga mahalliy AI orqali javob generatsiya qiluvchi va `A` signali + `Ctrl+V` orqali natija beruvchi makro/skript tizimi  
**Versiya:** 1.1 (Texnik tahlil va tuzatishlar bilan yangilangan)  
**Sana:** 2026-yil 1-dekabr  
**Issue:** `#7`

---

## 1. Umumiy ma’lumot va loyiha maqsadi

### 1.1. Maqsad
Foydalanuvchiga **lokal kompyuterda ishlayotgan Jupyter (JupyterLab / Jupyter Notebook / VS Code Jupyter)** muhitida **o‘zbek tilidagi masalalar yoki savollarga** mahalliy (**100% offline**) sun’iy intellekt modeli yordamida avtomatik javob (kod/yechim) tayyorlaydigan, javob tayyor bo‘lganini **`A`** signali bilan bildiradigan va **`Ctrl+V`** bosilganda tayyor javobni buferdan joylashtiradigan tizimni **Jupyter terminali orqali bitta buyruq bilan o‘rnatish va ishga tushirish**.

### 1.2. Qo‘llanish chegarasi (Muhit talabi)
* **Qo‘llab-quvvatlanadigan muhit:** Foydalanuvchining o‘z kompyuterida (lokal **Windows**, **macOS**, yoki **Linux Desktop X11**) ishlayotgan JupyterLab / Jupyter Notebook / VS Code Jupyter.
* **Cheklov:** Global hotkey va tizim buferi (`clipboard`) foydalanuvchi ishchi stoli sessiyasiga bog‘liq bo‘lgani uchun, masofaviy server (JupyterHub / Colab / headless Docker / displaysiz SSH) ichida ishga tushirilganda klaviatura/bufer rejimi ishlamaydi; bunday muhitda o‘rnatuvchi va `doctor` diagnostikasi aniq ogohlantirish chiqaradi va CLI (`ask`) rejimi taklif etiladi.

---

## 2. Arxitektura va ishlash ssenariysi

### 2.1. Komponentlar arxitekturasi
1. **Installer / Bootstrapper (`install.ps1` — Windows, `install.sh` — Linux/macOS):**
   * Jupyter terminalidan bitta buyruq bilan ishga tushiriladi.
   * OS, grafik sessiya, RAM va NVIDIA GPU VRAM (`nvidia-smi`) ko‘rsatkichlarini aniqlaydi.
   * `ollama` mavjudligini tekshiradi (yo‘q bo‘lsa o‘rnatadi), servisni ko‘taradi va `GET /api/tags` orqali tayyor bo‘lishini kutadi.
   * Uskuna profiliga mos lokal modelni yuklab oladi (`auto` yoki qo‘lda berilgan `--model`).
   * Python paketlarini o‘rnatadi, `~/.jupyter_ai_macro/config.json` ni yaratadi va fon agentini mustaqil jarayon (detached daemon) sifatida ishga tushiradi.
2. **Local LLM Runtime (Ollama):**
   * `http://127.0.0.1:11434` manzilida mahalliy ishlaydi (IPv6 `localhost` kechikishisiz).
   * Standart endpoint: `POST /api/chat` (`"stream": false`, `"keep_alive": "30m"`) — Qwen modellari chat-shabloni bilan to‘liq mos (orqaga moslik uchun `/api/generate` ham qo‘llab-quvvatlanadi).
3. **Hotkey & Clipboard Agent (`jupyter_ai_macro/`):**
   * `config.py` — konfiguratsiyani yuklash, tekshirish va saqlash.
   * `hardware.py` — OS, RAM va GPU VRAM asosida optimal model profilini aniqlash.
   * `ollama_client.py` — Ollama API bilan aloqa, health-check va xatolarni qayta ishlash.
   * `text_processing.py` — `<think>` teglari va markdown kod ramkalarini (` ```python ... ``` `) aqlli tozalash.
   * `io_bridge.py` — modifier tugmalar (`Ctrl`, `Alt`, `Shift`) qo‘yib yuborilishini kutish (debounce), sentinel orqali belgilangan matnni aniq ajratish, buferni xavfsiz yozish/tiklash va klaviatura layout’idan mustaqil `A` belgisini yuborish.
   * `agent.py` — `threading.Lock` orqali parallel chaqiruvlarni bloklovchi asosiy ishlash sikli.
   * `daemon.py` va `cli.py` — fon jarayonini boshqarish (`start`, `stop`, `restart`, `status`, `logs`, `doctor`, `ask`).

### 2.2. Asosiy ishlash oqimi (End-to-End Flow)
1. Foydalanuvchi Jupyter yacheykasida (Edit mode’da) o‘zbek tilidagi masala/savolni yozadi va belgilaydi (yoki savolni oldindan buferga nusxalaydi).
2. Foydalanuvchi triger tugmalarini bosadi (standart: `ctrl+alt+a`).
3. **Agent** avval bandlik qulfini (`busy lock`) tekshiradi (agar avvalgi so‘rov tugamagan bo‘lsa, dublikat chaqiruvni rad etadi va logga yozadi).
4. **Modifier Debounce:** Agent `Ctrl`/`Alt`/`Shift` tugmalari qo‘yib yuborilishini kutadi (aks holda `Ctrl+C` o‘rniga `Ctrl+Alt+C` ketib qolishi oldini olish uchun).
5. **Savolni xavfsiz olish (Sentinel usuli):**
   * Joriy bufer (`previous_clipboard`) zaxiraga olinadi.
   * Vaqtinchalik noyob sentinel qiymat buferga yozilib, `Ctrl+C` (`Cmd+C`) yuboriladi.
   * Agar bufer o‘zgargan bo‘lsa — yangi belgilangan matn savol sifatida olinadi.
   * Agar o‘zgarmagan bo‘lsa — `previous_clipboard` darhol tiklanadi; zaxira rejim yoqilgan bo‘lsa va u avvalgi AI javobi bilan bir xil bo‘lmasa, savol sifatida ishlatiladi.
6. **Agent** tizim ko‘rsatmasi (*system prompt*) bilan savolni lokal Ollama `/api/chat` API-ga yuboradi.
7. Javob tayyor bo‘lgach:
   * `<think>...</think>` va `strip_markdown_fences=true` bo‘lganda markdown kod bloklari tozalanadi (kod atrofidagi ortiqcha izohlar olib tashlanadi; agar javobda kod bloki bo‘lmasa, toza matn saqlanadi).
   * Natija `retry` mexanizmi bilan tizim buferiga yoziladi.
   * `ready_key_delay_ms` (`100 ms`) kutiladi.
   * Agar `deselect_before_ready_key=true` va savol tanlash orqali olingan bo‘lsa, avval `Right` tugmasi yuborilib tanlov bekor qilinadi (savol o‘chib ketmasligi uchun), so‘ngra layout’dan mustaqil **`A`** belgisi kiritiladi.
8. Foydalanuvchi kerakli joyda **`Ctrl+V`** bosib tayyor javobni joylashtiradi.
9. Xatolik yoki timeout yuz bersa, xato logga yoziladi, `A` yuborilmaydi va `previous_clipboard` tiklanadi.

---

## 3. Funktsional talablar

### 3.1. Bitta buyruq bilan o‘rnatish (One-Command Setup)
* **FR-1:** Windows Jupyter terminalida `install.ps1`, Linux/macOS terminalida `install.sh` orqali bitta buyruqda o‘rnatish.
* **FR-2:** Skript avtomatik bajaradi:
  1. OS, Python, grafik muhit, RAM va GPU VRAM tekshiruvi.
  2. `ollama` tekshiruvi/o‘rnatilishi (Windows’da `%LOCALAPPDATA%\Programs\Ollama\ollama.exe` yo‘li ham tekshiriladi) va servis tayyorligini kutish (`GET /api/tags`).
  3. Uskunaga mos modelni yuklash (`>= 7.5 GB VRAM` -> `qwen2.5-coder:7b`, `>= 12 GB RAM` -> `qwen2.5:3b`, `< 12 GB RAM` -> `qwen2.5:1.5b`; `--model` bilan qo‘lda tanlash mumkin).
  4. Python paketlarini (`requests`, `pyperclip`, `pynput`) o‘rnatish.
  5. `~/.jupyter_ai_macro/config.json` yaratish (mavjud sozlamalarni `--force` siz buzmaslik).
  6. Fon agentini detached daemon holatda ishga tushirish va `status` bilan tasdiqlash.

### 3.2. Savolni olish va javob generatsiya qilish
* **FR-3:** O‘zbek tilidagi Data Analysis, Python, SQL, statistika va algoritmik savollarni qabul qilish.
* **FR-4:** Asosiy rejim — belgilangan matn; zaxira rejim — oldingi buferdagi savol (avvalgi generatsiya qilingan javobni qayta yuborishdan himoyalangan).
* **FR-5:** Har bir so‘rov bosqichi, davomiyligi va xatoliklar log faylga yoziladi.

### 3.3. `A` signali va `Ctrl+V` orqali natija berish
* **FR-6:** Tayyor javob buferga (`clipboard`) retry bilan yoziladi.
* **FR-7:** Bufer yozilgach `ready_key_delay_ms` pauza bilan `ready_key` (`"A"`) kiritiladi; `deselect_before_ready_key=true` holatida belgilangan savol o‘chirilmaydi.
* **FR-8:** `Ctrl+V` bosilganda to‘liq tozalangan javob qo‘yiladi.
* **FR-9:** Ollama xatosi/timeout holatida foydalanuvchi buferi buzilmaydi (tiklanadi) va `A` yuborilmaydi.

### 3.4. Boshqaruv va diagnostika (CLI)
* **FR-10:** `python -m jupyter_ai_macro` quyidagi buyruqlarni taqdim etadi:
  * `start | stop | restart | status` — fon jarayonini PID fayl orqali boshqarish.
  * `run` — foreground rejimda ishga tushirish (debug uchun).
  * `logs [--lines N]` — oxirgi loglarni ko‘rish.
  * `doctor` — OS, display, Ollama, tanlangan model va paketlar holatini tekshirish.
  * `ask "<savol>"` — hotkey’siz to‘g‘ridan-to‘g‘ri terminalda sinov so‘rovi yuborish.
  * `init-config [--force]` — standart `config.json` yaratish.

---

## 4. Nofunktsional talablar

* **NFR-1 (Offline):** Model yuklab olingach, 100% internetsiz ishlaydi.
* **NFR-2 (Tezlik):** `keep_alive: "30m"` orqali model xotirada issiq saqlanadi; GPU’da 2–6 s, CPU’da 5–20 s oralig‘ida javob qaytaradi.
* **NFR-3 (Resurslar):** Uskunaga qarab `1.5b` (~1 GB), `3b` (~2 GB) yoki `7b` (~4.7 GB) profil tanlanadi.
* **NFR-4 (Maxfiylik):** Barcha so‘rovlar faqat `127.0.0.1` ga boradi; tashqi tarmoqqa ma’lumot chiqmaydi.
* **NFR-5 (Barqarorlik):** `busy lock`, clipboard retry/restore, PID fayl va terminal yopilganda ham yashovchi detached daemon.

---

## 5. Konfiguratsiya parametrlari (`~/.jupyter_ai_macro/config.json`)

```json
{
  "ollama_url": "http://127.0.0.1:11434/api/chat",
  "model": "qwen2.5:3b",
  "hotkey": "ctrl+alt+a",
  "ready_key": "A",
  "deselect_before_ready_key": true,
  "allow_clipboard_fallback": true,
  "strip_markdown_fences": true,
  "strip_think_tags": true,
  "temperature": 0.2,
  "keep_alive": "30m",
  "timeout_seconds": 120,
  "hotkey_release_delay_ms": 250,
  "copy_wait_ms": 150,
  "ready_key_delay_ms": 100,
  "log_file": "~/.jupyter_ai_macro/agent.log",
  "pid_file": "~/.jupyter_ai_macro/agent.pid",
  "system_prompt": "Siz o'zbek tilidagi savol va masalalarga aniq, to'g'ri va amaliy javob beruvchi yordamchisiz. Agar kod so'ralsa, faqat ishlaydigan toza Python/SQL kodini bering, ortiqcha kirish va yakuniy matnlarsiz."
}
```

---

## 6. Testlash va qabul qilish mezonlari (Acceptance Criteria)

1. **Bitta buyruq bilan o‘rnatish:** `install.ps1` / `install.sh` xatosiz yakunlanadi, `doctor` barcha tekshiruvlardan o‘tadi va daemon `running` holatda bo‘ladi.
2. **Offline test:** Tarmoq uzilganda ham `ask` va hotkey oqimi ishlashi tasdiqlanadi.
3. **O‘zbek tili va kod sifati:** [savollar_bazasi.json](file:///d:/mustaqil%20ish/data_analysis/savollar_bazasi/savollar_bazasi.json) dan kamida 10 ta savolda ma’noli va bajariladigan javob olinadi.
4. **`A` va `Ctrl+V` ssenariysi:** Triger bosilgach belgilangan matn o‘chib ketmasdan `A` chiqadi, `Ctrl+V` da tozalangan javob qo‘yiladi.
5. **Barqarorlik va parallel himoya:** Ketma-ket 5 ta so‘rov va parallel dublikat bosishlarda bufer aralashmaydi; xato bo‘lganda eski bufer tiklanadi.
6. **Avtomatlashtirilgan testlar:** `pytest` barcha unit va integratsion (mock Ollama + fake clipboard/keyboard) testlardan 100% o‘tadi.
