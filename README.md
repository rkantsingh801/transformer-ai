# AI Language Transformer (English · Hindi · Marathi)

A ready-to-use local neural language translation web application powered by a Python **Seq2Seq Transformer** (`facebook/nllb-200-distilled-600M` via PyTorch & Hugging Face `transformers`), FastAPI backend, and an HTML/CSS/JS frontend with language selection dropdowns.

## Features

- **Real Transformer Model**: Uses Meta's `NLLB-200-distilled-600M` neural machine translation Transformer with dynamic INT8 CPU quantization for fast inference and low memory usage.
- **Direct Multi-Language Translation**: Supports all translation directions between **English**, **Hindi (हिन्दी)**, and **Marathi (मराठी)**.
- **Clean HTML UI**: Source and target language `<select>` dropdowns, language swap button, sample phrases, character counter, copy-to-clipboard, and `Ctrl+Enter` shortcut.
- **One-Click Launch (`start.sh`)**: Starts the local server automatically and opens the web UI in your default browser.

## Quick Start

### Option 1: Double-Click `start.sh`
1. Double-click `start.sh` in your file manager (choose **Run** / **Run as a Program** if prompted by your Linux desktop environment).
2. The application starts in the background and opens `http://127.0.0.1:8000` in your browser.
3. To stop the background server later, run or double-click `stop.sh`.

> **Note for Ubuntu GNOME Files (Nautilus):** If double-clicking `.sh` opens it in a text editor instead of running it, right-click `start.sh` → **Run as a Program**, or enable *Preferences → Behavior → Executable Text Files → Ask what to do / Run them*.

### Option 2: Run from Terminal
```bash
./start.sh
```

## Project Structure

- `app.py` — FastAPI server, REST API (`/api/health`, `/api/languages`, `/api/translate`), and HTML frontend hosting.
- `translator.py` — `TransformerTranslator` engine, language registry, chunking, and INT8 CPU quantization.
- `static/index.html` — Single-page HTML/CSS/JS user interface with language dropdowns.
- `start.sh` — Auto-bootstraps `.venv` (if needed), launches the server, and opens the browser.
- `stop.sh` — Stops a background server launched by `start.sh`.
- `requirements.txt` — Python dependencies.
- `tests/test_translator.py` — Unit and API tests.

## Running Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```
