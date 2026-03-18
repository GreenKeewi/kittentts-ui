# KittenTTS UI — Design Spec
**Date:** 2026-03-18
**Status:** Approved

---

## Overview

KittenTTS UI is a lightweight, installable Python desktop application that wraps the [KittenTTS](https://github.com/KittenML/KittenTTS) text-to-speech library with a clean GUI and a headless CLI. It ships as a single pip-installable package that exposes two entry points: `kittentts-ui` (GUI) and `kittentts-cli` (headless).

---

## Goals

- One `pip install .` gives the user a working GUI and CLI
- Zero Electron/web dependencies — pure Python + CustomTkinter
- CPU-only, no GPU required
- App launches in under 2 seconds
- Background threads prevent UI freeze during model load and generation

---

## File Structure

```
kittentts-ui/
├── kittentts_ui/
│   ├── __init__.py
│   ├── core.py        # TTS logic, model map, generate(), save_wav()
│   ├── app.py         # CustomTkinter GUI
│   └── cli.py         # argparse headless runner
├── pyproject.toml     # package config + entry points
├── requirements.txt
└── README.md
```

---

## Package & Entry Points (`pyproject.toml`)

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "kittentts-ui"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = [
    "kittentts @ https://github.com/KittenML/KittenTTS/releases/download/0.8.1/kittentts-0.8.1-py3-none-any.whl",
    "customtkinter",
    "soundfile",
    "sounddevice",
    "numpy",
    "huggingface_hub",
]

[project.scripts]
kittentts-ui  = "kittentts_ui.app:main"
kittentts-cli = "kittentts_ui.cli:main"

[tool.setuptools.packages.find]
where = ["."]
include = ["kittentts_ui*"]
```

---

## core.py

Owns all TTS state shared between GUI and CLI.

**Model map:**
```python
MODELS = {
    "kitten-tts-mini":      ("KittenML/kitten-tts-mini-0.8",     "80M", "80MB"),
    "kitten-tts-micro":     ("KittenML/kitten-tts-micro-0.8",    "40M", "41MB"),
    "kitten-tts-nano":      ("KittenML/kitten-tts-nano-0.8-fp32","15M", "56MB"),
    "kitten-tts-nano-int8": ("KittenML/kitten-tts-nano-0.8-int8","15M", "25MB"),
}
VOICES = ["Bella", "Jasper", "Luna", "Bruno", "Rosie", "Hugo", "Kiki", "Leo"]
# Voices are global (same 8 for all models)
```

**Public API:**

```python
def is_downloaded(model_key: str) -> bool:
    """Check if model is cached locally. Implementation: use huggingface_hub.scan_cache_dir()
    to list cached repos; return True if the HF repo id (e.g. 'KittenML/kitten-tts-mini-0.8')
    appears in the cache with at least one complete snapshot (i.e. snapshot dir exists and
    is non-empty). This avoids per-file probing and is robust to partial downloads."""

def download_model(model_key: str, on_status: Callable[[str], None]) -> None:
    """Blocking call — must be called from a background thread.
    Calls on_status("Downloading…") immediately, then instantiates KittenTTS(hf_id)
    which triggers HF hub download. No intermediate progress callbacks are wired —
    the spinner on the Download button is the only feedback during download.
    Calls on_status("Done") on success. Raises on network/auth error."""

def generate(model_key: str, text: str, voice: str) -> tuple[np.ndarray, float]:
    """Load (or reuse cached) KittenTTS instance for model_key, call .generate(text, voice=voice).
    Returns (audio_ndarray_float32, elapsed_ms) where elapsed_ms is a float in milliseconds,
    measured from just before KittenTTS.generate() is called to just after it returns.
    Cache is keyed by model_key; switching model_key releases old instance.
    Protected by threading.Lock — concurrent calls block, not race.
    Raises ValueError if model_key is not in MODELS.
    Raises RuntimeError with message if model not yet downloaded (is_downloaded() is False) —
    caller (GUI or CLI) is responsible for checking/downloading first."""

def save_wav(audio: np.ndarray, path: str) -> None:
    """Write audio array to path using soundfile.write(path, audio, 24000)."""
```

**Caching & thread safety:**
- Module-level `_cache = {"key": None, "instance": None}` and `_lock = threading.Lock()`
- `generate()` acquires `_lock` for the full load+inference duration; a second call blocks until the first completes
- Switching model key sets `_cache["instance"] = None` before loading new one
- Cache invalidation (when user clicks "Use") must acquire `_lock` to avoid racing with an in-flight `generate()`. In practice the GUI disables the "Use" button during generation (see state machine below), providing a second layer of protection.

---

## app.py — GUI

**Framework:** CustomTkinter, dark mode
**Root window:** 800×560, title "KittenTTS UI", non-resizable

**Layout:** `CTkTabview` with two tabs.

### Tab 1 — Generate

```
┌──────────────────────────────────────────────┐
│  Voice: [Bella ▼]      Active: nano-int8 ✓   │
├──────────────────────────────────────────────┤
│                                              │
│   [ Multiline CTkTextbox — text input ]      │
│                                              │
├──────────────────────────────────────────────┤
│  [ Generate ▶ ]  [ ⏵ Play ]  [ ⏹ Stop ]    │
│  [ Save as WAV ]                             │
├──────────────────────────────────────────────┤
│  Status: Ready │ Model: nano-int8 │ 0ms      │
└──────────────────────────────────────────────┘
```

**Initial state at launch:**
- Active model defaults to `kitten-tts-nano-int8` regardless of download state
- If default model is not downloaded, Generate button is disabled with tooltip/status "Download a model first"
- Generate is enabled only when an active model is both selected and downloaded

**Active model guard:** Before calling `core.generate()`, the GUI checks `core.is_downloaded(active_model)`. If False, shows status bar error "Model not downloaded — go to Models tab" and does not start the thread.

- **Generate** runs `core.generate()` in a `threading.Thread`; during generation the button is disabled and status bar cycles a braille spinner (`⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏`) via `after()` polling
- **Play** calls `sounddevice.play(audio, 24000)`; **Stop** calls `sounddevice.stop()`
- After `sounddevice.play()`, `_playback_cancelled` is set to `False`, then a daemon thread calls `sounddevice.wait()` then `root.after(0, on_playback_done)`. The `on_playback_done` callback checks `_playback_cancelled`; if True, it is a no-op. `_playback_cancelled` is set to `True` by Stop and by Generate-while-playing before the new generation starts.
- When Generate starts (including Generate-while-playing), the existing `_audio` buffer is cleared to `None` immediately, making Save unavailable (disabled) for the duration of the new generation. New audio replaces it on completion.
- **Save as WAV** opens `filedialog.asksaveasfilename`; if user cancels dialog, no action taken. Then calls `core.save_wav()`
- Play/Stop/Save are disabled until a generation has completed
- Status bar shows: current status text | active model name | last generation time in ms
- "Use" button in Models tab is disabled during generation (Generate thread running)

### Tab 2 — Models

A `CTkScrollableFrame` containing one row per model:

```
┌───────────────────┬────────┬──────┬──────────────────────┐
│ Model             │ Params │ Size │ Action               │
├───────────────────┼────────┼──────┼──────────────────────┤
│ kitten-tts-mini   │ 80M    │ 80MB │ [ Download ]         │
│ kitten-tts-micro  │ 40M    │ 41MB │ ✓ [ Use ]            │
│ kitten-tts-nano   │ 15M    │ 56MB │ [ Download ]         │
│ kitten-tts-nano-int8│ 15M  │ 25MB │ ✓ Active             │
└───────────────────┴────────┴──────┴──────────────────────┘
```

- On startup, `core.is_downloaded()` is checked for each model to set initial badge state
- **Download**: launches background thread; button changes to "Downloading… ⠋" spinner; on completion shows green `✓` and enables "Use" button
- **Use**: sets that model as the active model; updates status bar; resets cached TTS instance in core
- **Active** label shown (no button) for the currently selected model

---

## cli.py — Headless CLI

Entry point: `kittentts-cli`

```
usage: kittentts-cli [-h] [--model MODEL] [--voice VOICE]
                     [--text TEXT] [--output OUTPUT]
```

| Flag | Required | Default | Notes |
|------|----------|---------|-------|
| `--model` | no | `kitten-tts-nano-int8` | short model key |
| `--voice` | no | `Bella` | one of 8 voices |
| `--text` | no | — | inline string; if omitted, reads stdin |
| `--output` | no | `output.wav` | path to write WAV |

**stdin behaviour:** If `--text` is not provided and stdin is a TTY (interactive terminal), print to stderr: `"Error: provide --text or pipe text via stdin"` and exit 1. If stdin is a pipe/redirect, read all of it as the text. `--text ""` (empty string) is treated as provided but empty — no error, but KittenTTS may raise; any exception is caught, printed to stderr, exit 1. Zero-byte stdin pipe also passes through to KittenTTS unchanged.

**stdout format:**
```
[KittenTTS] Loading model: kitten-tts-nano-int8 ...
[KittenTTS] Generating audio (12 words, voice: Jasper) ...
[KittenTTS] Done in 843ms → hello.wav
```

**Model not downloaded (CLI):** Before calling `core.generate()`, cli.py calls `core.is_downloaded(model_key)`. If False, it prints to stderr: `"Error: model 'kitten-tts-nano-int8' is not downloaded. Run 'kittentts-ui' and download it from the Models tab, or wait — auto-downloading now..."` then calls `core.download_model(model_key, on_status=lambda s: print(f"[KittenTTS] {s}"))` to download before generating. This is the only case where the CLI auto-downloads.

Errors go to stderr; exit code 1 on any failure.
No Tkinter or CustomTkinter is imported in cli.py.

## requirements.txt

Mirrors `pyproject.toml` dependencies for users who prefer pip install -r:
```
customtkinter
soundfile
sounddevice
numpy
huggingface_hub
kittentts @ https://github.com/KittenML/KittenTTS/releases/download/0.8.1/kittentts-0.8.1-py3-none-any.whl
```

---

## Threading Model

- All `core.generate()` and `core.download_model()` calls happen in `threading.Thread(daemon=True)`
- GUI updates from threads use `root.after(0, callback)` — never direct widget mutation from non-main threads
- Spinner animation driven by `root.after(80, spin)` polling loop; a module-level `threading.Event` (`_stop_spinner`) is created fresh at the start of each generation/download operation, set by the thread completion callback, and checked by `spin()` before re-scheduling — no leak. `_stop_spinner` is reset (cleared) at the start of each new operation.

**Play/Stop state machine:**
| State | Play | Stop | Generate | Save |
|-------|------|------|----------|------|
| No audio yet | disabled | disabled | enabled | disabled |
| Generating | disabled | disabled | disabled (spinner) | disabled |
| Audio ready, not playing | enabled | disabled | enabled | enabled |
| Playing | disabled | enabled | enabled | enabled |
| Playback ends (sounddevice callback) | enabled | disabled | enabled | enabled |

If Generate is clicked while audio is playing, `sounddevice.stop()` is called first, then generation starts.

**Playback completion detection:** After `sounddevice.play()`, a daemon thread runs `sounddevice.wait()` (blocks until playback finishes), then calls `root.after(0, on_playback_done)` to transition the state machine back to "Audio ready, not playing".

## `__init__.py`

Empty. The package is not intended to expose a public Python API.

---

## Error Handling

- If `core.generate()` raises, status bar shows `"Error: <message>"` in red
- If download fails, the Download button is re-enabled with label "Retry"
- CLI: errors print to stderr and exit with code 1

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `customtkinter` | Modern dark-theme GUI |
| `kittentts` | TTS engine (installed from GitHub wheel) |
| `soundfile` | WAV export at 24000 Hz |
| `sounddevice` | Audio playback |

---

## Out of Scope

- GPU acceleration
- Real-time streaming TTS
- Multiple simultaneous playback sessions
- Audio format other than WAV
- Custom voice training
