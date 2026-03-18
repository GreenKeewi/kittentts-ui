# KittenTTS UI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and ship a pip-installable Python package (`kittentts-ui`) that wraps KittenTTS with a CustomTkinter dark-theme GUI (`kittentts-ui`) and a headless CLI (`kittentts-cli`).

**Architecture:** Three-file Python package: `core.py` owns all TTS state (model map, KittenTTS instance cache, thread lock), `app.py` is the CustomTkinter GUI calling core from background threads, `cli.py` is a pure-argparse headless runner. Both GUI and CLI import only from `core.py` — no cross-imports.

**Tech Stack:** Python 3.12, customtkinter, kittentts (GitHub wheel), soundfile, sounddevice, huggingface_hub, numpy, setuptools, pytest + pytest-mock for tests.

---

## File Map

| File | Role |
|------|------|
| `pyproject.toml` | Package metadata, deps, entry points |
| `requirements.txt` | Mirror of deps for pip install -r |
| `kittentts_ui/__init__.py` | Empty — marks package |
| `kittentts_ui/core.py` | MODELS, VOICES, is_downloaded, download_model, generate, save_wav |
| `kittentts_ui/app.py` | CustomTkinter GUI, main() entry point |
| `kittentts_ui/cli.py` | argparse CLI, main() entry point |
| `tests/test_core.py` | Unit tests for all core.py functions |
| `README.md` | Install + usage instructions |

---

## Task 1: Project scaffold

**Files:**
- Create: `pyproject.toml`
- Create: `requirements.txt`
- Create: `kittentts_ui/__init__.py`
- Create: `tests/__init__.py`
- Create: `tests/test_core.py` (empty stub)

- [ ] **Step 1: Create pyproject.toml**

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

- [ ] **Step 2: Create requirements.txt**

```
customtkinter
soundfile
sounddevice
numpy
huggingface_hub
kittentts @ https://github.com/KittenML/KittenTTS/releases/download/0.8.1/kittentts-0.8.1-py3-none-any.whl
```

- [ ] **Step 3: Create empty package files**

`kittentts_ui/__init__.py` — empty file (just create it).

`tests/__init__.py` — empty file.

`tests/test_core.py` — stub:
```python
# Tests for kittentts_ui.core
```

- [ ] **Step 4: Add dev extras to pyproject.toml then install**

Add to `pyproject.toml` before `[project.scripts]`:
```toml
[project.optional-dependencies]
dev = ["pytest", "pytest-mock"]
```

Then install:
```bash
pip install -e ".[dev]"
```

Verify entry points exist:
```bash
kittentts-ui --help 2>&1 | head -3  # will fail until app.py exists — that's fine
which kittentts-cli
```

Expected: `kittentts-cli` is on PATH (even if it errors out — entry point is registered).

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml requirements.txt kittentts_ui/__init__.py tests/
git commit -m "feat: project scaffold — pyproject.toml, entry points, test stub"
```

---

## Task 2: core.py — constants and is_downloaded()

**Files:**
- Create: `kittentts_ui/core.py`
- Modify: `tests/test_core.py`

- [ ] **Step 1: Write failing tests for MODELS, VOICES, and is_downloaded()**

Replace contents of `tests/test_core.py`:

```python
import pytest
from unittest.mock import patch, MagicMock


def test_models_keys():
    from kittentts_ui.core import MODELS
    assert set(MODELS.keys()) == {
        "kitten-tts-mini",
        "kitten-tts-micro",
        "kitten-tts-nano",
        "kitten-tts-nano-int8",
    }


def test_models_values_are_triples():
    from kittentts_ui.core import MODELS
    for key, val in MODELS.items():
        assert len(val) == 3, f"{key} should be (hf_id, params, size)"
        hf_id, params, size = val
        assert hf_id.startswith("KittenML/")
        assert params.endswith("M")
        assert size.endswith("MB")


def test_voices_list():
    from kittentts_ui.core import VOICES
    assert len(VOICES) == 8
    assert "Bella" in VOICES
    assert "Jasper" in VOICES


def test_is_downloaded_true_when_snapshot_exists(tmp_path):
    from kittentts_ui import core

    # Build a fake CacheInfo object that scan_cache_dir returns
    fake_repo = MagicMock()
    fake_repo.repo_id = "KittenML/kitten-tts-nano-0.8-int8"
    fake_snapshot = MagicMock()
    fake_repo.snapshots = [fake_snapshot]  # non-empty
    fake_cache_info = MagicMock()
    fake_cache_info.repos = [fake_repo]

    with patch("huggingface_hub.scan_cache_dir", return_value=fake_cache_info):
        result = core.is_downloaded("kitten-tts-nano-int8")

    assert result is True


def test_is_downloaded_false_when_not_in_cache():
    from kittentts_ui import core

    fake_cache_info = MagicMock()
    fake_cache_info.repos = []  # empty cache

    with patch("huggingface_hub.scan_cache_dir", return_value=fake_cache_info):
        result = core.is_downloaded("kitten-tts-nano-int8")

    assert result is False


def test_is_downloaded_false_when_no_snapshots():
    from kittentts_ui import core

    fake_repo = MagicMock()
    fake_repo.repo_id = "KittenML/kitten-tts-nano-0.8-int8"
    fake_repo.snapshots = []  # partial download — no complete snapshot
    fake_cache_info = MagicMock()
    fake_cache_info.repos = [fake_repo]

    with patch("huggingface_hub.scan_cache_dir", return_value=fake_cache_info):
        result = core.is_downloaded("kitten-tts-nano-int8")

    assert result is False


def test_is_downloaded_raises_on_invalid_key():
    from kittentts_ui import core
    with pytest.raises(ValueError, match="Unknown model key"):
        core.is_downloaded("not-a-real-model")
```

- [ ] **Step 2: Run tests — expect failures**

```bash
pytest tests/test_core.py -v 2>&1 | tail -20
```

Expected: `ModuleNotFoundError` or `ImportError` — core.py doesn't exist yet.

- [ ] **Step 3: Create kittentts_ui/core.py with MODELS, VOICES, is_downloaded()**

```python
from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

import huggingface_hub
import numpy as np

MODELS: dict[str, tuple[str, str, str]] = {
    "kitten-tts-mini":      ("KittenML/kitten-tts-mini-0.8",      "80M", "80MB"),
    "kitten-tts-micro":     ("KittenML/kitten-tts-micro-0.8",     "40M", "41MB"),
    "kitten-tts-nano":      ("KittenML/kitten-tts-nano-0.8-fp32", "15M", "56MB"),
    "kitten-tts-nano-int8": ("KittenML/kitten-tts-nano-0.8-int8", "15M", "25MB"),
}

VOICES: list[str] = ["Bella", "Jasper", "Luna", "Bruno", "Rosie", "Hugo", "Kiki", "Leo"]

_cache: dict[str, Any] = {"key": None, "instance": None}
_lock = threading.Lock()


def _hf_id(model_key: str) -> str:
    if model_key not in MODELS:
        raise ValueError(f"Unknown model key: {model_key!r}. Valid keys: {list(MODELS)}")
    return MODELS[model_key][0]


def is_downloaded(model_key: str) -> bool:
    """Return True if the model has at least one complete HF hub snapshot cached."""
    hf_id = _hf_id(model_key)  # raises ValueError on bad key
    cache_info = huggingface_hub.scan_cache_dir()
    for repo in cache_info.repos:
        if repo.repo_id == hf_id and len(repo.snapshots) > 0:
            return True
    return False
```

- [ ] **Step 4: Run tests — expect passing**

```bash
pytest tests/test_core.py -v -k "not download and not generate and not save" 2>&1 | tail -20
```

Expected: All 6 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add kittentts_ui/core.py tests/test_core.py
git commit -m "feat: core.py MODELS, VOICES, is_downloaded() with tests"
```

---

## Task 3: core.py — download_model()

**Files:**
- Modify: `kittentts_ui/core.py`
- Modify: `tests/test_core.py`

- [ ] **Step 1: Add failing tests for download_model()**

Append to `tests/test_core.py`:

```python
def test_download_model_calls_on_status_and_instantiates(mocker):
    from kittentts_ui import core

    statuses = []
    mock_kittentts = mocker.patch("kittentts_ui.core.KittenTTS")

    core.download_model("kitten-tts-nano-int8", on_status=statuses.append)

    assert statuses[0] == "Downloading…"
    assert statuses[-1] == "Done"
    mock_kittentts.assert_called_once_with("KittenML/kitten-tts-nano-0.8-int8")


def test_download_model_raises_on_bad_key():
    from kittentts_ui import core
    with pytest.raises(ValueError, match="Unknown model key"):
        core.download_model("bad-key", on_status=lambda s: None)


def test_download_model_reraises_on_kittentts_failure(mocker):
    from kittentts_ui import core
    mocker.patch("kittentts_ui.core.KittenTTS", side_effect=RuntimeError("network error"))
    with pytest.raises(RuntimeError, match="network error"):
        core.download_model("kitten-tts-nano-int8", on_status=lambda s: None)
```

- [ ] **Step 2: Run — expect failures**

```bash
pytest tests/test_core.py -v -k "download" 2>&1 | tail -15
```

Expected: FAIL — `download_model` not defined yet.

- [ ] **Step 3: Add download_model() to core.py**

Add after the `is_downloaded` function:

```python
def download_model(model_key: str, on_status: Callable[[str], None]) -> None:
    """Blocking — call from a background thread. Triggers HF hub download."""
    hf_id = _hf_id(model_key)
    on_status("Downloading…")
    KittenTTS(hf_id)  # triggers HF hub cache download; raises on failure
    on_status("Done")
```

Also add the import at the top of core.py (inside the function body to avoid import at module load):

Actually, add this near the top of core.py, after the other imports:
```python
from kittentts import KittenTTS
```

- [ ] **Step 4: Run — expect passing**

```bash
pytest tests/test_core.py -v -k "download" 2>&1 | tail -15
```

Expected: 3 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add kittentts_ui/core.py tests/test_core.py
git commit -m "feat: core.py download_model() with tests"
```

---

## Task 4: core.py — generate() and save_wav()

**Files:**
- Modify: `kittentts_ui/core.py`
- Modify: `tests/test_core.py`

- [ ] **Step 1: Add failing tests for generate() and save_wav()**

Append to `tests/test_core.py`:

```python
import numpy as np


def test_generate_returns_audio_and_ms(mocker):
    from kittentts_ui import core

    fake_audio = np.zeros(24000, dtype=np.float32)
    mock_instance = MagicMock()
    mock_instance.generate.return_value = fake_audio
    mocker.patch("kittentts_ui.core.KittenTTS", return_value=mock_instance)
    mocker.patch("kittentts_ui.core.is_downloaded", return_value=True)

    audio, elapsed_ms = core.generate("kitten-tts-nano-int8", "hello world", "Bella")

    assert isinstance(audio, np.ndarray)
    assert isinstance(elapsed_ms, float)
    assert elapsed_ms >= 0
    mock_instance.generate.assert_called_once_with("hello world", voice="Bella")


def test_generate_caches_instance(mocker):
    from kittentts_ui import core

    # Reset cache between tests
    core._cache["key"] = None
    core._cache["instance"] = None

    fake_audio = np.zeros(100, dtype=np.float32)
    mock_instance = MagicMock()
    mock_instance.generate.return_value = fake_audio
    mock_cls = mocker.patch("kittentts_ui.core.KittenTTS", return_value=mock_instance)
    mocker.patch("kittentts_ui.core.is_downloaded", return_value=True)

    core.generate("kitten-tts-nano-int8", "hello", "Bella")
    core.generate("kitten-tts-nano-int8", "world", "Jasper")

    # KittenTTS constructor called only once — second call reuses cache
    assert mock_cls.call_count == 1


def test_generate_raises_on_invalid_key():
    from kittentts_ui import core
    with pytest.raises(ValueError, match="Unknown model key"):
        core.generate("bad-key", "text", "Bella")


def test_generate_raises_if_not_downloaded(mocker):
    from kittentts_ui import core
    mocker.patch("kittentts_ui.core.is_downloaded", return_value=False)
    with pytest.raises(RuntimeError, match="not downloaded"):
        core.generate("kitten-tts-nano-int8", "text", "Bella")


def test_save_wav_calls_soundfile(mocker, tmp_path):
    from kittentts_ui import core

    mock_write = mocker.patch("soundfile.write")
    audio = np.zeros(100, dtype=np.float32)
    out = str(tmp_path / "out.wav")

    core.save_wav(audio, out)

    mock_write.assert_called_once_with(out, audio, 24000)
```

- [ ] **Step 2: Run — expect failures**

```bash
pytest tests/test_core.py -v -k "generate or save" 2>&1 | tail -15
```

Expected: FAIL — `generate` and `save_wav` not defined.

- [ ] **Step 3: Add generate() and save_wav() to core.py**

Add after `download_model`:

```python
def generate(model_key: str, text: str, voice: str) -> tuple[np.ndarray, float]:
    """Generate TTS audio. Returns (float32 ndarray, elapsed_ms).
    Raises ValueError for bad model_key; RuntimeError if model not downloaded."""
    _hf_id(model_key)  # validate key first (raises ValueError)
    if not is_downloaded(model_key):
        raise RuntimeError(f"Model '{model_key}' is not downloaded.")

    import time

    with _lock:
        if _cache["key"] != model_key:
            _cache["instance"] = None
            _cache["key"] = model_key

        if _cache["instance"] is None:
            hf_id = MODELS[model_key][0]
            _cache["instance"] = KittenTTS(hf_id)

        t0 = time.perf_counter()
        audio: np.ndarray = _cache["instance"].generate(text, voice=voice)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return audio, elapsed_ms


def save_wav(audio: np.ndarray, path: str) -> None:
    """Write audio array to WAV file at 24000 Hz."""
    import soundfile as sf
    sf.write(path, audio, 24000)
```

- [ ] **Step 4: Run all core tests — expect all passing**

```bash
pytest tests/test_core.py -v 2>&1 | tail -25
```

Expected: All tests PASS. If any test around caching fails due to module-level state leaking between tests, add a `_cache` reset fixture:

```python
@pytest.fixture(autouse=True)
def reset_core_cache():
    from kittentts_ui import core
    core._cache["key"] = None
    core._cache["instance"] = None
    yield
    core._cache["key"] = None
    core._cache["instance"] = None
```

Add this fixture near the top of `tests/test_core.py` (before any test functions):

```python
@pytest.fixture(autouse=True)
def reset_core_cache():
    from kittentts_ui import core
    core._cache["key"] = None
    core._cache["instance"] = None
    yield
    core._cache["key"] = None
    core._cache["instance"] = None
```

- [ ] **Step 5: Commit**

```bash
git add kittentts_ui/core.py tests/test_core.py
git commit -m "feat: core.py generate() and save_wav() with tests"
```

---

## Task 5: app.py — window skeleton and status bar

**Files:**
- Create: `kittentts_ui/app.py`

There are no unit tests for the GUI. Each step has a manual smoke test instead.

- [ ] **Step 1: Create app.py skeleton**

```python
"""KittenTTS UI — CustomTkinter desktop GUI."""
from __future__ import annotations

import threading
import tkinter.filedialog as filedialog

import customtkinter as ctk
import numpy as np
import sounddevice as sd

from kittentts_ui import core

# ── Appearance ──────────────────────────────────────────────────────────────
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

BRAILLE = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


class App(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        self.title("KittenTTS UI")
        self.geometry("800x560")
        self.resizable(False, False)

        # ── App state ────────────────────────────────────────────────────────
        self._model_rows: dict[str, dict] = {}  # must init before _build_* calls
        self._active_model: str = "kitten-tts-nano-int8"
        self._audio: np.ndarray | None = None
        self._last_gen_ms: float = 0.0
        self._generating: bool = False
        self._playback_cancelled: bool = False
        self._stop_spinner = threading.Event()

        # ── Layout ───────────────────────────────────────────────────────────
        self._tabs = ctk.CTkTabview(self, width=780, height=490)
        self._tabs.pack(padx=10, pady=(10, 0), fill="both", expand=True)
        self._tabs.add("Generate")
        self._tabs.add("Models")

        self._build_status_bar()
        self._build_generate_tab()
        self._build_models_tab()

        self._refresh_status()

    # ── Status bar ───────────────────────────────────────────────────────────

    def _build_status_bar(self) -> None:
        bar = ctk.CTkFrame(self, height=28, corner_radius=0)
        bar.pack(side="bottom", fill="x")

        self._status_text = ctk.CTkLabel(bar, text="Ready", anchor="w", width=300)
        self._status_text.pack(side="left", padx=10)

        self._status_model = ctk.CTkLabel(bar, text="", anchor="center")
        self._status_model.pack(side="left", expand=True)

        self._status_ms = ctk.CTkLabel(bar, text="0ms", anchor="e", width=100)
        self._status_ms.pack(side="right", padx=10)

    def _refresh_status(self, text: str = "Ready") -> None:
        model_label = self._active_model
        ms_label = f"{int(self._last_gen_ms)}ms" if self._last_gen_ms else "0ms"
        self._status_text.configure(text=text)
        self._status_model.configure(text=f"Model: {model_label}")
        self._status_ms.configure(text=ms_label)

    def _build_generate_tab(self) -> None:
        pass  # implemented in Task 6

    def _build_models_tab(self) -> None:
        pass  # implemented in Task 7


def main() -> None:
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Smoke test — launch the window**

```bash
python -c "from kittentts_ui.app import main; main()"
```

Expected: A dark 800×560 window opens with "KittenTTS UI" title and a status bar at the bottom showing "Ready | Model: kitten-tts-nano-int8 | 0ms". Two empty tabs: Generate, Models. Close the window — no errors.

- [ ] **Step 3: Commit**

```bash
git add kittentts_ui/app.py
git commit -m "feat: app.py skeleton — window, CTkTabview, status bar"
```

---

## Task 6: app.py — Models tab

**Files:**
- Modify: `kittentts_ui/app.py`

- [ ] **Step 1: Implement _build_models_tab()**

Replace the `_build_models_tab` stub with:

```python
def _build_models_tab(self) -> None:
    tab = self._tabs.tab("Models")

    # Header row
    header = ctk.CTkFrame(tab, fg_color="transparent")
    header.pack(fill="x", padx=10, pady=(10, 4))
    for col, width in [("Model", 200), ("Params", 80), ("Size", 80), ("Status", 260)]:
        ctk.CTkLabel(header, text=col, width=width, anchor="w",
                     font=ctk.CTkFont(weight="bold")).pack(side="left", padx=4)

    scroll = ctk.CTkScrollableFrame(tab)
    scroll.pack(fill="both", expand=True, padx=10, pady=4)

    self._model_rows: dict[str, dict] = {}

    for key, (hf_id, params, size) in core.MODELS.items():
        row_frame = ctk.CTkFrame(scroll, fg_color="transparent")
        row_frame.pack(fill="x", pady=2)

        ctk.CTkLabel(row_frame, text=key, width=200, anchor="w").pack(side="left", padx=4)
        ctk.CTkLabel(row_frame, text=params, width=80, anchor="w").pack(side="left", padx=4)
        ctk.CTkLabel(row_frame, text=size, width=80, anchor="w").pack(side="left", padx=4)

        action_frame = ctk.CTkFrame(row_frame, fg_color="transparent", width=260)
        action_frame.pack(side="left", padx=4)

        badge = ctk.CTkLabel(action_frame, text="", width=30)
        badge.pack(side="left")

        btn = ctk.CTkButton(action_frame, text="Download", width=100,
                            command=lambda k=key: self._on_download(k))
        btn.pack(side="left", padx=4)

        use_btn = ctk.CTkButton(action_frame, text="Use", width=60,
                                command=lambda k=key: self._on_use(k))

        self._model_rows[key] = {
            "badge": badge,
            "btn": btn,
            "use_btn": use_btn,
            "action_frame": action_frame,
        }

    # Set initial state
    for key in core.MODELS:
        self._update_model_row(key, core.is_downloaded(key))

    # Mark active model
    self._mark_active_model(self._active_model)

def _update_model_row(self, model_key: str, downloaded: bool) -> None:
    row = self._model_rows[model_key]
    if model_key == self._active_model:
        row["badge"].configure(text="✓", text_color="green")
        row["btn"].pack_forget()
        row["use_btn"].pack_forget()
        active_lbl = row.get("active_lbl")
        if not active_lbl:
            row["active_lbl"] = ctk.CTkLabel(row["action_frame"], text="Active",
                                              text_color="green", width=80)
        row["active_lbl"].pack(side="left", padx=4)
    elif downloaded:
        row["badge"].configure(text="✓", text_color="green")
        row["btn"].pack_forget()
        if row.get("active_lbl"):
            row["active_lbl"].pack_forget()
        row["use_btn"].pack(side="left", padx=4)
    else:
        row["badge"].configure(text="")
        if row.get("active_lbl"):
            row["active_lbl"].pack_forget()
        row["use_btn"].pack_forget()
        row["btn"].configure(text="Download", state="normal")
        row["btn"].pack(side="left", padx=4)

def _mark_active_model(self, model_key: str) -> None:
    self._active_model = model_key
    for key in core.MODELS:
        self._update_model_row(key, core.is_downloaded(key))
    self._refresh_status()
    self._refresh_generate_buttons()

def _on_download(self, model_key: str) -> None:
    row = self._model_rows[model_key]
    row["btn"].configure(state="disabled", text="Downloading…")

    stop_ev = threading.Event()
    self._animate_button(row["btn"], "Downloading", stop_ev)

    def _worker():
        try:
            core.download_model(model_key, on_status=lambda s: None)
            stop_ev.set()
            self.after(0, lambda: self._on_download_done(model_key))
        except Exception as exc:
            stop_ev.set()
            self.after(0, lambda: self._on_download_failed(model_key, exc))

    threading.Thread(target=_worker, daemon=True).start()

def _animate_button(self, btn: ctk.CTkButton, base: str, stop_ev: threading.Event) -> None:
    frames = iter(BRAILLE * 100)

    def _spin():
        if stop_ev.is_set():
            return
        ch = next(frames, "⠿")
        btn.configure(text=f"{base} {ch}")
        self.after(80, _spin)

    _spin()

def _on_download_done(self, model_key: str) -> None:
    self._update_model_row(model_key, True)
    self._refresh_generate_buttons()

def _on_download_failed(self, model_key: str, exc: Exception) -> None:
    row = self._model_rows[model_key]
    row["btn"].configure(text="Retry", state="normal")

def _on_use(self, model_key: str) -> None:
    with core._lock:
        core._cache["key"] = None
        core._cache["instance"] = None
    self._mark_active_model(model_key)

def _refresh_generate_buttons(self) -> None:
    pass  # will be implemented in Task 7
```

- [ ] **Step 2: Smoke test — Models tab renders**

```bash
python -c "from kittentts_ui.app import main; main()"
```

Expected:
- Switch to Models tab — see 4 rows with model name, params, size columns
- Already-downloaded models show green ✓ and a "Use" button
- Non-downloaded models show a "Download" button
- The active model (kitten-tts-nano-int8) row shows "✓ Active"
- Close window — no errors

- [ ] **Step 3: Commit**

```bash
git add kittentts_ui/app.py
git commit -m "feat: app.py Models tab — download, use, badge logic"
```

---

## Task 7: app.py — Generate tab (input widgets + Generate button + threading)

**Files:**
- Modify: `kittentts_ui/app.py`

- [ ] **Step 1: Implement _build_generate_tab()**

Replace the `_build_generate_tab` stub with:

```python
def _build_generate_tab(self) -> None:
    tab = self._tabs.tab("Generate")

    # Top bar: voice + active model label
    top = ctk.CTkFrame(tab, fg_color="transparent")
    top.pack(fill="x", padx=10, pady=(10, 4))

    ctk.CTkLabel(top, text="Voice:").pack(side="left", padx=(0, 6))
    self._voice_var = ctk.StringVar(value="Bella")
    self._voice_combo = ctk.CTkComboBox(top, values=core.VOICES,
                                         variable=self._voice_var, width=140,
                                         state="readonly")
    self._voice_combo.pack(side="left")

    self._active_model_label = ctk.CTkLabel(top, text="", anchor="e")
    self._active_model_label.pack(side="right", padx=10)

    # Text input
    self._text_box = ctk.CTkTextbox(tab, height=220, wrap="word",
                                     font=ctk.CTkFont(size=14))
    self._text_box.pack(fill="x", padx=10, pady=6)

    # Button row
    btn_row = ctk.CTkFrame(tab, fg_color="transparent")
    btn_row.pack(fill="x", padx=10, pady=4)

    self._gen_btn = ctk.CTkButton(btn_row, text="Generate ▶", width=130,
                                   command=self._on_generate)
    self._gen_btn.pack(side="left", padx=(0, 8))

    self._play_btn = ctk.CTkButton(btn_row, text="⏵ Play", width=90,
                                    command=self._on_play, state="disabled")
    self._play_btn.pack(side="left", padx=4)

    self._stop_btn = ctk.CTkButton(btn_row, text="⏹ Stop", width=90,
                                    command=self._on_stop, state="disabled")
    self._stop_btn.pack(side="left", padx=4)

    self._save_btn = ctk.CTkButton(btn_row, text="Save as WAV", width=120,
                                    command=self._on_save, state="disabled")
    self._save_btn.pack(side="left", padx=4)

    self._refresh_generate_buttons()
    self._update_active_model_label()
```

- [ ] **Step 2: Add helper methods for Generate tab state**

Add these methods to the `App` class:

```python
def _update_active_model_label(self) -> None:
    downloaded = core.is_downloaded(self._active_model)
    badge = " ✓" if downloaded else " ✗"
    self._active_model_label.configure(text=f"Active: {self._active_model}{badge}")

def _refresh_generate_buttons(self) -> None:
    downloaded = core.is_downloaded(self._active_model)
    if self._generating:
        self._gen_btn.configure(state="disabled")
        # Use buttons disabled in Models tab during generation
        for row in self._model_rows.values():
            row["use_btn"].configure(state="disabled")
    else:
        self._gen_btn.configure(state="normal" if downloaded else "disabled")
        for row in self._model_rows.values():
            row["use_btn"].configure(state="normal")
    self._update_active_model_label()

def _on_generate(self) -> None:
    text = self._text_box.get("1.0", "end").strip()
    if not text:
        self._refresh_status("Error: text is empty")
        return

    if not core.is_downloaded(self._active_model):
        self._refresh_status("Model not downloaded — go to Models tab")
        return

    # Stop any current playback
    self._playback_cancelled = True
    sd.stop()

    # Clear audio buffer immediately
    self._audio = None
    self._generating = True
    self._stop_spinner.clear()
    self._refresh_generate_buttons()
    self._set_playback_buttons(playing=False, has_audio=False)

    model = self._active_model
    voice = self._voice_var.get()
    self._animate_status_spinner()

    def _worker():
        try:
            audio, elapsed_ms = core.generate(model, text, voice)
            self.after(0, lambda: self._on_generate_done(audio, elapsed_ms))
        except Exception as exc:
            self.after(0, lambda: self._on_generate_error(str(exc)))

    threading.Thread(target=_worker, daemon=True).start()

def _animate_status_spinner(self) -> None:
    frames = iter(BRAILLE * 1000)

    def _spin():
        if self._stop_spinner.is_set():
            return
        ch = next(frames, "⠿")
        self._status_text.configure(text=f"Generating… {ch}")
        self.after(80, _spin)

    _spin()

def _on_generate_done(self, audio: np.ndarray, elapsed_ms: float) -> None:
    self._stop_spinner.set()
    self._audio = audio
    self._last_gen_ms = elapsed_ms
    self._generating = False
    self._refresh_generate_buttons()
    self._set_playback_buttons(playing=False, has_audio=True)
    self._refresh_status("Ready")

def _on_generate_error(self, msg: str) -> None:
    self._stop_spinner.set()
    self._generating = False
    self._refresh_generate_buttons()
    self._refresh_status(f"Error: {msg}")
```

- [ ] **Step 3: Smoke test — Generate tab renders**

```bash
python -c "from kittentts_ui.app import main; main()"
```

Expected:
- Generate tab shows: Voice dropdown (default Bella), multiline text box, Generate/Play/Stop/Save buttons
- Active model label in top-right: "Active: kitten-tts-nano-int8 ✓" (or ✗ if not downloaded)
- Play/Stop/Save are greyed out (disabled) — no audio yet
- Generate button is disabled if active model is not downloaded; enabled if downloaded
- Close window — no errors

- [ ] **Step 4: Commit**

```bash
git add kittentts_ui/app.py
git commit -m "feat: app.py Generate tab — input widgets, generate thread, spinner"
```

---

## Task 8: app.py — Play, Stop, Save buttons and playback state machine

**Files:**
- Modify: `kittentts_ui/app.py`

- [ ] **Step 1: Add _set_playback_buttons() and playback methods**

Add to `App` class:

```python
def _set_playback_buttons(self, playing: bool, has_audio: bool) -> None:
    """Update Play/Stop/Save button states based on current playback state."""
    self._play_btn.configure(state="normal" if (has_audio and not playing) else "disabled")
    self._stop_btn.configure(state="normal" if playing else "disabled")
    self._save_btn.configure(state="normal" if (has_audio and not self._generating) else "disabled")

def _on_play(self) -> None:
    if self._audio is None:
        return
    self._playback_cancelled = False
    sd.play(self._audio, 24000)
    self._set_playback_buttons(playing=True, has_audio=True)

    def _wait():
        sd.wait()
        self.after(0, self._on_playback_done)

    threading.Thread(target=_wait, daemon=True).start()

def _on_playback_done(self) -> None:
    if self._playback_cancelled:
        return
    self._set_playback_buttons(playing=False, has_audio=self._audio is not None)

def _on_stop(self) -> None:
    self._playback_cancelled = True
    sd.stop()
    self._set_playback_buttons(playing=False, has_audio=self._audio is not None)

def _on_save(self) -> None:
    if self._audio is None:
        return
    path = filedialog.asksaveasfilename(
        defaultextension=".wav",
        filetypes=[("WAV files", "*.wav")],
        initialfile="output.wav",
    )
    if not path:
        return  # user cancelled dialog
    try:
        core.save_wav(self._audio, path)
        self._refresh_status(f"Saved → {path}")
    except Exception as exc:
        self._refresh_status(f"Error saving: {exc}")
```

- [ ] **Step 2: Smoke test — full generate + play + save flow**

```bash
python -c "from kittentts_ui.app import main; main()"
```

Manual test sequence:
1. Go to Models tab — click Download on `kitten-tts-nano-int8` (if not already downloaded). Watch spinner, wait for ✓.
2. Click "Use" — status bar updates to show the model.
3. Go to Generate tab — type "Hello from KittenTTS" in the text box.
4. Click Generate ▶ — button disables, status bar spins. Wait for it to finish.
5. Play/Stop/Save become enabled.
6. Click ⏵ Play — audio plays.
7. Click ⏹ Stop — audio stops.
8. Click Save as WAV — file dialog opens; save to Desktop. Verify .wav file exists.

Expected: All steps work without errors. Status bar shows gen time in ms after generation.

- [ ] **Step 3: Commit**

```bash
git add kittentts_ui/app.py
git commit -m "feat: app.py Play/Stop/Save with playback state machine"
```

---

## Task 9: cli.py

**Files:**
- Create: `kittentts_ui/cli.py`

- [ ] **Step 1: Create cli.py**

```python
"""KittenTTS headless CLI entry point."""
from __future__ import annotations

import argparse
import sys

from kittentts_ui import core


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="kittentts-cli",
        description="KittenTTS headless text-to-speech",
    )
    parser.add_argument(
        "--model",
        default="kitten-tts-nano-int8",
        choices=list(core.MODELS),
        help="Model to use (default: kitten-tts-nano-int8)",
    )
    parser.add_argument(
        "--voice",
        default="Bella",
        choices=core.VOICES,
        help="Voice to use (default: Bella)",
    )
    parser.add_argument(
        "--text",
        default=None,
        help="Text to synthesize. Omit to read from stdin.",
    )
    parser.add_argument(
        "--output",
        default="output.wav",
        help="Output WAV file path (default: output.wav)",
    )

    args = parser.parse_args()

    # Resolve text
    if args.text is None:
        if sys.stdin.isatty():
            print(
                "Error: provide --text or pipe text via stdin",
                file=sys.stderr,
            )
            sys.exit(1)
        text = sys.stdin.read()
    else:
        text = args.text

    model_key: str = args.model

    # Auto-download if needed
    if not core.is_downloaded(model_key):
        print(
            f"Error: model '{model_key}' is not downloaded. "
            f"Run 'kittentts-ui' and download it from the Models tab, "
            f"or wait — auto-downloading now...",
            file=sys.stderr,
        )

        def _on_status(s: str) -> None:
            print(f"[KittenTTS] {s}", flush=True)

        try:
            core.download_model(model_key, on_status=_on_status)
        except Exception as exc:
            print(f"Error: download failed — {exc}", file=sys.stderr)
            sys.exit(1)

    word_count = len(text.split())
    print(f"[KittenTTS] Loading model: {model_key} ...", flush=True)

    try:
        print(
            f"[KittenTTS] Generating audio ({word_count} words, voice: {args.voice}) ...",
            flush=True,
        )
        audio, elapsed_ms = core.generate(model_key, text, args.voice)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    try:
        core.save_wav(audio, args.output)
    except Exception as exc:
        print(f"Error: could not save WAV — {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"[KittenTTS] Done in {int(elapsed_ms)}ms → {args.output}", flush=True)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Smoke test — basic CLI call**

```bash
kittentts-cli --model kitten-tts-nano-int8 --voice Bella --text "Hello from the CLI" --output /tmp/test_cli.wav
```

Expected output:
```
[KittenTTS] Loading model: kitten-tts-nano-int8 ...
[KittenTTS] Generating audio (4 words, voice: Bella) ...
[KittenTTS] Done in 843ms → /tmp/test_cli.wav
```
And `/tmp/test_cli.wav` exists and plays.

- [ ] **Step 3: Smoke test — stdin pipe**

```bash
echo "Hello via stdin" | kittentts-cli --output /tmp/stdin_test.wav
```

Expected: Same stdout format, file written.

- [ ] **Step 4: Smoke test — TTY error**

```bash
kittentts-cli
```

Expected stderr: `Error: provide --text or pipe text via stdin`, exit code 1.

- [ ] **Step 5: Commit**

```bash
git add kittentts_ui/cli.py
git commit -m "feat: cli.py — argparse CLI with auto-download and stdin support"
```

---

## Task 10: README.md

**Files:**
- Create: `README.md`

- [ ] **Step 1: Write README.md**

```markdown
# KittenTTS UI

A lightweight desktop GUI and CLI for [KittenTTS](https://github.com/KittenML/KittenTTS) — a CPU-only, GPU-free text-to-speech engine.

## Requirements

- Python 3.12+
- No GPU required

## Install

```bash
pip install git+https://github.com/GreenKeewi/kittentts-ui.git
```

Or clone and install locally:

```bash
git clone https://github.com/GreenKeewi/kittentts-ui.git
cd kittentts-ui
pip install -e .
```

## GUI

Launch the desktop app:

```bash
kittentts-ui
```

1. Go to the **Models** tab and download a model (start with `kitten-tts-nano-int8` — smallest at 25MB)
2. Click **Use** to set it as active
3. Go to the **Generate** tab, type your text, pick a voice, click **Generate ▶**
4. Use **⏵ Play** to hear it, **Save as WAV** to export

### Available Models

| Model | Params | Size |
|-------|--------|------|
| kitten-tts-nano-int8 | 15M | 25MB |
| kitten-tts-nano | 15M | 56MB |
| kitten-tts-micro | 40M | 41MB |
| kitten-tts-mini | 80M | 80MB |

### Voices

Bella, Jasper, Luna, Bruno, Rosie, Hugo, Kiki, Leo

## CLI

```bash
# Basic usage
kittentts-cli --text "Hello world" --voice Jasper --output hello.wav

# Pipe from stdin
echo "Hello world" | kittentts-cli --output hello.wav

# Specify model
kittentts-cli --model kitten-tts-mini --voice Luna --text "Hi" --output hi.wav
```

### CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | `kitten-tts-nano-int8` | Model to use |
| `--voice` | `Bella` | Voice name |
| `--text` | (stdin) | Text to synthesize |
| `--output` | `output.wav` | Output file path |

Models are auto-downloaded on first use.

## License

MIT
```

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: README with install, GUI, and CLI usage"
```

---

## Task 11: Final push

- [ ] **Step 1: Run full test suite**

```bash
pytest tests/ -v 2>&1 | tail -30
```

Expected: All tests PASS.

- [ ] **Step 2: Verify entry points work end-to-end**

```bash
# CLI sanity check
kittentts-cli --text "End to end test" --voice Bella --output /tmp/e2e.wav
ls -lh /tmp/e2e.wav

# GUI opens cleanly
python -c "
import customtkinter as ctk
from kittentts_ui.app import App
app = App()
app.after(1500, app.destroy)  # auto-close after 1.5s
app.mainloop()
print('GUI launched and closed OK')
"
```

- [ ] **Step 3: Push all commits to GitHub**

```bash
git push origin main
```

Expected: All commits pushed to `https://github.com/GreenKeewi/kittentts-ui`.
