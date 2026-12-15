# Local-First Freefall + Parakeet STT Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fork Freefall into private repo `GumbiiDigital/freefall` in `/Volumes/Gumbii_Digital_Backup/Projects/FreeFall`, add cached local `parakeet-mlx` STT, strip stray Qwen4 `<tool_call>` markers, and make `Freefall.app` 100% local-first with zero API-key UI and a configurable local server URL.

**Architecture:** The Python brain (`src/freefall/`) keeps upstream provider modules intact for clean upstream merges while switching defaults to local (`ollama:Qwen4-35B-A3B-FITQ-4.00bpw`, `decider=local`, `stt=parakeet:mlx-community/parakeet-tdt-0.6b-v3`). `ParakeetSTT` runs in-process on Apple Silicon MLX via `asyncio.to_thread` with a module-level model cache so push-to-talk stays sub-100ms without blocking the WebSocket loop. The Swift macOS app (`app/Sources/`) exposes only `Local` and `Demo` providers, removes API-key/cloud-TTS/ChatGPT-plan UI, passes `FREEFALL_OLLAMA_BASE_URL` into the spawned brain environment, and rebuilds via `make app-stable`.

**Tech Stack:** Python 3.11+ (`.venv`, `pytest`, `parakeet-mlx`), Swift 5.9+ (SwiftPM + Swift Testing via `app/scripts/test.sh`, macOS 14+ CLT), GitHub CLI (`gh`).

**Spec:** `docs/superpowers/specs/2026-12-15-local-first-parakeet-design.md`

## Global Constraints

- Private GitHub repo `GumbiiDigital/freefall`; `origin` = `https://github.com/GumbiiDigital/freefall.git`, `upstream` = `https://github.com/walidboulanouar/freefall.git`; never push directly to `main` (work on branch `feat/local-first-parakeet`).
- Active workspace path: `/Volumes/Gumbii_Digital_Backup/Projects/FreeFall` (must preserve `NOTES.md` and `docs/superpowers/`).
- Zero API keys required at runtime or prompted in `Freefall.app` UI.
- Upstream Python provider modules (`src/freefall/providers/*`) remain intact on disk.
- Every task follows TDD (failing test → verify fail → minimal code → verify pass → atomic commit).

## Review Focus

1. **Empty/silent audio to `ParakeetSTT`:** 0-byte PCM or silence must return `""` cleanly without crashing `parakeet-mlx` or creating leaked temp files.
2. **Missing `parakeet-mlx` package:** Calling `make_stt("parakeet:...", cfg)` or `transcribe()` when `parakeet-mlx` is not installed must raise a clear `RuntimeError` with install instructions (`pip install -e ".[parakeet]"`), never an opaque `AttributeError`.
3. **Concurrent / repeated utterances in `ParakeetSTT`:** Model loading must be cached by model ID and protected by a lock so rapid push-to-talk utterances don't load duplicate 600 MB MLX models or race on temp files.
4. **Qwen4 `<tool_call>` tag stripping vs. legitimate text:** Stripping trailing `<tool_call>` / `</tool_call>` markers must remove stray model control tokens at line/string boundaries while never corrupting normal commands (`click`, `say`, `type`) or leaving unbalanced quotes.
5. **Legacy UserDefaults migration in `Freefall.app`:** Existing macOS installs whose `ai.freefall.app.plist` has saved `"provider" = "OpenAI"` or `"ChatGPT plan"` or `"voiceEngine" = "openai"` must silently coerce to `"Local"` and `.system` on launch instead of crashing or asking for a removed provider/key.

---

### Task 1: Bootstrap Private Repo `GumbiiDigital/freefall` in `Projects/FreeFall`

**Files:**
- Workspace: `/Volumes/Gumbii_Digital_Backup/Projects/FreeFall` (preserving `NOTES.md` and `docs/superpowers/`)
- GitHub: private repo `GumbiiDigital/freefall`

**Interfaces:**
- Produces: Clean git repo on branch `feat/local-first-parakeet` with `origin` (`GumbiiDigital/freefall`) and `upstream` (`walidboulanouar/freefall`), working `.venv` with `dev` + `parakeet` extras.

- [ ] **Step 1: Verify `GumbiiDigital/freefall` does not exist yet and create private repo**

Run: `gh repo view GumbiiDigital/freefall || gh repo create GumbiiDigital/freefall --private --description "Private local-first fork of Freefall (macOS voice + vision agent)"`
Expected: Private repo `GumbiiDigital/freefall` exists.

- [ ] **Step 2: Clone `walidboulanouar/freefall` into `Projects/FreeFall` while preserving `NOTES.md` and `docs/superpowers/`**

Back up `NOTES.md` and `docs/superpowers/` into a sibling temp path or clone into a temp dir and move `.git` + working tree into `/Volumes/Gumbii_Digital_Backup/Projects/FreeFall`, then restore `NOTES.md` and `docs/superpowers/`. Set `origin` to `https://github.com/GumbiiDigital/freefall.git` and `upstream` to `https://github.com/walidboulanouar/freefall.git`.

- [ ] **Step 3: Push untouched upstream `main` to `origin/main` and branch `feat/local-first-parakeet`**

Run:
```bash
cd /Volumes/Gumbii_Digital_Backup/Projects/FreeFall
git push -u origin main
git checkout -b feat/local-first-parakeet
git add NOTES.md docs/superpowers/
git commit -m "docs: add local-first design spec, plan, and sandbox notes"
```
Expected: `origin/main` mirrors upstream `walidboulanouar/freefall`; active branch is `feat/local-first-parakeet`.

- [ ] **Step 4: Create `.venv` and run baseline Python + Swift tests**

Run:
```bash
cd /Volumes/Gumbii_Digital_Backup/Projects/FreeFall
uv venv --python ">=3.11" .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m pytest -p no:cacheprovider -q
cd app && ./scripts/test.sh
```
Expected: Both Python and Swift baseline test suites pass (`0` failures).

---

### Task 2: Add Cached `ParakeetSTT` Adapter (`parakeet:<model>`)

**Files:**
- Modify: `src/freefall/audio/stt.py`
- Modify: `pyproject.toml` (add optional dependency `parakeet = ["parakeet-mlx>=0.2"]`)
- Create: `tests/test_parakeet_stt.py`

**Interfaces:**
- Consumes: `pcm_to_wav(pcm: bytes, rate: int) -> bytes` and `split_spec(spec: str)` in `src/freefall/audio/stt.py`.
- Produces:
  - `DEFAULT_PARAKEET_MODEL = "mlx-community/parakeet-tdt-0.6b-v3"`
  - `class ParakeetSTT` implementing `STT` (`name: str`, `last_ms: float`, `async def transcribe(self, pcm: bytes, rate: int) -> str`)
  - `make_stt("parakeet:...", config)` returning `ParakeetSTT`

- [ ] **Step 1: Write failing tests in `tests/test_parakeet_stt.py`**

```python
import asyncio
import pytest
from freefall.audio import stt
from freefall.config import Config


def test_make_stt_parakeet_default_and_custom():
    cfg = Config()
    a = stt.make_stt("parakeet:", cfg)
    assert isinstance(a, stt.ParakeetSTT)
    assert a.model == stt.DEFAULT_PARAKEET_MODEL
    assert a.name == f"parakeet:{stt.DEFAULT_PARAKEET_MODEL}"

    b = stt.make_stt("parakeet:mlx-community/parakeet-tdt-0.6b-v2", cfg)
    assert isinstance(b, stt.ParakeetSTT)
    assert b.model == "mlx-community/parakeet-tdt-0.6b-v2"


def test_parakeet_empty_pcm_returns_empty_without_loading(monkeypatch):
    called = False
    def fail_loader(_model):
        nonlocal called
        called = True
        raise AssertionError("loader should not run for empty audio")

    engine = stt.ParakeetSTT("test-model", loader=fail_loader)
    assert asyncio.run(engine.transcribe(b"", 24000)) == ""
    assert not called


def test_parakeet_caches_model_and_cleans_temp_wav(monkeypatch, tmp_path):
    loads = []
    seen_paths = []

    class FakeResult:
        text = "  open calculator  "

    class FakeModel:
        def transcribe(self, path: str):
            seen_paths.append(path)
            with open(path, "rb") as fh:
                assert fh.read(4) == b"RIFF"
            return FakeResult()

    def fake_loader(model_id: str):
        loads.append(model_id)
        return FakeModel()

    stt._PARAKEET_CACHE.clear()
    pcm = b"\x00\x01" * 2400
    e1 = stt.ParakeetSTT("unit-parakeet", loader=fake_loader)
    e2 = stt.ParakeetSTT("unit-parakeet", loader=fake_loader)
    assert asyncio.run(e1.transcribe(pcm, 24000)) == "open calculator"
    assert asyncio.run(e2.transcribe(pcm, 24000)) == "open calculator"
    assert loads == ["unit-parakeet"]
    assert len(seen_paths) == 2
    for p in seen_paths:
        assert not os.path.exists(p)


def test_parakeet_missing_dependency_error(monkeypatch):
    stt._PARAKEET_CACHE.clear()
    def missing(_model_id: str):
        raise ImportError("No module named 'parakeet_mlx'")

    engine = stt.ParakeetSTT("missing-model", loader=missing)
    with pytest.raises(RuntimeError, match="parakeet-mlx"):
        asyncio.run(engine.transcribe(b"\x01\x00" * 100, 24000))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /Volumes/Gumbii_Digital_Backup/Projects/FreeFall && .venv/bin/python -m pytest tests/test_parakeet_stt.py -v`
Expected: FAIL (`unknown STT 'parakeet:'` / `ParakeetSTT` not defined).

- [ ] **Step 3: Implement `ParakeetSTT` in `src/freefall/audio/stt.py` and add `parakeet` extra in `pyproject.toml`**

In `src/freefall/audio/stt.py`:
- Add `DEFAULT_PARAKEET_MODEL = "mlx-community/parakeet-tdt-0.6b-v3"`, `_PARAKEET_CACHE: dict[str, Any] = {}`, and `_PARAKEET_LOCK = threading.Lock()`.
- Default loader imports `parakeet_mlx.from_pretrained` lazily and wraps `ImportError` in `RuntimeError("parakeet-mlx is not installed; run: pip install -e '.[parakeet]'")`.
- `ParakeetSTT.__init__(self, model: str = "", *, loader: Callable[[str], Any] | None = None)` sets `self.model = model or DEFAULT_PARAKEET_MODEL`, `self.name = f"parakeet:{self.model}"`, `self.last_ms = 0.0`.
- `async def transcribe(self, pcm: bytes, rate: int) -> str`: return `""` for empty `pcm`; otherwise offload `_transcribe_sync(pcm, rate)` via `await asyncio.to_thread(...)`, which writes `pcm_to_wav(pcm, rate)` to a `NamedTemporaryFile(suffix=".wav", delete=False)`, acquires `_PARAKEET_LOCK` around cache lookup/load + `model.transcribe(tmp_path)` (thread-safe for MLX GPU command buffers), always unlinks the temp file in `finally`, records `self.last_ms`, and returns `(getattr(res, "text", None) or str(res or "")).strip()`.
- Wire `if vendor == "parakeet": return ParakeetSTT(model)` in `make_stt()`.
- Add `parakeet = ["parakeet-mlx>=0.2"]` under `[project.optional-dependencies]` in `pyproject.toml`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /Volumes/Gumbii_Digital_Backup/Projects/FreeFall && .venv/bin/python -m pytest tests/test_parakeet_stt.py tests/test_audio_cli.py -v`
Expected: PASS (`0` failures).

- [ ] **Step 5: Install `parakeet-mlx` in `.venv` and commit**

Run:
```bash
cd /Volumes/Gumbii_Digital_Backup/Projects/FreeFall
uv pip install --python .venv/bin/python -e ".[dev,parakeet]"
git add src/freefall/audio/stt.py pyproject.toml tests/test_parakeet_stt.py
git commit -m "feat(stt): add cached in-brain parakeet-mlx STT adapter"
```
Expected: `parakeet-mlx` imports cleanly in `.venv`; commit created cleanly on `feat/local-first-parakeet`.

---

### Task 3: Strip Qwen4 `<tool_call>` Markers & Switch Python Defaults to Local-First

**Files:**
- Modify: `src/freefall/commands.py` (strip stray `<tool_call>` / `</tool_call>` wrappers/suffixes during line normalization)
- Modify: `src/freefall/config.py:107-160` (local-first defaults: `provider`, `decider`, `stt`)
- Create: `tests/test_local_defaults.py`
- Check/Update: existing tests in `tests/` that assert upstream default strings (e.g., `test_config_validation.py`, `test_doctor_local_servers.py`, `test_commands.py`)

**Interfaces:**
- Consumes: `parse_line()` / `LineParser` in `src/freefall/commands.py`, `Config` in `src/freefall/config.py`.
- Produces:
  - Clean `parse_line()` output when lines contain trailing/leading `<tool_call>` or `</tool_call>` markers.
  - `Config().provider == "ollama:Qwen4-35B-A3B-FITQ-4.00bpw"`, `Config().decider == "local"`, `Config().stt == "parakeet:mlx-community/parakeet-tdt-0.6b-v3"`.

- [ ] **Step 1: Write failing tests in `tests/test_local_defaults.py`**

```python
from freefall.commands import LineParser, parse_line
from freefall.config import Config


def test_local_first_config_defaults():
    cfg = Config()
    assert cfg.provider == "ollama:Qwen4-35B-A3B-FITQ-4.00bpw"
    assert cfg.decider == "local"
    assert cfg.stt == "parakeet:mlx-community/parakeet-tdt-0.6b-v3"


def test_parse_line_strips_trailing_tool_call_tag():
    cmd = parse_line('say "The green New button creates a repo."<tool_call>')
    assert cmd is not None
    assert cmd.verb == "say"
    assert cmd.args["text"] == "The green New button creates a repo."

    cmd2 = parse_line("<tool_call>click 420 180</tool_call>")
    assert cmd2 is not None
    assert cmd2.verb == "click"
    assert cmd2.args["x"] == 420 and cmd2.args["y"] == 180


def test_line_parser_keeps_normal_quoted_text_intact():
    p = LineParser()
    cmds = p.feed('say "Hello world"\n') + p.flush()
    assert len(cmds) == 1
    assert cmds[0].args["text"] == "Hello world"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /Volumes/Gumbii_Digital_Backup/Projects/FreeFall && .venv/bin/python -m pytest tests/test_local_defaults.py -v`
Expected: FAIL on defaults and `<tool_call>` stripping.

- [ ] **Step 3: Implement `<tool_call>` stripping in `src/freefall/commands.py` and local defaults in `src/freefall/config.py`**

- In `src/freefall/commands.py`, add a targeted regex `_TOOL_CALL_TAG = re.compile(r"</?tool_call>")` applied to the raw line in `parse_line()` before verb/quote parsing (stripped from outside or trailing/leading token boundaries so `'say "foo"<tool_call>'` parses cleanly to `text == "foo"`).
- In `src/freefall/config.py`, update `Config` defaults:
  - `provider: str = "ollama:Qwen4-35B-A3B-FITQ-4.00bpw"`
  - `decider: str = "local"`
  - `stt: str = "parakeet:mlx-community/parakeet-tdt-0.6b-v3"`
- Run the full Python test suite to find and update any existing test that explicitly asserted the old upstream default (`openrouter:...`, `openai:gpt-6-luna`, `openai:gpt-4o-mini-transcribe`).

- [ ] **Step 4: Run full Python test suite to verify all tests pass**

Run: `cd /Volumes/Gumbii_Digital_Backup/Projects/FreeFall && .venv/bin/python -m pytest -p no:cacheprovider`
Expected: ALL Python tests pass (`0` failures).

- [ ] **Step 5: Commit**

```bash
git add src/freefall/commands.py src/freefall/config.py tests/test_local_defaults.py tests/
git commit -m "feat: default brain to local Qwen4 + Parakeet STT and strip <tool_call> tags"
```

---

### Task 4: Make `Freefall.app` 100% Local-First (Zero API Keys + Local Server URL + Reliable Brain Restart)

**Files:**
- Modify: `app/Sources/FreefallCore/BrainLaunch.swift`
- Modify: `app/Sources/FreefallClient/BrainProcess.swift`
- Modify: `app/Sources/FreefallApp/AppState.swift`
- Modify: `app/Sources/FreefallApp/SettingsView.swift`
- Modify: `app/Sources/FreefallApp/OnboardingView.swift`
- Update: `app/Tests/FreefallCoreTests/BrainLaunchTests.swift` (and any other Swift test touching removed cloud providers/keys, e.g., `DisclosureTests.swift`, `KeysEndToEndTests.swift`, `BrainProcessTests.swift`)

**Interfaces:**
- Consumes: `BrainLaunch.providers`, `BrainLaunch.childEnvironment(base:keys:extraEnv:)`, `BrainProcess.ensure(...)`.
- Produces:
  - `BrainLaunch.providers` = `[Local (ollama, default "Qwen4-35B-A3B-FITQ-4.00bpw"), Demo (fake, default "demo")]`, `BrainLaunch.keyAccounts == []`
  - `BrainLaunch.defaultLocalServerURL = "http://localhost:11434/v1"`
  - `BrainLaunch.localServerEnvironment(url: String) -> [String: String]` setting `FREEFALL_OLLAMA_BASE_URL` when non-empty
  - `AppState.localServerURL: String` persisted in `UserDefaults` (`"localServerURL"`), coerced legacy cloud providers (`"OpenAI"`, `"ChatGPT plan"`, etc.) → `"Local"`, legacy `.openai` voiceEngine → `.system`
  - Settings → Models shows only Provider (`Local` / `Demo`), Model, Local server URL, and an **Apply & Restart Brain** button (plus `onSubmit`), with zero API-key / Keychain / ChatGPT plan / cloud TTS UI.

- [ ] **Step 1: Update/add failing Swift tests in `app/Tests/FreefallCoreTests/BrainLaunchTests.swift`**

Add/update tests asserting:
- `BrainLaunch.providers.map(\.name) == ["Local", "Demo"]`
- `BrainLaunch.keyAccounts.isEmpty`
- `BrainLaunch.provider(named: "OpenAI").name == "Local"` (legacy UserDefaults fallback to Local)
- `BrainLaunch.provider(named: "ChatGPT plan").name == "Local"`
- `BrainLaunch.spec(provider: "Local", model: "") == "ollama:Qwen4-35B-A3B-FITQ-4.00bpw"`
- `BrainLaunch.brainKeyAccounts(provider: "Local", liveProvider: "gemini-live:x").isEmpty`
- `BrainLaunch.childEnvironment(base: [:], keys: [:], localServerURL: "http://127.0.0.1:8000/v1")["FREEFALL_OLLAMA_BASE_URL"] == "http://127.0.0.1:8000/v1"`
- `BrainLaunch.fingerprint` / restart trigger changes when `localServerURL` changes.

- [ ] **Step 2: Run Swift tests to verify failure**

Run: `cd /Volumes/Gumbii_Digital_Backup/Projects/FreeFall/app && ./scripts/test.sh --filter BrainLaunchTests`
Expected: FAIL against old cloud provider list and missing `localServerURL` parameter.

- [ ] **Step 3: Implement local-only `BrainLaunch`, `BrainProcess`, `AppState`, `SettingsView`, `OnboardingView`**

- `BrainLaunch.swift`:
  - Reduce `providers` to `Local` (`vendor: "ollama"`, `keyAccount: nil`, `defaultModel: "Qwen4-35B-A3B-FITQ-4.00bpw"`) and `Demo` (`vendor: "fake"`, `keyAccount: nil`, `defaultModel: "demo"`).
  - Return `[]` from `brainKeyAccounts(provider:liveProvider:)`.
  - Add `defaultLocalServerURL = "http://localhost:11434/v1"` and optional `localServerURL: String? = nil` parameter (defaulting to `nil` for source compatibility) to `childEnvironment(...)` that sets `FREEFALL_OLLAMA_BASE_URL` when non-empty.
- `BrainProcess.swift`:
  - Accept optional `localServerURL: String? = nil` in `ensure(...)` and `start(...)`, include it in the restart check (`self.localServerURL != localServerURL`), and pass it to `BrainLaunch.childEnvironment(...)`.
- `AppState.swift`:
  - Default `provider = BrainLaunch.provider(named: d.string(forKey: "provider") ?? "Local").name` (auto-migrates saved `"OpenAI"`/`"ChatGPT plan"` to `"Local"`).
  - Default `model = d.string(forKey: "model") ?? BrainLaunch.provider(named: provider).defaultModel` (and if migrated from `"default"`/`"gpt-6-luna"`, coerce to `BrainLaunch.provider(named: "Local").defaultModel`).
  - Add `@Published var localServerURL: String` (default `BrainLaunch.defaultLocalServerURL`), wire `var localBaseURL: String?` to prefer `localServerURL`, and pass `localServerURL` into `brain.ensure(...)`.
  - Force `voiceEngine = .system` (remove OpenAI cloud TTS key read).
  - Pass `openAIKey: false` in `recipients(includeLive:)`.
- `SettingsView.swift` & `OnboardingView.swift`:
  - Remove `Section(header: FormHeader("API keys"))`, `ChatGPTPlanRow`, Keychain save UI in onboarding, and the OpenAI cloud TTS picker option in Settings → Voice.
  - Add `Local server URL` text field + **Apply & Restart** button in `brainSection` so editing Model or Local server URL reliably restarts the brain.
  - Update onboarding copy from "paste its key" to local-first wording ("Point Freefall at your local or fleet model server — no API key required.").
- Update any Swift tests in `app/Tests/` that explicitly asserted removed cloud providers.

- [ ] **Step 4: Run full Swift test suite**

Run: `cd /Volumes/Gumbii_Digital_Backup/Projects/FreeFall/app && ./scripts/test.sh`
Expected: ALL Swift tests pass (`0` failures).

- [ ] **Step 5: Commit**

```bash
git add app/Sources/ app/Tests/
git commit -m "feat(app): remove API key UI and make Freefall.app 100% local-first"
```

---

### Task 5: Build `make app-stable`, Run Full Verification + Live Parakeet & Titan Smoke Test + Opus 5.5 Review

**Files:**
- Build output: `app/build/Freefall.app` (signed with local stable identity)

**Interfaces:**
- Consumes: Tasks 1–4 commits, running Titan `Qwen4-35B-A3B` SSH tunnel (`127.0.0.1:11434`).
- Produces: Signed `Freefall.app` pointing at `/Volumes/Gumbii_Digital_Backup/Projects/FreeFall/.venv/bin/python`, verified Python + Swift suites, live Parakeet STT + Titan dry-run verification, and one read-only Opus 5.5 audit before PR/merge.

- [ ] **Step 1: Build `Freefall.app` with stable local signing**

Run: `cd /Volumes/Gumbii_Digital_Backup/Projects/FreeFall && make app-stable`
Expected: Builds `app/build/Freefall.app` and records `/Volumes/Gumbii_Digital_Backup/Projects/FreeFall/.venv/bin/python` in `~/Library/Application Support/Freefall/brain.json`.

- [ ] **Step 2: Run full Python + Swift verification suites**

Run:
```bash
cd /Volumes/Gumbii_Digital_Backup/Projects/FreeFall && .venv/bin/python -m pytest -p no:cacheprovider
cd /Volumes/Gumbii_Digital_Backup/Projects/FreeFall/app && ./scripts/test.sh
```
Expected: Both suites pass with `0` failures.

- [ ] **Step 3: Live smoke test of `ParakeetSTT` (real audio file) + Freefall dry-run against Titan `Qwen4-35B-A3B`**

Run:
- Synthesize a short spoken phrase with macOS `say -o /tmp/ff_stt_test.wav --data-format=LEI16@24000 "open calculator"` and run `ParakeetSTT().transcribe(...)` to verify real MLX model download, transcription text, and second-call cached latency.
- Run `.venv/bin/freefall run --dry-run --max-turns 1 --text "Find the most obvious button on screen and say what it does."` (with NO flags — proving the new local defaults work out of the box and `<tool_call>` is cleanly stripped!).

- [ ] **Step 4: Run secret sweep + independent Opus 5.5 read-only review**

Run:
```bash
bash ~/.gemini/config/skills/secrets-and-creds/scripts/sweep.sh /Volumes/Gumbii_Digital_Backup/Projects/FreeFall
~/.local/bin/opus-review --project "/Volumes/Gumbii_Digital_Backup/Projects/FreeFall" --title "Freefall local-first + Parakeet STT fork" "Review git diff main..HEAD for correctness, thread-safety in ParakeetSTT, Swift UI/state regressions, and security/leaks."
```
Address any P0/P1 findings, re-verify tests, then push branch `feat/local-first-parakeet` and open a PR on `GumbiiDigital/freefall` (stopping before merge unless user approves merge).
