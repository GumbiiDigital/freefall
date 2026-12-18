# Freefall Hybrid Modular Sidecar Stack Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Wire Freefall's 4-sidecar local architecture — collision-free Kokoro TTS (`:8772`), local `bigai/GS1-4B` System-One decider (`:8002`), local `ServiceNow/GroundNext-7B-V0` 4K high-res pointer sidecar (`:8001`, usable in full-screen Drive mode), Titan co-resident launcher script (`fleet-lease`), and 4K `ScreenSpot-Pro` sidecar eval hook — with full unit test coverage.

**Architecture:** Keep `inkling-2-mini-freefall-s2` (`:8000`) as the System 2 planner/voice brain, plug `bigai/GS1-4B` (`POST /v1/systemone`) into `src/freefall/decide/` with zero-key loopback auth and graceful fallback, plug `ServiceNow/GroundNext-7B-V0` (`POST /v1/chat/completions`, native full-res frame) into `src/freefall/point/` enabled for both Drive and Private modes, and move local Kokoro TTS to `port + 7` (`:8772`) in both Python and Swift.

**Tech Stack:** Python 3.12+ (`asyncio`, `httpx`, `pytest`), Swift (`FreefallClient`), `vLLM`, `bigai/GS1-4B`, `ServiceNow/GroundNext-7B-V0`, `fleet-lease`.

**Spec:** `docs/superpowers/specs/2026-12-17-freefall-sidecar-stack-design.md`

## Global Constraints

- **100% local-first:** Zero cloud API keys required for `gs1`, `grounder`, or `kokoro` on loopback (`127.0.0.1` / `localhost` / `::1`).
- **Security / trust boundaries:** Any new `Config` fields that route network traffic (`gs1_url`, `grounder_url`, `grounder_model`) MUST be listed in `CWD_CONFIG_UNTRUSTED` in `src/freefall/config.py`. Never bind port `8790`. Reject non-loopback HTTP unless explicitly HTTPS (or explicit opt-in flag matching `dexter_allow_cleartext`).
- **Compute isolation:** Titan (`10.230.0.20`, 96 GB RTX PRO 6000, `400 W` cap) and Forge (`10.230.0.21`) ONLY. Never touch `spark1..8` in any script, default, or doc. Wrap all remote GPU launches in `~/.local/bin/fleet-lease`.
- **Upstream privacy preservation:** Keep `dexter` pointer strictly gated to `private_capture` (`src/freefall/server/session.py`) so all existing privacy tests continue passing; allow `grounder` pointer on loopback in Drive (`screen`) and Private (`app`) modes.
- **No external network calls in unit tests:** All tests must use local fake/mock HTTP servers or `httpx.MockTransport` and pass cleanly on KodaBox Linux (Python `pytest` — skip macOS-only Swift build on Linux; Swift files must compile cleanly on macOS).
- **Pre-existing host quirk:** `tests/test_chatgpt_provider.py` has 6 pre-existing failures when `codex` is on PATH; run targeted suites and `pytest --ignore=tests/test_chatgpt_provider.py`.

## Review Focus

1. **GS1 server down or slow (`ConnectionRefused` / timeout / HTTP 500):** `GS1Decider.decide()` must gracefully fall back to `LocalDecider` (returning valid `Answer` objects, never crashing the brain loop) and emit a single concise warning log.
2. **GS1 text-only state contract:** Passing `images=(Frame(...),)` to `GS1Decider.decide()` must NEVER send raw base64 images to GS1's text-only `/v1/systemone` endpoint; instead, summarize frame geometry/metadata cleanly inside `state` so GS1 never returns HTTP 400/422.
3. **GroundNext coordinate parsing & bounds:** `GrounderPointer` must handle multiple valid `GroundNext-7B-V0` / `Qwen2.5-VL` output formats (`{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [x, y]}}`, `<tool_call>...</tool_call>`, `(x, y)`, `[x, y]`), clamp coordinates cleanly to `[0, frame.width - 1]` × `[0, frame.height - 1]`, handle both pixel and `0–1000` normalized outputs via an explicit `coord_space` setting (`pixels` default for GroundNext native Qwen2.5-VL resolution, `norm1000` optional), and return `PointResult(status="impossible")` on unparseable output instead of clicking `(0, 0)`.
4. **CWD `freefall.toml` untrusted config smuggling:** Setting `gs1_url`, `grounder_url`, or `grounder_model` inside a repo-local `freefall.toml` must be stripped by `CWD_CONFIG_UNTRUSTED` while `~/.config/freefall/config.toml` and env vars (`FREEFALL_GS1_URL`, `FREEFALL_GROUNDER_URL`, `FREEFALL_GROUNDER_MODEL`) work normally.
5. **Kokoro TTS port calculation & edge bounds:** `tts_port_for(port)` must honor `FREEFALL_TTS_PORT` (validating `1 <= p <= 65535` and rejecting `8790`), default to `port + 7` (`8772` for `8765`), and skip starting when `port == 0` or `port + 7 > 65535`. Swift `Speech.kokoroEndpoint(for: brainURL)` must compute `port + 7` for loopback `brainURL` and fall back to `http://127.0.0.1:8772/v1/audio/speech`.

---

### Task 1: Move Local Kokoro TTS Port to `:8772` (`port + 7`, Configurable)

**Files:**
- Modify: `src/freefall/audio/tts.py`
- Modify: `src/freefall/server/__init__.py`
- Modify: `app/Sources/FreefallClient/Speech.swift`
- Modify: `app/Sources/FreefallApp/AppState.swift`
- Test: `tests/test_kokoro_tts.py`
- Test: `app/Tests/FreefallClientTests/KokoroSpeechTests.swift`

**Interfaces:**
- Produces: `tts_port_for(brain_port: int, env_override: str | None = None) -> int | None` in `src/freefall/audio/tts.py`
- Produces: `Speech.kokoroEndpoint(for brainURL: String? = nil) -> URL` in `app/Sources/FreefallClient/Speech.swift`

- [ ] **Step 1: Write failing tests in `tests/test_kokoro_tts.py`**
  Add `test_tts_port_for_defaults_override_and_bounds()` asserting:
  - `tts.tts_port_for(8765) == 8772`
  - `tts.tts_port_for(8765, env_override="8775") == 8775`
  - `tts.tts_port_for(8765, env_override="8790") is None` (never bind `:8790`)
  - `tts.tts_port_for(0) is None`
  - `tts.tts_port_for(65530) is None`
  - `tts.tts_port_for(8765, env_override="not-a-port") == 8772`
- [ ] **Step 2: Run test to verify failure**
  Run: `pytest tests/test_kokoro_tts.py::test_tts_port_for_defaults_override_and_bounds -v`
  Expected: FAIL (`AttributeError: module 'freefall.audio.tts' has no attribute 'tts_port_for'`).
- [ ] **Step 3: Implement `tts_port_for` in `src/freefall/audio/tts.py` and wire in `src/freefall/server/__init__.py`**
  - Update default port in `start_tts_server(host: str = "127.0.0.1", port: int = 8772, ...)`.
  - Add `tts_port_for(brain_port: int, env_override: str | None = None) -> int | None` honoring `FREEFALL_TTS_PORT` when `env_override is None`, returning `None` for port `8790` or out-of-range ports (`< 1` or `> 65535`).
  - Update `src/freefall/server/__init__.py` to compute `tts_port = tts_port_for(port)` and start `start_tts_server("127.0.0.1", tts_port)` when `host in ("127.0.0.1", "localhost", "::1") and tts_port is not None`.
- [ ] **Step 4: Update Swift `Speech.swift`, `AppState.swift`, and `KokoroSpeechTests.swift`**
  - Update `Speech.localKokoroEndpoint` default to `http://127.0.0.1:8772/v1/audio/speech`.
  - Add `Speech.kokoroEndpoint(for brainURL: String? = nil) -> URL` that derives `port + 7` when `brainURL` is a loopback URL with a valid port (`1...65528` and `port + 7 != 8790`), otherwise returns `localKokoroEndpoint`.
  - Pass `brainURL: brainURL` through `Speech.make(_:openAIKey:brainURL:)` (with default `brainURL: String? = nil` for backwards compatibility) and pass `brainURL` from `AppState.speechSettings()` / `makeSpeech()`.
  - Add `testKokoroEndpointDerivesPortPlusSevenFromBrainURL()` in `app/Tests/FreefallClientTests/KokoroSpeechTests.swift`.
- [ ] **Step 5: Run Python tests and commit**
  Run: `pytest tests/test_kokoro_tts.py tests/test_server.py -v`
  Expected: PASS.
  Commit: `fix(tts): move local Kokoro TTS port from 8767 to 8772 (port+7, FREEFALL_TTS_PORT)`

---

### Task 2: Local `bigai/GS1-4B` System-One Decider Sidecar (`--decider gs1:GS1-4B`)

**Files:**
- Create: `src/freefall/decide/gs1.py`
- Modify: `src/freefall/decide/__init__.py`
- Modify: `src/freefall/config.py`
- Test: `tests/test_gs1_decider.py`

**Interfaces:**
- Consumes: `Question`, `Answer`, `Decider` (`src/freefall/decide/base.py`); `answers`, `levels`, `validate` (`src/freefall/decide/structured.py`); `LocalDecider` (`src/freefall/decide/local.py`); `_is_loopback` (`src/freefall/config.py`).
- Produces: `GS1Decider(model: str = "GS1-4B", *, base_url: str = "http://127.0.0.1:8002/v1", api_key: str | None = None, timeout_s: float = 5.0, fallback: Decider | None = None, transport: httpx.AsyncBaseTransport | None = None)` and `create(model: str, config: Config) -> GS1Decider` in `src/freefall/decide/gs1.py`.
- Produces: `DECIDERS["gs1"] = "gs1"` in `src/freefall/decide/__init__.py`.
- Produces: `Config.gs1_url: str = "http://127.0.0.1:8002/v1"` + `FREEFALL_GS1_URL` in `FREEFALL_ENVS` + `"gs1_url"` in `CWD_CONFIG_UNTRUSTED` in `src/freefall/config.py`.

- [ ] **Step 1: Write failing tests in `tests/test_gs1_decider.py`**
  Cover:
  1. `test_gs1_decider_noul_choice_score_and_no_api_key_on_loopback`: mocks `POST http://127.0.0.1:8002/v1/systemone`, verifies no `Authorization` header required on loopback, verifies `predicate` -> `"noul"`, `choice` -> `"choice"` with `criteria` dict, `score` -> `"score"` with rubric list, parses `answers` back into `Answer` objects with exact probabilities.
  2. `test_gs1_decider_never_sends_raw_image_bytes_in_state`: passes a `Frame` in `images=(frame,)`, asserts request JSON has NO `assets` key and NO base64 JPEG payload, and includes compact frame geometry (`w x h`) in `state` text.
  3. `test_gs1_decider_falls_back_to_local_on_connection_error_or_500`: simulates `httpx.ConnectError` and HTTP `500`, verifies `GS1Decider` returns valid fallback `Answer`s without raising.
  4. `test_gs1_decider_rejects_cleartext_non_loopback_url`: asserts `http://10.0.0.5:8002/v1` raises `ValueError` unless `https://` or loopback.
  5. `test_gs1_url_blocked_in_cwd_untrusted_config`: asserts `gs1_url` in repo-local `freefall.toml` is ignored by `Config.load()`, while `FREEFALL_GS1_URL` env var is respected.
  6. `test_get_decider_registry_resolves_gs1`: `get_decider("gs1:GS1-4B")` returns a `GS1Decider` instance.
- [ ] **Step 2: Run tests to verify failure**
  Run: `pytest tests/test_gs1_decider.py -v`
  Expected: FAIL (`ModuleNotFoundError` / `ValueError: unknown decider 'gs1'`).
- [ ] **Step 3: Implement `src/freefall/decide/gs1.py`, register in `src/freefall/decide/__init__.py`, and add config fields in `src/freefall/config.py`**
  - Validate `base_url` allows loopback HTTP (`127.0.0.1`, `localhost`, `::1`) or `https://`; reject remote cleartext `http://`.
  - Serialize `state` as compact plain text combining `text`, compact JSON of `state` dict (if any), and frame summary (`frames: 1 (1440x900)`) — never send raw JPEG bytes.
  - Convert `questions` into GS1's exact schema (`noul`, `choice`, `score`). Parse response `answers` (handling GS1's `noul` probability / `choice` / `score` formats cleanly into `structured.answers(...)`).
  - On `httpx.HTTPError` or `TimeoutError` or malformed JSON, log a warning and delegate to `self._fallback.decide(...)` (`LocalDecider()`).
- [ ] **Step 4: Run tests and commit**
  Run: `pytest tests/test_gs1_decider.py tests/test_config.py -v`
  Expected: PASS.
  Commit: `feat(decide): add local GS1 System-One decider sidecar with fallback`

---

### Task 3: High-Res 4K Vision Pointer Sidecar (`ServiceNow/GroundNext-7B-V0` + Drive-Mode Support)

**Files:**
- Create: `src/freefall/point/grounder.py`
- Modify: `src/freefall/point/__init__.py`
- Modify: `src/freefall/server/session.py`
- Modify: `src/freefall/config.py`
- Test: `tests/test_grounder_pointer.py`

**Interfaces:**
- Consumes: `PointResult`, `PointerError` (`src/freefall/point/dexter.py`); `Frame` (`src/freefall/types.py`); `_is_loopback` (`src/freefall/config.py`).
- Produces:
  - `parse_grounding_xy(text: str, width: int, height: int, *, coord_space: str = "pixels") -> tuple[int, int] | None` in `src/freefall/point/grounder.py`
  - `infer_action_verb(instruction: str) -> tuple[str, str]` (maps `"double click ..."` -> `("double", "")`, `"right click ..."` -> `("click", "right")`, default -> `("click", "")`)
  - `GrounderPointer(base_url: str, model: str = "ServiceNow/GroundNext-7B-V0", *, coord_space: str = "pixels", api_key: str | None = None, timeout_s: float = 15.0, transport: httpx.AsyncBaseTransport | None = None)` implementing `Pointer.point(...) -> PointResult`.
  - `get_pointer("grounder:...", cfg)` in `src/freefall/point/__init__.py`.
  - `Config.grounder_url: str = "http://127.0.0.1:8001/v1"`, `Config.grounder_model: str = "ServiceNow/GroundNext-7B-V0"`, env vars `FREEFALL_GROUNDER_URL` / `FREEFALL_GROUNDER_MODEL`, both in `CWD_CONFIG_UNTRUSTED`.

- [ ] **Step 1: Write failing tests in `tests/test_grounder_pointer.py`**
  Cover:
  1. `test_parse_grounding_xy_tool_call_json_brackets_and_clamping`: tests parsing GroundNext `<tool_call>{"name":"computer_use","arguments":{"action":"left_click","coordinate":[1240, 88]}}</tool_call>`, raw JSON `{"coordinate": [500, 250]}`, plain `(1240, 88)`, `norm1000` conversion (`[500, 500]` on `2000x1000` -> `(1000, 500)`), out-of-bounds clamping (`[9999, -5]` -> `(width-1, 0)`), and unparseable text -> `None` (never `(0, 0)`!).
  2. `test_grounder_pointer_dispatches_click_double_and_right_click`: mocks `/v1/chat/completions` on `127.0.0.1:8001`, verifies full-res frame data URL is sent, verifies `dispatch("click 1240 88")` / `dispatch("double 400 300")` / `dispatch("click 400 300 right")` is called and returns `PointResult(status="done", steps=1, lines=[...])`.
  3. `test_grounder_pointer_returns_impossible_on_unparseable_and_error_on_http_500`: verifies safe error statuses, never dispatches garbage coordinates.
  4. `test_grounder_pointer_rejects_cleartext_remote_url_and_cwd_config`: rejects `http://10.0.0.9:8001/v1` and verifies `grounder_url` / `grounder_model` are blocked in `CWD_CONFIG_UNTRUSTED`.
  5. `test_session_allows_grounder_pointer_in_drive_mode_but_keeps_dexter_private_only`: verifies `Session.pointer()` returns `GrounderPointer` when `cfg.pointer = "grounder"` and `capture_mode = "screen"` (Drive mode), while `cfg.pointer = "dexter"` STILL returns `None` outside `private_capture`!
- [ ] **Step 2: Run tests to verify failure**
  Run: `pytest tests/test_grounder_pointer.py -v`
  Expected: FAIL (`ModuleNotFoundError: No module named 'freefall.point.grounder'`).
- [ ] **Step 3: Implement `src/freefall/point/grounder.py`, wire into `src/freefall/point/__init__.py`, `src/freefall/server/session.py`, and `src/freefall/config.py`**
  - In `grounder.py`, send GroundNext-7B-V0's standard Qwen2.5-VL computer-use grounding prompt with the full-resolution JPEG `data:image/jpeg;base64,...` frame (`temperature=0.0`, `max_tokens=128`).
  - Parse coordinates with `parse_grounding_xy(...)`; respect `should_stop()` before calling `dispatch(...)`.
  - In `src/freefall/point/__init__.py`, support `pointer = "grounder"`, `pointer = "grounder:<model>"`, and `pointer = "grounder:http://127.0.0.1:8001/v1"` (or `grounder:http://127.0.0.1:8001/v1#<model>`).
  - In `src/freefall/server/session.py:386-394`, allow `pointer()` in both `screen` (Drive) and `app` (Private) modes ONLY when the pointer vendor is `"grounder"`; keep `"dexter"` strictly gated on `self.private_capture`.
- [ ] **Step 4: Run tests and commit**
  Run: `pytest tests/test_grounder_pointer.py tests/test_server.py tests/test_pointer.py tests/test_config.py -v`
  Expected: PASS.
  Commit: `feat(point): add GroundNext-7B-V0 4K high-res pointer sidecar with Drive-mode support`

---

### Task 4: Titan Co-Resident Sidecar Launcher Script + 4K Pointer Eval Hook

**Files:**
- Create: `scripts/start_titan_sidecars.sh`
- Modify: `bench/eval_cua.py`
- Test: `tests/test_grounder_pointer.py` (add CLI/eval helper test)

**Interfaces:**
- Produces: `scripts/start_titan_sidecars.sh` (executable bash script wrapping Titan `fleet-lease --box titan --pool cuda --ram-gib 84` with SSH tunnels `11434->8000`, `8000->8000`, `8001->8001`, `8002->8002`, `--dry-run` flag that prints commands without connecting).
- Produces: `--grounder-url` / `--grounder-model` / `--grounder-space` flags in `bench/eval_cua.py` so `ScreenSpot-Pro` (`n=150`) can be evaluated directly through `GrounderPointer` / `parse_grounding_xy` with identical `norm1000` bbox scoring!

- [ ] **Step 1: Write failing test in `tests/test_grounder_pointer.py`**
  Add `test_start_titan_sidecars_dry_run_uses_fleet_lease_titan_only()` running `bash scripts/start_titan_sidecars.sh --dry-run` and asserting:
  - exit code `0`
  - contains `fleet-lease`, `--box titan`, `inkling-2-mini-freefall-s2`, `ServiceNow/GroundNext-7B-V0`, `bigai/GS1-4B`, ports `8000`, `8001`, `8002`, `11434`
  - does NOT mention `spark` or `forge` or `8790`.
- [ ] **Step 2: Run test to verify failure**
  Run: `pytest tests/test_grounder_pointer.py::test_start_titan_sidecars_dry_run_uses_fleet_lease_titan_only -v`
  Expected: FAIL (`No such file or directory`).
- [ ] **Step 3: Create `scripts/start_titan_sidecars.sh` and add `--grounder-url` support to `bench/eval_cua.py`**
  - `scripts/start_titan_sidecars.sh`:
    - Supports `--dry-run` (prints exact `fleet-lease` + remote launch plan and exits `0`).
    - Launches co-resident on Titan (`400 W` cap assumed, `trap` cleanup kills all 3 child PIDs cleanly on SIGTERM/SIGINT):
      1. `:8000` — `vllm serve /mnt/titan-secondary2/freefall-cua/checkpoints/stage2b_grpo/merged_16bit --served-model-name inkling-2-mini-freefall-s2 --gpu-memory-utilization 0.55 --max-model-len 32768 --reasoning-parser inkling --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'`
      2. `:8001` — `vllm serve ServiceNow/GroundNext-7B-V0 --served-model-name ServiceNow/GroundNext-7B-V0 --gpu-memory-utilization 0.22 --max-model-len 8192` (with env override `GROUNDER_QUANT` e.g. `fp8` if needed)
      3. `:8002` — `gs1 serve --model bigai/GS1-4B --model-name GS1-4B --host 127.0.0.1 --port 8002`
    - Forwards `127.0.0.1:11434 -> 8000`, `8000 -> 8000`, `8001 -> 8001`, `8002 -> 8002`.
  - In `bench/eval_cua.py`, add optional `--grounder-url`, `--grounder-model`, `--grounder-space` (default `pixels`) flags so grounding turns can benchmark `GroundNext-7B-V0` directly on the exact same `ScreenSpot-Pro` (`n=150`) and `ScreenSpot-v2` (`n=150`) splits using `parse_grounding_xy`.
- [ ] **Step 4: Run full Python test suite and commit**
  Run: `pytest --ignore=tests/test_chatgpt_provider.py -q`
  Expected: 100% pass (`exit 0`).
  Commit: `feat(sidecars): add Titan co-resident launcher and GroundNext ScreenSpot-Pro eval hook`

---

## Mac 1 Post-Dispatch Handoff (After Account #2 + Opus 5.5 Review Pass)
*(Account #2 on KodaBox Linux stops after Task 4 + passing Python suite + Opus 5.5 review PASS; Mac 1 Router then executes these hardware-bound steps:)*
1. Fetch `feat/hybrid-sidecar-stack` on Mac 1, run `app/scripts/test.sh` (verify all Swift tests pass) and `make app-stable` → install to `/Applications/Freefall.app`.
2. Ensure `gs1` venv + `ServiceNow/GroundNext-7B-V0` + `bigai/GS1-4B` are installed on Titan, then start `scripts/start_titan_sidecars.sh` via `fleet-lease`.
3. Run live `ScreenSpot-Pro` (`n=150`) eval through `GroundNext-7B-V0` (`:8001`) + 5-run live `FixtureApp` with `--decider gs1:GS1-4B` (`:8002`) + verify Kokoro-82M (`:8772/health` → `ok`).
4. Point `/Applications/Freefall.app` at the full sidecar stack in Drive mode for live testing!
