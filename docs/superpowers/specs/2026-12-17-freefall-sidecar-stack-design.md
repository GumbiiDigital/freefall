# Freefall Hybrid Modular Sidecar Stack — Design Doc

Date: 2026-12-17  
Status: Draft (awaiting owner approval)  
Repo: `/Volumes/Gumbii_Digital_Backup/Projects/FreeFall`  
Branch plan: `feat/hybrid-sidecar-stack` (branched from `exp/inkling2-cua-v2` / `main`)

---

## 1. Intent & Why

Live desktop testing of `inkling-2-mini-freefall-s2` proved our US-made Apache 2.0 planner is fast (`132 ms` p50, `79 ms` TTFT) and strong on standard desktop workflows (`92.7%` ScreenSpot-v2, `96.9%` Freefall behavioral suite, `100%` grammar, `5/5` live voice `FixtureApp`), **but** its native `640×640` (`256`-token) vision bottleneck limits tiny 4K UI targeting (`26.3%` on ScreenSpot-Pro), Freefall's local heuristic decider (`--decider local`) has no calibrated semantic verification for `step_done` / `needs_replan` / safety risk, and local Kokoro-82M TTS collided with an unrelated process on `:8767`.

Instead of forcing one monolithic model to solve speech, 4K vision grounding, fast calibrated verification, and multi-step planning, we wire Freefall's native modular sidecar lanes into a **4-sidecar architecture** running 100% locally across **Mac Studio (M3 Ultra, 256 GB)** and **Titan (RTX PRO 6000 Blackwell, 96 GB @ `400 W`) ONLY** — leaving **Sparks (`spark1..8`) and Forge completely untouched**.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
1. **High-res 4K clicking (`ScreenSpot-Pro >= 50%`):** Plug **`ServiceNow/GroundNext-7B-V0`** (`52.9%` ScreenSpot-Pro, `67.7%` OSWorld-G, native `Qwen2.5-VL-7B` on vLLM) into Freefall's `src/freefall/point/` pointer lane, usable in **both Drive mode (full screen) and Private mode**, plus an optional 1:1 native-res crop fallback.
2. **Fast calibrated System-One verification (`~15–25 ms`):** Plug **`bigai/GS1-4B`** (Apache 2.0, `POST /v1/systemone`, `97.5%` BFCL, `87.5` Tools & Automation, `68.97` Decision Index) directly into Freefall's existing `src/freefall/decide/jev.py` (`--decider gs1:GS1-4B`) with loopback zero-API-key support and text/AX-state formatting (avoiding image rejection on GS1's text API).
3. **Collision-free Mac Studio voice sidecars:** Keep on-device `Parakeet MLX` STT + move local `Kokoro-82M` TTS off contested `:8767` to configurable port `port + 7` (`:8772` default, `FREEFALL_TTS_PORT` override) in both Python brain and Swift `Freefall.app`.
4. **Co-resident single-card Titan deployment:** Run all three GPU services (`inkling-2-mini-freefall-s2` on `:8000`, `GroundNext-7B-V0` on `:8001`, `GS1-4B` on `:8002`) under a single `fleet-lease` on Titan (`~78–85 GiB` / `96 GiB`, `400 W` cap) tunneled cleanly over `titan-fabric` SSH to `127.0.0.1:11434/8000`, `:8001`, and `:8002`.
5. **Measured proof:** Verify end-to-end on `bench/eval_cua.py` (`ScreenSpot-Pro` before vs. after pointer sidecar), `freefall bench live --runs 5` (with `GS1-4B` decider), Python `pytest`, Swift `./scripts/test.sh`, and live Drive-mode macOS testing.

### Non-Goals
- No cloud API keys or external inference endpoints.
- No workloads on `spark1..8` or killing untracked workloads on `forge`.
- No monolithic audio+vision omni-model retraining in this milestone.

### Anti-Goals
- Adding >300 ms latency to routine AX `#N` or simple `say` turns (the 4K pointer sidecar only fires on `point "..."` or low-res coordinate refinement, never on `press #N` or `say`).
- Pushing directly to `main` or leaving `/Applications/Freefall.app` broken between steps.

---

## 3. Approaches Considered

1. **Approach 1 — 100% US/Western Full Sidecar Stack:** `Inkling-2-Mini-S2` + `GroundNext-7B` / `GUI-Actor-7B` + custom US calibrated decider (`Gemma-4-E2B` / `Inkling` logprobs). *Tradeoff:* Requires building & calibrating a custom decider from scratch.
2. **Approach 2 — Hybrid Full Sidecar Stack (PICKED by owner):**
   - **Planner (US, Apache 2.0):** `inkling-2-mini-freefall-s2` (Titan `:8000`, ~52 GB VRAM with `--gpu-memory-utilization 0.55`).
   - **4K Pointer (Apache 2.0):** `ServiceNow/GroundNext-7B-V0` (Titan `:8001`, ~17 GB BF16 or ~10 GB FP8 on vLLM; beats `GUI-Actor-7B` `44.6%` and `UI-TARS-72B` `38.1%` at **`52.9%`** ScreenSpot-Pro with native vLLM serving).
   - **System-One Decider (Apache 2.0, local-only):** `bigai/GS1-4B` (Titan `:8002`, ~9.4 GB BF16, `POST /v1/systemone`). Picked `4B` over `0.8B` (`56.12` → `68.97` Decision Index, `90.4%` → `97.5%` BFCL, `+16.7 pts` ANLI) and over `9B` (`70.45`, only `+1.48` pts for 2.2× VRAM).
   - **Voice (Mac Studio):** `Parakeet MLX` STT + `Kokoro-82M` TTS (`:8772`).
3. **Approach 3 — Lean Crop-Only Sidecar:** Reuse `Inkling-2-Mini-S2` twice on a 1:1 `640×640` crop without a dedicated 4K pointer or GS1 decider. *Tradeoff:* Lowest VRAM, but misses GroundNext's native high-res grounding and GS1's calibrated `step_done`/safety verification.

---

## 4. Architecture & Interfaces

```text
Mac Studio (256 GB M3 Ultra)                          Titan (96 GB RTX PRO 6000 @ 400 W, fleet-lease)
┌─────────────────────────────────────────┐           ┌────────────────────────────────────────────────┐
│ Freefall.app (Drive mode, Start+L-Alt)  │           │                                                │
│   ├─ Mic ─► Parakeet MLX STT (~60 ms)   │           │  :8000  vLLM inkling-2-mini-freefall-s2 (~52G) │
│   ├─ Voice ◄─ Kokoro-82M TTS (:8772)    │◄──SSH────►│  :8001  vLLM GroundNext-7B-V0 4K Pointer (~17G)│
│   └─ Brain (ws://127.0.0.1:8765)        │  tunnels  │  :8002  GS1-4B System-One Decider (~9.4G)      │
│        ├─ Planner ─► :11434 / :8000     │           │         (Total ~78-85 GB / 96 GB, 0 Sparks)    │
│        ├─ Pointer ─► :8001 (4K click)   │           └────────────────────────────────────────────────┘
│        └─ Decider ─► :8002 (/systemone) │
└─────────────────────────────────────────┘
```

### Component Contracts

1. **Local Kokoro Port Fix (`src/freefall/server/__init__.py`, `src/freefall/audio/tts.py`, `app/Sources/FreefallClient/Speech.swift`):**
   - Default local Kokoro port = `int(os.environ.get("FREEFALL_TTS_PORT") or (port + 7))` → `8772` for default brain port `8765` (never `:8790`, avoids `:8767` collision).
   - `Speech.swift` computes Kokoro endpoint dynamically from `brainURL` port (`port + 7`, defaulting to `http://127.0.0.1:8772/v1/audio/speech`).
2. **Local `GS1` Decider Adapter (`src/freefall/decide/gs1.py` + registry entry `gs1` in `src/freefall/decide/__init__.py`):**
   - Registers `gs1` (`--decider gs1:GS1-4B` or `gs1:http://127.0.0.1:8002/v1:GS1-4B`, default base URL `FREEFALL_GS1_URL` or `http://127.0.0.1:8002/v1`).
   - Sends `POST /v1/systemone` with `{model, state, questions}` matching `GS1`'s exact `Choice` / `Noul` / `Score` schema, **zero API key required on loopback**, and serializes state cleanly as concise text/AX/action history (since released `GS1-4B` is text-state; gracefully falls back to `local` heuristic if `:8002` is unreachable so Freefall never blocks).
3. **High-Res 4K Vision Pointer Sidecar (`src/freefall/point/grounder.py` + registry `grounder` in `src/freefall/point/__init__.py`):**
   - Implements the existing `Pointer` protocol (`point(instruction, *, frames, dispatch, should_stop) -> PointResult`).
   - Calls `ServiceNow/GroundNext-7B-V0` on `http://127.0.0.1:8001/v1/chat/completions` with the **full-resolution frame** (not 640px downscaled!) using GroundNext's native grounding prompt/tool format, parses exact `(x, y)` coordinates back to frame pixels, and dispatches `click X Y` / `double X Y` / `right click` through the standard safety gate!
   - **Important integration detail (my call):** Enable the `grounder` pointer lane in **both Drive mode (full screen) and Private mode** (unlike `dexter`, which restricts to Private mode), AND add an automatic **click-refinement / `point` routing hook** so even if `Inkling-2-Mini-S2` (trained in Stage 2 without `point "..."` examples yet) emits a raw `click X Y` on a high-res display OR emits `point "..."`, we can evaluate both modes cleanly—plus optionally feed `GroundNext` on `bench/eval_cua.py` `ScreenSpot-Pro` to prove the `+25 pp` 4K jump!
4. **Titan Co-Resident Stack Script (`scripts/start_titan_sidecars.sh`):**
   - Single `fleet-lease` wrapper (`--box titan --pool cuda --ram-gib 84 --project freefall`) launching all 3 services cleanly with health checks (`/v1/models` on `:8000` & `:8001`, `/v1/models` or `/v1/systemone` on `:8002`) and SSH tunnels (`11434 -> 8000`, `8000 -> 8000`, `8001 -> 8001`, `8002 -> 8002`).
   - Includes a clean VRAM budget check (`vllm` `--gpu-memory-utilization 0.55` for `Inkling-2-Mini-S2`, `--gpu-memory-utilization 0.22` or FP8 for `GroundNext-7B-V0`, BF16 + CUDA graph for `GS1-4B`).
   - **Open call left to builder/verify on Titan:** Whether `GroundNext-7B-V0` runs best in BF16 (`~17 GB`, `0.22` util) vs `--quantization fp8` (`~10 GB`, `0.15` util) on Titan's RTX PRO 6000 alongside `Inkling-2-Mini-S2` (`0.55` util) — verify zero OOM and `<200 ms` p50 live on Titan before finalizing flags.

---

## 5. Verification Plan

1. **Unit tests (local, mocked HTTP):**
   - `pytest tests/test_kokoro_tts.py tests/test_gs1_decider.py tests/test_grounder_pointer.py tests/test_server.py` → `exit 0`.
   - `app/scripts/test.sh` → all Swift tests pass (`exit 0`), including dynamic Kokoro port `:8772`.
2. **Titan stack smoke & VRAM/thermal check:**
   - All 3 endpoints healthy on `127.0.0.1:8000` (`inkling-2-mini-freefall-s2`), `:8001` (`GroundNext-7B-V0`), `:8002` (`GS1-4B`), total Titan VRAM `< 90 GiB` @ `400 W` cap, zero Sparks/Forge touched.
3. **Hard Benchmark Proof (`bench/results/sidecar_eval.json`):**
   - `ScreenSpot-Pro` (`n=150`): prove jump from `26.0%` (`Inkling-2-Mini-S2` solo) → **`>= 50%`** with `GroundNext-7B-V0` pointer sidecar!
   - `freefall bench live --modes planner --runs 5 --planner vllm:inkling-2-mini-freefall-s2 --decider gs1:GS1-4B`: prove **`5/5`** pass rate + measure exact `GS1-4B` decider ms/call.
4. **Live macOS App Proof:**
   - Rebuild & install `/Applications/Freefall.app` (`make app-stable`), verify `GET http://127.0.0.1:8772/health` → `ok` (Kokoro back online!), Drive mode active, and ready for owner's live Chrome/email test!
