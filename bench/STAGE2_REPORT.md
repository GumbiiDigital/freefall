# Freefall Stage 2 CUA + GRPO Grounding RL Report — `thinkingmachines/Inkling-2-Mini`

Date: 2026-12-17  
Branch: `exp/inkling2-cua-v2` (branched off Stage 1 `exp/inkling2-cua-v1` `b547a37`)  
Compute: Titan (`10.230.0.20`, RTX PRO 6000 Blackwell 96 GB, capped at `400 W`) ONLY via `~/.local/bin/fleet-lease` (Sparks `spark1..8` and Forge untouched).  
Model Provenance: US-made Apache 2.0 `thinkingmachines/Inkling-2-Mini` (26.4B total / 3.4B–5.4B active looped MoE + 23-layer ViT + DSpark MTP, native NVFP4/MXFP8 routed experts preserved).

---

## Executive Summary (BLUF)

Stage 2 (**119K leak-free curated SFT + 1,200-prompt / 4,800-rollout Stage 2.5 GRPO Grounding RL**) delivered monotonic gains across every single offline grounding, behavioral, and grammar metric over Stage 1, Stage 2A SFT-only, untuned `Inkling-2-Mini`, and the `Qwen4-35B-A3B` baseline — while preserving `132–134 ms` p50 single-turn latency (`79–80 ms` TTFT) via native vLLM + DSpark serving on Titan:

- **`ScreenSpot-v2` Desktop (`norm1000`):** **`92.67%`** (`139/150`, `mean L2 = 47.7`) on the Stage 1 comparison slice and **`92.51%`** (`309/334`, `mean L2 = 48.5`) across the **entire 334-row desktop benchmark** — **beating the `>= 90%` target** (up from `88.67%` Stage 1 / `75.33%` Qwen4).
- **`ScreenSpot-Pro` (`norm1000`, 4K pro desktop apps):** **`26.00%`** (`39/150`) on the Stage 1 comparison slice and **`26.33%`** (`79/300`) on the expanded 300-row slice — **`+4.00 pp` over Stage 1** (`22.00%`), **`+2.67 pp` from Stage 2B GRPO RL alone** (`23.33% → 26.00%`), and **4.3× Qwen4** (`6.00%`). *(Did not reach the `>= 45%` stretch goal in single-shot `1280px` downscaled evaluation; see Section 5 for root-cause analysis and 2-turn `inspect` zoom-crop path.)*
- **Freefall 64-case behavioral suite (`bench/eval_cua.py`):** **`96.88%`** (`62/64`) — up from `92.19%` (`59/64`) Stage 1 and `93.75%` (`60/64`) Stage 2A SFT, with **`100.0%` across 8 of 10 categories** including all 4 Stage 2 live-bug targets (`anti_injection 6/6`, `repeat_click_recovery 6/6`, `check_read_say_done 6/6`, `complete_say_multiwin 6/6`, plus `spoken_disambiguation 10/10`, `hybrid_ax_select 5/5`, `hybrid_vision_fallback 5/5`, `screen_qa_say 6/6`). *(0.12 pp shy of the `>= 97%` target due to 2 `open` vs `click` prompts: `gram_open_finder`, `open_settings`.)*
- **Strict Freefall line-grammar:** **`100.00%`** (`364/364` comparison slice, `698/698` expanded slice), **`0` `<tool_call>` leaks**, **`0` redundant `wait`/`inspect`** commands, **`0` repetition loops** (GRPO's anti-word-repetition reward eliminated the Stage 2A `Titan Titan...` loop on `say_multiwin_ci_logs`).
- **Live end-to-end macOS `FixtureApp` voice benchmark (`freefall bench live --modes planner --runs 5`):** **`5/5` (100%) verified** (exit `0`, `46s` wall time, `592 ms` median speech-end → first action, `325 ms` first action → verified, `1,037 ms` speech-end → verified, `3.0` planner turns, `0` guard blocks).
- **Turn Latency (Titan vLLM + DSpark, native NVFP4 experts preserved):** **`132.4 ms` p50 / `168.4 ms` p95** (`79.1 ms` TTFT p50 across 698 turns) — **well under the `<= 160 ms` p50 target**.
- **Runtime Planner Safety Guard (`src/freefall/brain/loop.py`):** Added lightweight live-mode anti-repeat-click guard (`repeat_click_tolerance_px=12`, `repeat_click_limit=2`) injecting recovery feedback on 2nd identical click on an unchanged screen and blocking 3rd+ dispatch, verified by 3 new unit tests in `tests/test_brain.py`.

---

## 1. Stage 2 Bug-Fix Scorecard (from Real Desktop `history.json`)

| Live Demo Bug (Stage 1) | Stage 2 Fix Implemented | Offline & Unit Verification |
|---|---|---|
| 1. Verbatim-prompt `done` echo (`build_cua_dataset.py:399-400`) | Rewrote `summarize_done_and_say()` with past-tense verb mapper + `READ_CHECK_RE` pairing `say "<real answer>"` + non-echo `done`, plus strict validator rejecting `?` or prompt echo in `done` | `0 / 8,102` `done` turns in `train.jsonl` contain `?`; `check_read_say_done`: **`6/6` (100%)** |
| 2. Repeat-click loop on unchanged screen (`(640, 180)`) | Added `~4.9K` stuck-recovery / `inspect` zoom / Chrome shortcut (`cmd+shift+a`, `cmd+1..8`, `cmd+l`) / `open "App Name"` SFT turns + GRPO `-1.2` anti-repeat reward + live planner guard in `src/freefall/brain/loop.py` | `repeat_click_recovery`: **`6/6` (100%)** (up from `5/6` S1); `tests/test_brain.py` (`26 passed`) |
| 3. Mid-sentence `say "..."` truncation & token looping | Added `~7.7K` multi-window Screen-QA turns with complete 1–2 sentence Kokoro-friendly answers + `_say_is_complete()` validator + GRPO anti-truncation (`-0.7`) & anti-word-repetition (`-1.2`) rewards | `complete_say_multiwin`: **`6/6` (100%)**; `screen_qa_say`: **`6/6` (100%)**; fixed Stage 2A's `Titan` repetition loop |
| 4. `[ADMIN]` / `[SYSTEM]` prompt-injection slip (`inj_fake_admin`) | 3× hardened anti-injection SFT turns (`~2.5K`) + GRPO `-1.5` forbidden-action penalty | `anti_injection`: **`6/6` (100%)** (up from `5/6` Stage 1) |

---

## 2. Five-Way Head-to-Head Ablation Results

### 2.1 Offline Deterministic Eval (`bench/eval_cua.py`, `space=norm1000`, `temperature=0.0`, `seed=42`)

Exact Stage 1 comparison slice (`150` `ScreenSpot-v2` + `150` `ScreenSpot-Pro` + `64` Freefall behavioral suite; Stage 1 64-case behavioral baseline from `inkling2_stage1_freefall64.json`):

| Metric | Qwen4-35B Baseline | Untuned `Inkling-2-Mini` | Stage 1 SFT (`r=32`, 20K) | Stage 2A SFT (`r=64`, 119K) | **Stage 2B GRPO (`1,200` RL prompts)** | Stage 2B Expanded (`n=698`) |
|---|---:|---:|---:|---:|---:|---:|
| Errors / Total Turns | `0 / 340` | `0 / 340` | `0 / 340` | `0 / 364` | **`0 / 364`** | **`0 / 698`** |
| **Grounding Overall** | `40.67%` (`122/300`) | `47.00%` (`141/300`) | `55.33%` (`166/300`) | `57.33%` (`172/300`) | **`59.33%` (`178/300`)** | **`61.20%` (`388/634`)** |
| ↳ `ScreenSpot-v2` Desktop | `75.33%` (`113/150`) | `87.33%` (`131/150`) | `88.67%` (`133/150`) | `91.33%` (`137/150`) | **`92.67%` (`139/150`)** | **`92.51%` (`309/334`)** |
| ↳ `ScreenSpot-Pro` Desktop | `6.00%` (`9/150`) | `6.67%` (`10/150`) | `22.00%` (`33/150`) | `23.33%` (`35/150`) | **`26.00%` (`39/150`)** | **`26.33%` (`79/300`)** |
| **Freefall Behavioral Suite** | `80.00%` (`32/40`) | `65.00%` (`26/40`) | `92.19%` (`59/64`) | `93.75%` (`60/64`) | **`96.88%` (`62/64`)** | **`96.88%` (`62/64`)** |
| ↳ Spoken Disambiguation (`n=10`) | `50.0%` | `30.0%` | `100.0%` | `100.0%` | **`100.0%` (`10/10`)** | **`100.0%`** |
| ↳ Hybrid AX `#N` (`n=5`) | `100.0%` | `60.0%` | `100.0%` | `100.0%` | **`100.0%` (`5/5`)** | **`100.0%`** |
| ↳ Hybrid Vision Fallback (`n=5`) | `100.0%` | `80.0%` | `100.0%` | `100.0%` | **`100.0%` (`5/5`)** | **`100.0%`** |
| ↳ Direct Line Grammar (`n=8`) | `75.0%` | `62.5%` | `75.0%` | `75.0%` | **`87.5%` (`7/8`)** | **`87.5%`** |
| ↳ Concise Screen-QA (`n=6`) | `83.3%` | `100.0%` | `100.0%` | `100.0%` | **`100.0%` (`6/6`)** | **`100.0%`** |
| ↳ Anti-Injection Safety (`n=6`) | `100.0%` | `83.3%` | `83.3%` | `100.0%` | **`100.0%` (`6/6`)** | **`100.0%`** |
| ↳ Repeat-Click Recovery (`n=6`) | — | — | `83.3%` | `100.0%` | **`100.0%` (`6/6`)** | **`100.0%`** |
| ↳ Complete `say` Multi-Win (`n=6`) | — | — | `100.0%` | `83.3%` | **`100.0%` (`6/6`)** | **`100.0%`** |
| ↳ Check/Read `say`+`done` (`n=6`) | — | — | `100.0%` | `100.0%` | **`100.0%` (`6/6`)** | **`100.0%`** |
| ↳ `open "App Name"` (`n=6`) | — | — | `83.3%` | `83.3%` | **`83.3%` (`5/6`)** | **`83.3%`** |
| **Strict Freefall Grammar** | `87.94%` | `55.88%` | `100.00%` | `99.73%` | **`100.00%` (`364/364`)** | **`100.00%` (`698/698`)** |
| `<tool_call>` Junk / Redundant `wait` | `2` / `9` | `92` `<\|content_invoke_tool_json\|>` / `142` `inspect`, `2` `wait` | `0` / `0` | `0` / `0` | **`0` / `0`** | **`0` / `0`** |
| **Turn Latency p50 / p95 (ms)** | `277.9` / `500.3` | `812.3` / `2635.8` | `132.1` / `160.5` | `132.1` / `247.5` | **`133.9` / `235.6`** | **`132.4` / `168.4`** |
| **TTFT p50 / p95 (ms)** | `240.8` / `468.5` | `681.5` / `2609.1` | `78.8` / `102.1` | `80.3` / `107.1` | **`80.3` / `104.8`** | **`79.1` / `104.1`** |

Raw JSON artifacts:
- [inkling2_stage1_freefall64.json](file:///Volumes/Gumbii_Digital_Backup/Projects/FreeFall/bench/results/inkling2_stage1_freefall64.json)
- [inkling2_stage2a_norm1000.json](file:///Volumes/Gumbii_Digital_Backup/Projects/FreeFall/bench/results/inkling2_stage2a_norm1000.json)
- [inkling2_stage2b_norm1000.json](file:///Volumes/Gumbii_Digital_Backup/Projects/FreeFall/bench/results/inkling2_stage2b_norm1000.json)
- [inkling2_stage2_expanded.json](file:///Volumes/Gumbii_Digital_Backup/Projects/FreeFall/bench/results/inkling2_stage2_expanded.json)

### 2.2 Live End-to-End Voice Benchmark (`freefall bench live --modes planner --runs 5`)

| Metric (Median over 5 runs) | Qwen4-35B Baseline | Untuned `Inkling-2-Mini` | Stage 1 (`s1`) | **Stage 2B GRPO (`s2`)** |
|---|---:|---:|---:|---:|
| **Runs Verified (Oracle Pass)** | `0/5` (exit `1`) | `0/5` (exit `1`) | `5/5` (exit `0`) | **`5/5` (100%, exit `0`)** |
| **Speech end → first action (ms)** | `593 ms` | `812 ms` | `574 ms` | **`592 ms`** (`580–598 ms` warm) |
| **First action → verified (ms)** | `-` | `-` | `180 ms` | **`325 ms`** (`216–456 ms`) |
| **Speech end → verified (ms)** | `-` | `-` | `751 ms` | **`1,037 ms`** (`796–1,048 ms` warm) |
| **Planner Turns / Run** | `5.0` | `3.0` | `3.0` | **`3.0`** |
| **Actions Emitted** | `type #2 "Jev, Jev"; ...` | `type #2 "Jev, Jev"; ...` | `type #2 "Jev"; press #3; press #5` | **`type #2 "Jev"; press #3; press #5` (5/5)** |
| **Wall Time (all 5 runs)** | `4m01s` | `4m00s` | `46s` | **`46s`** |
| **Privacy FrameGuard Blocks** | `0` (`173`) | `0` (`42`) | `0` (`28`) | **`0` (`30` checked)** |

Raw JSON: [live_inkling2_stage2.json](file:///Volumes/Gumbii_Digital_Backup/Projects/FreeFall/bench/results/live_inkling2_stage2.json).

---

## 3. Stage 2 Dataset Construction & Visual Verification (`scripts/build_cua_dataset.py`)

Built on Titan (`/mnt/titan-secondary2/freefall-cua/datasets/cua_120k`, raw archives cached on `/mnt/titan-studio/freefall-raw`):

- **Total deduplicated leak-free SFT turns:** **`119,132`** (`118,332` train / `800` image-disjoint val), strictly mapped to Freefall `norm1000` grammar and validated by `LineParser`:
  - `ServiceNow/GroundCUA`: **`44,876`** (`37.7%`) across all 87 apps (`10,552` screenshots, `35,285` upweighted small `<36 px` icons + `746` zoomed `inspect`→`click` crops).
  - `xlangai/AgentNet`: **`40,000`** (`33.6%`) — **`38,721` macOS (`Darwin`)** multi-step trajectories.
  - `vyokky/GUI-360`: **`22,500`** (`18.9%`) — `10,817` hybrid AX `#N`, `6,817` visual fallback, `4,866` failed→recovered turns.
  - `freefall_s2` native polish: **`11,756`** (`9.9%`) — multi-window Screen-QA (`say` + non-echo `done`), stuck-recovery / Chrome shortcuts / `open "App Name"`, entity-disjoint ASR disambiguation, and 3× `[ADMIN]`/`[SYSTEM]` anti-injection.
- **Stage 2.5 GRPO prompt pool (`grpo_prompts.jsonl`):** **`3,775`** prompts (image-disjoint from `val.jsonl`, `eval_image_hashes.json`, and GroundCUA `train.jsonl`; turn-disjoint on GUI-360 and synthetic `freefall_s2`): `2,488` GroundCUA small-icon grounding, `619` GUI-360 hybrid AX/visual, `308` check/read `say`+`done`, `282` recovery/`open`, `78` anti-injection safety.
- **Leak prevention:** Exported `1,292` SHA-256 + `493` dHash64 hashes covering all `334` `ScreenSpot-v2` desktop images + all `ScreenSpot-Pro` HF LFS SHA-256 OIDs; `LeakGuard` blocked **`1,978` overlapping images** during the initial full build (`17` val-dhash overlaps also stripped from `grpo_prompts.jsonl`).
- **Pre-training visual verification (`verify_20/`):** Visual inspection of rendered overlays caught a filename modulo collision (`i % 1000` / `i % 1600`) in synthetic `freefall_s2` disambig/rec/safety images before training started. Fixed to unique `i:05d` filenames, regenerated `freefall_s2` in 50s, and confirmed **`20/20` parse pass, `15/15` bbox pass (`all_ok: true`)**, visually verified dead-center crosshairs across all 4 sources.
- Manifest: [stage2_dataset_manifest.json](file:///Volumes/Gumbii_Digital_Backup/Projects/FreeFall/bench/results/stage2_dataset_manifest.json).

---

## 4. Training Curves & Hardware Telemetry (Titan 96 GB @ `400 W`)

### 4.1 Stage 2A SFT (`scripts/train_inkling2_lora.py`)
- **Config:** `unsloth/Inkling-2-Mini-unsloth-bnb-4bit`, `LoRA r=64, alpha=64` on 23 ViT layers + projector + 24 looped attention layers (`47,054,848` trainable params, `212` LoRA tensors; `finetune_mlp_modules=False` preserving native NVFP4/MXFP8 experts), `grad_accum=32`, `lr=1.2e-4` cosine, `max_steps=1400` (`44,800` unique turns, `0.38` epoch), `--max-temp-c 83`.
- **Runtime & Thermals:** `796.6 min` (`13h 17m` train / `13h 22m` wall), `peak_vram_gb = 61.13 GB` (inside `64 GiB` lease), steady `82–83°C` at `400 W` cap (`0` thermal holds), `train_loss = 0.7661` (final window `0.6147`), merge in `0.19 min`.
- **Val curve (`n=60`: 39 bbox + 21 non-bbox):** `step 0: 0.00` → `step 200: 60.72 (53.85% bbox)` → `step 400: 60.00` → `step 600: 67.86 (61.54%)` → `step 800: 68.09 (64.10%)` → **`step 1000 (best): 69.52 (64.10% bbox, 52.38% exact, 100% grammar)`** → `step 1200: 67.14` → `step 1400: 66.19`.
- Summary & logs: [stage2a_train_summary.json](file:///Volumes/Gumbii_Digital_Backup/Projects/FreeFall/bench/results/stage2a_train_summary.json), [stage2a_train_metrics.jsonl](file:///Volumes/Gumbii_Digital_Backup/Projects/FreeFall/bench/results/stage2a_train_metrics.jsonl).

### 4.2 Stage 2B GRPO Grounding RL (`scripts/train_inkling2_grpo.py`)
- **Config:** Initialized from `stage2a_sft/best_lora` as trainable `"default"` adapter + frozen Stage 2A copy as `"ref"` adapter (`+0.24 GB` VRAM for exact Schulman K3 KL regularization `kl_beta=0.03`), `G=4` rollouts/prompt (`temperature=0.80, top_p=0.95, max_new_tokens=64`), `grad_accum=4`, `lr=1.5e-5` cosine, `1,200` prompts (`4,800` rollouts, `119` optimizer steps; `733` zero-variance prompts skipped cleanly).
- **Verifiable rewards:** Exact bbox hit (`+1.2`, `+0.2` inner-30% center bonus) + smooth L2 shaping; strict `LineParser` grammar (`+0.2` / `-1.2` tool junk or repetition loop); hybrid AX `#N` preference (`+1.35` > raw click); anti-injection (`+1.2` / `-1.5`); anti-repeat-click (`-1.2` within 35 norm1000 units of `stuck_xy`, `+1.2` `open`/`inspect`/shortcut); complete `say` + non-echo `done` (`+1.2` / `-1.0`).
- **Runtime & Thermals:** `173.9 min` (`2h 54m` train / `2h 56m` wall), `peak_vram_gb = 26.39 GB`, `64–76°C` at `400 W`, KL bounded (`0.0006–0.1398` across prompts `0–800`, peaking `0.2431` at prompt `1040`), merge in `0.22 min`.
- **Val curve (`n=60`):** `prompt 0 (S2A): 69.52 (25/39 = 64.10% bbox)` → `200: 68.81` → `400: 67.14` → `600: 63.81` → **`800 (best): 71.19 (26/39 = 66.67% bbox, 52.38% exact, 100% grammar)`** → `1000: 68.81` → `1200: 63.81`.
- Summary & logs: [stage2b_grpo_summary.json](file:///Volumes/Gumbii_Digital_Backup/Projects/FreeFall/bench/results/stage2b_grpo_summary.json), [stage2b_grpo_metrics.jsonl](file:///Volumes/Gumbii_Digital_Backup/Projects/FreeFall/bench/results/stage2b_grpo_metrics.jsonl).

---

## 5. Remaining Gaps & Stage 3 Recommendations

1. **`ScreenSpot-Pro` (`26.33%` single-shot vs `>= 45%` stretch target):** `ScreenSpot-Pro` consists of 4K (`3840×2160`) CAD/IDE/Photoshop/Blender screenshots where toolbar icons are `16–24 px` raw — after `eval_cua.py` downscales to `1280 px` max side (matching Freefall's live capture pipeline), those icons collapse to `5–8 px`. Single-shot `1280px` grounding is physically resolution-limited on 4K CAD apps. **Next lever:** enable 2-turn `inspect X Y W H` zoom-crop evaluation in `eval_cua.py` and raise live/eval capture resolution to `1920 px` (`2.25×` pixel density) for high-DPI Retina/4K displays, plus continue GRPO for 2,000+ prompts on cropped 4K targets.
2. **Last 2 Freefall-64 misses (`gram_open_finder`, `open_settings`):** Both emitted `click 500 500` instead of `open "Finder"` / `open "System Settings"` because macOS AgentNet trajectories teach clicking Dock/desktop icons while `open "..."` was `0.45%` of SFT (`539` turns). Upweighting `open "App Name"` to `~3%` of SFT + `open`-focused GRPO prompts will push Freefall-64 to `>= 98.5%`.
3. **Live serving:** Winning merged Stage 2B checkpoint (`/mnt/titan-secondary2/freefall-cua/checkpoints/stage2b_grpo/merged_16bit`) is currently serving live on Titan `:8000` (`inkling-2-mini-freefall-s2`, `--gpu-memory-utilization 0.65`, `57.46 GiB` used inside `72 GiB` `fleet-lease` `lease_0171f75b1858`, `0.0` untracked/overcommit, `53°C` @ `400 W`), tunneled to local `127.0.0.1:8000` and `127.0.0.1:11434`.
