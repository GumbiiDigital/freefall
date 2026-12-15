# Local-First Freefall + Parakeet STT Design

**Date:** 2026-12-15  
**Status:** Approved  
**Repo:** `GumbiiDigital/freefall` (private, `upstream` → `https://github.com/walidboulanouar/freefall`), workspace `/Volumes/Gumbii_Digital_Backup/Projects/FreeFall`

## Intent
Own a private, 100% local-first Freefall repo with zero API-key requirements or API-key UI, local Apple Silicon Parakeet push-to-talk speech-to-text, and first-class local/fleet vision model settings (e.g., `Qwen4-35B-A3B-FITQ-4.00bpw` on Titan over SSH tunnel), while keeping reusable additions (`parakeet:` STT, tool-call tag stripping, local base URL setting) modular for upstream PRs.

## Constraints
- Private GitHub repo `GumbiiDigital/freefall` (never push directly to `main`; use feature branches + PRs).
- Preserve `/Volumes/Gumbii_Digital_Backup/Projects/FreeFall/NOTES.md`.
- Python 3.11+ (`.venv`), macOS 14+, Swift Command Line Tools (`make app-stable` for persistent macOS permissions across rebuilds).
- Zero API keys required at runtime or shown in `Freefall.app` UI.
- Keep upstream Python provider modules intact on disk for clean upstream merges.

## Approaches Considered
1. **In-brain `parakeet-mlx` (Selected):** Native `parakeet:<model>` adapter in `src/freefall/audio/stt.py` using `parakeet-mlx` (default `mlx-community/parakeet-tdt-0.6b-v3`) with module-level model caching. Works uniformly across `Freefall.app`, CLI, and MCP; keeps Swift CLT builds fast; cleanly PR-able upstream.
2. **Swift `FluidAudio` CoreML (Deferred):** Reuses VoiceInk's CoreML weights on disk, but adds Swift/CoreML SPM complexity to `app/Package.swift` and leaves CLI/MCP without local Parakeet.

## Design Summary
1. **Repo bootstrap:** Create private `GumbiiDigital/freefall`, seed `main` from `walidboulanouar/freefall`, keep `upstream` remote, preserve `NOTES.md`, branch `feat/local-first-parakeet`.
2. **Parakeet STT (`src/freefall/audio/stt.py` + `pyproject.toml`):** Add `ParakeetSTT` for `parakeet:<model>` (default `mlx-community/parakeet-tdt-0.6b-v3`), resample 24 kHz int16 PCM to the model's sample rate (or pass temporary WAV), cache loaded model by model ID, offload transcription via `asyncio.to_thread` so the WebSocket loop never blocks, and add optional extra `parakeet` (`parakeet-mlx`).
3. **Local-first Python defaults & Qwen4 cleanup (`src/freefall/config.py`, `src/freefall/commands.py`):**
   - Default `provider = "ollama:Qwen4-35B-A3B-FITQ-4.00bpw"`, `decider = "local"`, `stt = "parakeet:mlx-community/parakeet-tdt-0.6b-v3"`.
   - Strip stray `<tool_call>` / `</tool_call>` tokens in command parsing (`LineParser` / `parse_line`) without breaking quoted user text.
4. **Local-only `Freefall.app` UI (`BrainLaunch.swift`, `BrainProcess.swift`, `AppState.swift`, `SettingsView.swift`, `OnboardingView.swift`):**
   - Offer only `Local` (`ollama`, default `Qwen4-35B-A3B-FITQ-4.00bpw`) and `Demo` (`fake:demo`) in `BrainLaunch.providers`; no `keyAccount` entries.
   - Remove `API keys` Keychain UI, `ChatGPTPlanRow`, and OpenAI cloud TTS option (keep `On this Mac` system speech).
   - Add a **Local server URL** setting (default `http://localhost:11434/v1`) passed to the spawned brain via `FREEFALL_OLLAMA_BASE_URL` (included in restart fingerprint) plus an explicit **Apply & Restart Brain** action (and `onSubmit`) so model/URL edits always take effect.
   - Build with `make app-stable` and verify both Python + Swift test suites and a live push-to-talk + dry-run test.
