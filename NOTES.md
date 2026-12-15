# FreeFall — Architecture & Collaboration Notes

## Idea: Dark Bloom macOS Sandboxes + Voice-Driven Mac via Freefall
*Captured 2026-12-15*

### Concept
- Split high-RAM Apple Silicon Mac Studios (M3 Ultra / M5 Ultra, 256–512 GB) into isolated macOS sandboxes (e.g., via Dark Bloom + open-source Apple Virtualization tooling) and install **Freefall** inside each sandbox so end users get a hosted, working Mac they can control by talking to it.

### Key Architecture Notes & Constraints
1. **Apple's 2-macOS-VM-per-host limit (critical constraint):**
   - Open-source Apple Silicon macOS VM tools (**Tart** by Cirrus Labs, **Lume** by Cua, **UTM**) all use Apple's native `Virtualization.framework` (fast, near-native Metal/display, instant APFS copy-on-write clones/resets).
   - Both `Virtualization.framework` and the macOS EULA enforce a **hard cap of 2 simultaneous macOS guest VMs per physical Mac host** (so a 4-way split on one Mac Studio is blocked for macOS guests; 2× macOS VMs per Mac Studio is supported, leaving the remaining unified RAM available to co-host the local vision/voice model on the same box).
   - Linux VMs have **no** 2-VM cap on Apple Silicon (and Freefall's `clients/` monorepo already includes a Linux client target, `freefall-linux`).
2. **Freefall fits the sandbox model natively:**
   - Freefall separates the **client** (`Freefall.app` / headless `freefall-client` inside the sandbox doing ScreenCaptureKit + Accessibility + input injection) from the **brain** (`freefall serve` over WebSocket + shared local/GPU VLM inference).
   - Multiple sandboxes can share a centralized inference tier (e.g., TensorFold / vLLM / MLX) while each sandbox stays isolated.
3. **Things to validate when prototyping:**
   - Virtual display + `ScreenCaptureKit` + Accessibility permissions pre-baked into the golden macOS VM image (e.g., Tart/Lume template).
   - Browser-to-sandbox audio streaming (WebRTC/WebSocket mic stream directly into the brain's STT/Live pipeline, rather than physical CoreAudio input).
   - Security / multi-tenant isolation (Freefall safety gate, ephemeral VM reset on session end, per-tenant WebSocket auth).
