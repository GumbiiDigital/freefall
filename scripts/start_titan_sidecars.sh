#!/usr/bin/env bash
# Launch Freefall's 3 co-resident GPU sidecars on Titan (10.230.0.20, 96 GB RTX PRO 6000 @ 400 W cap)
# under a single atomic fleet-lease with SSH port forwards to Mac Studio loopback.
set -euo pipefail

DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --dry-run)
      DRY_RUN=1
      ;;
    -h|--help)
      cat <<'USAGE'
Usage: scripts/start_titan_sidecars.sh [--dry-run]

Launches co-resident Freefall GPU sidecars on Titan via fleet-lease and forwards:
  127.0.0.1:11434 -> Titan :8000 (Ollama-compat alias for Inkling-2-Mini-S2)
  127.0.0.1:8000  -> Titan :8000 (inkling-2-mini-freefall-s2 planner)
  127.0.0.1:8001  -> Titan :8001 (ServiceNow/GroundNext-7B-V0 4K pointer)
  127.0.0.1:8002  -> Titan :8002 (bigai/GS1-4B System-One decider)
USAGE
      exit 0
      ;;
    *)
      echo "error: unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

FLEET_LEASE="${FLEET_LEASE:-$HOME/.local/bin/fleet-lease}"
TITAN_HOST="${TITAN_HOST:-titan-fabric}"
TITAN_RAM_GIB="${TITAN_RAM_GIB:-84}"
TITAN_TTL="${TITAN_TTL:-14400}"

TITAN_WORK="${TITAN_WORK:-/mnt/titan-secondary2/freefall-cua}"
HF_HOME_REMOTE="${HF_HOME_REMOTE:-$TITAN_WORK/hf_cache}"
VLLM_BIN="${VLLM_BIN:-$TITAN_WORK/vllm-venv/bin/vllm}"
GS1_BIN="${GS1_BIN:-$TITAN_WORK/gs1-venv/bin/gs1}"

PLANNER_MODEL_PATH="${PLANNER_MODEL_PATH:-$TITAN_WORK/checkpoints/stage2b_grpo/merged_16bit}"
PLANNER_NAME="${PLANNER_NAME:-inkling-2-mini-freefall-s2}"
PLANNER_PORT="${PLANNER_PORT:-8000}"
PLANNER_UTIL="${PLANNER_UTIL:-0.55}"

GROUNDER_MODEL="${GROUNDER_MODEL:-ServiceNow/GroundNext-7B-V0}"
GROUNDER_PORT="${GROUNDER_PORT:-8001}"
GROUNDER_UTIL="${GROUNDER_UTIL:-0.22}"
GROUNDER_MAX_LEN="${GROUNDER_MAX_LEN:-12288}"
GROUNDER_QUANT="${GROUNDER_QUANT:-}"

GS1_MODEL="${GS1_MODEL:-bigai/GS1-4B}"
GS1_NAME="${GS1_NAME:-GS1-4B}"
GS1_PORT="${GS1_PORT:-8002}"

OLLAMA_COMPAT_PORT="${OLLAMA_COMPAT_PORT:-11434}"

QUANT_FLAG=""
if [[ -n "$GROUNDER_QUANT" ]]; then
  QUANT_FLAG="--quantization $GROUNDER_QUANT"
fi

PLANNER_CMD="$VLLM_BIN serve $PLANNER_MODEL_PATH --served-model-name $PLANNER_NAME --host 127.0.0.1 --port $PLANNER_PORT --gpu-memory-utilization $PLANNER_UTIL --max-model-len 32768 --reasoning-parser inkling --speculative-config '{\"method\":\"dspark\",\"num_speculative_tokens\":7,\"draft_sample_method\":\"probabilistic\"}'"
GROUNDER_CMD="$VLLM_BIN serve $GROUNDER_MODEL --served-model-name $GROUNDER_MODEL --host 127.0.0.1 --port $GROUNDER_PORT --gpu-memory-utilization $GROUNDER_UTIL --max-model-len $GROUNDER_MAX_LEN $QUANT_FLAG"
GS1_CMD="$GS1_BIN serve --model $GS1_MODEL --model-name $GS1_NAME --host 127.0.0.1 --port $GS1_PORT --precision bf16"

REMOTE_SCRIPT=$(cat <<EOF
set -euo pipefail
export HF_HOME="$HF_HOME_REMOTE"
export HUGGINGFACE_HUB_CACHE="$HF_HOME_REMOTE/hub"
export TMPDIR="$TITAN_WORK/tmp"
mkdir -p "$HF_HOME_REMOTE" "$TITAN_WORK/tmp" "$TITAN_WORK/logs"

PIDS=()
cleanup() {
  for pid in "\${PIDS[@]:-}"; do
    kill "\$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM HUP

$PLANNER_CMD >"$TITAN_WORK/logs/sidecar_planner.log" 2>&1 &
PIDS+=(\$!)

$GROUNDER_CMD >"$TITAN_WORK/logs/sidecar_grounder.log" 2>&1 &
PIDS+=(\$!)

$GS1_CMD >"$TITAN_WORK/logs/sidecar_gs1.log" 2>&1 &
PIDS+=(\$!)

wait_health() {
  local port="\$1"
  local path="\$2"
  local label="\$3"
  for _ in \$(seq 1 120); do
    if curl -fsS "http://127.0.0.1:\${port}\${path}" >/dev/null 2>&1; then
      echo "[titan] healthy: \${label} on :\${port}\${path}"
      return 0
    fi
    sleep 2
  done
  echo "error: service \${label} on :\${port}\${path} failed health check" >&2
  return 1
}

wait_health $PLANNER_PORT /v1/models "$PLANNER_NAME"
wait_health $GROUNDER_PORT /v1/models "$GROUNDER_MODEL"
wait_health $GS1_PORT /v1/models "$GS1_NAME"
echo "[titan] all 3 Freefall sidecars ready (ports $PLANNER_PORT, $GROUNDER_PORT, $GS1_PORT)"
wait -n
EOF
)

SSH_CMD=(
  ssh -tt
  -o ExitOnForwardFailure=yes
  -o ServerAliveInterval=15
  -o ServerAliveCountMax=3
  -L "127.0.0.1:${OLLAMA_COMPAT_PORT}:127.0.0.1:${PLANNER_PORT}"
  -L "127.0.0.1:${PLANNER_PORT}:127.0.0.1:${PLANNER_PORT}"
  -L "127.0.0.1:${GROUNDER_PORT}:127.0.0.1:${GROUNDER_PORT}"
  -L "127.0.0.1:${GS1_PORT}:127.0.0.1:${GS1_PORT}"
  "$TITAN_HOST"
  "bash -lc $(printf '%q' "$REMOTE_SCRIPT")"
)

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[dry-run] fleet-lease command:"
  echo "  $FLEET_LEASE run --wait --project freefall --ram-gib $TITAN_RAM_GIB --pool cuda --box titan --priority P1 --ttl $TITAN_TTL -- ssh -tt -L 127.0.0.1:${OLLAMA_COMPAT_PORT}:127.0.0.1:${PLANNER_PORT} -L 127.0.0.1:${PLANNER_PORT}:127.0.0.1:${PLANNER_PORT} -L 127.0.0.1:${GROUNDER_PORT}:127.0.0.1:${GROUNDER_PORT} -L 127.0.0.1:${GS1_PORT}:127.0.0.1:${GS1_PORT} $TITAN_HOST ..."
  echo "[dry-run] HF_HOME=$HF_HOME_REMOTE"
  echo "[dry-run] Titan co-resident sidecar plan (96 GB RTX PRO 6000, 400 W cap):"
  echo "  1. :$PLANNER_PORT ($OLLAMA_COMPAT_PORT tunnel) -> $PLANNER_CMD"
  echo "  2. :$GROUNDER_PORT -> $GROUNDER_CMD"
  echo "  3. :$GS1_PORT -> $GS1_CMD"
  exit 0
fi

if [[ ! -x "$FLEET_LEASE" ]]; then
  echo "error: fleet-lease not found or not executable at $FLEET_LEASE" >&2
  exit 1
fi

exec "$FLEET_LEASE" run --wait --project freefall --ram-gib "$TITAN_RAM_GIB" --pool cuda --box titan --priority P1 --ttl "$TITAN_TTL" -- "${SSH_CMD[@]}"
