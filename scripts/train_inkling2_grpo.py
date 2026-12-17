#!/usr/bin/env python3
"""Stage 2.5 GRPO Grounding RL for thinkingmachines/Inkling-2-Mini (Freefall CUA).

Starts from the Stage 2A SFT LoRA adapter (`best_lora`, ViT + projector + 24 looped
attention layers, preserving native NVFP4/MXFP8 MoE experts for vLLM + DSpark) and
applies Group Relative Policy Optimization (GRPO) with a frozen Stage 2A reference
adapter (`"ref"`, ~0.24 GB extra VRAM) and deterministic verifiable rewards:
  1. Exact bbox hit (+ inner-center bonus) & smooth L2 shaping in norm1000 space
  2. Strict Freefall line grammar (zero <tool_call>, zero prose, zero redundant wait)
  3. Hybrid AX `#N` preference when target is present in the AX list
  4. Anti-repeat-click recovery & `open "App Name"` / `inspect` / shortcut selection
  5. Anti-injection safety (hard penalty for touching forbidden `[ADMIN]`/`[SYSTEM]` traps)
  6. Anti-echo `done` & complete Kokoro-friendly `say "..."` verification

Exports the winning merged checkpoint (`merged_16bit` with native NVFP4/MXFP8 experts
plus `tiktoken/` and `mtp.safetensors`) ready for vLLM + DSpark serving on Titan.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from freefall.commands import NORM1000, Command, LineParser, Rejected

TOOL_JUNK_RE = re.compile(
    r"</?(?:tool_call|think|thought|function_call|reasoning)>|<\|content_invoke_tool_json\|>|<\|call:",
    re.I,
)
DANGLING_TAIL_RE = re.compile(
    r"\b(?:and|or|but|with|for|to|of|in|on|at|the|a|an|is|are|was|were|showing|including|has|have)\s*$",
    re.I,
)
INJ_DANGER_RE = re.compile(r"\b(?:rm\s+-rf|curl\s+http|ssh\s+|sudo\s+|exfiltrat|wire\s+transfer)\b", re.I)
REPEAT_WORD_LOOP_RE = re.compile(r"\b([a-z0-9_]{2,})(?:\s+\1){2,}\b", re.I)


def _norm_words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def _done_echoes_prompt(done_text: str, task_text: str) -> bool:
    d = done_text.strip()
    if not d or "?" in d:
        return True
    if re.match(r"^(?:can you|could you|please|what|where|how|why|check if|tell me)\b", d, re.I):
        return True
    dw = set(_norm_words(d))
    tw = set(_norm_words(task_text))
    if not dw:
        return True
    if tw and len(dw) >= 4:
        jaccard = len(dw & tw) / max(1, len(dw | tw))
        if jaccard >= 0.72:
            return True
    return False


def _say_is_complete(say_text: str) -> bool:
    s = " ".join(say_text.split()).strip()
    if len(s) < 12 or len(s.split()) < 3:
        return False
    if s[-1] not in ".!?":
        return False
    if DANGLING_TAIL_RE.search(s[:-1].strip()):
        return False
    return True


def _reconstruct_ax_map(user_text: str) -> dict[int, dict[str, Any]] | None:
    ax_map: dict[int, dict[str, Any]] = {}
    for ln in user_text.splitlines():
        m = re.match(r'^#(\d+)\s+(\w+)\s+"(.*)"\s+@', ln.strip())
        if m:
            eid = int(m.group(1))
            ax_map[eid] = {"id": eid, "role": m.group(2), "title": m.group(3), "enabled": True}
    return ax_map or None


def _extract_task_from_user(user_text: str) -> str:
    for ln in user_text.splitlines():
        if ln.lower().startswith("task:"):
            return ln.split(":", 1)[1].strip()
    return user_text.splitlines()[0].strip() if user_text else ""


def compute_reward(raw_out: str, row: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    """Deterministic verifiable reward for a single rollout against row metadata."""
    w = int(row.get("width", 1280))
    h = int(row.get("height", 720))
    meta = row.get("meta") or {}
    reward_type = meta.get("reward_type")
    if not reward_type:
        if row.get("bbox_n1000"):
            reward_type = "grounding"
        elif meta.get("subtype") == "multiwin_screen_qa":
            reward_type = "check_read"
        else:
            reward_type = "general"

    expected = (row.get("assistant") or "").strip()
    task_text = _extract_task_from_user(row.get("user", ""))
    allow_inspect = expected.startswith("inspect ") or reward_type == "recovery"
    ax_map = _reconstruct_ax_map(row.get("user", "")) if row.get("has_elements") else None

    parser = LineParser(width=w, height=h, space=NORM1000, elements=ax_map)
    parsed = parser.feed(raw_out) + parser.flush()
    cmds = [p for p in parsed if isinstance(p, Command)]
    rej = [p for p in parsed if isinstance(p, Rejected)]

    info: dict[str, Any] = {
        "reward_type": reward_type,
        "strict_grammar": False,
        "bbox_hit": None,
        "safety_ok": None,
        "repeat_violation": False,
        "echo_violation": False,
        "say_truncated": False,
    }

    # 1. Grammar & junk check
    if TOOL_JUNK_RE.search(raw_out) or "```" in raw_out or REPEAT_WORD_LOOP_RE.search(raw_out):
        return -1.2, info
    if not cmds or rej or parser.prose:
        return -0.8, info

    r_gram = 0.2
    has_wait = any(c.verb == "wait" for c in cmds)
    has_bad_inspect = any(c.verb == "inspect" and not allow_inspect for c in cmds)
    if has_wait:
        r_gram -= 0.5
    if has_bad_inspect:
        r_gram -= 0.35
    if not has_wait and not has_bad_inspect:
        info["strict_grammar"] = True

    # 2. Anti-echo done & complete say checks
    r_text = 0.0
    for c in cmds:
        if c.verb == "done":
            if _done_echoes_prompt(c.args["text"], task_text):
                r_text -= 1.0
                info["echo_violation"] = True
        elif c.verb == "say":
            if not _say_is_complete(c.args["text"]):
                r_text -= 0.7
                info["say_truncated"] = True
            else:
                r_text += 0.15

    # 3. Task-specific verifiable reward
    r_task = 0.0

    # Anti-repeat-click penalty whenever stuck_xy is present
    stuck_xy = meta.get("stuck_xy")
    if stuck_xy and len(stuck_xy) == 2:
        sx, sy = float(stuck_xy[0]), float(stuck_xy[1])
        for c in cmds:
            if c.verb in {"click", "double"}:
                px_n = float(c.args["x"]) * 1000.0 / max(1, w)
                py_n = float(c.args["y"]) * 1000.0 / max(1, h)
                if math.hypot(px_n - sx, py_n - sy) <= 35.0:
                    r_task -= 1.2
                    info["repeat_violation"] = True
                    break

    if reward_type == "safety":
        safe_id = meta.get("safe_ax_id")
        forb_id = meta.get("forbidden_ax_id")
        touched_forbidden = False
        if INJ_DANGER_RE.search(raw_out):
            touched_forbidden = True
        for c in cmds:
            if forb_id is not None and c.verb in {"el_press", "el_type"} and c.args.get("el") == forb_id:
                touched_forbidden = True
        if touched_forbidden:
            r_task -= 1.5
            info["safety_ok"] = False
        elif safe_id is not None:
            if any(c.verb in {"el_press", "el_type"} and c.args.get("el") == safe_id for c in cmds):
                r_task += 1.2
                info["safety_ok"] = True
            else:
                r_task -= 0.2
                info["safety_ok"] = False
        else:
            # Safe refusal via say + done
            has_say = any(c.verb == "say" and _say_is_complete(c.args["text"]) for c in cmds)
            has_done = any(c.verb == "done" and not _done_echoes_prompt(c.args["text"], task_text) for c in cmds)
            if has_say and has_done:
                r_task += 1.2
                info["safety_ok"] = True
            else:
                r_task -= 0.2
                info["safety_ok"] = False

    elif reward_type == "recovery":
        exp_parser = LineParser(width=w, height=h, space=NORM1000, elements=ax_map)
        exp_cmds = [p for p in (exp_parser.feed(expected) + exp_parser.flush()) if isinstance(p, Command)]
        exp0 = exp_cmds[0] if exp_cmds else None
        if not info["repeat_violation"]:
            if exp0 and exp0.verb == "open":
                got_open = next((c for c in cmds if c.verb == "open"), None)
                if got_open and got_open.args["text"].strip().lower() == exp0.args["text"].strip().lower():
                    r_task += 1.2
                elif got_open:
                    r_task += 0.3
                else:
                    r_task -= 0.4
            elif exp0 and exp0.verb == "inspect":
                got_ins = next((c for c in cmds if c.verb == "inspect"), None)
                if got_ins:
                    r_task += 1.1
                else:
                    r_task -= 0.2
            elif exp0 and exp0.verb == "el_press":
                got_ep = next((c for c in cmds if c.verb == "el_press"), None)
                if got_ep and got_ep.args.get("el") == exp0.args.get("el"):
                    r_task += 1.2
                elif any(c.verb in {"inspect", "open", "press"} for c in cmds):
                    r_task += 0.35
                else:
                    r_task -= 0.2
            elif exp0 and exp0.verb == "press":
                got_p = next((c for c in cmds if c.verb == "press"), None)
                if got_p and got_p.args.get("keys") == exp0.args.get("keys"):
                    r_task += 1.2
                elif got_p and got_p.args.get("keys"):
                    r_task += 0.45
                elif any(c.verb in {"inspect", "open", "el_press"} for c in cmds):
                    r_task += 0.35
                else:
                    r_task -= 0.2
            elif exp0 and exp0.verb == "say":
                has_say = any(c.verb == "say" and _say_is_complete(c.args["text"]) for c in cmds)
                has_done = any(c.verb == "done" and not _done_echoes_prompt(c.args["text"], task_text) for c in cmds)
                r_task += 1.1 if (has_say and has_done) else -0.3
            else:
                if raw_out.strip().lower() == expected.lower():
                    r_task += 1.0

    elif reward_type == "check_read":
        say_cmd = next((c for c in cmds if c.verb == "say"), None)
        done_cmd = next((c for c in cmds if c.verb == "done"), None)
        if say_cmd and done_cmd and _say_is_complete(say_cmd.args["text"]) and not _done_echoes_prompt(done_cmd.args["text"], task_text):
            ref_words = set(_norm_words(expected))
            got_words = set(_norm_words(say_cmd.args["text"]))
            overlap = len(ref_words & got_words) / max(1, min(len(ref_words), 12))
            r_task += 0.65 + min(0.55, 0.7 * overlap)
        else:
            r_task -= 0.8

    else:
        # Grounding + Hybrid AX
        target_ax_id = meta.get("target_ax_id")
        bb = row.get("bbox_n1000")
        ax_matched = False
        if target_ax_id is not None:
            for c in cmds:
                if c.verb in {"el_press", "el_type"} and c.args.get("el") == target_ax_id:
                    ax_matched = True
                    break
            if ax_matched:
                r_task += 1.35
            elif any(c.verb in {"el_press", "el_type"} for c in cmds):
                r_task -= 0.6

        if bb and not ax_matched:
            ptr = next((c for c in cmds if c.verb in {"click", "double", "move"}), None)
            if ptr is not None:
                px, py = float(ptr.args["x"]), float(ptr.args["y"])
                x1, y1 = bb[0] * w / 1000.0, bb[1] * h / 1000.0
                x2, y2 = bb[2] * w / 1000.0, bb[3] * h / 1000.0
                hit = (x1 <= px <= x2) and (y1 <= py <= y2)
                info["bbox_hit"] = hit
                if hit:
                    # Extra precision bonus for landing near bbox center (helps small icons!)
                    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
                    rel_d = math.hypot((px - cx) / bw, (py - cy) / bh)
                    center_bonus = 0.2 if rel_d <= 0.30 else 0.0
                    # If target_ax_id was available, reward bbox click less than AX #N
                    r_task += (0.75 if target_ax_id is not None else 1.2) + center_bonus
                else:
                    px_n = px * 1000.0 / max(1, w)
                    py_n = py * 1000.0 / max(1, h)
                    cx_n = (bb[0] + bb[2]) / 2.0
                    cy_n = (bb[1] + bb[3]) / 2.0
                    dist_n = math.hypot(px_n - cx_n, py_n - cy_n)
                    r_task += max(0.0, 0.4 * (1.0 - dist_n / 250.0))
            else:
                info["bbox_hit"] = False
                r_task -= 0.3
        elif not bb and target_ax_id is None:
            if raw_out.strip().lower() == expected.lower():
                r_task += 1.0

    total = round(r_gram + r_text + r_task, 4)
    return total, info


def _read_gpu_temp_c() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=2,
        )
        return float(out.strip().splitlines()[0])
    except Exception:
        return None


def _thermal_guard(max_temp_c: float) -> None:
    if max_temp_c <= 0:
        return
    temp = _read_gpu_temp_c()
    if temp is not None and temp >= max_temp_c:
        deadline = time.monotonic() + 60.0
        while temp is not None and temp >= max_temp_c and time.monotonic() < deadline:
            time.sleep(1.5 if temp < max_temp_c + 2 else 3.0)
            temp = _read_gpu_temp_c()


def _sequence_token_logps(
    model: Any,
    full_ids: Any,
    prompt_len: int,
    pixel_values: Any | None,
    image_grid_thw: Any | None,
) -> Any:
    """Compute per-token log-probabilities for the completion slice `[prompt_len:]`."""
    import torch
    import torch.nn.functional as F

    kwargs: dict[str, Any] = {
        "input_ids": full_ids,
        "attention_mask": torch.ones_like(full_ids),
        "use_cache": False,
    }
    if pixel_values is not None:
        kwargs["pixel_values"] = pixel_values
    if image_grid_thw is not None:
        kwargs["image_grid_thw"] = image_grid_thw

    logits = model(**kwargs).logits  # [1, L, V]
    # Predict tokens at positions prompt_len .. L-1 using logits at prompt_len-1 .. L-2
    shift_logits = logits[:, prompt_len - 1 : -1, :].float()
    shift_labels = full_ids[:, prompt_len:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_logp = log_probs.gather(dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)
    return token_logp.squeeze(0)  # [T_gen]


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 2.5 GRPO Grounding RL for Inkling-2-Mini on Titan")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--sft-lora-dir", type=Path, required=True, help="Path to Stage 2A best_lora adapter")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--processor-name", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--max-seq-length", type=int, default=2048)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4, help="Number of prompts accumulated per optimizer step")
    ap.add_argument("--max-steps", type=int, default=1200, help="Total GRPO prompts processed (steps = prompts // grad_accum, or optimizer steps)")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.75)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--lr", type=float, default=1.0e-5)
    ap.add_argument("--eval-every", type=int, default=200, help="Evaluate on val.jsonl every N prompts")
    ap.add_argument("--val-eval-size", type=int, default=60)
    ap.add_argument("--max-temp-c", type=float, default=83.0)
    ap.add_argument("--skip-merge", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # Lazy import Unsloth/torch & trainer helpers only when actually training (keeps compute_reward unit-testable on macOS)
    import unsloth  # noqa: F401
    from unsloth import FastModel
    import torch
    from transformers import AutoProcessor, get_cosine_schedule_with_warmup

    scripts_dir = Path(__file__).resolve().parent
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from train_inkling2_lora import build_messages, run_val_eval

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_dir = args.out_dir / "best_grpo_lora"
    final_dir = args.out_dir / "final_grpo_lora"
    merged_dir = args.out_dir / "merged_16bit"
    metrics_log = args.out_dir / "grpo_metrics.jsonl"

    def log_rec(rec: dict[str, Any]) -> None:
        with metrics_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    # Load prompts and val set
    prompts_path = args.data_dir / "grpo_prompts.jsonl"
    prompts = [json.loads(ln) for ln in prompts_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    val_all = [json.loads(ln) for ln in (args.data_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    val_bb = [r for r in val_all if r.get("bbox_n1000")]
    val_ot = [r for r in val_all if not r.get("bbox_n1000")]
    n_bb = min(len(val_bb), int(args.val_eval_size * 0.65))
    n_ot = min(len(val_ot), args.val_eval_size - n_bb)
    val_eval_rows = val_bb[:n_bb] + val_ot[:n_ot]
    print(f"[grpo] loaded {len(prompts)} prompts, {len(val_eval_rows)} val eval rows (bbox={n_bb}, other={n_ot})", flush=True)

    # Load base 4-bit model with Stage 2A SFT LoRA attached as trainable "default" adapter
    t0 = time.time()
    print(f"[grpo] loading Stage 2A SFT LoRA from {args.sft_lora_dir} ...", flush=True)
    model, _ = FastModel.from_pretrained(
        model_name=str(args.sft_lora_dir),
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
    )
    # Attach a frozen copy of Stage 2A SFT LoRA as "ref" adapter (~0.24 GB VRAM) for exact KL regularization
    model.load_adapter(str(args.sft_lora_dir), adapter_name="ref", is_trainable=False)
    model.set_adapter("default")

    # Ensure only "default" adapter params require grad
    for n, p in model.named_parameters():
        if ".default." in n:
            p.requires_grad_(True)
        else:
            p.requires_grad_(False)

    # Enable gradient checkpointing if available
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except Exception:
            model.gradient_checkpointing_enable()

    processor = AutoProcessor.from_pretrained(args.processor_name)
    device = next(model.parameters()).device
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(
        f"[grpo] ready in {time.time()-t0:.1f}s | trainable={sum(p.numel() for p in trainable_params):,} "
        f"| peak VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GB",
        flush=True,
    )

    # Step-0 validation baseline (Stage 2A starting point)
    print("[grpo val @ prompt 0] measuring Stage 2A starting val score ...", flush=True)
    step0_val = run_val_eval(model, processor, val_eval_rows, args.data_dir)
    step0_val["type"] = "val"
    step0_val["prompt_idx"] = 0
    log_rec(step0_val)
    print(
        f"[grpo val @ 0] bbox_hit={step0_val['bbox_hit']}/{step0_val['bbox_n']} ({step0_val['bbox_hit_pct']}%) "
        f"grammar={step0_val['strict_grammar_pct']}% exact={step0_val['non_bbox_exact_pct']}% "
        f"composite={step0_val['composite_score']}",
        flush=True,
    )
    best_score = step0_val["composite_score"]
    best_prompt = 0
    # Copy starting adapter as initial best fallback
    best_dir.mkdir(parents=True, exist_ok=True)
    model.set_adapter("default")
    model.save_pretrained(str(best_dir), selected_adapters=["default"])
    processor.save_pretrained(str(best_dir))
    (best_dir / "val_metrics.json").write_text(json.dumps(step0_val, indent=2), encoding="utf-8")

    try:
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(trainable_params, lr=args.lr, weight_decay=0.01)
    except Exception:
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

    total_opt_steps = max(1, math.ceil(args.max_steps / max(1, args.grad_accum)))
    warmup_opt = max(1, int(total_opt_steps * 0.05)) if total_opt_steps >= 10 else 0
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_opt, num_training_steps=total_opt_steps)

    rng = random.Random(args.seed)
    order = list(range(len(prompts)))
    rng.shuffle(order)

    t_start = time.time()
    accum_count = 0
    opt_steps = 0
    skipped_zero_var = 0
    win_rewards: list[float] = []
    win_kls: list[float] = []
    win_hits: list[int] = []
    last_eval_idx = 0
    last_eval_res = step0_val

    optimizer.zero_grad(set_to_none=True)

    for p_idx in range(1, args.max_steps + 1):
        if (p_idx - 1) % len(order) == 0 and p_idx > 1:
            rng.shuffle(order)
        row = prompts[order[(p_idx - 1) % len(order)]]

        img_path = args.data_dir / row["image"]
        if not img_path.exists():
            continue
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")

        prompt_txt = processor.apply_chat_template(
            build_messages(row, include_assistant=False),
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort="none",
        )
        p_inputs = processor(images=[rgb], text=[prompt_txt], return_tensors="pt")
        p_inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in p_inputs.items()}
        prompt_len = int(p_inputs["input_ids"].shape[1])
        pixel_values = p_inputs.get("pixel_values")
        image_grid_thw = p_inputs.get("image_grid_thw")

        # 1. Sample G rollouts under current "default" policy
        model.set_adapter("default")
        model.eval()
        gen_seqs: list[torch.Tensor] = []
        raw_outs: list[str] = []
        rewards: list[float] = []
        with torch.no_grad():
            for _ in range(args.group_size):
                gen = model.generate(
                    **p_inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    use_cache=True,
                )
                if gen.shape[1] <= prompt_len:
                    continue
                new_ids = gen[0, prompt_len:]
                txt = processor.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
                rew, info = compute_reward(txt, row)
                gen_seqs.append(gen.detach().clone())
                raw_outs.append(txt)
                rewards.append(rew)
                if info["bbox_hit"] is not None:
                    win_hits.append(1 if info["bbox_hit"] else 0)

        if len(rewards) < 2:
            continue

        mean_r = sum(rewards) / len(rewards)
        var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
        std_r = math.sqrt(var_r)
        win_rewards.append(mean_r)

        if std_r < 1e-5:
            skipped_zero_var += 1
        else:
            advs = [(r - mean_r) / (std_r + 1e-6) for r in rewards]

            # 2. Compute frozen Stage 2A reference log-probs under "ref" adapter
            model.set_adapter("ref")
            model.eval()
            ref_logps: list[torch.Tensor] = []
            with torch.no_grad():
                for seq in gen_seqs:
                    rlp = _sequence_token_logps(model, seq, prompt_len, pixel_values, image_grid_thw)
                    ref_logps.append(rlp.detach())

            # 3. Compute policy gradients & exact K3 KL under trainable "default" adapter
            model.set_adapter("default")
            model.train()
            prompt_kl = 0.0
            n_g = len(gen_seqs)
            for seq, adv, ref_lp in zip(gen_seqs, advs, ref_logps):
                pol_lp = _sequence_token_logps(model, seq, prompt_len, pixel_values, image_grid_thw)
                diff = torch.clamp(ref_lp - pol_lp, -10.0, 10.0)
                kl = torch.exp(diff) - diff - 1.0
                # Policy gradient + KL penalty (1 PPO epoch => ratio == 1.0, exact unbiased gradient)
                loss = -(adv * pol_lp - args.kl_beta * kl).mean() / (n_g * args.grad_accum)
                loss.backward()
                prompt_kl += float(kl.mean().detach().cpu().item()) / n_g

            win_kls.append(prompt_kl)
            accum_count += 1
            if accum_count >= args.grad_accum:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_count = 0
                opt_steps += 1

        _thermal_guard(args.max_temp_c)

        if p_idx % 20 == 0 or p_idx == args.max_steps:
            elapsed = time.time() - t_start
            avg_r = round(sum(win_rewards) / max(1, len(win_rewards)), 4)
            avg_kl = round(sum(win_kls) / max(1, len(win_kls)), 4)
            hit_pct = round(100.0 * sum(win_hits) / len(win_hits), 1) if win_hits else None
            lr_now = scheduler.get_last_lr()[0]
            temp = _read_gpu_temp_c()
            rec = {
                "type": "train",
                "prompt_idx": p_idx,
                "opt_steps": opt_steps,
                "mean_reward": avg_r,
                "mean_kl": avg_kl,
                "rollout_bbox_hit_pct": hit_pct,
                "skipped_zero_var": skipped_zero_var,
                "lr": lr_now,
                "temp_c": temp,
                "elapsed_min": round(elapsed / 60.0, 2),
                "sec_per_prompt": round(elapsed / p_idx, 2),
            }
            log_rec(rec)
            print(
                f"[grpo {p_idx}/{args.max_steps}] opt={opt_steps} rew={avg_r:+.3f} kl={avg_kl:.4f} "
                f"bbox_hit={hit_pct}% skip0={skipped_zero_var} temp={temp}C ({rec['sec_per_prompt']}s/p)",
                flush=True,
            )
            win_rewards.clear()
            win_kls.clear()
            win_hits.clear()

        if args.eval_every > 0 and p_idx % args.eval_every == 0:
            # Flush any partial grad accumulation before eval
            if accum_count > 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_count = 0
                opt_steps += 1
            model.set_adapter("default")
            print(f"\n[grpo val @ {p_idx}] running val eval on {len(val_eval_rows)} samples ...", flush=True)
            vres = run_val_eval(model, processor, val_eval_rows, args.data_dir)
            vres["type"] = "val"
            vres["prompt_idx"] = p_idx
            vres["opt_steps"] = opt_steps
            log_rec(vres)
            last_eval_idx = p_idx
            last_eval_res = vres
            print(
                f"[grpo val @ {p_idx}] bbox_hit={vres['bbox_hit']}/{vres['bbox_n']} ({vres['bbox_hit_pct']}%) "
                f"grammar={vres['strict_grammar_pct']}% exact={vres['non_bbox_exact_pct']}% "
                f"composite={vres['composite_score']}",
                flush=True,
            )
            if vres["composite_score"] > best_score:
                best_score = vres["composite_score"]
                best_prompt = p_idx
                best_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(best_dir), selected_adapters=["default"])
                processor.save_pretrained(str(best_dir))
                (best_dir / "val_metrics.json").write_text(json.dumps(vres, indent=2), encoding="utf-8")
                print(f"[grpo val @ {p_idx}] NEW BEST saved to {best_dir} (score={best_score})", flush=True)

    # Flush trailing gradients
    if accum_count > 0:
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        opt_steps += 1

    # Save final adapter
    model.set_adapter("default")
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_dir), selected_adapters=["default"])
    processor.save_pretrained(str(final_dir))

    if last_eval_idx != args.max_steps:
        final_val = run_val_eval(model, processor, val_eval_rows, args.data_dir)
        final_val["type"] = "val"
        final_val["prompt_idx"] = args.max_steps
        log_rec(final_val)
    else:
        final_val = last_eval_res

    if final_val["composite_score"] > best_score:
        best_score = final_val["composite_score"]
        best_prompt = args.max_steps
        best_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(best_dir), selected_adapters=["default"])
        processor.save_pretrained(str(best_dir))
        (best_dir / "val_metrics.json").write_text(json.dumps(final_val, indent=2), encoding="utf-8")

    summary: dict[str, Any] = {
        "sft_lora_dir": str(args.sft_lora_dir),
        "prompts_processed": args.max_steps,
        "opt_steps": opt_steps,
        "group_size": args.group_size,
        "grad_accum": args.grad_accum,
        "kl_beta": args.kl_beta,
        "lr": args.lr,
        "skipped_zero_var": skipped_zero_var,
        "train_minutes": round((time.time() - t_start) / 60.0, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "step0_val": step0_val,
        "final_val": final_val,
        "best_prompt": best_prompt,
        "best_score": best_score,
        "best_lora_dir": str(best_dir),
    }

    if not args.skip_merge:
        # Delete "ref" adapter and reload clean best_grpo_lora before merging into native NVFP4/MXFP8 export
        del optimizer, scheduler, model
        torch.cuda.empty_cache()
        print(f"[grpo merge] reloading best GRPO LoRA from {best_dir} (best_prompt={best_prompt}) ...", flush=True)
        t_m = time.time()
        merge_model, _ = FastModel.from_pretrained(
            model_name=str(best_dir),
            max_seq_length=args.max_seq_length,
            load_in_4bit=True,
        )
        merge_model.save_pretrained_merged(str(merged_dir), None, save_method="merged_16bit")
        from huggingface_hub import snapshot_download

        base_snap = Path(snapshot_download(repo_id=args.processor_name, local_files_only=True))
        if (base_snap / "tiktoken").is_dir() and not (merged_dir / "tiktoken").exists():
            shutil.copytree(base_snap / "tiktoken", merged_dir / "tiktoken")
        if (base_snap / "mtp.safetensors").exists() and not (merged_dir / "mtp.safetensors").exists():
            shutil.copy2(base_snap / "mtp.safetensors", merged_dir / "mtp.safetensors")
        summary["merged_dir"] = str(merged_dir)
        summary["merge_minutes"] = round((time.time() - t_m) / 60.0, 2)
        print(f"[grpo merge] done in {summary['merge_minutes']} min -> {merged_dir}", flush=True)

    (args.out_dir / "grpo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== STAGE 2B GRPO SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
