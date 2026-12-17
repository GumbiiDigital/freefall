#!/usr/bin/env python3
"""Stage 1 LoRA fine-tuning of thinkingmachines/Inkling-2-Mini for Freefall CUA.

Uses Unsloth 4-bit MoE QLoRA (`unsloth/Inkling-2-Mini-unsloth-bnb-4bit`) with
vision + attention + routed-expert LoRA (`r=32`), exact `reasoning_effort="none"`
assistant-only label masking, periodic validation grounding & grammar evaluation,
best-checkpoint selection, and 16-bit BF16 merge export for vLLM serving on Titan.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Unsloth MUST be imported before transformers/peft/trl
import unsloth  # noqa: F401
from unsloth import FastModel

import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import AutoProcessor, Trainer, TrainerCallback, TrainingArguments

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from freefall.commands import NORM1000, Command, LineParser, Rejected

TOOL_JUNK_RE = re.compile(
    r"</?(?:tool_call|think|thought|function_call|reasoning)>|<\|content_invoke_tool_json\|>|<\|call:",
    re.I,
)


def build_messages(row: dict[str, Any], include_assistant: bool = True) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": [{"type": "text", "text": row["system"]}]},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": row["user"]}]},
    ]
    if include_assistant:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": row["assistant"]}]})
    return msgs


class InklingCUADataset(Dataset):
    """Lazy-loading multimodal Freefall CUA dataset."""

    def __init__(self, jsonl_path: Path, data_dir: Path, max_samples: int = 0):
        self.data_dir = data_dir
        self.rows: list[dict[str, Any]] = []
        with jsonl_path.open("r", encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                self.rows.append(json.loads(ln))
                if max_samples > 0 and len(self.rows) >= max_samples:
                    break

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.rows[idx]


class InklingCUACollator:
    """Formats image+text turns with Inkling2Processor and masks prompt tokens to -100."""

    def __init__(self, processor: Any, data_dir: Path, max_seq_length: int = 2048):
        self.processor = processor
        self.data_dir = data_dir
        self.max_seq_length = max_seq_length
        pad_id = processor.tokenizer.pad_token_id
        eos_id = processor.tokenizer.eos_token_id
        # Never mask eos_token_id when batch_size=1 (no padding is present)
        self.pad_id = pad_id if (pad_id is not None and pad_id != eos_id) else None

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        assert len(batch) == 1, "Inkling-2-Mini QLoRA requires per_device_train_batch_size=1"
        row = batch[0]
        img_path = self.data_dir / row["image"]
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")

        prompt_txt = self.processor.apply_chat_template(
            build_messages(row, include_assistant=False),
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort="none",
        )
        full_txt = self.processor.apply_chat_template(
            build_messages(row, include_assistant=True),
            tokenize=False,
            add_generation_prompt=False,
            reasoning_effort="none",
        )

        # Compute exact prompt token length (including expanded image tokens)
        p_inputs = self.processor(images=[rgb], text=[prompt_txt], return_tensors="pt")
        f_inputs = self.processor(images=[rgb], text=[full_txt], return_tensors="pt")
        prompt_len = int(p_inputs["input_ids"].shape[1])

        input_ids = f_inputs["input_ids"]
        attention_mask = f_inputs["attention_mask"]
        if input_ids.shape[1] > self.max_seq_length:
            # Never truncate image tokens at start unless extreme; clip tail carefully
            input_ids = input_ids[:, : self.max_seq_length]
            attention_mask = attention_mask[:, : self.max_seq_length]

        labels = input_ids.clone()
        mask_end = min(prompt_len, labels.shape[1])
        labels[:, :mask_end] = -100
        if self.pad_id is not None:
            labels[labels == self.pad_id] = -100

        out: dict[str, torch.Tensor] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
        if "pixel_values" in f_inputs:
            out["pixel_values"] = f_inputs["pixel_values"]
        if "image_grid_thw" in f_inputs:
            out["image_grid_thw"] = f_inputs["image_grid_thw"]
        return out


def _reconstruct_ax_map(user_text: str) -> dict[int, dict[str, Any]] | None:
    ax_map: dict[int, dict[str, Any]] = {}
    for ln in user_text.splitlines():
        m = re.match(r'^#(\d+)\s+(\w+)\s+"(.*)"\s+@', ln.strip())
        if m:
            eid = int(m.group(1))
            ax_map[eid] = {"id": eid, "role": m.group(2), "title": m.group(3), "enabled": True}
    return ax_map or None


@torch.inference_mode()
def run_val_eval(
    model: Any,
    processor: Any,
    val_rows: list[dict[str, Any]],
    data_dir: Path,
) -> dict[str, Any]:
    """Evaluate exact validation grounding hit rate, AX/command match, and strict grammar."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device

    bbox_n = bbox_hit = 0
    non_bbox_n = non_bbox_exact = 0
    grammar_ok = 0
    latencies: list[float] = []

    for row in val_rows:
        img_path = data_dir / row["image"]
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size

        prompt_txt = processor.apply_chat_template(
            build_messages(row, include_assistant=False),
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort="none",
        )
        inputs = processor(images=[rgb], text=[prompt_txt], return_tensors="pt")
        inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        in_len = inputs["input_ids"].shape[1]

        t0 = time.perf_counter()
        gen = model.generate(
            **inputs,
            max_new_tokens=48,
            do_sample=False,
            use_cache=True,
        )
        latencies.append((time.perf_counter() - t0) * 1000.0)
        new_ids = gen[0, in_len:]
        raw_out = processor.tokenizer.decode(new_ids, skip_special_tokens=True).strip()

        ax_map = _reconstruct_ax_map(row["user"]) if row.get("has_elements") else None
        parser = LineParser(width=w, height=h, space=NORM1000, elements=ax_map)
        parsed = parser.feed(raw_out) + parser.flush()
        cmds = [p for p in parsed if isinstance(p, Command)]
        rej = [p for p in parsed if isinstance(p, Rejected)]
        allow_inspect = row["assistant"].strip().startswith("inspect ")
        strict = (
            bool(cmds)
            and not rej
            and not parser.prose
            and not TOOL_JUNK_RE.search(raw_out)
            and "```" not in raw_out
            and not any(c.verb == "wait" or (c.verb == "inspect" and not allow_inspect) for c in cmds)
        )
        if strict:
            grammar_ok += 1

        bb = row.get("bbox_n1000")
        if bb:
            bbox_n += 1
            ptr = next((c for c in cmds if c.verb in {"click", "double", "move"}), None)
            if ptr is not None:
                px, py = float(ptr.args["x"]), float(ptr.args["y"])
                x1, y1 = bb[0] * w / 1000.0, bb[1] * h / 1000.0
                x2, y2 = bb[2] * w / 1000.0, bb[3] * h / 1000.0
                if x1 <= px <= x2 and y1 <= py <= y2:
                    bbox_hit += 1
        else:
            non_bbox_n += 1
            if raw_out.strip().lower() == row["assistant"].strip().lower():
                non_bbox_exact += 1

    if was_training:
        model.train()

    n = len(val_rows)
    bbox_pct = round(100.0 * bbox_hit / bbox_n, 2) if bbox_n else 0.0
    gram_pct = round(100.0 * grammar_ok / n, 2) if n else 0.0
    exact_pct = round(100.0 * non_bbox_exact / non_bbox_n, 2) if non_bbox_n else 0.0
    composite = round(0.65 * bbox_pct + 0.20 * gram_pct + 0.15 * exact_pct, 2)
    return {
        "val_n": n,
        "bbox_n": bbox_n,
        "bbox_hit": bbox_hit,
        "bbox_hit_pct": bbox_pct,
        "non_bbox_n": non_bbox_n,
        "non_bbox_exact_pct": exact_pct,
        "strict_grammar_pct": gram_pct,
        "composite_score": composite,
        "mean_gen_ms": round(sum(latencies) / max(1, len(latencies)), 1),
    }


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


class ValidationAndYieldCallback(TrainerCallback):
    """Runs validation grounding accuracy every N steps, saves best LoRA, and enforces GPU thermal ceiling."""

    def __init__(
        self,
        *,
        processor: Any,
        val_rows: list[dict[str, Any]],
        data_dir: Path,
        best_dir: Path,
        metrics_log: Path,
        eval_every: int,
        max_temp_c: float = 83.0,
    ):
        self.processor = processor
        self.val_rows = val_rows
        self.data_dir = data_dir
        self.best_dir = best_dir
        self.metrics_log = metrics_log
        self.eval_every = eval_every
        self.max_temp_c = max_temp_c
        self._substeps = 0
        self.best_score = -1.0
        self.best_step = 0
        self.last_eval_step = -1
        self.last_eval_res: dict[str, Any] | None = None

    def on_substep_end(self, args, state, control, **kwargs):
        self._substeps += 1
        if self.max_temp_c <= 0 or (self._substeps % 2 != 0):
            return control
        temp = _read_gpu_temp_c()
        if temp is not None and temp >= self.max_temp_c:
            # Gentle duty-cycle cool-down (capped at 60s) to stay safely under fleet-lease thermal_limit_c (86C)
            deadline = time.monotonic() + 60.0
            while temp is not None and temp >= self.max_temp_c and time.monotonic() < deadline:
                time.sleep(1.5 if temp < self.max_temp_c + 2 else 3.0)
                temp = _read_gpu_temp_c()
        return control

    def _log(self, rec: dict[str, Any]) -> None:
        self.metrics_log.parent.mkdir(parents=True, exist_ok=True)
        with self.metrics_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            self._log({"type": "train", "step": state.global_step, **logs})

    def on_step_end(self, args, state, control, model=None, **kwargs):
        step = state.global_step
        if step > 0 and self.eval_every > 0 and step % self.eval_every == 0:
            print(f"\n[val @ step {step}] running grounding + grammar eval on {len(self.val_rows)} val samples ...", flush=True)
            res = run_val_eval(model, self.processor, self.val_rows, self.data_dir)
            res["type"] = "val"
            res["step"] = step
            self.last_eval_step = step
            self.last_eval_res = res
            self._log(res)
            print(
                f"[val @ step {step}] bbox_hit={res['bbox_hit']}/{res['bbox_n']} ({res['bbox_hit_pct']}%) "
                f"grammar={res['strict_grammar_pct']}% exact={res['non_bbox_exact_pct']}% "
                f"composite={res['composite_score']}",
                flush=True,
            )
            if res["composite_score"] > self.best_score:
                self.best_score = res["composite_score"]
                self.best_step = step
                self.best_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(self.best_dir))
                self.processor.save_pretrained(str(self.best_dir))
                (self.best_dir / "val_metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
                print(f"[val @ step {step}] NEW BEST saved to {self.best_dir} (score={self.best_score})", flush=True)
        return control


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 1 LoRA fine-tuning of Inkling-2-Mini on Titan 96GB")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model-name", default="unsloth/Inkling-2-Mini-unsloth-bnb-4bit")
    ap.add_argument("--processor-name", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--max-seq-length", type=int, default=2048)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=-1, help="Override total optimizer steps (-1 = full epochs)")
    ap.add_argument("--eval-steps", type=int, default=100)
    ap.add_argument("--val-eval-size", type=int, default=50)
    ap.add_argument("--finetune-vision", action="store_true", default=True)
    ap.add_argument("--no-finetune-vision", dest="finetune_vision", action="store_false")
    ap.add_argument("--finetune-mlp", action="store_true", default=False, help="Enable LoRA on 128 routed experts (dequantizes to BF16; False keeps native NVFP4/MXFP8 for vLLM+DSpark)")
    ap.add_argument("--load-in-4bit", action="store_true", default=True)
    ap.add_argument("--bf16-lora", dest="load_in_4bit", action="store_false")
    ap.add_argument("--skip-merge", action="store_true")
    ap.add_argument("--resume", action="store_true", help="Auto-resume from latest checkpoint-* in out_dir/runs if present")
    ap.add_argument("--max-temp-c", type=float, default=83.0, help="Pause briefly between microbatches if GPU temp >= this threshold (C)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_dir = args.out_dir / "best_lora"
    final_dir = args.out_dir / "final_lora"
    merged_dir = args.out_dir / "merged_16bit"
    metrics_log = args.out_dir / "train_metrics.jsonl"

    print(f"[train] loading {args.model_name} (4bit={args.load_in_4bit}, r={args.lora_r}, vision={args.finetune_vision}) ...", flush=True)
    t0 = time.time()
    model, _ = FastModel.from_pretrained(
        model_name=args.model_name,
        max_seq_length=args.max_seq_length,
        load_in_4bit=args.load_in_4bit,
        full_finetuning=False,
    )
    processor = AutoProcessor.from_pretrained(args.processor_name)
    print(f"[train] loaded base model in {time.time()-t0:.1f}s; peak VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)

    model = FastModel.get_peft_model(
        model,
        finetune_vision_layers=args.finetune_vision,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=args.finetune_mlp,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_p = sum(p.numel() for p in model.parameters())
    print(f"[train] trainable params: {trainable:,} / {total_p:,} ({100*trainable/total_p:.2f}%)", flush=True)

    train_ds = InklingCUADataset(args.data_dir / "train.jsonl", args.data_dir)
    val_ds = InklingCUADataset(args.data_dir / "val.jsonl", args.data_dir)
    # Pick balanced val subset: ~60% bbox grounding, ~40% AX/polish
    val_bbox = [r for r in val_ds.rows if r.get("bbox_n1000")]
    val_other = [r for r in val_ds.rows if not r.get("bbox_n1000")]
    n_bb = min(len(val_bbox), int(args.val_eval_size * 0.65))
    n_ot = min(len(val_other), args.val_eval_size - n_bb)
    val_eval_rows = val_bbox[:n_bb] + val_other[:n_ot]
    print(f"[train] train={len(train_ds)}, val_total={len(val_ds)}, val_eval={len(val_eval_rows)} (bbox={n_bb}, other={n_ot})", flush=True)

    # Step-0 pre-training validation baseline (verifies eval pipeline & measures initial accuracy)
    print("[val @ step 0] measuring pre-training validation score ...", flush=True)
    step0_res = run_val_eval(model, processor, val_eval_rows, args.data_dir)
    step0_res["type"] = "val"
    step0_res["step"] = 0
    with metrics_log.open("a", encoding="utf-8") as f:
        f.write(json.dumps(step0_res) + "\n")
    print(
        f"[val @ step 0] bbox_hit={step0_res['bbox_hit']}/{step0_res['bbox_n']} ({step0_res['bbox_hit_pct']}%) "
        f"grammar={step0_res['strict_grammar_pct']}% exact={step0_res['non_bbox_exact_pct']}% "
        f"composite={step0_res['composite_score']}",
        flush=True,
    )

    collator = InklingCUACollator(processor, args.data_dir, max_seq_length=args.max_seq_length)
    cb = ValidationAndYieldCallback(
        processor=processor,
        val_rows=val_eval_rows,
        data_dir=args.data_dir,
        best_dir=best_dir,
        metrics_log=metrics_log,
        eval_every=args.eval_steps,
        max_temp_c=args.max_temp_c,
    )
    cb.best_score = step0_res["composite_score"]
    if args.resume and (best_dir / "val_metrics.json").exists():
        try:
            prev_best = json.loads((best_dir / "val_metrics.json").read_text(encoding="utf-8"))
            cb.best_score = max(cb.best_score, float(prev_best.get("composite_score", 0.0)))
            cb.best_step = int(prev_best.get("step", 0))
        except Exception:
            pass

    est_steps = args.max_steps if args.max_steps > 0 else max(1, math.ceil(len(train_ds) * args.epochs / args.grad_accum))
    warmup_steps = max(1, int(est_steps * 0.05)) if est_steps >= 20 else 0

    targs = TrainingArguments(
        output_dir=str(args.out_dir / "runs"),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        warmup_steps=warmup_steps,
        lr_scheduler_type="cosine",
        optim="adamw_8bit",
        weight_decay=0.01,
        max_grad_norm=1.0,
        logging_steps=10 if est_steps >= 20 else 1,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=3,
        bf16=True,
        fp16=False,
        dataloader_num_workers=2,
        remove_unused_columns=False,
        report_to="none",
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        data_collator=collator,
        callbacks=[cb],
    )

    resume_ckpt: str | None = None
    if args.resume:
        runs_dir = args.out_dir / "runs"
        ckpts = sorted(
            [p for p in runs_dir.glob("checkpoint-*") if p.is_dir()],
            key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
        )
        if ckpts:
            resume_ckpt = str(ckpts[-1])
            print(f"[train] resuming from checkpoint {resume_ckpt}", flush=True)

    t_train = time.time()
    train_out = trainer.train(resume_from_checkpoint=resume_ckpt)
    train_sec = time.time() - t_train
    print(f"[train] finished in {train_sec/60:.1f} min, global_step={train_out.global_step}, train_loss={train_out.training_loss:.4f}", flush=True)

    # Save final LoRA and run final validation
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_dir))
    processor.save_pretrained(str(final_dir))

    if cb.last_eval_step == train_out.global_step and cb.last_eval_res is not None:
        final_res = cb.last_eval_res
    else:
        final_res = run_val_eval(model, processor, val_eval_rows, args.data_dir)
        final_res["type"] = "val"
        final_res["step"] = train_out.global_step
        with metrics_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(final_res) + "\n")
    print(
        f"[val @ final step {train_out.global_step}] bbox_hit={final_res['bbox_hit']}/{final_res['bbox_n']} ({final_res['bbox_hit_pct']}%) "
        f"grammar={final_res['strict_grammar_pct']}% exact={final_res['non_bbox_exact_pct']}% "
        f"composite={final_res['composite_score']}",
        flush=True,
    )

    use_best = best_dir.exists() and (cb.best_score >= final_res["composite_score"])
    if not use_best:
        best_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(best_dir))
        processor.save_pretrained(str(best_dir))
        (best_dir / "val_metrics.json").write_text(json.dumps(final_res, indent=2), encoding="utf-8")
        cb.best_score = final_res["composite_score"]
        cb.best_step = train_out.global_step

    summary = {
        "model_name": args.model_name,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "finetune_vision": args.finetune_vision,
        "train_samples": len(train_ds),
        "global_step": train_out.global_step,
        "train_loss": round(float(train_out.training_loss), 4),
        "train_minutes": round(train_sec / 60.0, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "step0_val": step0_res,
        "final_val": final_res,
        "best_step": cb.best_step,
        "best_score": cb.best_score,
        "best_lora_dir": str(best_dir),
    }

    if not args.skip_merge:
        # Reload best LoRA if an earlier checkpoint beat final
        if use_best and cb.best_step != train_out.global_step:
            print(f"[merge] reloading best checkpoint from step {cb.best_step} ({best_dir}) ...", flush=True)
            del trainer, model
            torch.cuda.empty_cache()
            model, _ = FastModel.from_pretrained(
                model_name=str(best_dir),
                max_seq_length=args.max_seq_length,
                load_in_4bit=args.load_in_4bit,
            )
        print(f"[merge] exporting merged checkpoint to {merged_dir} (keep_nvfp4_experts={not args.finetune_mlp}) ...", flush=True)
        t_m = time.time()
        # Pass tokenizer=None because save_inkling2_merged_16bit copies .json/.jinja from base snapshot
        model.save_pretrained_merged(str(merged_dir), None, save_method="merged_16bit")
        # Copy tiktoken/ and mtp.safetensors from base snapshot so vLLM + DSpark load cleanly
        from huggingface_hub import snapshot_download
        base_snap = Path(snapshot_download(repo_id=args.processor_name, local_files_only=True))
        if (base_snap / "tiktoken").is_dir() and not (merged_dir / "tiktoken").exists():
            shutil.copytree(base_snap / "tiktoken", merged_dir / "tiktoken")
        if (base_snap / "mtp.safetensors").exists() and not (merged_dir / "mtp.safetensors").exists():
            shutil.copy2(base_snap / "mtp.safetensors", merged_dir / "mtp.safetensors")
        summary["merged_dir"] = str(merged_dir)
        summary["merge_minutes"] = round((time.time() - t_m) / 60.0, 2)
        print(f"[merge] done in {summary['merge_minutes']} min -> {merged_dir}", flush=True)

    (args.out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== TRAIN SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
