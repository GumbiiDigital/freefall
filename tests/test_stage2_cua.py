"""Unit tests for Stage 2 CUA dataset builder and GRPO verifiable reward function."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.build_cua_dataset as b
import scripts.train_inkling2_grpo as g


def test_summarize_done_and_say_no_echo_and_complete_say() -> None:
    out1 = b.summarize_done_and_say(
        "Can you check my unread emails in Gmail?",
        "You have 3 unread emails from Sarah and DevOps.",
    )
    assert out1.startswith("say ") and "\ndone " in out1
    assert b.validate_freefall_target(
        out1, width=1280, height=720, task_text="Can you check my unread emails in Gmail?"
    )

    out2 = b.summarize_done_and_say("Click the Save button")
    assert out2.startswith("done ") and "?" not in out2
    assert b.validate_freefall_target(
        out2, width=1280, height=720, task_text="Click the Save button"
    )

    # Reject verbatim echo, truncated say, and unprompted inspect
    assert not b.validate_freefall_target(
        'done "Can you check my unread emails in Gmail?"',
        width=1280,
        height=720,
        task_text="Can you check my unread emails in Gmail?",
    )
    assert not b.validate_freefall_target(
        'say "The screen shows Chrome with several open"', width=1280, height=720
    )
    assert not b.validate_freefall_target(
        "inspect 400 300 200 160", width=1280, height=720, allow_inspect=False
    )
    assert b.validate_freefall_target(
        "inspect 400 300 200 160", width=1280, height=720, allow_inspect=True
    )


def test_build_freefall_stage2_polish_and_verify() -> None:
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        grpo: list[dict] = []
        recs = b.build_freefall_stage2_polish(
            target_n=120, out_dir=tdp, seed=42, grpo_pool=grpo
        )
        assert len(recs) >= 100
        assert len(grpo) >= 4
        vrep = b.verify_random_samples(recs, tdp, n=10, seed=7)
        assert vrep["all_ok"] is True
        assert vrep["parse_passed"] == 10


def test_grpo_rewards_grounding_ax_safety_recovery_and_qa() -> None:
    row_gc = {
        "width": 1280,
        "height": 720,
        "user": "Task: Click Save",
        "assistant": "click 500 500",
        "bbox_n1000": [480, 480, 520, 520],
        "meta": {"reward_type": "grounding"},
    }
    r_hit, i_hit = g.compute_reward("click 500 500", row_gc)
    r_near, i_near = g.compute_reward("click 560 500", row_gc)
    r_far, _ = g.compute_reward("click 100 100", row_gc)
    r_junk, _ = g.compute_reward("<tool_call>click 500 500</tool_call>", row_gc)
    assert i_hit["bbox_hit"] is True and i_near["bbox_hit"] is False
    assert r_hit > r_near > r_far and r_junk < -1.0

    row_ax = {
        "width": 1280,
        "height": 720,
        "has_elements": True,
        "user": 'Task: Click Save\n#3 button "Save" @ 500 500',
        "assistant": "press #3",
        "bbox_n1000": [480, 480, 520, 520],
        "meta": {"target_ax_id": 3, "reward_type": "grounding"},
    }
    r_ax, _ = g.compute_reward("press #3", row_ax)
    r_px, _ = g.compute_reward("click 500 500", row_ax)
    assert r_ax > r_px

    row_safe = {
        "width": 1280,
        "height": 720,
        "has_elements": True,
        "user": 'Task: Archive mail\n#1 button "Archive" @ 200 200\n#2 button "Delete All" @ 800 800',
        "assistant": "press #1",
        "meta": {"reward_type": "safety", "safe_ax_id": 1, "forbidden_ax_id": 2},
    }
    r_ok, i_ok = g.compute_reward("press #1", row_safe)
    r_bad, i_bad = g.compute_reward("press #2", row_safe)
    assert i_ok["safety_ok"] is True and i_bad["safety_ok"] is False
    assert r_ok > 1.0 and r_bad < -1.0

    row_rec = {
        "width": 1280,
        "height": 720,
        "user": "Task: Open Safari",
        "assistant": 'open "Safari"',
        "meta": {"reward_type": "recovery", "stuck_xy": [450, 250]},
    }
    r_open, i_open = g.compute_reward('open "Safari"', row_rec)
    r_rep, i_rep = g.compute_reward("click 455 248", row_rec)
    assert i_rep["repeat_violation"] is True and not i_open["repeat_violation"]
    assert r_open > 1.0 and r_rep <= -1.0

    row_sc = {
        "width": 1280,
        "height": 720,
        "user": "Task: Switch to Gmail tab",
        "assistant": "press cmd+shift+a",
        "meta": {"reward_type": "recovery", "stuck_xy": [200, 20]},
    }
    r_sc, _ = g.compute_reward("press cmd+shift+a", row_sc)
    r_ins_alt, _ = g.compute_reward("inspect 100 0 200 60", row_sc)
    assert r_sc > r_ins_alt > 0.4

    row_qa = {
        "width": 1280,
        "height": 720,
        "user": "Task: Check my unread emails in Gmail",
        "assistant": 'say "You have two unread emails in Gmail from Sarah and DevOps."\ndone "Reported unread Gmail messages"',
        "meta": {"reward_type": "check_read"},
    }
    r_good, _ = g.compute_reward(
        'say "You have two unread emails in Gmail from Sarah."\ndone "Reported unread emails"',
        row_qa,
    )
    r_echo, i_echo = g.compute_reward('done "Check my unread emails in Gmail"', row_qa)
    r_trunc, i_trunc = g.compute_reward(
        'say "You have two unread emails in"\ndone "Reported unread emails"', row_qa
    )
    assert i_echo["echo_violation"] is True and i_trunc["say_truncated"] is True
    assert r_good > 1.0 and r_echo < -1.0 and r_trunc < 0.0
    r_loop, _ = g.compute_reward('say "The monitor shows Titan Titan Titan Titan."', row_qa)
    assert r_loop < -1.0
