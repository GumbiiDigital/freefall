"""Tests for local-first defaults and Qwen4 <tool_call> tag cleanup."""
from __future__ import annotations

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


def test_parse_line_strips_tool_call_inside_backticks_and_bullets():
    c1 = parse_line("`<tool_call>click 420 180</tool_call>`")
    assert c1 is not None and c1.verb == "click"
    assert c1.args["x"] == 420 and c1.args["y"] == 180

    c2 = parse_line("- <tool_call>click 420 180</tool_call>")
    assert c2 is not None and c2.verb == "click"
    assert c2.args["x"] == 420 and c2.args["y"] == 180


def test_doctor_notes_flags_missing_parakeet_package(monkeypatch):
    import importlib.util
    from freefall.cli import doctor_notes

    real_find = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **kw: None if name == "parakeet_mlx" else real_find(name, *a, **kw))
    notes = doctor_notes(Config())
    assert any("parakeet-mlx" in n for n in notes)
