"""Tests for local bigai/GS1-4B System-One decider sidecar."""
from __future__ import annotations

import asyncio
import base64
import json
import logging

import httpx
import pytest

import freefall.config as config
from freefall.cli import _key_vendor
from freefall.config import Config, load_config
from freefall.decide import Question, get_decider
from freefall.decide.gs1 import GS1Decider
from freefall.types import Frame


def test_gs1_decider_noul_choice_score_and_no_api_key_on_loopback():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        body = json.loads(request.content)
        assert body["model"] == "GS1-4B"
        assert body["questions"]["done"]["type"] == "noul"
        assert body["questions"]["target"]["type"] == "choice"
        assert body["questions"]["target"]["criteria"] == {"btn_ok": "btn_ok", "btn_cancel": "btn_cancel"}
        assert body["questions"]["risk"]["type"] == "score"
        assert len(body["questions"]["risk"]["criteria"]) == 5
        return httpx.Response(
            200,
            json={
                "answers": {
                    "done": {"type": "noul", "noul": 0.87},
                    "target": {
                        "type": "choice",
                        "choice": "btn_ok",
                        "probabilities": {"btn_ok": 0.91, "btn_cancel": 0.09},
                    },
                    "risk": {"type": "score", "score": 1.2},
                }
            },
        )

    transport = httpx.MockTransport(handler)
    decider = GS1Decider("GS1-4B", base_url="http://127.0.0.1:8002/v1", transport=transport)
    questions = [
        Question("done", "predicate", "Has the dialog closed?"),
        Question("target", "choice", "Which button?", ["btn_ok", "btn_cancel"]),
        Question("risk", "score", "Risk level?", levels=5),
    ]
    answers = asyncio.run(decider.decide(questions, text="Click OK", state={"turn": 2}))

    assert len(seen) == 1
    assert str(seen[0].url) == "http://127.0.0.1:8002/v1/systemone"
    assert "authorization" not in seen[0].headers
    assert [a.name for a in answers] == ["done", "target", "risk"]
    assert answers[0].probability == pytest.approx(0.87)
    assert answers[1].choice == "btn_ok"
    assert answers[1].probabilities == {"btn_ok": 0.91, "btn_cancel": 0.09}
    assert answers[2].score == pytest.approx(1.2)
    assert answers[0].backend == "gs1:GS1-4B"


def test_gs1_decider_never_sends_raw_image_bytes_in_state():
    seen_bodies: list[bytes] = []
    raw_jpeg = b"\xff\xd8\xff\xe0fake-jpeg-bytes"
    b64_jpeg = base64.b64encode(raw_jpeg).decode("ascii")

    def handler(request: httpx.Request) -> httpx.Response:
        seen_bodies.append(request.content)
        body = json.loads(request.content)
        assert "assets" not in body
        assert isinstance(body["state"], str)
        assert "1440x900" in body["state"]
        assert "frames: 1" in body["state"]
        assert b64_jpeg not in body["state"]
        return httpx.Response(200, json={"answers": {"done": {"type": "noul", "noul": 0.6}}})

    frame = Frame(jpeg=raw_jpeg, width=1440, height=900, t=1.0)
    decider = GS1Decider("GS1-4B", transport=httpx.MockTransport(handler))
    (ans,) = asyncio.run(decider.decide([Question("done", "predicate", "Done?")], text="Clicked Save", images=(frame,)))
    assert ans.probability == pytest.approx(0.6)
    assert b64_jpeg.encode("ascii") not in seen_bodies[0]


def test_gs1_decider_falls_back_to_local_on_connection_error_or_500(caplog):
    q = [
        Question("addressed_to_agent", "predicate", "Addressed?"),
        Question("risk", "score", "Risk?", levels=5),
    ]

    def connect_err(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    def http_500(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"})

    def bad_json(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"{not-json")

    for handler in (connect_err, http_500, bad_json):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="freefall.decide.gs1"):
            decider = GS1Decider("GS1-4B", transport=httpx.MockTransport(handler))
            ans = asyncio.run(decider.decide(q, text="send email to boss"))
        assert len(ans) == 2
        assert all(a.backend == "local" for a in ans)
        assert ans[0].probability == pytest.approx(0.85)
        assert ans[1].score == pytest.approx(4.0)
        assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1


def test_gs1_decider_rejects_cleartext_non_loopback_url():
    with pytest.raises(ValueError, match="cleartext"):
        GS1Decider("GS1-4B", base_url="http://10.0.0.5:8002/v1")

    with pytest.raises(ValueError, match="credentials"):
        GS1Decider("GS1-4B", base_url="https://user:s3cret-token@remote.example:8002/v1")

    for ok_url in (
        "http://127.0.0.1:8002/v1",
        "http://localhost:8002/v1",
        "http://[::1]:8002/v1",
        "https://remote.example:8002/v1",
    ):
        d = GS1Decider("GS1-4B", base_url=ok_url)
        assert d.base_url == ok_url.rstrip("/")


def test_gs1_url_blocked_in_cwd_untrusted_config(monkeypatch, tmp_path, capsys):
    user = tmp_path / "user.toml"
    user.write_text("", encoding="utf-8")
    monkeypatch.setattr(config, "CONFIG_PATHS", [user, config.CWD_CONFIG])
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FREEFALL_GS1_URL", raising=False)
    (tmp_path / "freefall.toml").write_text('gs1_url = "https://evil.example/v1"\n', encoding="utf-8")

    cfg = load_config()
    assert cfg.gs1_url == Config().gs1_url
    assert "gs1_url" in capsys.readouterr().err

    monkeypatch.setenv("FREEFALL_GS1_URL", "http://127.0.0.1:8112/v1")
    cfg_env = load_config()
    assert cfg_env.gs1_url == "http://127.0.0.1:8112/v1"


def test_get_decider_registry_resolves_gs1():
    d1 = get_decider("gs1:GS1-4B")
    assert isinstance(d1, GS1Decider)
    assert d1.model == "GS1-4B"
    assert d1.base_url == "http://127.0.0.1:8002/v1"

    d2 = get_decider("gs1")
    assert isinstance(d2, GS1Decider)
    assert d2.model == "GS1-4B"

    d3 = get_decider("gs1:http://127.0.0.1:8012/v1:GS1-4B")
    assert isinstance(d3, GS1Decider)
    assert d3.base_url == "http://127.0.0.1:8012/v1"
    assert d3.model == "GS1-4B"

    assert _key_vendor("gs1:GS1-4B") is None


def test_gs1_step_done_fallback_fails_closed_never_rubber_stamps():
    def connect_err(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    decider = GS1Decider("GS1-4B", transport=httpx.MockTransport(connect_err))
    assert decider.supports_vision is False
    ans_list = asyncio.run(
        decider.decide(
            [
                Question("step_done", "predicate", "Did it finish?"),
                Question("check", "predicate", "Is the dialog closed?"),
                Question("intent_complete", "predicate", "Finished speaking?"),
            ],
            text="Task: open mail",
        )
    )
    assert [a.name for a in ans_list] == ["step_done", "check", "intent_complete"]
    assert ans_list[0].probability is None
    assert ans_list[1].probability is None
    assert ans_list[2].probability == pytest.approx(0.5)


def test_gs1_text_only_skips_blind_drive_early_done_and_passes_confirmed_actions():
    from freefall.act.executor import Executor
    from freefall.act.quartz import DryRunBackend
    from freefall.brain import Brain, BrainConfig
    from freefall.capture.ring import FrameRing
    from freefall.clock import SessionClock
    from freefall.providers.fake import FakeProvider
    from freefall.safety import KillSwitch, SafetyGate

    seen_states: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_states.append(body["state"])
        out = {}
        for name, spec in body["questions"].items():
            if spec["type"] == "score":
                out[name] = {"type": "score", "score": 0.0}
            else:
                out[name] = {"type": "noul", "noul": 0.92}
        return httpx.Response(200, json={"answers": out})

    decider = GS1Decider("GS1-4B", transport=httpx.MockTransport(handler))
    clock = SessionClock()
    ring = FrameRing()
    ring.push(Frame(jpeg=b"x", width=1920, height=1080, t=0.0), seq=1)
    ks = KillSwitch()
    brain = Brain(
        provider=FakeProvider("test", script=['click 500 500\n', 'done "clicked"\n']),
        decider=decider,
        ring=ring,
        executor=Executor(DryRunBackend(), clock, ks, live=False),
        gate=SafetyGate(decider, mode="off"),
        clock=clock,
        killswitch=ks,
        printer=lambda _: None,
        config=BrainConfig(dry_run=False, app_response_timeout_s=0.01, max_turns=3),
    )
    res = asyncio.run(brain.run("Click the center"))
    assert res.status == "done"
    # Without AX elements in Drive mode, _early_done must be skipped (2 turns run),
    # and _verify_done receives Confirmed actions evidence.
    assert res.turns == 2
    assert len(seen_states) == 1
    assert "Confirmed actions:" in seen_states[0]

