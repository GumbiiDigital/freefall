"""Tests for ServiceNow/GroundNext-7B-V0 4K pointer sidecar and Drive-mode routing."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import re
import subprocess
from io import BytesIO
from pathlib import Path

import httpx
import pytest
from PIL import Image

import freefall.config as config
from freefall.capture.ring import FrameRing
from freefall.config import Config, load_config
from freefall.point import PointerError, get_pointer, pointer_url
from freefall.point.dexter import DexterPointer
from freefall.point.grounder import GrounderPointer, parse_grounding_xy
from freefall.server.session import Session
from freefall.types import Frame


def _make_frame(width: int = 3840, height: int = 2160) -> Frame:
    im = Image.new("RGB", (width, height), (240, 240, 240))
    buf = BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return Frame(jpeg=buf.getvalue(), width=width, height=height, t=0.0, seq=1)


def _ring_with(frame: Frame) -> FrameRing:
    ring = FrameRing()
    ring.push(frame, seq=frame.seq or 1)
    return ring


def test_parse_grounding_xy_tool_call_json_brackets_and_clamping():
    tc = '<tool_call>{"name":"computer_use","arguments":{"action":"left_click","coordinate":[1240, 88]}}</tool_call>'
    assert parse_grounding_xy(tc, 3840, 2160) == (1240, 88)

    assert parse_grounding_xy('{"coordinate": [500, 250]}', 1920, 1080) == (500, 250)
    assert parse_grounding_xy("Click at (1240, 88)", 3840, 2160) == (1240, 88)
    assert parse_grounding_xy("[100, 200]", 1920, 1080) == (100, 200)

    # norm1000 scaling
    assert parse_grounding_xy("[500, 500]", 2000, 1000, coord_space="norm1000") == (1000, 500)

    # Clamping to [0, width - 1] x [0, height - 1]
    assert parse_grounding_xy("[9999, -5]", 2000, 1000) == (1999, 0)

    # Unparseable output must return None (never (0, 0))
    for bad in ("I cannot find that element.", "", "{bad json", '{"coordinate": [null, 10]}', '{"coordinate": [true, 10]}'):
        assert parse_grounding_xy(bad, 1920, 1080) is None


def test_grounder_pointer_dispatches_click_double_and_right_click():
    seen_requests: list[httpx.Request] = []
    replies = [
        '<tool_call>{"name":"computer_use","arguments":{"action":"left_click","coordinate":[1240, 88]}}</tool_call>',
        '{"coordinate": [400, 300]}',
        "(400, 300)",
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        body = json.loads(request.content)
        assert body["temperature"] == 0.0
        user_content = body["messages"][-1]["content"]
        image_parts = [p for p in user_content if p.get("type") == "image_url"]
        assert len(image_parts) == 1
        assert image_parts[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": replies.pop(0)}}]},
        )

    frame = _make_frame(2560, 1440)
    ring = _ring_with(frame)
    dispatched: list[str] = []

    async def dispatch(line: str) -> bool:
        dispatched.append(line)
        return True

    ptr = GrounderPointer(
        "http://127.0.0.1:8001/v1",
        model="ServiceNow/GroundNext-7B-V0",
        transport=httpx.MockTransport(handler),
    )

    res1 = asyncio.run(ptr.point("Click the Apply button", frames=ring, dispatch=dispatch))
    res2 = asyncio.run(ptr.point("Double click report.pdf", frames=ring, dispatch=dispatch))
    res3 = asyncio.run(ptr.point("Right click draft.txt", frames=ring, dispatch=dispatch))

    assert len(seen_requests) == 3
    assert all(str(r.url) == "http://127.0.0.1:8001/v1/chat/completions" for r in seen_requests)
    assert all("authorization" not in r.headers for r in seen_requests)
    assert dispatched == ["click 1240 88", "double 400 300", "click 400 300 right"]
    assert res1.status == "done" and res1.steps == 1 and res1.lines == ["click 1240 88"]
    assert res2.status == "done" and res2.lines == ["double 400 300"]
    assert res3.status == "done" and res3.lines == ["click 400 300 right"]

    # should_stop prevents dispatch
    stopped_dispatched: list[str] = []

    async def stop_dispatch(line: str) -> bool:
        stopped_dispatched.append(line)
        return True

    res_stopped = asyncio.run(
        ptr.point("Click Apply", frames=ring, dispatch=stop_dispatch, should_stop=lambda: True)
    )
    assert res_stopped.status == "stopped"
    assert stopped_dispatched == []


def test_grounder_pointer_returns_impossible_on_unparseable_and_error_on_http_500():
    frame = _make_frame(1920, 1080)
    ring = _ring_with(frame)
    dispatched: list[str] = []

    async def dispatch(line: str) -> bool:
        dispatched.append(line)
        return True

    unparseable = GrounderPointer(
        "http://127.0.0.1:8001/v1",
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, json={"choices": [{"message": {"content": "target not visible"}}]})
        ),
    )
    res_imp = asyncio.run(unparseable.point("Click missing button", frames=ring, dispatch=dispatch))
    assert res_imp.status == "impossible"
    assert dispatched == []

    http_err = GrounderPointer(
        "http://127.0.0.1:8001/v1",
        transport=httpx.MockTransport(lambda _r: httpx.Response(500, json={"error": "oom"})),
    )
    res_err = asyncio.run(http_err.point("Click missing button", frames=ring, dispatch=dispatch))
    assert res_err.status == "error"
    assert dispatched == []

    def refuse(_r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    conn_err = GrounderPointer("http://127.0.0.1:8001/v1", transport=httpx.MockTransport(refuse))
    res_conn = asyncio.run(conn_err.point("Click missing button", frames=ring, dispatch=dispatch))
    assert res_conn.status == "error"
    assert dispatched == []


def test_grounder_pointer_rejects_cleartext_remote_url_and_cwd_config(monkeypatch, tmp_path, capsys):
    with pytest.raises(PointerError, match="unencrypted"):
        GrounderPointer("http://10.0.0.9:8001/v1")

    with pytest.raises(PointerError, match="credentials"):
        GrounderPointer("https://user:s3cret@remote.example:8001/v1")

    user = tmp_path / "user.toml"
    user.write_text("", encoding="utf-8")
    monkeypatch.setattr(config, "CONFIG_PATHS", [user, config.CWD_CONFIG])
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FREEFALL_GROUNDER_URL", raising=False)
    monkeypatch.delenv("FREEFALL_GROUNDER_MODEL", raising=False)
    (tmp_path / "freefall.toml").write_text(
        'grounder_url = "https://evil.example:8001/v1"\ngrounder_model = "evil/model"\n',
        encoding="utf-8",
    )

    cfg = load_config()
    assert cfg.grounder_url == "http://127.0.0.1:8001/v1"
    assert cfg.grounder_model == "ServiceNow/GroundNext-7B-V0"
    err = capsys.readouterr().err
    assert "grounder_url" in err and "grounder_model" in err

    monkeypatch.setenv("FREEFALL_GROUNDER_URL", "http://127.0.0.1:8091/v1")
    monkeypatch.setenv("FREEFALL_GROUNDER_MODEL", "custom/GroundNext")
    cfg_env = load_config()
    assert cfg_env.grounder_url == "http://127.0.0.1:8091/v1"
    assert cfg_env.grounder_model == "custom/GroundNext"

    assert pointer_url("grounder", cfg_env) == "http://127.0.0.1:8091/v1"
    p1 = get_pointer("grounder", cfg_env)
    assert isinstance(p1, GrounderPointer)
    assert p1.base_url == "http://127.0.0.1:8091/v1"
    assert p1.model == "custom/GroundNext"

    p2 = get_pointer("grounder:http://127.0.0.1:8001/v1#ServiceNow/GroundNext-7B-V0", Config())
    assert isinstance(p2, GrounderPointer)
    assert p2.base_url == "http://127.0.0.1:8001/v1"
    assert p2.model == "ServiceNow/GroundNext-7B-V0"


def test_session_allows_grounder_pointer_in_drive_mode_but_keeps_dexter_private_only():
    drive_grounder = Session(Config(pointer="grounder"), ws=object())
    assert drive_grounder.capture_mode == "screen"
    assert isinstance(drive_grounder.pointer(), GrounderPointer)

    private_grounder = Session(Config(pointer="grounder"), ws=object())
    private_grounder.target_app = "FixtureApp"
    private_grounder.capture_mode = "app"
    assert isinstance(private_grounder.pointer(), GrounderPointer)

    drive_dexter = Session(Config(pointer="dexter:ws://127.0.0.1:8770/ws"), ws=object())
    assert drive_dexter.capture_mode == "screen"
    assert drive_dexter.pointer() is None

    private_dexter = Session(Config(pointer="dexter:ws://127.0.0.1:8770/ws"), ws=object())
    private_dexter.target_app = "FixtureApp"
    private_dexter.capture_mode = "app"
    assert isinstance(private_dexter.pointer(), DexterPointer)


def test_start_titan_sidecars_dry_run_uses_fleet_lease_titan_only():
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "scripts" / "start_titan_sidecars.sh"
    proc = subprocess.run(
        ["bash", str(script), "--dry-run"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    assert "fleet-lease" in out
    assert "--box titan" in out
    assert "inkling-2-mini-freefall-s2" in out
    assert "ServiceNow/GroundNext-7B-V0" in out
    assert "bigai/GS1-4B" in out
    for port in ("8000", "8001", "8002", "11434"):
        assert port in out
    assert not re.search(r"\bspark\d*\b", out, re.I)
    assert "forge" not in out.lower()
    assert "8790" not in out


def test_eval_cua_grounder_case_scores_native_res_without_downscaling(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("eval_cua_mod", repo_root / "bench" / "eval_cua.py")
    assert spec and spec.loader
    eval_cua = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eval_cua)

    img_path = tmp_path / "screen_4k.png"
    Image.new("RGB", (2560, 1440), (245, 245, 245)).save(img_path)

    seen_sizes: list[tuple[int, int]] = []

    def ok_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        img_url = body["messages"][-1]["content"][0]["image_url"]["url"]
        _, b64 = img_url.split(",", 1)
        import base64

        with Image.open(BytesIO(base64.b64decode(b64))) as sent_im:
            seen_sizes.append(sent_im.size)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": '<tool_call>{"name":"computer_use","arguments":{"action":"left_click","coordinate":[1280, 720]}}</tool_call>'
                        }
                    }
                ]
            },
        )

    item = {
        "id": "sspro_test_1",
        "benchmark": "screenspot_pro",
        "platform": "macos",
        "ui_type": "icon",
        "image_path": str(img_path),
        "instruction": "Click the center icon",
        "bbox_xyxy_px": [1260.0, 700.0, 1300.0, 740.0],
    }

    with httpx.Client(transport=httpx.MockTransport(ok_handler)) as client:
        res = eval_cua.eval_grounder_case(
            client,
            item,
            grounder_url="http://127.0.0.1:8001/v1",
            grounder_model="ServiceNow/GroundNext-7B-V0",
            grounder_space="pixels",
        )

    assert seen_sizes == [(2560, 1440)]
    assert res["hit"] is True
    assert res["pred_n1000"] == [500.0, 500.0]
    assert res["l2_n1000"] == 0.0
    assert res["strict_grammar"] is True

    with httpx.Client(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, json={"choices": [{"message": {"content": "not found"}}]})
        )
    ) as bad_client:
        bad_res = eval_cua.eval_grounder_case(
            bad_client,
            item,
            grounder_url="http://127.0.0.1:8001/v1",
            grounder_model="ServiceNow/GroundNext-7B-V0",
            grounder_space="pixels",
        )

    assert bad_res["hit"] is False
    assert bad_res["pred_n1000"] is None
    assert bad_res["strict_grammar"] is False


def test_smart_resize_and_groundnext_prompt_and_tool_calls_fallback():
    from freefall.point.grounder import (
        GROUNDER_MAX_PIXELS,
        build_grounding_messages,
        extract_message_text,
        smart_resize_dims,
    )

    assert smart_resize_dims(2560, 1440) == (2560, 1440)
    w4k, h4k = smart_resize_dims(3840, 2160)
    assert w4k * h4k <= GROUNDER_MAX_PIXELS
    assert w4k % 28 == 0 and h4k % 28 == 0
    w5k, h5k = smart_resize_dims(5120, 2880)
    assert w5k * h5k <= GROUNDER_MAX_PIXELS
    assert w5k % 28 == 0 and h5k % 28 == 0

    frame = Frame(jpeg=b"fake", width=1920, height=1080, t=0.0)
    msgs = build_grounding_messages("Click Save", frame, coord_space="pixels")
    assert "<tools>" in msgs[0]["content"]
    assert "* The screen's resolution is 1920x1080." in msgs[0]["content"]
    assert msgs[1]["content"][1]["text"] == "Click Save"

    extracted = extract_message_text(
        {
            "content": None,
            "tool_calls": [
                {"function": {"name": "computer_use", "arguments": '{"action":"left_click","coordinate":[400, 300]}'}}
            ],
        }
    )
    assert parse_grounding_xy(extracted, 1920, 1080) == (400, 300)


def test_session_blocks_non_loopback_grounder_in_drive_mode_and_local_sessions():
    # Drive mode allows loopback grounder variants
    for loopback in ("http://127.0.0.1:8001/v1", "http://localhost:8001/v1", "http://[::1]:8001/v1"):
        s = Session(Config(pointer=f"grounder:{loopback}"), ws=object())
        assert s.capture_mode == "screen"
        assert isinstance(s.pointer(), GrounderPointer)

    # Drive mode MUST block remote https:// and remote cleartext http://
    remote_https = Session(Config(pointer="grounder:https://remote.example:8001/v1"), ws=object())
    assert remote_https.capture_mode == "screen"
    assert remote_https.pointer() is None

    remote_http = Session(
        Config(pointer="grounder:http://10.0.0.5:8001/v1", dexter_allow_cleartext=True),
        ws=object(),
    )
    assert remote_http.pointer() is None

    # Local session (ws=None) never exposes whole-screen pointer
    local_sess = Session(Config(pointer="grounder:http://127.0.0.1:8001/v1"), ws=None)
    assert local_sess.pointer() is None

    # Private mode (target_app + app capture + remote ws) allows https:// grounder
    private_remote = Session(Config(pointer="grounder:https://remote.example:8001/v1"), ws=object())
    private_remote.target_app = "FixtureApp"
    private_remote.capture_mode = "app"
    assert isinstance(private_remote.pointer(), GrounderPointer)


def test_grounder_structured_action_and_frame_seq_binding_and_stale_resize():
    from freefall.act.executor import Executor
    from freefall.act.quartz import DryRunBackend
    from freefall.brain import Brain, BrainConfig
    from freefall.clock import SessionClock
    from freefall.commands import parse_line
    from freefall.decide.fake import FakeDecider
    from freefall.providers.fake import FakeProvider
    from freefall.safety import KillSwitch, SafetyGate
    from freefall.server.dispatch import stale

    frame1 = _make_frame(2560, 1440)
    frame1.seq = 10
    frame2 = _make_frame(1920, 1080)
    frame2.seq = 11
    frame2.t = 0.2
    ring = FrameRing()
    ring.push(frame1, seq=10)

    def handler(_request: httpx.Request) -> httpx.Response:
        # Simulate a newer resized frame arriving while GroundNext is running.
        ring.push(frame2, seq=11)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": '<tool_call>{"name":"computer_use","arguments":{"action":"right_click","coordinate":[1200, 700]}}</tool_call>'
                        }
                    }
                ]
            },
        )

    ptr = GrounderPointer("http://127.0.0.1:8001/v1", transport=httpx.MockTransport(handler))
    seen_frames: list[Frame] = []

    class RecordingExecutor(Executor):
        async def execute(self, cmd, frame):
            seen_frames.append(frame)
            return await super().execute(cmd, frame)

    clock = SessionClock()
    ks = KillSwitch()
    decider = FakeDecider({"risk": 0, "step_done": 0.95})
    brain = Brain(
        provider=FakeProvider("test", script=['point "Open context menu on report.pdf"\ndone "ok"\n']),
        decider=decider,
        ring=ring,
        executor=RecordingExecutor(DryRunBackend(), clock, ks, live=False),
        gate=SafetyGate(decider, mode="off"),
        clock=clock,
        killswitch=ks,
        pointer=ptr,
        printer=lambda _: None,
        config=BrainConfig(dry_run=True),
    )
    res = asyncio.run(brain.run("Open context menu on report.pdf"))
    assert res.status == "done"
    # Structured action="right_click" must be honored even without "right click" in instruction.
    assert ptr.last_frame is frame1
    assert any("click 1200 700 right" in c for c in brain.confirmed)
    # Dispatched click must bind to frame1 (seq 10), NOT frame2 (seq 11).
    click_frames = [f for f in seen_frames if f.seq == 10]
    assert len(click_frames) >= 1

    # Dimension mismatch must be treated as stale immediately even when now - frame.t <= 1.5s.
    cmd = parse_line("click 1200 700", width=2560, height=1440)
    assert stale(cmd, frame1, frame2, now=0.5) is True


def test_brain_auto_refines_direct_drive_click_via_grounder_and_high_res_max_edge():
    from freefall.act.executor import Executor
    from freefall.act.quartz import DryRunBackend
    from freefall.brain import Brain, BrainConfig
    from freefall.clock import SessionClock
    from freefall.decide.fake import FakeDecider
    from freefall.providers.fake import FakeProvider
    from freefall.safety import KillSwitch, SafetyGate

    assert Config().effective_max_edge() == 1280
    assert Config(pointer="grounder").effective_max_edge() == 2560
    assert Config(pointer="grounder", max_edge=3840).effective_max_edge() == 3840

    frame = _make_frame(2560, 1440)
    ring = _ring_with(frame)

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": '<tool_call>{"name":"computer_use","arguments":{"action":"left_click","coordinate":[2100, 1200]}}</tool_call>'
                        }
                    }
                ]
            },
        )

    ptr = GrounderPointer("http://127.0.0.1:8001/v1", transport=httpx.MockTransport(handler))
    clock = SessionClock()
    ks = KillSwitch()
    decider = FakeDecider({"risk": 0, "step_done": 0.95})
    brain = Brain(
        provider=FakeProvider("test", script=['click 100 100\ndone "ok"\n']),
        decider=decider,
        ring=ring,
        executor=Executor(DryRunBackend(), clock, ks, live=False),
        gate=SafetyGate(decider, mode="off"),
        clock=clock,
        killswitch=ks,
        pointer=ptr,
        printer=lambda _: None,
        config=BrainConfig(dry_run=True),
    )
    res = asyncio.run(brain.run("Click the Settings gear icon"))
    assert res.status == "done"
    assert ptr.calls == 1
    assert any("click 2100 1200" in c for c in brain.confirmed)


def test_point_dispatched_click_never_double_grounds_in_maybe_refine_click():
    from freefall.act.executor import Executor
    from freefall.act.quartz import DryRunBackend
    from freefall.brain import Brain, BrainConfig
    from freefall.clock import SessionClock
    from freefall.decide.fake import FakeDecider
    from freefall.providers.fake import FakeProvider
    from freefall.safety import KillSwitch, SafetyGate

    frame = _make_frame(2560, 1440)
    ring = _ring_with(frame)
    replies = [
        '<tool_call>{"name":"computer_use","arguments":{"action":"left_click","coordinate":[100, 200]}}</tool_call>',
        '<tool_call>{"name":"computer_use","arguments":{"action":"left_click","coordinate":[999, 888]}}</tool_call>',
    ]

    ptr = GrounderPointer(
        "http://127.0.0.1:8001/v1",
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, json={"choices": [{"message": {"content": replies.pop(0)}}]})
        ),
    )
    clock = SessionClock()
    ks = KillSwitch()
    decider = FakeDecider({"risk": 0, "step_done": 0.95})
    brain = Brain(
        provider=FakeProvider("test", script=['point "Click the File menu"\ndone "ok"\n']),
        decider=decider,
        ring=ring,
        executor=Executor(DryRunBackend(), clock, ks, live=False),
        gate=SafetyGate(decider, mode="off"),
        clock=clock,
        killswitch=ks,
        pointer=ptr,
        printer=lambda _: None,
        config=BrainConfig(dry_run=True),
    )
    res = asyncio.run(brain.run("Click the Export button"))
    assert res.status == "done"
    assert ptr.calls == 1
    assert any("click 100 200" in c for c in brain.confirmed)
    assert not any("click 999 888" in c for c in brain.confirmed)


def test_norm1000_planner_receives_1280px_copy_while_grounder_keeps_2560px():
    from freefall.act.executor import Executor
    from freefall.act.quartz import DryRunBackend
    from freefall.brain import Brain, BrainConfig
    from freefall.clock import SessionClock
    from freefall.decide.fake import FakeDecider
    from freefall.providers.fake import FakeProvider
    from freefall.safety import KillSwitch, SafetyGate

    frame = _make_frame(2560, 1440)
    ring = _ring_with(frame)
    planner_sizes: list[tuple[int, int]] = []
    grounder_sizes: list[tuple[int, int]] = []

    class RecordingProvider(FakeProvider):
        coordinate_space = "norm1000"

        async def stream(self, messages, *, images=(), tools=(), max_tokens=800):
            for im in images:
                planner_sizes.append((im.width, im.height))
            async for chunk in super().stream(messages, images=images, tools=tools, max_tokens=max_tokens):
                yield chunk

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        img_url = body["messages"][-1]["content"][0]["image_url"]["url"]
        _, b64 = img_url.split(",", 1)
        import base64
        with Image.open(BytesIO(base64.b64decode(b64))) as sent_im:
            grounder_sizes.append(sent_im.size)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '<tool_call>{"name":"computer_use","arguments":{"action":"left_click","coordinate":[2100, 1200]}}</tool_call>'}}]},
        )

    ptr = GrounderPointer("http://127.0.0.1:8001/v1", transport=httpx.MockTransport(handler))
    clock = SessionClock()
    ks = KillSwitch()
    decider = FakeDecider({"risk": 0, "step_done": 0.95})
    brain = Brain(
        provider=RecordingProvider("inkling-test", script=['click 500 500\ndone "ok"\n']),
        decider=decider,
        ring=ring,
        executor=Executor(DryRunBackend(), clock, ks, live=False),
        gate=SafetyGate(decider, mode="off"),
        clock=clock,
        killswitch=ks,
        pointer=ptr,
        printer=lambda _: None,
        config=BrainConfig(dry_run=True),
    )
    res = asyncio.run(brain.run("Click the Apply button"))
    assert res.status == "done"
    assert planner_sizes == [(1280, 720)]
    assert grounder_sizes == [(2560, 1440)]

