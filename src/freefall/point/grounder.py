"""GrounderPointer: 4K high-resolution vision pointer sidecar (ServiceNow/GroundNext-7B-V0).

Calls an OpenAI-compatible `/v1/chat/completions` endpoint on loopback (zero
API key required) with the full-resolution frame, parses `(x, y)` coordinates
from Qwen2.5-VL / GroundNext tool-call or coordinate outputs, clamps them cleanly
to `[0, width - 1] x [0, height - 1]`, and dispatches `click` / `double` /
`click ... right` through the caller's safety gate.
"""
from __future__ import annotations

import io
import json
import math
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import urlsplit

import httpx
from PIL import Image

from ..config import _is_loopback
from ..providers._http import client as pooled_http_client
from ..types import Frame
from .dexter import PointResult, PointerError

DEFAULT_GROUNDER_URL = "http://127.0.0.1:8001/v1"
DEFAULT_GROUNDER_MODEL = "ServiceNow/GroundNext-7B-V0"
GROUNDER_MAX_PIXELS = 6_000_000
GROUNDER_MIN_PIXELS = 78_400
GROUNDER_FACTOR = 28

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S | re.I)
_COORD_KEY_RE = re.compile(
    r"""["']?coordinates?["']?\s*[:=]\s*[\[\(]\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*[\]\)]""",
    re.I,
)
_PAIR_RE = re.compile(r"[\(\[]\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*[\)\]]")

_DOUBLE_RE = re.compile(r"\bdouble[\s-]*click\b", re.I)
_RIGHT_RE = re.compile(r"\b(?:right|context|secondary)[\s-]*click\b", re.I)
_MIDDLE_RE = re.compile(r"\bmiddle[\s-]*click\b", re.I)

# Exact system prompt from ServiceNow/GroundNext-7B-V0 (`groundcua.py`).
GROUNDNEXT_SYSTEM_PROMPT = """You are a helpful assistant.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{{"type": "function", "function": {{"name": "computer_use", "description": "Use a mouse and keyboard to interact with a computer, and take screenshots.\\n* This is an interface to a desktop GUI. You do not have access to a terminal or applications menu. You must click on desktop icons to start applications.\\n* Some applications may take time to start or process actions, so you may need to wait and take successive screenshots to see the results of your actions. E.g. if you click on Firefox and a window doesn't open, try wait and taking another screenshot.\\n* The screen's resolution is {width}x{height}.\\n* Whenever you intend to move the cursor to click on an element like an icon, you should consult a screenshot to determine the coordinates of the element before moving the cursor.\\n* If you tried clicking on a program or link but it failed to load, even after waiting, try adjusting your cursor position so that the tip of the cursor visually falls on the element that you want to click.\\n* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. Don't click boxes on their edges unless asked.", "parameters": {{"properties": {{"action": {{"description": "The action to perform. The available actions are:\\n* `key`: Performs key down presses on the arguments passed in order, then performs key releases in reverse order.\\n* `type`: Type a string of text on the keyboard.\\n* `mouse_move`: Move the cursor to a specified (x, y) pixel coordinate on the screen.\\n* `left_click`: Click the left mouse button.\\n* `left_click_drag`: Click and drag the cursor to a specified (x, y) pixel coordinate on the screen.\\n* `right_click`: Click the right mouse button.\\n* `middle_click`: Click the middle mouse button.\\n* `double_click`: Double-click the left mouse button.\\n* `scroll`: Performs a scroll of the mouse scroll wheel.\\n* `wait`: Wait specified seconds for the change to happen.\\n* `terminate`: Terminate the current task and report its completion status.", "enum": ["key", "type", "mouse_move", "left_click", "left_click_drag", "right_click", "middle_click", "double_click", "scroll", "wait", "terminate"], "type": "string"}}, "keys": {{"description": "Required only by `action=key`.", "type": "array"}}, "text": {{"description": "Required only by `action=type`.", "type": "string"}}, "coordinate": {{"description": "(x, y): The x (pixels from the left edge) and y (pixels from the top edge) coordinates to move the mouse to. Required only by `action=mouse_move`, `action=left_click_drag`, `action=left_click`, `action=right_click`, `action=double_click`.", "type": "array"}}, "pixels": {{"description": "The amount of scrolling to perform. Positive values scroll up, negative values scroll down. Required only by `action=scroll`.", "type": "number"}}, "time": {{"description": "The seconds to wait. Required only by `action=wait`.", "type": "number"}}, "status": {{"description": "The status of the task. Required only by `action=terminate`.", "type": "string", "enum": ["success", "failure"]}}}}, "required": ["action"], "type": "object"}}}}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{{"name": <function-name>, "arguments": <args-json-object>}}
</tool_call>"""


def smart_resize_dims(
    width: int,
    height: int,
    *,
    factor: int = GROUNDER_FACTOR,
    min_pixels: int = GROUNDER_MIN_PIXELS,
    max_pixels: int = GROUNDER_MAX_PIXELS,
) -> tuple[int, int]:
    """Compute GroundNext/Qwen2.5-VL resized `(width, height)` when exceeding `max_pixels`."""
    if width <= 0 or height <= 0:
        return width, height
    if width * height <= max_pixels:
        return width, height
    beta = math.sqrt((width * height) / max_pixels)
    w_bar = max(factor, math.floor(width / beta / factor) * factor)
    h_bar = max(factor, math.floor(height / beta / factor) * factor)
    if w_bar * h_bar < min_pixels:
        alpha = math.sqrt(min_pixels / max(1, w_bar * h_bar))
        w_bar = math.ceil(w_bar * alpha / factor) * factor
        h_bar = math.ceil(h_bar * alpha / factor) * factor
    return w_bar, h_bar


def prepare_frame_for_grounding(
    frame: Frame,
    *,
    max_pixels: int = GROUNDER_MAX_PIXELS,
    quality: int = 90,
) -> Frame:
    """Cap >6M-pixel frames (4K/5K) to GroundNext's trained pixel budget while keeping <=1440p untouched."""
    target_w, target_h = smart_resize_dims(frame.width, frame.height, max_pixels=max_pixels)
    if (target_w, target_h) == (frame.width, frame.height):
        return frame
    with Image.open(io.BytesIO(frame.jpeg)) as im:
        resized = im.convert("RGB").resize((target_w, target_h), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        resized.save(buf, format="JPEG", quality=quality)
    return Frame(jpeg=buf.getvalue(), width=target_w, height=target_h, t=frame.t, seq=frame.seq)


def extract_message_text(msg: dict[str, Any]) -> str:
    """Extract grounding text from OpenAI `message.content` or `message.tool_calls`."""
    raw_content = msg.get("content")
    if isinstance(raw_content, str) and raw_content.strip():
        return raw_content
    if isinstance(raw_content, list):
        joined = "\n".join(
            p.get("text", "") for p in raw_content if isinstance(p, dict) and isinstance(p.get("text"), str)
        )
        if joined.strip():
            return joined
    tool_calls = msg.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        first = tool_calls[0]
        if isinstance(first, dict):
            fn = first.get("function")
            if isinstance(fn, dict):
                return json.dumps(fn)
    return ""


def check_grounder_url(url: str, *, allow_cleartext: bool = False) -> str:
    """Validate a grounder HTTP(S) base URL without echoing credentials."""
    try:
        parts = urlsplit(url)
        host = parts.hostname
        _ = parts.port
    except ValueError:
        raise PointerError("grounder url is not a valid URL") from None
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise PointerError("grounder url must not contain credentials")
    if parts.scheme not in ("http", "https") or not host:
        raise PointerError("grounder url must be an http:// or https:// URL")
    if parts.scheme == "http" and not _is_loopback(host) and not allow_cleartext:
        raise PointerError(
            f"{url} would send frames over cleartext http:// unencrypted. Use https://, an SSH tunnel to "
            "127.0.0.1, or set FREEFALL_DEXTER_ALLOW_CLEARTEXT=1 on a network you trust"
        )
    return url.rstrip("/")


def cleartext_remote_http(url: str) -> bool:
    parts = urlsplit(url)
    return parts.scheme == "http" and not _is_loopback(parts.hostname)


def _num(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _extract_xy_from_obj(obj: Any) -> tuple[float, float] | None:
    if not isinstance(obj, dict):
        return None
    args = obj.get("arguments", obj)
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = obj
    if isinstance(args, dict):
        for key in ("coordinate", "coordinates", "point"):
            val = args.get(key)
            if isinstance(val, (list, tuple)) and len(val) >= 2:
                x, y = _num(val[0]), _num(val[1])
                if x is not None and y is not None:
                    return x, y
        if "x" in args and "y" in args:
            x, y = _num(args["x"]), _num(args["y"])
            if x is not None and y is not None:
                return x, y
    return None


def parse_grounding_xy(
    text: str,
    width: int,
    height: int,
    *,
    coord_space: str = "pixels",
) -> tuple[int, int] | None:
    """Parse `(x, y)` coordinates from GroundNext / Qwen2.5-VL output and clamp to frame bounds."""
    if not text or width <= 0 or height <= 0:
        return None
    if coord_space not in ("pixels", "norm1000"):
        raise ValueError(f"unknown coord_space {coord_space!r}")

    raw_xy: tuple[float, float] | None = None

    # 1. Explicit <tool_call>...</tool_call> JSON
    for block in _TOOL_CALL_RE.findall(text):
        try:
            obj = json.loads(block)
        except ValueError:
            continue
        raw_xy = _extract_xy_from_obj(obj)
        if raw_xy is not None:
            break

    # 2. Any inline JSON object {...}
    if raw_xy is None:
        decoder = json.JSONDecoder()
        for idx, ch in enumerate(text):
            if ch != "{":
                continue
            try:
                obj, _ = decoder.raw_decode(text[idx:])
            except ValueError:
                continue
            raw_xy = _extract_xy_from_obj(obj)
            if raw_xy is not None:
                break

    # 3. Explicit coordinate=[x, y] or coordinate: (x, y)
    if raw_xy is None:
        m = _COORD_KEY_RE.search(text)
        if m:
            raw_xy = (float(m.group(1)), float(m.group(2)))

    # 4. Bare (x, y) or [x, y]
    if raw_xy is None:
        m = _PAIR_RE.search(text)
        if m:
            raw_xy = (float(m.group(1)), float(m.group(2)))

    if raw_xy is None:
        return None

    rx, ry = raw_xy
    if not (math.isfinite(rx) and math.isfinite(ry)):
        return None

    if coord_space == "norm1000":
        px = round(rx * width / 1000.0)
        py = round(ry * height / 1000.0)
    else:
        px = round(rx)
        py = round(ry)

    px = max(0, min(width - 1, px))
    py = max(0, min(height - 1, py))
    return px, py


_ACTION_MAP: dict[str, tuple[str, str]] = {
    "left_click": ("click", ""),
    "click": ("click", ""),
    "double_click": ("double", ""),
    "double": ("double", ""),
    "right_click": ("click", "right"),
    "middle_click": ("click", "middle"),
}


def _extract_action_from_obj(obj: Any) -> tuple[str, str] | None:
    if not isinstance(obj, dict):
        return None
    args = obj.get("arguments", obj)
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = obj
    if isinstance(args, dict):
        raw_action = args.get("action")
        if isinstance(raw_action, str):
            mapped = _ACTION_MAP.get(raw_action.strip().lower())
            if mapped is not None:
                return mapped
    return None


def parse_grounding_action(text: str) -> tuple[str, str] | None:
    """Extract structured `(verb, button)` from GroundNext `<tool_call>` or inline JSON."""
    if not text:
        return None
    for block in _TOOL_CALL_RE.findall(text):
        try:
            obj = json.loads(block)
        except ValueError:
            continue
        act = _extract_action_from_obj(obj)
        if act is not None:
            return act
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[idx:])
        except ValueError:
            continue
        act = _extract_action_from_obj(obj)
        if act is not None:
            return act
    return None


def infer_action_verb(instruction: str) -> tuple[str, str]:
    """Map an instruction string to Freefall's `(verb, button)` command pair."""
    if _DOUBLE_RE.search(instruction):
        return "double", ""
    if _RIGHT_RE.search(instruction):
        return "click", "right"
    if _MIDDLE_RE.search(instruction):
        return "click", "middle"
    return "click", ""


def resolve_action_verb(instruction: str, model_text: str) -> tuple[str, str]:
    """Resolve `(verb, button)` using explicit instruction verbs first, then GroundNext JSON `action`."""
    if _DOUBLE_RE.search(instruction):
        return "double", ""
    if _RIGHT_RE.search(instruction):
        return "click", "right"
    if _MIDDLE_RE.search(instruction):
        return "click", "middle"
    parsed = parse_grounding_action(model_text)
    if parsed is not None:
        return parsed
    return "click", ""


def build_grounding_messages(
    instruction: str,
    frame: Frame,
    *,
    coord_space: str = "pixels",
) -> list[dict[str, Any]]:
    """Build OpenAI Chat Completions messages matching GroundNext-7B-V0's trained schema."""
    if coord_space == "norm1000":
        sys_prompt = GROUNDNEXT_SYSTEM_PROMPT.format(width=1000, height=1000)
    else:
        sys_prompt = GROUNDNEXT_SYSTEM_PROMPT.format(width=frame.width, height=frame.height)
    return [
        {"role": "system", "content": sys_prompt},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": frame.data_url()}},
                {"type": "text", "text": instruction.strip()},
            ],
        },
    ]


class GrounderPointer:
    """One-shot 4K vision grounding pointer backed by ServiceNow/GroundNext-7B-V0."""

    name = "grounder"

    def __init__(
        self,
        base_url: str = DEFAULT_GROUNDER_URL,
        model: str = DEFAULT_GROUNDER_MODEL,
        *,
        coord_space: str = "pixels",
        api_key: str | None = None,
        timeout_s: float = 15.0,
        guard: Callable[[bytes], None] | None = None,
        allow_cleartext: bool = False,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        if coord_space not in ("pixels", "norm1000"):
            raise ValueError(f"unknown coord_space {coord_space!r}")
        self.base_url = check_grounder_url(base_url, allow_cleartext=allow_cleartext)
        self.model = (model or DEFAULT_GROUNDER_MODEL).strip()
        self.coord_space = coord_space
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.guard = guard
        self._transport = transport
        self.last_frame: Frame | None = None
        self.calls: int = 0
        self.input_tokens: int = 0
        self.output_tokens: int = 0
        self.spec: str = f"grounder:{self.model}"

    async def _request_grounding(
        self,
        instruction: str,
        frame: Frame,
    ) -> tuple[tuple[int, int] | None, str, float]:
        """Run one GroundNext request on `frame` and return `(xy_in_frame, raw_text, inf_ms)`."""
        if self.guard is not None:
            self.guard(frame.jpeg)

        sent_frame = prepare_frame_for_grounding(frame)
        payload = {
            "model": self.model,
            "messages": build_grounding_messages(instruction, sent_frame, coord_space=self.coord_space),
            "temperature": 0.0,
            "max_tokens": 128,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        t_req = time.perf_counter()
        if self._transport is not None:
            async with httpx.AsyncClient(
                timeout=self.timeout_s,
                trust_env=False,
                transport=self._transport,
            ) as client:
                resp = await client.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    headers=headers,
                )
                resp.raise_for_status()
                data = resp.json()
        else:
            client = pooled_http_client(self.base_url)
            resp = await client.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=headers,
                timeout=self.timeout_s,
            )
            resp.raise_for_status()
            data = resp.json()

        inf_ms = (time.perf_counter() - t_req) * 1000
        self.calls += 1
        usage = data.get("usage") if isinstance(data, dict) else None
        if isinstance(usage, dict):
            self.input_tokens += int(usage.get("prompt_tokens") or 0)
            self.output_tokens += int(usage.get("completion_tokens") or 0)

        content = ""
        try:
            choices = data.get("choices") or []
            if choices:
                msg = choices[0].get("message") or {}
                content = extract_message_text(msg)
        except Exception:
            content = ""

        xy = parse_grounding_xy(content, sent_frame.width, sent_frame.height, coord_space=self.coord_space)
        if xy is not None and (sent_frame.width, sent_frame.height) != (frame.width, frame.height):
            sx = frame.width / sent_frame.width
            sy = frame.height / sent_frame.height
            xy = (
                max(0, min(frame.width - 1, round(xy[0] * sx))),
                max(0, min(frame.height - 1, round(xy[1] * sy))),
            )
        return xy, content, inf_ms

    async def locate(self, target: str, frame: Frame) -> tuple[int, int] | None:
        """Locate `target` on `frame` in `frame` pixel coordinates (used by Live Resolver & Brain refinement)."""
        if not (target or "").strip():
            return None
        self.last_frame = frame
        try:
            xy, _, _ = await self._request_grounding(target, frame)
        except Exception:
            return None
        return xy

    async def point(
        self,
        instruction: str,
        *,
        frames,
        dispatch: Callable[[str], Awaitable[bool]],
        should_stop: Callable[[], bool] = lambda: False,
        stop_after_press: bool = False,
    ) -> PointResult:
        self.last_frame = None
        if not (instruction or "").strip():
            return PointResult("error", "empty instruction")
        if should_stop():
            return PointResult("stopped", "interrupted")

        t0 = time.perf_counter()
        frame = frames.newest()
        if frame is None:
            return PointResult("error", "no frame")
        self.last_frame = frame
        if self.guard is not None:
            try:
                self.guard(frame.jpeg)
            except Exception as exc:
                return PointResult("error", f"frame guard: {exc}")

        try:
            xy, content, inf_ms = await self._request_grounding(instruction, frame)
        except (httpx.HTTPError, TimeoutError, ValueError) as exc:
            return PointResult("error", f"grounder request failed: {type(exc).__name__}")
        except Exception as exc:
            return PointResult("error", f"frame guard: {exc}")

        if xy is None:
            return PointResult(
                "impossible",
                "could not parse coordinates from grounder output",
                steps=1,
                step_ms=[inf_ms],
                inference_ms=[inf_ms],
            )

        if should_stop():
            return PointResult("stopped", "interrupted", steps=1, step_ms=[inf_ms], inference_ms=[inf_ms])

        verb, button = resolve_action_verb(instruction, content)
        line = f"{verb} {xy[0]} {xy[1]} {button}" if button else f"{verb} {xy[0]} {xy[1]}"

        try:
            ok = await dispatch(line)
        except Exception as exc:
            return PointResult(
                "stopped",
                f"dispatch failed: {type(exc).__name__}",
                steps=1,
                step_ms=[inf_ms],
                inference_ms=[inf_ms],
                lines=[line],
            )
        if not ok:
            return PointResult(
                "stopped",
                f"command not run: {line}",
                steps=1,
                step_ms=[inf_ms],
                inference_ms=[inf_ms],
                lines=[line],
            )

        total_ms = (time.perf_counter() - t0) * 1000
        return PointResult(
            "pressed" if stop_after_press else "done",
            steps=1,
            step_ms=[inf_ms],
            inference_ms=[inf_ms],
            lines=[line],
            first_press_ms=total_ms,
        )


async def probe(
    url: str,
    key: str | None = None,
    timeout: float = 3.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> str:
    """Probe the grounder `/v1/models` endpoint without sending any frames."""
    base = url.rstrip("/")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    client_kwargs: dict[str, Any] = {"timeout": timeout, "trust_env": False}
    if transport is not None:
        client_kwargs["transport"] = transport
    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(**client_kwargs) as client:
            resp = await client.get(f"{base}/models", headers=headers)
            resp.raise_for_status()
            data = resp.json()
    except Exception as exc:
        raise PointerError(f"cannot reach {url} ({type(exc).__name__})") from exc
    models = [m.get("id") for m in data.get("data", []) if isinstance(m, dict) and m.get("id")]
    ms = (time.perf_counter() - t0) * 1000
    label = models[0] if models else "ready"
    return f"model {label}, probe {ms:.0f} ms"
