"""Pointer lanes: a fast model that does the mouse work for one instruction.

The planner (any provider) writes `point "Click the Search button"`. The brain
hands the instruction to the configured pointer, which watches the target
app's frames and returns ordinary command lines (move, click, double, drag,
scroll). Each line goes through the safety gate and the client like any other.

    pointer = ""                          off (default)
    pointer = "dexter"                    dexter-server at FREEFALL_DEXTER_URL
    pointer = "dexter:ws://host:8765/ws"  dexter-server at that URL
"""
from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Protocol

from ..config import Config, split_spec
from .dexter import DexterPointer, PointerError, PointResult, check_url, cleartext_remote
from .grounder import DEFAULT_GROUNDER_MODEL, DEFAULT_GROUNDER_URL, GrounderPointer, check_grounder_url

__all__ = [
    "Pointer",
    "PointResult",
    "PointerError",
    "GrounderPointer",
    "get_pointer",
    "pointer_url",
    "grounder_spec",
    "guard_for",
]


class Pointer(Protocol):
    name: str

    async def point(self, instruction: str, *, frames, dispatch: Callable[[str], Awaitable[bool]],
                    should_stop: Callable[[], bool] = ...) -> PointResult: ...


def grounder_spec(spec: str, cfg: Config) -> tuple[str, str]:
    """Resolve `grounder[:model | :http(s)://...[#model]]` into `(base_url, model)`."""
    vendor, rest = split_spec(spec)
    if vendor != "grounder":
        raise PointerError(f"unknown pointer {spec!r}")
    default_url = cfg.grounder_url or DEFAULT_GROUNDER_URL
    default_model = cfg.grounder_model or DEFAULT_GROUNDER_MODEL
    if not rest:
        url, model = default_url, default_model
    elif "://" in rest:
        if "#" in rest:
            u, m = rest.split("#", 1)
            url, model = u.strip(), m.strip() or default_model
        else:
            url, model = rest, default_model
    else:
        url, model = default_url, rest
    checked = check_grounder_url(url, allow_cleartext=bool(cfg.dexter_allow_cleartext))
    return checked, model


def pointer_url(spec: str, cfg: Config) -> str:
    vendor, rest = split_spec(spec)
    if vendor == "grounder":
        url, _ = grounder_spec(spec, cfg)
        return url
    if vendor != "dexter":
        raise PointerError(f"unknown pointer {spec!r} (use dexter, dexter:ws://host:port/ws, or grounder)")
    url = rest or cfg.dexter_url
    if not url:
        raise PointerError("pointer dexter needs FREEFALL_DEXTER_URL (for example ws://127.0.0.1:8770/ws)")
    check_url(url)
    if cleartext_remote(url) and not cfg.dexter_allow_cleartext:
        raise PointerError(
            f"{url} would send app frames to another host unencrypted. Use wss:// or an SSH tunnel to a "
            "127.0.0.1 port, or set FREEFALL_DEXTER_ALLOW_CLEARTEXT=1 on a network you trust")
    return url


def guard_for(cfg: Config) -> Callable[[bytes], None] | None:
    """privacy.check against cfg.pointer_guard_box, or None when unset."""
    if not cfg.pointer_guard_box:
        return None
    try:
        x0, y0, x1, y1 = (int(v) for v in cfg.pointer_guard_box.split(","))
    except ValueError as exc:
        raise PointerError("pointer_guard_box must be x0,y0,x1,y1") from exc
    from ..privacy import check

    return lambda jpeg: check(jpeg, (x0, y0, x1, y1))


def get_pointer(spec: str, cfg: Config) -> Pointer | None:
    if not spec or spec.strip().lower() in ("off", "none"):
        return None
    vendor, _ = split_spec(spec)
    if vendor == "grounder":
        url, model = grounder_spec(spec, cfg)
        return GrounderPointer(
            url,
            model=model,
            api_key=cfg.api_key("grounder"),
            timeout_s=cfg.pointer_max_seconds,
            guard=guard_for(cfg),
            allow_cleartext=bool(cfg.dexter_allow_cleartext),
        )
    from .. import __version__

    return DexterPointer(
        pointer_url(spec, cfg),
        key=cfg.api_key("dexter"),
        max_seconds=cfg.pointer_max_seconds,
        max_presses=cfg.pointer_max_presses,
        guard=guard_for(cfg),
        package_version=f"freefall-{__version__}",
    )
