"""Local bigai/GS1-4B System-One decider sidecar adapter.

Speaks `POST /v1/systemone` on loopback (zero API key required) using the same
`noul` / `choice` / `score` schema as TypeSafe System One, serializing state as
compact plain text (no raw image bytes), and gracefully falling back to
`LocalDecider` if the sidecar is unreachable, slow, or returns an error.
"""
from __future__ import annotations

import json
import logging
import os
from collections.abc import Sequence
from time import perf_counter
from urllib.parse import urlsplit

import httpx

from ..config import Config, _is_loopback
from ..providers._http import client as pooled_http_client
from ..types import Frame
from .base import Answer, Decider, Question
from .local import LocalDecider
from .structured import answers, levels, validate

log = logging.getLogger(__name__)

DEFAULT_GS1_MODEL = "GS1-4B"
DEFAULT_GS1_URL = "http://127.0.0.1:8002/v1"


def _validate_base_url(url: str, *, allow_cleartext: bool = False) -> str:
    """Validate a GS1 base URL without echoing credentials in errors."""
    try:
        parts = urlsplit(url)
        host = parts.hostname
        _ = parts.port
    except ValueError:
        raise ValueError("gs1 base URL is not a valid URL") from None
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise ValueError("gs1 base URL must not contain credentials")
    if parts.scheme not in ("http", "https") or not host:
        raise ValueError("gs1 base URL must be an http:// or https:// URL")
    if parts.scheme == "http" and not _is_loopback(host) and not allow_cleartext:
        raise ValueError(
            f"gs1 base URL uses cleartext http:// to {host!r}; use https://, an SSH tunnel to loopback, "
            "or set FREEFALL_ALLOW_CLEARTEXT_BASE_URL=1"
        )
    return url.rstrip("/")


def _format_state(text: str, state: dict | None, images: Sequence[Frame]) -> str:
    """Format evidence as concise plain text; never emit raw JPEG/base64 bytes."""
    parts: list[str] = []
    clean_text = (text or "").strip()
    if clean_text:
        parts.append(clean_text)
    if state:
        parts.append("state: " + json.dumps(state, separators=(",", ":"), default=str))
    if images:
        dims = ", ".join(f"{f.width}x{f.height}" for f in images[:4])
        parts.append(f"frames: {len(images)} ({dims})")
    return "\n".join(parts) if parts else "(empty state)"


def _build_questions(questions: list[Question]) -> dict[str, dict]:
    items: dict[str, dict] = {}
    for q in questions:
        if q.kind == "predicate":
            items[q.name] = {"type": "noul", "instructions": q.instructions}
        elif q.kind == "choice":
            items[q.name] = {
                "type": "choice",
                "instructions": q.instructions,
                "criteria": {opt: opt for opt in (q.options or ())},
            }
        else:
            items[q.name] = {
                "type": "score",
                "instructions": q.instructions,
                "criteria": levels(q),
            }
    return items


def _normalize_rows(payload: dict, questions: list[Question]) -> list[dict]:
    raw_answers = payload["answers"]
    by_name: dict[str, dict] = {}
    if isinstance(raw_answers, dict):
        for name, row in raw_answers.items():
            if not isinstance(row, dict):
                raise ValueError("Invalid GS1 answer row")
            by_name[name] = dict(row, name=name)
    elif isinstance(raw_answers, list):
        for row in raw_answers:
            if not isinstance(row, dict) or not isinstance(row.get("name"), str):
                raise ValueError("Invalid GS1 answer row")
            by_name[row["name"]] = dict(row)
    else:
        raise ValueError("GS1 answers must be an object or list")

    rows: list[dict] = []
    for q in questions:
        row = by_name.get(q.name)
        if row is None:
            raise ValueError(f"Missing GS1 answer for {q.name}")
        rtype = row.get("type", q.kind)
        if q.kind == "predicate" and (rtype == "noul" or "noul" in row):
            normalized: dict = {
                "name": q.name,
                "type": "predicate",
                "probability": row.get("noul", row.get("probability")),
            }
            if row.get("confidence") is not None:
                normalized["confidence"] = row["confidence"]
            rows.append(normalized)
        elif q.kind == "choice" and "choice" not in row and isinstance(row.get("probabilities"), dict) and row["probabilities"]:
            probs = row["probabilities"]
            best = max(probs, key=lambda k: float(probs[k]))
            rows.append(dict(row, name=q.name, type="choice", choice=best))
        else:
            rows.append(dict(row, name=q.name))
    return rows


def _split_url_and_model(rest: str, default_url: str, default_model: str) -> tuple[str, str]:
    clean = (rest or "").strip()
    if not clean:
        return default_url, default_model
    if "://" not in clean:
        return default_url, clean
    if "#" in clean:
        url_part, model_part = clean.split("#", 1)
        return url_part.strip(), model_part.strip() or default_model
    scheme, after = clean.split("://", 1)
    if "/" in after:
        slash_idx = after.index("/")
        path_tail = after[slash_idx:]
        if ":" in path_tail:
            url_part, model_part = clean.rsplit(":", 1)
            return url_part.strip(), model_part.strip() or default_model
    else:
        host_tail = after.rsplit("]", 1)[-1] if "]" in after else after
        if host_tail.count(":") >= 2:
            url_part, model_part = clean.rsplit(":", 1)
            return url_part.strip(), model_part.strip() or default_model
    return clean, default_model


class GS1Decider:
    """System-One decider backed by a local bigai/GS1-4B server."""

    supports_vision: bool = False

    def __init__(
        self,
        model: str = DEFAULT_GS1_MODEL,
        *,
        base_url: str = DEFAULT_GS1_URL,
        api_key: str | None = None,
        timeout_s: float = 8.0,
        fallback: Decider | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        allow_cleartext: bool = False,
    ):
        self.model = (model or DEFAULT_GS1_MODEL).strip()
        self.base_url = _validate_base_url(base_url, allow_cleartext=allow_cleartext)
        self.api_key = api_key
        self.timeout_s = timeout_s
        self._fallback = fallback or LocalDecider()
        self._transport = transport
        self.name = f"gs1:{self.model}"

    async def decide(
        self,
        questions: list[Question],
        *,
        text: str = "",
        images: Sequence[Frame] = (),
        state: dict | None = None,
    ) -> list[Answer]:
        if not questions:
            return []
        validate(questions)
        start = perf_counter()
        body = {
            "model": self.model,
            "state": _format_state(text, state, images),
            "questions": _build_questions(questions),
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        try:
            if self._transport is not None:
                async with httpx.AsyncClient(
                    timeout=self.timeout_s,
                    trust_env=False,
                    transport=self._transport,
                ) as client:
                    response = await client.post(
                        f"{self.base_url}/systemone",
                        json=body,
                        headers=headers,
                    )
                    response.raise_for_status()
                    payload = response.json()
            else:
                client = pooled_http_client(self.base_url)
                response = await client.post(
                    f"{self.base_url}/systemone",
                    json=body,
                    headers=headers,
                    timeout=self.timeout_s,
                )
                response.raise_for_status()
                payload = response.json()
            if not isinstance(payload, dict) or "answers" not in payload:
                raise ValueError("Missing answers in GS1 response")
            rows = _normalize_rows(payload, questions)
            return answers(questions, rows, self.name, start)
        except (httpx.HTTPError, TimeoutError, ValueError, KeyError, TypeError) as exc:
            log.warning("gs1 decider failed (%s); falling back to %s", type(exc).__name__, self._fallback.name)
            fallback_answers = await self._fallback.decide(questions, text=text, images=images, state=state)
            for ans in fallback_answers:
                if ans.kind == "predicate" and ans.name in ("step_done", "check"):
                    # Never fail-open on LocalDecider's neutral 0.5 (>= 0.5 threshold)
                    # for verification predicates; keep intent_complete at 0.5 so voice.py
                    # min(probs) stays below its 0.7 early-trigger threshold.
                    ans.probability = None
            return fallback_answers


def create(model: str, config: Config) -> GS1Decider:
    base_url, resolved_model = _split_url_and_model(
        model,
        config.gs1_url or DEFAULT_GS1_URL,
        DEFAULT_GS1_MODEL,
    )
    allow_cleartext = bool(
        getattr(config, "dexter_allow_cleartext", False)
        or os.environ.get("FREEFALL_ALLOW_CLEARTEXT_BASE_URL") == "1"
    )
    return GS1Decider(
        resolved_model,
        base_url=base_url,
        api_key=config.api_key("gs1"),
        allow_cleartext=allow_cleartext,
    )
