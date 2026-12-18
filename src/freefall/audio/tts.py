"""Local neural text-to-speech using Kokoro-82M (kokoro-onnx).

Outputs 24 kHz mono signed 16-bit PCM — the exact wire format Freefall's macOS
VoicePlayer streams — with zero cloud API keys and automatic model caching in
`~/.freefall/models/kokoro/`.
"""
from __future__ import annotations

import array
import asyncio
import json
import logging
import math
import os
import shutil
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger(__name__)

DEFAULT_KOKORO_VOICE = "af_heart"
KOKORO_VOICES: tuple[str, ...] = (
    "af_heart",
    "af_bella",
    "af_nova",
    "af_sky",
    "am_adam",
    "am_michael",
    "bf_emma",
    "bm_george",
)
TARGET_RATE = 24_000
DEFAULT_TTS_PORT = 8772
DEFAULT_TTS_PORT_OFFSET = 7
FORBIDDEN_TTS_PORT = 8790

_MODEL_BASE_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
_MODEL_FILES: tuple[tuple[str, int], ...] = (
    ("kokoro-v1.0.onnx", 10_000_000),
    ("voices-v1.0.bin", 1_000_000),
)

_KOKORO_CACHE: dict[Any, Any] = {}
_KOKORO_LOCK = threading.Lock()


def kokoro_model_dir() -> Path:
    d = Path(os.environ.get("FREEFALL_KOKORO_DIR") or (Path.home() / ".freefall" / "models" / "kokoro")).expanduser()
    d.mkdir(parents=True, exist_ok=True)
    return d


def _ensure_model_files(model_dir: Path) -> tuple[Path, Path]:
    paths: list[Path] = []
    for fname, min_bytes in _MODEL_FILES:
        dest = model_dir / fname
        if not dest.is_file() or dest.stat().st_size < min_bytes:
            url = f"{_MODEL_BASE_URL}/{fname}"
            fd, tmp = tempfile.mkstemp(dir=str(model_dir), prefix=f".{fname}.", suffix=".tmp")
            os.close(fd)
            try:
                with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as out:
                    expected_len = resp.headers.get("Content-Length")
                    shutil.copyfileobj(resp, out)
                written = os.path.getsize(tmp)
                if expected_len is not None and expected_len.isdigit() and written != int(expected_len):
                    raise RuntimeError(f"incomplete download for {fname}: got {written} of {expected_len} bytes")
                if written < min_bytes:
                    raise RuntimeError(f"downloaded {fname} is unexpectedly small ({written} bytes)")
                os.replace(tmp, dest)
            except BaseException:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
        paths.append(dest)
    return paths[0], paths[1]


def _load_kokoro() -> Any:
    try:
        from kokoro_onnx import Kokoro
    except ImportError as exc:
        raise RuntimeError("kokoro-onnx is not installed; run: pip install -e '.[kokoro]'") from exc
    model_path, voices_path = _ensure_model_files(kokoro_model_dir())
    return Kokoro(str(model_path), str(voices_path))


def _float_to_pcm16_24k(samples: Any, rate: int) -> bytes:
    try:
        import numpy as np
    except ImportError:
        vals = [float(x) for x in samples]
        if not vals:
            return b""
        if rate > 0 and rate != TARGET_RATE and len(vals) >= 2:
            out_len = max(1, int(round(len(vals) * TARGET_RATE / rate)))
            resampled = []
            scale = (len(vals) - 1) / max(1, out_len - 1) if out_len > 1 else 0.0
            for i in range(out_len):
                pos = i * scale
                lo = int(pos)
                hi = min(lo + 1, len(vals) - 1)
                frac = pos - lo
                resampled.append(vals[lo] * (1.0 - frac) + vals[hi] * frac)
            vals = resampled
        out = array.array("h")
        for v in vals:
            if not math.isfinite(v):
                v = 0.0
            out.append(int(max(-1.0, min(1.0, v)) * 32767.0))
        if out.itemsize == 2 and sys.byteorder != "little":
            out.byteswap()
        return out.tobytes()

    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return b""
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    if rate > 0 and rate != TARGET_RATE and arr.size >= 2:
        out_len = max(1, int(round(arr.size * TARGET_RATE / rate)))
        x_old = np.linspace(0.0, 1.0, arr.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, out_len, endpoint=False)
        arr = np.interp(x_new, x_old, arr).astype(np.float32)
    clipped = np.clip(arr, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


class KokoroTTS:
    """Thread-safe cached local Kokoro-82M synthesizer."""

    def __init__(self, *, loader: Callable[[], Any] | None = None):
        self._loader = loader or _load_kokoro
        self.last_ms = 0.0

    def _get_engine_locked(self) -> Any:
        key = self._loader
        cached = _KOKORO_CACHE.get(key)
        if cached is not None:
            return cached
        engine = self._loader()
        _KOKORO_CACHE[key] = engine
        return engine

    def _synthesize_sync(self, text: str, voice: str, speed: float) -> bytes:
        picked = voice if voice in KOKORO_VOICES else DEFAULT_KOKORO_VOICE
        raw_speed = float(speed) if math.isfinite(speed) else 1.0
        clamped_speed = float(min(2.0, max(0.5, raw_speed)))
        lang = "en-gb" if picked.startswith(("bf_", "bm_")) else "en-us"
        t0 = time.perf_counter()
        with _KOKORO_LOCK:
            engine = self._get_engine_locked()
            try:
                samples, rate = engine.create(text, voice=picked, speed=clamped_speed, lang=lang)
            except ValueError:
                # Punctuation/emoji-only text yields no phonemes; treat as silence.
                self.last_ms = (time.perf_counter() - t0) * 1000
                return b""
            pcm = _float_to_pcm16_24k(samples, int(rate))
            self.last_ms = (time.perf_counter() - t0) * 1000
        return pcm

    async def synthesize(self, text: str, *, voice: str = DEFAULT_KOKORO_VOICE, speed: float = 1.0) -> bytes:
        clean = (text or "").strip()[:4000]
        if not clean:
            return b""
        return await asyncio.to_thread(self._synthesize_sync, clean, voice, speed)


async def _write_http(writer: asyncio.StreamWriter, status: str, body: bytes = b"", content_type: str | None = None) -> None:
    headers = [f"HTTP/1.1 {status}"]
    if content_type:
        headers.append(f"Content-Type: {content_type}")
    headers.append(f"Content-Length: {len(body)}")
    headers.append("Connection: close")
    writer.write(("\r\n".join(headers) + "\r\n\r\n").encode("ascii"))
    if body:
        writer.write(body)
    await asyncio.wait_for(writer.drain(), timeout=10.0)


async def _handle_tts_http(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    synth: KokoroTTS,
) -> None:
    try:
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5.0)
        except (asyncio.LimitOverrunError, asyncio.IncompleteReadError, asyncio.TimeoutError):
            await _write_http(writer, "400 Bad Request")
            return
        lines = head.decode("utf-8", "replace").split("\r\n")
        req_line = lines[0].split()
        if len(req_line) < 2:
            await _write_http(writer, "400 Bad Request")
            return
        method, raw_path = req_line[0], req_line[1]
        path = raw_path.split("?", 1)[0]

        headers: dict[str, str] = {}
        content_lengths: list[str] = []
        for h in lines[1:]:
            if ":" in h:
                k, v = h.split(":", 1)
                lk = k.strip().lower()
                val = v.strip()
                if lk == "content-length":
                    content_lengths.append(val)
                headers[lk] = val

        # Reject browser-originated requests (CSRF defense on loopback).
        if "origin" in headers:
            await _write_http(writer, "403 Forbidden")
            return

        if method == "GET" and path == "/health":
            await _write_http(writer, "200 OK", b"ok", "text/plain; charset=utf-8")
            return
        if method != "POST" or path != "/v1/audio/speech":
            await _write_http(writer, "404 Not Found")
            return
        if "application/json" not in headers.get("content-type", "").lower():
            await _write_http(writer, "415 Unsupported Media Type")
            return
        if len(content_lengths) != 1 or "transfer-encoding" in headers:
            await _write_http(writer, "400 Bad Request")
            return
        try:
            content_len = int(content_lengths[0])
        except ValueError:
            content_len = -1
        if content_len <= 0 or content_len > 65_536:
            await _write_http(writer, "400 Bad Request")
            return

        try:
            raw_body = await asyncio.wait_for(reader.readexactly(content_len), timeout=5.0)
        except (asyncio.IncompleteReadError, asyncio.TimeoutError):
            await _write_http(writer, "400 Bad Request")
            return

        try:
            payload = json.loads(raw_body.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("JSON body must be an object")
            raw_input = payload.get("input", "")
            if not isinstance(raw_input, str):
                raise ValueError("input must be a string")
            raw_voice = payload.get("voice")
            voice = raw_voice if isinstance(raw_voice, str) and raw_voice else DEFAULT_KOKORO_VOICE
            raw_speed = payload.get("speed", 1.0)
            speed = 1.0 if raw_speed is None else float(raw_speed)
            if not math.isfinite(speed):
                raise ValueError("speed must be finite")
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
            await _write_http(writer, "400 Bad Request")
            return

        pcm = await synth.synthesize(raw_input, voice=voice, speed=speed)
        await _write_http(writer, "200 OK", pcm, "application/octet-stream")
    except Exception as exc:
        log.warning("kokoro tts request failed: %s", exc)
        try:
            await _write_http(writer, "500 Internal Server Error")
        except Exception:
            pass
    finally:
        try:
            writer.close()
            await asyncio.wait_for(writer.wait_closed(), timeout=1.0)
        except Exception:
            pass


def tts_port_for(brain_port: int, env_override: str | None = None) -> int | None:
    """Return the local Kokoro TTS port for `brain_port`, or None when disabled/invalid."""
    raw = os.environ.get("FREEFALL_TTS_PORT") if env_override is None else env_override
    if raw is not None and raw.strip():
        try:
            p = int(raw.strip())
        except ValueError:
            pass
        else:
            if p == FORBIDDEN_TTS_PORT or not (1 <= p <= 65_535):
                return None
            return p
    if isinstance(brain_port, bool) or brain_port <= 0:
        return None
    candidate = brain_port + DEFAULT_TTS_PORT_OFFSET
    if candidate > 65_535 or candidate == FORBIDDEN_TTS_PORT:
        return None
    return candidate


async def start_tts_server(host: str = "127.0.0.1", port: int = DEFAULT_TTS_PORT, synth: KokoroTTS | None = None):
    if port == FORBIDDEN_TTS_PORT:
        raise ValueError("port 8790 is reserved and must not be bound")
    engine = synth or KokoroTTS()
    return await asyncio.start_server(
        lambda r, w: _handle_tts_http(r, w, engine),
        host,
        port,
        limit=128 << 10,
    )
