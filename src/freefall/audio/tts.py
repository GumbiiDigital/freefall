"""Local neural text-to-speech using Kokoro-82M (kokoro-onnx).

Outputs 24 kHz mono signed 16-bit PCM — the exact wire format Freefall's macOS
VoicePlayer streams — with zero cloud API keys and automatic model caching in
`~/.freefall/models/kokoro/`.
"""
from __future__ import annotations

import asyncio
import json
import os
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

import numpy as np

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

_MODEL_BASE_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
_MODEL_FILES = ("kokoro-v1.0.onnx", "voices-v1.0.bin")

_KOKORO_CACHE: dict[str, Any] = {}
_KOKORO_LOCK = threading.Lock()


def kokoro_model_dir() -> Path:
    d = Path(os.environ.get("FREEFALL_KOKORO_DIR") or (Path.home() / ".freefall" / "models" / "kokoro")).expanduser()
    d.mkdir(parents=True, exist_ok=True)
    return d


def _ensure_model_files(model_dir: Path) -> tuple[Path, Path]:
    paths: list[Path] = []
    for fname in _MODEL_FILES:
        dest = model_dir / fname
        if not dest.is_file() or dest.stat().st_size == 0:
            url = f"{_MODEL_BASE_URL}/{fname}"
            fd, tmp = tempfile.mkstemp(dir=str(model_dir), prefix=f".{fname}.", suffix=".tmp")
            os.close(fd)
            try:
                urllib.request.urlretrieve(url, tmp)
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


def _float_to_pcm16_24k(samples: np.ndarray, rate: int) -> bytes:
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return b""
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
        cached = _KOKORO_CACHE.get("default")
        if cached is not None:
            return cached
        engine = self._loader()
        _KOKORO_CACHE["default"] = engine
        return engine

    def _synthesize_sync(self, text: str, voice: str, speed: float) -> bytes:
        picked = voice if voice in KOKORO_VOICES else DEFAULT_KOKORO_VOICE
        clamped_speed = float(min(2.0, max(0.5, speed)))
        lang = "en-gb" if picked.startswith(("bf_", "bm_")) else "en-us"
        t0 = time.perf_counter()
        with _KOKORO_LOCK:
            engine = self._get_engine_locked()
            samples, rate = engine.create(text, voice=picked, speed=clamped_speed, lang=lang)
            self.last_ms = (time.perf_counter() - t0) * 1000
        return _float_to_pcm16_24k(samples, int(rate))

    async def synthesize(self, text: str, *, voice: str = DEFAULT_KOKORO_VOICE, speed: float = 1.0) -> bytes:
        clean = (text or "").strip()[:4000]
        if not clean:
            self.last_ms = 0.0
            return b""
        return await asyncio.to_thread(self._synthesize_sync, clean, voice, speed)


async def _handle_tts_http(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    synth: KokoroTTS,
) -> None:
    try:
        head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5.0)
        lines = head.decode("utf-8", "replace").split("\r\n")
        req_line = lines[0].split()
        if len(req_line) < 2:
            writer.write(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            await writer.drain()
            return
        method, path = req_line[0], req_line[1]
        if method == "GET" and path == "/health":
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")
            await writer.drain()
            return
        if method != "POST" or not path.startswith("/v1/audio/speech"):
            writer.write(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            await writer.drain()
            return
        content_len = 0
        for h in lines[1:]:
            if ":" in h:
                k, v = h.split(":", 1)
                if k.strip().lower() == "content-length":
                    content_len = int(v.strip())
        if content_len <= 0 or content_len > 65_536:
            writer.write(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            await writer.drain()
            return
        raw_body = await asyncio.wait_for(reader.readexactly(content_len), timeout=5.0)
        payload = json.loads(raw_body.decode("utf-8"))
        text = str(payload.get("input") or "")
        voice = str(payload.get("voice") or DEFAULT_KOKORO_VOICE)
        speed = float(payload.get("speed") or 1.0)
        pcm = await synth.synthesize(text, voice=voice, speed=speed)
        resp_head = (
            f"HTTP/1.1 200 OK\r\n"
            f"Content-Type: application/octet-stream\r\n"
            f"Content-Length: {len(pcm)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii")
        writer.write(resp_head)
        writer.write(pcm)
        await writer.drain()
    except Exception:
        try:
            writer.write(b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            await writer.drain()
        except Exception:
            pass
    finally:
        try:
            writer.close()
            await writer.wait_closed()
        except Exception:
            pass


async def start_tts_server(host: str = "127.0.0.1", port: int = 8767, synth: KokoroTTS | None = None):
    engine = synth or KokoroTTS()
    return await asyncio.start_server(
        lambda r, w: _handle_tts_http(r, w, engine),
        host,
        port,
        limit=128 << 10,
    )
