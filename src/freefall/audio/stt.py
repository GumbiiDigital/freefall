"""Pluggable speech-to-text. Specs:

  openai:<model>      OpenAI /v1/audio/transcriptions (e.g. gpt-4o-mini-transcribe)
  groq:<model>        any OpenAI-compatible transcription endpoint via base_urls
  openai-compatible:<model>  a local or self-hosted server; the key is optional
  gemini:<model>      Google Gemini generateContent with inline WAV audio
  parakeet:<model>    local Apple Silicon MLX Parakeet (parakeet-mlx)
  fake:<text>         returns fixed text (tests)
"""
from __future__ import annotations

import asyncio
import base64
import io
import os
import tempfile
import threading
import time
import wave
from typing import Any, Callable, Protocol

import httpx

from ..config import Config, split_spec
from ..providers._http import _safe_error_text, client


class STT(Protocol):
    name: str

    async def transcribe(self, pcm: bytes, rate: int) -> str: ...


def pcm_to_wav(pcm: bytes, rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


# Local OpenAI-compatible servers (LiteLLM, vLLM, faster-whisper-server, ...)
# often run without a key, like the openai-compatible planner provider.
KEYLESS_VENDORS = {"openai-compatible"}


class OpenAITranscription:
    def __init__(self, model: str, api_key: str | None, base_url: str, vendor: str = "openai"):
        self.model = model
        self.vendor = vendor
        self.name = f"{vendor}:{model}"
        self._key = api_key
        self.base_url = base_url
        self.last_ms = 0.0

    async def transcribe(self, pcm: bytes, rate: int) -> str:
        if not self._key and self.vendor not in KEYLESS_VENDORS:
            raise RuntimeError(f"no API key for STT {self.name}")
        t0 = time.perf_counter()
        resp = await client(self.base_url).post(
            f"{self.base_url}/audio/transcriptions",
            headers={"authorization": f"Bearer {self._key}"} if self._key else {},
            data={"model": self.model, "response_format": "json"},
            files={"file": ("audio.wav", pcm_to_wav(pcm, rate), "audio/wav")},
            timeout=httpx.Timeout(30.0),
        )
        self.last_ms = (time.perf_counter() - t0) * 1000
        if resp.status_code >= 400:
            raise RuntimeError(f"STT HTTP {resp.status_code}: {resp.text[:200]}")
        return (resp.json().get("text") or "").strip()


class GeminiTranscription:
    _PROMPT = (
        "Transcribe this audio verbatim. Return only the spoken words, "
        "or an empty string if there is no speech."
    )

    def __init__(self, model: str, api_key: str | None, base_url: str):
        self.model = (model or "gemini-3.5-flash-lite").removeprefix("models/")
        self.name = f"gemini:{self.model}"
        self._key = api_key
        self.base_url = base_url
        self.last_ms = 0.0

    async def transcribe(self, pcm: bytes, rate: int) -> str:
        if not self._key:
            raise RuntimeError(f"no API key for STT {self.name}")
        audio_b64 = base64.b64encode(pcm_to_wav(pcm, rate)).decode("ascii")
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"inline_data": {"mime_type": "audio/wav", "data": audio_b64}},
                        {"text": self._PROMPT},
                    ],
                }
            ],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 256},
        }
        t0 = time.perf_counter()
        resp = await client(self.base_url).post(
            f"{self.base_url}/models/{self.model}:generateContent",
            headers={"x-goog-api-key": self._key, "content-type": "application/json"},
            json=payload,
            timeout=httpx.Timeout(30.0),
        )
        self.last_ms = (time.perf_counter() - t0) * 1000
        if resp.status_code >= 400:
            raise RuntimeError(f"STT HTTP {resp.status_code}: {_safe_error_text(resp.content, 200)}")
        parts = [
            part.get("text", "")
            for cand in resp.json().get("candidates", [])
            for part in cand.get("content", {}).get("parts", [])
            if part.get("text") and not part.get("thought")
        ]
        return "".join(parts).strip()


DEFAULT_PARAKEET_MODEL = "mlx-community/parakeet-tdt-0.6b-v3"
_PARAKEET_CACHE: dict[str, Any] = {}
_PARAKEET_LOCK = threading.Lock()


def _load_parakeet(model_id: str) -> Any:
    try:
        from parakeet_mlx import from_pretrained
    except ImportError as exc:
        raise RuntimeError(
            "parakeet-mlx is not installed; install it with: pip install -e '.[parakeet]'"
        ) from exc
    return from_pretrained(model_id)


class ParakeetSTT:
    """Local Apple Silicon Parakeet speech-to-text via parakeet-mlx."""

    def __init__(self, model: str = "", *, loader: Callable[[str], Any] | None = None):
        self.model = model or DEFAULT_PARAKEET_MODEL
        self.name = f"parakeet:{self.model}"
        self._loader = loader or _load_parakeet
        self.last_ms = 0.0

    def _get_model_locked(self) -> Any:
        cached = _PARAKEET_CACHE.get(self.model)
        if cached is not None:
            return cached
        try:
            loaded = self._loader(self.model)
        except ImportError as exc:
            raise RuntimeError(
                "parakeet-mlx is not installed; install it with: pip install -e '.[parakeet]'"
            ) from exc
        _PARAKEET_CACHE[self.model] = loaded
        return loaded

    def _transcribe_sync(self, pcm: bytes, rate: int) -> str:
        wav_bytes = pcm_to_wav(pcm, rate)
        fd, tmp_path = tempfile.mkstemp(prefix="freefall-stt-", suffix=".wav")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(wav_bytes)
            t0 = time.perf_counter()
            with _PARAKEET_LOCK:
                model = self._get_model_locked()
                result = model.transcribe(tmp_path)
            self.last_ms = (time.perf_counter() - t0) * 1000
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        text = getattr(result, "text", None)
        if text is None:
            text = "" if result is None else str(result)
        return text.strip()

    async def transcribe(self, pcm: bytes, rate: int) -> str:
        if not pcm:
            self.last_ms = 0.0
            return ""
        return await asyncio.to_thread(self._transcribe_sync, pcm, rate)


class FakeSTT:
    def __init__(self, text: str = ""):
        self.text = text
        self.name = "fake"
        self.calls = 0

    async def transcribe(self, pcm: bytes, rate: int) -> str:
        self.calls += 1
        # Partial transcripts grow with audio length, like a real recognizer.
        words = self.text.split()
        secs = len(pcm) / 2 / rate
        n = max(1, min(len(words), int(secs * 3)))
        return " ".join(words[:n])


def make_stt(spec: str, config: Config) -> STT:
    vendor, model = split_spec(spec)
    if vendor == "fake":
        return FakeSTT(model)
    if vendor in {"openai", "groq", "openai-compatible"}:
        return OpenAITranscription(model, config.api_key(vendor), config.base_url(vendor), vendor)
    if vendor == "gemini":
        return GeminiTranscription(model, config.api_key("gemini"), config.base_url("gemini"))
    if vendor == "parakeet":
        return ParakeetSTT(model)
    raise ValueError(f"unknown STT {spec!r}")
