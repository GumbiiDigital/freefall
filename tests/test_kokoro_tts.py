"""Tests for local Kokoro-82M neural TTS synthesis and PCM16 output."""
from __future__ import annotations

import asyncio
import numpy as np
import pytest

from freefall.audio import tts


def test_kokoro_empty_text_returns_empty_without_loading():
    def fail_loader():
        raise AssertionError("loader should not run for empty text")

    synth = tts.KokoroTTS(loader=fail_loader)
    assert asyncio.run(synth.synthesize("   ")) == b""


def test_kokoro_synthesizes_24khz_pcm16_and_caches_engine():
    loads = []
    calls = []

    class FakeKokoro:
        def create(self, text: str, voice: str = "af_heart", speed: float = 1.0, lang: str = "en-us"):
            calls.append((text, voice, speed, lang))
            # 240 samples at 24 kHz = 480 bytes of int16 PCM
            return np.full(240, 0.5, dtype=np.float32), 24000

    def fake_loader():
        loads.append(1)
        return FakeKokoro()

    tts._KOKORO_CACHE.clear()
    s1 = tts.KokoroTTS(loader=fake_loader)
    s2 = tts.KokoroTTS(loader=fake_loader)
    pcm1 = asyncio.run(s1.synthesize("Hello world", voice="af_bella", speed=1.1))
    pcm2 = asyncio.run(s2.synthesize("Second line", voice="am_adam", speed=0.9))

    assert len(loads) == 1
    assert len(pcm1) == 480
    assert len(pcm2) == 480
    assert calls[0] == ("Hello world", "af_bella", 1.1, "en-us")
    assert calls[1] == ("Second line", "am_adam", 0.9, "en-us")


def test_kokoro_resamples_non_24khz_output():
    class FakeKokoro48k:
        def create(self, text: str, voice: str = "af_heart", speed: float = 1.0, lang: str = "en-us"):
            return np.zeros(480, dtype=np.float32), 48000

    tts._KOKORO_CACHE.clear()
    synth = tts.KokoroTTS(loader=lambda: FakeKokoro48k())
    pcm = asyncio.run(synth.synthesize("hi"))
    assert len(pcm) == 240 * 2  # resampled to 24 kHz int16


def test_kokoro_unknown_voice_falls_back_to_default():
    seen = []

    class FakeKokoro:
        def create(self, text: str, voice: str = "af_heart", speed: float = 1.0, lang: str = "en-us"):
            seen.append(voice)
            return np.zeros(10, dtype=np.float32), 24000

    tts._KOKORO_CACHE.clear()
    synth = tts.KokoroTTS(loader=lambda: FakeKokoro())
    asyncio.run(synth.synthesize("hi", voice="not_a_real_voice"))
    assert seen == [tts.DEFAULT_KOKORO_VOICE]
