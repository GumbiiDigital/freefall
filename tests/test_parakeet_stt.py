"""Tests for the cached local parakeet-mlx STT adapter (in-memory, zero ffmpeg)."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
import pytest

from freefall.audio import stt
from freefall.config import Config


def test_make_stt_parakeet_default_and_custom():
    cfg = Config()
    a = stt.make_stt("parakeet:", cfg)
    assert isinstance(a, stt.ParakeetSTT)
    assert a.model == stt.DEFAULT_PARAKEET_MODEL
    assert a.name == f"parakeet:{stt.DEFAULT_PARAKEET_MODEL}"

    b = stt.make_stt("parakeet:mlx-community/parakeet-tdt-0.6b-v2", cfg)
    assert isinstance(b, stt.ParakeetSTT)
    assert b.model == "mlx-community/parakeet-tdt-0.6b-v2"


def test_parakeet_empty_pcm_returns_empty_without_loading():
    called = False

    def fail_loader(_model):
        nonlocal called
        called = True
        raise AssertionError("loader should not run for empty audio")

    engine = stt.ParakeetSTT("test-model", loader=fail_loader)
    assert asyncio.run(engine.transcribe(b"", 24000)) == ""
    assert not called


def test_parakeet_resamples_caches_model_and_avoids_ffmpeg():
    loads: list[str] = []
    seen_lengths: list[int] = []

    class FakeResult:
        text = "  open calculator  "

    class FakeModel:
        preprocessor_config = SimpleNamespace(sample_rate=16000, hop_length=160)

        def generate(self, mel):
            return [FakeResult()]

    def fake_loader(model_id: str):
        loads.append(model_id)
        return FakeModel()

    def fake_logmel(samples, cfg):
        seen_lengths.append(len(samples))
        return samples

    stt._PARAKEET_CACHE.clear()
    # 0.1s at 24 kHz = 2400 samples -> resampled to 1600 samples at 16 kHz
    pcm = b"\x00\x01" * 2400
    e1 = stt.ParakeetSTT("unit-parakeet", loader=fake_loader, logmel=fake_logmel)
    e2 = stt.ParakeetSTT("unit-parakeet", loader=fake_loader, logmel=fake_logmel)
    assert asyncio.run(e1.transcribe(pcm, 24000)) == "open calculator"
    assert asyncio.run(e2.transcribe(pcm, 24000)) == "open calculator"
    assert loads == ["unit-parakeet"]
    assert seen_lengths == [1600, 1600]


def test_parakeet_short_audio_below_hop_length_returns_empty():
    class FakeModel:
        preprocessor_config = SimpleNamespace(sample_rate=16000, hop_length=160)

        def generate(self, _mel):
            raise AssertionError("generate must not be called on too-short audio")

    stt._PARAKEET_CACHE.clear()
    engine = stt.ParakeetSTT("short-parakeet", loader=lambda _: FakeModel(), logmel=lambda s, _: s)
    assert asyncio.run(engine.transcribe(b"\x01\x00" * 50, 24000)) == ""


def test_parakeet_missing_dependency_error():
    stt._PARAKEET_CACHE.clear()

    def missing(_model_id: str):
        raise ImportError("No module named 'parakeet_mlx'")

    engine = stt.ParakeetSTT("missing-model", loader=missing)
    with pytest.raises(RuntimeError, match="parakeet-mlx"):
        asyncio.run(engine.transcribe(b"\x01\x00" * 1000, 24000))
