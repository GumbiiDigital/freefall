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


def test_parakeet_single_byte_pcm_returns_empty_without_loading():
    called = False

    def fail_loader(_model):
        nonlocal called
        called = True
        raise AssertionError("loader should not run for <2 byte PCM")

    engine = stt.ParakeetSTT("tiny-pcm", loader=fail_loader)
    assert asyncio.run(engine.transcribe(b"\x00", 24000)) == ""
    assert not called


def test_parakeet_zero_frame_mel_returns_empty_without_calling_generate():
    class FakeMel:
        shape = (1, 0, 128)

    class FakeModel:
        preprocessor_config = SimpleNamespace(sample_rate=16000, hop_length=160)

        def generate(self, _mel):
            raise AssertionError("generate must not be called on 0-frame mel")

    stt._PARAKEET_CACHE.clear()
    engine = stt.ParakeetSTT("zero-mel", loader=lambda _: FakeModel(), logmel=lambda _s, _c: FakeMel())
    # 165 samples at 16 kHz passes >= hop_length (160) but can yield a 0-frame mel
    assert asyncio.run(engine.transcribe(b"\x01\x00" * 165, 16000)) == ""


def test_load_parakeet_evaluates_lazy_parameters(monkeypatch):
    import sys
    import types

    eval_calls = []

    class FakeModel:
        def parameters(self):
            return {"w": "lazy-tensor"}

    fake_pm = types.ModuleType("parakeet_mlx")
    fake_pm.from_pretrained = lambda model_id: FakeModel()
    fake_mx = types.ModuleType("mlx.core")
    fake_mx.eval = lambda params: eval_calls.append(params)
    fake_mlx = types.ModuleType("mlx")
    fake_mlx.core = fake_mx

    monkeypatch.setitem(sys.modules, "parakeet_mlx", fake_pm)
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)

    model = stt._load_parakeet("dummy-model")
    assert isinstance(model, FakeModel)
    assert eval_calls == [{"w": "lazy-tensor"}]
