"""Tests for the cached local parakeet-mlx STT adapter."""
from __future__ import annotations

import asyncio
import os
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


def test_parakeet_caches_model_and_cleans_temp_wav():
    loads: list[str] = []
    seen_paths: list[str] = []

    class FakeResult:
        text = "  open calculator  "

    class FakeModel:
        def transcribe(self, path: str):
            seen_paths.append(path)
            with open(path, "rb") as fh:
                assert fh.read(4) == b"RIFF"
            return FakeResult()

    def fake_loader(model_id: str):
        loads.append(model_id)
        return FakeModel()

    stt._PARAKEET_CACHE.clear()
    pcm = b"\x00\x01" * 2400
    e1 = stt.ParakeetSTT("unit-parakeet", loader=fake_loader)
    e2 = stt.ParakeetSTT("unit-parakeet", loader=fake_loader)
    assert asyncio.run(e1.transcribe(pcm, 24000)) == "open calculator"
    assert asyncio.run(e2.transcribe(pcm, 24000)) == "open calculator"
    assert loads == ["unit-parakeet"]
    assert len(seen_paths) == 2
    for p in seen_paths:
        assert not os.path.exists(p)


def test_parakeet_missing_dependency_error():
    stt._PARAKEET_CACHE.clear()

    def missing(_model_id: str):
        raise ImportError("No module named 'parakeet_mlx'")

    engine = stt.ParakeetSTT("missing-model", loader=missing)
    with pytest.raises(RuntimeError, match="parakeet-mlx"):
        asyncio.run(engine.transcribe(b"\x01\x00" * 100, 24000))
