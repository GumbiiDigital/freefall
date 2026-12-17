"""Tests for local Kokoro-82M neural TTS synthesis and loopback HTTP server."""
from __future__ import annotations

import asyncio
import json
import urllib.error
import urllib.request

from freefall.audio import tts


def test_kokoro_empty_text_returns_empty_without_loading():
    def fail_loader():
        raise AssertionError("loader should not run for empty text")

    synth = tts.KokoroTTS(loader=fail_loader)
    assert asyncio.run(synth.synthesize("   ")) == b""


def test_kokoro_synthesizes_24khz_pcm16_caches_engine_and_routes_lang():
    loads = []
    calls = []

    class FakeKokoro:
        def create(self, text: str, voice: str = "af_heart", speed: float = 1.0, lang: str = "en-us"):
            calls.append((text, voice, speed, lang))
            return [0.5] * 240, 24000

    def fake_loader():
        loads.append(1)
        return FakeKokoro()

    tts._KOKORO_CACHE.clear()
    s1 = tts.KokoroTTS(loader=fake_loader)
    s2 = tts.KokoroTTS(loader=fake_loader)
    pcm1 = asyncio.run(s1.synthesize("Hello world", voice="af_bella", speed=1.1))
    pcm2 = asyncio.run(s2.synthesize("Cheerio", voice="bf_emma", speed=0.1))

    assert len(loads) == 1
    assert len(pcm1) == 480
    assert len(pcm2) == 480
    assert calls[0] == ("Hello world", "af_bella", 1.1, "en-us")
    assert calls[1] == ("Cheerio", "bf_emma", 0.5, "en-gb")


def test_kokoro_resamples_non_24khz_output_and_handles_nan():
    class FakeKokoro48k:
        def create(self, text: str, voice: str = "af_heart", speed: float = 1.0, lang: str = "en-us"):
            return [0.0, float("nan")] * 240, 48000

    tts._KOKORO_CACHE.clear()
    synth = tts.KokoroTTS(loader=lambda: FakeKokoro48k())
    pcm = asyncio.run(synth.synthesize("hi"))
    assert len(pcm) == 240 * 2


def test_kokoro_unknown_voice_and_unphonemizable_text():
    seen = []

    class FakeKokoro:
        def create(self, text: str, voice: str = "af_heart", speed: float = 1.0, lang: str = "en-us"):
            seen.append(voice)
            if text == "...":
                raise ValueError("Nothing to synthesize")
            return [0.0] * 10, 24000

    tts._KOKORO_CACHE.clear()
    synth = tts.KokoroTTS(loader=lambda: FakeKokoro())
    asyncio.run(synth.synthesize("hi", voice="not_a_real_voice"))
    assert seen == [tts.DEFAULT_KOKORO_VOICE]
    assert asyncio.run(synth.synthesize("...")) == b""


def test_kokoro_http_server_health_speech_csrf_and_validation():
    class FakeKokoro:
        def create(self, text: str, voice: str = "af_heart", speed: float = 1.0, lang: str = "en-us"):
            return [0.25] * 120, 24000

    async def exercise():
        tts._KOKORO_CACHE.clear()
        synth = tts.KokoroTTS(loader=lambda: FakeKokoro())
        srv = await tts.start_tts_server("127.0.0.1", 0, synth=synth)
        port = srv.sockets[0].getsockname()[1]
        try:
            def _req(method: str, path: str, body: bytes | None = None, headers: dict[str, str] | None = None):
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}{path}",
                    data=body,
                    headers=headers or {},
                    method=method,
                )
                try:
                    with urllib.request.urlopen(req, timeout=3) as r:
                        return r.status, r.read()
                except urllib.error.HTTPError as e:
                    return e.code, e.read()

            assert await asyncio.to_thread(_req, "GET", "/health") == (200, b"ok")
            status, pcm = await asyncio.to_thread(
                _req,
                "POST",
                "/v1/audio/speech",
                json.dumps({"input": "hello", "voice": "af_heart", "speed": 1.0}).encode(),
                {"Content-Type": "application/json"},
            )
            assert status == 200 and len(pcm) == 240

            # Browser Origin header rejected (CSRF protection)
            csrf_status, _ = await asyncio.to_thread(
                _req,
                "POST",
                "/v1/audio/speech",
                b'{"input":"hi"}',
                {"Content-Type": "application/json", "Origin": "https://evil.example"},
            )
            assert csrf_status == 403

            # Non-JSON Content-Type rejected
            ct_status, _ = await asyncio.to_thread(
                _req, "POST", "/v1/audio/speech", b'{"input":"hi"}', {"Content-Type": "text/plain"}
            )
            assert ct_status == 415

            # Exact path match required
            path_status, _ = await asyncio.to_thread(
                _req, "POST", "/v1/audio/speechless", b'{"input":"hi"}', {"Content-Type": "application/json"}
            )
            assert path_status == 404

            # Bad JSON, non-string input, and NaN speed -> 400
            for bad in (b"{not json", b'{"input":123}', b'{"input":"hi","speed":"nan"}'):
                bad_status, _ = await asyncio.to_thread(
                    _req, "POST", "/v1/audio/speech", bad, {"Content-Type": "application/json"}
                )
                assert bad_status == 400
        finally:
            srv.close()
            await srv.wait_closed()

    asyncio.run(exercise())


def test_tts_port_for_defaults_override_and_bounds(monkeypatch):
    monkeypatch.delenv("FREEFALL_TTS_PORT", raising=False)
    assert tts.tts_port_for(8765) == 8772
    assert tts.tts_port_for(8765, env_override="8775") == 8775
    assert tts.tts_port_for(8765, env_override="8790") is None
    assert tts.tts_port_for(8783) is None
    assert tts.tts_port_for(0) is None
    assert tts.tts_port_for(65530) is None
    assert tts.tts_port_for(8765, env_override="not-a-port") == 8772
    assert tts.tts_port_for(8765, env_override="0") is None
    assert tts.tts_port_for(8765, env_override="70000") is None

    monkeypatch.setenv("FREEFALL_TTS_PORT", "8779")
    assert tts.tts_port_for(8765) == 8779

