"""
Cloud voice engine tests (backend/tests/test_cloud_voice.py)
-----------------------------------------------------------
Exercises routing, audio processing, chunking, fallback and the full API job flow.
Remote inference is replaced at the gradio boundary (`_SpaceProvider._call`) with a
synthetic waveform so tests are offline and deterministic. These tests verify the
plumbing — they do NOT measure voice quality; see scripts/benchmark_cloud_tts.py for that.
"""

import asyncio
import io
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from app.core.config import settings
from app.ai.cloud import audio_utils
from app.ai.cloud.base import ProviderQuotaError
from app.ai.cloud.catalog import emotions_for_language, route_models, supported_language_codes
from app.ai.cloud.manager import cloud_manager
from app.ai.cloud import providers as prov
from app.services import cloud_voice_service as cvs_mod
from app.services.cloud_voice_service import chunk_text, cloud_voice_service


def _speech_like(seconds: float, sr: int = 24000, silence_lead: float = 0.5) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    env = (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t)) ** 2  # syllable-rate modulation
    sig = 0.3 * env * (np.sin(2 * np.pi * 140 * t) + 0.5 * np.sin(2 * np.pi * 280 * t))
    lead = np.zeros(int(silence_lead * sr))
    return np.concatenate([lead, sig, lead]).astype(np.float32)


def _wav_bytes(audio: np.ndarray, sr: int = 24000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


# ----------------------------------------------------------------- catalog
def test_routing_respects_genuine_language_support():
    assert route_models("kn", None) == ["indicf5"]
    assert route_models("hi", None)[0] == "indicf5" and "chatterbox_ml" in route_models("hi", None)
    assert route_models("en", None)[0] == "qwen3_tts"
    assert route_models("en", "happy")[0] == "cosyvoice3"
    assert route_models("en", "dramatic")[0] == "chatterbox_ml"
    assert route_models("ar", None) == ["chatterbox_ml", "xtts_v2"]
    assert route_models("xx", None) == []
    assert emotions_for_language("ta") == ["neutral"]
    for lang in ["en", "hi", "kn", "ta", "te", "ml", "mr", "bn", "gu", "es", "fr", "de", "ja", "ar"]:
        assert lang in supported_language_codes()


# ----------------------------------------------------------------- audio
def test_prepare_reference_trims_and_validates():
    audio, report = audio_utils.prepare_reference(_wav_bytes(_speech_like(25)), max_seconds=12)
    assert report.trimmed and report.used_duration_s <= 12.5
    assert abs(float(np.max(np.abs(audio))) - 10 ** (-1 / 20)) < 0.01

    with pytest.raises(audio_utils.AudioValidationError):
        audio_utils.prepare_reference(_wav_bytes(np.zeros(24000 * 6, dtype=np.float32)))
    with pytest.raises(audio_utils.AudioValidationError):
        audio_utils.prepare_reference(b"definitely not audio")


def test_time_stretch_and_pitch_shift_durations():
    sr = 24000
    x = _speech_like(4, sr, 0)
    faster = audio_utils.time_stretch(x, sr, 1.25)
    assert abs(len(faster) / len(x) - 0.8) < 0.05
    shifted = audio_utils.pitch_shift(x, sr, 3)
    assert abs(len(shifted) / len(x) - 1.0) < 0.05


def test_resample_preserves_duration():
    x = _speech_like(3, 48000, 0)
    y = audio_utils.resample(x, 48000, 24000)
    assert abs(len(y) - len(x) // 2) <= 2


def test_chunk_text_limits_and_lossless():
    text = ("This is sentence number one. " * 20 + "एक लंबा हिंदी वाक्य है। " * 10).strip()
    chunks = chunk_text(text, 120)
    assert all(len(c) <= 120 for c in chunks)
    assert len(chunks[0]) <= 120
    assert "".join(chunks).replace(" ", "") == text.replace(" ", "")
    # opening sentence becomes its own short chunk for fast first audio
    long_text = ("Good morning to everyone listening today. Every word you hear was generated in the cloud, "
                 "in a voice cloned from just a few seconds of audio.")
    assert chunk_text(long_text, 200)[0] == "Good morning to everyone listening today."
    assert chunk_text("Hi! I am here. A third sentence that goes on. And a fourth.", 200) == [
        "Hi! I am here. A third sentence that goes on.", "And a fourth."]


# ----------------------------------------------------------------- API flow
@pytest.fixture
def cloud_env(tmp_path, monkeypatch):
    """Isolated storage + DB session for background jobs + fake remote inference."""
    from tests.conftest import TestingSessionLocal

    monkeypatch.setattr(settings, "VOICE_PROFILES_DIR", tmp_path / "voices")
    monkeypatch.setattr(settings, "CLOUD_DIR", tmp_path / "cloud")
    monkeypatch.setattr(settings, "FAL_KEY", "")
    monkeypatch.setattr(settings, "CLOUD_MAX_RETRIES", 0)
    monkeypatch.setattr(cvs_mod, "AsyncSessionLocal", TestingSessionLocal)
    monkeypatch.setattr(cvs_mod, "transcribe_reference", lambda path, cancel=None: "a known transcript")
    cloud_manager._health.clear()
    cloud_voice_service._jobs.clear()

    calls = []

    def fake_call(self, kwargs, cancel, timeout_s):
        calls.append((self.space_id, kwargs))
        out = tmp_path / f"remote_{len(calls)}.wav"
        sf.write(out, _speech_like(1.5, 24000, 0.05), 24000)
        return (str(out), "ok") if "Qwen" in self.space_id else str(out)

    monkeypatch.setattr(prov._SpaceProvider, "_call", fake_call)
    return calls


async def _auth(client):
    r = await client.post("/api/v1/auth/register",
                          json={"email": "cloud@test.dev", "password": "Sup3rSecret!", "full_name": "Cloud"})
    assert r.status_code in (200, 201), r.text
    return {"Authorization": f"Bearer {r.json()['data']['access_token']}"}


async def _wait(client, h, job_id, timeout=20):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = (await client.get(f"/api/v1/cloud/jobs/{job_id}", headers=h)).json()["data"]
        if j["status"] not in ("QUEUED", "RUNNING"):
            return j
        await asyncio.sleep(0.05)
    raise AssertionError("job did not finish")


async def test_full_clone_generate_flow(client, cloud_env):
    h = await _auth(client)
    files = {"file": ("ref.wav", _wav_bytes(_speech_like(9)), "audio/wav")}

    r = await client.post("/api/v1/cloud/voices", headers=h, files=files, data={"name": "Me", "consent_given": "false"})
    assert r.status_code == 400  # consent gate

    r = await client.post("/api/v1/cloud/voices", headers=h, files=files,
                          data={"name": "Me", "consent_given": "true", "reference_language": "en"})
    assert r.status_code == 201, r.text
    voice = r.json()["data"]
    assert voice["cloud_ready"] and voice["consent_given"]

    text = "First sentence here. " * 30
    r = await client.post("/api/v1/cloud/generate", headers=h, json={
        "voice_id": voice["id"], "text": text, "language": "en", "speed": 1.1, "pitch": 1.0})
    assert r.status_code == 202, r.text
    job = await _wait(client, h, r.json()["data"]["id"])
    assert job["status"] == "COMPLETED", job
    assert len(job["chunks"]) > 1 and all(c["status"] == "done" for c in job["chunks"])
    assert job["models_used"] == ["qwen3_tts"] and job["ttfa_ms"] is not None
    # transcript was obtained once and used in ICL mode
    assert cloud_env[0][1]["ref_text"] == "a known transcript" and cloud_env[0][1]["use_xvector_only"] is False

    token = h["Authorization"].split()[1]
    r = await client.get(f"/api/v1/cloud/jobs/{job['id']}/chunks/0?token={token}")
    assert r.status_code == 200 and r.content[:4] == b"RIFF"
    r = await client.get(f"/api/v1/cloud/jobs/{job['id']}/audio?token={token}")
    assert r.status_code == 200 and len(r.content) > 1000
    assert (await client.get(f"/api/v1/cloud/jobs/{job['id']}/audio")).status_code == 401

    # identical request is served from the chunk cache (no new remote calls)
    n_calls = len(cloud_env)
    r = await client.post("/api/v1/cloud/generate", headers=h, json={
        "voice_id": voice["id"], "text": text, "language": "en", "speed": 1.1, "pitch": 1.0})
    job2 = await _wait(client, h, r.json()["data"]["id"])
    assert job2["status"] == "COMPLETED" and len(cloud_env) == n_calls
    assert all(c["cached"] for c in job2["chunks"])

    hist = (await client.get("/api/v1/cloud/history", headers=h)).json()["data"]
    assert len(hist) == 2
    usage = (await client.get("/api/v1/cloud/usage", headers=h)).json()["data"]
    assert usage["chars_used_today"] >= len(text.strip())

    assert (await client.delete(f"/api/v1/cloud/voices/{voice['id']}", headers=h)).status_code == 200
    assert not (settings.VOICE_PROFILES_DIR / voice["id"]).exists()


async def test_quota_fallback_and_emotion_reporting(client, cloud_env, monkeypatch):
    h = await _auth(client)
    voice = (await client.post("/api/v1/cloud/voices", headers=h,
                               files={"file": ("ref.wav", _wav_bytes(_speech_like(8)), "audio/wav")},
                               data={"name": "Me", "consent_given": "true"})).json()["data"]
    original = prov._SpaceProvider._call

    def quota_for_cosy(self, kwargs, cancel, timeout_s):
        if "CosyVoice" in self.space_id:
            raise ProviderQuotaError("You have exceeded your ZeroGPU quota")
        return original(self, kwargs, cancel, timeout_s)

    monkeypatch.setattr(prov._SpaceProvider, "_call", quota_for_cosy)
    r = await client.post("/api/v1/cloud/generate", headers=h, json={
        "voice_id": voice["id"], "text": "I am so happy today!", "language": "en", "emotion": "happy"})
    job = await _wait(client, h, r.json()["data"]["id"])
    assert job["status"] == "COMPLETED"
    assert job["models_used"] == ["qwen3_tts"] and job["emotion_applied"] is False
    assert any(a["provider_id"] == "cosyvoice3@hf_space" and not a["ok"] for a in job["attempts"])
    status = {p["id"]: p for p in (await client.get("/api/v1/cloud/providers")).json()["data"]}
    assert status["cosyvoice3@hf_space"]["cooling_down"] is True


async def test_rejects_unsupported_language_and_limits(client, cloud_env, monkeypatch):
    h = await _auth(client)
    voice = (await client.post("/api/v1/cloud/voices", headers=h,
                               files={"file": ("ref.wav", _wav_bytes(_speech_like(8)), "audio/wav")},
                               data={"name": "Me", "consent_given": "true"})).json()["data"]
    r = await client.post("/api/v1/cloud/generate", headers=h, json={"voice_id": voice["id"], "text": "hi", "language": "xx"})
    assert r.status_code == 400
    r = await client.post("/api/v1/cloud/generate", headers=h,
                          json={"voice_id": voice["id"], "text": "hi", "language": "kn", "model": "qwen3_tts"})
    assert r.status_code == 400
    monkeypatch.setattr(settings, "CLOUD_DAILY_CHAR_LIMIT", 5)
    r = await client.post("/api/v1/cloud/generate", headers=h, json={"voice_id": voice["id"], "text": "too long text", "language": "en"})
    assert r.status_code == 429


async def test_free_keyless_mirror_used_when_zerogpu_quota_exhausted(client, cloud_env, monkeypatch):
    h = await _auth(client)
    voice = (await client.post("/api/v1/cloud/voices", headers=h,
                               files={"file": ("ref.wav", _wav_bytes(_speech_like(8)), "audio/wav")},
                               data={"name": "Me", "consent_given": "true"})).json()["data"]
    original = prov._SpaceProvider._call

    def zerogpu_quota(self, kwargs, cancel, timeout_s):
        if self.provider_key == "hf_space":
            raise ProviderQuotaError("You have exceeded your free GPU quota")
        return original(self, kwargs, cancel, timeout_s)

    monkeypatch.setattr(prov._SpaceProvider, "_call", zerogpu_quota)
    r = await client.post("/api/v1/cloud/generate", headers=h, json={
        "voice_id": voice["id"], "text": "Hello from the free tier.", "language": "en"})
    job = await _wait(client, h, r.json()["data"]["id"])
    assert job["status"] == "COMPLETED", job
    assert job["providers_used"] == ["hf_space_free"] and job["models_used"] == ["qwen3_tts"]
    assert cloud_env[-1][0] == "Wordercom/Qwen3-TTS"


async def test_saved_transcript_is_used_and_required_for_indic(client, cloud_env, monkeypatch):
    h = await _auth(client)

    def asr_down(path, cancel=None):
        raise RuntimeError("You have exceeded your ZeroGPU quota")

    monkeypatch.setattr(cvs_mod, "transcribe_reference", asr_down)
    voice = (await client.post("/api/v1/cloud/voices", headers=h,
                               files={"file": ("ref.wav", _wav_bytes(_speech_like(8)), "audio/wav")},
                               data={"name": "Me", "consent_given": "true", "reference_language": "kn"})).json()["data"]

    # Auto-transcription fails -> 503 with the reason, and the voice reports the error for the UI prompt.
    r = await client.post(f"/api/v1/cloud/voices/{voice['id']}/transcribe", headers=h)
    assert r.status_code == 503 and "quota" in r.text.lower()
    listed = (await client.get("/api/v1/cloud/voices", headers=h)).json()["data"][0]
    assert listed["transcript"] is None and listed["transcript_error"]

    # Kannada can only use IndicF5, which needs the transcript -> the job fails clearly.
    r = await client.post("/api/v1/cloud/generate", headers=h, json={
        "voice_id": voice["id"], "text": "ನಮಸ್ಕಾರ", "language": "kn"})
    job = await _wait(client, h, r.json()["data"]["id"])
    assert job["status"] == "FAILED" and "transcript" in (job["error"] or "").lower()

    # Saving the transcript (what the UI prompt does) clears the error and unblocks IndicF5.
    r = await client.put(f"/api/v1/cloud/voices/{voice['id']}/transcript", headers=h,
                         json={"transcript": "ಇದು ನನ್ನ ಧ್ವನಿ"})
    assert r.status_code == 200, r.text
    saved = r.json()["data"]
    assert saved["transcript"] == "ಇದು ನನ್ನ ಧ್ವನಿ" and saved["transcript_source"] == "user"
    r = await client.post("/api/v1/cloud/generate", headers=h, json={
        "voice_id": voice["id"], "text": "ನಮಸ್ಕಾರ", "language": "kn"})
    job = await _wait(client, h, r.json()["data"]["id"])
    assert job["status"] == "COMPLETED", job
    assert cloud_env[-1][0] == "ai4bharat/IndicF5" and cloud_env[-1][1]["ref_text"] == "ಇದು ನನ್ನ ಧ್ವನಿ"


def test_flexible_auth_reads_token_query_param():
    from fastapi.dependencies.utils import get_dependant
    from app.api.deps import get_current_user_flexible

    dep = get_dependant(path="/x", call=get_current_user_flexible)
    assert [p.alias for p in dep.query_params] == ["token"]
