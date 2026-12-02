"""
Studio tests (backend/tests/test_studio.py)
-------------------------------------------
Indian preset voices + cloud Song Studio API flows. Remote Spaces are replaced at the
`run_space` boundary with synthetic audio, so these verify plumbing (routing, fallback,
quota reporting, mixing, auth, consent/rights gates) — not audio quality.
"""

import asyncio
import base64
import io
import json
import time

import numpy as np
import pytest
import soundfile as sf

from app.core.config import settings
from app.ai.cloud import indic_voices, song_engines
from app.ai.cloud.base import ProviderQuotaError
from app.services.studio_jobs import studio_jobs
from tests.test_cloud_voice import _auth, _speech_like, _wav_bytes


@pytest.fixture
def studio_env(tmp_path, monkeypatch):
    from tests.conftest import TestingSessionLocal
    from app.services import cloud_voice_service as cvs_mod

    monkeypatch.setattr(settings, "VOICE_PROFILES_DIR", tmp_path / "voices")
    monkeypatch.setattr(settings, "CLOUD_DIR", tmp_path / "cloud")
    monkeypatch.setattr(cvs_mod, "AsyncSessionLocal", TestingSessionLocal)
    monkeypatch.setattr(cvs_mod, "transcribe_reference", lambda path, cancel=None: "a known transcript")
    studio_jobs._jobs.clear()
    indic_voices.health._h.clear()
    song_engines.health._h.clear()
    state = {"calls": [], "quota": set()}

    def wav(seconds, sr=44100, stereo=False):
        p = tmp_path / f"remote_{len(state['calls'])}_{time.time_ns()}.wav"
        a = _speech_like(seconds, sr, 0.05)
        sf.write(p, np.stack([a, a], 1) if stereo else a, sr)
        return str(p)

    def fake_run_space(space_id, api_name, kwargs, cancel, timeout_s):
        state["calls"].append((space_id, api_name, kwargs))
        if space_id in state["quota"]:
            raise ProviderQuotaError(f"{space_id}: You have exceeded your ZeroGPU quota")
        if space_id == song_engines.ACE_JAM and api_name == "/generate":
            buf = io.BytesIO()
            sf.write(buf, _speech_like(3, 48000, 0), 48000, format="WAV")
            return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode()
        if space_id == song_engines.ACE_JAM and api_name == "/create":
            buf = io.BytesIO()
            sf.write(buf, _speech_like(3, 48000, 0), 48000, format="WAV")
            return json.dumps({"audio": "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode(),
                               "title": "Monsoon Love", "tags": "bollywood, flute", "lyrics": "[verse]\nबारिश"})
        if space_id == song_engines.SEPARATOR:
            return [wav(3, stereo=True) for _ in range(9)] + ["done"]
        if space_id == song_engines.SEED_VC:
            return [None, wav(3)]
        if space_id == song_engines.OMNI_SING:
            return (wav(2.5, 24000), "Done.")
        if space_id == song_engines.VAGDHENU:
            return (wav(4, 24000), "meter: anuṣṭubh")
        return wav(1.2, 24000)

    monkeypatch.setattr(indic_voices, "run_space", fake_run_space)
    monkeypatch.setattr(song_engines, "run_space", fake_run_space)
    return state


async def _wait(client, h, job_id, timeout=30):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = (await client.get(f"/api/v1/studio/jobs/{job_id}", headers=h)).json()["data"]
        if j["status"] not in ("QUEUED", "RUNNING"):
            return j
        await asyncio.sleep(0.05)
    raise AssertionError("job did not finish")


def test_indic_catalog_covers_all_major_languages_and_sanskrit():
    codes = {l.code for l in indic_voices.LANGUAGES.values()}
    for c in ["hi", "sa", "kn", "ta", "te", "ml", "mr", "bn", "gu", "pa", "or", "as", "ur"]:
        assert c in codes
        assert any(v.language == c for v in indic_voices.VOICES), c
    sa = [v for v in indic_voices.VOICES if v.language == "sa"]
    assert any(v.keyless for v in sa) and {v.gender for v in sa} == {"male", "female"}
    d = indic_voices.parler_description(indic_voices.VOICES_BY_ID["parler:hi:rohit"], 0.7, 0, 0.9)
    assert d.startswith("Rohit speaks slowly") and "clearly" in d


async def test_indic_tts_flow_with_fallback(client, studio_env):
    h = await _auth(client)
    cat = (await client.get("/api/v1/studio/indic/catalog")).json()["data"]
    assert len(cat["languages"]) >= 20

    text = "ನಮಸ್ಕಾರ. ಇದು ಮೊದಲ ವಾಕ್ಯ. " * 12
    r = await client.post("/api/v1/studio/indic/generate", headers=h,
                          json={"voice_id": "parler:kn:suresh", "text": text, "speed": 1.2, "pitch": -1})
    assert r.status_code == 202, r.text
    job = await _wait(client, h, r.json()["data"]["id"])
    assert job["status"] == "COMPLETED", job
    assert len(job["chunks"]) > 1 and all(c["status"] == "done" for c in job["chunks"])
    parler_call = next(c for c in studio_env["calls"] if c[1] == "/generate_finetuned")
    assert "Suresh speaks at a slightly fast pace" in parler_call[2]["description"]

    token = h["Authorization"].split()[1]
    audio = await client.get(f"{job['files']['audio']}?token={token}")
    assert audio.status_code == 200 and audio.content[:4] == b"RIFF"
    assert (await client.get(job["files"]["audio"])).status_code == 401

    # every Parler mirror out of quota -> same-language Mithi voice is used and reported
    studio_env["quota"].update(indic_voices.PARLER_SPACES)
    r = await client.post("/api/v1/studio/indic/generate", headers=h,
                          json={"voice_id": "parler:kn:suresh", "text": "ಹೊಸ ವಾಕ್ಯ.", "speed": 1.0})
    job = await _wait(client, h, r.json()["data"]["id"])
    assert job["status"] == "COMPLETED"
    assert job["chunks"][0]["engine"] == "mithi" and job["chunks"][0]["fallback"] is True
    assert "Satvik" in job["meta"]["fallback_note"]


async def test_sanskrit_keyless_voice_uses_native_controls(client, studio_env):
    h = await _auth(client)
    r = await client.post("/api/v1/studio/indic/generate", headers=h,
                          json={"voice_id": "alpa:sa:female", "text": "धर्मक्षेत्रे कुरुक्षेत्रे।", "speed": 1.3, "pitch": 2})
    job = await _wait(client, h, r.json()["data"]["id"])
    assert job["status"] == "COMPLETED"
    space, api, kw = studio_env["calls"][-1]
    assert space == indic_voices.ALPA_SPACE and kw["speed"] == 1.3 and kw["pitch_shift"] == 2 and kw["voice"] == "female"


async def test_song_create_compose_and_quota_reporting(client, studio_env):
    h = await _auth(client)
    cat = (await client.get("/api/v1/studio/song/catalog")).json()["data"]
    assert any(s["key"] == "bhajan" for s in cat["styles"]) and any(l["code"] == "sa" for l in cat["languages"])

    r = await client.post("/api/v1/studio/song/create", headers=h, json={"style": "bollywood_romantic", "lyrics": ""})
    assert r.status_code == 422  # lyrics required unless instrumental

    r = await client.post("/api/v1/studio/song/create", headers=h,
                          json={"style": "bhajan", "lyrics": "[verse]\nहरि ॐ", "language": "hi", "duration": 20})
    job = await _wait(client, h, r.json()["data"]["id"])
    assert job["status"] == "COMPLETED", job
    assert "song" in job["files"] and "harmonium" in job["params"]["caption"]
    data, sr = sf.read(io.BytesIO((await client.get(f"{job['files']['song']}?token={h['Authorization'][7:]}")).content))
    assert sr == 44100 and data.ndim == 2

    r = await client.post("/api/v1/studio/song/compose", headers=h, json={"description": "monsoon love song"})
    job = await _wait(client, h, r.json()["data"]["id"])
    assert job["status"] == "COMPLETED" and job["title"] == "Monsoon Love" and "बारिश" in job["meta"]["lyrics"]

    # all GPU song engines out of quota -> job fails with quota_hit for the UI hint
    studio_env["quota"].update({song_engines.ACE_JAM, song_engines.ACE_V1})
    r = await client.post("/api/v1/studio/song/create", headers=h,
                          json={"style": "pop", "lyrics": "la la", "language": "en"})
    job = await _wait(client, h, r.json()["data"]["id"])
    assert job["status"] == "FAILED" and job["quota_hit"] is True


async def _make_voice(client, h):
    files = {"file": ("ref.wav", _wav_bytes(_speech_like(9)), "audio/wav")}
    r = await client.post("/api/v1/cloud/voices", headers=h, files=files,
                          data={"name": "Me", "consent_given": "true", "reference_language": "hi"})
    assert r.status_code == 201, r.text
    return r.json()["data"]["id"]


async def test_sing_cover_remix_and_rights_gate(client, studio_env):
    h = await _auth(client)
    vid = await _make_voice(client, h)

    r = await client.post("/api/v1/studio/song/sing", headers=h, json={
        "voice_id": vid, "lyrics": "ಚಂದ್ರ ಬಂದ ಬಾನಿನಲ್ಲಿ", "language": "kn", "backing_style": "folk", "duration": 15})
    sing = await _wait(client, h, r.json()["data"]["id"])
    assert sing["status"] == "COMPLETED", sing
    assert {"vocals", "instrumental", "song"} <= set(sing["files"])
    omni = next(c for c in studio_env["calls"] if c[0] == song_engines.OMNI_SING)
    assert omni[2]["text"].startswith("[singing]") and omni[2]["lang"] == "Kannada"

    song = ("song.wav", _wav_bytes(_speech_like(4, 44100)), "audio/wav")
    r = await client.post("/api/v1/studio/song/cover", headers=h, files={"file": song}, data={"voice_id": vid})
    assert r.status_code == 403  # rights confirmation required for uploads
    r = await client.post("/api/v1/studio/song/cover", headers=h, files={"file": song},
                          data={"voice_id": vid, "rights_confirmed": "true", "semitones": "2"})
    assert r.status_code == 202, r.text
    cover = await _wait(client, h, r.json()["data"]["id"])
    assert cover["status"] == "COMPLETED", cover
    assert {"original_vocals", "instrumental", "vocals", "song"} <= set(cover["files"])
    seed = next(c for c in studio_env["calls"] if c[0] == song_engines.SEED_VC)
    assert seed[2]["f0_condition"] is True and seed[2]["pitch_shift"] == 2

    r = await client.post("/api/v1/studio/song/remix", headers=h,
                          json={"job_id": cover["id"], "vocal_db": 3, "backing_db": -6, "semitones": -1})
    remix = await _wait(client, h, r.json()["data"]["id"])
    assert remix["status"] == "COMPLETED" and "song" in remix["files"]

    hist = (await client.get("/api/v1/studio/history", headers=h)).json()["data"]
    assert {j["kind"] for j in hist} >= {"sing", "cover", "remix"}
    assert (await client.delete(f"/api/v1/studio/jobs/{remix['id']}", headers=h)).status_code == 200


async def test_chant(client, studio_env):
    h = await _auth(client)
    r = await client.post("/api/v1/studio/song/chant", headers=h, json={"text": "वसुदेवसुतं देवं।", "meter": "anuṣṭubh"})
    job = await _wait(client, h, r.json()["data"]["id"])
    assert job["status"] == "COMPLETED" and "anuṣṭubh" in job["meta"]["analysis"]
