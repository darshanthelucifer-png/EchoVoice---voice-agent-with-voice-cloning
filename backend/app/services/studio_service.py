"""
Studio service (backend/app/services/studio_service.py)
-------------------------------------------------------
Job runners for the ready-made Indian voices and the cloud Song Studio. Each runner is a
coroutine that pushes blocking Space calls to worker threads and reports stage/progress on
the StudioJob, publishing playable files as soon as they exist.
"""

from __future__ import annotations

import asyncio
import hashlib
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from app.core.config import settings
from app.ai.cloud import audio_utils, indic_voices, song_engines as se
from app.ai.cloud.base import CloudProviderError
from app.services.cloud_voice_service import chunk_text
from app.services.studio_jobs import StudioJob, studio_jobs


def _cache_dir() -> Path:
    d = settings.CLOUD_DIR / "studio_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


# =============================================================================
# Ready-made Indian voices
# =============================================================================

def start_indic_tts(user_id: str, voice: indic_voices.PresetVoice, text: str, speed: float, pitch: float,
                    expressive: float) -> StudioJob:
    lang = indic_voices.LANGUAGES[voice.language]
    params = {"voice_id": voice.id, "voice_name": voice.name, "language": voice.language, "language_name": lang.name,
              "text": text, "speed": speed, "pitch": pitch, "expressive": expressive}

    async def run(job: StudioJob) -> None:
        pieces = chunk_text(text, indic_voices.ENGINE_MAX_CHARS[voice.engine])
        job.chunks = [{"index": i, "text": p, "status": "pending"} for i, p in enumerate(pieces)]
        rendered: List[np.ndarray] = []
        for i, piece in enumerate(pieces):
            job.cancel.raise_if_cancelled()
            job.set(f"Speaking part {i + 1} of {len(pieces)}", i / len(pieces) * 95)
            job.chunks[i]["status"] = "running"
            key = hashlib.sha256(f"{voice.id}|{speed:.2f}|{pitch:.2f}|{expressive:.2f}|{piece}".encode()).hexdigest()[:32]
            cached = _cache_dir() / f"indic_{key}.wav"
            out = job.dir / f"chunk_{i:03d}.wav"
            if cached.exists():
                shutil.copyfile(cached, out)
                info = {"engine": "cache", "cached": True}
            else:
                info = await asyncio.to_thread(indic_voices.synthesize, voice, piece, out, speed, pitch, expressive,
                                               job.cancel, settings.CLOUD_REQUEST_TIMEOUT_S)
                if not info.get("fallback"):
                    shutil.copyfile(out, cached)
            audio, sr = audio_utils.load_audio(out)
            rendered.append(audio)
            job.chunks[i].update({"status": "done", "url": f"/api/v1/studio/jobs/{job.id}/files/chunk_{i}",
                                  "duration_s": round(len(audio) / sr, 2), **{k: info.get(k) for k in
                                  ("engine", "voice_used_name", "fallback", "space", "cached")}})
            if info.get("fallback"):
                job.meta["fallback_note"] = (f"{voice.name} was unavailable, so {info.get('voice_used_name')} "
                                             f"({info.get('engine')}) was used.")
            job.meta.setdefault("errors", []).extend(info.get("errors", [])[-4:])
            job.add_file(f"chunk_{i}", out)
        job.set("Joining audio", 97)
        final = audio_utils.loudness_normalize(audio_utils.stitch(rendered, audio_utils.TARGET_SR, gap_s=0.18))
        out = job.dir / "speech.wav"
        audio_utils.write_wav(out, final, audio_utils.TARGET_SR)
        job.add_file("audio", out)
        job.meta["duration_s"] = round(len(final) / audio_utils.TARGET_SR, 2)
        job.meta["engines_used"] = sorted({c.get("engine") for c in job.chunks if c.get("engine")})

    return studio_jobs.start(user_id, "indic_tts", f"{voice.name} · {lang.name}", params, run)


# =============================================================================
# Song Studio
# =============================================================================

def _caption(style: str, custom_tags: str, language: str) -> str:
    tags = se.STYLE_PRESETS.get(style, {}).get("tags", "")
    lang = se.SONG_LANGUAGES.get(language, ("", ""))[0]
    parts = [t for t in (tags, custom_tags.strip(), f"{lang} lyrics" if lang and language != "en" else "") if t]
    return ", ".join(parts) or "melodic pop song"


def _publish(job: StudioJob, name: str, src: Path, stereo: bool = True) -> Path:
    """Normalises a remote file to 44.1 kHz stereo WAV inside the job dir."""
    dst = job.dir / f"{name}.wav"
    audio = se.load_stereo(src)
    if len(audio) == 0 or not np.isfinite(audio).all():
        raise CloudProviderError(f"Received empty or invalid audio for {name}")
    se.write_stereo(dst, audio)
    job.add_file(name, dst)
    return dst


def start_song(user_id: str, style: str, custom_tags: str, lyrics: str, language: str, duration: float,
               seed: int, instrumental: bool, allow_cpu: bool) -> StudioJob:
    caption = _caption(style, custom_tags, language)
    params = {"style": style, "custom_tags": custom_tags, "lyrics": lyrics, "language": language,
              "duration": duration, "seed": seed, "instrumental": instrumental, "caption": caption}

    async def run(job: StudioJob) -> None:
        job.set("Composing on a cloud GPU (ACE-Step)", 5)
        errors: List[Dict[str, Any]] = job.meta.setdefault("errors", [])
        path, meta = await asyncio.to_thread(se.generate_music, caption, "" if instrumental else lyrics,
                                             duration, seed, job.cancel, allow_cpu, errors)
        job.meta.update(meta)
        job.set("Mastering", 92)
        _publish(job, "song", path)

    title = se.STYLE_PRESETS.get(style, {}).get("label", "Custom song")
    return studio_jobs.start(user_id, "song", f"{title} · {se.SONG_LANGUAGES.get(language, ('', ''))[0]}", params, run)


def start_compose(user_id: str, description: str, duration: float, seed: int) -> StudioJob:
    params = {"description": description, "duration": duration, "seed": seed}

    async def run(job: StudioJob) -> None:
        job.set("AI is writing lyrics and composing", 5)
        errors: List[Dict[str, Any]] = job.meta.setdefault("errors", [])
        path, meta = await asyncio.to_thread(se.compose_song, description, duration, seed, job.cancel, errors)
        job.meta.update(meta)
        if meta.get("title"):
            job.title = str(meta["title"])[:120]
        job.set("Mastering", 92)
        _publish(job, "song", path)

    return studio_jobs.start(user_id, "compose", description[:60], params, run)


def start_sing(user_id: str, ref_path: Path, ref_text: Optional[str], voice_name: str, lyrics: str, language: str,
               instruct: str, speed: float, backing_style: Optional[str], duration: float, vocal_db: float,
               backing_db: float) -> StudioJob:
    params = {"voice_name": voice_name, "lyrics": lyrics, "language": language, "instruct": instruct,
              "speed": speed, "backing_style": backing_style, "duration": duration,
              "vocal_db": vocal_db, "backing_db": backing_db}

    async def run(job: StudioJob) -> None:
        errors: List[Dict[str, Any]] = job.meta.setdefault("errors", [])
        job.set(f"Singing in {voice_name}'s voice", 5)
        vpath, meta = await asyncio.to_thread(se.sing_with_voice, ref_path, ref_text, lyrics, language, instruct,
                                              speed, job.cancel, errors)
        job.meta.update(meta)
        vocals_file = _publish(job, "vocals", vpath)
        if not backing_style:
            job.add_file("song", vocals_file)
            return
        job.set("Composing the backing track", 45)
        vocals = se.load_stereo(vocals_file)
        dur = max(duration, len(vocals) / se.SONG_SR + 4)
        bpath, bmeta = await asyncio.to_thread(se.generate_music, _caption(backing_style, "instrumental, no vocals", "en"),
                                               "", min(dur, 240), 0, job.cancel, False, errors)
        job.meta["backing_engine"] = bmeta.get("engine_label")
        backing_file = _publish(job, "instrumental", bpath)
        job.set("Mixing", 92)
        lead_in = np.zeros((int(1.5 * se.SONG_SR), 2), dtype=np.float32)
        mix = se.mix_tracks(np.concatenate([lead_in, vocals]), se.load_stereo(backing_file), vocal_db, backing_db)
        out = job.dir / "song.wav"
        se.write_stereo(out, mix)
        job.add_file("song", out)

    return studio_jobs.start(user_id, "sing", f"{voice_name} sings · {se.SONG_LANGUAGES.get(language, ('', ''))[0]}",
                             params, run)


def start_cover(user_id: str, song_path: Path, source_label: str, ref_path: Path, voice_name: str,
                semitones: float, high_quality: bool, vocal_db: float, backing_db: float) -> StudioJob:
    params = {"source": source_label, "voice_name": voice_name, "semitones": semitones,
              "high_quality": high_quality, "vocal_db": vocal_db, "backing_db": backing_db}

    async def run(job: StudioJob) -> None:
        errors: List[Dict[str, Any]] = job.meta.setdefault("errors", [])
        src = job.dir / f"source{song_path.suffix.lower() or '.wav'}"
        shutil.copyfile(song_path, src)
        if song_path.name.startswith("echovoice_song_"):  # uploaded temp file
            song_path.unlink(missing_ok=True)
        job.set("Separating vocals from the music (free shared CPU: often 5–20 min)", 5)
        vocals, stems, smeta = await asyncio.to_thread(se.separate_stems, src, high_quality, job.cancel, errors)
        job.meta.update(smeta)
        orig_vocals = _publish(job, "original_vocals", vocals)
        backing = None
        for s in stems:
            a = se.load_stereo(s)
            backing = a if backing is None else _sum(backing, a)
        if backing is None:
            raise CloudProviderError("No instrumental stems were returned")
        inst = job.dir / "instrumental.wav"
        se.write_stereo(inst, backing)
        job.add_file("instrumental", inst)
        job.set(f"Re-singing the vocals in {voice_name}'s voice", 45)
        conv, cmeta = await asyncio.to_thread(se.convert_singing, orig_vocals, ref_path, semitones, job.cancel, errors)
        job.meta.update(cmeta)
        new_vocals = _publish(job, "vocals", conv)
        job.set("Mixing", 92)
        backing_shifted = se.pitch_shift_stereo(backing, semitones)
        mix = se.mix_tracks(se.load_stereo(new_vocals), backing_shifted, vocal_db, backing_db, fade_s=0.3)
        out = job.dir / "song.wav"
        se.write_stereo(out, mix)
        job.add_file("song", out)

    return studio_jobs.start(user_id, "cover", f"{voice_name} cover · {source_label}"[:120], params, run)


def _sum(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    n = max(len(a), len(b))
    out = np.zeros((n, 2), dtype=np.float32)
    out[: len(a)] += a
    out[: len(b)] += b
    return out


def start_chant(user_id: str, text: str, meter: str, seed: int) -> StudioJob:
    params = {"text": text, "meter": meter, "seed": seed}

    async def run(job: StudioJob) -> None:
        errors: List[Dict[str, Any]] = job.meta.setdefault("errors", [])
        job.set("Chanting (meter-aware Sanskrit)", 10)
        path, meta = await asyncio.to_thread(se.chant, text, meter, seed, job.cancel, errors)
        job.meta.update(meta)
        _publish(job, "song", path)

    return studio_jobs.start(user_id, "chant", "Sanskrit chant · " + text.strip().splitlines()[0][:40], params, run)


def start_remix(user_id: str, source: StudioJob, vocal_db: float, backing_db: float, semitones: float) -> StudioJob:
    """Fast local remix of a finished job that has separate vocals + instrumental stems."""
    vocals_p = source.dir / source.files["vocals"]
    inst_p = source.dir / source.files["instrumental"]
    params = {"source_job": source.id, "vocal_db": vocal_db, "backing_db": backing_db, "semitones": semitones}

    async def run(job: StudioJob) -> None:
        job.set("Remixing", 20)

        def work() -> Path:
            v = se.pitch_shift_stereo(se.load_stereo(vocals_p), semitones)
            b = se.pitch_shift_stereo(se.load_stereo(inst_p), semitones)
            if source.kind == "sing":
                v = np.concatenate([np.zeros((int(1.5 * se.SONG_SR), 2), dtype=np.float32), v])
            out = job.dir / "song.wav"
            se.write_stereo(out, se.mix_tracks(v, b, vocal_db, backing_db))
            return out

        job.add_file("song", await asyncio.to_thread(work))

    return studio_jobs.start(user_id, "remix", f"Remix · {source.title}"[:120], params, run)
