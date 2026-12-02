"""
Cloud Voice Service (backend/app/services/cloud_voice_service.py)
-----------------------------------------------------------------
Orchestrates hosted voice cloning + TTS:

- Voice creation: consent gate, validation, reference preparation (trim/normalise/24 kHz),
  cached per-voice assets (prepared reference, transcript, provider artefacts such as
  fal speaker embeddings) stored in `data/voice_profiles/<id>/cloud_voice.json`.
- Generation jobs: text chunking -> per-chunk hosted inference (with fallback) ->
  progressive chunk files (play while the rest renders) -> stitched final audio.
  Async, cancellable, progress-reporting, chunk-level result caching.
- Usage limits (chars/day), cost estimates, latency metrics (TTFA, total), history.

Jobs run in-process on asyncio with a global concurrency limit. That is sufficient for a
single API instance because the heavy lifting happens on remote GPUs; a Redis/Celery
queue is only needed when running multiple API replicas.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import shutil
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.database import AsyncSessionLocal
from app.core.logging import logger
from app.models.cloud_generation import CloudGeneration
from app.models.user import User
from app.models.voice_profile import VoiceProfile
from app.ai.cloud import audio_utils
from app.ai.cloud.base import CancelToken, GenerationCancelled, ProviderQuotaError, SynthesisParams, VoiceReference
from app.ai.cloud.catalog import EMOTIONS, LANGUAGES, MODELS, supported_language_codes
from app.ai.cloud.manager import cloud_manager
from app.ai.cloud.providers import transcribe_reference

ASSETS_FILE = "cloud_voice.json"
REF_FILE = "cloud_ref.wav"


# =============================================================================
# Text chunking
# =============================================================================

_SENTENCE_END = re.compile(r"(?<=[.!?।॥。！？])\s+|\n+")


FIRST_CHUNK_MIN = 30   # chars: shorter openings ("Hi!") get the next sentence added
FIRST_CHUNK_MAX = 120  # chars: cap for the opening chunk


def chunk_text(text: str, max_chars: int) -> List[str]:
    """Splits on sentence boundaries, packs sentences up to max_chars, splits long sentences on commas/spaces."""
    text = re.sub(r"[ \t]+", " ", text.strip())
    sentences = [s.strip() for s in _SENTENCE_END.split(text) if s and s.strip()]
    pieces: List[str] = []
    for s in sentences:
        if len(s) <= max_chars:
            pieces.append(s)
            continue
        buf = ""
        for part in re.split(r"(?<=[,;:،，、])\s*", s):
            for word in part.split(" "):
                cand = f"{buf} {word}".strip() if buf else word
                if len(cand) > max_chars and buf:
                    pieces.append(buf)
                    buf = word
                else:
                    buf = cand
        if buf:
            pieces.append(buf)
    # The first chunk is just the opening sentence (topped up to FIRST_CHUNK_MIN chars when it is
    # very short) so the first audio arrives quickly; later sentences are packed up to max_chars
    # to keep the number of remote calls low.
    chunks: List[str] = []
    first_max = min(max_chars, FIRST_CHUNK_MAX)
    for p in pieces:
        if len(chunks) == 1 and len(chunks[0]) < FIRST_CHUNK_MIN:
            limit = first_max
        elif len(chunks) == 1:
            limit = 0  # first chunk is closed
        else:
            limit = max_chars
        if chunks and len(chunks[-1]) + 1 + len(p) <= limit:
            chunks[-1] = f"{chunks[-1]} {p}"
        else:
            chunks.append(p)
    return chunks


# =============================================================================
# Job state
# =============================================================================

@dataclass
class ChunkState:
    index: int
    text: str
    status: str = "pending"        # pending/running/done/failed
    url: Optional[str] = None
    duration_s: Optional[float] = None
    provider: Optional[str] = None
    model: Optional[str] = None
    cached: bool = False
    latency_ms: Optional[float] = None


@dataclass
class JobState:
    id: str
    user_id: str
    voice_id: str
    voice_name: str
    text: str
    language: str
    emotion: Optional[str]
    intensity: float
    speed: float
    pitch: float
    seed: int
    model_override: Optional[str]
    status: str = "QUEUED"
    stage: str = "Queued"
    chunks: List[ChunkState] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    first_audio_at: Optional[float] = None
    finished_at: Optional[float] = None
    error: Optional[str] = None
    output_url: Optional[str] = None
    cost_usd: float = 0.0
    emotion_applied: bool = True
    attempts: List[Dict[str, Any]] = field(default_factory=list)
    cancel: CancelToken = field(default_factory=CancelToken)
    task: Optional[asyncio.Task] = None

    @property
    def progress(self) -> float:
        if not self.chunks:
            return 0.0
        done = sum(1 for c in self.chunks if c.status == "done")
        if self.status == "COMPLETED":
            return 100.0
        return round(done / len(self.chunks) * 95, 1)

    def to_dict(self) -> Dict[str, Any]:
        now = time.time()
        return {
            "id": self.id,
            "status": self.status,
            "stage": self.stage,
            "progress": self.progress,
            "voice_id": self.voice_id,
            "voice_name": self.voice_name,
            "text": self.text,
            "language": self.language,
            "emotion": self.emotion,
            "emotion_applied": self.emotion_applied,
            "intensity": self.intensity,
            "speed": self.speed,
            "pitch": self.pitch,
            "chunks": [c.__dict__ for c in self.chunks],
            "output_url": self.output_url,
            "error": self.error,
            "cost_usd": round(self.cost_usd, 5),
            "ttfa_ms": round((self.first_audio_at - self.created_at) * 1000) if self.first_audio_at else None,
            "elapsed_ms": round(((self.finished_at or now) - self.created_at) * 1000),
            "attempts": self.attempts[-20:],
            "models_used": sorted({c.model for c in self.chunks if c.model}),
            "providers_used": sorted({c.provider for c in self.chunks if c.provider}),
        }


# =============================================================================
# Service
# =============================================================================

class CloudVoiceService:
    def __init__(self) -> None:
        self._jobs: Dict[str, JobState] = {}
        self._sem: Optional[asyncio.Semaphore] = None
        self._asset_locks: Dict[str, asyncio.Lock] = {}

    # ----------------------------------------------------------- paths
    @staticmethod
    def voice_dir(voice_id: str) -> Path:
        return settings.VOICE_PROFILES_DIR / voice_id

    @staticmethod
    def jobs_dir(job_id: str) -> Path:
        return settings.CLOUD_DIR / "jobs" / job_id

    @staticmethod
    def cache_dir() -> Path:
        return settings.CLOUD_DIR / "cache"

    def _semaphore(self) -> asyncio.Semaphore:
        if self._sem is None:
            self._sem = asyncio.Semaphore(max(1, settings.CLOUD_MAX_CONCURRENT_JOBS))
        return self._sem

    def _lock_for(self, voice_id: str) -> asyncio.Lock:
        return self._asset_locks.setdefault(voice_id, asyncio.Lock())

    # ----------------------------------------------------------- assets
    def load_assets(self, voice_id: str) -> Dict[str, Any]:
        p = self.voice_dir(voice_id) / ASSETS_FILE
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                logger.warning(f"[cloud] corrupt assets file for voice {voice_id}; rebuilding")
        return {}

    def save_assets(self, voice_id: str, assets: Dict[str, Any]) -> None:
        d = self.voice_dir(voice_id)
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / (ASSETS_FILE + ".tmp")
        tmp.write_text(json.dumps(assets, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(d / ASSETS_FILE)

    async def ensure_reference(self, profile: VoiceProfile) -> VoiceReference:
        """Returns the prepared reference; prepares it from legacy profiles on first use."""
        async with self._lock_for(profile.id):
            assets = self.load_assets(profile.id)
            ref_path = self.voice_dir(profile.id) / REF_FILE
            if not ref_path.exists() or not assets.get("sha256"):
                src = Path(profile.reference_audio_path or "")
                if not src.exists():
                    raise HTTPException(status.HTTP_409_CONFLICT, "Voice reference audio is missing on disk. Re-create this voice.")
                audio, report = await asyncio.to_thread(
                    audio_utils.prepare_reference, src.read_bytes(), settings.CLOUD_REFERENCE_MAX_SECONDS
                )
                audio_utils.write_wav(ref_path, audio, audio_utils.TARGET_SR)
                assets.update({
                    "sha256": audio_utils.sha256_file(ref_path),
                    "report": report.to_dict(),
                    "language": assets.get("language", "en"),
                    "transcript": None if report.trimmed else assets.get("transcript"),
                    "provider_cache": {},
                })
                self.save_assets(profile.id, assets)
            return VoiceReference(
                voice_id=profile.id,
                audio_path=ref_path,
                audio_sha256=assets["sha256"],
                transcript=assets.get("transcript"),
                language=assets.get("language", "en"),
                provider_cache=dict(assets.get("provider_cache", {})),
            )

    async def persist_provider_cache(self, voice_id: str, ref: VoiceReference) -> None:
        async with self._lock_for(voice_id):
            assets = self.load_assets(voice_id)
            if assets.get("sha256") == ref.audio_sha256 and assets.get("provider_cache") != ref.provider_cache:
                assets["provider_cache"] = ref.provider_cache
                self.save_assets(voice_id, assets)

    async def ensure_transcript(self, profile: VoiceProfile, ref: VoiceReference, cancel: Optional[CancelToken] = None) -> Optional[str]:
        if ref.transcript:
            return ref.transcript
        assets = self.load_assets(profile.id)
        # Avoid hammering ASR when it recently failed for quota reasons.
        if assets.get("transcript_error_at") and time.time() - assets["transcript_error_at"] < 300:
            return None
        try:
            text = await asyncio.to_thread(transcribe_reference, ref.audio_path, cancel)
        except Exception as exc:
            logger.warning(f"[cloud] reference transcription failed for {profile.id}: {exc}")
            async with self._lock_for(profile.id):
                assets = self.load_assets(profile.id)
                assets["transcript_error"] = str(exc)[:300]
                assets["transcript_error_at"] = time.time()
                self.save_assets(profile.id, assets)
            return None
        async with self._lock_for(profile.id):
            assets = self.load_assets(profile.id)
            if assets.get("sha256") == ref.audio_sha256:
                assets.update({"transcript": text, "transcript_source": "auto",
                               "transcript_error": None, "transcript_error_at": None})
                self.save_assets(profile.id, assets)
        ref.transcript = text
        return text

    def voice_summary(self, profile: VoiceProfile) -> Dict[str, Any]:
        assets = self.load_assets(profile.id)
        return {
            "id": profile.id,
            "name": profile.name,
            "description": profile.description,
            "is_default": profile.is_default,
            "consent_given": profile.consent_given,
            "consent_timestamp": profile.consent_timestamp.isoformat() if profile.consent_timestamp else None,
            "created_at": profile.created_at.isoformat() if profile.created_at else None,
            "cloud_ready": bool(assets.get("sha256")),
            "reference_language": assets.get("language", "en"),
            "transcript": assets.get("transcript"),
            "transcript_source": assets.get("transcript_source"),
            "transcript_error": assets.get("transcript_error"),
            "reference_report": assets.get("report"),
        }

    # ----------------------------------------------------------- voice CRUD
    async def create_voice(
        self,
        db: AsyncSession,
        user: User,
        audio_bytes: bytes,
        filename: str,
        name: str,
        description: Optional[str],
        consent_given: bool,
        transcript: Optional[str],
        reference_language: str,
    ) -> VoiceProfile:
        if not consent_given:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                "You must confirm that this is your voice or that you have the speaker's permission to clone it.",
            )
        name = name.strip()
        if not name or len(name) > 100:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "Voice name must be 1–100 characters.")
        if reference_language not in LANGUAGES:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, f"Unknown reference language '{reference_language}'.")
        if len(audio_bytes) > 25 * 1024 * 1024:
            raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "Audio file exceeds 25 MB.")
        transcript = (transcript or "").strip() or None

        try:
            audio, report = await asyncio.to_thread(
                audio_utils.prepare_reference,
                audio_bytes,
                settings.CLOUD_REFERENCE_MAX_SECONDS,
                30.0 if transcript else None,  # keep the full clip so a user transcript stays aligned
            )
        except audio_utils.AudioValidationError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc))
        if report.trimmed:
            transcript = None  # transcript no longer matches the trimmed clip -> auto-transcribe

        voice_id = str(uuid.uuid4())
        d = self.voice_dir(voice_id)
        d.mkdir(parents=True, exist_ok=True)
        suffix = Path(filename or "upload.wav").suffix.lower()[:6] or ".wav"
        raw_path = d / f"original{suffix}"
        raw_path.write_bytes(audio_bytes)
        ref_path = d / REF_FILE
        audio_utils.write_wav(ref_path, audio, audio_utils.TARGET_SR)
        legacy_ref = d / "reference.wav"  # keeps legacy studio features working with this voice
        shutil.copyfile(ref_path, legacy_ref)

        self.save_assets(voice_id, {
            "sha256": audio_utils.sha256_file(ref_path),
            "report": report.to_dict(),
            "language": reference_language,
            "transcript": transcript,
            "transcript_source": "user" if transcript else None,
            "provider_cache": {},
        })

        profile = VoiceProfile(
            id=voice_id,
            user_id=user.id,
            name=name,
            description=description,
            reference_audio_path=str(legacy_ref),
            raw_audio_path=str(raw_path),
            consent_given=True,
            consent_timestamp=datetime.now(timezone.utc),
            quality_metrics={
                "duration_seconds": report.used_duration_s,
                "speech_duration_seconds": report.speech_duration_s,
                "snr_db": report.snr_estimate_db,
                "clipping_ratio": report.clipping_ratio,
                "is_usable": True,
                "recommendation": " ".join(report.warnings) or "Good reference for cloning.",
                "cloud_engine": True,
            },
            is_default=False,
        )
        db.add(profile)
        await db.flush()
        return profile

    async def get_voice(self, db: AsyncSession, voice_id: str, user_id: str) -> VoiceProfile:
        res = await db.execute(select(VoiceProfile).where(VoiceProfile.id == voice_id, VoiceProfile.user_id == user_id))
        profile = res.scalar_one_or_none()
        if not profile:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Voice not found.")
        return profile

    async def list_voices(self, db: AsyncSession, user_id: str) -> List[VoiceProfile]:
        res = await db.execute(
            select(VoiceProfile).where(VoiceProfile.user_id == user_id).order_by(VoiceProfile.created_at.desc())
        )
        return list(res.scalars().all())

    async def delete_voice(self, db: AsyncSession, voice_id: str, user_id: str) -> None:
        profile = await self.get_voice(db, voice_id, user_id)
        for job in self._jobs.values():
            if job.voice_id == voice_id and job.status in ("QUEUED", "RUNNING"):
                job.cancel.cancel()
        d = self.voice_dir(voice_id)
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
        await db.delete(profile)
        await db.flush()

    async def update_transcript(self, db: AsyncSession, voice_id: str, user_id: str, transcript: str) -> Dict[str, Any]:
        profile = await self.get_voice(db, voice_id, user_id)
        await self.ensure_reference(profile)
        async with self._lock_for(voice_id):
            assets = self.load_assets(voice_id)
            assets.update({"transcript": transcript.strip() or None, "transcript_source": "user",
                           "transcript_error": None, "transcript_error_at": None,
                           "provider_cache": {}})  # embeddings built with old transcript are stale
            self.save_assets(voice_id, assets)
        return self.voice_summary(profile)

    # ----------------------------------------------------------- usage
    async def usage_today(self, db: AsyncSession, user_id: str) -> Dict[str, Any]:
        start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        res = await db.execute(
            select(func.coalesce(func.sum(CloudGeneration.char_count), 0),
                   func.coalesce(func.sum(CloudGeneration.cost_usd), 0.0),
                   func.count(CloudGeneration.id))
            .where(CloudGeneration.user_id == user_id,
                   CloudGeneration.created_at >= start,
                   CloudGeneration.status.in_(["COMPLETED", "CANCELLED"]))
        )
        chars, cost, count = res.one()
        inflight = sum(len(j.text) for j in self._jobs.values()
                       if j.user_id == user_id and j.status in ("QUEUED", "RUNNING"))
        used = int(chars) + inflight
        return {
            "chars_used_today": used,
            "daily_char_limit": settings.CLOUD_DAILY_CHAR_LIMIT,
            "chars_remaining": max(0, settings.CLOUD_DAILY_CHAR_LIMIT - used),
            "generations_today": int(count),
            "estimated_cost_usd_today": round(float(cost), 4),
        }

    # ----------------------------------------------------------- generation
    async def start_generation(
        self,
        db: AsyncSession,
        user: User,
        voice_id: str,
        text: str,
        language: str,
        emotion: Optional[str],
        intensity: float,
        speed: float,
        pitch: float,
        seed: int,
        model_override: Optional[str],
    ) -> JobState:
        text = text.strip()
        if not text:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "Text is empty.")
        if len(text) > settings.CLOUD_MAX_TEXT_CHARS:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, f"Text exceeds {settings.CLOUD_MAX_TEXT_CHARS} characters.")
        if language not in supported_language_codes():
            raise HTTPException(status.HTTP_400_BAD_REQUEST, f"Language '{language}' is not supported by any hosted model.")
        if emotion and emotion not in EMOTIONS:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, f"Unknown emotion '{emotion}'.")
        if model_override and model_override not in MODELS:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, f"Unknown model '{model_override}'.")
        if model_override and language not in MODELS[model_override].languages:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, f"{MODELS[model_override].name} does not support this language.")
        usage = await self.usage_today(db, user.id)
        if len(text) > usage["chars_remaining"]:
            raise HTTPException(
                status.HTTP_429_TOO_MANY_REQUESTS,
                f"Daily limit reached: {usage['chars_remaining']} of {settings.CLOUD_DAILY_CHAR_LIMIT} characters left today.",
            )
        active = [j for j in self._jobs.values() if j.user_id == user.id and j.status in ("QUEUED", "RUNNING")]
        if len(active) >= 3:
            raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "You already have 3 generations running. Wait or cancel one.")

        profile = await self.get_voice(db, voice_id, user.id)
        if not profile.consent_given:
            raise HTTPException(status.HTTP_403_FORBIDDEN, "This voice has no recorded cloning consent.")

        max_chars = cloud_manager.max_chars_for(language, emotion, model_override)
        job = JobState(
            id=str(uuid.uuid4()), user_id=user.id, voice_id=profile.id, voice_name=profile.name,
            text=text, language=language, emotion=emotion if emotion != "neutral" else None,
            intensity=float(np.clip(intensity, 0, 1)), speed=float(speed), pitch=float(pitch),
            seed=int(seed), model_override=model_override,
        )
        job.chunks = [ChunkState(i, t) for i, t in enumerate(chunk_text(text, max_chars))]
        self._jobs[job.id] = job
        self._prune_jobs()
        job.task = asyncio.create_task(self._run_job(job, profile))
        return job

    def get_job(self, job_id: str, user_id: str) -> Optional[JobState]:
        job = self._jobs.get(job_id)
        if job and job.user_id == user_id:
            return job
        return None

    def cancel_job(self, job_id: str, user_id: str) -> Optional[JobState]:
        job = self.get_job(job_id, user_id)
        if job and job.status in ("QUEUED", "RUNNING"):
            job.cancel.cancel()
            job.stage = "Cancelling…"
        return job

    def _prune_jobs(self) -> None:
        cutoff = time.time() - 6 * 3600
        for jid in [j.id for j in self._jobs.values() if j.finished_at and j.finished_at < cutoff]:
            self._jobs.pop(jid, None)

    def _cache_key(self, ref: VoiceReference, job: JobState, text: str) -> str:
        blob = json.dumps({
            "v": 2, "ref": ref.audio_sha256, "tr": ref.transcript, "lang": job.language,
            "emo": job.emotion, "int": round(job.intensity, 2), "seed": job.seed,
            "model": job.model_override, "text": text,
        }, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    async def _run_job(self, job: JobState, profile: VoiceProfile) -> None:
        out_dir = self.jobs_dir(job.id)
        out_dir.mkdir(parents=True, exist_ok=True)
        chunk_audio: List[np.ndarray] = []
        try:
            async with self._semaphore():
                job.cancel.raise_if_cancelled()
                job.status, job.started_at = "RUNNING", time.time()
                job.stage = "Preparing voice reference"
                ref = await self.ensure_reference(profile)

                plan = cloud_manager.plan(job.language, job.emotion, job.model_override)
                needs_tr = any(p.requires_transcript for p in plan[:1])
                benefits_tr = any(p.model_key in ("qwen3_tts", "cosyvoice3") for p in plan[:2])
                if not ref.transcript and (needs_tr or benefits_tr):
                    job.stage = "Transcribing reference (one-time, cached)"
                    await self.ensure_transcript(profile, ref, job.cancel)

                for chunk in job.chunks:
                    job.cancel.raise_if_cancelled()
                    chunk.status = "running"
                    job.stage = f"Generating part {chunk.index + 1} of {len(job.chunks)}"
                    cache_file = self.cache_dir() / f"{self._cache_key(ref, job, chunk.text)}.wav"
                    meta: Dict[str, Any] = {}
                    t0 = time.perf_counter()
                    if settings.CLOUD_CACHE_ENABLED and cache_file.exists():
                        raw = cache_file
                        chunk.cached = True
                        cmeta_path = cache_file.with_suffix(".json")
                        if cmeta_path.exists():
                            meta = json.loads(cmeta_path.read_text(encoding="utf-8"))
                        chunk.provider, chunk.model = meta.get("provider"), meta.get("model")
                    else:
                        raw = out_dir / f"raw_{chunk.index:03d}.wav"
                        params = SynthesisParams(chunk.text, job.language, job.emotion, job.intensity, job.seed)
                        outcome = await asyncio.to_thread(
                            cloud_manager.synthesize_chunk, ref, params, raw, job.cancel, job.model_override
                        )
                        res = outcome.result
                        job.attempts.extend(a.__dict__ for a in outcome.attempts)
                        job.cost_usd += res.cost_usd
                        job.emotion_applied = job.emotion_applied and outcome.emotion_applied
                        chunk.provider, chunk.model = res.provider, res.model
                        meta = {"provider": res.provider, "model": res.model, **res.metadata}
                        await self.persist_provider_cache(profile.id, ref)
                        if settings.CLOUD_CACHE_ENABLED:
                            self.cache_dir().mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(raw, cache_file)
                            cache_file.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

                    audio, sr = audio_utils.load_audio(raw)
                    audio = await asyncio.to_thread(audio_utils.apply_post_processing, audio, sr, job.speed, job.pitch)
                    audio = audio_utils.loudness_normalize(audio)
                    final_chunk = out_dir / f"chunk_{chunk.index:03d}.wav"
                    audio_utils.write_wav(final_chunk, audio, sr)
                    chunk_audio.append(audio)
                    chunk.duration_s = round(len(audio) / sr, 2)
                    chunk.latency_ms = round((time.perf_counter() - t0) * 1000)
                    chunk.url = f"{settings.API_V1_STR}/cloud/jobs/{job.id}/chunks/{chunk.index}"
                    chunk.status = "done"
                    if job.first_audio_at is None:
                        job.first_audio_at = time.time()

                job.stage = "Finalising audio"
                final = audio_utils.stitch(chunk_audio, audio_utils.TARGET_SR)
                audio_utils.write_wav(out_dir / "output.wav", final, audio_utils.TARGET_SR)
                job.output_url = f"{settings.API_V1_STR}/cloud/jobs/{job.id}/audio"
                job.status, job.stage = "COMPLETED", "Done"
        except GenerationCancelled:
            job.status, job.stage = "CANCELLED", "Cancelled"
            for c in job.chunks:
                if c.status in ("pending", "running"):
                    c.status = "cancelled"
        except HTTPException as exc:
            job.status, job.stage, job.error = "FAILED", "Failed", str(exc.detail)
        except Exception as exc:
            logger.error(f"[cloud] job {job.id} failed: {exc}", exc_info=not isinstance(exc, ProviderQuotaError))
            job.status, job.stage, job.error = "FAILED", "Failed", str(exc)[:1000]
            for c in job.chunks:
                if c.status == "running":
                    c.status = "failed"
        finally:
            job.finished_at = time.time()
            await self._persist(job)

    async def _persist(self, job: JobState) -> None:
        d = job.to_dict()
        try:
            async with AsyncSessionLocal() as db:
                done_chars = sum(len(c.text) for c in job.chunks if c.status == "done" and not c.cached)
                db.add(CloudGeneration(
                    id=job.id, user_id=job.user_id, voice_profile_id=job.voice_id, voice_name=job.voice_name,
                    status=job.status, text=job.text,
                    char_count=len(job.text) if job.status == "COMPLETED" else done_chars,
                    language=job.language, emotion=job.emotion, intensity=job.intensity,
                    speed=job.speed, pitch=job.pitch,
                    model=",".join(d["models_used"]) or None, provider=",".join(d["providers_used"]) or None,
                    emotion_applied=job.emotion_applied if job.emotion else None,
                    chunks_total=len(job.chunks), chunks_cached=sum(1 for c in job.chunks if c.cached),
                    ttfa_ms=d["ttfa_ms"], total_ms=d["elapsed_ms"],
                    audio_seconds=round(sum(c.duration_s or 0 for c in job.chunks), 2),
                    cost_usd=round(job.cost_usd, 5),
                    output_path=str(self.jobs_dir(job.id) / "output.wav") if job.status == "COMPLETED" else None,
                    error_message=job.error,
                    details={"chunks": d["chunks"], "attempts": d["attempts"]},
                ))
                await db.commit()
        except Exception as exc:
            logger.error(f"[cloud] could not persist job {job.id}: {exc}")

    async def history(self, db: AsyncSession, user_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        res = await db.execute(
            select(CloudGeneration).where(CloudGeneration.user_id == user_id)
            .order_by(CloudGeneration.created_at.desc()).limit(limit)
        )
        rows = []
        for g in res.scalars().all():
            has_audio = bool(g.output_path and Path(g.output_path).exists())
            rows.append({
                "id": g.id, "status": g.status, "text": g.text, "char_count": g.char_count,
                "voice_id": g.voice_profile_id, "voice_name": g.voice_name, "language": g.language,
                "emotion": g.emotion, "emotion_applied": g.emotion_applied, "speed": g.speed, "pitch": g.pitch,
                "model": g.model, "provider": g.provider, "ttfa_ms": g.ttfa_ms, "total_ms": g.total_ms,
                "audio_seconds": g.audio_seconds, "cost_usd": g.cost_usd, "chunks_cached": g.chunks_cached,
                "chunks_total": g.chunks_total, "error": g.error_message,
                "created_at": g.created_at.isoformat() if g.created_at else None,
                "output_url": f"{settings.API_V1_STR}/cloud/jobs/{g.id}/audio" if has_audio else None,
            })
        return rows

    async def output_path_for(self, db: AsyncSession, job_id: str, user_id: str) -> Optional[Path]:
        job = self.get_job(job_id, user_id)
        if job and job.status == "COMPLETED":
            return self.jobs_dir(job_id) / "output.wav"
        res = await db.execute(select(CloudGeneration).where(CloudGeneration.id == job_id, CloudGeneration.user_id == user_id))
        g = res.scalar_one_or_none()
        return Path(g.output_path) if g and g.output_path else None

    async def delete_generation(self, db: AsyncSession, job_id: str, user_id: str) -> None:
        res = await db.execute(select(CloudGeneration).where(CloudGeneration.id == job_id, CloudGeneration.user_id == user_id))
        g = res.scalar_one_or_none()
        if not g:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Generation not found.")
        shutil.rmtree(self.jobs_dir(job_id), ignore_errors=True)
        self._jobs.pop(job_id, None)
        await db.delete(g)
        await db.flush()

    async def metrics(self, db: AsyncSession, user_id: str) -> Dict[str, Any]:
        res = await db.execute(
            select(CloudGeneration.provider, CloudGeneration.model,
                   func.count(CloudGeneration.id), func.avg(CloudGeneration.ttfa_ms),
                   func.avg(CloudGeneration.total_ms), func.sum(CloudGeneration.audio_seconds))
            .where(CloudGeneration.user_id == user_id, CloudGeneration.status == "COMPLETED")
            .group_by(CloudGeneration.provider, CloudGeneration.model)
        )
        return {"by_route": [
            {"provider": p, "model": m, "generations": n,
             "avg_ttfa_ms": round(a or 0), "avg_total_ms": round(t or 0), "audio_seconds": round(s or 0, 1)}
            for p, m, n, a, t, s in res.all()
        ]}


cloud_voice_service = CloudVoiceService()
