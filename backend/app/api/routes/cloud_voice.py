"""
Cloud Voice API (backend/app/api/routes/cloud_voice.py)
------------------------------------------------------
Hosted voice cloning + multilingual TTS endpoints. All routes require authentication;
audio routes also accept `?token=` so `<audio src>` elements can stream them.
Provider API keys stay server-side and are never returned.
"""

from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user, get_current_user_flexible, get_db, oauth2_scheme_optional
from app.core.config import settings
from app.core.rate_limit import limiter
from app.models.user import User
from app.schemas.common import APIResponse
from app.services.cloud_voice_service import cloud_voice_service
from app.ai.cloud.catalog import (
    EMOTIONS, LANGUAGES, MODELS, emotions_for_language, models_for_language, route_models,
    supported_language_codes,
)
from app.ai.cloud.manager import cloud_manager

router = APIRouter(prefix="/cloud", tags=["Cloud Voice Cloning & TTS"])


def _require_user(user: Optional[User]) -> User:
    if not user:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Authentication required")
    return user


async def media_user(
    token: Optional[str] = Query(None, description="Session token (for <audio src> streaming)"),
    token_header: Optional[str] = Depends(oauth2_scheme_optional),
    db: AsyncSession = Depends(get_db),
) -> Optional[User]:
    """Auth for media URLs: Bearer header or ?token= query (audio elements cannot send headers)."""
    return await get_current_user_flexible(db=db, token_header=token_header, token_query=token)


# ----------------------------------------------------------------- catalog
@router.get("/catalog", summary="Hosted models, genuinely supported languages, native emotions, provider health")
async def catalog():
    langs = []
    for code in supported_language_codes():
        l = LANGUAGES[code]
        route = route_models(code, None)
        langs.append({
            "code": code, "name": l.name, "native": l.native,
            "default_model": route[0] if route else None,
            "models": [m.key for m in models_for_language(code)],
            "emotions": emotions_for_language(code),
        })
    return APIResponse(data={
        "languages": langs,
        "emotions": [{"key": e.key, "label": e.label, "description": e.description} for e in EMOTIONS.values()],
        "models": [{
            "key": m.key, "name": m.name, "family": m.family, "languages": list(m.languages),
            "emotions": list(m.emotions), "emotion_mechanism": m.emotion_mechanism,
            "needs_transcript": m.needs_transcript, "strengths": m.strengths, "license": m.license_note,
        } for m in MODELS.values()],
        "providers": cloud_manager.status(),
        "post_processing": {"speed": [0.7, 1.4], "pitch_semitones": [-4, 4],
                            "note": "Speed and pitch are applied after generation (WSOLA DSP); no hosted cloning model exposes them natively."},
        "limits": {"max_text_chars": settings.CLOUD_MAX_TEXT_CHARS, "daily_char_limit": settings.CLOUD_DAILY_CHAR_LIMIT},
        "fal_configured": bool(settings.FAL_KEY),
        "hf_token_configured": bool(settings.HF_TOKEN),
    })


@router.get("/providers", summary="Live provider health (monitoring)")
async def providers():
    return APIResponse(data=cloud_manager.status())


# ----------------------------------------------------------------- voices
@router.get("/voices", summary="List cloned voices")
async def list_voices(user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    voices = await cloud_voice_service.list_voices(db, user.id)
    return APIResponse(data=[cloud_voice_service.voice_summary(v) for v in voices])


@router.post("/voices", status_code=status.HTTP_201_CREATED, summary="Create a cloned voice from a reference recording")
@limiter.limit("20/hour")
async def create_voice(
    request: Request,
    file: UploadFile = File(..., description="Reference recording (WAV/FLAC/OGG/MP3), 5–60 s of clean speech"),
    name: str = Form(...),
    consent_given: bool = Form(..., description="Speaker is the user or has granted permission"),
    description: Optional[str] = Form(None),
    transcript: Optional[str] = Form(None, description="Exact words spoken (optional; auto-transcribed otherwise)"),
    reference_language: str = Form("en"),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    data = await file.read()
    if not data:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Uploaded file is empty.")
    profile = await cloud_voice_service.create_voice(
        db, user, data, file.filename or "upload.wav", name, description, consent_given, transcript, reference_language,
    )
    await db.commit()
    return APIResponse(message="Voice created", data=cloud_voice_service.voice_summary(profile))


class TranscriptUpdate(BaseModel):
    transcript: str = Field(..., max_length=2000)


@router.put("/voices/{voice_id}/transcript", summary="Set the exact transcript of the reference clip")
async def set_transcript(voice_id: str, body: TranscriptUpdate,
                         user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    return APIResponse(data=await cloud_voice_service.update_transcript(db, voice_id, user.id, body.transcript))


@router.post("/voices/{voice_id}/transcribe", summary="Auto-transcribe the reference clip with cloud Whisper")
async def transcribe_voice(voice_id: str, user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    profile = await cloud_voice_service.get_voice(db, voice_id, user.id)
    ref = await cloud_voice_service.ensure_reference(profile)
    ref.transcript = None
    assets = cloud_voice_service.load_assets(voice_id)
    assets.pop("transcript_error_at", None)
    cloud_voice_service.save_assets(voice_id, assets)
    text = await cloud_voice_service.ensure_transcript(profile, ref)
    if not text:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                            cloud_voice_service.load_assets(voice_id).get("transcript_error") or "Transcription unavailable")
    return APIResponse(data=cloud_voice_service.voice_summary(profile))


@router.delete("/voices/{voice_id}", summary="Delete a voice and wipe its audio")
async def delete_voice(voice_id: str, user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    await cloud_voice_service.delete_voice(db, voice_id, user.id)
    return APIResponse(message="Voice deleted and audio wiped")


@router.get("/voices/{voice_id}/reference", summary="Stream the prepared reference clip")
async def voice_reference(voice_id: str, user: Optional[User] = Depends(media_user), db: AsyncSession = Depends(get_db)):
    user = _require_user(user)
    profile = await cloud_voice_service.get_voice(db, voice_id, user.id)
    ref = await cloud_voice_service.ensure_reference(profile)
    return FileResponse(ref.audio_path, media_type="audio/wav", filename=f"{profile.name}_reference.wav")


# ----------------------------------------------------------------- generation
class GenerateRequest(BaseModel):
    voice_id: str
    text: str = Field(..., min_length=1)
    language: str = "en"
    emotion: Optional[str] = None
    intensity: float = Field(0.6, ge=0.0, le=1.0)
    speed: float = Field(1.0, ge=0.7, le=1.4)
    pitch: float = Field(0.0, ge=-4.0, le=4.0)
    seed: int = Field(0, ge=0, le=2**31 - 1)
    model: Optional[str] = Field(None, description="Force a model key; default = automatic routing by language/emotion")


@router.post("/generate", status_code=status.HTTP_202_ACCEPTED, summary="Start an async cloned-voice generation job")
@limiter.limit("30/minute")
async def generate(request: Request, body: GenerateRequest,
                   user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    job = await cloud_voice_service.start_generation(
        db, user, body.voice_id, body.text, body.language, body.emotion, body.intensity,
        body.speed, body.pitch, body.seed, body.model,
    )
    return APIResponse(message="Generation started", data=job.to_dict())


@router.get("/jobs/{job_id}", summary="Job status, progress and playable chunk URLs")
async def job_status(job_id: str, user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    job = cloud_voice_service.get_job(job_id, user.id)
    if job:
        return APIResponse(data=job.to_dict())
    for row in await cloud_voice_service.history(db, user.id, limit=200):
        if row["id"] == job_id:
            return APIResponse(data={**row, "progress": 100.0 if row["status"] == "COMPLETED" else 0.0,
                                     "stage": row["status"].title(), "chunks": []})
    raise HTTPException(status.HTTP_404_NOT_FOUND, "Job not found")


@router.post("/jobs/{job_id}/cancel", summary="Cancel a running generation (also cancels the remote request)")
async def cancel_job(job_id: str, user: User = Depends(get_current_user)):
    job = cloud_voice_service.cancel_job(job_id, user.id)
    if not job:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Job not found")
    return APIResponse(message="Cancellation requested", data=job.to_dict())


@router.get("/jobs/{job_id}/chunks/{index}", summary="Stream one finished chunk (progressive playback)")
async def job_chunk(job_id: str, index: int, user: Optional[User] = Depends(media_user)):
    user = _require_user(user)
    job = cloud_voice_service.get_job(job_id, user.id)
    if not job or index < 0 or index >= len(job.chunks) or job.chunks[index].status != "done":
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Chunk not ready")
    path = cloud_voice_service.jobs_dir(job_id) / f"chunk_{index:03d}.wav"
    return FileResponse(path, media_type="audio/wav")


@router.get("/jobs/{job_id}/audio", summary="Stream or download the final audio")
async def job_audio(job_id: str, download: bool = False,
                    user: Optional[User] = Depends(media_user), db: AsyncSession = Depends(get_db)):
    user = _require_user(user)
    path = await cloud_voice_service.output_path_for(db, job_id, user.id)
    if not path or not Path(path).exists():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Audio not available")
    return FileResponse(path, media_type="audio/wav",
                        filename=f"echovoice_{job_id[:8]}.wav" if download else None)


@router.delete("/history/{job_id}", summary="Delete a generation from history")
async def delete_history(job_id: str, user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    await cloud_voice_service.delete_generation(db, job_id, user.id)
    return APIResponse(message="Deleted")


@router.get("/history", summary="Generation history")
async def history(limit: int = Query(50, ge=1, le=200),
                  user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    return APIResponse(data=await cloud_voice_service.history(db, user.id, limit))


@router.get("/usage", summary="Today's usage, limits, estimated cost and latency metrics")
async def usage(user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    data = await cloud_voice_service.usage_today(db, user.id)
    data.update(await cloud_voice_service.metrics(db, user.id))
    return APIResponse(data=data)
