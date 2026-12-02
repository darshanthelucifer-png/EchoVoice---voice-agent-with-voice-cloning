"""
Studio API (backend/app/api/routes/studio.py)
---------------------------------------------
Ready-made Indian voices (`/studio/indic/*`) and the cloud Song Studio (`/studio/song/*`).
All inference is remote (Hugging Face Spaces); this API never loads a model. Jobs are async:
POST returns a job, GET /studio/jobs/{id} reports progress and file URLs.
"""

import os
import tempfile
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user, get_current_user_flexible, get_db, oauth2_scheme_optional
from app.core.config import settings
from app.core.rate_limit import limiter
from app.models.user import User
from app.schemas.common import APIResponse
from app.ai.cloud import indic_voices, song_engines as se
from app.services import studio_service as svc
from app.services.cloud_voice_service import cloud_voice_service
from app.services.studio_jobs import studio_jobs

router = APIRouter(prefix="/studio", tags=["Indian Voices & Cloud Song Studio"])

MAX_SONG_UPLOAD = 40 * 1024 * 1024
SONG_EXTS = {".mp3", ".wav", ".flac", ".ogg", ".m4a"}


async def media_user(
    token: Optional[str] = Query(None),
    token_header: Optional[str] = Depends(oauth2_scheme_optional),
    db: AsyncSession = Depends(get_db),
) -> Optional[User]:
    return await get_current_user_flexible(db=db, token_header=token_header, token_query=token)


async def _voice_reference(db: AsyncSession, voice_id: str, user: User):
    profile = await cloud_voice_service.get_voice(db, voice_id, user.id)
    if not profile.consent_given:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "This voice has no recorded consent and cannot be used.")
    ref = await cloud_voice_service.ensure_reference(profile)
    return profile, ref


# =============================================================================
# Indian voices
# =============================================================================

@router.get("/indic/catalog", summary="Ready-made Indian voices (20 languages incl. Sanskrit) and engine health")
async def indic_catalog():
    data = indic_voices.catalog()
    data["hf_token_configured"] = bool(settings.HF_TOKEN)
    return APIResponse(data=data)


class IndicRequest(BaseModel):
    voice_id: str
    text: str = Field(..., min_length=1, max_length=5000)
    speed: float = Field(1.0, ge=0.5, le=2.0)
    pitch: float = Field(0.0, ge=-6.0, le=6.0)
    expressive: float = Field(0.5, ge=0.0, le=1.0)


@router.post("/indic/generate", status_code=status.HTTP_202_ACCEPTED, summary="Speak text with a ready-made Indian voice")
@limiter.limit("30/minute")
async def indic_generate(request: Request, body: IndicRequest, user: User = Depends(get_current_user)):
    voice = indic_voices.VOICES_BY_ID.get(body.voice_id)
    if not voice:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown voice")
    job = svc.start_indic_tts(user.id, voice, body.text.strip(), body.speed, body.pitch, body.expressive)
    return APIResponse(message="Generation started", data=job.to_dict())


# =============================================================================
# Song Studio
# =============================================================================

@router.get("/song/catalog", summary="Song styles, languages, chant meters and engine health")
async def song_catalog():
    return APIResponse(data={
        "styles": [{"key": k, **v} for k, v in se.STYLE_PRESETS.items()],
        "languages": [{"code": c, "name": n[0]} for c, n in se.SONG_LANGUAGES.items()],
        "chant_meters": se.CHANT_METERS,
        "engines": se.status(),
        "hf_token_configured": bool(settings.HF_TOKEN),
    })


class SongRequest(BaseModel):
    style: str = "bollywood_romantic"
    custom_tags: str = Field("", max_length=300)
    lyrics: str = Field("", max_length=4000)
    language: str = "hi"
    duration: float = Field(60, ge=10, le=240)
    seed: int = Field(0, ge=0, le=2**31 - 1)
    instrumental: bool = False
    allow_cpu: bool = False


@router.post("/song/create", status_code=status.HTTP_202_ACCEPTED, summary="Generate a full song from lyrics + style")
@limiter.limit("10/minute")
async def song_create(request: Request, body: SongRequest, user: User = Depends(get_current_user)):
    if not body.instrumental and not body.lyrics.strip():
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Write some lyrics, or choose Instrumental.")
    job = svc.start_song(user.id, body.style, body.custom_tags, body.lyrics, body.language, body.duration,
                         body.seed, body.instrumental, body.allow_cpu)
    return APIResponse(message="Song generation started", data=job.to_dict())


class ComposeRequest(BaseModel):
    description: str = Field(..., min_length=3, max_length=500)
    duration: float = Field(60, ge=10, le=240)
    seed: int = Field(0, ge=0, le=2**31 - 1)


@router.post("/song/compose", status_code=status.HTTP_202_ACCEPTED, summary="AI songwriter: idea -> lyrics + song")
@limiter.limit("10/minute")
async def song_compose(request: Request, body: ComposeRequest, user: User = Depends(get_current_user)):
    job = svc.start_compose(user.id, body.description.strip(), body.duration, body.seed)
    return APIResponse(message="Songwriting started", data=job.to_dict())


class SingRequest(BaseModel):
    voice_id: str
    lyrics: str = Field(..., min_length=1, max_length=1500)
    language: str = "hi"
    instruct: str = Field("", max_length=200)
    speed: float = Field(1.0, ge=0.6, le=1.5)
    backing_style: Optional[str] = None
    duration: float = Field(45, ge=10, le=240)
    vocal_db: float = Field(0.0, ge=-12, le=12)
    backing_db: float = Field(-4.0, ge=-24, le=6)


@router.post("/song/sing", status_code=status.HTTP_202_ACCEPTED, summary="Sing lyrics in your cloned voice, any language")
@limiter.limit("10/minute")
async def song_sing(request: Request, body: SingRequest, user: User = Depends(get_current_user),
                    db: AsyncSession = Depends(get_db)):
    if body.backing_style and body.backing_style not in se.STYLE_PRESETS:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Unknown backing style")
    profile, ref = await _voice_reference(db, body.voice_id, user)
    job = svc.start_sing(user.id, ref.audio_path, ref.transcript, profile.name, body.lyrics, body.language,
                         body.instruct, body.speed, body.backing_style, body.duration, body.vocal_db, body.backing_db)
    return APIResponse(message="Singing started", data=job.to_dict())


@router.post("/song/cover", status_code=status.HTTP_202_ACCEPTED,
             summary="Re-sing a song (upload, or a song made here) in your cloned voice")
@limiter.limit("6/minute")
async def song_cover(
    request: Request,
    voice_id: str = Form(...),
    rights_confirmed: bool = Form(False),
    semitones: float = Form(0.0),
    high_quality: bool = Form(False),
    vocal_db: float = Form(0.0),
    backing_db: float = Form(-2.0),
    source_job_id: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    if not -12 <= semitones <= 12:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Key shift must be between -12 and +12 semitones")
    profile, ref = await _voice_reference(db, voice_id, user)
    if source_job_id:
        src_job = studio_jobs.get(source_job_id, user.id)
        if "song" not in src_job.files:
            raise HTTPException(status.HTTP_409_CONFLICT, "That job has no finished song yet")
        song_path, label = src_job.dir / src_job.files["song"], src_job.title
    else:
        if not rights_confirmed:
            raise HTTPException(status.HTTP_403_FORBIDDEN,
                                "Confirm that you own this song or have permission to make a cover of it.")
        if file is None:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Upload a song file")
        ext = Path(file.filename or "").suffix.lower()
        if ext not in SONG_EXTS:
            raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Upload MP3, WAV, FLAC, OGG or M4A")
        data = await file.read()
        if len(data) > MAX_SONG_UPLOAD:
            raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "Song file is larger than 40 MB")
        fd, tmp_name = tempfile.mkstemp(suffix=ext, prefix="echovoice_song_")
        os.close(fd)
        tmp = Path(tmp_name)
        tmp.write_bytes(data)
        song_path, label = tmp, Path(file.filename or "song").stem
    job = svc.start_cover(user.id, song_path, label, ref.audio_path, profile.name, semitones, high_quality,
                          vocal_db, backing_db)
    return APIResponse(message="Cover started", data=job.to_dict())


class ChantRequest(BaseModel):
    text: str = Field(..., min_length=2, max_length=1500)
    meter: str = "__auto__"
    seed: int = Field(60, ge=0, le=100000)


@router.post("/song/chant", status_code=status.HTTP_202_ACCEPTED, summary="Meter-aware Sanskrit śloka chanting")
@limiter.limit("10/minute")
async def song_chant(request: Request, body: ChantRequest, user: User = Depends(get_current_user)):
    job = svc.start_chant(user.id, body.text.strip(), body.meter, body.seed)
    return APIResponse(message="Chant started", data=job.to_dict())


class RemixRequest(BaseModel):
    job_id: str
    vocal_db: float = Field(0.0, ge=-24, le=12)
    backing_db: float = Field(-3.0, ge=-24, le=12)
    semitones: float = Field(0.0, ge=-12, le=12)


@router.post("/song/remix", status_code=status.HTTP_202_ACCEPTED, summary="Re-balance vocals/music and change key")
async def song_remix(body: RemixRequest, user: User = Depends(get_current_user)):
    src = studio_jobs.get(body.job_id, user.id)
    if not {"vocals", "instrumental"} <= set(src.files):
        raise HTTPException(status.HTTP_409_CONFLICT, "Only songs with separate vocals and music can be remixed")
    job = svc.start_remix(user.id, src, body.vocal_db, body.backing_db, body.semitones)
    return APIResponse(message="Remix started", data=job.to_dict())


# =============================================================================
# Jobs
# =============================================================================

@router.get("/jobs/{job_id}", summary="Job status, progress and file URLs")
async def job_status(job_id: str, user: User = Depends(get_current_user)):
    return APIResponse(data=studio_jobs.get(job_id, user.id).to_dict())


@router.post("/jobs/{job_id}/cancel", summary="Cancel a running job (also cancels the remote request)")
async def job_cancel(job_id: str, user: User = Depends(get_current_user)):
    return APIResponse(message="Cancellation requested", data=studio_jobs.cancel(job_id, user.id).to_dict())


@router.get("/jobs/{job_id}/files/{name}", summary="Stream or download a job file")
async def job_file(job_id: str, name: str, download: bool = False, user: Optional[User] = Depends(media_user)):
    if not user:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Authentication required")
    path = studio_jobs.file_path(job_id, user.id, name)
    return FileResponse(path, media_type="audio/wav",
                        filename=f"echovoice_{name}_{job_id[:8]}.wav" if download else None)


@router.get("/history", summary="Recent studio jobs")
async def history(kind: Optional[List[str]] = Query(None), limit: int = Query(50, ge=1, le=200),
                  user: User = Depends(get_current_user)):
    return APIResponse(data=studio_jobs.history(user.id, kind, limit))


@router.delete("/jobs/{job_id}", summary="Delete a job and its audio")
async def delete_job(job_id: str, user: User = Depends(get_current_user)):
    studio_jobs.delete(job_id, user.id)
    return APIResponse(message="Deleted")
