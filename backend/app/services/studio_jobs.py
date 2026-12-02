"""
Studio job manager (backend/app/services/studio_jobs.py)
--------------------------------------------------------
Lightweight async job runner shared by the Indian-voices TTS and the cloud Song Studio.
Jobs run in-process (the heavy lifting happens on remote GPUs/CPUs), report stage +
progress, expose finished files immediately (progressive playback), can be cancelled
(the remote request is cancelled too) and are persisted as `job.json` so history survives
restarts. Files live in `data/cloud/studio/<job_id>/`.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional

from fastapi import HTTPException, status

from app.core.config import settings
from app.core.logging import logger
from app.ai.cloud.base import CancelToken, GenerationCancelled, ProviderQuotaError

ACTIVE = ("QUEUED", "RUNNING")


@dataclass
class StudioJob:
    id: str
    user_id: str
    kind: str                      # "indic_tts" | "song" | "compose" | "sing" | "cover" | "chant"
    title: str
    params: Dict[str, Any]
    status: str = "QUEUED"         # QUEUED/RUNNING/COMPLETED/FAILED/CANCELLED
    stage: str = "Queued"
    progress: float = 0.0
    files: Dict[str, str] = field(default_factory=dict)   # name -> filename inside job dir
    chunks: List[Dict[str, Any]] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    quota_hit: bool = False
    created_at: float = field(default_factory=time.time)
    first_audio_at: Optional[float] = None
    finished_at: Optional[float] = None
    cancel: CancelToken = field(default_factory=CancelToken, repr=False)
    task: Optional[asyncio.Task] = field(default=None, repr=False)

    @property
    def dir(self) -> Path:
        return studio_jobs.root() / self.id

    def set(self, stage: str, progress: Optional[float] = None) -> None:
        self.stage = stage
        if progress is not None:
            self.progress = max(self.progress, min(99.0, round(progress, 1)))

    def add_file(self, name: str, path: Path) -> None:
        self.files[name] = path.name
        if self.first_audio_at is None:
            self.first_audio_at = time.time()

    def to_dict(self) -> Dict[str, Any]:
        now = time.time()
        return {
            "id": self.id, "kind": self.kind, "title": self.title, "params": self.params,
            "status": self.status, "stage": self.stage, "progress": self.progress,
            "files": {k: f"/api/v1/studio/jobs/{self.id}/files/{k}" for k in self.files},
            "chunks": self.chunks, "meta": self.meta, "error": self.error, "quota_hit": self.quota_hit,
            "created_at": self.created_at,
            "ttfa_ms": round((self.first_audio_at - self.created_at) * 1000) if self.first_audio_at else None,
            "elapsed_ms": round(((self.finished_at or now) - self.created_at) * 1000),
        }

    def persist(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        data = self.to_dict()
        data.update({"user_id": self.user_id, "_files": self.files, "finished_at": self.finished_at,
                     "first_audio_at": self.first_audio_at})
        tmp = self.dir / "job.json.tmp"
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.dir / "job.json")


Runner = Callable[[StudioJob], Awaitable[None]]


class StudioJobManager:
    def __init__(self) -> None:
        self._jobs: Dict[str, StudioJob] = {}
        self._sem: Optional[asyncio.Semaphore] = None

    @staticmethod
    def root() -> Path:
        return settings.CLOUD_DIR / "studio"

    def _semaphore(self) -> asyncio.Semaphore:
        if self._sem is None:
            self._sem = asyncio.Semaphore(max(1, settings.CLOUD_MAX_CONCURRENT_JOBS))
        return self._sem

    def start(self, user_id: str, kind: str, title: str, params: Dict[str, Any], runner: Runner,
              max_active_per_user: int = 3) -> StudioJob:
        active = [j for j in self._jobs.values() if j.user_id == user_id and j.status in ACTIVE]
        if len(active) >= max_active_per_user:
            raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS,
                                f"You already have {len(active)} jobs running. Wait for one to finish or cancel it.")
        job = StudioJob(id=str(uuid.uuid4()), user_id=user_id, kind=kind, title=title[:120], params=params)
        job.dir.mkdir(parents=True, exist_ok=True)
        self._jobs[job.id] = job
        job.persist()
        job.task = asyncio.create_task(self._run(job, runner))
        return job

    async def _run(self, job: StudioJob, runner: Runner) -> None:
        async with self._semaphore():
            if job.cancel.cancelled:
                job.status, job.stage = "CANCELLED", "Cancelled"
            else:
                job.status, job.stage = "RUNNING", "Starting"
                try:
                    await runner(job)
                    job.status, job.stage, job.progress = "COMPLETED", "Done", 100.0
                except (GenerationCancelled, asyncio.CancelledError):
                    job.status, job.stage = "CANCELLED", "Cancelled"
                except Exception as exc:  # surfaced to the UI verbatim (no secrets in provider errors)
                    job.status, job.stage = "FAILED", "Failed"
                    job.error = str(exc)[:600]
                    job.quota_hit = isinstance(exc, ProviderQuotaError) or "quota" in str(exc).lower() \
                        or "runs limit" in str(exc).lower()
                    logger.warning(f"[studio] job {job.id} ({job.kind}) failed: {exc}")
        job.finished_at = time.time()
        job.persist()

    def get(self, job_id: str, user_id: str) -> StudioJob:
        job = self._jobs.get(job_id)
        if job is None:
            job = self._load(job_id)
        if job is None or job.user_id != user_id:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Job not found")
        return job

    def _load(self, job_id: str) -> Optional[StudioJob]:
        if not job_id.replace("-", "").isalnum():
            return None
        p = self.root() / job_id / "job.json"
        if not p.exists():
            return None
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
        status_ = d.get("status", "FAILED")
        job = StudioJob(
            id=d["id"], user_id=d["user_id"], kind=d["kind"], title=d.get("title", ""), params=d.get("params", {}),
            status="FAILED" if status_ in ACTIVE else status_,
            stage=d.get("stage", ""), progress=d.get("progress", 0.0), files=d.get("_files", {}),
            chunks=d.get("chunks", []), meta=d.get("meta", {}),
            error=d.get("error") or ("Interrupted by a server restart" if status_ in ACTIVE else None),
            quota_hit=d.get("quota_hit", False), created_at=d.get("created_at", 0.0),
            first_audio_at=d.get("first_audio_at"), finished_at=d.get("finished_at"),
        )
        self._jobs[job.id] = job
        return job

    def cancel(self, job_id: str, user_id: str) -> StudioJob:
        job = self.get(job_id, user_id)
        if job.status in ACTIVE:
            job.cancel.cancel()
            job.stage = "Cancelling"
        return job

    def file_path(self, job_id: str, user_id: str, name: str) -> Path:
        job = self.get(job_id, user_id)
        fname = job.files.get(name)
        if not fname:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "File not ready")
        path = job.dir / fname
        if not path.exists():
            raise HTTPException(status.HTTP_404_NOT_FOUND, "File missing")
        return path

    def history(self, user_id: str, kinds: Optional[List[str]] = None, limit: int = 50) -> List[Dict[str, Any]]:
        root = self.root()
        if root.exists():
            for d in root.iterdir():
                if d.name not in self._jobs and (d / "job.json").exists():
                    self._load(d.name)
        rows = [j for j in self._jobs.values() if j.user_id == user_id and (not kinds or j.kind in kinds)]
        rows.sort(key=lambda j: j.created_at, reverse=True)
        return [j.to_dict() for j in rows[:limit]]

    def delete(self, job_id: str, user_id: str) -> None:
        job = self.get(job_id, user_id)
        if job.status in ACTIVE:
            job.cancel.cancel()
        self._jobs.pop(job.id, None)
        shutil.rmtree(job.dir, ignore_errors=True)


studio_jobs = StudioJobManager()
