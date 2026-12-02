"""
Generic hosted-Space calls (backend/app/ai/cloud/space_tasks.py)
----------------------------------------------------------------
Shared helper for features that call Hugging Face Spaces outside the cloned-voice TTS
routing (preset Indian voices, Song Studio). Same semantics as `_SpaceProvider._call`:
warm client pool, cancellation forwarded to the remote job, quota errors classified.
"""

from __future__ import annotations

import base64
import os
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.ai.cloud.base import (
    CancelToken,
    CloudProviderError,
    GenerationCancelled,
    ProviderQuotaError,
)
from app.ai.cloud.providers import _is_quota_error, space_pool


def run_space(space_id: str, api_name: str, kwargs: Dict[str, Any], cancel: CancelToken, timeout_s: float) -> Any:
    """Blocking Space call (run in a worker thread)."""
    cancel.raise_if_cancelled()
    client = space_pool.get(space_id)
    job = client.submit(api_name=api_name, **kwargs)
    cancel.on_cancel(job.cancel)
    try:
        return job.result(timeout=timeout_s)
    except TimeoutError as exc:
        job.cancel()
        raise CloudProviderError(f"{space_id} timed out after {timeout_s:.0f}s (queue or cold start)") from exc
    except Exception as exc:
        if cancel.cancelled:
            raise GenerationCancelled("Generation cancelled by user") from exc
        msg = str(exc)
        if _is_quota_error(msg):
            raise ProviderQuotaError(f"{space_id}: {msg[:300]}") from exc
        if "Connection" in type(exc).__name__ or "connect" in msg.lower():
            space_pool.drop(space_id)
        raise CloudProviderError(f"{space_id}: {msg[:300]}") from exc


def output_file(result: Any, index: int = 0) -> Path:
    """Extracts an audio file from a Space result: a path, a {path} dict, or a base64 data URL."""
    item = result
    if isinstance(result, (list, tuple)):
        if not result:
            raise CloudProviderError("Space returned an empty result")
        item = result[index]
    if isinstance(item, dict):
        item = item.get("path") or item.get("value") or item.get("url") or item.get("audio")
    if isinstance(item, str) and item.startswith("data:audio"):
        header, _, b64 = item.partition(",")
        ext = ".mp3" if "mpeg" in header or "mp3" in header else ".wav"
        fd, tmp_name = tempfile.mkstemp(suffix=ext, prefix="echovoice_")
        os.close(fd)
        tmp = Path(tmp_name)
        tmp.write_bytes(base64.b64decode(b64))
        return tmp
    if not item or not Path(str(item)).exists():
        raise CloudProviderError(f"Space returned no audio ({str(result)[:200]})")
    return Path(str(item))


def handle(path: Path) -> Any:
    from gradio_client import handle_file
    return handle_file(str(path))


# --------------------------------------------------------------------------- health
@dataclass
class EngineHealth:
    ok: int = 0
    fail: int = 0
    last_error: Optional[str] = None
    cooldown_until: float = 0.0
    last_latency_ms: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok, "fail": self.fail, "last_error": self.last_error,
            "cooling_down": self.cooldown_until > time.time(),
            "cooldown_s": max(0, round(self.cooldown_until - time.time())),
            "last_latency_ms": self.last_latency_ms,
        }


class HealthBook:
    """Tiny circuit breaker: quota/outage errors put an engine in cooldown."""

    def __init__(self, quota_cooldown_s: float = 900, error_cooldown_s: float = 120) -> None:
        self._h: Dict[str, EngineHealth] = {}
        self._lock = threading.Lock()
        self.quota_cooldown_s = quota_cooldown_s
        self.error_cooldown_s = error_cooldown_s

    def get(self, key: str) -> EngineHealth:
        with self._lock:
            return self._h.setdefault(key, EngineHealth())

    def usable(self, key: str) -> bool:
        return self.get(key).cooldown_until <= time.time()

    def success(self, key: str, ms: float) -> None:
        h = self.get(key)
        h.ok += 1
        h.last_latency_ms = round(ms)
        h.cooldown_until = 0.0

    def failure(self, key: str, exc: Exception) -> None:
        h = self.get(key)
        h.fail += 1
        h.last_error = str(exc)[:300]
        if isinstance(exc, ProviderQuotaError):
            h.cooldown_until = time.time() + self.quota_cooldown_s
        elif "not running" in str(exc) or "Could not connect" in str(exc):
            h.cooldown_until = time.time() + self.error_cooldown_s

    def snapshot(self, keys: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        return {k: self.get(k).to_dict() for k in keys}


def first_success(attempts: List[Tuple[str, Any]], book: HealthBook, cancel: CancelToken,
                  errors: List[Dict[str, Any]]) -> Tuple[str, Any]:
    """Runs callables in order until one succeeds; skips engines in cooldown (unless all are)."""
    live = [a for a in attempts if book.usable(a[0])] or attempts
    last: Optional[Exception] = None
    for key, fn in live:
        cancel.raise_if_cancelled()
        t0 = time.perf_counter()
        try:
            out = fn()
            book.success(key, (time.perf_counter() - t0) * 1000)
            return key, out
        except GenerationCancelled:
            raise
        except Exception as exc:
            book.failure(key, exc)
            errors.append({"engine": key, "error": str(exc)[:300], "quota": isinstance(exc, ProviderQuotaError)})
            last = exc
    if last is None:
        raise CloudProviderError("No engine available")
    raise last
