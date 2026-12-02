"""
Cloud Voice Engine — Core Types (backend/app/ai/cloud/base.py)
---------------------------------------------------------------
Provider-agnostic contracts for hosted (remote GPU) voice cloning + TTS.

A *model* (e.g. Qwen3-TTS) can be served by several *providers* (fal.ai, an official
Hugging Face Space, ...). The application only talks to `CloudTTSProvider`, so models
and hosts can be swapped or reordered purely through configuration.
"""

from __future__ import annotations

import abc
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


class CloudProviderError(RuntimeError):
    """Generic provider failure (network, 5xx, malformed output). Retryable."""

    retryable: bool = True


class ProviderQuotaError(CloudProviderError):
    """Free-tier / account quota exhausted. Not retryable on the same provider for a while."""

    retryable = False


class ProviderNotConfiguredError(CloudProviderError):
    """Missing API key or disabled provider."""

    retryable = False


class ProviderInputError(CloudProviderError):
    """The request cannot be served by this provider (bad input, unsupported option)."""

    retryable = False


class GenerationCancelled(RuntimeError):
    """Raised inside workers when the user cancels a generation."""


class CancelToken:
    """Thread-safe cancellation flag shared between the async job and worker threads."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._callbacks: List[Any] = []
        self._lock = threading.Lock()

    def cancel(self) -> None:
        with self._lock:
            self._event.set()
            callbacks, self._callbacks = self._callbacks, []
        for cb in callbacks:
            try:
                cb()
            except Exception:
                pass

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def on_cancel(self, cb: Any) -> None:
        """Registers a callback (e.g. remote job cancel) fired once on cancellation."""
        with self._lock:
            if not self._event.is_set():
                self._callbacks.append(cb)
                return
        cb()

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise GenerationCancelled("Generation cancelled by user")


@dataclass
class VoiceReference:
    """Everything a provider needs to condition on a cloned voice."""

    voice_id: str
    audio_path: Path                    # preprocessed mono 24 kHz WAV (<= ~15 s)
    audio_sha256: str
    transcript: Optional[str] = None    # exact words spoken in `audio_path`, if known
    language: str = "en"                # language spoken in the reference
    provider_cache: Dict[str, Any] = field(default_factory=dict)  # e.g. fal speaker embedding URL


@dataclass
class SynthesisParams:
    text: str
    language: str
    emotion: Optional[str] = None       # catalog emotion key (validated by the registry)
    intensity: float = 0.5              # 0..1, mapped onto native model controls
    seed: int = 0


@dataclass
class ProviderResult:
    audio_path: Path                    # local file downloaded from the provider
    provider: str
    model: str
    remote_latency_ms: float
    queue_ms: Optional[float] = None
    cost_usd: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


class CloudTTSProvider(abc.ABC):
    """One hosted endpoint serving one model."""

    #: catalog model key, e.g. "qwen3_tts"
    model_key: str = ""
    #: provider family key, e.g. "fal" or "hf_space"
    provider_key: str = ""
    #: human label for UI/telemetry
    label: str = ""
    #: maximum characters per request (text is chunked above this)
    max_chars: int = 300
    #: True when the provider needs the reference transcript (cannot work without it)
    requires_transcript: bool = False
    #: price estimate in USD per 1,000 characters (0 for free quota-based hosts)
    timeout_s: Optional[float] = None  # per-host override of CLOUD_REQUEST_TIMEOUT_S
    usd_per_1k_chars: float = 0.0

    @property
    def id(self) -> str:
        return f"{self.model_key}@{self.provider_key}"

    @abc.abstractmethod
    def is_configured(self) -> bool:
        """True if credentials/endpoints exist to attempt a call."""

    @abc.abstractmethod
    def synthesize(
        self,
        ref: VoiceReference,
        params: SynthesisParams,
        out_path: Path,
        cancel: CancelToken,
        timeout_s: float,
    ) -> ProviderResult:
        """Blocking call (run in a worker thread). Writes audio to `out_path`."""
