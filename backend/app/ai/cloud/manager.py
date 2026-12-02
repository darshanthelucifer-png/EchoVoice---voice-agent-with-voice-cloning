"""
Cloud Voice Engine — Provider Manager (backend/app/ai/cloud/manager.py)
-----------------------------------------------------------------------
Chooses model + host for each request and makes generation resilient:

1. Route: (language, emotion) -> ordered models (catalog.route_models)
2. Hosts per model, ordered by `CLOUD_PROVIDER_ORDER` (e.g. fal first, then HF Space)
3. Retries transient errors, then falls back to the next host/model
4. Circuit breaker: quota/outage errors pause a host for `CLOUD_PROVIDER_COOLDOWN_S`
5. Health stats (success rate, EWMA latency, last error) exposed to the UI/monitoring
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.core.config import settings
from app.core.logging import logger
from app.ai.cloud.base import (
    CancelToken,
    CloudProviderError,
    CloudTTSProvider,
    GenerationCancelled,
    ProviderInputError,
    ProviderNotConfiguredError,
    ProviderQuotaError,
    ProviderResult,
    SynthesisParams,
    VoiceReference,
)
from app.ai.cloud.catalog import MODELS, route_models
from app.ai.cloud.providers import ALL_PROVIDERS


@dataclass
class ProviderHealth:
    successes: int = 0
    failures: int = 0
    ewma_latency_ms: Optional[float] = None
    last_success_at: Optional[float] = None
    last_error: Optional[str] = None
    last_error_at: Optional[float] = None
    cooldown_until: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        now = time.time()
        return {
            "successes": self.successes,
            "failures": self.failures,
            "avg_latency_ms": round(self.ewma_latency_ms) if self.ewma_latency_ms else None,
            "last_success_at": self.last_success_at,
            "last_error": self.last_error,
            "last_error_at": self.last_error_at,
            "cooling_down": self.cooldown_until > now,
            "cooldown_remaining_s": max(0, round(self.cooldown_until - now)),
            "verified": self.successes > 0,
        }


@dataclass
class Attempt:
    provider_id: str
    ok: bool
    ms: float
    error: Optional[str] = None


@dataclass
class ChunkOutcome:
    result: ProviderResult
    attempts: List[Attempt] = field(default_factory=list)
    emotion_applied: bool = True


class NoProviderAvailable(CloudProviderError):
    retryable = False


class CloudProviderManager:
    def __init__(self) -> None:
        self._health: Dict[str, ProviderHealth] = {}
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- health
    def health(self, provider_id: str) -> ProviderHealth:
        with self._lock:
            return self._health.setdefault(provider_id, ProviderHealth())

    def _record_success(self, pid: str, ms: float) -> None:
        h = self.health(pid)
        with self._lock:
            h.successes += 1
            h.last_success_at = time.time()
            h.ewma_latency_ms = ms if h.ewma_latency_ms is None else 0.7 * h.ewma_latency_ms + 0.3 * ms
            h.cooldown_until = 0.0

    def _record_failure(self, pid: str, err: str, cooldown: bool) -> None:
        h = self.health(pid)
        with self._lock:
            h.failures += 1
            h.last_error = err[:300]
            h.last_error_at = time.time()
            if cooldown:
                h.cooldown_until = time.time() + settings.CLOUD_PROVIDER_COOLDOWN_S

    # --------------------------------------------------------------- routing
    def provider_order(self) -> List[str]:
        order = [p.strip() for p in settings.CLOUD_PROVIDER_ORDER.split(",") if p.strip()]
        for p in ("fal", "hf_space", "hf_space_free"):
            if p not in order:
                order.append(p)
        return order

    def providers_for_model(self, model_key: str) -> List[CloudTTSProvider]:
        hosts = ALL_PROVIDERS.get(model_key, {})
        return [hosts[k] for k in self.provider_order() if k in hosts]

    def plan(self, language: str, emotion: Optional[str], model_override: Optional[str] = None) -> List[CloudTTSProvider]:
        models = route_models(language, emotion)
        if model_override:
            if model_override not in MODELS or language not in MODELS[model_override].languages:
                raise ProviderInputError(f"Model '{model_override}' does not support language '{language}'")
            models = [model_override] + [m for m in models if m != model_override]
        plan: List[CloudTTSProvider] = []
        for m in models:
            plan.extend(self.providers_for_model(m))
        return plan

    def usable(self, provider: CloudTTSProvider) -> Tuple[bool, str]:
        if not provider.is_configured():
            return False, "not configured"
        h = self.health(provider.id)
        if h.cooldown_until > time.time():
            return False, f"cooling down ({round(h.cooldown_until - time.time())}s) after: {h.last_error}"
        return True, ""

    # ------------------------------------------------------------ generation
    def synthesize_chunk(
        self,
        ref: VoiceReference,
        params: SynthesisParams,
        out_path: Path,
        cancel: CancelToken,
        model_override: Optional[str] = None,
        allowed_providers: Optional[List[str]] = None,
    ) -> ChunkOutcome:
        attempts: List[Attempt] = []
        plan = self.plan(params.language, params.emotion, model_override)
        if allowed_providers:
            plan = [p for p in plan if p.id in allowed_providers]
        if not plan:
            raise NoProviderAvailable(f"No hosted model supports language '{params.language}'")

        for provider in plan:
            ok, why = self.usable(provider)
            if not ok:
                attempts.append(Attempt(provider.id, False, 0, f"skipped: {why}"))
                continue
            if provider.requires_transcript and not ref.transcript:
                attempts.append(Attempt(provider.id, False, 0, "skipped: reference transcript required"))
                continue
            spec = MODELS[provider.model_key]
            p = params
            emotion_applied = True
            if params.emotion and params.emotion != "neutral" and params.emotion not in spec.emotions:
                # Fallback model cannot express this emotion natively: generate neutral and report it.
                p = SynthesisParams(params.text, params.language, None, params.intensity, params.seed)
                emotion_applied = False
            for attempt_no in range(settings.CLOUD_MAX_RETRIES + 1):
                cancel.raise_if_cancelled()
                t0 = time.perf_counter()
                try:
                    timeout = max(provider.timeout_s or 0, settings.CLOUD_REQUEST_TIMEOUT_S)
                    res = provider.synthesize(ref, p, out_path, cancel, timeout)
                    ms = (time.perf_counter() - t0) * 1000
                    self._record_success(provider.id, ms)
                    attempts.append(Attempt(provider.id, True, ms))
                    res.metadata["provider_label"] = provider.label
                    return ChunkOutcome(res, attempts, emotion_applied)
                except GenerationCancelled:
                    raise
                except (ProviderQuotaError, ProviderNotConfiguredError) as exc:
                    ms = (time.perf_counter() - t0) * 1000
                    self._record_failure(provider.id, str(exc), cooldown=True)
                    attempts.append(Attempt(provider.id, False, ms, str(exc)[:300]))
                    logger.warning(f"[cloud] {provider.id} unavailable (quota/auth): {exc}")
                    break
                except ProviderInputError as exc:
                    attempts.append(Attempt(provider.id, False, (time.perf_counter() - t0) * 1000, str(exc)[:300]))
                    break
                except Exception as exc:
                    ms = (time.perf_counter() - t0) * 1000
                    last = attempt_no >= settings.CLOUD_MAX_RETRIES
                    self._record_failure(provider.id, str(exc), cooldown=False)
                    attempts.append(Attempt(provider.id, False, ms, f"error: {type(exc).__name__}: {str(exc)[:270]}"))
                    logger.warning(f"[cloud] {provider.id} attempt {attempt_no + 1} failed: {exc}")
                    if last:
                        break
                    time.sleep(min(2.0, 0.5 * (attempt_no + 1)))
        summary = "; ".join(f"{a.provider_id}: {a.error}" for a in attempts if not a.ok)
        failed = [a for a in attempts if not a.ok]
        hard_errors = [a for a in failed if (a.error or "").startswith("error:")]
        quota_hit = any("quota" in (a.error or "").lower() or "cooling down" in (a.error or "") for a in failed)
        if failed and quota_hit and not hard_errors:
            hint = ("Hosted GPU quota is exhausted and no paid provider is configured. "
                    "Add a free HF_TOKEN (more ZeroGPU quota) or a FAL_KEY (paid, fastest) to backend/.env, "
                    "or retry later when the free quota refills.")
            if settings.HF_TOKEN:
                hint = ("Your Hugging Face ZeroGPU quota is exhausted. Retry later, upgrade to HF PRO, "
                        "or add a FAL_KEY to backend/.env for paid low-latency inference.")
            err = NoProviderAvailable(f"{hint} Details: {summary}")
        else:
            err = NoProviderAvailable(f"All hosted providers failed for this request. {summary}")
        err.attempts = attempts  # type: ignore[attr-defined]
        raise err

    def status(self) -> List[Dict[str, Any]]:
        out = []
        for model_key, hosts in ALL_PROVIDERS.items():
            for pk in self.provider_order():
                prov = hosts.get(pk)
                if not prov:
                    continue
                ok, why = self.usable(prov)
                out.append({
                    "id": prov.id,
                    "model": model_key,
                    "provider": pk,
                    "label": prov.label,
                    "configured": prov.is_configured(),
                    "available": ok,
                    "reason": why or None,
                    "usd_per_1k_chars": prov.usd_per_1k_chars,
                    "requires_transcript": prov.requires_transcript,
                    "max_chars_per_request": prov.max_chars,
                    "space": getattr(prov, "space_id", None),
                    "free_keyless": pk == "hf_space_free",
                    **self.health(prov.id).to_dict(),
                })
        return out

    def max_chars_for(self, language: str, emotion: Optional[str], model_override: Optional[str]) -> int:
        plan = self.plan(language, emotion, model_override)
        return min((p.max_chars for p in plan), default=250)


cloud_manager = CloudProviderManager()
