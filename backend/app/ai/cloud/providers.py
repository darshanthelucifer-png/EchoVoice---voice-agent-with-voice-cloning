"""
Cloud Voice Engine — Hosted Providers (backend/app/ai/cloud/providers.py)
-------------------------------------------------------------------------
Concrete remote-inference adapters. Model weights never leave the provider's GPUs;
this process only uploads a short reference clip + text and downloads the audio.

Hosts
- `hf_space`: official model Spaces on Hugging Face ZeroGPU (A10G/H200), called through
  `gradio_client`. Free, but quota-limited per account/IP and subject to queueing.
  Clients are created once per Space and kept warm (no repeated handshake).
- `fal`: fal.ai serverless GPUs via the queue REST API (submit -> status -> result,
  cancellable). Paid per use, dedicated warm workers, lowest latency.
"""

from __future__ import annotations

import base64
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import httpx
import numpy as np

from app.core.config import settings
from app.core.logging import logger
from app.ai.cloud import audio_utils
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
from app.ai.cloud.catalog import CHATTERBOX_STYLE, COSYVOICE_INSTRUCT, LANGUAGES

_QUOTA_MARKERS = ("zerogpu", "quota", "runs limit", "exceeded your", "rate limit", "429", "insufficient credit", "exhausted")


def _is_quota_error(msg: str) -> bool:
    m = msg.lower()
    return any(k in m for k in _QUOTA_MARKERS)


def _save_remote_audio(src_path: str, out_path: Path) -> float:
    """Normalises any provider output file to 24 kHz mono 16-bit WAV. Returns duration (s)."""
    audio, sr = audio_utils.load_audio(Path(src_path))
    if len(audio) == 0 or not np.isfinite(audio).all():
        raise CloudProviderError("Provider returned empty or invalid audio")
    audio = audio_utils.resample(audio, sr, audio_utils.TARGET_SR)
    audio_utils.write_wav(out_path, audio, audio_utils.TARGET_SR)
    return len(audio) / audio_utils.TARGET_SR


# =============================================================================
# Hugging Face Spaces (gradio) — warm client pool
# =============================================================================

class SpaceClientPool:
    """Keeps one connected gradio Client per Space (avoids ~3 s handshake per request)."""

    def __init__(self) -> None:
        self._clients: Dict[str, Any] = {}
        self._lock = threading.Lock()
        self._download_dir = Path(tempfile.gettempdir()) / "echovoice_gradio"

    def get(self, space_id: str) -> Any:
        with self._lock:
            client = self._clients.get(space_id)
            if client is not None:
                return client
        from gradio_client import Client  # imported lazily: optional dependency

        try:
            client = Client(
                space_id,
                token=settings.HF_TOKEN or None,
                verbose=False,
                download_files=str(self._download_dir),
            )
        except Exception as exc:
            msg = str(exc)
            if "PAUSED" in msg or "invalid state" in msg or "SLEEPING" in msg:
                raise CloudProviderError(f"Space {space_id} is not running: {msg[:200]}") from exc
            raise CloudProviderError(f"Could not connect to Space {space_id}: {msg[:200]}") from exc
        with self._lock:
            self._clients[space_id] = client
        return client

    def drop(self, space_id: str) -> None:
        with self._lock:
            self._clients.pop(space_id, None)

    def warm(self, space_ids: list) -> None:
        for sid in space_ids:
            try:
                self.get(sid)
                logger.info(f"[cloud] warm connection to Space {sid}")
            except Exception as exc:
                logger.warning(f"[cloud] could not pre-connect Space {sid}: {exc}")


space_pool = SpaceClientPool()


class _SpaceProvider(CloudTTSProvider):
    provider_key = "hf_space"
    space_id: str = ""
    api_name: str = ""

    def is_configured(self) -> bool:
        try:
            import gradio_client  # noqa: F401
            return True
        except Exception:
            return False

    def _build_kwargs(self, ref: VoiceReference, params: SynthesisParams) -> Dict[str, Any]:
        raise NotImplementedError

    def _call(self, kwargs: Dict[str, Any], cancel: CancelToken, timeout_s: float) -> Any:
        cancel.raise_if_cancelled()
        client = space_pool.get(self.space_id)
        job = client.submit(api_name=self.api_name, **kwargs)
        cancel.on_cancel(job.cancel)
        try:
            return job.result(timeout=timeout_s)
        except TimeoutError as exc:
            job.cancel()
            raise CloudProviderError(f"{self.space_id} timed out after {timeout_s:.0f}s (queue or cold start)") from exc
        except Exception as exc:
            if cancel.cancelled:
                raise GenerationCancelled("Generation cancelled by user") from exc
            msg = str(exc)
            if _is_quota_error(msg):
                raise ProviderQuotaError(f"{self.space_id}: {msg[:300]}") from exc
            if "Connection" in type(exc).__name__ or "connect" in msg.lower():
                space_pool.drop(self.space_id)
            raise CloudProviderError(f"{self.space_id}: {msg[:300]}") from exc

    def synthesize(self, ref, params, out_path, cancel, timeout_s) -> ProviderResult:
        kwargs = self._build_kwargs(ref, params)
        extra_meta = kwargs.pop("__meta__", {})
        t0 = time.perf_counter()
        result = self._call(kwargs, cancel, timeout_s)
        elapsed = (time.perf_counter() - t0) * 1000
        path = result[0] if isinstance(result, (list, tuple)) else result
        if isinstance(path, dict):
            path = path.get("path") or path.get("value")
        if not path or not Path(str(path)).exists():
            raise CloudProviderError(f"{self.space_id} returned no audio ({str(result)[:200]})")
        duration = _save_remote_audio(str(path), out_path)
        meta = {"space": self.space_id, "audio_seconds": round(duration, 2)}
        if isinstance(result, (list, tuple)) and len(result) > 1 and isinstance(result[1], str):
            meta["space_status"] = result[1][:200]
        meta.update(extra_meta)
        return ProviderResult(out_path, self.provider_key, self.model_key, elapsed, metadata=meta)


def _handle(path: Path) -> Any:
    from gradio_client import handle_file
    return handle_file(str(path))


QWEN_LANG = {
    "en": "English", "zh": "Chinese", "ja": "Japanese", "ko": "Korean", "fr": "French",
    "de": "German", "es": "Spanish", "pt": "Portuguese", "ru": "Russian", "it": "Italian",
}


class QwenSpaceProvider(_SpaceProvider):
    model_key = "qwen3_tts"
    label = "Qwen3-TTS 1.7B · HF Space (ZeroGPU)"
    space_id = "Qwen/Qwen3-TTS"
    api_name = "/generate_voice_clone"
    max_chars = 400

    def _build_kwargs(self, ref, params):
        if params.language not in QWEN_LANG or params.language == "it":  # Space enum lacks Italian
            raise ProviderInputError(f"Qwen3-TTS Space does not support language '{params.language}'")
        use_icl = bool(ref.transcript)
        return dict(
            __meta__={"clone_mode": "icl_transcript" if use_icl else "xvector_only"},
            ref_audio=_handle(ref.audio_path),
            ref_text=ref.transcript or "",
            target_text=params.text,
            language=QWEN_LANG[params.language],
            use_xvector_only=not use_icl,
            model_size="1.7B",
        )


class ChatterboxSpaceProvider(_SpaceProvider):
    model_key = "chatterbox_ml"
    label = "Chatterbox Multilingual · HF Space (ZeroGPU)"
    space_id = "ResembleAI/Chatterbox-Multilingual-TTS"
    api_name = "/generate_tts_audio"
    max_chars = 280

    def _build_kwargs(self, ref, params):
        exag, cfg, temp = chatterbox_controls(params, ref)
        return dict(
            __meta__={"exaggeration": exag, "cfg_weight": cfg, "temperature": temp},
            text_input=params.text,
            language_id=params.language,
            audio_prompt_path_input=_handle(ref.audio_path),
            exaggeration_input=exag,
            temperature_input=temp,
            seed_num_input=float(params.seed or 0),
            cfgw_input=cfg,
        )


def chatterbox_controls(params: SynthesisParams, ref: VoiceReference):
    """Maps an emotion preset + intensity onto Chatterbox's native controls."""
    neutral = CHATTERBOX_STYLE["neutral"]
    target = CHATTERBOX_STYLE.get(params.emotion or "neutral", neutral)
    k = float(np.clip(params.intensity, 0.0, 1.0)) if params.emotion not in (None, "neutral") else 0.0
    exag, cfg, temp = (n + (t - n) * k for n, t in zip(neutral, target))
    if ref.language and ref.language != params.language:
        cfg = 0.0  # vendor guidance: cfg 0 reduces accent carry-over across languages
    return round(float(np.clip(exag, 0.25, 2.0)), 3), round(float(np.clip(cfg, 0.0, 1.0)), 3), round(float(temp), 3)


class CosyVoiceSpaceProvider(_SpaceProvider):
    model_key = "cosyvoice3"
    label = "Fun-CosyVoice3 · HF Space (ZeroGPU)"
    space_id = "FunAudioLLM/Fun-CosyVoice3-0.5B"
    api_name = "/generate_audio"
    max_chars = 300

    def _build_kwargs(self, ref, params):
        instruct = COSYVOICE_INSTRUCT.get(params.emotion or "")
        if instruct:
            mode, prompt_text = "instruct", ""
        elif ref.transcript:
            mode, prompt_text = "zero_shot", ref.transcript
            instruct = next(iter(COSYVOICE_INSTRUCT.values()))  # ignored in zero_shot mode
        else:
            raise ProviderInputError("CosyVoice3 zero-shot needs a reference transcript")
        return dict(
            __meta__={"mode": mode},
            tts_text=params.text,
            mode_value=mode,
            prompt_text=prompt_text,
            prompt_wav_upload=_handle(ref.audio_path),
            prompt_wav_record=None,
            instruct_text=instruct,
            seed=float(params.seed or 0),
            stream="False",
            ui_lang="En",
        )


class IndicF5SpaceProvider(_SpaceProvider):
    model_key = "indicf5"
    label = "IndicF5 · HF Space (ZeroGPU)"
    space_id = "ai4bharat/IndicF5"
    api_name = "/synthesize_speech"
    max_chars = 250
    requires_transcript = True

    def _build_kwargs(self, ref, params):
        if not ref.transcript:
            raise ProviderInputError("IndicF5 needs the transcript of your reference recording")
        return dict(
            __meta__={}, text=params.text, ref_audio=_handle(ref.audio_path), ref_text=ref.transcript,
        )


# -----------------------------------------------------------------------------
# Free keyless community mirrors (non-ZeroGPU hardware → no per-visitor GPU quota).
# Same Gradio API as the official Spaces; slower (CPU / shared T4) and run by third
# parties, so reference audio is sent to them. Verified with real inference 2026-12.
# -----------------------------------------------------------------------------

class QwenFreeSpaceProvider(QwenSpaceProvider):
    provider_key = "hf_space_free"
    label = "Qwen3-TTS 1.7B · free community Space (T4, no key)"
    space_id = "Wordercom/Qwen3-TTS"
    timeout_s = 300.0


class ChatterboxFreeSpaceProvider(ChatterboxSpaceProvider):
    provider_key = "hf_space_free"
    label = "Chatterbox Multilingual · free community Space (CPU, slow, no key)"
    space_id = "TGPro1/Chatterbox-Multilingual-TTS"
    max_chars = 200
    timeout_s = 420.0  # CPU: measured ~12 s of compute per second of audio


XTTS_LANG = {"en": "en", "es": "es", "fr": "fr", "de": "de", "it": "it", "pt": "pt", "pl": "pl",
             "tr": "tr", "ru": "ru", "nl": "nl", "ar": "ar", "zh": "zh-cn", "ja": "ja", "ko": "ko"}


class XTTSFreeSpaceProvider(_SpaceProvider):
    model_key = "xtts_v2"
    provider_key = "hf_space_free"
    label = "XTTS-v2 · free community Space (CPU, slow, no key)"
    space_id = "quinoad/Voice-Clone-Multilingual"
    api_name = "/predict"
    max_chars = 200
    timeout_s = 420.0

    def _build_kwargs(self, ref, params):
        if params.language not in XTTS_LANG:
            raise ProviderInputError(f"XTTS-v2 does not support language '{params.language}'")
        return dict(__meta__={}, text=params.text, speaker_wav=_handle(ref.audio_path),
                    language=XTTS_LANG[params.language])


# =============================================================================
# fal.ai queue API
# =============================================================================

class FalClient:
    QUEUE = "https://queue.fal.run"

    def __init__(self) -> None:
        self._http = httpx.Client(timeout=httpx.Timeout(60.0, connect=10.0))

    @property
    def headers(self) -> Dict[str, str]:
        return {"Authorization": f"Key {settings.FAL_KEY}", "Content-Type": "application/json"}

    def upload_bytes(self, data: bytes, content_type: str, file_name: str) -> str:
        """Uploads to fal CDN storage; falls back to a data URI (accepted by fal file inputs)."""
        try:
            r = self._http.post(
                "https://rest.alpha.fal.ai/storage/upload/initiate?storage_type=fal-cdn-v3",
                headers=self.headers,
                json={"content_type": content_type, "file_name": file_name},
            )
            r.raise_for_status()
            info = r.json()
            put = self._http.put(info["upload_url"], content=data, headers={"Content-Type": content_type})
            put.raise_for_status()
            return info["file_url"]
        except Exception as exc:
            logger.info(f"[cloud] fal storage upload unavailable ({exc}); using data URI")
            return f"data:{content_type};base64,{base64.b64encode(data).decode()}"

    def run(self, endpoint: str, payload: Dict[str, Any], cancel: CancelToken, timeout_s: float) -> Dict[str, Any]:
        if not settings.FAL_KEY:
            raise ProviderNotConfiguredError("FAL_KEY is not set")
        cancel.raise_if_cancelled()
        r = self._http.post(f"{self.QUEUE}/{endpoint}", headers=self.headers, json=payload)
        self._raise_for(r, endpoint)
        sub = r.json()
        status_url, response_url = sub["status_url"], sub["response_url"]
        cancel_url = sub.get("cancel_url")

        def _cancel_remote() -> None:
            if cancel_url:
                try:
                    httpx.put(cancel_url, headers=self.headers, timeout=10)
                except Exception:
                    pass

        cancel.on_cancel(_cancel_remote)
        deadline = time.monotonic() + timeout_s
        delay = 0.15
        while True:
            if cancel.cancelled:
                raise GenerationCancelled("Generation cancelled by user")
            if time.monotonic() > deadline:
                _cancel_remote()
                raise CloudProviderError(f"fal {endpoint} timed out after {timeout_s:.0f}s")
            s = self._http.get(status_url, headers=self.headers)
            self._raise_for(s, endpoint)
            st = s.json()
            if st.get("status") == "COMPLETED":
                if st.get("error"):
                    raise CloudProviderError(f"fal {endpoint}: {st.get('error')}")
                break
            time.sleep(delay)
            delay = min(delay * 1.5, 1.0)
        res = self._http.get(response_url, headers=self.headers)
        self._raise_for(res, endpoint)
        return res.json()

    def download(self, url: str, dest: Path) -> None:
        with self._http.stream("GET", url, timeout=120) as r:
            r.raise_for_status()
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)

    @staticmethod
    def _raise_for(r: httpx.Response, endpoint: str) -> None:
        if r.status_code < 400:
            return
        body = r.text[:300]
        if r.status_code in (401, 403):
            raise ProviderNotConfiguredError(f"fal rejected the API key ({r.status_code}): {body}")
        if r.status_code in (402, 429) or _is_quota_error(body):
            raise ProviderQuotaError(f"fal {endpoint} ({r.status_code}): {body}")
        if r.status_code == 422:
            raise ProviderInputError(f"fal {endpoint} rejected input: {body}")
        raise CloudProviderError(f"fal {endpoint} HTTP {r.status_code}: {body}")


fal_client = FalClient()


class _FalProvider(CloudTTSProvider):
    provider_key = "fal"

    def is_configured(self) -> bool:
        return bool(settings.FAL_KEY)

    def _ref_url(self, ref: VoiceReference) -> str:
        key = f"fal_ref_url:{ref.audio_sha256}"
        url = ref.provider_cache.get(key)
        if url and not url.startswith("data:"):
            return url
        url = fal_client.upload_bytes(ref.audio_path.read_bytes(), "audio/wav", f"{ref.voice_id}.wav")
        ref.provider_cache[key] = url
        return url

    def _finish(self, out: Dict[str, Any], out_path: Path, t0: float, chars: int, meta: Dict[str, Any]) -> ProviderResult:
        audio = out.get("audio") or {}
        url = audio.get("url") if isinstance(audio, dict) else None
        if not url:
            raise CloudProviderError(f"fal returned no audio: {str(out)[:200]}")
        tmp = out_path.with_suffix(".download")
        fal_client.download(url, tmp)
        try:
            duration = _save_remote_audio(str(tmp), out_path)
        finally:
            tmp.unlink(missing_ok=True)
        meta["audio_seconds"] = round(duration, 2)
        return ProviderResult(
            out_path, self.provider_key, self.model_key, (time.perf_counter() - t0) * 1000,
            cost_usd=round(chars / 1000 * self.usd_per_1k_chars, 5), metadata=meta,
        )


class QwenFalProvider(_FalProvider):
    model_key = "qwen3_tts"
    label = "Qwen3-TTS 1.7B · fal.ai"
    max_chars = 400
    usd_per_1k_chars = 0.09

    def synthesize(self, ref, params, out_path, cancel, timeout_s):
        if params.language not in QWEN_LANG:
            raise ProviderInputError(f"Qwen3-TTS does not support '{params.language}'")
        t0 = time.perf_counter()
        emb_key = f"fal_qwen_embedding:{ref.audio_sha256}"
        emb_url = ref.provider_cache.get(emb_key)
        meta: Dict[str, Any] = {"speaker_embedding_cached": bool(emb_url)}
        if not emb_url:
            body: Dict[str, Any] = {"audio_url": self._ref_url(ref)}
            if ref.transcript:
                body["reference_text"] = ref.transcript
            res = fal_client.run("fal-ai/qwen-3-tts/clone-voice/1.7b", body, cancel, timeout_s)
            emb_url = (res.get("speaker_embedding") or {}).get("url")
            if not emb_url:
                raise CloudProviderError(f"fal clone-voice returned no embedding: {str(res)[:200]}")
            ref.provider_cache[emb_key] = emb_url  # persisted by the service -> reused across generations
        payload: Dict[str, Any] = {
            "text": params.text,
            "language": QWEN_LANG[params.language],
            "speaker_voice_embedding_file_url": emb_url,
            "max_new_tokens": int(min(8192, len(params.text) * 2 + 200)),
        }
        if ref.transcript:
            payload["reference_text"] = ref.transcript
        out = fal_client.run("fal-ai/qwen-3-tts/text-to-speech/1.7b", payload, cancel, timeout_s)
        return self._finish(out, out_path, t0, len(params.text), meta)


class ChatterboxFalProvider(_FalProvider):
    model_key = "chatterbox_ml"
    label = "Chatterbox Multilingual · fal.ai"
    max_chars = 280
    usd_per_1k_chars = 0.025

    def synthesize(self, ref, params, out_path, cancel, timeout_s):
        exag, cfg, temp = chatterbox_controls(params, ref)
        t0 = time.perf_counter()
        payload = {
            "text": params.text,
            "voice": self._ref_url(ref),
            "custom_audio_language": LANGUAGES[params.language].name.lower(),
            "exaggeration": exag,
            "temperature": temp,
            "cfg_scale": cfg,
            "seed": int(params.seed or 0),
        }
        out = fal_client.run("fal-ai/chatterbox/text-to-speech/multilingual", payload, cancel, timeout_s)
        return self._finish(out, out_path, t0, len(params.text),
                            {"exaggeration": exag, "cfg_weight": cfg, "temperature": temp})


# =============================================================================
# Reference transcription (needed by IndicF5, improves Qwen3 similarity)
# =============================================================================

def transcribe_reference(audio_path: Path, cancel: Optional[CancelToken] = None, timeout_s: float = 120) -> str:
    """
    Cloud ASR for the reference clip. Tries HF Inference (if HF_TOKEN) then the official
    Whisper large-v3 Space. Raises CloudProviderError if every route fails.
    """
    cancel = cancel or CancelToken()
    errors = []
    if settings.HF_TOKEN:
        try:
            r = httpx.post(
                "https://router.huggingface.co/hf-inference/models/openai/whisper-large-v3",
                headers={"Authorization": f"Bearer {settings.HF_TOKEN}", "Content-Type": "audio/wav"},
                content=audio_path.read_bytes(), timeout=timeout_s,
            )
            if r.status_code == 200 and r.json().get("text", "").strip():
                return r.json()["text"].strip()
            errors.append(f"hf-inference HTTP {r.status_code}: {r.text[:120]}")
        except Exception as exc:
            errors.append(f"hf-inference: {exc}")
    try:
        client = space_pool.get("hf-audio/whisper-large-v3")
        job = client.submit(_handle(audio_path), "transcribe", api_name="/transcribe")
        cancel.on_cancel(job.cancel)
        text = str(job.result(timeout=timeout_s) or "").strip()
        if text:
            return text
        errors.append("whisper space returned empty text")
    except Exception as exc:
        msg = str(exc)
        if _is_quota_error(msg):
            raise ProviderQuotaError(f"Transcription quota exhausted: {msg[:200]}") from exc
        errors.append(f"whisper space: {msg[:200]}")
    raise CloudProviderError("Reference transcription failed: " + " | ".join(errors))


# Registry of all adapters (model_key -> {provider_key: instance})
ALL_PROVIDERS: Dict[str, Dict[str, CloudTTSProvider]] = {
    "qwen3_tts": {"fal": QwenFalProvider(), "hf_space": QwenSpaceProvider(),
                  "hf_space_free": QwenFreeSpaceProvider()},
    "chatterbox_ml": {"fal": ChatterboxFalProvider(), "hf_space": ChatterboxSpaceProvider(),
                      "hf_space_free": ChatterboxFreeSpaceProvider()},
    "cosyvoice3": {"hf_space": CosyVoiceSpaceProvider()},
    "indicf5": {"hf_space": IndicF5SpaceProvider()},
    "xtts_v2": {"hf_space_free": XTTSFreeSpaceProvider()},
}
