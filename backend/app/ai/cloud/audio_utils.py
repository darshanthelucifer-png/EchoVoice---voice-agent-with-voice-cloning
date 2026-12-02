"""
Cloud Voice Engine — Lightweight Audio Processing (backend/app/ai/cloud/audio_utils.py)
--------------------------------------------------------------------------------------
Pure numpy + soundfile (no scipy/torch/librosa), so the cloud path works on hosts where
heavy native stacks are unavailable.

- Decoding/validation of uploaded reference recordings
- Reference preparation: mono, 24 kHz, silence trim, best-window selection, peak normalize
- Band-limited FFT resampling
- WSOLA time-stretch (speed) and resample+stretch pitch shift (post-processing DSP)
- Chunk stitching with short equal-power crossfades
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import soundfile as sf

TARGET_SR = 24_000


class AudioValidationError(ValueError):
    """Raised when a reference recording is unusable for cloning."""


@dataclass
class ReferenceReport:
    original_duration_s: float
    speech_duration_s: float
    used_duration_s: float
    sample_rate: int
    peak_dbfs: float
    rms_dbfs: float
    clipping_ratio: float
    snr_estimate_db: float
    trimmed: bool
    warnings: List[str]

    def to_dict(self) -> dict:
        return asdict(self)


def decode_audio(data: bytes) -> Tuple[np.ndarray, int]:
    """Decodes WAV/FLAC/OGG/MP3 bytes to float32 mono."""
    try:
        audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except Exception as exc:
        raise AudioValidationError(
            "Unsupported or corrupt audio. Upload WAV, FLAC, OGG or MP3 "
            "(browser recordings are converted to WAV automatically)."
        ) from exc
    mono = audio.mean(axis=1).astype(np.float32)
    return mono, int(sr)


def load_audio(path: Path) -> Tuple[np.ndarray, int]:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return audio.mean(axis=1).astype(np.float32), int(sr)


def resample(audio: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Band-limited FFT resampling (adequate for speech; avoids a scipy dependency)."""
    if sr_in == sr_out or len(audio) == 0:
        return audio.astype(np.float32)
    n_out = int(round(len(audio) * sr_out / sr_in))
    # Process in overlapping blocks to bound memory and avoid circular artefacts.
    block = sr_in * 10
    if len(audio) <= block:
        return _fft_resample(audio, n_out)
    out = []
    pad = sr_in // 10
    for start in range(0, len(audio), block):
        seg = audio[max(0, start - pad): start + block + pad]
        seg_out = _fft_resample(seg, int(round(len(seg) * sr_out / sr_in)))
        lead = int(round((start - max(0, start - pad)) * sr_out / sr_in))
        keep = int(round(min(block, len(audio) - start) * sr_out / sr_in))
        out.append(seg_out[lead: lead + keep])
    res = np.concatenate(out)
    return res[:n_out].astype(np.float32)


def _fft_resample(x: np.ndarray, n_out: int) -> np.ndarray:
    n_in = len(x)
    if n_in == 0 or n_out == 0:
        return np.zeros(n_out, dtype=np.float32)
    # reflect-pad to reduce edge discontinuity
    pad = min(n_in - 1, 256)
    xp = np.concatenate([x[pad:0:-1], x, x[-2:-pad - 2:-1]]) if pad > 0 else x
    n_in_p = len(xp)
    n_out_p = int(round(n_in_p * n_out / n_in))
    spec = np.fft.rfft(xp)
    n_bins = n_out_p // 2 + 1
    if n_bins <= len(spec):
        spec = spec[:n_bins]
    else:
        spec = np.concatenate([spec, np.zeros(n_bins - len(spec), dtype=spec.dtype)])
    y = np.fft.irfft(spec, n=n_out_p) * (n_out_p / n_in_p)
    lead = int(round(pad * n_out / n_in))
    return y[lead: lead + n_out].astype(np.float32)


def _frame_rms(audio: np.ndarray, sr: int, win_s: float = 0.03) -> np.ndarray:
    win = max(1, int(sr * win_s))
    n = len(audio) // win
    if n == 0:
        return np.array([float(np.sqrt(np.mean(audio ** 2) + 1e-12))])
    frames = audio[: n * win].reshape(n, win)
    return np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)


def _db(x: float) -> float:
    return float(20 * np.log10(max(x, 1e-9)))


def prepare_reference(
    data: bytes,
    max_seconds: float = 15.0,
    keep_full_up_to: Optional[float] = None,
) -> Tuple[np.ndarray, ReferenceReport]:
    """
    Validates and prepares a reference recording for zero-shot cloning.

    Returns 24 kHz mono float32 audio. If `keep_full_up_to` is set (because the user
    supplied a transcript of the whole clip), the clip is only trimmed of leading/trailing
    silence when its length is within that limit, so the transcript stays aligned.
    """
    audio, sr = decode_audio(data)
    original_dur = len(audio) / sr
    if original_dur < 2.0:
        raise AudioValidationError(f"Recording is only {original_dur:.1f}s. Provide at least 5 seconds of speech.")
    if original_dur > 600:
        raise AudioValidationError("Recording is longer than 10 minutes. Upload 5–60 seconds of clean speech.")

    audio = audio - float(np.mean(audio))  # remove DC
    warnings: List[str] = []
    peak = float(np.max(np.abs(audio)) + 1e-12)
    clipping_ratio = float(np.mean(np.abs(audio) >= 0.999))
    if peak < 10 ** (-40 / 20):
        raise AudioValidationError("Recording is almost silent. Check your microphone input level.")
    if clipping_ratio > 0.002:
        warnings.append("Clipping detected — the recording distorts. Lower your input gain for best similarity.")

    audio = resample(audio, sr, TARGET_SR)
    sr = TARGET_SR

    # Voice activity via adaptive energy threshold.
    win_s = 0.03
    rms = _frame_rms(audio, sr, win_s)
    noise = float(np.percentile(rms, 10))
    speech_level = float(np.percentile(rms, 90))
    snr = _db(speech_level) - _db(noise)
    thresh = max(noise * 3.0, speech_level * 0.08)
    active = rms > thresh
    win = int(sr * win_s)
    speech_dur = float(active.sum() * win_s)
    if speech_dur < 3.0:
        raise AudioValidationError(
            f"Only {speech_dur:.1f}s of speech detected. Record at least 5 seconds of clear speech."
        )
    if snr < 15:
        warnings.append(f"Background noise is high (≈{snr:.0f} dB SNR). A quieter room improves cloning.")
    if speech_dur < 6:
        warnings.append("Short sample: 8–15 seconds of expressive speech gives noticeably better similarity.")

    # Trim leading/trailing silence (keep 150 ms margins).
    idx = np.flatnonzero(active)
    margin = int(0.15 / win_s)
    first = max(0, idx[0] - margin) * win
    last = min(len(active), idx[-1] + margin + 1) * win
    audio = audio[first:last]

    trimmed = False
    limit = keep_full_up_to if keep_full_up_to else max_seconds
    if len(audio) / sr > limit:
        # Choose the window with the most speech activity, snapped to pauses.
        trimmed = True
        act = active[idx[0] - min(idx[0], margin): idx[-1] + margin + 1].astype(np.float32)
        wlen = int(max_seconds / win_s)
        if len(act) > wlen:
            csum = np.concatenate([[0.0], np.cumsum(act)])
            scores = csum[wlen:] - csum[:-wlen]
            best = int(np.argmax(scores))
        else:
            best = 0
        start = best * win
        end = start + int(max_seconds * sr)
        # snap end to nearest low-energy frame in the last second to avoid cutting a word
        seg_rms = _frame_rms(audio[start:end], sr, win_s)
        tail = seg_rms[-int(1.0 / win_s):]
        if len(tail):
            cut = len(seg_rms) - len(tail) + int(np.argmin(tail))
            end = start + (cut + 1) * win
        audio = audio[start:end]

    # Gentle fade in/out and peak normalisation to -1 dBFS.
    fade = min(len(audio) // 4, int(0.01 * sr))
    if fade > 0:
        ramp = np.linspace(0, 1, fade, dtype=np.float32)
        audio[:fade] *= ramp
        audio[-fade:] *= ramp[::-1]
    audio = (audio / (np.max(np.abs(audio)) + 1e-9) * (10 ** (-1 / 20))).astype(np.float32)

    report = ReferenceReport(
        original_duration_s=round(original_dur, 2),
        speech_duration_s=round(speech_dur, 2),
        used_duration_s=round(len(audio) / sr, 2),
        sample_rate=sr,
        peak_dbfs=round(_db(peak), 1),
        rms_dbfs=round(_db(float(np.sqrt(np.mean(audio ** 2)))), 1),
        clipping_ratio=round(clipping_ratio, 5),
        snr_estimate_db=round(snr, 1),
        trimmed=trimmed,
        warnings=warnings,
    )
    return audio, report


def write_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(audio, -1.0, 1.0), sr, subtype="PCM_16")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------
# Post-processing DSP: speed (WSOLA) and pitch (resample + WSOLA)
# --------------------------------------------------------------------------

def time_stretch(audio: np.ndarray, sr: int, rate: float) -> np.ndarray:
    """WSOLA time-scale modification. rate > 1 = faster/shorter, pitch preserved."""
    if abs(rate - 1.0) < 1e-3 or len(audio) < sr // 10:
        return audio
    frame = int(0.04 * sr)          # 40 ms
    hop_out = frame // 2
    hop_in = hop_out * rate
    tol = int(0.012 * sr)           # ±12 ms similarity search
    window = np.hanning(frame).astype(np.float32)
    n_frames = int((len(audio) - frame - tol) / hop_in)
    if n_frames < 2:
        return audio
    out = np.zeros(n_frames * hop_out + frame, dtype=np.float32)
    norm = np.zeros_like(out)
    padded = np.concatenate([audio, np.zeros(frame + 2 * tol, dtype=np.float32)])
    prev_pos = 0
    for i in range(n_frames):
        nominal = int(i * hop_in)
        if i == 0:
            pos = 0
        else:
            # natural continuation of the previous frame
            target = padded[prev_pos + hop_out: prev_pos + hop_out + frame]
            lo = max(0, nominal - tol)
            hi = min(len(padded) - frame, nominal + tol)
            search = padded[lo: hi + frame]
            if len(search) >= frame and len(target) == frame:
                corr = np.correlate(search, target, mode="valid")
                pos = lo + int(np.argmax(corr))
            else:
                pos = nominal
        seg = padded[pos: pos + frame]
        o = i * hop_out
        out[o: o + frame] += seg * window
        norm[o: o + frame] += window
        prev_pos = pos
    norm[norm < 1e-6] = 1.0
    return (out / norm).astype(np.float32)


def pitch_shift(audio: np.ndarray, sr: int, semitones: float) -> np.ndarray:
    if abs(semitones) < 0.05:
        return audio
    factor = 2 ** (semitones / 12.0)
    stretched = time_stretch(audio, sr, 1.0 / factor)          # lengthen by factor
    return resample(stretched, int(round(sr * factor)), sr)    # play back faster -> higher pitch


def apply_post_processing(audio: np.ndarray, sr: int, speed: float = 1.0, pitch: float = 0.0) -> np.ndarray:
    if abs(pitch) >= 0.05:
        audio = pitch_shift(audio, sr, pitch)
    if abs(speed - 1.0) >= 0.01:
        audio = time_stretch(audio, sr, speed)
    peak = float(np.max(np.abs(audio)) + 1e-9)
    if peak > 0.999:
        audio = audio / peak * 0.98
    return audio.astype(np.float32)


def stitch(chunks: List[np.ndarray], sr: int, gap_s: float = 0.12) -> np.ndarray:
    """Concatenates chunk audio with a short natural pause and 10 ms crossfade edges."""
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    fade = int(0.01 * sr)
    gap = np.zeros(int(gap_s * sr), dtype=np.float32)
    parts: List[np.ndarray] = []
    for i, c in enumerate(chunks):
        c = c.astype(np.float32).copy()
        if len(c) > 2 * fade:
            ramp = np.linspace(0, 1, fade, dtype=np.float32)
            c[:fade] *= ramp
            c[-fade:] *= ramp[::-1]
        parts.append(c)
        if i < len(chunks) - 1:
            parts.append(gap)
    return np.concatenate(parts)


def loudness_normalize(audio: np.ndarray, target_dbfs_rms: float = -20.0) -> np.ndarray:
    """Simple RMS normalisation with peak safety (consistent level across chunks/providers)."""
    rms = float(np.sqrt(np.mean(audio ** 2)) + 1e-9)
    gain = 10 ** ((target_dbfs_rms - _db(rms)) / 20)
    out = audio * gain
    peak = float(np.max(np.abs(out)) + 1e-9)
    if peak > 0.97:
        out = out / peak * 0.97
    return out.astype(np.float32)
