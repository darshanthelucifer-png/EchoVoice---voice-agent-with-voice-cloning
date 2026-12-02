"""
Cloud Song engines (backend/app/ai/cloud/song_engines.py)
---------------------------------------------------------
Hosted music models used by the cloud Song Studio. Nothing runs locally except light numpy
mixing; all generation happens on Hugging Face Spaces (APIs verified Dec 2026).

- Song generation (text + lyrics -> full song with vocals), ACE-Step:
    `victor/ace-step-jam` (ACE-Step 1.5 turbo, 8 steps, ZeroGPU; also an AI songwriter that
    writes title/tags/lyrics from a one-line idea) -> `ACE-Music/ACE-Step` (v1, ZeroGPU)
    -> `WeReCooking/ACE-Step-CPU` (free CPU, no quota, very slow; opt-in only).
- Sing in your own voice, any language (600+ incl. all major Indian languages and Sanskrit):
    `multimodalart/omnivoice-singing` (OmniVoice finetune with a [singing] tag, zero-shot clone).
- Song cover in your voice: stems via `Eziamachukwu/Spleeter-HT-Demucs-Stem-Separation-2025`
    (free CPU) -> singing voice conversion via `Plachta/Seed-VC` (F0-conditioned, ZeroGPU)
    -> remix locally.
- Sanskrit chant: `prathoshap/vagdhenu-demo` (meter-aware śloka chanting, ZeroGPU).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

from app.ai.cloud import audio_utils
from app.ai.cloud.base import CancelToken, CloudProviderError
from app.ai.cloud.space_tasks import HealthBook, first_success, handle, output_file, run_space

ACE_JAM = "victor/ace-step-jam"
ACE_V1 = "ACE-Music/ACE-Step"
ACE_CPU = "WeReCooking/ACE-Step-CPU"
OMNI_SING = "multimodalart/omnivoice-singing"
SEPARATOR = "Eziamachukwu/Spleeter-HT-Demucs-Stem-Separation-2025"
SEED_VC = "Plachta/Seed-VC"
VAGDHENU = "prathoshap/vagdhenu-demo"

SONG_SR = 44100
health = HealthBook()

ENGINE_LABELS = {
    ACE_JAM: "ACE-Step 1.5 turbo · ZeroGPU",
    ACE_V1: "ACE-Step v1 · ZeroGPU",
    ACE_CPU: "ACE-Step 1.5 · free CPU (very slow)",
    OMNI_SING: "OmniVoice Singing · ZeroGPU",
    SEPARATOR: "HT-Demucs stem separation · free CPU",
    SEED_VC: "Seed-VC singing conversion · ZeroGPU",
    VAGDHENU: "Vāgdhenu Sanskrit chant · ZeroGPU",
}

# Song languages: code -> (UI name, OmniVoice language name). ACE-Step takes lyrics in any script.
SONG_LANGUAGES: Dict[str, Tuple[str, str]] = {
    "hi": ("Hindi", "Hindi"), "sa": ("Sanskrit", "Sanskrit"), "kn": ("Kannada", "Kannada"),
    "ta": ("Tamil", "Tamil"), "te": ("Telugu", "Telugu"), "ml": ("Malayalam", "Malayalam"),
    "mr": ("Marathi", "Marathi"), "bn": ("Bengali", "Bengali"), "gu": ("Gujarati", "Gujarati"),
    "pa": ("Punjabi", "Auto"), "or": ("Odia", "Odia"), "as": ("Assamese", "Assamese"),
    "ur": ("Urdu", "Urdu"), "ne": ("Nepali", "Nepali"), "kok": ("Konkani", "Konkani"),
    "mai": ("Maithili", "Maithili"), "en": ("English", "English"), "es": ("Spanish", "Spanish"),
    "fr": ("French", "French"), "de": ("German", "German"), "ja": ("Japanese", "Japanese"),
    "ko": ("Korean", "Korean"), "zh": ("Chinese", "Chinese"), "ar": ("Arabic", "Arabic"),
    "pt": ("Portuguese", "Portuguese"), "ru": ("Russian", "Russian"), "it": ("Italian", "Italian"),
}

STYLE_PRESETS: Dict[str, Dict[str, str]] = {
    "bollywood_romantic": {"label": "Bollywood romantic", "tags": "bollywood, romantic, melodic hindi pop, soft vocals, strings, acoustic guitar, tabla, emotional"},
    "bollywood_dance": {"label": "Bollywood dance", "tags": "bollywood dance, upbeat, dhol, synth bass, energetic vocals, festive, 120 bpm"},
    "bhajan": {"label": "Bhajan / devotional", "tags": "indian devotional bhajan, harmonium, tabla, manjira, peaceful, spiritual vocals, temple bells"},
    "carnatic": {"label": "Carnatic classical", "tags": "carnatic classical, veena, mridangam, violin, tanpura drone, ornamented vocals, raga"},
    "hindustani": {"label": "Hindustani classical", "tags": "hindustani classical, sitar, tabla, tanpura, slow alaap, expressive vocals"},
    "sufi": {"label": "Sufi / qawwali", "tags": "sufi qawwali, harmonium, tabla, hand claps, soulful powerful vocals, chorus"},
    "ghazal": {"label": "Ghazal", "tags": "ghazal, urdu poetry, soft harmonium, santoor, intimate warm vocals, slow"},
    "bhangra": {"label": "Punjabi bhangra", "tags": "punjabi bhangra, dhol, tumbi, energetic male vocals, festive, dance"},
    "folk": {"label": "Indian folk", "tags": "indian folk, acoustic, flute, dholak, earthy vocals, village festival"},
    "tamil_kuthu": {"label": "Tamil kuthu", "tags": "tamil kuthu, thappu drums, nadaswaram, high energy, street dance vocals"},
    "lofi": {"label": "Lo-fi chill", "tags": "lofi hip hop, chill, mellow piano, vinyl crackle, soft vocals, relaxing"},
    "pop": {"label": "Pop", "tags": "modern pop, catchy hook, synths, punchy drums, polished vocals"},
    "rock": {"label": "Rock", "tags": "rock, electric guitars, live drums, powerful vocals, anthem"},
    "edm": {"label": "EDM", "tags": "edm, festival drop, synth leads, four on the floor, energetic vocals, 128 bpm"},
    "hiphop": {"label": "Hip-hop / rap", "tags": "hip hop, rap vocals, boom bap drums, deep bass, confident flow"},
    "lullaby": {"label": "Lullaby", "tags": "lullaby, soft gentle female vocals, music box, warm pads, slow, soothing"},
    "cinematic": {"label": "Cinematic", "tags": "epic cinematic, orchestra, choir, big drums, soaring vocals"},
}

CHANT_METERS = ["__auto__", "anuṣṭubh", "upajāti", "śārdūlavikrīḍita", "vasantatilakā", "pramāṇikā", "indravajrā",
                "upendravajrā", "vaṃśastha", "rathoddhatā", "śālinī", "indravaṃśā", "drutavilambita",
                "bhujaṅgaprayāta", "mālinī", "sragdharā", "gadya"]


# --------------------------------------------------------------------------- audio helpers
def load_stereo(path: Path, sr_out: int = SONG_SR) -> np.ndarray:
    """(n, 2) float32 at `sr_out`; mono files are duplicated to both channels."""
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    audio = audio[:, :2]
    if sr != sr_out:
        audio = np.stack([audio_utils.resample(audio[:, c], sr, sr_out) for c in range(2)], axis=1)
    return audio.astype(np.float32)


def write_stereo(path: Path, audio: np.ndarray, sr: int = SONG_SR) -> float:
    peak = float(np.max(np.abs(audio)) + 1e-9)
    if peak > 0.98:
        audio = audio / peak * 0.98
    sf.write(str(path), audio, sr, subtype="PCM_16")
    return len(audio) / sr


def _db_gain(db: float) -> float:
    return float(10 ** (db / 20.0))


def mix_tracks(vocals: np.ndarray, backing: np.ndarray, vocal_db: float = 0.0, backing_db: float = -3.0,
               fade_s: float = 1.5) -> np.ndarray:
    """Sums two (n, 2) tracks with gains, aligns lengths, fades the tail, normalises to ~-14 LUFS-ish RMS."""
    n = max(len(vocals), len(backing))
    out = np.zeros((n, 2), dtype=np.float32)
    out[: len(backing)] += backing * _db_gain(backing_db)
    out[: len(vocals)] += vocals * _db_gain(vocal_db)
    f = min(n, int(fade_s * SONG_SR))
    if f > 0:
        out[-f:] *= np.linspace(1, 0, f, dtype=np.float32)[:, None]
    rms = float(np.sqrt(np.mean(out ** 2)) + 1e-9)
    out *= min(4.0, _db_gain(-14.0 - 20 * np.log10(rms)))
    return out


def pitch_shift_stereo(audio: np.ndarray, semitones: float) -> np.ndarray:
    if abs(semitones) < 0.05:
        return audio
    chans = [audio_utils.pitch_shift(audio[:, c], SONG_SR, semitones) for c in range(2)]
    n = min(len(c) for c in chans)
    return np.stack([c[:n] for c in chans], axis=1)


# --------------------------------------------------------------------------- engines
def generate_music(caption: str, lyrics: str, duration: float, seed: int, cancel: CancelToken,
                   allow_cpu: bool, errors: List[Dict[str, Any]]) -> Tuple[Path, Dict[str, Any]]:
    lyrics = lyrics.strip() or "[Instrumental]"
    attempts = [
        (ACE_JAM, lambda: run_space(ACE_JAM, "/generate", {
            "prompt": caption, "lyrics": lyrics, "audio_duration": float(duration), "infer_step": 8,
            "guidance_scale": 7.0, "seed": int(seed) if seed else -1, "lora_name_or_path": "", "lora_weight": 0.8,
        }, cancel, 420)),
        (ACE_V1, lambda: run_space(ACE_V1, "/__call__", {
            "audio_duration": float(duration), "prompt": caption,
            "lyrics": lyrics.replace("[Instrumental]", "[instrumental]"), "infer_step": 60,
            "manual_seeds": str(seed) if seed else "",
        }, cancel, 600)),
    ]
    if allow_cpu:
        attempts.append((ACE_CPU, lambda: run_space(ACE_CPU, "/generate", {
            "caption": caption, "lyrics": lyrics, "bpm": 0.0 if "bpm" not in caption else 120.0,
            "duration": float(min(duration, 60)), "seed": float(seed) if seed else -1.0, "steps": 8.0,
        }, cancel, 3600)))
    key, result = first_success(attempts, health, cancel, errors)
    return output_file(result), {"engine": key, "engine_label": ENGINE_LABELS[key]}


def compose_song(description: str, duration: float, seed: int, cancel: CancelToken,
                 errors: List[Dict[str, Any]]) -> Tuple[Path, Dict[str, Any]]:
    """AI songwriter: one-line idea -> title, style tags, lyrics and the finished song."""
    key, raw = first_success([(f"{ACE_JAM}#create", lambda: run_space(ACE_JAM, "/create", {
        "description": description, "audio_duration": float(duration), "seed": int(seed) if seed else -1,
        "community": False,
    }, cancel, 480))], health, cancel, errors)
    data = json.loads(raw if isinstance(raw, str) else raw[0])
    path = output_file(data.get("audio"))
    return path, {"engine": ACE_JAM, "engine_label": ENGINE_LABELS[ACE_JAM], "title": data.get("title"),
                  "tags": data.get("tags"), "lyrics": data.get("lyrics")}


def sing_with_voice(ref_path: Path, ref_text: Optional[str], lyrics: str, language: str, instruct: str,
                    speed: float, cancel: CancelToken, errors: List[Dict[str, Any]]) -> Tuple[Path, Dict[str, Any]]:
    """A cappella singing in the cloned voice (OmniVoice [singing])."""
    lang_name = SONG_LANGUAGES.get(language, ("", "Auto"))[1]
    text = lyrics.strip()
    if not text.lower().startswith("[singing]"):
        text = "[singing] " + text

    def call() -> Any:
        res = run_space(OMNI_SING, "/_clone_fn", {
            "text": text, "lang": lang_name, "ref_aud": handle(ref_path), "ref_text": ref_text or "",
            "instruct": instruct or "", "ns": 32.0, "gs": 2.0, "dn": True, "sp": float(speed), "du": None,
            "pp": True, "po": True,
        }, cancel, 420)
        if isinstance(res, (list, tuple)) and len(res) > 1 and isinstance(res[1], str) and res[1].startswith("Error"):
            raise CloudProviderError(f"{OMNI_SING}: {res[1][:300]}")
        return res

    key, result = first_success([(OMNI_SING, call)], health, cancel, errors)
    return output_file(result), {"engine": key, "engine_label": ENGINE_LABELS[key], "omnivoice_language": lang_name}


def separate_stems(song_path: Path, high_quality: bool, cancel: CancelToken,
                   errors: List[Dict[str, Any]]) -> Tuple[Path, List[Path], Dict[str, Any]]:
    """Returns (vocals, [drums, bass, other]) using HT-Demucs.

    The Space also lists Spleeter, but it is not installed there (verified Dec 2026: "Spleeter not
    available"), so HT-Demucs is always used. `high_quality` is kept for API compatibility.
    """
    key, result = first_success([(SEPARATOR, lambda: run_space(SEPARATOR, "/separate_selected_models", {
        "audio_path": handle(song_path), "run_htdemucs": True, "run_spleeter": False,
    }, cancel, 2400))], health, cancel, errors)
    files = list(result) if isinstance(result, (list, tuple)) else [result]
    try:
        vocals = output_file(files, 3)
        stems = [output_file(files, i) for i in (0, 1, 2) if files[i]]
    except (CloudProviderError, IndexError) as exc:
        raise CloudProviderError(f"Stem separation returned no stems: {str(files[-1])[:200]}") from exc
    return vocals, stems, {"separator": "HT-Demucs"}


def convert_singing(source_vocals: Path, ref_path: Path, semitones: float, cancel: CancelToken,
                    errors: List[Dict[str, Any]]) -> Tuple[Path, Dict[str, Any]]:
    key, result = first_success([(SEED_VC, lambda: run_space(SEED_VC, "/predict_1", {
        "source_audio_path": handle(source_vocals), "target_audio_path": handle(ref_path),
        "diffusion_steps": 25, "length_adjust": 1.0, "inference_cfg_rate": 0.7, "f0_condition": True,
        "auto_f0_adjust": True, "pitch_shift": int(round(semitones)),
    }, cancel, 900))], health, cancel, errors)
    files = list(result) if isinstance(result, (list, tuple)) else [result]
    for i in (1, 0):
        try:
            return output_file(files, i), {"engine": key, "engine_label": ENGINE_LABELS[key]}
        except (CloudProviderError, IndexError):
            continue
    raise CloudProviderError(f"{SEED_VC} returned no audio")


def chant(text: str, meter: str, seed: int, cancel: CancelToken, errors: List[Dict[str, Any]]) -> Tuple[Path, Dict[str, Any]]:
    key, result = first_success([(VAGDHENU, lambda: run_space(VAGDHENU, "/synthesize", {
        "text": text, "meter_choice": meter if meter in CHANT_METERS else "__auto__", "seed": float(seed or 60),
    }, cancel, 420))], health, cancel, errors)
    info = result[1] if isinstance(result, (list, tuple)) and len(result) > 1 else ""
    return output_file(result), {"engine": key, "engine_label": ENGINE_LABELS[key], "analysis": str(info)[:1500]}


def status() -> Dict[str, Any]:
    return {k: {"label": v, **health.get(k).to_dict()} for k, v in ENGINE_LABELS.items()}
