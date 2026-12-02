"""
Ready-made Indian voices (backend/app/ai/cloud/indic_voices.py)
---------------------------------------------------------------
Preset (non-cloned) text-to-speech voices for Indian languages, served entirely by hosted
Hugging Face Spaces. Nothing is downloaded or run locally.

Engines (verified against the live Spaces, Dec 2026):
- `parler`  Indic Parler-TTS (AI4Bharat), ZeroGPU mirrors. 20+ Indian languages incl.
            Sanskrit. Voice, pace, pitch and expressiveness are native controls described in
            a text prompt; named speakers below are the ones used in the model's own examples.
- `mithi`   Mithi v1 Flash, ZeroGPU. 11 languages, voices satvik (male) / charvi (female).
- `alpa`    Alpa Sanskrit TTS (4.5M params) on a free CPU Space: no key, no GPU quota,
            ~1 s per sentence. Native speed / pitch controls.

ZeroGPU engines are free but quota-limited (a free HF_TOKEN raises the quota). When a voice's
engine is unavailable, the closest voice of another engine for the same language and gender
is used, and the response says so.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.ai.cloud import audio_utils
from app.ai.cloud.base import CancelToken, CloudProviderError
from app.ai.cloud.space_tasks import HealthBook, first_success, output_file, run_space

PARLER_SPACES = ("eurekaamit/indic-parler-tts", "R910/IndicParler_TTS", "rverma0631/indic-parler-tts-test")
MITHI_SPACE = "hugging-apps/mithi-v1-flash"
ALPA_SPACE = "hugging-apps/alpa-sanskrit-tts"


@dataclass(frozen=True)
class IndicLanguage:
    code: str
    name: str
    native: str
    sample: str


LANGUAGES: Dict[str, IndicLanguage] = {l.code: l for l in [
    IndicLanguage("hi", "Hindi", "हिन्दी", "नमस्ते! आज का दिन बहुत सुंदर है। आइए साथ मिलकर कुछ नया सीखें।"),
    IndicLanguage("sa", "Sanskrit", "संस्कृतम्", "धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः। मामकाः पाण्डवाश्चैव किमकुर्वत सञ्जय॥"),
    IndicLanguage("kn", "Kannada", "ಕನ್ನಡ", "ನಮಸ್ಕಾರ! ಇಂದು ಹವಾಮಾನ ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ. ನಾವು ಹೊಸದನ್ನು ಕಲಿಯೋಣ."),
    IndicLanguage("ta", "Tamil", "தமிழ்", "வணக்கம்! இன்று வானிலை மிகவும் அழகாக இருக்கிறது. புதியதைக் கற்றுக்கொள்வோம்."),
    IndicLanguage("te", "Telugu", "తెలుగు", "నమస్కారం! ఈ రోజు వాతావరణం చాలా బాగుంది. కొత్తది నేర్చుకుందాం."),
    IndicLanguage("ml", "Malayalam", "മലയാളം", "നമസ്കാരം! ഇന്ന് കാലാവസ്ഥ വളരെ മനോഹരമാണ്. നമുക്ക് പുതിയത് പഠിക്കാം."),
    IndicLanguage("mr", "Marathi", "मराठी", "नमस्कार! आज हवामान खूप छान आहे. चला काहीतरी नवीन शिकूया."),
    IndicLanguage("bn", "Bengali", "বাংলা", "নমস্কার! আজকের আবহাওয়া খুব সুন্দর। চলো নতুন কিছু শিখি।"),
    IndicLanguage("gu", "Gujarati", "ગુજરાતી", "નમસ્તે! આજે હવામાન ખૂબ સરસ છે. ચાલો કંઈક નવું શીખીએ."),
    IndicLanguage("pa", "Punjabi", "ਪੰਜਾਬੀ", "ਸਤ ਸ੍ਰੀ ਅਕਾਲ! ਅੱਜ ਮੌਸਮ ਬਹੁਤ ਵਧੀਆ ਹੈ। ਆਓ ਕੁਝ ਨਵਾਂ ਸਿੱਖੀਏ।"),
    IndicLanguage("or", "Odia", "ଓଡ଼ିଆ", "ନମସ୍କାର! ଆଜି ପାଣିପାଗ ବହୁତ ସୁନ୍ଦର। ଆସ କିଛି ନୂଆ ଶିଖିବା।"),
    IndicLanguage("as", "Assamese", "অসমীয়া", "নমস্কাৰ! আজিৰ বতৰ বৰ ধুনীয়া। আহক নতুন কিবা শিকোঁ।"),
    IndicLanguage("ur", "Urdu", "اردو", "آداب! آج موسم بہت خوبصورت ہے۔ آئیے کچھ نیا سیکھیں۔"),
    IndicLanguage("ne", "Nepali", "नेपाली", "नमस्ते! आज मौसम धेरै राम्रो छ। केही नयाँ सिकौं।"),
    IndicLanguage("kok", "Konkani", "कोंकणी", "नमस्कार! आयज हवामान खूब बरें आसा।"),
    IndicLanguage("mai", "Maithili", "मैथिली", "प्रणाम! आइ मौसम बड्ड सुन्दर अछि।"),
    IndicLanguage("doi", "Dogri", "डोगरी", "नमस्ते! अज्ज मौसम बड़ा सोहना ऐ।"),
    IndicLanguage("brx", "Bodo", "बड़ो", "खुलुमबाय! दिनै बोथोर जोबोद मोजां।"),
    IndicLanguage("mni", "Manipuri", "মৈতৈলোন্", "খুরুমজরি! ঙসি নুমিৎ অসি য়াম্না ফজৈ।"),
    IndicLanguage("en", "Indian English", "English (India)", "Hello! The weather is lovely today. Let us learn something new together."),
]}

PARLER_LANGS = tuple(LANGUAGES)
MITHI_LANGS = ("hi", "en", "bn", "gu", "kn", "ml", "mr", "or", "pa", "ta", "te")


@dataclass(frozen=True)
class PresetVoice:
    id: str
    name: str
    language: str
    gender: str            # "female" | "male"
    engine: str            # "parler" | "mithi" | "alpa"
    speaker: str           # engine-specific speaker key / name used in the prompt
    style: str             # short UI description
    keyless: bool = False  # True when the engine needs no key and no GPU quota


# Named Indic Parler speakers taken from the model's own published examples.
_PARLER_NAMED = {
    "hi": [("Rohit", "male"), ("Divya", "female")],
    "sa": [("Aryan", "male")],
    "kn": [("Suresh", "male")],
    "ta": [("Jaya", "female")],
    "te": [("Prakash", "male")],
    "ml": [("Anjali", "female")],
    "mr": [("Sunita", "female")],
    "bn": [("Aditi", "female")],
}


def _build_voices() -> List[PresetVoice]:
    voices: List[PresetVoice] = []
    for code in LANGUAGES:
        if code == "sa":
            voices += [
                PresetVoice("alpa:sa:male", "Vāchaspati (Alpa)", "sa", "male", "alpa", "male",
                            "Classical Sanskrit recitation · fast, free CPU", keyless=True),
                PresetVoice("alpa:sa:female", "Sarasvatī (Alpa)", "sa", "female", "alpa", "female",
                            "Classical Sanskrit recitation · fast, free CPU", keyless=True),
            ]
        if code in MITHI_LANGS:
            voices += [
                PresetVoice(f"mithi:{code}:charvi", "Charvi", code, "female", "mithi", "charvi", "Warm, natural · Mithi"),
                PresetVoice(f"mithi:{code}:satvik", "Satvik", code, "male", "mithi", "satvik", "Clear, steady · Mithi"),
            ]
        named = _PARLER_NAMED.get(code, [])
        for name, gender in named:
            voices.append(PresetVoice(f"parler:{code}:{name.lower()}", name, code, gender, "parler", name,
                                      "Studio narrator · Indic Parler"))
        genders = {g for _, g in named}
        for gender in ("female", "male"):
            if gender not in genders:
                voices.append(PresetVoice(f"parler:{code}:{gender}", "Female narrator" if gender == "female" else "Male narrator",
                                          code, gender, "parler", gender, "Clear narrator · Indic Parler"))
    return voices


VOICES: List[PresetVoice] = _build_voices()
VOICES_BY_ID: Dict[str, PresetVoice] = {v.id: v for v in VOICES}

ENGINE_LABELS = {
    "parler": "Indic Parler-TTS (AI4Bharat) · ZeroGPU",
    "mithi": "Mithi v1 Flash · ZeroGPU",
    "alpa": "Alpa Sanskrit · free CPU (no key)",
}
ENGINE_MAX_CHARS = {"parler": 220, "mithi": 300, "alpa": 220}

health = HealthBook()


# --------------------------------------------------------------------------- prompts
def _pace_words(speed: float) -> str:
    if speed <= 0.8:
        return "slowly"
    if speed <= 0.95:
        return "at a slightly slow pace"
    if speed < 1.1:
        return "at a moderate pace"
    if speed < 1.3:
        return "at a slightly fast pace"
    return "fast"


def _pitch_words(pitch: float) -> str:
    if pitch <= -3:
        return "a low-pitched"
    if pitch < -0.5:
        return "a slightly low-pitched"
    if pitch < 0.5:
        return "a moderate-pitched"
    if pitch < 3:
        return "a slightly high-pitched"
    return "a high-pitched"


def parler_description(voice: PresetVoice, speed: float, pitch: float, expressive: float) -> str:
    who = voice.speaker if voice.speaker not in ("male", "female") else f"A {voice.speaker} speaker"
    tone = ("a quite monotone, neutral tone" if expressive < 0.33
            else "a clear, natural tone" if expressive < 0.66 else "an expressive, animated tone")
    return (f"{who} speaks {_pace_words(speed)} in {_pitch_words(pitch)} voice with {tone}, "
            "pronouncing every word clearly. The recording is very high quality, close-sounding, "
            "with no background noise.")


# --------------------------------------------------------------------------- engines
def _call_parler(voice: PresetVoice, text: str, speed: float, pitch: float, expressive: float,
                 cancel: CancelToken, timeout_s: float) -> Tuple[Path, Dict[str, Any]]:
    desc = parler_description(voice, speed, pitch, expressive)
    errors: List[Dict[str, Any]] = []
    attempts = [
        (f"parler@{sid}", (lambda s=sid: run_space(s, "/generate_finetuned", {"text": text, "description": desc}, cancel, timeout_s)))
        for sid in PARLER_SPACES
    ]
    key, result = first_success(attempts, health, cancel, errors)
    return output_file(result), {"space": key.split("@", 1)[1], "native_speed": True, "native_pitch": True,
                                 "description": desc, "mirror_errors": errors}


def _call_mithi(voice: PresetVoice, text: str, cancel: CancelToken, timeout_s: float) -> Tuple[Path, Dict[str, Any]]:
    result = run_space(MITHI_SPACE, "/synthesize", {"text": text, "language": voice.language, "voice": voice.speaker},
                       cancel, timeout_s)
    return output_file(result), {"space": MITHI_SPACE, "native_speed": False, "native_pitch": False}


def _call_alpa(voice: PresetVoice, text: str, speed: float, pitch: float, expressive: float,
               cancel: CancelToken, timeout_s: float) -> Tuple[Path, Dict[str, Any]]:
    result = run_space(ALPA_SPACE, "/generate", {
        "text": text, "voice": voice.speaker, "speed": float(max(0.5, min(2.0, speed))),
        "pitch_shift": float(max(-6.0, min(6.0, pitch))), "pitch_range": float(0.6 + expressive * 0.8),
        "polish": True,
    }, cancel, timeout_s)
    return output_file(result), {"space": ALPA_SPACE, "native_speed": True, "native_pitch": True}


def fallback_chain(voice: PresetVoice) -> List[PresetVoice]:
    """The chosen voice first, then same-language voices on other engines (same gender first)."""
    chain = [voice]
    others = [v for v in VOICES if v.language == voice.language and v.engine != voice.engine]
    others.sort(key=lambda v: (v.gender != voice.gender, v.engine != "alpa"))
    seen = {voice.engine}
    for v in others:
        if v.engine not in seen:
            chain.append(v)
            seen.add(v.engine)
    return chain


def synthesize(voice: PresetVoice, text: str, out_path: Path, speed: float, pitch: float, expressive: float,
               cancel: CancelToken, timeout_s: float) -> Dict[str, Any]:
    """Blocking: renders `text` with `voice` (or a same-language fallback) to 24 kHz mono WAV."""
    errors: List[Dict[str, Any]] = []

    def make(v: PresetVoice) -> Callable[[], Tuple[Path, Dict[str, Any]]]:
        if v.engine == "parler":
            return lambda: _call_parler(v, text, speed, pitch, expressive, cancel, timeout_s)
        if v.engine == "mithi":
            return lambda: _call_mithi(v, text, cancel, timeout_s)
        return lambda: _call_alpa(v, text, speed, pitch, expressive, cancel, timeout_s)

    chain = fallback_chain(voice)
    # Parler has its own mirror list + health; give the outer breaker one key per engine.
    attempts = [(f"engine:{v.engine}", make(v)) for v in chain]
    key, (path, meta) = first_success(attempts, health, cancel, errors)
    used = chain[[f"engine:{v.engine}" for v in chain].index(key)]

    audio, sr = audio_utils.load_audio(path)
    if len(audio) == 0:
        raise CloudProviderError(f"{used.engine} returned empty audio")
    # Apply speed / pitch as DSP only where the engine has no native control.
    audio = audio_utils.apply_post_processing(
        audio, sr,
        speed=1.0 if meta.get("native_speed") else speed,
        pitch=0.0 if meta.get("native_pitch") else pitch,
    )
    audio = audio_utils.resample(audio, sr, audio_utils.TARGET_SR)
    audio_utils.write_wav(out_path, audio, audio_utils.TARGET_SR)
    return {
        "engine": used.engine, "voice_used": used.id, "voice_used_name": used.name,
        "fallback": used.id != voice.id, "duration_s": round(len(audio) / audio_utils.TARGET_SR, 2),
        "space": meta.get("space"), "errors": errors + meta.get("mirror_errors", []),
    }


def catalog() -> Dict[str, Any]:
    keys = [f"engine:{e}" for e in ENGINE_LABELS] + [f"parler@{s}" for s in PARLER_SPACES]
    return {
        "languages": [
            {"code": l.code, "name": l.name, "native": l.native, "sample": l.sample,
             "voices": [v.__dict__ for v in VOICES if v.language == l.code]}
            for l in LANGUAGES.values()
        ],
        "engines": {e: {"label": lbl, "health": health.get(f"engine:{e}").to_dict()} for e, lbl in ENGINE_LABELS.items()},
        "health": health.snapshot(keys),
    }
