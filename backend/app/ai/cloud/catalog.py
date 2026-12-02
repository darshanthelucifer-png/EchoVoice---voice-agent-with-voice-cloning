"""
Cloud Voice Engine — Model & Language Catalog (backend/app/ai/cloud/catalog.py)
-------------------------------------------------------------------------------
Single source of truth for which hosted models exist, what languages they genuinely
support, and which emotions map onto *native* model controls.

Verified against the live hosted APIs (Dec 2026):
- Qwen3-TTS 1.7B Base (voice clone): Space `Qwen/Qwen3-TTS` language enum + fal
  `fal-ai/qwen-3-tts/*/1.7b`. No Indic languages. No instruction/emotion control for clones.
- Chatterbox Multilingual (Resemble AI): Space `ResembleAI/Chatterbox-Multilingual-TTS`
  + fal `fal-ai/chatterbox/text-to-speech/multilingual`. 23 languages incl. Hindi & Arabic.
  Native `exaggeration` (expressiveness) and `cfg_weight` (pacing/adherence) controls.
- Fun-CosyVoice3 0.5B: Space `FunAudioLLM/Fun-CosyVoice3-0.5B`, instruct mode with a cloned
  prompt voice -> native emotion instructions (happy / sad / angry / very soft voice).
- IndicF5 (AI4Bharat): Space `ai4bharat/IndicF5`. 11 Indian languages, needs reference transcript.

Languages are only exposed when at least one model supports them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class Language:
    code: str
    name: str
    native: str
    script_hint: str = ""


LANGUAGES: Dict[str, Language] = {l.code: l for l in [
    Language("en", "English", "English"),
    Language("hi", "Hindi", "हिन्दी"),
    Language("kn", "Kannada", "ಕನ್ನಡ"),
    Language("ta", "Tamil", "தமிழ்"),
    Language("te", "Telugu", "తెలుగు"),
    Language("ml", "Malayalam", "മലയാളം"),
    Language("mr", "Marathi", "मराठी"),
    Language("bn", "Bengali", "বাংলা"),
    Language("gu", "Gujarati", "ગુજરાતી"),
    Language("pa", "Punjabi", "ਪੰਜਾਬੀ"),
    Language("or", "Odia", "ଓଡ଼ିଆ"),
    Language("as", "Assamese", "অসমীয়া"),
    Language("es", "Spanish", "Español"),
    Language("fr", "French", "Français"),
    Language("de", "German", "Deutsch"),
    Language("ja", "Japanese", "日本語"),
    Language("ar", "Arabic", "العربية"),
    Language("zh", "Chinese", "中文"),
    Language("ko", "Korean", "한국어"),
    Language("pt", "Portuguese", "Português"),
    Language("ru", "Russian", "Русский"),
    Language("it", "Italian", "Italiano"),
    Language("nl", "Dutch", "Nederlands"),
    Language("pl", "Polish", "Polski"),
    Language("tr", "Turkish", "Türkçe"),
    Language("sv", "Swedish", "Svenska"),
    Language("da", "Danish", "Dansk"),
    Language("fi", "Finnish", "Suomi"),
    Language("no", "Norwegian", "Norsk"),
    Language("el", "Greek", "Ελληνικά"),
    Language("he", "Hebrew", "עברית"),
    Language("ms", "Malay", "Bahasa Melayu"),
    Language("sw", "Swahili", "Kiswahili"),
]}

# UI ordering: the user's priority languages first.
PRIORITY_LANGUAGE_ORDER = [
    "en", "hi", "kn", "ta", "te", "ml", "mr", "bn", "gu", "es", "fr", "de", "ja", "ar",
]


@dataclass(frozen=True)
class EmotionPreset:
    key: str
    label: str
    description: str


EMOTIONS: Dict[str, EmotionPreset] = {e.key: e for e in [
    EmotionPreset("neutral", "Natural", "Mirrors the prosody of your reference recording"),
    EmotionPreset("happy", "Happy", "Bright, smiling delivery"),
    EmotionPreset("sad", "Sad", "Low-energy, melancholic delivery"),
    EmotionPreset("angry", "Angry", "Forceful, tense delivery"),
    EmotionPreset("whispering", "Whispering", "Very soft, breathy voice"),
    EmotionPreset("excited", "Excited", "High-energy, animated delivery"),
    EmotionPreset("calm", "Calm", "Relaxed, even, low-arousal delivery"),
    EmotionPreset("dramatic", "Dramatic", "Heightened, theatrical expressiveness"),
    EmotionPreset("inspirational", "Inspirational", "Uplifting, energetic emphasis"),
    EmotionPreset("serious", "Serious", "Measured, restrained delivery"),
    EmotionPreset("storytelling", "Storytelling", "Warm, moderately expressive narration"),
    EmotionPreset("documentary", "Documentary", "Steady, authoritative narration"),
    EmotionPreset("narration", "Professional narration", "Clean, consistent voice-over"),
]}

# Emotions NOT offered because no hosted cloning model exposes a native control for them:
#   "romantic" — none of the verified models has a matching instruction or parameter.


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str
    family: str
    languages: Tuple[str, ...]
    emotions: Tuple[str, ...]
    emotion_mechanism: str
    needs_transcript: bool
    strengths: str
    license_note: str
    quality_rank: int  # lower = preferred when several models support a language


MODELS: Dict[str, ModelSpec] = {m.key: m for m in [
    ModelSpec(
        key="qwen3_tts",
        name="Qwen3-TTS 1.7B (voice clone)",
        family="Alibaba Qwen",
        languages=("en", "zh", "ja", "ko", "fr", "de", "es", "pt", "ru", "it"),
        emotions=("neutral",),
        emotion_mechanism="Clones prosody from the reference; clone mode has no style instruction input.",
        needs_transcript=False,  # transcript improves similarity (ICL mode); x-vector mode works without
        strengths="Highest speaker similarity and naturalness in our tests for supported languages.",
        license_note="Apache-2.0 weights",
        quality_rank=1,
    ),
    ModelSpec(
        key="chatterbox_ml",
        name="Chatterbox Multilingual",
        family="Resemble AI",
        languages=("ar", "da", "de", "el", "en", "es", "fi", "fr", "he", "hi", "it", "ja",
                   "ko", "ms", "nl", "no", "pl", "pt", "ru", "sv", "sw", "tr", "zh"),
        emotions=("neutral", "excited", "calm", "dramatic", "inspirational", "serious",
                  "storytelling", "documentary", "narration"),
        emotion_mechanism="Native `exaggeration` (expressiveness) + `cfg_weight` (pacing) controls.",
        needs_transcript=False,
        strengths="Broadest language coverage with zero-shot cloning; native expressiveness control.",
        license_note="MIT weights",
        quality_rank=2,
    ),
    ModelSpec(
        key="cosyvoice3",
        name="Fun-CosyVoice3 0.5B (instruct)",
        family="Alibaba FunAudioLLM",
        languages=("zh", "en", "ja", "ko", "de", "es", "fr", "it", "ru"),
        emotions=("happy", "sad", "angry", "whispering"),
        emotion_mechanism="Native instruction prompts (happy / sad / angry / very soft voice) with the cloned prompt voice.",
        needs_transcript=False,
        strengths="Categorical emotions on a cloned voice.",
        license_note="Apache-2.0 weights",
        quality_rank=3,
    ),
    ModelSpec(
        key="indicf5",
        name="IndicF5",
        family="AI4Bharat",
        languages=("hi", "kn", "ta", "te", "ml", "mr", "bn", "gu", "pa", "or", "as"),
        emotions=("neutral",),
        emotion_mechanism="Mirrors the emotion of the reference recording (no separate control).",
        needs_transcript=True,
        strengths="Native-quality pronunciation for 11 Indian languages with zero-shot cloning.",
        license_note="MIT weights",
        quality_rank=1,
    ),
    ModelSpec(
        key="xtts_v2",
        name="XTTS-v2 (free fallback)",
        family="Coqui",
        languages=("en", "es", "fr", "de", "it", "pt", "pl", "tr", "ru", "nl", "ar", "zh", "ja", "ko"),
        emotions=("neutral",),
        emotion_mechanism="Mirrors the reference recording's delivery (no separate control).",
        needs_transcript=False,
        strengths="Keyless last-resort fallback on a free CPU Space when GPU quota is exhausted.",
        license_note="Coqui Public Model License (non-commercial)",
        quality_rank=9,
    ),
]}

# Chatterbox native parameter presets: (exaggeration, cfg_weight, temperature) at intensity 1.0.
# Intensity 0 -> neutral (0.5, 0.5, 0.8); values are linearly interpolated.
CHATTERBOX_STYLE: Dict[str, Tuple[float, float, float]] = {
    "neutral": (0.5, 0.5, 0.8),
    "excited": (1.4, 0.3, 0.9),
    "dramatic": (1.8, 0.3, 0.9),
    "inspirational": (1.2, 0.35, 0.85),
    "calm": (0.3, 0.55, 0.7),
    "serious": (0.35, 0.6, 0.7),
    "storytelling": (0.8, 0.4, 0.8),
    "documentary": (0.45, 0.6, 0.7),
    "narration": (0.4, 0.55, 0.7),
}

# CosyVoice3 Space instruct enum values (must match the Space's Literal exactly).
COSYVOICE_INSTRUCT: Dict[str, str] = {
    "happy": "You are a helpful assistant. 请非常开心地说一句话。<|endofprompt|>",
    "sad": "You are a helpful assistant. 请非常伤心地说一句话。<|endofprompt|>",
    "angry": "You are a helpful assistant. 请非常生气地说一句话。<|endofprompt|>",
    "whispering": "You are a helpful assistant. Please say a sentence in a very soft voice.<|endofprompt|>",
}


def models_for_language(lang: str) -> List[ModelSpec]:
    return sorted((m for m in MODELS.values() if lang in m.languages), key=lambda m: m.quality_rank)


def supported_language_codes() -> List[str]:
    codes = {c for m in MODELS.values() for c in m.languages}
    ordered = [c for c in PRIORITY_LANGUAGE_ORDER if c in codes]
    ordered += sorted((c for c in codes if c not in ordered), key=lambda c: LANGUAGES[c].name)
    return ordered


def emotions_for_language(lang: str) -> List[str]:
    found: List[str] = []
    for m in models_for_language(lang):
        for e in m.emotions:
            if e not in found:
                found.append(e)
    order = list(EMOTIONS)
    return sorted(found, key=order.index)


def route_models(lang: str, emotion: Optional[str]) -> List[str]:
    """
    Ordered model keys to try for (language, emotion). The first model is the one whose
    native controls best match the request; later ones are fallbacks that can still
    produce the language (emotion may then be approximated or dropped — reported in metadata).
    """
    emotion = emotion if emotion and emotion != "neutral" else None
    candidates = models_for_language(lang)
    if not candidates:
        return []
    if emotion:
        capable = [m for m in candidates if emotion in m.emotions]
        rest = [m for m in candidates if emotion not in m.emotions]
        ordered = capable + rest
    else:
        ordered = candidates
        # Hindi: IndicF5 is the native specialist, Chatterbox is the fallback.
    return [m.key for m in ordered]
