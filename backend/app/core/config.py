"""
Core Configuration Module (backend/app/core/config.py)
------------------------------------------------------
PYTHON CONCEPTS DEMONSTRATED:
- Pydantic v2 `BaseSettings` & Data Validation: Strictly validates configuration types
  at runtime, parsing environment variables automatically.
- Dataclasses (`@dataclass(frozen=True)`): Provides lightweight, immutable value objects
  for mastering presets with zero boilerplate.
- Pathlib Object-Oriented Paths: Cross-platform directory path management (Windows & POSIX).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


@dataclass(frozen=True)
class MasterPreset:
    """
    Immutable preset configuration for YouTube-standard audio mastering.
    Python concept: dataclasses with frozen=True enforce read-only value semantics.
    """
    sample_rate: int = 48_000
    target_lufs: float = -14.0
    true_peak_db: float = -1.5
    low_shelf_db: float = 2.0
    presence_db: float = 2.5
    high_shelf_db: float = 1.5
    saturation_drive_db: float = 1.0
    saturation_mix: float = 0.15
    reverb_mix: float = 0.0
    pitch_shift_semitones: float = 0.0


# Registry of mastering presets
MASTERING_PRESETS: Dict[str, MasterPreset] = {
    "youtube_voiceover": MasterPreset(
        sample_rate=48_000,
        target_lufs=-14.0,
        true_peak_db=-1.5,
        low_shelf_db=2.0,
        presence_db=2.5,
        high_shelf_db=1.5,
        saturation_drive_db=1.0,
        saturation_mix=0.15,
        reverb_mix=0.0,
    ),
    "podcast_warm": MasterPreset(
        sample_rate=48_000,
        target_lufs=-16.0,
        true_peak_db=-1.5,
        low_shelf_db=3.0,
        presence_db=1.8,
        high_shelf_db=1.0,
        saturation_drive_db=1.5,
        saturation_mix=0.20,
        reverb_mix=0.04,
    ),
    "deep_narrator": MasterPreset(
        sample_rate=48_000,
        target_lufs=-14.0,
        true_peak_db=-1.5,
        low_shelf_db=4.0,
        presence_db=2.0,
        high_shelf_db=1.2,
        saturation_drive_db=2.0,
        saturation_mix=0.25,
        reverb_mix=0.06,
        pitch_shift_semitones=-1.5,
    ),
    "clean_neutral": MasterPreset(
        sample_rate=48_000,
        target_lufs=-14.0,
        true_peak_db=-1.5,
        low_shelf_db=0.0,
        presence_db=0.0,
        high_shelf_db=0.0,
        saturation_drive_db=0.0,
        saturation_mix=0.0,
        reverb_mix=0.0,
    ),
}


class Settings(BaseSettings):
    """
    Central application settings loaded from environment variables and `.env`.
    All model IDs, endpoints, and credentials live here so the entire architecture
    can be reconfigured without code changes.
    """
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False
    )

    # --- Hugging Face Credentials ---
    HF_TOKEN: str = Field(default="", description="Read-only Hugging Face access token")

    # --- Application Identity & Environment ---
    APP_NAME: str = "EchoVoice"
    APP_VERSION: str = "1.0.0"
    APP_ENV: Literal["development", "testing", "production"] = "development"
    DEBUG: bool = True
    API_V1_STR: str = "/api/v1"
    CORS_ORIGINS: List[str] = [
        "http://localhost:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]

    # --- Security & JWT Authentication ---
    JWT_SECRET: str = Field(
        default="echovoice_super_secret_dev_key_change_in_production_32bytes_min",
        description="Secret key for signing JWT tokens"
    )
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24  # 24 hours

    # --- Database Configuration ---
    # Default: local SQLite with async driver (aiosqlite)
    # Swappable via .env to: postgresql+asyncpg://user:pass@host:5432/dbname
    DATABASE_URL: str = "sqlite+aiosqlite:///./echovoice.db"

    # --- Storage Directories ---
    DATA_DIR: Path = Path("./data")
    UPLOADS_DIR: Path = Path("./data/uploads")
    VOICE_PROFILES_DIR: Path = Path("./data/voice_profiles")
    EXPORTS_DIR: Path = Path("./data/exports")
    CHECKPOINTS_DIR: Path = Path("./data/checkpoints")
    VECTOR_STORE_DIR: Path = Path("./data/vector_store")
    DOCUMENTS_DIR: Path = Path("./data/documents")

    # --- Open-Source AI Models (Strategy / Registry pattern) ---
    ASR_MODEL: str = "openai/whisper-large-v3-turbo"
    ASR_FALLBACK_MODEL: str = "distil-whisper/distil-large-v3"
    LLM_MODEL: str = "meta-llama/Llama-3.1-8B-Instruct"
    LLM_FALLBACK_MODEL: str = "Qwen/Qwen2.5-7B-Instruct"
    OLLAMA_BASE_URL: str = "http://localhost:11434/v1"
    LLM_BASE_URL: Optional[str] = None
    LLM_API_KEY: str = Field(default="", description="Optional API key for OpenAI-compatible LLM endpoint")
    DEFAULT_LLM_ENGINE: str = "fallback"
    LLM_TEMPERATURE: float = 0.7
    LLM_MAX_TOKENS: int = 256
    EMBED_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    RERANK_MODEL: str = "BAAI/bge-reranker-v2-m3"
    TTS_ENGINE: str = "xtts_v2"
    TRANSLATE_MODEL: str = "facebook/nllb-200-distilled-600M"
    ENHANCE_MODEL: str = "ResembleAI/resemble-enhance"

    # --- Speaker Similarity & Likeness Evaluation Models ---
    SPEAKER_SIMILARITY_ECAPA_MODEL: str = "speechbrain/spkrec-ecapa-voxceleb"
    SPEAKER_SIMILARITY_WAVLM_MODEL: str = "microsoft/wavlm-base-plus-sv"
    SIMILARITY_TARGET_SCORE: float = 0.85
    EVAL_ASR_MODEL: str = "openai/whisper-tiny"
    EVAL_DEVICE: str = "auto"

    # --- Tier 2: Seed-VC Voice Conversion Configuration ---
    SEED_VC_MODEL_ID: str = "Plachta/Seed-VC"
    SEED_VC_USE_SPACE: bool = False
    SEED_VC_SPACE_ID: str = "Plachta/Seed-VC"
    SEED_VC_DIFFUSION_STEPS: int = 10
    SEED_VC_F0_CONDITION: bool = True
    SEED_VC_AUTO_FALLBACK_TO_SPACE: bool = True
    TIER2_LIKENESS_GATE: float = 0.85
    AUTO_TIER_SELECTION: bool = True

    # --- Tier 3: RVC v2 Custom Voice Model Configuration ---
    RVC_HUBERT_MODEL: str = "facebook/hubert-base-ls960"
    RVC_PITCH_EXTRACTOR: str = "rmvpe"
    RVC_MODELS_DIR: Path = Path("./data/models/rvc")
    RVC_INDEX_TOP_K: int = 8
    RVC_INDEX_INFLUENCE: float = 0.85
    TIER3_LIKENESS_GATE: float = 0.90

    # --- RAG & Vector Store Defaults ---
    RAG_CHUNK_SIZE: int = 600
    RAG_CHUNK_OVERLAP: int = 100
    RAG_TOP_K: int = 4
    RAG_SCORE_THRESHOLD: float = 0.30

    # --- Audio Mastering Defaults ---
    DEFAULT_MASTERING_PRESET: str = "youtube_voiceover"
    TARGET_LUFS: float = -14.0
    TRUE_PEAK_DB: float = -1.5

    # --- Phase 5 & 6: Song Studio, SVC & Remastering Configuration ---
    STEM_SEPARATION_MODEL: str = "htdemucs"
    STEM_SEPARATION_DEVICE: str = "auto"
    STEM_SEPARATION_FAST_MODE: bool = False
    SONG_STUDIO_DIR: Path = Path("./data/song_studio")
    VOCAL_DEREVERB_STRENGTH: float = 0.50
    SONG_PITCH_EXTRACTOR: str = "rmvpe"
    SONG_SVC_DEFAULT_TIER: str = "auto"              # "auto", "tier3", "tier2"
    SONG_CHUNK_MAX_DURATION_SEC: float = 15.0        # Chunk length for long singing (seconds)
    SONG_CHUNK_OVERLAP_SEC: float = 0.25             # Equal-power crossfade overlap
    SONG_AUTOTUNE_STRENGTH: float = 0.70             # Default scale auto-tune strength
    SONG_SIDECHAIN_DUCK_DB: float = 2.0              # Vocal mid pocket ducking
    SONG_MASTER_TARGET_LUFS: float = -14.0           # YouTube standard (-14 LUFS)
    SONG_MASTER_TRUE_PEAK_DB: float = -1.0           # True peak <= -1.0 dBTP
    SONG_QUALITY_SIMILARITY_GATE: float = 0.85       # Biometric likeness target (>= 0.85)
    SONG_OCTAVE_ERROR_TOLERANCE_HZ: float = 12.0     # Pitch tracking discrepancy tolerance

    # --- Cloud Voice Engine (hosted inference; no local model weights) ---
    # fal.ai key (paid, pay-per-use, dedicated warm GPUs). Server-side only — never sent to the browser.
    FAL_KEY: str = Field(default="", description="fal.ai API key for hosted Qwen3-TTS / Chatterbox")
    # Comma-separated provider preference. 'fal' = paid low-latency API, 'hf_space' = official
    # Hugging Face Spaces on ZeroGPU (free, quota-limited, can queue). Missing keys are skipped.
    CLOUD_PROVIDER_ORDER: str = "fal,hf_space,hf_space_free"
    CLOUD_DIR: Path = Path("./data/cloud")
    CLOUD_REQUEST_TIMEOUT_S: float = 180.0       # per-chunk inference timeout
    CLOUD_MAX_RETRIES: int = 1                   # retries per provider before falling back
    CLOUD_PROVIDER_COOLDOWN_S: float = 600.0     # circuit-breaker pause after quota/outage errors
    CLOUD_MAX_TEXT_CHARS: int = 5000             # per generation request
    CLOUD_DAILY_CHAR_LIMIT: int = 20000          # per user per UTC day (usage limit)
    CLOUD_MAX_CONCURRENT_JOBS: int = 2           # global in-process generation workers
    CLOUD_CACHE_ENABLED: bool = True             # reuse identical chunk generations
    CLOUD_REFERENCE_MAX_SECONDS: float = 15.0    # trimmed reference sent to providers

    # --- Rate Limiting ---
    RATE_LIMIT_DEFAULT: str = "100/minute"
    RATE_LIMIT_AUTH: str = "20/minute"

    def ensure_directories(self) -> None:
        """
        Creates all required data, upload, profile, export, checkpoint, and vector store directories
        if they do not already exist.
        """
        for directory in [
            self.DATA_DIR,
            self.UPLOADS_DIR,
            self.VOICE_PROFILES_DIR,
            self.EXPORTS_DIR,
            self.CHECKPOINTS_DIR,
            self.VECTOR_STORE_DIR,
            self.DOCUMENTS_DIR,
            self.RVC_MODELS_DIR,
            self.SONG_STUDIO_DIR,
            self.CLOUD_DIR,
        ]:
            directory.mkdir(parents=True, exist_ok=True)

    @property
    def is_production(self) -> bool:
        return self.APP_ENV == "production"

    @property
    def active_mastering_preset(self) -> MasterPreset:
        return MASTERING_PRESETS.get(
            self.DEFAULT_MASTERING_PRESET,
            MASTERING_PRESETS["youtube_voiceover"]
        )


# Global settings singleton
settings = Settings()
