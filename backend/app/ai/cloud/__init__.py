"""
EchoVoice Cloud Voice Engine (backend/app/ai/cloud)
--------------------------------------------------
Hosted voice cloning + multilingual TTS. No model weights are downloaded locally:
inference runs on remote GPUs (fal.ai, Hugging Face ZeroGPU Spaces).
"""

from app.ai.cloud.catalog import MODELS, LANGUAGES, EMOTIONS, route_models
from app.ai.cloud.manager import cloud_manager

__all__ = ["MODELS", "LANGUAGES", "EMOTIONS", "route_models", "cloud_manager"]
