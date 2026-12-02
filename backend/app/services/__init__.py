"""
Services Package Initialization (backend/app/services/__init__.py)
------------------------------------------------------------------
Exports are resolved lazily (PEP 562) so importing one service (e.g. auth) does not
drag in heavy optional stacks (scipy/torch audio pipelines) used by other services.
"""

from importlib import import_module
from typing import Any

_EXPORTS = {
    "BaseService": "app.services.base",
    "AuthService": "app.services.auth_service",
    "auth_service": "app.services.auth_service",
    "AudioService": "app.services.audio_service",
    "audio_service": "app.services.audio_service",
    "TTSService": "app.services.tts_service",
    "tts_service": "app.services.tts_service",
    "VoiceProfileService": "app.services.voice_profile_service",
    "voice_profile_service": "app.services.voice_profile_service",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        return getattr(import_module(_EXPORTS[name]), name)
    raise AttributeError(f"module 'app.services' has no attribute {name!r}")
