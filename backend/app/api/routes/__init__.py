"""
API Routes Package (backend/app/api/routes/__init__.py)
-------------------------------------------------------
Exports all individual API routers.

Each router is imported defensively: a router whose optional native dependencies
(torch, scipy, faiss, ...) cannot load on this host is skipped with a logged warning
instead of preventing the whole API from starting. `ROUTER_IMPORT_ERRORS` records why.
"""

from importlib import import_module
from typing import Dict, List, Tuple

from fastapi import APIRouter

from app.core.logging import logger

_ROUTER_MODULES: List[Tuple[str, str]] = [
    ("auth_router", "app.api.routes.auth"),
    ("health_router", "app.api.routes.health"),
    ("cloud_voice_router", "app.api.routes.cloud_voice"),
    ("studio_router", "app.api.routes.studio"),
    ("voice_profiles_router", "app.api.routes.voice_profiles"),
    ("tts_router", "app.api.routes.tts"),
    ("tts_jobs_router", "app.api.routes.tts_jobs"),
    ("asr_router", "app.api.routes.asr"),
    ("rag_router", "app.api.routes.rag"),
    ("knowledge_router", "app.api.routes.knowledge"),
    ("chat_router", "app.api.routes.chat"),
    ("metrics_router", "app.api.routes.metrics"),
    ("ws_realtime_router", "app.api.routes.ws_realtime"),
    ("song_router", "app.api.routes.song"),
]

AVAILABLE_ROUTERS: Dict[str, APIRouter] = {}
ROUTER_IMPORT_ERRORS: Dict[str, str] = {}

for _name, _module in _ROUTER_MODULES:
    try:
        AVAILABLE_ROUTERS[_name] = import_module(_module).router
    except Exception as _exc:  # ImportError, OSError (DLL policy), etc.
        ROUTER_IMPORT_ERRORS[_name] = f"{type(_exc).__name__}: {_exc}"
        logger.warning(f"Router '{_name}' disabled — dependency failed to load: {_exc}")

globals().update(AVAILABLE_ROUTERS)

__all__ = ["AVAILABLE_ROUTERS", "ROUTER_IMPORT_ERRORS", *AVAILABLE_ROUTERS.keys()]
