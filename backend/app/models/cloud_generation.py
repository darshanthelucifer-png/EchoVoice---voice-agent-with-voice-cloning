"""
Cloud Generation Model (backend/app/models/cloud_generation.py)
--------------------------------------------------------------
One row per hosted TTS generation: history, usage limits, cost tracking and
latency monitoring (time-to-first-audio, total time, per-provider attempts).
"""

from sqlalchemy import Column, String, Float, Integer, ForeignKey, Text, JSON, Boolean
from app.core.database import Base
from app.models.base import BaseModelMixin


class CloudGeneration(Base, BaseModelMixin):
    __tablename__ = "cloud_generations"

    user_id = Column(String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    voice_profile_id = Column(String(36), ForeignKey("voice_profiles.id", ondelete="SET NULL"), nullable=True, index=True)
    voice_name = Column(String(100), nullable=True)

    status = Column(String(20), nullable=False, index=True)  # QUEUED/RUNNING/COMPLETED/FAILED/CANCELLED
    text = Column(Text, nullable=False)
    char_count = Column(Integer, nullable=False, default=0)
    language = Column(String(10), nullable=False)
    emotion = Column(String(30), nullable=True)
    intensity = Column(Float, nullable=True)
    speed = Column(Float, nullable=True)
    pitch = Column(Float, nullable=True)

    model = Column(String(50), nullable=True)        # model(s) actually used
    provider = Column(String(80), nullable=True)     # host(s) actually used
    emotion_applied = Column(Boolean, nullable=True)

    chunks_total = Column(Integer, nullable=False, default=0)
    chunks_cached = Column(Integer, nullable=False, default=0)
    ttfa_ms = Column(Float, nullable=True)           # time to first playable chunk
    total_ms = Column(Float, nullable=True)
    audio_seconds = Column(Float, nullable=True)
    cost_usd = Column(Float, nullable=False, default=0.0)

    output_path = Column(String(500), nullable=True)
    error_message = Column(Text, nullable=True)
    details = Column(JSON, nullable=True)            # attempts, chunk metadata

    def __repr__(self) -> str:
        return f"<CloudGeneration id={self.id} status={self.status} model={self.model}>"
