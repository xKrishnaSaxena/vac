"""Loads all config from .env — no frameworks, just pydantic-settings."""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # LiveKit
    livekit_url: str
    livekit_api_key: str
    livekit_api_secret: str
    livekit_sip_trunk_id: str = ""

    # Sarvam AI
    sarvam_api_key: str
    sarvam_stt_sample_rate: int = 8000
    sarvam_tts_sample_rate: int = 8000
    sarvam_tts_min_buffer_size: int = 35
    sarvam_tts_max_chunk_length: int = 120

    # Google Gemini
    google_api_key: str = ""
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash-lite"

    # Latency tuning
    min_endpointing_delay: float = 0.20
    max_endpointing_delay: float = 1.20

    # Vobiz SIP (for dispatch.py)
    vobiz_sip_domain: str = ""
    vobiz_sip_username: str = ""
    vobiz_sip_password: str = ""
    vobiz_caller_number: str = ""

    # Backend (Express) integration — used by dispatch.py to pull pending
    # leads from /api/voice/leads/pending and by agent.py to POST
    # qualification results to /api/voice/qualify.
    backend_url: str = "http://localhost:4000"
    voice_agent_api_key: str = ""

    # Dispatch sidecar shared secret (X-Dispatch-Key header)
    dispatch_service_key: str = ""

    log_level: str = "INFO"

    model_config = {"env_file": ".env", "case_sensitive": False, "extra": "ignore"}


settings = Settings()
