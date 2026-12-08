"""Shared resource limits and explicit inference failure types."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SafetyLimits:
    max_upload_bytes: int = 7 * 1024 * 1024
    max_image_pixels: int = 8_000_000
    max_pending_inferences: int = 4
    queue_timeout_seconds: float = 5.0
    inference_timeout_seconds: float = 60.0
    llm_timeout_seconds: float = 15.0
    max_frame_age_seconds: float = 5.0
    max_websocket_clients: int = 16
    max_http_requests: int = 16
    ocr_min_confidence: float = 0.8
    max_cached_audio_entries: int = 16
    max_cached_audio_bytes: int = 8 * 1024 * 1024


LIMITS = SafetyLimits()


class InferenceBusy(RuntimeError):
    """The bounded inference queue is full or its wait budget expired."""


class InferenceTimeout(RuntimeError):
    """A worker exceeded the response deadline; it still owns its slot."""


class StaleFrameError(RuntimeError):
    """A live frame expired or was superseded before inference started."""
