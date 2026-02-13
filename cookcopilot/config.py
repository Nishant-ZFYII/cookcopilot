"""Application settings loaded from environment variables."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _to_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _to_int(value: str | None, default: int) -> int:
    try:
        return int(value) if value is not None else default
    except ValueError:
        return default


def _to_float(value: str | None, default: float) -> float:
    try:
        return float(value) if value is not None else default
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Typed environment-backed settings."""

    roboflow_api_key: str | None = os.getenv("ROBOFLOW_API_KEY")
    roboflow_model_id: str = os.getenv(
        "ROBOFLOW_MODEL_ID", os.getenv("MODEL_ID", "yolov8n-640")
    )
    video_path: str = os.getenv("VIDEO_PATH", "data/raw_videos/youtube_test.mp4")
    output_video_path: str = os.getenv(
        "OUTPUT_VIDEO_PATH", "data/derived/detections/smoke_annotated.mp4"
    )
    output_log_path: str = os.getenv(
        "OUTPUT_LOG_PATH", "data/derived/detections/smoke_log.jsonl"
    )
    display: bool = _to_bool(os.getenv("DISPLAY"), True)
    confidence: float = _to_float(os.getenv("CONFIDENCE"), 0.4)
    iou_threshold: float = _to_float(os.getenv("IOU_THRESHOLD"), 0.5)
    max_frames: int = _to_int(os.getenv("MAX_FRAMES"), 0)
    stride: int = max(_to_int(os.getenv("STRIDE"), 1), 1)

    hf_token: str | None = os.getenv("HF_TOKEN")
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")

    @property
    def model_id(self) -> str:
        """Backward-compatible alias for older config key names."""
        return self.roboflow_model_id


settings = Settings()
