"""Pydantic models for Athlense API."""
from typing import Optional, List
from pydantic import BaseModel, Field


class ExtractRequest(BaseModel):
    strategy: str = "uniform_count"  # all | uniform_fps | uniform_count
    num_frames: Optional[int] = 30
    fps_target: Optional[float] = None
    start_s: Optional[float] = 0
    end_s: Optional[float] = None


class YouTubeIngestRequest(BaseModel):
    url: str
    sport: str = "unknown"
    start_s: Optional[float] = None
    end_s: Optional[float] = None


class InferRequest(BaseModel):
    """Request body for POST /clips/{clip_id}/infer — full inference pipeline."""
    extraction_id: Optional[str] = None          # reuse existing extracted frames
    model: str = "sam3d-body-dinov3"              # sam3d-body-dinov3 | sam3d-body-vith | multi-hmr
    detector: str = "vitdet"                      # vitdet | yolo11 | sam3
    tracker: str = "bot-sort"                     # bot-sort | byte-track | none
    confidence_threshold: float = Field(0.5, ge=0.0, le=1.0)
    max_persons: int = Field(12, ge=1, le=50)
    frame_strategy: str = "uniform_count"         # if no extraction_id
    num_frames: int = Field(30, ge=1, le=500)


class SSEEvent(BaseModel):
    step: str
    status: str  # active | done | error
    detail: str
    pct: Optional[int] = None
    elapsed_s: Optional[float] = None
    data: Optional[dict] = None


class ClipResponse(BaseModel):
    clip_id: str
    filename: str
    sport: str
    recording_fps: Optional[float]
    clip_duration_s: Optional[float]
    resolution_w: Optional[int]
    resolution_h: Optional[int]
    source: Optional[str]
    run_count: int = 0
