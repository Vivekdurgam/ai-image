from pydantic import BaseModel, Field
from typing import Optional, List

class AttributeResult(BaseModel):
    value: str = Field(..., description="The predicted value or 'uncertain'")
    confidence: float = Field(..., description="Calibrated confidence score between 0.0 and 1.0")
    reliable: bool = Field(..., description="True if conditions permit reliable extraction")
    failure_reason: Optional[str] = Field(None, description="Explanation if reliable is False")

class QualityMetrics(BaseModel):
    yaw: float
    pitch: float
    roll: float
    blur_score: float
    lighting_score: float
    face_size: int
    glasses_detected: bool
    glasses_glare: float
    hair_visibility: float
    landmark_confidence: float

class AnalysisResponse(BaseModel):
    gender: AttributeResult
    skin_tone: AttributeResult
    face_shape: AttributeResult
    eye_color: AttributeResult
    eye_shape: AttributeResult
    hairstyle: AttributeResult
    beard: AttributeResult
    celebrity_similarity: AttributeResult
    notes: List[str] = Field(default_factory=list, description="Automated reasoning notes")
    quality_metrics: QualityMetrics
