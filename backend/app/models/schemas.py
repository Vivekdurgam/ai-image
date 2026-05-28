from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    x1: int
    y1: int
    x2: int
    y2: int


class DetectionMetadata(BaseModel):
    confidence: float
    bounding_box: BoundingBox
    face_angle: str | None = None
    blur_score: float | None = None
    lighting_score: float | None = Field(default=None, ge=0, le=1)
    pose_score: float | None = Field(default=None, ge=0, le=1)
    visibility_score: float | None = Field(default=None, ge=0, le=1)
    landmark_confidence: float | None = Field(default=None, ge=0, le=1)
    yaw_score: float | None = None
    yaw: float | None = None
    pitch: float | None = None
    roll: float | None = None


class SimilarCelebrity(BaseModel):
    name: str
    category: str
    similarity: int = Field(ge=0, le=100)
    raw_cosine_similarity: float = Field(ge=-1, le=1)
    reference_images: int = Field(ge=1)


class CelebrityReferenceResponse(BaseModel):
    name: str
    category: str
    message: str


class RegisteredCelebrity(BaseModel):
    name: str
    category: str
    reference_images: int = Field(ge=1)


class FaceAnalysisResponse(BaseModel):
    gender: dict[str, float] | str | None
    gender_confidence: float | None = Field(default=None, ge=0, le=1)
    skin_tone: dict[str, float] | str | None
    skin_tone_confidence: float | None = Field(default=None, ge=0, le=1)
    face_shape: dict[str, float] | str | None
    jawline: str | None
    jawline_confidence: float | None = Field(default=None, ge=0, le=1)
    nose_shape: str | None
    nose_shape_confidence: float | None = Field(default=None, ge=0, le=1)
    eye_color: dict[str, float] | str | None
    eye_color_confidence: float | None = Field(default=None, ge=0, le=1)
    eye_shape: str | None
    eye_shape_confidence: float | None = Field(default=None, ge=0, le=1)
    eye_size: str | None
    eye_size_confidence: float | None = Field(default=None, ge=0, le=1)
    face_shape_confidence: float | None = Field(default=None, ge=0, le=1)
    geometry_reliability_score: float | None = Field(default=None, ge=0, le=1)
    eye_reliability: float | None = Field(default=None, ge=0, le=1)
    jaw_reliability: float | None = Field(default=None, ge=0, le=1)
    nose_reliability: float | None = Field(default=None, ge=0, le=1)
    hair_reliability: float | None = Field(default=None, ge=0, le=1)
    skin_tone_reliability: float | None = Field(default=None, ge=0, le=1)
    beard_style: str | None
    beard_style_confidence: float | None = Field(default=None, ge=0, le=1)
    hairstyle: dict[str, str | float] | str | None
    hairstyle_confidence: float | None = Field(default=None, ge=0, le=1)
    hair_color: str | None = None
    hair_color_confidence: float | None = Field(default=None, ge=0, le=1)
    accessories: dict[str, bool | float | str | None] = Field(default_factory=dict)
    attribute_logs: dict[str, list[str]] = Field(default_factory=dict)
    similar_celebrities: list[SimilarCelebrity]
    similarity_message: str | None = None
    analysis_notes: list[str] = Field(default_factory=list)
    embedding_id: int | None = None
    detection: DetectionMetadata | None = None
    profile_quality_score: int | None = Field(default=None, ge=0, le=100)
    image_quality_score: int | None = Field(default=None, ge=0, le=100)
    attribute_reliability_score: int | None = Field(default=None, ge=0, le=100)
    embedding_quality_score: int | None = Field(default=None, ge=0, le=100)
    profile_grade: str | None = None
