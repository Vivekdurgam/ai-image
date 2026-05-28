from pgvector.sqlalchemy import Vector
from sqlalchemy import Column, DateTime, Float, Integer, String, func

from ..db.session import Base


class FaceEmbedding(Base):
    __tablename__ = "face_embeddings"

    id = Column(Integer, primary_key=True, index=True)
    subject_name = Column(String(255), nullable=True, index=True)
    celebrity_category = Column(String(16), nullable=True, index=True)
    image_path = Column(String(1024), nullable=True)
    source = Column(String(50), nullable=False, default="upload", index=True)
    detection_confidence = Column(Float, nullable=True)
    embedding = Column(Vector(512), nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
