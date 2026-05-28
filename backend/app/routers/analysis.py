from typing import Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from ..db.vector_store import FaceVectorStore
from ..db.session import get_db
from ..models.schemas import CelebrityReferenceResponse, FaceAnalysisResponse, RegisteredCelebrity
from ..services.analysis_pipeline import FaceAnalysisPipeline
from ..services.embeddings import FaceEmbeddingService
from ..utils.image_io import save_upload


router = APIRouter()


@router.post("/analyze-face", response_model=FaceAnalysisResponse, response_model_exclude_none=True)
async def analyze_face(
    file: UploadFile = File(...),
    debug: bool = False,
    db: Session = Depends(get_db),
) -> FaceAnalysisResponse:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Upload a valid image file.",
        )

    image_path = await save_upload(file)
    pipeline = FaceAnalysisPipeline(db)
    return pipeline.analyze(image_path, debug=debug)


@router.post("/celebrity-references", response_model=CelebrityReferenceResponse)
async def add_celebrity_reference(
    name: str = Form(...),
    category: Literal["actor", "actress"] = Form(...),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> CelebrityReferenceResponse:
    display_name = name.strip()
    if not display_name:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Celebrity name is required.")
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Upload a valid celebrity reference image.",
        )

    image_path = await save_upload(file)
    embedding = FaceEmbeddingService().embed(image_path)
    FaceVectorStore(db).add_embedding(
        embedding=embedding,
        image_path=str(image_path),
        confidence=None,
        subject_name=display_name,
        source="celebrity",
        celebrity_category=category,
    )
    return CelebrityReferenceResponse(
        name=display_name,
        category=category,
        message="Celebrity reference registered. Future analysis uploads can return this name as a similarity match.",
    )


@router.get("/celebrity-references", response_model=list[RegisteredCelebrity])
def list_celebrity_references(db: Session = Depends(get_db)) -> list[RegisteredCelebrity]:
    return [RegisteredCelebrity(**item) for item in FaceVectorStore(db).list_celebrities()]
