from pathlib import Path

from ..db.session import SessionLocal, create_db_and_tables
from ..db.tables import FaceEmbedding
from ..db.vector_store import FaceVectorStore
from ..services.embeddings import FaceEmbeddingService


CATEGORY_DIRECTORIES = {"actors": "actor", "actresses": "actress"}


def seed_celebrity_directory(directory: str = "backend/app/embeddings/celebrities") -> None:
    create_db_and_tables()
    image_dir = Path(directory)
    for folder_name in CATEGORY_DIRECTORIES:
        (image_dir / folder_name).mkdir(parents=True, exist_ok=True)

    embedder = FaceEmbeddingService()
    with SessionLocal() as db:
        store = FaceVectorStore(db)
        for folder_name, category in CATEGORY_DIRECTORIES.items():
            for image_path in (image_dir / folder_name).glob("*"):
                if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                    continue
                name = image_path.stem.replace("_", " ").title()
                db.query(FaceEmbedding).filter_by(
                    subject_name=name, source="celebrity", celebrity_category=category
                ).delete()
                embedding = embedder.embed(image_path)
                store.add_embedding(
                    embedding=embedding,
                    image_path=str(image_path),
                    confidence=None,
                    subject_name=name,
                    source="celebrity",
                    celebrity_category=category,
                )
                print(f"Seeded {category}: {name}")


if __name__ == "__main__":
    seed_celebrity_directory()
