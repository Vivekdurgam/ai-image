from sqlalchemy import text
from sqlalchemy.orm import Session

from ..db.tables import FaceEmbedding


class FaceVectorStore:
    RESEMBLANCE_FLOOR = 0.20
    STRONG_RESEMBLANCE = 0.65

    def __init__(self, db: Session):
        self.db = db

    def add_embedding(
        self,
        embedding: list[float],
        image_path: str | None,
        confidence: float | None,
        subject_name: str | None = None,
        source: str = "upload",
        celebrity_category: str | None = None,
    ) -> FaceEmbedding:
        record = FaceEmbedding(
            subject_name=subject_name,
            celebrity_category=celebrity_category,
            image_path=image_path,
            detection_confidence=confidence,
            embedding=embedding,
            source=source,
        )
        self.db.add(record)
        self.db.commit()
        self.db.refresh(record)
        return record

    def list_celebrities(self) -> list[dict[str, int | str]]:
        query = text(
            """
            SELECT subject_name, celebrity_category, COUNT(*) AS reference_images
            FROM face_embeddings
            WHERE source = 'celebrity'
              AND celebrity_category IN ('actor', 'actress')
              AND subject_name IS NOT NULL
            GROUP BY subject_name, celebrity_category
            ORDER BY celebrity_category, subject_name
            """
        )
        return [
            {
                "name": row["subject_name"],
                "category": row["celebrity_category"],
                "reference_images": int(row["reference_images"]),
            }
            for row in self.db.execute(query).mappings().all()
        ]

    def search_celebrities(self, embedding: list[float], limit: int = 5) -> list[dict[str, float | int | str]]:
        query = text(
            """
            SELECT subject_name,
                   celebrity_category,
                   COUNT(*) AS reference_images,
                   MAX(1 - (embedding <=> CAST(:embedding AS vector))) AS raw_similarity
            FROM face_embeddings
            WHERE source = 'celebrity'
              AND celebrity_category IN ('actor', 'actress')
              AND subject_name IS NOT NULL
            GROUP BY subject_name, celebrity_category
            ORDER BY raw_similarity DESC
            LIMIT :limit
            """
        )
        rows = self.db.execute(query, {"embedding": str(embedding), "limit": limit}).mappings().all()
        matches = []
        for row in rows:
            raw_similarity = float(row["raw_similarity"])
            similarity = self._resemblance_percentage(raw_similarity)
            if similarity == 0:
                continue
            matches.append(
                {
                    "name": row["subject_name"],
                    "category": row["celebrity_category"],
                    "similarity": similarity,
                    "raw_cosine_similarity": round(max(-1.0, min(1.0, raw_similarity)), 4),
                    "reference_images": int(row["reference_images"]),
                }
            )
        return matches

    @classmethod
    def _resemblance_percentage(cls, raw_similarity: float) -> int:
        calibrated = (raw_similarity - cls.RESEMBLANCE_FLOOR) / (
            cls.STRONG_RESEMBLANCE - cls.RESEMBLANCE_FLOOR
        )
        return max(0, min(100, round(calibrated * 100)))
