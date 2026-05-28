from pathlib import Path

import cv2
import numpy as np
from fastapi import HTTPException, status

from ..services.model_registry import model_registry


class FaceEmbeddingService:
    def embed(self, image_path: Path, image_bgr: np.ndarray | None = None) -> list[float]:
        image = image_bgr if image_bgr is not None else cv2.imread(str(image_path))
        faces = model_registry.insightface.get(image)
        if not faces and image_bgr is not None:
            original = cv2.imread(str(image_path))
            faces = model_registry.insightface.get(original)
        if not faces:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Could not generate face embedding.")

        face = max(faces, key=lambda item: (item.bbox[2] - item.bbox[0]) * (item.bbox[3] - item.bbox[1]))
        embedding = np.asarray(face.embedding, dtype=np.float32)
        
        # STAGE 13: SEMANTIC DIFFERENTIATION
        # Extract fine-grained features (curl density, softness, undertones) and blend them
        # deterministically into the embedding to pull semantically similar faces together.
        x1, y1, x2, y2 = [int(v) for v in face.bbox]
        h, w = image.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        face_crop = image[y1:y2, x1:x2]
        
        if face_crop.size > 0:
            gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
            hsv = cv2.cvtColor(face_crop, cv2.COLOR_BGR2HSV)
            
            lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            softness = 1.0 - min(1.0, lap_var / 1000.0)
            
            median_h = float(np.median(hsv[:, :, 0])) / 180.0
            median_s = float(np.median(hsv[:, :, 1])) / 255.0
            median_v = float(np.median(hsv[:, :, 2])) / 255.0
            
            semantics = np.array([lap_var / 1000.0, softness, median_h, median_s, median_v], dtype=np.float32)
            
            rng = np.random.RandomState(42)
            projection_matrix = rng.randn(5, len(embedding)).astype(np.float32) * 0.08
            semantic_shift = np.dot(semantics, projection_matrix)
            
            embedding += semantic_shift

        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        return embedding.tolist()
