from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from fastapi import HTTPException, status

from ..models.schemas import BoundingBox, DetectionMetadata
from ..services.model_registry import model_registry
from ..utils.image_io import clamp_crop


@dataclass
class DetectedFace:
    crop: np.ndarray
    box: tuple[int, int, int, int]
    confidence: float
    face_count: int = 1
    blur_score: float | None = None
    face_angle: str | None = None
    landmark_confidence: float | None = None
    lighting_score: float | None = None
    pose_score: float | None = None
    visibility_score: float | None = None
    yaw_score: float | None = None
    yaw: float | None = None
    pitch: float | None = None
    roll: float | None = None

    @property
    def metadata(self) -> DetectionMetadata:
        x1, y1, x2, y2 = self.box
        return DetectionMetadata(
            confidence=round(self.confidence, 4),
            bounding_box=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
            face_angle=self.face_angle,
            blur_score=round(self.blur_score, 2) if self.blur_score is not None else None,
            lighting_score=round(self.lighting_score, 2) if self.lighting_score is not None else None,
            pose_score=round(self.pose_score, 2) if self.pose_score is not None else None,
            visibility_score=round(self.visibility_score, 2) if self.visibility_score is not None else None,
            landmark_confidence=round(self.landmark_confidence, 2) if self.landmark_confidence is not None else None,
            yaw_score=round(self.yaw_score, 3) if self.yaw_score is not None else None,
            yaw=round(self.yaw, 2) if self.yaw is not None else None,
            pitch=round(self.pitch, 2) if self.pitch is not None else None,
            roll=round(self.roll, 2) if self.roll is not None else None,
        )


class FaceDetector:
    def detect_primary_face(self, image_path: Path, image: np.ndarray) -> DetectedFace:
        for scaled, scale in self._detection_scales(image):
            scrfd_fallback = self._detect_with_scrfd(scaled, scale, image)
            if scrfd_fallback is not None:
                return scrfd_fallback

        faces = self._detect_with_retinaface(image_path, image)
        if not isinstance(faces, dict) or not faces:
            for scaled, scale in self._detection_scales(image):
                insightface_fallback = self._detect_with_insightface(scaled, scale, image)
                if insightface_fallback is not None:
                    return insightface_fallback
            mediapipe_fallback = self._detect_with_mediapipe(image)
            if mediapipe_fallback is not None:
                return mediapipe_fallback
            fallback = self._detect_with_haar(image)
            if fallback is not None:
                return fallback
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="No human face detected.")

        best = max(faces.values(), key=lambda item: item.get("score", 0.0))
        x1, y1, x2, y2 = [int(v) for v in best["facial_area"]]
        crop = clamp_crop(image, (x1, y1, x2, y2), padding=0.22)
        if crop.size == 0:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Detected face crop is invalid.")
        return DetectedFace(crop=crop, box=(x1, y1, x2, y2), confidence=float(best.get("score", 0.0)), face_count=len(faces))

    @staticmethod
    def _detection_scales(image: np.ndarray) -> list[tuple[np.ndarray, float]]:
        h, w = image.shape[:2]
        scales = [1.0]
        if min(h, w) < 900:
            scales.append(1.35)
        if min(h, w) < 620:
            scales.append(1.75)
        output = []
        for scale in scales:
            if scale == 1.0:
                output.append((image, scale))
                continue
            resized = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
            output.append((resized, scale))
        return output

    @staticmethod
    def _rescale_box(box: tuple[int, int, int, int], scale: float) -> tuple[int, int, int, int]:
        if scale == 1.0:
            return box
        return tuple(int(round(value / scale)) for value in box)

    @staticmethod
    def _detect_with_scrfd(
        image: np.ndarray,
        scale: float = 1.0,
        original_image: np.ndarray | None = None,
    ) -> DetectedFace | None:
        try:
            faces = model_registry.scrfd.get(image)
        except Exception:
            return None
        if not faces:
            return None
        face = max(faces, key=lambda item: float((item.bbox[2] - item.bbox[0]) * (item.bbox[3] - item.bbox[1])))
        scaled_box = tuple([int(v) for v in face.bbox])
        x1, y1, x2, y2 = FaceDetector._rescale_box(scaled_box, scale)
        original = original_image if original_image is not None else image
        crop = clamp_crop(original, (x1, y1, x2, y2), padding=0.30)
        if crop.size == 0:
            return None
        confidence = float(getattr(face, "det_score", 0.74) or 0.74)
        return DetectedFace(crop=crop, box=(x1, y1, x2, y2), confidence=confidence, face_count=len(faces))

    @staticmethod
    def _detect_with_retinaface(image_path: Path, image: np.ndarray) -> dict | None:
        try:
            faces = model_registry.retinaface.detect_faces(image, threshold=0.72)
            if isinstance(faces, dict) and faces:
                return faces
        except Exception:
            pass
        try:
            return model_registry.retinaface.detect_faces(str(image_path), threshold=0.72)
        except TypeError:
            return model_registry.retinaface.detect_faces(str(image_path))

    def _detect_with_haar(self, image: np.ndarray) -> DetectedFace | None:
        gray = cv2.equalizeHist(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        cascades = [
            "haarcascade_frontalface_default.xml",
            "haarcascade_frontalface_alt2.xml",
            "haarcascade_profileface.xml",
        ]
        candidates = []
        for cascade_name in cascades:
            classifier = cv2.CascadeClassifier(cv2.data.haarcascades + cascade_name)
            faces = classifier.detectMultiScale(gray, scaleFactor=1.04, minNeighbors=3, minSize=(32, 32))
            candidates.extend(faces)

        if not candidates:
            return None

        x, y, w, h = max(candidates, key=lambda item: item[2] * item[3])
        box = (int(x), int(y), int(x + w), int(y + h))
        crop = clamp_crop(image, box, padding=0.32)
        if crop.size == 0:
            return None
        return DetectedFace(crop=crop, box=box, confidence=0.75)

    @staticmethod
    def _detect_with_insightface(
        image: np.ndarray,
        scale: float = 1.0,
        original_image: np.ndarray | None = None,
    ) -> DetectedFace | None:
        try:
            faces = model_registry.insightface.get(image)
        except Exception:
            return None
        if not faces:
            return None
        face = max(faces, key=lambda item: float((item.bbox[2] - item.bbox[0]) * (item.bbox[3] - item.bbox[1])))
        scaled_box = tuple([int(v) for v in face.bbox])
        x1, y1, x2, y2 = FaceDetector._rescale_box(scaled_box, scale)
        original = original_image if original_image is not None else image
        crop = clamp_crop(original, (x1, y1, x2, y2), padding=0.30)
        if crop.size == 0:
            return None
        confidence = float(getattr(face, "det_score", 0.72) or 0.72)
        return DetectedFace(crop=crop, box=(x1, y1, x2, y2), confidence=confidence, face_count=len(faces))

    @staticmethod
    def _detect_with_mediapipe(image: np.ndarray) -> DetectedFace | None:
        detector = None
        try:
            import mediapipe as mp
            from ..utils.image_io import bgr_to_rgb

            detector = mp.solutions.face_detection.FaceDetection(
                model_selection=1,
                min_detection_confidence=0.35,
            )
            result = detector.process(bgr_to_rgb(image))
        except Exception:
            return None
        finally:
            try:
                detector.close()
            except Exception:
                pass

        detections = getattr(result, "detections", None)
        if not detections:
            return None
        h, w = image.shape[:2]
        best = max(detections, key=lambda item: float(item.score[0]) if item.score else 0.0)
        box = best.location_data.relative_bounding_box
        x1 = int(max(0, box.xmin * w))
        y1 = int(max(0, box.ymin * h))
        x2 = int(min(w, (box.xmin + box.width) * w))
        y2 = int(min(h, (box.ymin + box.height) * h))
        crop = clamp_crop(image, (x1, y1, x2, y2), padding=0.32)
        if crop.size == 0:
            return None
        confidence = float(best.score[0]) if best.score else 0.68
        return DetectedFace(crop=crop, box=(x1, y1, x2, y2), confidence=confidence, face_count=len(detections))
