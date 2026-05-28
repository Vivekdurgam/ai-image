from dataclasses import dataclass

import cv2
import numpy as np

from ..services.model_registry import model_registry
from ..utils.image_io import bgr_to_rgb


@dataclass(frozen=True)
class LandmarkPoint:
    x: float
    y: float
    z: float


class FaceLandmarkService:
    def extract(self, face_bgr: np.ndarray) -> list[LandmarkPoint]:
        best: list[LandmarkPoint] = []
        for candidate in self._landmark_candidates(face_bgr):
            points = self._extract_once(candidate)
            if len(points) >= 478:
                return points
            if len(points) >= 468:
                best = points
                continue
            if not best:
                best = points
        return best

    @staticmethod
    def _extract_once(face_bgr: np.ndarray) -> list[LandmarkPoint]:
        face_mesh = model_registry.face_mesh
        if face_mesh is None:
            return []

        rgb = bgr_to_rgb(face_bgr)
        result = face_mesh.process(rgb)
        if not result.multi_face_landmarks:
            return []
        return [
            LandmarkPoint(point.x, point.y, point.z)
            for point in result.multi_face_landmarks[0].landmark
        ]

    @staticmethod
    def _landmark_candidates(face_bgr: np.ndarray) -> list[np.ndarray]:
        if face_bgr.size == 0:
            return []
        candidates = [face_bgr]
        h, w = face_bgr.shape[:2]
        if min(h, w) < 256:
            scale = min(4.0, 256.0 / max(min(h, w), 1))
            candidates.append(
                np.ascontiguousarray(
                    cv2.resize(
                        face_bgr,
                        (max(1, int(w * scale)), max(1, int(h * scale))),
                        interpolation=cv2.INTER_LANCZOS4,
                    )
                )
            )
        return candidates

    @staticmethod
    def distance(points: list[LandmarkPoint], a: int, b: int) -> float:
        pa, pb = points[a], points[b]
        return float(((pa.x - pb.x) ** 2 + (pa.y - pb.y) ** 2) ** 0.5)

    @staticmethod
    def confidence(points: list[LandmarkPoint]) -> float:
        if len(points) >= 478:
            base = 0.90
        elif len(points) >= 468:
            base = 0.78
        else:
            return 0.0
        xs = np.array([point.x for point in points[:468]], dtype=np.float32)
        ys = np.array([point.y for point in points[:468]], dtype=np.float32)
        in_frame = float(np.mean((xs >= -0.05) & (xs <= 1.05) & (ys >= -0.05) & (ys <= 1.05)))
        spread = min(1.0, max(0.35, (float(xs.max() - xs.min()) + float(ys.max() - ys.min())) / 1.25))
        geometry_ok = FaceLandmarkService._geometry_validity(points)
        return round(float(np.clip(base * in_frame * spread * geometry_ok, 0.0, 0.96)), 2)

    @staticmethod
    def align_face(face_bgr: np.ndarray, points: list[LandmarkPoint], output_size: int | None = None) -> np.ndarray:
        if face_bgr.size == 0 or len(points) < 468:
            return face_bgr
        h, w = face_bgr.shape[:2]
        left_eye = np.array([points[33].x * w, points[33].y * h], dtype=np.float32)
        right_eye = np.array([points[263].x * w, points[263].y * h], dtype=np.float32)
        eye_center = ((left_eye + right_eye) / 2.0).astype(np.float32)
        angle = float(np.degrees(np.arctan2(right_eye[1] - left_eye[1], right_eye[0] - left_eye[0])))
        scale = 1.0
        matrix = cv2.getRotationMatrix2D(tuple(eye_center), angle, scale)
        aligned = cv2.warpAffine(
            face_bgr,
            matrix,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        if output_size is not None and min(aligned.shape[:2]) != output_size:
            aligned = cv2.resize(aligned, (output_size, output_size), interpolation=cv2.INTER_LANCZOS4)
        return np.ascontiguousarray(aligned)

    @staticmethod
    def _geometry_validity(points: list[LandmarkPoint]) -> float:
        if len(points) < 468:
            return 0.0
        left_eye = FaceLandmarkService.distance(points, 33, 133)
        right_eye = FaceLandmarkService.distance(points, 362, 263)
        face_width = FaceLandmarkService.distance(points, 234, 454)
        face_height = FaceLandmarkService.distance(points, 10, 152)
        if min(left_eye, right_eye, face_width, face_height) <= 1e-6:
            return 0.35
        eye_symmetry = 1.0 - min(0.45, abs(left_eye - right_eye) / max(left_eye, right_eye))
        aspect = face_height / max(face_width, 1e-6)
        aspect_quality = 1.0 if 0.85 <= aspect <= 2.30 else 0.62
        return float(np.clip(eye_symmetry * aspect_quality, 0.35, 1.0))
