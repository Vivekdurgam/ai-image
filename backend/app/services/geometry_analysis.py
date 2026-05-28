import cv2
import numpy as np

from ..services.landmarks import FaceLandmarkService, LandmarkPoint


class GeometryAnalyzer:
    def __init__(self) -> None:
        self.landmarks = FaceLandmarkService()

    def analyze(
        self,
        points: list[LandmarkPoint],
        image_shape: tuple[int, int] | None = None,
        face_bgr=None,
        accessories: dict[str, bool | float | str | None] | None = None,
    ) -> dict[str, dict[str, float] | str | None]:
        if accessories is None:
            accessories = {}
        if len(points) < 468:
            return {
                "face_shape": "unavailable",
                "jawline": "unavailable",
                "nose_shape": "unavailable",
                "eye_shape": "unavailable",
                "eye_size": "unavailable",
                "face_shape_confidence": 0.0,
                "jawline_confidence": 0.0,
                "nose_shape_confidence": 0.0,
                "eye_shape_confidence": 0.0,
                "eye_size_confidence": 0.0,
            }

        d = self._distance_for_shape(image_shape)
        face_width = d(points, 234, 454)
        face_height = d(points, 10, 152)
        forehead_width = d(points, 54, 284)
        cheek_width = face_width
        jaw_width = d(points, 172, 397)
        chin_width = d(points, 136, 365)
        nose_width  = d(points, 98, 327)
        nose_length = d(points, 6, 2)
        # Nose tip projection proxy: distance from nose bridge midpoint to tip
        nose_bridge_mid = d(points, 168, 6)  # Bridge midpoint to root
        nose_tip_proj   = float(np.clip(nose_bridge_mid / max(nose_length, 1e-6), 0.0, 1.0))
        left_eye_width  = d(points, 33, 133)
        left_eye_height = (d(points, 159, 145) + d(points, 158, 153)) / 2
        right_eye_width = d(points, 362, 263)
        right_eye_height = (d(points, 386, 374) + d(points, 385, 380)) / 2
        eye_width  = (left_eye_width  + right_eye_width)  / 2
        eye_height = (left_eye_height + right_eye_height) / 2
        # Inter-ocular distance: inner canthus to inner canthus
        inter_ocular_dist = d(points, 133, 362)  # Right inner to left inner
        eyelid_openness   = self._eyelid_openness(points, d)
        jaw_edge_score = self._jaw_edge_score(face_bgr, points) if face_bgr is not None else 0.0
        jaw_angle_score = self._jaw_angle_score(points)
        contour_slope = self._contour_slope_score(points)
        pose_offset = self._nose_center_offset(points)
        pose = self.pose_estimate(points)
        smile_score = self._smile_score(points, d)
        
        # Expression & Occlusion Checks (EAR asymmetry)
        symmetry_difference, min_ear = self._detect_eye_asymmetry(points, d)
        
        # LANDMARK RELIABILITY ENGINE
        # Base pose reliability
        pose_reliability = max(0.0, 1.0 - pose_offset * 1.5)
        
        # FEATURE RELIABILITIES
        eye_visibility = 1.0
        if face_bgr is not None and len(points) >= 468:
             h_img, w_img = face_bgr.shape[:2]
             ly, ry = int(points[33].y * h_img), int(points[263].y * h_img)
             lx, rx = int(points[33].x * w_img), int(points[263].x * w_img)
             y1 = max(0, min(ly, ry) - int(h_img * 0.05))
             y2 = min(h_img, max(ly, ry) + int(h_img * 0.05))
             x1 = max(0, lx - int(w_img * 0.05))
             x2 = min(w_img, rx + int(w_img * 0.05))
             eye_region = face_bgr[y1:y2, x1:x2]
             if eye_region.size > 0:
                  hsv = cv2.cvtColor(eye_region, cv2.COLOR_BGR2HSV)
                  dark_ratio = float(np.mean(hsv[:, :, 2] < 35))
                  eye_visibility = max(0.0, 1.0 - dark_ratio * 1.5)

        has_glasses = float(accessories.get("glasses", 0.0)) > 0.40 or accessories.get("sunglasses", 0.0) > 0.35
        eye_reliability = pose_reliability - (0.40 if has_glasses else 0.0) - max(0.0, symmetry_difference - 0.15) * 1.5
        eye_reliability = round(float(np.clip(eye_reliability * eye_visibility, 0.0, 1.0)), 2)
        
        nose_reliability = round(float(np.clip(pose_reliability - abs(pose["pitch"]) / 80.0, 0.0, 1.0)), 2)
        
        jaw_reliability = round(float(np.clip(pose_reliability - max(0.0, smile_score - 0.35) * 0.5, 0.0, 1.0)), 2)
        
        geometry_reliability_score = round(float(np.mean([eye_reliability, nose_reliability, jaw_reliability])), 2)

        face_confidence = self._shape_confidence(pose_offset, smile_score, face_width, jaw_width, chin_width)
        jaw_confidence = self._jawline_confidence(pose_offset, smile_score, jaw_edge_score, jaw_angle_score)

        face_shape = self._face_shape(face_width, face_height, forehead_width, cheek_width, jaw_width, chin_width, contour_slope)
        jawline = self._jawline(jaw_width, cheek_width, chin_width, face_height, jaw_edge_score, jaw_angle_score, contour_slope, smile_score)
        nose_shape = self._nose_shape(nose_width, nose_length, nose_tip_proj)
        
        eye_shape = self._eye_shape(eye_width, eye_height, eyelid_openness,
                                    inter_ocular=inter_ocular_dist, face_width=face_width)
        # ANTI-UNCERTAIN: Always return the nearest stable geometric category.
        # Never output "uncertain" — reduce confidence instead.
        if eye_reliability < 0.35:
             # LOW VISIBILITY: Keep the geometric ratio output but cap confidence very low
             eye_reliability = min(eye_reliability, 0.30)
        else:
             # CONSERVATIVE EYE SHAPE ENGINE: Suppress under expression, asymmetry, and tilt
             yaw_pitch_tilt = abs(pose["yaw"]) + abs(pose["pitch"])
             is_heavily_angled = yaw_pitch_tilt > 15
             is_smiling = smile_score > 0.25
             is_asymmetric = symmetry_difference > 0.12
             is_compressed = min_ear < 0.22
             if is_heavily_angled or is_smiling or is_asymmetric or is_compressed:
                  eye_reliability = min(eye_reliability, 0.40)
                  
        eye_size = self._eye_size(eye_width, face_width)
        
        # FAILSAFE PRODUCTION LOGIC: Degrade gracefully on low reliability
        if geometry_reliability_score < 0.45:
             face_confidence = min(face_confidence, 0.40)
             
        if jaw_reliability < 0.45:
             jaw_confidence = min(jaw_confidence, 0.40)
             
        return {
            "face_shape": face_shape,
            "jawline": jawline,
            "nose_shape": nose_shape,
            "eye_shape": eye_shape,
            "eye_size": eye_size,
            "face_shape_confidence": face_confidence,
            "jawline_confidence": jaw_confidence,
            "nose_shape_confidence": min(self._feature_confidence(pose_offset, smile_score, 0.72), face_confidence if nose_reliability < 0.60 else 1.0),
            "eye_shape_confidence": min(self._feature_confidence(pose_offset, smile_score, 0.76), face_confidence if eye_reliability < 0.60 else 1.0),
            "eye_size_confidence": min(self._feature_confidence(pose_offset, smile_score, 0.80), face_confidence if eye_reliability < 0.60 else 1.0),
            "geometry_reliability_score": geometry_reliability_score,
            "eye_reliability": eye_reliability,
            "jaw_reliability": jaw_reliability,
            "nose_reliability": nose_reliability,
            "yaw": pose["yaw"],
            "pitch": pose["pitch"],
            "roll": pose["roll"],
        }

    @staticmethod
    def has_reliable_frontal_pose(points: list[LandmarkPoint]) -> bool:
        return abs(GeometryAnalyzer.pose_estimate(points)["yaw"]) < 8 if len(points) >= 468 else False

    @staticmethod
    def has_usable_frontal_pose(points: list[LandmarkPoint]) -> bool:
        return GeometryAnalyzer._nose_center_offset(points) <= 0.30

    @staticmethod
    def _nose_center_offset(points: list[LandmarkPoint]) -> float:
        if len(points) < 468:
            return 1.0
        left = points[234].x
        right = points[454].x
        width = max(right - left, 1e-6)
        nose_position = (points[1].x - left) / width
        return abs(nose_position - 0.5)

    @staticmethod
    def pose_label(points: list[LandmarkPoint]) -> str | None:
        if len(points) < 468:
            return None
        yaw = abs(GeometryAnalyzer.pose_estimate(points)["yaw"])
        if yaw < 8:
            return "front-facing"
        if yaw < 18:
            return "mild angle"
        if yaw <= 30:
            return "moderate side angle"
        return "strong side angle"

    @staticmethod
    def pose_estimate(points: list[LandmarkPoint]) -> dict[str, float]:
        if len(points) < 468:
            return {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}
        left = points[234]
        right = points[454]
        nose = points[1]
        chin = points[152]
        brow = points[10]
        face_width = max(right.x - left.x, 1e-6)
        face_height = max(chin.y - brow.y, 1e-6)
        nose_center = ((nose.x - left.x) / face_width) - 0.5
        yaw = float(np.clip(nose_center * 70.0, -45.0, 45.0))
        vertical_nose = ((nose.y - brow.y) / face_height) - 0.43
        pitch = float(np.clip(vertical_nose * 80.0, -35.0, 35.0))
        left_eye = points[33]
        right_eye = points[263]
        roll = float(np.degrees(np.arctan2(right_eye.y - left_eye.y, right_eye.x - left_eye.x)))
        return {"yaw": yaw, "pitch": pitch, "roll": roll}

    @staticmethod
    def _roll_score(points: list[LandmarkPoint]) -> float:
        if len(points) < 468:
            return 1.0
        left_eye = points[33]
        right_eye = points[263]
        return abs(float(np.arctan2(right_eye.y - left_eye.y, right_eye.x - left_eye.x))) / np.pi

    @staticmethod
    def _distance_for_shape(image_shape: tuple[int, int] | None):
        if not image_shape:
            return FaceLandmarkService.distance
        height, width = image_shape
        y_scale = height / max(width, 1)

        def distance(points: list[LandmarkPoint], a: int, b: int) -> float:
            pa, pb = points[a], points[b]
            return float(((pa.x - pb.x) ** 2 + ((pa.y - pb.y) * y_scale) ** 2) ** 0.5)

        return distance

    @staticmethod
    def _face_shape(
        face_width: float,
        face_height: float,
        forehead: float,
        cheek: float,
        jaw: float,
        chin: float,
        contour_slope: float = 0.0,
    ) -> str:
        length_ratio = face_height / max(face_width, 1e-6)
        jaw_cheek = jaw / max(cheek, 1e-6)
        forehead_cheek = forehead / max(cheek, 1e-6)
        chin_jaw = chin / max(jaw, 1e-6)
        cheek_chin_taper = 1.0 - (chin / max(cheek, 1e-6))
        jaw_forehead = jaw / max(forehead, 1e-6)

        # ── OVAL: Moderate elongation, gradual taper, balanced proportions ──────
        oval_elongation = max(0.0, 1.0 - abs(length_ratio - 1.38) / 0.18)
        oval_taper = max(0.0, min(1.0, (cheek_chin_taper - 0.12) / 0.22))
        oval_balance = max(0.0, 1.0 - abs(jaw_cheek - 0.82) / 0.14)

        # ── ROUND-OVAL: Shorter face, wider jaw, less taper ────────────────────
        round_oval_elongation = max(0.0, 1.0 - abs(length_ratio - 1.22) / 0.16)
        round_oval_roundness = max(0.0, min(1.0, (jaw_cheek - 0.76) / 0.14))
        round_oval_taper = max(0.0, min(1.0, (0.30 - cheek_chin_taper) / 0.18))

        # ── PEAR (triangle): Wide jaw relative to narrow forehead ─────────────
        pear_jaw_wide = max(0.0, min(1.0, (jaw_cheek - 0.86) / 0.12))
        pear_forehead_narrow = max(0.0, min(1.0, (0.84 - forehead_cheek) / 0.14))

        scores = {
            "oblong": max(0.0, min(1.0, (length_ratio - 1.50) / 0.20)),
            "rectangle": (
                max(0.0, min(1.0, (length_ratio - 1.35) / 0.20))
                * max(0.0, min(1.0, (jaw_cheek - 0.80) / 0.14))
                * max(0.0, 1.0 - abs(forehead_cheek - jaw_cheek) / 0.12)
            ),
            "square": (
                max(0.0, 1.0 - abs(length_ratio - 1.26) / 0.18)
                * max(0.0, min(1.0, (jaw_cheek - 0.80) / 0.14))
                * max(0.0, min(1.0, chin_jaw / 0.84))
            ),
            "diamond": (
                max(0.0, min(1.0, (0.80 - jaw_cheek) / 0.16))
                * max(0.0, min(1.0, (0.82 - chin_jaw) / 0.18))
                * max(0.0, min(1.0, (forehead_cheek - 0.80) / 0.14))
            ),
            "heart": (
                max(0.0, min(1.0, (forehead_cheek - 0.86) / 0.14))
                * max(0.0, min(1.0, (0.82 - jaw_cheek) / 0.14))
                * max(0.0, min(1.0, cheek_chin_taper / 0.35))
            ),
            "pear": pear_jaw_wide * pear_forehead_narrow * 0.80,
            "round": (
                max(0.0, min(1.0, (1.26 - length_ratio) / 0.20))
                * max(0.0, min(1.0, (jaw_cheek - 0.78) / 0.14))
                * max(0.0, min(1.0, (0.30 - cheek_chin_taper) / 0.22))
            ),
            "round_oval": round_oval_elongation * round_oval_roundness * round_oval_taper * 0.82,
            "oval": oval_elongation * oval_taper * oval_balance * 0.90,
        }
        total = sum(scores.values())
        if total > 0:
            probs = {k: round(v / total, 2) for k, v in scores.items() if v > 0}
            return dict(sorted(probs.items(), key=lambda item: item[1], reverse=True))
        # Fallback: estimate from ratio
        if length_ratio > 1.5:
            return {"oblong": 1.0}
        if length_ratio < 1.15:
            return {"round": 1.0}
        return {"oval": 1.0}

    @staticmethod
    def _jawline(
        jaw: float,
        cheek: float,
        chin: float,
        height: float,
        edge_score: float = 0.0,
        angle_score: float = 0.0,
        contour_slope: float = 0.0,
        smile_score: float = 0.0,
    ) -> str:
        jaw_ratio = jaw / max(cheek, 1e-6)
        chin_ratio = chin / max(jaw, 1e-6)
        cheek_chin_taper = 1.0 - (chin / max(cheek, 1e-6))

        # Cheek roundness estimation
        cheek_roundness = max(0.0, jaw_ratio * 0.5 + chin_ratio * 0.3 - cheek_chin_taper * 0.8)

        # Smiling pushes cheeks out, artificially sharpening the jaw angle
        if smile_score > 0.35:
            angle_score = max(0.0, angle_score - 0.08)
            edge_score = max(0.0, edge_score - 0.08)
            jaw_ratio = max(0.0, jaw_ratio - 0.03)
            contour_slope = max(0.0, contour_slope - 0.08)

        contour_evidence = edge_score * 0.42 + angle_score * 0.34 + contour_slope * 0.24
        smooth_lower_face = edge_score < 0.22 and angle_score < 0.22 and contour_slope < 0.20
        rounded_lower_face = cheek_chin_taper < 0.18 and chin_ratio >= 0.76 and edge_score < 0.24

        # ── CLASSIFICATION HIERARCHY (most specific first) ─────────────────────

        # ANGULAR: Very wide jaw with minimal taper — square-set mandible
        if jaw_ratio > 0.92 and angle_score > 0.50 and cheek_chin_taper < 0.14:
            return "angular jawline"

        # SHARP: Extreme angularity + strong edge definition
        if chin_ratio < 0.60 and edge_score > 0.50 and angle_score > 0.50 and cheek_roundness < 0.42:
            return "sharp jawline"

        # TAPERED: Narrow chin, narrowing face, high taper
        if cheek_chin_taper > 0.28 and chin_ratio < 0.68 and jaw_ratio < 0.80:
            return "tapered jawline"

        # DEFINED: Good geometry evidence, low roundness
        is_truly_defined = (
            contour_evidence > 0.45
            and angle_score > 0.35
            and edge_score > 0.30
            and cheek_roundness < 0.55
            and jaw_ratio >= 0.82
        )
        if is_truly_defined:
            return "defined jawline"

        # ROUNDED: High chin_ratio, low taper, smooth contour
        if rounded_lower_face or cheek_roundness > 0.72:
            return "rounded jawline"

        # SOFT: Smooth lower face with little angular evidence
        if smooth_lower_face and chin_ratio >= 0.66:
            return "soft jawline"
        if jaw_ratio <= 0.76 and contour_slope < 0.22:
            return "soft jawline"

        # MODERATELY DEFINED: Some evidence but not clean enough for defined
        has_moderate_evidence = (
            (contour_evidence > 0.28 and angle_score > 0.20)
            or (edge_score > 0.28 and jaw_ratio >= 0.80)
            or (cheek_chin_taper > 0.20 and chin_ratio < 0.82 and contour_evidence > 0.25)
        )
        if has_moderate_evidence and cheek_roundness < 0.60:
            return "moderately defined jawline"

        if cheek_chin_taper < 0.16 and edge_score < 0.20:
            return "rounded jawline"

        return "soft jawline"

    @staticmethod
    def _jaw_edge_score(face_bgr, points: list[LandmarkPoint]) -> float:
        if face_bgr is None or len(points) < 468:
            return 0.0
        h, w = face_bgr.shape[:2]
        jaw_indices = [172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397]
        coords = np.array(
            [
                [int(points[index].x * w), int(points[index].y * h)]
                for index in jaw_indices
                if 0 <= points[index].x <= 1 and 0 <= points[index].y <= 1
            ],
            dtype=np.int32,
        )
        if len(coords) < 6:
            return 0.0
        gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 45, 120)
        mask = np.zeros_like(gray)
        cv2.polylines(mask, [coords.reshape(-1, 1, 2)], False, 255, max(2, int(min(h, w) * 0.018)))
        values = edges[mask > 0]
        if values.size == 0:
            return 0.0
        return min(1.0, float(np.mean(values > 0)) * 4.0)

    @staticmethod
    def _jaw_angle_score(points: list[LandmarkPoint]) -> float:
        if len(points) < 468:
            return 0.0

        def angle(a: int, b: int, c: int) -> float:
            pa = np.array([points[a].x, points[a].y])
            pb = np.array([points[b].x, points[b].y])
            pc = np.array([points[c].x, points[c].y])
            v1 = pa - pb
            v2 = pc - pb
            denom = max(float(np.linalg.norm(v1) * np.linalg.norm(v2)), 1e-6)
            cos_value = np.clip(float(np.dot(v1, v2) / denom), -1.0, 1.0)
            return float(np.degrees(np.arccos(cos_value)))

        left = angle(234, 172, 152)
        right = angle(454, 397, 152)
        angularity = max(0.0, 150.0 - ((left + right) / 2.0)) / 58.0
        return min(1.0, angularity)

    @staticmethod
    def _contour_slope_score(points: list[LandmarkPoint]) -> float:
        if len(points) < 468:
            return 0.0
        left_upper = np.array([points[234].x, points[234].y])
        left_jaw = np.array([points[172].x, points[172].y])
        left_chin = np.array([points[152].x, points[152].y])
        right_upper = np.array([points[454].x, points[454].y])
        right_jaw = np.array([points[397].x, points[397].y])
        right_chin = np.array([points[152].x, points[152].y])

        def bend(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
            v1 = a - b
            v2 = c - b
            denom = max(float(np.linalg.norm(v1) * np.linalg.norm(v2)), 1e-6)
            angle = float(np.degrees(np.arccos(np.clip(float(np.dot(v1, v2) / denom), -1.0, 1.0))))
            return max(0.0, 168.0 - angle) / 68.0

        # Curved/soft contours have low bend; tapered or structured jawlines
        # have stronger cheek-to-chin slope even if hair covers part of the edge.
        return min(1.0, (bend(left_upper, left_jaw, left_chin) + bend(right_upper, right_jaw, right_chin)) / 2.0)

    @staticmethod
    def _smile_score(points: list[LandmarkPoint], distance) -> float:
        if len(points) < 468:
            return 0.0
        mouth_width = distance(points, 61, 291)
        mouth_open = distance(points, 13, 14)
        face_width = distance(points, 234, 454)
        smile_width = mouth_width / max(face_width, 1e-6)
        return min(1.0, max(0.0, (smile_width - 0.34) * 3.0 + (mouth_open / max(mouth_width, 1e-6)) * 0.8))

    @staticmethod
    def _detect_eye_asymmetry(points: list[LandmarkPoint], distance) -> tuple[float, float]:
        if len(points) < 468:
            return 0.0, 1.0
            
        left_eye_width = distance(points, 33, 133)
        left_eye_height = (distance(points, 159, 145) + distance(points, 158, 153)) / 2
        right_eye_width = distance(points, 362, 263)
        right_eye_height = (distance(points, 386, 374) + distance(points, 385, 380)) / 2
        
        left_eye_EAR = left_eye_height / max(left_eye_width, 1e-6)
        right_eye_EAR = right_eye_height / max(right_eye_width, 1e-6)
        
        symmetry_difference = abs(left_eye_EAR - right_eye_EAR) / max((left_eye_EAR + right_eye_EAR) / 2, 1e-6)
        return symmetry_difference, min(left_eye_EAR, right_eye_EAR)

    @staticmethod
    def _shape_confidence(pose_offset: float, smile_score: float, face_width: float, jaw: float, chin: float) -> float:
        pose_quality = max(0.62, 1.0 - max(0.0, pose_offset - 0.16) * 1.15)
        expression_quality = max(0.82, 1.0 - max(0.0, smile_score - 0.45) * 0.16)
        jaw_stability = 1.0 - min(0.35, abs((jaw / max(face_width, 1e-6)) - 0.82))
        chin_stability = 1.0 - min(0.25, abs((chin / max(jaw, 1e-6)) - 0.72))
        return round(float(np.clip(pose_quality * expression_quality * jaw_stability * chin_stability, 0.48, 0.96)), 2)

    @staticmethod
    def _jawline_confidence(pose_offset: float, smile_score: float, edge_score: float, angle_score: float) -> float:
        pose_quality = max(0.58, 1.0 - max(0.0, pose_offset - 0.16) * 1.20)
        expression_quality = max(0.80, 1.0 - max(0.0, smile_score - 0.45) * 0.18)
        contour_quality = 0.76 + min(0.12, edge_score * 0.14) + min(0.08, angle_score * 0.10)
        return round(float(np.clip(pose_quality * expression_quality * contour_quality, 0.50, 0.95)), 2)

    @staticmethod
    def _feature_confidence(pose_offset: float, smile_score: float, base: float) -> float:
        pose_quality = max(0.62, 1.0 - max(0.0, pose_offset - 0.16) * 1.10)
        expression_quality = max(0.84, 1.0 - max(0.0, smile_score - 0.45) * 0.14)
        return round(float(np.clip(base * pose_quality * expression_quality, 0.42, 0.92)), 2)

    @staticmethod
    def _nose_shape(width: float, length: float, nose_tip_projection: float = 0.0) -> str:
        """Classify nose into matrimony-relevant categories.

        Width/length ratio key:
          < 0.68 → narrow / sharp
          0.68 – 0.82 → sharp/straight
          0.82 – 0.96 → straight
          0.96 – 1.10 → button (small, rounded tip)
          1.10 – 1.26 → rounded
          1.26 – 1.42 → wide
          > 1.42 → broad
        Hooked is detected when nose tip projects forward significantly
        (long + narrow + asymmetric tip projection).
        """
        ratio = width / max(length, 1e-6)
        # Hooked nose: narrow + long + pronounced tip (dorsal hump indicator)
        if ratio < 0.75 and length > width * 1.30 and nose_tip_projection > 0.55:
            return "hooked nose"
        if ratio < 0.68:
            return "narrow nose"
        if ratio < 0.82:
            return "sharp nose"
        if ratio < 0.96:
            return "straight nose"
        if ratio < 1.10:
            return "button nose"
        if ratio < 1.26:
            return "rounded nose"
        if ratio < 1.42:
            return "wide nose"
        return "broad nose"

    @staticmethod
    def _eyelid_openness(points: list[LandmarkPoint], distance) -> float:
        # Average two vertical lid measurements per eye. Smiling eyes compress
        # vertically, so the shape classifier should not rely on one height line.
        left_width = distance(points, 33, 133)
        right_width = distance(points, 362, 263)
        left_open = (distance(points, 159, 145) + distance(points, 158, 153) + distance(points, 160, 144)) / 3
        right_open = (distance(points, 386, 374) + distance(points, 385, 380) + distance(points, 387, 373)) / 3
        return ((left_open / max(left_width, 1e-6)) + (right_open / max(right_width, 1e-6))) / 2

    @staticmethod
    def _eye_shape(width: float, height: float, eyelid_openness: float | None = None,
                   inter_ocular: float = 0.0, face_width: float = 0.0) -> str:
        """Classify eye shape into matrimony-relevant categories.

        Categories:
          round       – low w/h ratio, wide open
          almond      – standard elongated, tapered corners
          hooded      – wide, covered upper lid fold
          monolid     – flat lid, no visible crease
          deep-set    – high openness but sunken appearance
          wide-set    – inter-ocular distance > 45% face width
          close-set   – inter-ocular distance < 30% face width
          upturned    – outer corner higher than inner
          downturned  – outer corner lower than inner
        """
        ratio = width / max(height, 1e-6)
        openness = eyelid_openness if eyelid_openness is not None else 1.0 / max(ratio, 1e-6)
        fold_estimate = max(0.0, min(1.0, (0.28 - openness) / 0.18))

        # Wide-set / Close-set detection from inter-ocular distance ratio
        if inter_ocular > 0 and face_width > 0:
            io_ratio = inter_ocular / max(face_width, 1e-6)
            if io_ratio > 0.46:
                return "wide-set"
            if io_ratio < 0.28:
                return "close-set"

        # Monolid: very wide w/h ratio + very low openness (lid covers crease)
        if ratio >= 4.60 and openness < 0.16:
            return "monolid"

        # Hooded: wide + partially covered upper lid
        if ratio >= 4.10 and openness < 0.20 and fold_estimate > 0.38:
            return "hooded"

        # Round: low ratio (circular contour) + wide open
        if ratio <= 2.20 and openness >= 0.36:
            return "round"

        # Deep-set: high openness but iris appears sunken (very high openness)
        if openness >= 0.42 and ratio >= 2.40:
            return "deep-set"

        # Almond: standard elongated with visible tapered corners
        if ratio >= 2.35 or (ratio > 1.90 and openness < 0.38):
            return "almond"

        return "almond"

    @staticmethod
    def _eye_size(eye_width: float, face_width: float) -> str:
        ratio = eye_width / max(face_width, 1e-6)
        if ratio >= 0.213:
            return "large"
        if ratio <= 0.195:
            return "small"
        return "medium"
