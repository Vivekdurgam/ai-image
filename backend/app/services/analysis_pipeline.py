from pathlib import Path

import cv2
import numpy as np
from fastapi import HTTPException
from sqlalchemy.orm import Session

from ..config import get_settings
from ..db.vector_store import FaceVectorStore
from ..models.schemas import FaceAnalysisResponse, SimilarCelebrity
from ..services.color_analysis import ColorAnalyzer
from ..services.demographics import DemographicsAnalyzer
from ..services.embeddings import FaceEmbeddingService
from ..services.fallback_analysis import FallbackAttributeAnalyzer
from ..services.face_detection import FaceDetector
from ..services.geometry_analysis import GeometryAnalyzer
from ..services.image_preprocessing import ImageQuality, RobustImagePreprocessor
from ..services.landmarks import FaceLandmarkService, LandmarkPoint
from ..utils.image_io import read_bgr


class FaceAnalysisPipeline:
    def __init__(self, db: Session):
        self.settings = get_settings()
        self.db = db
        self.detector = FaceDetector()
        self.demographics = DemographicsAnalyzer()
        self.landmarks = FaceLandmarkService()
        self.geometry = GeometryAnalyzer()
        self.colors = ColorAnalyzer()
        self.preprocessor = RobustImagePreprocessor()
        self.fallback_attributes = FallbackAttributeAnalyzer()
        self.embeddings = FaceEmbeddingService()
        self.vector_store = FaceVectorStore(db)

    def analyze(self, image_path: Path, debug: bool = False) -> FaceAnalysisResponse:
        image = read_bgr(image_path)
        prepared_image = self.preprocessor.prepare_for_detection(image)
        detected = self.detector.detect_primary_face(image_path, prepared_image)
        detected.crop = self.preprocessor.enhance_face_crop(detected.crop)
        points = self.landmarks.extract(detected.crop)
        if len(points) >= 468:
            aligned_crop = self.landmarks.align_face(detected.crop, points)
            aligned_points = self.landmarks.extract(aligned_crop)
            if self.landmarks.confidence(aligned_points) >= self.landmarks.confidence(points):
                detected.crop = aligned_crop
                points = aligned_points
        quality = self.preprocessor.quality(prepared_image, detected.crop)
        quality_notes = self._quality_notes(quality, detected.crop)
        landmark_confidence = self.landmarks.confidence(points)
        detected.blur_score = quality.blur_score
        detected.landmark_confidence = landmark_confidence
        detected.face_angle = self.geometry.pose_label(points)
        detected.yaw_score = self.geometry._nose_center_offset(points) if len(points) >= 468 else None
        pose = self.geometry.pose_estimate(points)
        detected.yaw = pose["yaw"]
        detected.pitch = pose["pitch"]
        detected.roll = pose["roll"]
        detected.lighting_score = quality.exposure_score
        detected.pose_score = self._pose_score(pose)
        detected.visibility_score = self._visibility_score(quality, detected.crop, points)
        detected.confidence = self._calibrated_detection_confidence(detected.confidence, image, detected.crop, points)
        accessories = self.fallback_attributes.detect_accessories(image, detected.crop, detected.box, points)
        geometry = self.geometry.analyze(points, detected.crop.shape[:2], face_bgr=detected.crop, accessories=accessories)
        facial_hair_probability = self.fallback_attributes.facial_hair_probability(detected.crop)
        reliability = self._reliability_factor(quality, points, pose)
        # Compute softness score early so it can be shared with consistency validation
        softness_score = self.demographics._facial_softness_score(detected.crop)
        demographic = self.demographics.analyze(
            image_path,
            image_bgr=prepared_image,
            face_crop_bgr=detected.crop,
            face_box=detected.box,
            facial_hair_probability=facial_hair_probability,
            jawline=geometry.get("jawline"),
            face_shape=geometry.get("face_shape"),
            quality_factor=reliability,
            accessories=accessories,
            softness_score=softness_score,
        )
        skin_tone = self.colors.skin_tone(detected.crop, points)
        eye_color = self.colors.eye_color(detected.crop, points)
        has_reliable_geometry = self.geometry.has_reliable_frontal_pose(points)
        has_small_face_crop = min(detected.box[2] - detected.box[0], detected.box[3] - detected.box[1]) < 90
        
        # Additional Feature Reliabilities
        hair_reliability = 1.0 - max(0.0, (0.15 - (detected.box[1] / max(image.shape[0], 1))) * 3.0)
        hair_reliability = round(float(np.clip(hair_reliability, 0.0, 1.0)), 2)
        skin_tone_reliability = round(float(np.clip(quality.exposure_score, 0.0, 1.0)), 2)
        embedding = None
        embedding_note = None
        embedding_quality_score = 0
        try:
            embedding = self.embeddings.embed(image_path, image_bgr=prepared_image)
            embedding_quality_score = 100  # Successful embedding
        except HTTPException:
            embedding_note = "Face embedding could not be generated reliably, so similarity search was skipped for this upload."
            embedding_quality_score = 0  # Failed embedding — does NOT affect profile grade
        similar = self.vector_store.search_celebrities(embedding) if embedding is not None else []
        has_registered_celebrities = bool(self.vector_store.list_celebrities())
        beard_style = self.fallback_attributes.beard_style(detected.crop, gender=demographic.get("gender"))

        # SOFTNESS OVERRIDE: If DL voted Man but softness is clearly feminine + no strong beard signal
        # → force beard to 'no beard'. Prevents curly-hair texture from triggering false beard.
        if str(demographic.get("gender", "")).lower() in {"man", "male"}:
            if softness_score >= 0.52 and facial_hair_probability < 0.30:
                beard_style = "no beard"

        hairstyle = self.fallback_attributes.hairstyle(image, detected.box, gender=demographic.get("gender"))
        hair_color = self.fallback_attributes.hair_color(image, detected.box)
        if str(demographic["gender"]).lower() in {"woman", "female"}:
            # HARD RULE: Women don't have beards. If FHP is low-to-moderate, it's just shadow/hair.
            # We clear the beard style here. Real flips are handled by _consistency_validation.
            if facial_hair_probability < 0.28:
                beard_style = "no beard"
        if accessories.get("thick_frame_glasses") or accessories.get("sunglasses"):
            eye_color = "unavailable"
            geometry["eye_shape"] = "estimated"
            geometry["eye_reliability"] = min(0.40, geometry.get("eye_reliability", 1.0))
            geometry["eye_shape_confidence"] = min(0.30, geometry.get("eye_shape_confidence", 1.0))
            geometry["geometry_reliability_score"] = min(0.65, geometry.get("geometry_reliability_score", 1.0))
        elif accessories.get("transparent_glasses"):
            geometry["eye_shape_confidence"] = min(0.60, geometry.get("eye_shape_confidence", 1.0))
                
        # STAGE 2 & 11: POSE-AWARE GEOMETRY FALLBACK
        yaw_val = abs(pose.get("yaw", 0.0)) if pose else 0.0
        if yaw_val > 35:
            geometry["face_shape"] = "unavailable"
            geometry["jawline"] = "unavailable"
            geometry["nose_shape"] = "unavailable"
            geometry["eye_shape"] = "unavailable"
            has_reliable_geometry = False
        elif yaw_val > 25:
            pass

        confidence_profile = self._confidence_profile(quality, points, pose, detected.crop, detected.confidence)
        gender_confidence = self._calibrate_attribute_confidence(
            demographic.get("gender_confidence"), confidence_profile, "identity"
        )
        skin_tone_confidence = self._calibrate_attribute_confidence(
            self.colors.skin_tone_confidence(detected.crop, points), confidence_profile, "color"
        )
        face_shape_confidence = self._calibrate_attribute_confidence(
            geometry.get("face_shape_confidence"), confidence_profile, "geometry"
        )
        jawline_confidence = self._calibrate_attribute_confidence(
            geometry.get("jawline_confidence"), confidence_profile, "jawline"
        )
        nose_shape_confidence = self._calibrate_attribute_confidence(
            geometry.get("nose_shape_confidence"), confidence_profile, "geometry"
        )
        eye_color_confidence = self._calibrate_attribute_confidence(
            self.colors.eye_color_confidence(detected.crop, points), confidence_profile, "eyes"
        )
        eye_shape_confidence = self._calibrate_attribute_confidence(
            geometry.get("eye_shape_confidence"), confidence_profile, "eyes"
        )
        eye_size_confidence = self._calibrate_attribute_confidence(
            geometry.get("eye_size_confidence"), confidence_profile, "eyes"
        )
        beard_style_confidence = self._cap_confidence(
            self.fallback_attributes.beard_confidence(detected.crop, gender=demographic.get("gender")),
            confidence_profile["caps"]["beard"],
        )
        hairstyle_confidence = self._calibrate_attribute_confidence(
            self.fallback_attributes.hairstyle_confidence(image, detected.box),
            confidence_profile,
            "hair",
        )
        hair_color_confidence = self._calibrate_attribute_confidence(
            self.fallback_attributes.hair_color_confidence(image, detected.box),
            confidence_profile,
            "hair",
        )
        if accessories.get("glasses") or accessories.get("sunglasses"):
            eye_color_confidence = min(eye_color_confidence or 0.0, 0.35)
            eye_shape_confidence = min(eye_shape_confidence or 0.0, 0.55)
        if quality.blur_score < 24:
            hairstyle_confidence = min(hairstyle_confidence or 0.0, 0.54)

        consistency = self._consistency_validation(
            demographic=demographic,
            beard_style=beard_style,
            beard_confidence=beard_style_confidence,
            hairstyle=hairstyle,
            hairstyle_confidence=hairstyle_confidence,
            geometry=geometry,
            jawline_confidence=jawline_confidence,
            facial_hair_probability=facial_hair_probability,
            pose=pose,
            softness_score=softness_score,
        )
        demographic["gender"] = consistency["gender"]
        beard_style = consistency["beard_style"]
        beard_style_confidence = consistency["beard_confidence"]
        hairstyle = consistency["hairstyle"]
        hairstyle_confidence = consistency["hairstyle_confidence"]
        geometry["jawline"] = consistency["jawline"]
        jawline_confidence = consistency["jawline_confidence"]

        # FINAL SANITY VALIDATION: Rule-based checks before output
        sanity = self._sanity_validation(
            gender=demographic.get("gender"),
            beard_style=beard_style,
            eye_color=eye_color,
            hairstyle=hairstyle,
            hair_color=hair_color,
            face_shape=geometry.get("face_shape"),
            facial_hair_probability=facial_hair_probability,
            accessories=accessories,
        )
        demographic["gender"] = sanity["gender"]
        beard_style = sanity["beard_style"]
        eye_color = sanity["eye_color"]
        hair_color = sanity["hair_color"]

        attribute_logs = self._attribute_logs(
            quality=quality,
            points=points,
            pose=pose,
            accessories=accessories,
            face_shape=geometry.get("face_shape"),
            eye_color=eye_color,
            hairstyle_confidence=hairstyle_confidence,
            beard_style=beard_style,
        )

        embedding_id = None
        if self.settings.store_unknown_faces and embedding is not None:
            record = self.vector_store.add_embedding(
                embedding=embedding,
                image_path=str(image_path),
                confidence=detected.confidence,
            )
            embedding_id = record.id

        # Temperature scale the probability dictionaries to smooth synthetic spikes
        face_shape = self._temperature_scale(geometry.get("face_shape"), temperature=1.4)
        skin_tone = self._temperature_scale(skin_tone, temperature=1.3)
        gender = self._temperature_scale(demographic.get("gender"), temperature=1.2)
        
        # STAGE 12: SEMANTIC FALLBACK FOR LOW CONFIDENCE
        if landmark_confidence < 0.35:
            # Cap confidences for fine-grained geometric features
            eye_shape_confidence = min(eye_shape_confidence or 0.0, 0.40)
            nose_shape_confidence = min(nose_shape_confidence or 0.0, 0.40)
            # Hairstyle relies on head crop, not strict facial landmarks, so we don't penalize it as heavily
            hairstyle_confidence = min(hairstyle_confidence or 0.0, 0.75)
            
        # UNIVERSAL ROBUSTNESS: Never suppress to 'estimated' or 'uncertain'. 
        # Always return the highest probability label.

        image_h, image_w = image.shape[:2]
        face_w = detected.box[2] - detected.box[0]
        face_h = detected.box[3] - detected.box[1]
        face_size_ratio = (face_w * face_h) / max(1, image_h * image_w)

        profile_score, image_quality, reliability, profile_grade = self._calculate_profile_quality(
            quality, 
            pose, 
            points, 
            face_size_ratio, 
            accessories,
            geometry.get("geometry_reliability_score", 1.0)
        )
        
        # DYNAMIC CONFIDENCE REDUCTION for small faces and side angles
        is_small_face = face_size_ratio < 0.04
        is_side_angle = abs(pose.get("yaw", 0.0)) > 22
        is_low_landmarks = len(points) < 468
        
        if is_small_face:
            confidence_penalty = max(0.55, face_size_ratio / 0.04)
            gender_confidence = min(gender_confidence or 1.0, 0.72) if gender_confidence else None
            skin_tone_confidence = min(skin_tone_confidence or 1.0, 0.65) if skin_tone_confidence else None
            hairstyle_confidence = min(hairstyle_confidence or 1.0, 0.60) if hairstyle_confidence else None
            eye_color_confidence = min(eye_color_confidence or 1.0, 0.50) if eye_color_confidence else None
        
        if is_side_angle:
            yaw_penalty = min(1.0, abs(pose.get("yaw", 0.0)) / 45.0)
            jawline_confidence = min(jawline_confidence or 1.0, 0.75 - yaw_penalty * 0.20) if jawline_confidence else None
            face_shape_confidence = min(face_shape_confidence or 1.0, 0.70 - yaw_penalty * 0.15) if face_shape_confidence else None
        
        if is_low_landmarks:
            eye_color_confidence = min(eye_color_confidence or 1.0, 0.40) if eye_color_confidence else None
            eye_shape_confidence = min(eye_shape_confidence or 1.0, 0.40) if eye_shape_confidence else None
        
        # Cap profile grade for small faces (can't guarantee accuracy)
        if is_small_face and profile_grade == "A":
            profile_grade = "B"
        
        # Flatten hairstyle object for frontend users if not debug
        formatted_hairstyle = hairstyle
        if isinstance(hairstyle, dict) and not debug:
            # Use hierarchy_label if available
            hierarchy = hairstyle.get("hierarchy_label")
            if hierarchy and hierarchy not in {"natural"}:
                formatted_hairstyle = hierarchy.replace("_", " ").title() + " Hair"
            else:
                parts = []
                
                length = hairstyle.get("length")
                if length and length != "medium":
                    parts.append(length)
                    
                if hairstyle.get("layering", 0.0) > 0.65:
                    parts.append("layered")
                
                if hairstyle.get("asymmetry", 0.0) > 0.50:
                    parts.append("side-part")
                
                vol = hairstyle.get("volume", 0.0)
                if vol > 0.75:
                    parts.append("voluminous")
                elif vol < 0.2:
                    parts.append("flat")
                    
                tex = hairstyle.get("texture", "none")
                if tex == "tight_curly":
                    parts.append("tight curly")
                elif tex == "curly":
                    rad = hairstyle.get("radius", 0.0)
                    density = hairstyle.get("curl_density", 0.0)
                    compact = hairstyle.get("compactness", 0.0)
                    if rad > 0.6 and density < 0.35:
                        parts.append("loose curly")
                    elif rad < 0.25 or compact > 0.65:
                        parts.append("tight curly")
                    else:
                        parts.append("curly")
                elif tex == "coily":
                    parts.append("coily")
                elif tex != "none" and tex != "straight":
                    parts.append(tex)
                    
                style = hairstyle.get("style")
                allowed_styles = {"bun", "fade", "buzz cut", "bald", "ponytail"}
                if style and style.replace("_", " ") in allowed_styles:
                     if (hairstyle_confidence or 0.0) >= 0.85:
                          parts.append(style.replace("_", " "))
                          
                if hairstyle.get("tied_back") and "bun" not in parts:
                     parts.append("tied-back")
                     
                if not parts:
                    formatted_hairstyle = "Natural Hair"
                else:
                    formatted_hairstyle = " ".join(parts).title() + " Hair"

        return FaceAnalysisResponse(
            gender=gender,
            gender_confidence=gender_confidence if debug else None,
            skin_tone=skin_tone,
            skin_tone_confidence=skin_tone_confidence if debug else None,
            face_shape=face_shape,
            jawline=geometry["jawline"],
            jawline_confidence=jawline_confidence if debug else None,
            nose_shape=geometry["nose_shape"],
            nose_shape_confidence=nose_shape_confidence if debug else None,
            eye_color=eye_color,
            eye_color_confidence=eye_color_confidence if debug else None,
            eye_shape=geometry["eye_shape"],
            eye_shape_confidence=eye_shape_confidence if debug else None,
            eye_size=geometry["eye_size"],
            eye_size_confidence=eye_size_confidence if debug else None,
            face_shape_confidence=face_shape_confidence if debug else None,
            beard_style=beard_style,
            beard_style_confidence=beard_style_confidence if debug else None,
            hairstyle=formatted_hairstyle,
            hairstyle_confidence=hairstyle_confidence if debug else None,
            hair_color=hair_color,
            hair_color_confidence=hair_color_confidence if debug else None,
            accessories=accessories if debug else {},
            attribute_logs=attribute_logs if debug else {},
            similar_celebrities=[SimilarCelebrity(**item) for item in similar],
            similarity_message=self._similarity_message(similar, has_registered_celebrities),
            analysis_notes=self._analysis_notes(
                points,
                has_reliable_geometry,
                any(geometry.values()),
                has_small_face_crop,
                quality,
                quality_notes,
                embedding_note,
                face_shape_confidence,
                jawline_confidence,
                pose,
            ),
            embedding_id=embedding_id if debug else None,
            detection=detected.metadata if debug else None,
            profile_quality_score=profile_score,
            image_quality_score=image_quality,
            attribute_reliability_score=reliability,
            embedding_quality_score=embedding_quality_score,
            profile_grade=profile_grade,
            geometry_reliability_score=geometry.get("geometry_reliability_score") if debug else None,
            eye_reliability=geometry.get("eye_reliability") if debug else None,
            jaw_reliability=geometry.get("jaw_reliability") if debug else None,
            nose_reliability=geometry.get("nose_reliability") if debug else None,
            hair_reliability=hair_reliability if debug else None,
            skin_tone_reliability=skin_tone_reliability if debug else None,
        )

    @staticmethod
    def _similarity_message(
        similar: list[dict[str, float | int | str]], has_registered_celebrities: bool
    ) -> str | None:
        if similar:
            return None
        if has_registered_celebrities:
            return "No close actor or actress resemblance was found among the registered reference photos."
        return "No named actors or actresses are registered for comparison yet. Add celebrity reference photos first."

    @staticmethod
    def _temperature_scale(probs: dict[str, float] | str | None, temperature: float = 1.0) -> dict[str, float] | str | None:
        if not isinstance(probs, dict):
            return probs
        scaled = {k: v ** (1.0 / temperature) for k, v in probs.items() if v > 0}
        total = sum(scaled.values())
        if total > 0:
            smoothed = {k: round(v / total, 2) for k, v in scaled.items()}
            return dict(sorted(smoothed.items(), key=lambda item: item[1], reverse=True))
        return probs

    @staticmethod
    def _calculate_profile_quality(
        quality: ImageQuality, 
        pose: dict[str, float] | None,
        points: list[LandmarkPoint],
        face_size_ratio: float = 0.0,
        accessories: dict[str, bool | float | str | None] | None = None,
        geometry_reliability: float = 1.0,
    ) -> tuple[int, int, int, str]:
        if accessories is None:
             accessories = {}
        
        # 1. IMAGE QUALITY SCORE (Lighting, Blur, Exposure)
        image_quality = 100.0
        
        if quality.blur_score < 80:
            image_quality -= (80 - quality.blur_score) * 1.2
        if quality.blur_score > 40 and quality.blur_score < 60:
            image_quality -= 2.0
            
        if quality.exposure_score < 0.60:
            image_quality -= (0.60 - quality.exposure_score) * 40
            
        if quality.contrast_score < 0.2 or quality.contrast_score > 0.95:
            image_quality -= abs(quality.contrast_score - 0.5) * 10
            
        # 2. ATTRIBUTE RELIABILITY SCORE (Pose, Occlusion, Visibility)
        reliability = 100.0
        
        yaw = 0.0
        pitch = 0.0
        if pose:
            yaw = abs(pose.get("yaw", 0.0))
            pitch = abs(pose.get("pitch", 0.0))
            if yaw > 18:
                reliability -= (yaw - 18) * 1.5
            if pitch > 18:
                reliability -= (pitch - 18) * 1.2
                
        if face_size_ratio < 0.06:
            reliability -= (0.06 - face_size_ratio) * 300.0 # Tiny face penalty
            
        if face_size_ratio > 0.28:
            reliability -= (face_size_ratio - 0.28) * 50.0 # Extreme selfie penalty
            
        if len(points) < 478:
            reliability -= (478 - len(points)) * 1.0
            
        if accessories.get("sunglasses") or accessories.get("face_partially_covered"):
            reliability -= 35.0
            
        if geometry_reliability < 0.85:
            reliability -= (0.85 - geometry_reliability) * 50
            
        image_quality = float(np.clip(image_quality, 0, 100))
        reliability = float(np.clip(reliability, 0, 100))
        
        # STUDIO PORTRAIT REBALANCE: Do not punish soft lighting or bokeh
        has_cinematic_lighting = quality.is_extreme_lighting
        has_heavy_blur = quality.blur_score < 30 # Only punish actual severe blur
        is_heavily_edited = has_cinematic_lighting or quality.exposure_score < 0.50
        
        if has_heavy_blur:
             image_quality -= 15.0
             reliability -= 10.0
             
        if has_cinematic_lighting:
             image_quality -= 5.0
             reliability -= 5.0
        
        # Hard cap reliability for truly bad images
        if is_heavily_edited:
             reliability = min(reliability, 88.0)
             image_quality = min(image_quality, 85.0)

        image_quality = int(np.clip(image_quality, 0, 100))
        reliability = int(np.clip(reliability, 0, 100))

        # FINAL PROFILE SCORE (Weighted average)
        score = int((image_quality * 0.55) + (reliability * 0.45))
        
        yaw_val = abs(pose.get("yaw", 0.0)) if pose else 0.0
        is_frontal = yaw_val < 15.0
        has_clear_eyes = not accessories.get("sunglasses")
        if score >= 85:
             if is_frontal and has_clear_eyes and not is_heavily_edited:
                  grade = "A" 
             else:
                  grade = "B"
        elif score >= 80:
             grade = "B"
        elif score >= 70:
             grade = "C"
        else:
             grade = "D"
            
        return score, image_quality, reliability, grade

    @staticmethod
    def _analysis_notes(
        points: list[LandmarkPoint],
        has_reliable_geometry: bool = False,
        has_geometry_estimate: bool = False,
        has_small_face_crop: bool = False,
        quality: ImageQuality | None = None,
        quality_notes: list[str] | None = None,
        embedding_note: str | None = None,
        face_shape_confidence: float | None = None,
        jawline_confidence: float | None = None,
        pose: dict[str, float] | None = None,
    ) -> list[str]:
        quality_notes = (quality.notes if quality is not None else []) + (quality_notes or [])
        if len(points) < 468:
            notes = quality_notes + [
                "Detailed landmark-based attributes were not reported because reliable facial landmarks were unavailable; fallback attributes were still analyzed."
            ]
            if embedding_note:
                notes.append(embedding_note)
            return notes
        notes = []
        notes.extend(quality_notes)
        severe_pose = bool(pose and abs(pose.get("yaw", 0.0)) > 30)
        if has_small_face_crop:
            notes.append(
                "The detected face is small in the uploaded image, so detailed face shape, jawline, nose, and eye measurements should be treated as estimates. Use a closer front-facing face photo for client-grade accuracy."
            )
        if has_geometry_estimate and pose is None and not has_reliable_geometry:
            notes.append(
                "Face shape, jawline, nose shape, eye shape, and eye size were estimated from an angled or expressive face."
            )
        if severe_pose:
            if pose.get("yaw", 0.0) > 35:
                notes.append("Face geometry analysis was disabled due to strong side angle (yaw > 35°). Output is 'unknown'.")
            else:
                notes.append("Face shape, jawline, nose shape, eye shape, and eye size were estimated from a heavily angled face.")
        if not has_reliable_geometry and severe_pose and pose.get("yaw", 0.0) <= 35:
            notes.append(
                "Geometry values are approximate because the face is strongly rotated."
            )
        if severe_pose:
            notes.append("Pose variation was detected, so attribute confidence was capped instead of reported as highly certain.")
        if len(points) < 478:
            notes.append("Eye color was not reported because refined iris landmarks were unavailable.")
        if face_shape_confidence is not None and face_shape_confidence < 0.50:
            notes.append("Face shape confidence is reduced by pose, expression, blur, or landmark uncertainty.")
        if jawline_confidence is not None and jawline_confidence < 0.50:
            notes.append("Jawline confidence is reduced because the lower-face contour is partly ambiguous.")
        if embedding_note:
            notes.append(embedding_note)
        return notes

    @classmethod
    def _reliability_factor(
        cls,
        quality: ImageQuality,
        points: list[LandmarkPoint],
        pose: dict[str, float],
    ) -> float:
        profile = cls._confidence_profile(quality, points, pose)
        return profile["reliability"]

    @classmethod
    def _attribute_confidence_caps(
        cls,
        quality: ImageQuality,
        points: list[LandmarkPoint],
        pose: dict[str, float],
    ) -> dict[str, float]:
        profile = cls._confidence_profile(quality, points, pose)
        return profile["caps"]

    @classmethod
    def _confidence_profile(
        cls,
        quality: ImageQuality,
        points: list[LandmarkPoint],
        pose: dict[str, float],
        face_bgr: np.ndarray | None = None,
        detector_confidence: float | None = None,
    ) -> dict[str, object]:
        blur_quality = cls._blur_quality(quality.blur_score)
        exposure_quality = min(1.0, max(0.70, quality.exposure_score))
        landmark_quality = 1.0 if len(points) >= 478 else 0.97 if len(points) >= 468 else 0.52
        pose_quality = cls._pose_score(pose)
        visibility = cls._visibility_score(quality, face_bgr, points) if face_bgr is not None else landmark_quality
        detector_quality = float(np.clip(detector_confidence if detector_confidence is not None else 0.88, 0.45, 0.99))

        reliability = (
            blur_quality * 0.20
            + exposure_quality * 0.18
            + landmark_quality * 0.24
            + pose_quality * 0.16
            + visibility * 0.14
            + detector_quality * 0.08
        )
        yaw = abs(pose.get("yaw", 0.0))
        pitch = abs(pose.get("pitch", 0.0))
        roll = abs(pose.get("roll", 0.0))
        pose_severity = min(1.0, max(0.0, (yaw - 24.0) / 34.0) + max(0.0, (pitch - 20.0) / 38.0) + max(0.0, (roll - 16.0) / 32.0))
        base_cap = float(np.clip(0.78 + reliability * 0.20 - pose_severity * 0.12, 0.52, 0.98))
        if quality.is_extremely_blurry or quality.is_extreme_lighting:
            base_cap = min(base_cap, 0.66)
        elif quality.blur_score < 32 or quality.exposure_score < 0.48:
            base_cap = min(base_cap, 0.76)
        if yaw > 34 or pitch > 28 or roll > 24:
            base_cap = min(base_cap, 0.68)
        elif yaw > 24 or pitch > 22 or roll > 18:
            base_cap = min(base_cap, 0.80)
        if len(points) < 468:
            base_cap = min(base_cap, 0.52)
        caps = {
            "identity": min(0.98, base_cap + 0.01),
            "color": min(0.95, base_cap),
            "geometry": min(0.94, base_cap - 0.02 if pose_severity > 0.65 else base_cap),
            "jawline": min(0.93, base_cap - 0.03 if pose_severity > 0.60 else base_cap),
            "eyes": min(0.93, base_cap - 0.02),
            "beard": min(0.94, base_cap - 0.01),
            "hair": min(0.93, base_cap - 0.01),
        }
        return {"reliability": float(np.clip(reliability, 0.42, 1.0)), "caps": caps}

    @staticmethod
    def _pose_score(pose: dict[str, float]) -> float:
        yaw = abs(pose.get("yaw", 0.0))
        pitch = abs(pose.get("pitch", 0.0))
        roll = abs(pose.get("roll", 0.0))
        yaw_penalty = max(0.0, yaw - 10.0) / 58.0
        pitch_penalty = max(0.0, pitch - 15.0) / 52.0
        roll_penalty = max(0.0, roll - 12.0) / 44.0
        return float(np.clip(1.0 - yaw_penalty * 0.30 - pitch_penalty * 0.18 - roll_penalty * 0.14, 0.58, 1.0))

    @staticmethod
    def _visibility_score(quality: ImageQuality, face_bgr: np.ndarray | None, points: list[LandmarkPoint]) -> float:
        if face_bgr is None or face_bgr.size == 0:
            return 0.0
        gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
        non_extreme = 1.0 - float(np.mean((gray < 10) | (gray > 252)))
        landmark = 1.0 if len(points) >= 478 else 0.92 if len(points) >= 468 else 0.55
        return float(np.clip(non_extreme * 0.52 + quality.contrast_score * 0.24 + landmark * 0.24, 0.0, 1.0))

    @staticmethod
    def _blur_quality(blur_score: float) -> float:
        if blur_score >= 115:
            return 1.0
        if blur_score >= 55:
            return 0.82 + (blur_score - 55.0) / 60.0 * 0.18
        if blur_score >= 24:
            return 0.62 + (blur_score - 24.0) / 31.0 * 0.20
        return max(0.38, blur_score / 24.0 * 0.62)

    @staticmethod
    def _calibrate_attribute_confidence(
        raw_confidence: float | None,
        confidence_profile: dict[str, object],
        attribute: str,
    ) -> float | None:
        if raw_confidence is None:
            return None
        reliability = float(confidence_profile["reliability"])
        caps = confidence_profile["caps"]
        cap = float(caps[attribute])
        floor = 0.0
        if reliability >= 0.86:
            floor = {
                "identity": 0.86,
                "color": 0.78,
                "geometry": 0.76,
                "jawline": 0.74,
                "eyes": 0.74,
                "hair": 0.76,
            }.get(attribute, 0.72)
        elif reliability >= 0.74:
            floor = {
                "identity": 0.78,
                "color": 0.70,
                "geometry": 0.68,
                "jawline": 0.66,
                "eyes": 0.66,
                "hair": 0.68,
            }.get(attribute, 0.64)
        calibrated = max(0.0, min(floor, cap)) if raw_confidence is None else max(float(raw_confidence), min(floor, cap))
        
        # STAGE 10: DYNAMIC CONFIDENCE SCALING
        # Force much lower confidences if reliability is poor, rather than sticking to 0.86+
        if reliability < 0.45:
            calibrated *= reliability
        elif reliability < 0.70:
            calibrated *= 0.85
        if attribute == "geometry" and caps.get("geometry", 1.0) < 0.70:
            calibrated *= 0.6  # Penalize geometry heavily on bad pose
            
        return round(float(np.clip(calibrated, 0.0, cap)), 2)

    @staticmethod
    def _cap_confidence(confidence: float | None, cap: float) -> float | None:
        if confidence is None:
            return None
        return round(float(np.clip(confidence, 0.0, max(0.0, cap))), 2)

    @staticmethod
    def _quality_notes(
        quality: ImageQuality,
        face_bgr: np.ndarray,
    ) -> list[str]:
        notes = []
        if face_bgr.size == 0:
            return ["Detected face crop was invalid after enhancement, so attributes may be incomplete."]

        if quality.is_extremely_blurry:
            notes.append("The face remains extremely blurry after enhancement; returned attributes are low confidence estimates.")
        elif quality.blur_score < 32:
            notes.append("The image is noticeably soft, so fine texture attributes such as hairstyle, beard, and eye details are conservative.")
        if quality.is_extreme_lighting:
            notes.append("Extreme lighting hides some facial details; returned attributes are low confidence estimates.")

        return notes

    @staticmethod
    def _has_hidden_or_sunglass_eyes(face_bgr: np.ndarray, points: list[LandmarkPoint]) -> bool:
        if len(points) < 468:
            return False
        h, w = face_bgr.shape[:2]
        eye_regions = []
        for indices in ([33, 133, 159, 145], [362, 263, 386, 374]):
            xs = [int(points[index].x * w) for index in indices]
            ys = [int(points[index].y * h) for index in indices]
            x1, x2 = max(0, min(xs) - int(w * 0.05)), min(w, max(xs) + int(w * 0.05))
            y1, y2 = max(0, min(ys) - int(h * 0.04)), min(h, max(ys) + int(h * 0.04))
            region = face_bgr[y1:y2, x1:x2]
            if region.size:
                eye_regions.append(region)
        if len(eye_regions) != 2:
            return False
        darkness_scores = []
        for region in eye_regions:
            hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
            dark_ratio = float(np.mean(hsv[:, :, 2] < 45))
            low_texture_ratio = float(np.mean(cv2.Laplacian(cv2.cvtColor(region, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() < 20))
            darkness_scores.append(dark_ratio + low_texture_ratio * 0.15)
        return min(darkness_scores) > 0.48

    @staticmethod
    def _calibrated_detection_confidence(
        detector_confidence: float,
        image_bgr: np.ndarray,
        face_bgr: np.ndarray,
        points: list[LandmarkPoint],
    ) -> float:
        gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        blur_quality = min(1.0, max(0.62, blur_score / 130.0))
        dark_ratio = float(np.mean(gray < 25))
        bright_ratio = float(np.mean(gray > 245))
        lighting_quality = max(0.68, 1.0 - max(dark_ratio, bright_ratio) * 1.2)
        image_h, image_w = image_bgr.shape[:2]
        face_h, face_w = face_bgr.shape[:2]
        size_ratio = (face_h * face_w) / max(image_h * image_w, 1)
        size_quality = min(1.0, max(0.72, size_ratio / 0.045))
        pose_quality = 1.0
        if len(points) >= 468:
            pose_quality = max(0.72, 1.0 - max(0.0, GeometryAnalyzer._nose_center_offset(points) - 0.18) * 1.4)
        landmark_quality = 1.0 if len(points) >= 478 else 0.94 if len(points) >= 468 else 0.62
        calibrated = detector_confidence * (
            0.30
            + blur_quality * 0.18
            + lighting_quality * 0.16
            + size_quality * 0.14
            + pose_quality * 0.12
            + landmark_quality * 0.10
        )
        return max(0.0, min(0.99, calibrated))

    @staticmethod
    def _attribute_logs(
        quality: ImageQuality,
        points: list[LandmarkPoint],
        pose: dict[str, float],
        accessories: dict[str, bool | float | str | None],
        face_shape: dict[str, float] | str | None,
        eye_color: str | None,
        hairstyle_confidence: float | None,
        beard_style: str | None,
    ) -> dict[str, list[str]]:
        logs: dict[str, list[str]] = {}

        def add(attribute: str, message: str) -> None:
            logs.setdefault(attribute, []).append(message)

        if len(points) < 468:
            add("landmarks", "Landmark model did not return a full face mesh; landmark-dependent attributes used unknown or fallback outputs.")
            add("face_shape", "Face shape unavailable because stable landmarks were missing.")
            add("jawline", "Jawline unavailable because stable lower-face landmarks were missing.")
        if quality.blur_score < 32:
            add("image_quality", f"Blur score {quality.blur_score:.2f} is low; fine texture confidence was reduced.")
        if quality.exposure_score < 0.50:
            add("image_quality", f"Lighting score {quality.exposure_score:.2f} indicates strong shadow or exposure issues.")
        if abs(pose.get("yaw", 0.0)) > 30:
            add("pose", f"Yaw {pose.get('yaw', 0.0):.1f} suggests a strong side angle.")
        if accessories.get("glasses") or accessories.get("sunglasses"):
            add("eye_color", "Glasses or sunglasses detected; eye color was marked unknown/low confidence.")
            add("eye_shape", "Eye shape was estimated because frames or reflections may obscure eyelids.")
        if accessories.get("face_partially_covered"):
            add("visibility", "Face cover or occlusion signal detected.")
        if face_shape is None or face_shape == "unknown":
            add("face_shape", "Face shape returned unknown instead of forcing a low-quality estimate.")
        if eye_color in {None, "uncertain", "unknown due to glasses"}:
            add("eye_color", "Eye color could not be measured from reliable iris pixels.")
        if hairstyle_confidence is not None and hairstyle_confidence < 0.55:
            add("hairstyle", "Hairstyle confidence reduced because hair visibility, blur, or crop coverage was limited.")
        if beard_style in {None, "uncertain"}:
            add("beard_style", "Beard style uncertain because lower-face visibility or texture evidence was insufficient.")
        return logs

    @staticmethod
    def _sanity_validation(
        gender: str | None,
        beard_style: str | None,
        eye_color: str | None,
        hairstyle: dict | str | None,
        hair_color: str | None,
        face_shape: dict | str | None,
        facial_hair_probability: float,
        accessories: dict[str, bool | float | str | None],
    ) -> dict[str, str | None]:
        """Final rule-based sanity checks before output.
        
        Catches contradictions that slip through the confidence fusion layer:
        - Woman + beard → force Man
        - Uncertain eye color with glasses → unavailable
        - Hair color 'black' with high warm-bias → dark brown
        """
        result = {
            "gender": gender,
            "beard_style": beard_style,
            "eye_color": eye_color,
            "hair_color": hair_color,
        }
        
        g = str(gender or "").lower()
        
        # RULE 1: Woman + significant facial hair texture = Man.
        # RAISED threshold 0.22 → 0.30 to match consistency_validation's woman protection.
        # Shadows and curly-hair artifacts commonly reach 0.10-0.25; genuine beard > 0.30.
        if g in {"woman", "female"} and facial_hair_probability >= 0.30:
            result["gender"] = "Man"
            if beard_style == "no beard":
                result["beard_style"] = "stubble"
        
        # RULE 2: Eye color with sunglasses/thick frames must be unavailable
        if accessories.get("sunglasses") or accessories.get("thick_frame_glasses"):
            result["eye_color"] = "unavailable"
        
        # RULE 3: Uncertain eye color stays uncertain (no brown fallback)
        # This is already handled in color_analysis.py, but double-check here
        if eye_color == "uncertain" and not (accessories.get("glasses") or accessories.get("sunglasses")):
            result["eye_color"] = "uncertain"
        
        # RULE 4: If hairstyle is dict with "bald" and hair_color is something specific, 
        # reduce hair_color to "n/a"
        if isinstance(hairstyle, dict):
            if hairstyle.get("style") == "bald" or hairstyle.get("texture") == "none":
                result["hair_color"] = "n/a"
        elif isinstance(hairstyle, str) and "bald" in hairstyle.lower():
            result["hair_color"] = "n/a"
        
        return result

    @staticmethod
    def _consistency_validation(
        demographic: dict[str, str | float | None],
        beard_style: str | None,
        beard_confidence: float | None,
        hairstyle: str | None,
        hairstyle_confidence: float | None,
        geometry: dict[str, str | float | None],
        jawline_confidence: float | None,
        facial_hair_probability: float,
        pose: dict[str, float],
        softness_score: float = 0.5,
    ) -> dict[str, str | float | None]:
        gender = str(demographic.get("gender") or "").lower()
        beard = str(beard_style or "").lower()
        hair = str(hairstyle or "").lower()
        jawline = str(geometry.get("jawline") or "unknown")

        # face_shape can be a dict (probability map) or a string
        raw_face_shape = geometry.get("face_shape")
        if isinstance(raw_face_shape, dict) and raw_face_shape:
            top_face_shape = max(raw_face_shape, key=raw_face_shape.get)
        else:
            top_face_shape = str(raw_face_shape or "")

        # FEMALE FACE PROTECTION LOGIC
        feminine_jawlines = {
            "soft jawline", "rounded jawline", "narrow jawline", "tapered jawline"
        }
        feminine_shapes = {"oval", "heart", "round", "round_oval", "pear"}

        feminine_geometry = (
            jawline in feminine_jawlines
            or top_face_shape.lower() in feminine_shapes
        )

        # Also check dict-based face shape probabilities
        if isinstance(raw_face_shape, dict):
            feminine_prob = sum(raw_face_shape.get(s, 0.0) for s in feminine_shapes)
            if feminine_prob > 0.52:
                feminine_geometry = True

        # SOFTNESS GUARD: High facial softness + no strand texture = protected Woman
        # This prevents curly hair / cheek shadow from flipping Woman → Man
        feminine_softness = softness_score >= 0.55
        strong_feminine_softness = softness_score >= 0.62

        # ===== BEARD OVERRIDE HIERARCHY =====
        # CRITICAL FIX: Raise threshold from 0.20 → 0.30 to prevent shadow-triggered flips.
        # Real beard requires strand-level follicle texture; shadows peak around 0.12-0.22.
        if facial_hair_probability >= 0.30:
            # Only flip to Man if softness is NOT strongly feminine (softness > 0.62 = protected)
            if not strong_feminine_softness:
                gender = "man"
            elif facial_hair_probability >= 0.42:
                # Very strong beard signal overrides even high softness
                gender = "man"
        elif facial_hair_probability >= 0.20 and beard not in {"no beard", ""}:
            # Moderate beard signal + actual beard label detected (not just shadows)
            if not feminine_softness:
                gender = "man"
        # Force Woman when geometry is clearly feminine AND beard is truly negligible
        elif feminine_geometry and beard == "no beard" and facial_hair_probability < 0.14:
            gender = "woman"
        # SOFTNESS PROTECTION: Strong softness + low beard = always Woman
        if strong_feminine_softness and facial_hair_probability < 0.25 and beard == "no beard":
            gender = "woman"

        # FEMININE GEOMETRY ABSOLUTE OVERRIDE:
        # Oval/heart/round face + no beard label + low beard probability = must be Woman.
        # These are the strongest geometric signals for female identity.
        # Raised threshold FHP<0.14 → FHP<0.28 to catch soft shadows on women's chins.
        oval_shapes = {"oval", "heart", "round", "round_oval"}
        top_shape_is_oval = top_face_shape.lower() in oval_shapes
        if isinstance(raw_face_shape, dict):
            oval_prob = sum(raw_face_shape.get(s, 0.0) for s in oval_shapes)
            top_shape_is_oval = top_shape_is_oval or (oval_prob > 0.55)
        if top_shape_is_oval and beard == "no beard" and facial_hair_probability < 0.28:
            gender = "woman"

        # CLEAN-FACE SOFTNESS RULE:
        # No beard + very low FHP + moderately feminine softness → Woman.
        # Distinguishes a clean-shaven man (lower softness) from a soft-faced woman.
        if gender != "woman" and beard == "no beard" and facial_hair_probability < 0.22 and softness_score >= 0.50:
            gender = "woman"

        if gender in {"woman", "female"}:
            # Hard rule: Woman must never have CONFIRMED visible facial hair.
            # RAISED from 0.10 → 0.25 so that shadow/hair-texture artifacts don't
            # immediately reverse every Woman guarantee we just set above.
            if facial_hair_probability >= 0.25:
                gender = "man"
                beard_style = beard_style if beard_style != "no beard" else "stubble"
                beard_confidence = min(max(beard_confidence or 0.0, 0.65), 0.88)
            else:
                beard_style = "no beard"
                beard_confidence = min(max(beard_confidence or 0.0, 0.80), 0.93)

        if any(token in hair for token in ["curly", "coily", "afro"]) and hair in {"bun", "slick back"}:
            hairstyle = "curly hair"
            hairstyle_confidence = min(hairstyle_confidence or 0.0, 0.62)

        # Downgrade overly specific jawline labels when confidence is low
        if jawline in {"defined jawline", "sharp jawline", "moderately defined jawline", "angular jawline", "tapered jawline"} and (jawline_confidence or 0.0) < 0.62:
            step_down = {
                "sharp jawline": "defined jawline",
                "angular jawline": "defined jawline",
                "defined jawline": "moderately defined jawline",
                "tapered jawline": "soft jawline",
                "moderately defined jawline": "soft jawline",
            }
            geometry["jawline"] = step_down.get(jawline, "soft jawline")
            jawline_confidence = min(jawline_confidence or 0.0, 0.58)

        if abs(pose.get("yaw", 0.0)) > 30:
            for key in ("face_shape_confidence", "jawline_confidence", "eye_shape_confidence", "eye_size_confidence"):
                if isinstance(geometry.get(key), (float, int)):
                    geometry[key] = min(float(geometry[key]), 0.68)

        return {
            "gender": "Woman" if gender == "woman" else "Man" if gender == "man" else demographic.get("gender"),
            "beard_style": beard_style,
            "beard_confidence": beard_confidence,
            "hairstyle": hairstyle,
            "hairstyle_confidence": hairstyle_confidence,
            "jawline": geometry.get("jawline"),
            "jawline_confidence": jawline_confidence,
        }
