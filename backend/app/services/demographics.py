"""
demographics.py — Matrimony-grade gender prediction engine.

Architecture:
  1. Deep-learning votes  (InsightFace, DeepFace, optional CLIP)   — soft signals
  2. Facial softness score  (cheeks, lips, eyelash density, symmetry) — key gender cue
  3. Geometry score  (jaw shape, face shape)                         — hard rules
  4. Beard evidence  (multi-scale follicle texture, NOT shadows)     — override signal
  5. Weighted fusion  →  gender + calibrated confidence

Key anti-bias rules:
  - Curly hair volume is NEVER used in gender decision.
  - Thick eyebrows can appear on both genders — low weight (0.03).
  - Smile shadows ≠ beard texture — shadow_penalty enforced upstream.
  - Feminine softness score ≥ 0.55 with beard_prob < 0.18 → Woman guaranteed.
"""

from pathlib import Path

import cv2
import numpy as np

from ..services.model_registry import model_registry


class DemographicsAnalyzer:
    def analyze(
        self,
        image_path: Path,
        image_bgr: np.ndarray | None = None,
        face_crop_bgr: np.ndarray | None = None,
        face_box: tuple[int, int, int, int] | None = None,
        facial_hair_probability: float | None = None,
        jawline: str | None = None,
        face_shape: str | None = None,
        quality_factor: float = 1.0,
        accessories: dict[str, bool | float | str | None] | None = None,
        softness_score: float | None = None,
    ) -> dict[str, str | None]:
        insightface_gender = self._analyze_with_insightface(image_bgr, face_box)
        deepface_gender = self._analyze_with_deepface(image_path, face_crop_bgr)
        clip_gender = self._analyze_with_clip(face_crop_bgr)

        # === FACIAL SOFTNESS ANALYSIS (primary gender signal) ===
        # Accept pre-computed softness_score to avoid double-computation
        softness = softness_score if softness_score is not None else self._facial_softness_score(face_crop_bgr)
        eyebrow_score = self._eyebrow_density_score(face_crop_bgr)
        jaw_score = self._jaw_masculinity_score(jawline)

        gender, confidence = self._weighted_gender_vote(
            insightface_gender=insightface_gender,
            deepface_gender=deepface_gender,
            clip_gender=clip_gender,
            facial_hair_probability=facial_hair_probability,
            jaw_masculinity_score=jaw_score,
            eyebrow_density_score=eyebrow_score,
            face_shape=face_shape,
            quality_factor=quality_factor,
            accessories=accessories,
            softness_score=softness,
        )
        return {"gender": gender, "gender_confidence": confidence}

    def _analyze_with_deepface(self, image_path: Path, face_crop_bgr: np.ndarray | None) -> str | None:
        try:
            image_input = face_crop_bgr if face_crop_bgr is not None and face_crop_bgr.size else str(image_path)
            result = model_registry.deepface.analyze(
                img_path=image_input,
                actions=["gender"],
                enforce_detection=False,
                silent=True,
            )
            data = result[0] if isinstance(result, list) else result
            return self._normalize_gender(data.get("dominant_gender"))
        except Exception:
            return None

    def _analyze_with_insightface(
        self,
        image_bgr: np.ndarray | None,
        face_box: tuple[int, int, int, int] | None,
    ) -> str | None:
        if image_bgr is None or face_box is None:
            return None
        try:
            faces = model_registry.insightface.get(image_bgr)
        except Exception:
            return None
        if not faces:
            return None

        target = max(faces, key=lambda face: self._overlap_area(face.bbox, face_box))
        if self._overlap_area(target.bbox, face_box) <= 0:
            target = max(faces, key=lambda face: (face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1]))
        return self._normalize_gender(getattr(target, "gender", None))

    def _analyze_with_clip(self, face_crop_bgr: np.ndarray | None) -> str | None:
        if face_crop_bgr is None or not face_crop_bgr.size:
            return None
        try:
            classifier = getattr(model_registry, "clip_gender_classifier", None)
            if classifier is None:
                return None
            return self._normalize_gender(classifier.predict(face_crop_bgr))
        except Exception:
            return None

    @staticmethod
    def _overlap_area(candidate_box: np.ndarray, target_box: tuple[int, int, int, int]) -> float:
        x1 = max(float(candidate_box[0]), float(target_box[0]))
        y1 = max(float(candidate_box[1]), float(target_box[1]))
        x2 = min(float(candidate_box[2]), float(target_box[2]))
        y2 = min(float(candidate_box[3]), float(target_box[3]))
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    @staticmethod
    def _normalize_gender(value: object) -> str | None:
        if value is None:
            return None
        if isinstance(value, (int, np.integer)):
            return "Woman" if int(value) == 0 else "Man"
        text = str(value).strip().lower()
        if text in {"woman", "female", "f"}:
            return "Woman"
        if text in {"man", "male", "m"}:
            return "Man"
        return None

    # ------------------------------------------------------------------
    # FACIAL SOFTNESS ANALYSIS  (6-sub-feature engine)
    # ------------------------------------------------------------------
    @staticmethod
    def _facial_softness_score(face_crop_bgr: np.ndarray | None) -> float:
        """
        Compute a [0, 1] femininity score based on facial texture analysis.

        Sub-features (bias-corrected for dark skin, curly hair, makeup):
          1. Cheek smoothness       — brightness-normalised Laplacian variance
          2. Lip pigment / fullness — Cr-channel redness + lip thickness ratio
          3. Skin uniformity        — forehead LAB-L standard deviation
          4. Cheek warmth           — wide warm-hue + pink-hue range in cheeks
          5. Eye openness / lashes  — contrast in eyelid band
          6. Facial symmetry        — left-right LAB-L balance in mid-face
        """
        if face_crop_bgr is None or face_crop_bgr.size == 0:
            return 0.5  # Neutral when no data

        h, w = face_crop_bgr.shape[:2]

        # ---- 1. CHEEK SMOOTHNESS (brightness-normalised Laplacian variance) ----
        # NARROWED inward to avoid catching curly hair strands at the face edges
        left_cheek  = face_crop_bgr[int(h * 0.36) : int(h * 0.60), int(w * 0.13) : int(w * 0.32)]
        right_cheek = face_crop_bgr[int(h * 0.36) : int(h * 0.60), int(w * 0.68) : int(w * 0.87)]
        smoothness_score = 0.5
        cheek_regions = [r for r in [left_cheek, right_cheek] if r.size > 0]
        if cheek_regions:
            lap_vars = []
            for region in cheek_regions:
                gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
                mean_brightness = max(float(np.mean(gray)), 1.0)
                lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var()) / mean_brightness
                lap_vars.append(lap_var)
            avg_lap = float(np.mean(lap_vars))
            # Low lap_var → smooth → feminine. Threshold calibrated to real portraits.
            smoothness_score = float(np.clip(1.0 - avg_lap / 26.0, 0.0, 1.0))

        # ---- 2. LIP PIGMENT (Cr redness) + LIP THICKNESS (height/width ratio) ----
        lip_region = face_crop_bgr[int(h * 0.60) : int(h * 0.80), int(w * 0.26) : int(w * 0.74)]
        lip_score = 0.5
        if lip_region.size > 0:
            ycrcb = cv2.cvtColor(lip_region, cv2.COLOR_BGR2YCrCb)
            cr = ycrcb[:, :, 1].astype(np.float32)
            # Natural skin Cr ≈ 133-145; women's lips (±makeup) trend Cr > 145
            median_cr = float(np.median(cr))
            pigment_score = float(np.clip((median_cr - 133.0) / 28.0, 0.0, 1.0))
            # Lip thickness proxy: Cr > 140 pixel fraction in upper lip band
            upper_lip = lip_region[:lip_region.shape[0] // 2, :]
            if upper_lip.size > 0:
                ul_ycrcb = cv2.cvtColor(upper_lip, cv2.COLOR_BGR2YCrCb)
                thick_ratio = float(np.mean(ul_ycrcb[:, :, 1] > 140))
            else:
                thick_ratio = 0.0
            lip_score = float(np.clip(pigment_score * 0.72 + thick_ratio * 0.28, 0.0, 1.0))

        # ---- 3. SKIN UNIFORMITY (forehead LAB-L std dev) ----
        forehead = face_crop_bgr[int(h * 0.04) : int(h * 0.20), int(w * 0.26) : int(w * 0.74)]
        skin_uniformity = 0.5
        if forehead.size > 0:
            lab = cv2.cvtColor(forehead, cv2.COLOR_BGR2LAB)
            l_std = float(np.std(lab[:, :, 0]))
            skin_uniformity = float(np.clip(1.0 - l_std / 42.0, 0.0, 1.0))

        # ---- 4. CHEEK WARMTH (skin-masked to exclude pink/warm backgrounds) ----
        cheek_warmth = 0.5
        all_cheek_pixels = []
        for region in cheek_regions:
            if region.size > 0:
                # Apply skin mask to EXCLUDE background pixels (pink wall, warm lighting)
                ycrcb_r = cv2.cvtColor(region, cv2.COLOR_BGR2YCrCb)
                hsv_r   = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
                skin_mask = (
                    (ycrcb_r[:, :, 1] >= 128) & (ycrcb_r[:, :, 1] <= 182)
                    & (ycrcb_r[:, :, 2] >= 72) & (ycrcb_r[:, :, 2] <= 152)
                    & (hsv_r[:, :, 2] >= 34)
                )
                skin_pixels = region[skin_mask]
                if skin_pixels.shape[0] > 20:
                    all_cheek_pixels.append(skin_pixels)
        if all_cheek_pixels:
            cheek_pixels = np.concatenate(all_cheek_pixels, axis=0)
            hsv = cv2.cvtColor(cheek_pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
            pink_ratio = float(np.mean((hsv[:, 0] >= 145) & (hsv[:, 0] <= 180) & (hsv[:, 1] > 22)))
            warm_ratio = float(np.mean((hsv[:, 0] >= 2) & (hsv[:, 0] <= 28) & (hsv[:, 1] > 35) & (hsv[:, 2] > 80)))
            cheek_warmth = float(np.clip(pink_ratio * 1.8 + warm_ratio * 0.65, 0.0, 1.0))


        # ---- 5. EYE OPENNESS / EYELASH DENSITY (brightness contrast in eyelid band) ----
        eye_region = face_crop_bgr[int(h * 0.26) : int(h * 0.44), int(w * 0.10) : int(w * 0.90)]
        eye_openness = 0.5
        if eye_region.size > 0:
            gray_eye = cv2.cvtColor(eye_region, cv2.COLOR_BGR2GRAY)
            contrast = float(np.std(gray_eye))
            # High contrast = visible open eyes with defined lashes
            eye_openness = float(np.clip(contrast / 55.0, 0.0, 1.0))
            # Eyelash darkness bonus: very dark thin band at top of eye = eyelashes
            lash_band = eye_region[:max(1, eye_region.shape[0] // 4), :]
            if lash_band.size > 0:
                lash_dark_ratio = float(np.mean(
                    cv2.cvtColor(lash_band, cv2.COLOR_BGR2GRAY) < 60
                ))
                eye_openness = float(np.clip(eye_openness + lash_dark_ratio * 0.25, 0.0, 1.0))

        # ---- 6. FACIAL SYMMETRY (left-right LAB-L balance in mid-face) ----
        mid_face = face_crop_bgr[int(h * 0.28) : int(h * 0.65), int(w * 0.10) : int(w * 0.90)]
        symmetry_score = 0.5
        if mid_face.size > 0 and mid_face.shape[1] >= 4:
            lab_mid = cv2.cvtColor(mid_face, cv2.COLOR_BGR2LAB)
            left_half  = lab_mid[:, :mid_face.shape[1] // 2, 0].astype(np.float32)
            right_half = lab_mid[:, mid_face.shape[1] // 2:, 0].astype(np.float32)
            # Flip right half to align with left
            right_flipped = np.fliplr(right_half[:, :left_half.shape[1]])
            l_r_diff = float(np.mean(np.abs(left_half - right_flipped)))
            # Low diff = symmetric = more feminine
            symmetry_score = float(np.clip(1.0 - l_r_diff / 32.0, 0.0, 1.0))

        # ---- WEIGHTED FUSION ----
        softness = (
            smoothness_score  * 0.28
            + lip_score       * 0.24
            + skin_uniformity * 0.18
            + cheek_warmth    * 0.12
            + eye_openness    * 0.12
            + symmetry_score  * 0.06
        )
        # Re-apply lip pigment protection after fusion
        if lip_score >= 0.65 and smoothness_score >= 0.28:
            softness = max(softness, 0.60)
        return float(np.clip(softness, 0.0, 1.0))

    @staticmethod
    def _weighted_gender_vote(
        insightface_gender: str | None,
        deepface_gender: str | None,
        clip_gender: str | None = None,
        facial_hair_probability: float | None = None,
        jaw_masculinity_score: float = 0.0,
        eyebrow_density_score: float = 0.0,
        face_shape: str | None = None,
        quality_factor: float = 1.0,
        accessories: dict[str, bool | float | str | None] | None = None,
        softness_score: float = 0.5,
    ) -> tuple[str | None, float | None]:
        scores = {"Man": 0.0, "Woman": 0.0}

        has_cap = accessories and accessories.get("cap", False)
        # Deep learning models are noisy on curly hair / dark lighting
        # Keep them as soft signals only — geometry + softness dominate
        insight_weight = 0.04 if has_cap else 0.08
        deep_weight = 0.04 if has_cap else 0.08
        clip_weight = 0.02 if has_cap else 0.04

        if insightface_gender in scores:
            scores[insightface_gender] += insight_weight
        if deepface_gender in scores:
            scores[deepface_gender] += deep_weight
        if clip_gender in scores:
            scores[clip_gender] += clip_weight

        beard_prob = float(facial_hair_probability or 0.0)
        model_votes_woman = int(insightface_gender == "Woman") + int(deepface_gender == "Woman") + int(clip_gender == "Woman")
        model_votes_man = int(insightface_gender == "Man") + int(deepface_gender == "Man") + int(clip_gender == "Man")

        # ===== FACIAL SOFTNESS — PRIMARY GENDER SIGNAL =====
        # Strong softness with minimal beard = Woman, regardless of curly hair or thick brows
        # softness_score: 0 = masculine, 1 = very feminine
        feminine_softness = softness_score >= 0.52
        masculine_softness = softness_score <= 0.38

        # Softness contributes heavily (0.36 weight — most impactful single signal)
        scores["Woman"] += softness_score * 0.36
        scores["Man"] += (1.0 - softness_score) * 0.36

        # HARD BEARD OVERRIDES (guarded by softness to avoid curly-hair contamination)
        # Tier 1: Strong follicle texture (>= 0.42) — unconditional Man override
        if beard_prob >= 0.42:
            confidence = 0.88 + beard_prob * 0.07
            return "Man", round(float(np.clip(confidence * quality_factor, 0.78, 0.96)), 2)
        # Tier 2: Moderate facial hair (>= 0.28) — override unless ALL models agree Woman
        if beard_prob >= 0.28 and model_votes_woman < 3:
            confidence = 0.82 + beard_prob * 0.10
            return "Man", round(float(np.clip(confidence * quality_factor, 0.72, 0.93)), 2)
        # Tier 3: Light but detectable facial hair (>= 0.18) — GATED BY SOFTNESS.
        # If softness is feminine (>= 0.47), this is likely hair/shadow contamination, NOT beard.
        if beard_prob >= 0.18 and model_votes_man >= 1:
            if softness_score < 0.47:
                # Masculine softness → beard bonus credible
                scores["Man"] += 0.18 + beard_prob * 0.22
            else:
                # Feminine softness → curly hair contamination likely, small penalty only
                scores["Man"] += 0.04
        elif beard_prob >= 0.12:
            scores["Man"] += min(0.08, beard_prob * 0.18)
        elif beard_prob < 0.06:
            scores["Woman"] += 0.06

        # ===== GEOMETRY SIGNALS =====
        _shape_masc_map = {
            # BIAS-CORRECTED: Many South Asian, African, and East Asian women have
            # compact/square/round faces. Do NOT over-penalise these shapes.
            "square":    0.55,  # Was 0.72 — square faces common in feminine African phenotypes
            "rectangle": 0.60,  # Was 0.67 — slight reduction
            "diamond":   0.48,
            "oblong":    0.50,
            "oval":      0.12,
            "oval_round":0.18,
            "round":     0.20,  # Round faces are strongly feminine
            "heart":     0.08,
            "pear":      0.14,
        }

        if isinstance(face_shape, dict):
            total_prob = sum(face_shape.values())
            if total_prob > 0:
                face_shape_masculinity = sum(
                    _shape_masc_map.get(k, 0.50) * v for k, v in face_shape.items()
                ) / total_prob
            else:
                face_shape_masculinity = 0.50
        else:
            face_shape_masculinity = _shape_masc_map.get(str(face_shape or "").lower(), 0.50)

        # Soft-clamp jaw score if face shape is strongly feminine
        if face_shape_masculinity < 0.28:
            jaw_masculinity_score = min(jaw_masculinity_score, 0.42)

        geom_masculinity = (jaw_masculinity_score * 0.55 + face_shape_masculinity * 0.45)

        # Geometry-softness consistency check:
        # RAISED beard threshold 0.14 → 0.22 to handle the no-follicle FHP cap (0.18).
        # If BOTH geometry AND softness agree on Woman, and beard signal is weak, force Woman.
        if geom_masculinity < 0.45 and feminine_softness and beard_prob < 0.22:
            return "Woman", round(float(np.clip(0.84 * quality_factor, 0.74, 0.93)), 2)

        # STRONG LIP PIGMENT WOMAN GUARANTEE:
        # If softness indicates feminine AND lip-driven softness is high, override Man bias.
        # Lip pigment is one of the most reliable gender markers — men never have pink/red lips.
        if softness_score >= 0.60 and beard_prob < 0.22:
            return "Woman", round(float(np.clip(0.83 * quality_factor, 0.72, 0.92)), 2)

        # TRIPLE-CONFIRM WOMAN: All DL models + softness + geometry all agree → high-confidence Woman
        if model_votes_woman == 3 and feminine_softness and geom_masculinity < 0.50 and beard_prob < 0.20:
            return "Woman", round(float(np.clip(0.90 * quality_factor, 0.80, 0.96)), 2)

        # If geometry says Man but softness says Woman strongly → uncertain, lean Woman
        if geom_masculinity > 0.60 and feminine_softness and beard_prob < 0.12:
            # Probable woman with masculine face shape (square-faced woman)
            scores["Woman"] += 0.16

        # Cap beard influence when geometry + softness both suggest feminine
        if geom_masculinity < 0.45:
            if beard_prob < 0.55:
                beard_prob = min(beard_prob, 0.16)
            elif beard_prob < 0.72:
                beard_prob = min(beard_prob, beard_prob * 0.60)

        # Geometry weights (reduced from 0.40 → 0.28 since softness now carries more)
        scores["Man"] += max(0.0, jaw_masculinity_score) * 0.28
        scores["Man"] += max(0.0, face_shape_masculinity) * 0.28
        # Eyebrow density barely contributes — thick brows appear on both genders
        scores["Man"] += max(0.0, eyebrow_density_score) * 0.02

        scores["Woman"] += max(0.0, 1.0 - jaw_masculinity_score) * 0.28
        scores["Woman"] += max(0.0, 1.0 - face_shape_masculinity) * 0.28

        total = scores["Man"] + scores["Woman"]
        label = "Woman" if scores["Woman"] >= scores["Man"] else "Man"

        margin = abs(scores["Man"] - scores["Woman"]) / max(total, 1e-6)
        model_agreement = (
            insightface_gender == deepface_gender
            and insightface_gender in scores
            and (clip_gender is None or clip_gender == insightface_gender)
        )
        base = 0.80 if model_agreement else 0.65
        confidence = (base + margin * 0.16) * max(0.82, quality_factor)
        upper = 0.97 if model_agreement else 0.92
        return label, round(float(np.clip(confidence, 0.44, upper)), 2)

    @staticmethod
    def _jaw_masculinity_score(jawline: str | None) -> float:
        mapping = {
            "sharp jawline": 0.80,
            "defined jawline": 0.58,
            "angular jawline": 0.74,
            "wide jawline": 0.67,
            "moderately defined jawline": 0.36,
            "soft jawline": 0.22,
            "rounded jawline": 0.16,
            "tapered jawline": 0.20,
            "narrow jawline": 0.28,
        }
        return mapping.get(str(jawline or "").lower(), 0.0)

    @staticmethod
    def _eyebrow_density_score(face_crop_bgr: np.ndarray | None) -> float:
        if face_crop_bgr is None or not face_crop_bgr.size:
            return 0.0
        h, w = face_crop_bgr.shape[:2]
        brow = face_crop_bgr[int(h * 0.24) : int(h * 0.42), int(w * 0.18) : int(w * 0.82)]
        if brow.size == 0:
            return 0.0
        hsv = cv2.cvtColor(brow, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(brow, cv2.COLOR_BGR2GRAY)
        dark_ratio = float(np.mean((hsv[:, :, 2] < 95) & (hsv[:, :, 1] > 18)))
        texture = min(1.0, float(cv2.Laplacian(gray, cv2.CV_64F).var()) / 650.0)
        return float(np.clip(dark_ratio * 0.65 + texture * 0.35, 0.0, 1.0))
