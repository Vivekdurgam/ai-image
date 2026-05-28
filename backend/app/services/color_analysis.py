import cv2
import numpy as np

from ..services.landmarks import LandmarkPoint


class ColorAnalyzer:
    def skin_tone(self, face_bgr: np.ndarray, points: list[LandmarkPoint]) -> dict[str, float] | str | None:
        if face_bgr.size == 0:
            return None

        normalized_face = self._normalize_lighting(face_bgr)
        region_pixels_list = self._skin_region_pixels_list(normalized_face, points)
        if not region_pixels_list:
            return "uncertain"

        region_l_values = []
        for pixels in region_pixels_list:
            lab = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
            # Trim shadows/highlights per region
            lower, upper = np.percentile(lab[:, 0], [15, 85])
            stable_lab = lab[(lab[:, 0] >= lower) & (lab[:, 0] <= upper)]
            if len(stable_lab) >= max(20, int(len(lab) * 0.35)):
                lab = stable_lab
            l_median = float(np.median(lab[:, 0]))
            region_l_values.append(l_median)

        # Robust lighting handling: calculate variance across regions
        l_value = float(np.median(region_l_values))
        l_variance = float(np.std(region_l_values))
        
        # Exposure rejection: if variance is extremely high, lighting is uneven
        is_uneven_lighting = l_variance > 18.0

        # Reduce warm-tone bias: If image warmth is globally high, prevent automatic wheatish shift
        face_lab = cv2.cvtColor(normalized_face, cv2.COLOR_BGR2LAB)
        face_hsv = cv2.cvtColor(normalized_face, cv2.COLOR_BGR2HSV)
        
        # Warm-tone suppression
        warm_bias = float(np.mean(face_lab[:, :, 2])) - 128
        orange_mask = (face_hsv[:, :, 0] > 10) & (face_hsv[:, :, 0] < 30)
        orange_saturation = float(np.mean(face_hsv[orange_mask, 1])) if np.any(orange_mask) else 0.0
        if warm_bias > 3:
            # Lift luminance significantly to counteract warm shadow darkening
            l_value += warm_bias * 0.8 + (orange_saturation / 255.0) * 10.0
        
        # Global brightness detection: prevent very_fair when image is globally overexposed
        global_brightness = float(np.mean(face_lab[:, :, 0]))
        is_overexposed = global_brightness > 185

        # Matrimony-specific skin tone anchors based on strictly mapped LAB L-channel (0-255 scale)
        anchors = {
            "very_fair": 210,
            "fair": 188,
            "fair_wheatish": 169,
            "light_medium": 151,
            "medium": 133,
            "medium_brown": 115,
            "brown": 97,
            "dark_brown": 70,
            "deep_dark": 30
        }

        scores = {}
        for tone, anchor_val in anchors.items():
            dist = abs(l_value - anchor_val)
            # Gaussian decay for smooth probability mapping
            scores[tone] = np.exp(-((dist ** 2) / (2 * (17 ** 2))))

        total = sum(scores.values())
        if total > 0:
            probs = {k: round(v / total, 2) for k, v in scores.items() if (v / total) > 0.05}
            
            # CONSERVATIVE FAIRNESS POLICY
            if "very_fair" in probs and probs["very_fair"] > 0.15:
                if is_uneven_lighting or warm_bias > 4 or orange_saturation > 50 or is_overexposed:
                    probs["fair"] = probs.get("fair", 0.0) + probs.pop("very_fair")
            
            # Suppress fair when overexposed
            if "fair" in probs and probs.get("fair", 0) > 0.40 and is_overexposed:
                probs["fair_wheatish"] = probs.get("fair_wheatish", 0.0) + probs["fair"] * 0.30
                probs["fair"] = probs["fair"] * 0.70

            # DUSKY/DEEP correction for warm-bias images
            # When warm_bias is high AND l_value is low, we are likely looking at olive/brown skin
            if warm_bias > 6 and l_value < 130:
                # Shift probability mass from lighter tones to heavier tones
                for light_tone in ["very_fair", "fair"]:
                    if light_tone in probs:
                        shift = probs[light_tone] * 0.30
                        probs.pop(light_tone, None)
                        probs["fair_wheatish"] = probs.get("fair_wheatish", 0.0) + shift

            # Re-normalize after adjustments
            total_adj = sum(probs.values())
            if total_adj > 0:
                probs = {k: round(v / total_adj, 2) for k, v in probs.items()}
                      
            return dict(sorted(probs.items(), key=lambda item: item[1], reverse=True))
        return {"light_medium": 1.0}

    def skin_tone_confidence(self, face_bgr: np.ndarray, points: list[LandmarkPoint]) -> float:
        if face_bgr.size == 0:
            return 0.0
        normalized_face = self._normalize_lighting(face_bgr)
        pixels = self._skin_region_pixels(normalized_face, points)
        if pixels.size == 0:
            return 0.25
        lab = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
        l_std = float(np.std(lab[:, 0]))
        sample_quality = min(1.0, len(pixels) / 850.0)
        lighting_quality = max(0.45, 1.0 - min(0.55, l_std / 95.0))
        landmark_quality = 0.95 if len(points) >= 468 else 0.72
        return round(float(np.clip(0.25 + sample_quality * 0.35 + lighting_quality * 0.25 + landmark_quality * 0.15, 0.25, 0.94)), 2)

    @staticmethod
    def _normalize_lighting(face_bgr: np.ndarray) -> np.ndarray:
        face = face_bgr.astype(np.float32)
        channel_means = np.mean(face.reshape(-1, 3), axis=0)
        
        # Adaptive temperature correction: if Red is much higher than Blue (warm cinematic lighting)
        if channel_means[2] > channel_means[0] * 1.10:
            channel_means[2] *= 1.25  # Artificially raise red mean to reduce red output
            channel_means[0] *= 0.75  # Artificially lower blue mean to boost blue output

        gray_mean = float(np.mean(channel_means))
        scales = gray_mean / np.maximum(channel_means, 1.0)
        balanced = np.clip(face * scales, 0, 255).astype(np.uint8)

        lab = cv2.cvtColor(balanced, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=0.8, tileGridSize=(8, 8))
        equalized_l = clahe.apply(l_channel)
        median_l = float(np.median(equalized_l))
        shift = np.clip(136.0 - median_l, -18, 22)
        equalized_l = np.clip(equalized_l.astype(np.float32) + shift, 0, 255).astype(np.uint8)
        return cv2.cvtColor(cv2.merge([equalized_l, a_channel, b_channel]), cv2.COLOR_LAB2BGR)

    def _skin_region_pixels_list(self, face_bgr: np.ndarray, points: list[LandmarkPoint]) -> list[np.ndarray]:
        h, w = face_bgr.shape[:2]
        regions = []
        landmark_regions = [
            [117, 118, 119, 100],  # left upper cheek
            [346, 347, 348, 329],  # right upper cheek
            [8, 9, 10, 151],       # forehead center
            [6, 197, 195, 5],      # nose bridge
        ]
        if len(points) >= 468:
            for indices in landmark_regions:
                coords = [
                    (int(points[index].x * w), int(points[index].y * h))
                    for index in indices
                    if index < len(points)
                ]
                if len(coords) < 3:
                    continue
                xs, ys = [x for x, _ in coords], [y for _, y in coords]
                x1, x2 = max(0, min(xs) - 5), min(w, max(xs) + 5)
                y1, y2 = max(0, min(ys) - 5), min(h, max(ys) + 5)
                region = face_bgr[y1:y2, x1:x2]
                if region.size:
                    filtered = self._filter_skin_pixels(region.reshape(-1, 3))
                    if filtered.size > 0:
                        regions.append(filtered)
        else:
            fallback_regions = [
                face_bgr[int(h * 0.18) : int(h * 0.32), int(w * 0.38) : int(w * 0.62)], # forehead
                face_bgr[int(h * 0.42) : int(h * 0.58), int(w * 0.18) : int(w * 0.34)], # left cheek
                face_bgr[int(h * 0.42) : int(h * 0.58), int(w * 0.66) : int(w * 0.82)], # right cheek
                face_bgr[int(h * 0.70) : int(h * 0.85), int(w * 0.25) : int(w * 0.75)], # jaw/chin
            ]
            for region in fallback_regions:
                if region.size:
                    filtered = self._filter_skin_pixels(region.reshape(-1, 3))
                    if filtered.size > 0:
                        regions.append(filtered)
        return regions

    def _skin_region_pixels(self, face_bgr: np.ndarray, points: list[LandmarkPoint]) -> np.ndarray:
        regions = self._skin_region_pixels_list(face_bgr, points)
        if not regions:
             return np.empty((0, 3), dtype=np.uint8)
        return np.concatenate(regions, axis=0)

    @staticmethod
    def _filter_skin_pixels(pixels: np.ndarray) -> np.ndarray:
        if pixels.size == 0:
            return pixels
        ycrcb = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2YCrCb).reshape(-1, 3)
        hsv = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
        lab = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
        skin_mask = (
            (ycrcb[:, 1] >= 132)
            & (ycrcb[:, 1] <= 178)
            & (ycrcb[:, 2] >= 75)
            & (ycrcb[:, 2] <= 150)
            & (hsv[:, 2] >= 65)  # Reject shadow regions strongly
            & (hsv[:, 2] <= 215) # Reject specular highlights strongly
            & (lab[:, 0] > 55)   # Reject shadow regions below LAB luminance
            & (lab[:, 0] < 210)  # Reject blown out highlights in LAB
            & (hsv[:, 1] < 145)  # Reject saturated pink/orange reflections
            & ~((hsv[:, 1] > 125) & (hsv[:, 2] > 155))
        )
        if np.count_nonzero(skin_mask) >= max(12, int(len(pixels) * 0.20)):
            return pixels[skin_mask]
        return pixels

    def _sclera_brightness(self, face_bgr: np.ndarray, points: list[LandmarkPoint]) -> float:
        if len(points) < 478:
            return 128.0
        h, w = face_bgr.shape[:2]
        sclera_indices = [130, 246, 133, 359, 466, 362]
        coords = [(int(points[i].x * w), int(points[i].y * h)) for i in sclera_indices if i < len(points)]
        pixels = []
        for x, y in coords:
            x1, x2 = max(0, x - 2), min(w, x + 3)
            y1, y2 = max(0, y - 2), min(h, y + 3)
            crop = face_bgr[y1:y2, x1:x2]
            if crop.size > 0:
                pixels.append(crop.reshape(-1, 3))
        if not pixels:
            return 128.0
        sclera_pixels = np.concatenate(pixels, axis=0)
        hsv = cv2.cvtColor(sclera_pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
        return float(np.percentile(hsv[:, 2], 85))

    def eye_color(self, face_bgr: np.ndarray, points: list[LandmarkPoint]) -> str | None:
        pixels = self._iris_pixels(face_bgr, points)
        if pixels.size < 12:
            return "uncertain"  # Never default to brown when data is insufficient

        hsv = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
        lab = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
        hue = hsv[:, 0].astype(np.float32)
        saturation = hsv[:, 1].astype(np.float32)
        value = hsv[:, 2].astype(np.float32)
        visibility = self._iris_visibility(hsv)
        if visibility < 0.12:
            return "uncertain"  # Insufficient iris data

        # --- Specular Highlight Removal ---
        specular_mask = (value > 170) & (saturation < 60)
        reflection_ratio = float(np.mean(specular_mask))
        pupil_mask = (value < 35)
        stable_mask = ~specular_mask & ~pupil_mask & (value > 30) & (value < 200) & (saturation > 8)
        
        stable_pixels = hsv[stable_mask]
        stable_lab = lab[stable_mask]
        if len(stable_pixels) < 8:
            return "uncertain"  # Not enough stable iris pixels
        
        hue_s = stable_pixels[:, 0].astype(np.float32)
        sat_s = stable_pixels[:, 1].astype(np.float32)
        val_s = stable_pixels[:, 2].astype(np.float32)
        lab_a = stable_lab[:, 1].astype(np.float32)  # Green-Red axis
        lab_b = stable_lab[:, 2].astype(np.float32)  # Blue-Yellow axis

        # Sclera normalization for lighting compensation
        sclera_v = self._sclera_brightness(face_bgr, points)
        sclera_scale = min(1.35, 220.0 / max(sclera_v, 80.0))
        val_s_norm = val_s * sclera_scale

        median_h = float(np.median(hue_s))
        median_s = float(np.median(sat_s))
        median_v = float(np.median(val_s_norm))
        median_lab_a = float(np.median(lab_a))  # >128 = reddish, <128 = greenish
        median_lab_b = float(np.median(lab_b))  # >128 = yellowish, <128 = bluish

        # --- LAB-anchored classification ---
        is_lab_blue  = median_lab_b < 122 and median_lab_a < 138
        is_lab_green = median_lab_a < 126 and median_lab_b >= 116 and median_lab_b < 138
        is_lab_warm  = median_lab_b > 136  # Yellow-brown-amber territory
        is_lab_cool  = median_lab_b < 124  # Cool blue/gray territory

        # --- Ratio-based classification in HSV ---
        brown_ratio      = float(np.mean((hue_s <= 28) & (sat_s > 25) & (val_s < 190)))
        dark_brown_ratio = float(np.mean((val_s < 85) & (sat_s < 120)))
        blue_ratio       = float(np.mean((hue_s >= 90) & (hue_s <= 130) & (sat_s > 20)))
        green_ratio      = float(np.mean((hue_s >= 38) & (hue_s < 82)  & (sat_s > 20)))
        hazel_ratio      = float(np.mean((hue_s >= 10) & (hue_s < 48)  & (sat_s > 24)))  # WIDER: catches amber/honey
        gray_ratio       = float(np.mean((sat_s < 28) & (val_s > 75)))

        # --- CONSERVATIVE CLASSIFICATION RULES ---
        # Rule 1: Very dark iris = dark brown/black, no exceptions
        if median_v < 62 and median_s < 90:
            return "black" if median_v < 48 else "dark brown"
        
        # Rule 2: High reflection ratio = untrustworthy
        if reflection_ratio > 0.35:
            if dark_brown_ratio > 0.30 or median_v < 100:
                return "dark brown"
            return "uncertain"  # Don't default to brown

        # Rule 3: Dark brown dominance
        if dark_brown_ratio > 0.50 and median_v < 95:
            return "dark brown"
        
        # Rule 4: Blue eyes — require LAB confirmation to avoid warm-lit brown → blue error
        if blue_ratio > 0.20 and is_lab_blue and median_s > 16:
            return "blue"
        
        # Rule 5: Green eyes
        if green_ratio > 0.20 and is_lab_green and median_s > 20:
            return "green"
        
        # Rule 6: Gray eyes
        if gray_ratio > 0.30 and median_s < 30 and median_v >= 85 and not is_lab_warm:
            return "gray"
        if is_lab_cool and median_s < 25 and median_v >= 80 and brown_ratio < 0.15:
            return "gray"
        
        # Rule 7: Hazel / Amber — WIDER detection to catch honey, amber, olive-green eyes
        # Hazel: warm hue, moderate saturation, LAB warm, medium brightness
        if hazel_ratio > 0.20 and is_lab_warm and median_s > 25 and 80 < median_v < 200:
            if median_v > 150 and median_s > 60:
                return "light brown"  # Very bright warm iris = light brown
            return "hazel"
        
        # Rule 8: Light vs dark brown
        if brown_ratio > 0.22 or is_lab_warm:
            if median_v > 145 and median_s > 35:
                return "light brown"
            if median_v < 100:
                return "dark brown"
            return "brown"
        
        # ANTI-BROWN-FALLBACK: If we got here, return uncertain unless clear evidence
        if median_v < 90 and median_s > 28:
            return "dark brown"
        if median_s > 22:
            return "brown"
        return "uncertain"

    def eye_color_confidence(self, face_bgr: np.ndarray, points: list[LandmarkPoint]) -> float:
        pixels = self._iris_pixels(face_bgr, points)
        if pixels.size < 24:
            return 0.0
        hsv = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
        visibility = self._iris_visibility(hsv)
        sample_quality = min(1.0, pixels.size / 140.0)
        # Penalize confidence when reflections dominate the iris sample
        specular_ratio = float(np.mean((hsv[:, 2] > 170) & (hsv[:, 1] < 60)))
        reflection_penalty = specular_ratio * 0.40
        # Penalize when iris region is very small (squinting, smiling)
        tiny_iris_penalty = max(0.0, (30 - len(pixels)) / 60.0) if len(pixels) < 30 else 0.0
        # Penalize shadowed eyes
        shadow_ratio = float(np.mean(hsv[:, 2] < 40))
        shadow_penalty = shadow_ratio * 0.25
        conf = 0.28 + visibility * 0.38 + sample_quality * 0.22 - reflection_penalty - tiny_iris_penalty - shadow_penalty
        return round(float(np.clip(conf, 0.0, 0.88)), 2)

    def _iris_pixels(self, face_bgr: np.ndarray, points: list[LandmarkPoint]) -> np.ndarray:
        if len(points) < 478:
            return np.empty((0, 3), dtype=np.uint8)
        h, w = face_bgr.shape[:2]
        iris_groups = ([468, 469, 470, 471, 472], [473, 474, 475, 476, 477])
        pixels = []
        for group in iris_groups:
            coords = np.array(
                [
                    [points[index].x * w, points[index].y * h]
                    for index in group
                    if index < len(points)
                ],
                dtype=np.float32,
            )
            if len(coords) < 5:
                continue
            center = coords[0]
            radius = max(2.0, float(np.median(np.linalg.norm(coords[1:] - center, axis=1))) * 0.82)
            if radius < 2.5 or radius > min(h, w) * 0.08:
                continue
            x1, x2 = max(0, int(center[0] - radius)), min(w, int(center[0] + radius) + 1)
            y1, y2 = max(0, int(center[1] - radius)), min(h, int(center[1] + radius) + 1)
            crop = face_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            enhanced = self._enhance_iris(crop)
            yy, xx = np.ogrid[y1:y2, x1:x2]
            dist = np.sqrt((xx - center[0]) ** 2 + (yy - center[1]) ** 2)
            
            # Use only inner iris ring: exclude pupil (center) and eyelashes/eyelids (top/bottom)
            mask = (dist <= radius * 0.78) & (dist >= radius * 0.42)
            # Exclude top 25% and bottom 25% of the crop to avoid eyelid shadows and lashes
            mask[:max(1, int(crop.shape[0]*0.25)), :] = False
            mask[min(crop.shape[0]-1, int(crop.shape[0]*0.75)):, :] = False
            hsv = cv2.cvtColor(enhanced, cv2.COLOR_BGR2HSV)
            # Remove reflections, sclera white bleed, and skin pink/red bleed
            reflection_mask = ~((hsv[:, :, 2] > 180) & (hsv[:, :, 1] < 75))
            skin_bleed_mask = ~((hsv[:, :, 0] > 160) | (hsv[:, :, 0] < 18)) # Exclude deep red/pink hue
            studio_light_mask = ~(hsv[:, :, 2] >= 220)
            iris_mask = mask & reflection_mask & skin_bleed_mask & studio_light_mask
            if np.count_nonzero(iris_mask) >= 12:
                pixels.append(enhanced[iris_mask].reshape(-1, 3))
        if not pixels:
            return np.empty((0, 3), dtype=np.uint8)
        return np.concatenate(pixels, axis=0)

    @staticmethod
    def _enhance_iris(iris_bgr: np.ndarray) -> np.ndarray:
        face = iris_bgr.astype(np.float32)
        channel_means = np.mean(face.reshape(-1, 3), axis=0)
        gray_mean = float(np.mean(channel_means))
        # Exposure compensation: pull extreme colors to gray world
        if 10 < gray_mean < 240:
             scales = gray_mean / np.maximum(channel_means, 1.0)
             face = np.clip(face * scales, 0, 255)
             
        lab = cv2.cvtColor(face.astype(np.uint8), cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        # Keep CLAHE conservative: too much local contrast makes brown irises
        # look desaturated/gray in outdoor and beauty-filtered portraits.
        clahe = cv2.createCLAHE(clipLimit=1.10, tileGridSize=(2, 2))
        enhanced_l = clahe.apply(l_channel)
        enhanced = cv2.cvtColor(cv2.merge([enhanced_l, a_channel, b_channel]), cv2.COLOR_LAB2BGR)
        blurred = cv2.GaussianBlur(enhanced, (0, 0), 0.8)
        return cv2.addWeighted(enhanced, 1.22, blurred, -0.22, 0)

    @staticmethod
    def _iris_visibility(hsv_pixels: np.ndarray) -> float:
        saturation = hsv_pixels[:, 1].astype(np.float32)
        value = hsv_pixels[:, 2].astype(np.float32)
        usable = np.mean((value > 24) & (value < 235))
        contrast = min(1.0, float(np.std(value)) / 42.0)
        chroma = min(1.0, float(np.median(saturation)) / 85.0)
        return float((usable * 0.45) + (contrast * 0.30) + (chroma * 0.25))
