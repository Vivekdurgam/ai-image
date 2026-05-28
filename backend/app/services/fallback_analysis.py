import cv2
import numpy as np


class FallbackAttributeAnalyzer:
    def beard_style(self, face_bgr: np.ndarray, gender: str | None = None) -> str:
        # HARD RULE: Women NEVER have beards — return immediately before any texture scan.
        if str(gender or "").lower() in {"woman", "female"}:
            return "no beard"

        h, w = face_bgr.shape[:2]
        # NARROWED: Exclude outer 10% on each side — curly hair falls at face edges, not chin center.
        lower     = face_bgr[int(h * 0.62) : int(h * 0.93), int(w * 0.28) : int(w * 0.72)]
        moustache = face_bgr[int(h * 0.47) : int(h * 0.62), int(w * 0.30) : int(w * 0.70)]
        chin      = face_bgr[int(h * 0.66) : int(h * 0.90), int(w * 0.30) : int(w * 0.70)]
        lower_features     = self._facial_hair_features(lower)
        moustache_features = self._facial_hair_features(moustache)
        chin_features      = self._facial_hair_features(chin)
        visibility = self._lower_face_visibility(face_bgr)

        # CORE RULE: Never infer from missing / occluded data.
        if visibility < 0.18:
            return "uncertain"

        moustache_score = moustache_features["hair_score"]
        chin_score      = chin_features["hair_score"]
        lower_score     = lower_features["hair_score"]

        # Follicle pattern flags from each region
        lower_has_follicle     = lower_features.get("follicle_pattern", False)
        moustache_has_follicle = moustache_features.get("follicle_pattern", False)
        chin_has_follicle      = chin_features.get("follicle_pattern", False)

        # ANTI-SHADOW GATE: Require real follicle texture (high-freq strand pattern).
        # If NO follicle pattern is detected in ANY region, this is shadows / skin texture.
        # STRENGTHENED: Now requires at least ONE confirmed follicle region to proceed past no-beard.
        has_any_follicle = lower_has_follicle or moustache_has_follicle or chin_has_follicle
        if not has_any_follicle:
            # Shadow + no strand texture → no beard, regardless of darkness score
            if lower_score < 0.35:
                return "no beard"

        # Moustache: strong upper lip but clean chin
        if moustache_score > 0.40 and chin_score < 0.18 and moustache_has_follicle:
            return "moustache"

        # MATRIMONY BEARD COVERAGE RULES (require follicle evidence for high labels)
        if lower_score < 0.16:
            return "no beard"
        if lower_score < 0.26:
            return "stubble"
        # Light beard and above require follicle texture confirmation
        if not lower_has_follicle and lower_score < 0.42:
            return "stubble"  # Downgrade to stubble without strand evidence
        if lower_score < 0.46:
            return "light beard"
        if lower_score < 0.70:
            return "medium beard"
        return "full beard"

    def beard_confidence(self, face_bgr: np.ndarray, gender: str | None = None) -> float:
        if str(gender or "").lower() in {"woman", "female"}:
            return 0.92  # High confidence in no-beard for women
        probability = self.facial_hair_probability(face_bgr)
        visibility = self._lower_face_visibility(face_bgr)
        if probability < 0.14:
            return round(float(np.clip((0.70 + (0.14 - probability)) * visibility, 0.32, 0.88)), 2)
        return round(float(np.clip((0.52 + probability * 0.50) * visibility, 0.30, 0.90)), 2)

    def facial_hair_probability(self, face_bgr: np.ndarray) -> float:
        h, w = face_bgr.shape[:2]
        # NARROWED to match beard_style() regions — exclude curly hair at face edges
        lower     = face_bgr[int(h * 0.62) : int(h * 0.93), int(w * 0.28) : int(w * 0.72)]
        moustache = face_bgr[int(h * 0.47) : int(h * 0.62), int(w * 0.30) : int(w * 0.70)]
        chin      = face_bgr[int(h * 0.66) : int(h * 0.90), int(w * 0.30) : int(w * 0.70)]
        visibility = self._lower_face_visibility(face_bgr)
        if visibility < 0.35:
            return 0.0

        lower_feats = self._facial_hair_features(lower)
        moustache_feats = self._facial_hair_features(moustache)
        chin_feats = self._facial_hair_features(chin)

        lower_score = lower_feats["hair_score"]
        moustache_score = moustache_feats["hair_score"]
        chin_score = chin_feats["hair_score"]

        # CRITICAL: If no follicle pattern detected, cap the probability to 0.20
        # This prevents makeup creases / smile shadows from triggering beard detection
        has_any_follicle = (
            lower_feats.get("follicle_pattern", False)
            or moustache_feats.get("follicle_pattern", False)
            or chin_feats.get("follicle_pattern", False)
        )
        raw = float(np.clip((lower_score * 0.62 + moustache_score * 0.22 + chin_score * 0.16) * visibility, 0.0, 1.0))
        if not has_any_follicle:
            # Without strand-level texture evidence, cap at 0.18 (shadow territory)
            return min(raw, 0.18)
        return raw
    @staticmethod
    def _person_mask(image_bgr: np.ndarray) -> np.ndarray | None:
        from ..services.model_registry import model_registry
        segmenter = model_registry.selfie_segmentation
        if not segmenter:
            return None
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        results = segmenter.process(image_rgb)
        if results.segmentation_mask is None:
             return None
        return (results.segmentation_mask > 0.5).astype(np.uint8) * 255

    def hairstyle(self, image_bgr: np.ndarray, face_box: tuple[int, int, int, int], gender: str | None = None) -> dict[str, float] | str:
        x1, y1, x2, y2 = face_box
        h, w = image_bgr.shape[:2]
        face_h = max(y2 - y1, 1)
        face_w = max(x2 - x1, 1)
        
        person_mask = self._person_mask(image_bgr)
        
        top = image_bgr[
            max(0, y1 - int(face_h * 0.38)) : max(1, y1 + int(face_h * 0.12)),
            max(0, x1) : min(w, x2),
        ]
        top_mask = None
        if person_mask is not None:
            top_mask = person_mask[
                max(0, y1 - int(face_h * 0.38)) : max(1, y1 + int(face_h * 0.12)),
                max(0, x1) : min(w, x2),
            ]
            
        if top.size == 0:
            top = image_bgr[: max(1, int(h * 0.25)), :]
            if person_mask is not None:
                top_mask = person_mask[: max(1, int(h * 0.25)), :]
                
        head_area = image_bgr[
            max(0, y1 - int(face_h * 0.45)) : min(h, y2 + int(face_h * 0.5)),
            max(0, x1 - int(face_w * 0.75)) : min(w, x2 + int(face_w * 0.75)),
        ]
        head_mask = None
        if person_mask is not None:
            head_mask = person_mask[
                max(0, y1 - int(face_h * 0.45)) : min(h, y2 + int(face_h * 0.5)),
                max(0, x1 - int(face_w * 0.75)) : min(w, x2 + int(face_w * 0.75)),
            ]

        hsv = cv2.cvtColor(top, cv2.COLOR_BGR2HSV)
        if top_mask is not None:
            dark_ratio = float(np.sum((hsv[:, :, 2] < 90) & (top_mask > 0)) / max(1, np.count_nonzero(top_mask)))
        else:
            dark_ratio = float(np.mean(hsv[:, :, 2] < 90))
            
        head_hsv = cv2.cvtColor(head_area, cv2.COLOR_BGR2HSV) if head_area.size else hsv
        if head_mask is not None:
            head_hair_ratio = float(np.sum((head_hsv[:, :, 2] < 145) & (head_hsv[:, :, 1] > 18) & (head_mask > 0)) / max(1, np.count_nonzero(head_mask)))
        else:
            head_hair_ratio = float(np.mean((head_hsv[:, :, 2] < 145) & (head_hsv[:, :, 1] > 18)))
            
        side_hair = self._bilateral_side_hair_darkness(image_bgr, face_box)
        side_ratios = self._side_hair_darkness(image_bgr, face_box, width_scale=0.70, lower_scale=0.65)
        strongest_side = max(side_ratios) if side_ratios else 0.0
        average_side = float(np.mean(side_ratios)) if side_ratios else 0.0

        if head_mask is not None:
            texture = float(cv2.Laplacian(cv2.bitwise_and(cv2.cvtColor(head_area, cv2.COLOR_BGR2GRAY), cv2.cvtColor(head_area, cv2.COLOR_BGR2GRAY), mask=head_mask), cv2.CV_64F).var()) if head_area.size else 0.0
        else:
            texture = float(cv2.Laplacian(cv2.cvtColor(head_area, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()) if head_area.size else 0.0
            
        edge_density = self._edge_density(head_area, head_mask) if head_area.size else 0.0
        wave_score = self._wave_texture_score(head_area, head_mask) if head_area.size else 0.0
        top_wave_score = self._wave_texture_score(top, top_mask) if top.size else 0.0
        curl_score = self._curl_texture_score(head_area, head_mask) if head_area.size else 0.0
        radius = self._curl_radius_estimation(head_area, head_mask) if head_area.size else 0.0
        compactness = self._loop_compactness_score(head_area, head_mask) if head_area.size else 0.0
        length_score = self._hair_length_score(side_hair, strongest_side, average_side, head_hair_ratio, dark_ratio)
        
        cap_score = self._cap_score(image_bgr, face_box)
        has_cap = cap_score > 0.70

        if dark_ratio < 0.04 and head_hair_ratio < 0.04 and not has_cap:
            return {"texture": "none", "style": "bald", "length": "short"}
        if dark_ratio < 0.10 and head_hair_ratio < 0.06 and not has_cap:
            return {"texture": "none", "style": "buzz cut", "length": "short"}

        # STAGE 7: MATRIMONY HAIRSTYLE ENGINE (Length, Texture, Arrangement)
        # HIERARCHICAL CLASSIFICATION
        volume = self._volume_score(image_bgr, face_box)
        # Normalize texture (Laplacian variance is unbounded) before using in layering score
        texture_norm = min(1.0, texture / 2000.0)
        layering = float(np.clip((texture_norm * 0.4 + edge_density * 0.6) - compactness * 0.3, 0.0, 1.0))
        length_category = "long" if length_score > 0.75 else "short" if length_score < 0.42 else "medium"
        
        # Override length if cap obscures roots, rely purely on side hair extension
        if has_cap:
             if strongest_side > 0.45 or average_side > 0.35:
                  length_category = "long"
             elif side_hair > 0.30:
                  length_category = "medium"
             else:
                  length_category = "short"
        is_female = str(gender or "").lower() in {"woman", "female"}
        is_male = str(gender or "").lower() in {"man", "male"}

        # Coily requires ultra-small radius and high compactness (no elongated loose rings)
        is_coily = curl_score > 0.40 and compactness > 0.78 and radius < 0.15
        
        # STRAND CURVATURE FREQUENCY ANALYSIS
        # Curly = high frequency repeated tight loops (high curl_score + moderate compactness)
        # Wavy = low frequency broad undulations (high wave_score + low compactness)
        # Straight = minimal directional texture change
        has_tight_loops = curl_score > 0.30 and compactness > 0.40
        has_loose_flow = compactness < 0.45 and wave_score > 0.30
        # Large radius means broad strands, not tight curls
        is_loose_wave = radius > 0.65 and compactness < 0.55
        
        # CURL DENSITY: how densely packed the spiral patterns are
        curl_density = min(1.0, curl_score * compactness * 3.0)
        # SPIRAL REPETITION: detect repeating spiral patterns via autocorrelation proxy
        spiral_repetition = self._spiral_repetition_score(head_area, head_mask) if head_area.size else 0.0
        
        # TIGHT CURLY vs CURLY separator
        # Tight curly: small radius + high density + high spiral repetition
        is_tight_curly = (
            curl_score > 0.35 and radius < 0.35 and compactness > 0.55
            and curl_density > 0.40 and not is_coily
        )
        
        texture_scores = {
            "straight": max(0.0, (1.0 - wave_score - curl_score * 0.5) * 0.9),
            "wavy": max(0.0, 
                wave_score * 0.7 
                - curl_density * 0.5
                + (0.25 if is_loose_wave else 0.0)
                + (0.15 if has_loose_flow and not has_tight_loops else 0.0)
                - (0.20 if curl_score > 0.40 else 0.0)  # Penalize wavy when curl is strong
            ),
            "curly": max(0.0, 
                curl_score * 0.6 
                + curl_density * 0.4
                + (0.2 if has_tight_loops else 0.0)
                - (0.4 if is_loose_wave else 0.0)
            ) if not is_coily and not is_tight_curly else 0.0,
            "tight_curly": max(0.0,
                curl_score * 0.5
                + curl_density * 0.5
                + spiral_repetition * 0.3
                + (0.15 if compactness > 0.60 else 0.0)
                - radius * 0.4
            ) if is_tight_curly else 0.0,
            "coily": max(0.0, curl_score * 0.3 + compactness * 0.9 - radius * 0.7 + spiral_repetition * 0.2) if is_coily else 0.0
        }
        
        asymmetry = abs(side_ratios[0] - side_ratios[1]) if len(side_ratios) == 2 else 0.0
        side_styled_score = max(0.0, (asymmetry - 0.25) * 2.0) * min(1.0, top_wave_score * 2.0) * (1.0 - curl_score * 0.8)

        # STRICT SLICK BACK & QUIFF SUPPRESSION
        slick_back_val = max(0.0, self._slick_back_score(top, head_area)) if not has_cap else 0.0
        quiff_val = max(0.0, (1.0 - length_score) * 0.4 + texture * 0.001 + top_wave_score * 0.2) if not has_cap else 0.0
        
        # Hard block false slick_back
        has_side_volume = strongest_side > 0.30
        has_loose_strands = top_wave_score > 0.30
        has_curl_loops = curl_score > 0.20 or is_coily
        has_asymmetry = asymmetry > 0.18
        
        if has_curl_loops:
             slick_back_val *= 0.10
             
        ponytail_val = max(0.0, self._ponytail_score(image_bgr, face_box) * (1.0 - self._side_shadow_score(image_bgr, face_box)))
        if ponytail_val < 0.60:
             ponytail_val = 0.0
        
        if has_loose_strands or has_side_volume > 0.15 or has_asymmetry > 0.10 or curl_score > 0.15:
             slick_back_val = 0.0
             quiff_val = 0.0
             if has_side_volume > 0.20 or curl_score > 0.25:
                  ponytail_val = 0.0

        style_scores = {
            "short_quiff": quiff_val,
            "side_styled": side_styled_score,
            "slick_back": slick_back_val,
            "pompadour": max(0.0, (1.0 - length_score) * 0.3 + top_wave_score * 0.5 + dark_ratio * 0.2) if not has_cap else 0.0,
            "undercut": max(0.0, self._undercut_score(image_bgr, face_box)) if not has_cap else 0.0,
            "fade": max(0.0, (1.0 - side_hair) * 0.6 + head_hair_ratio * 0.4) if not has_cap else 0.0,
            "bun": max(0.0, self._bun_score(image_bgr, face_box)) if not has_cap else 0.0,
            "ponytail": ponytail_val,
        }
        
        if length_category == "long":
            style_scores["short_quiff"] = 0.0
            style_scores["fade"] = 0.0
            style_scores["pompadour"] = 0.0
            style_scores["undercut"] = 0.0
            style_scores["slick_back"] = 0.0
        elif length_category == "short":
            style_scores["ponytail"] = 0.0
            style_scores["bun"] = 0.0

        if is_female:
            style_scores["fade"] = 0.0
            style_scores["undercut"] = 0.0
            style_scores["short_quiff"] = 0.0
            style_scores["pompadour"] = 0.0
        if is_male:
            style_scores["bun"] = 0.0

        best_texture = max(texture_scores, key=texture_scores.get)
        best_style = max(style_scores, key=style_scores.get)
        
        # Semantic Stability: Avoid micro-labels unless extremely confident
        if style_scores[best_style] < 0.45:
            best_style = "natural"
            
        # HAIRSTYLE HIERARCHY LABELS
        # Map the best_style + texture combination to detailed hierarchy labels
        hierarchy_label = self._hairstyle_hierarchy_label(
            best_texture, best_style, volume, layering, asymmetry,
            length_category, curl_density, radius, compactness,
            ponytail_val, style_scores,
        )

        return {
            "texture": best_texture, 
            "style": best_style, 
            "length": length_category,
            "volume": volume,
            "layering": layering,
            "asymmetry": asymmetry,
            "tied_back": bool(ponytail_val > 0.4 or style_scores.get("bun", 0.0) > 0.4),
            "radius": radius,
            "curl_density": round(curl_density, 2),
            "spiral_repetition": round(spiral_repetition, 2),
            "compactness": round(compactness, 2),
            "hierarchy_label": hierarchy_label,
        }

    def hairstyle_confidence(self, image_bgr: np.ndarray, face_box: tuple[int, int, int, int]) -> float:
        x1, y1, x2, y2 = face_box
        h, w = image_bgr.shape[:2]
        face_h = max(y2 - y1, 1)
        face_w = max(x2 - x1, 1)
        
        person_mask = self._person_mask(image_bgr)
        head_area = image_bgr[
            max(0, y1 - int(face_h * 0.45)) : min(h, y2 + int(face_h * 0.5)),
            max(0, x1 - int(face_w * 0.75)) : min(w, x2 + int(face_w * 0.75)),
        ]
        head_mask = None
        if person_mask is not None:
             head_mask = person_mask[
                 max(0, y1 - int(face_h * 0.45)) : min(h, y2 + int(face_h * 0.5)),
                 max(0, x1 - int(face_w * 0.75)) : min(w, x2 + int(face_w * 0.75)),
             ]
             
        if head_area.size == 0:
            return 0.35
            
        edge_density = self._edge_density(head_area, head_mask)
        wave_score = self._wave_texture_score(head_area, head_mask)
        curl_score = self._curl_texture_score(head_area, head_mask)
        shadow = self._side_shadow_score(image_bgr, face_box)
        hair_ratio = self._dark_hair_ratio(head_area)
        tight_crop_penalty = self._hair_visibility_penalty(image_bgr, face_box)
        confidence = (
            0.66
            + min(0.14, edge_density * 0.8)
            + min(0.08, wave_score * 0.10)
            + min(0.10, curl_score * 0.12)
            + min(0.07, hair_ratio * 0.07)
            - min(0.14, shadow * 0.14)
            - tight_crop_penalty
        )
        cap_score = self._cap_score(image_bgr, face_box)
        if cap_score > 0.60:
             confidence -= (cap_score * 0.30)
             
        return round(float(np.clip(confidence, 0.32, 0.94)), 2)

    def hair_color(self, image_bgr: np.ndarray, face_box: tuple[int, int, int, int]) -> str:
        x1, y1, x2, y2 = face_box
        h, w = image_bgr.shape[:2]
        face_h = max(y2 - y1, 1)
        face_w = max(x2 - x1, 1)
        
        # MIDTONE-ONLY REGION SAMPLING
        # Sample from 3 controlled regions where hair color is least affected by
        # sun highlights, shadow, or background bleed.
        
        # Region 1: Root-closest (just above face, closest to scalp)
        root_area = image_bgr[
            max(0, y1 - int(face_h * 0.30)) : max(0, y1 + int(face_h * 0.05)),
            max(0, x1 + int(face_w * 0.15)) : min(w, x2 - int(face_w * 0.15)),  # Narrower to avoid edge glare
        ]
        # Region 2: Side area (near ears, shielded from direct sunlight)
        side_left = image_bgr[
            max(0, y1 + int(face_h * 0.05)) : min(h, y1 + int(face_h * 0.45)),
            max(0, x1 - int(face_w * 0.30)) : max(0, x1 - int(face_w * 0.05)),
        ]
        side_right = image_bgr[
            max(0, y1 + int(face_h * 0.05)) : min(h, y1 + int(face_h * 0.45)),
            min(w, x2 + int(face_w * 0.05)) : min(w, x2 + int(face_w * 0.30)),
        ]
        pixels = []
        for region in [root_area, side_left, side_right]:
            if region.size > 0:
                pixels.append(region.reshape(-1, 3))
        if not pixels:
            return "black"
        all_pixels = np.concatenate(pixels, axis=0)
        hsv = cv2.cvtColor(all_pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
        lab = cv2.cvtColor(all_pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
        v = hsv[:, 2]
        s = hsv[:, 1]
        h_channel = hsv[:, 0]
        lab_l = lab[:, 0]
        lab_a = lab[:, 1]  # Green-Red axis
        lab_b = lab[:, 2]  # Blue-Yellow axis
        
        # --- HIGHLIGHT & BACKGROUND REMOVAL ---
        highlight_mask = (v > 200) & (s < 45)
        shadow_mask = (v < 25)
        pink_mask = (h_channel >= 140) & (h_channel <= 175) & (s >= 80)
        green_mask = (h_channel >= 35) & (h_channel <= 85) & (s >= 80) & (v >= 80)
        blue_mask = (h_channel >= 95) & (h_channel <= 135) & (s >= 80) & (v >= 80)
        skin_mask = (h_channel >= 3) & (h_channel <= 25) & (s >= 50) & (v >= 140)  # Skin bleed
        
        # MIDTONE FILTER: Keep only pixels in the 25th-75th percentile brightness
        # This removes sun-lit highlights AND deep shadows, leaving true hair pigment
        p25_v = float(np.percentile(v, 25))
        p75_v = float(np.percentile(v, 75))
        midtone_mask = (v >= p25_v) & (v <= p75_v)
        
        valid_mask = midtone_mask & ~highlight_mask & ~shadow_mask & ~pink_mask & ~green_mask & ~blue_mask & ~skin_mask
        if np.count_nonzero(valid_mask) < 30:
            # Fallback to wider range if midtone filter too aggressive
            valid_mask = (v >= 25) & (v <= 215) & (s >= 5) & ~highlight_mask & ~pink_mask & ~green_mask & ~blue_mask
        if not np.any(valid_mask):
            return "black"
            
        valid_v = v[valid_mask]
        valid_s = s[valid_mask]
        valid_h = h_channel[valid_mask]
        valid_lab_l = lab_l[valid_mask]
        valid_lab_b = lab_b[valid_mask]
        
        median_v = float(np.median(valid_v))
        median_s = float(np.median(valid_s))
        median_h = float(np.median(valid_h))
        median_lab_l = float(np.median(valid_lab_l))
        median_lab_b = float(np.median(valid_lab_b))
        
        # Warm lighting compensation (sunlight shifts hair toward orange/gold)
        warm_bias_mask = (h_channel >= 10) & (h_channel <= 35) & (s >= 60) & (v >= 80)
        warm_bias_ratio = float(np.mean(warm_bias_mask)) if len(h_channel) > 0 else 0.0
        
        # LAB-ANCHORED BLACK vs DARK BROWN SEPARATION
        # Black hair: very low LAB-L, low saturation (achromatic)
        # Dark brown hair: low-medium LAB-L, detectable warmth in LAB-b channel
        is_lab_warm = median_lab_b > 132  # Yellow-warm component visible
        is_lab_neutral = median_lab_b >= 122 and median_lab_b <= 135  # Neutral territory
        
        # Dynamic thresholds compensating for warm light
        black_thresh_v = 65 + int(warm_bias_ratio * 40)  # Raised from 80: harder to call black
        black_thresh_lab = 45 + int(warm_bias_ratio * 25)
        
        # --- CLASSIFICATION (LAB + HSV dual-anchored) ---
        # Rule 1: True black (very dark, achromatic, no warm undertone)
        if median_lab_l < black_thresh_lab and median_s < 70 and not is_lab_warm:
            return "black"
        if median_v < black_thresh_v and median_s < 70 and not is_lab_warm:
            return "black"
        
        # Rule 2: Auburn/red (high saturation, red hue)
        if median_s > 100 and (median_h < 15 or median_h > 170): 
            if median_v < 115:
                return "dark brown"  # Too dark for auburn
            return "auburn"
        
        # Rule 3: Blonde (high brightness, moderate saturation, warm hue)
        if median_v > 165 and median_s > 45 and median_h < 45 and warm_bias_ratio < 0.20:
            return "blonde"
        
        # Rule 4: Gray (high brightness, very low saturation)
        if median_v > 145 and median_s < 28:
            return "gray"
        
        # Rule 5: Dark brown vs brown (LAB warmth is the key separator)
        # Dark brown: warm undertone visible OR medium-dark luminance
        if median_v < 100 and is_lab_warm:
            return "dark brown"
        if median_lab_l < 75 and is_lab_neutral:
            return "dark brown"
        if median_v < 85 and median_s < 80:
            return "dark brown"
            
        # Rule 6: Light brown
        if median_v > 130 and median_s > 45 and warm_bias_ratio < 0.15:
            return "light brown"
        
        # Rule 7: Brown (the catch-all for medium-toned hair)
        if median_v >= 85 and median_v <= 145:
            return "brown"
        
        # Default: use LAB to make final call
        if median_lab_l < 70:
            return "dark brown"
        return "brown"

    def hair_color_confidence(self, image_bgr: np.ndarray, face_box: tuple[int, int, int, int]) -> float:
        x1, y1, x2, y2 = face_box
        h, w = image_bgr.shape[:2]
        face_h = max(y2 - y1, 1)
        face_w = max(x2 - x1, 1)
        
        # Sample from root area (same regions as hair_color)
        root_area = image_bgr[
            max(0, y1 - int(face_h * 0.30)) : max(0, y1 + int(face_h * 0.05)),
            max(0, x1 + int(face_w * 0.15)) : min(w, x2 - int(face_w * 0.15)),
        ]
        if root_area.size == 0:
            return 0.40  # No hair region visible at all
        
        hsv = cv2.cvtColor(root_area, cv2.COLOR_BGR2HSV)
        v = hsv[:, :, 2].ravel()
        s = hsv[:, :, 1].ravel()
        h_ch = hsv[:, :, 0].ravel()
        
        # Midtone pixel availability (25th-75th percentile brightness)
        p25 = float(np.percentile(v, 25))
        p75 = float(np.percentile(v, 75))
        midtone_mask = (v >= p25) & (v <= p75) & (v > 25) & (v < 215)
        midtone_count = int(np.count_nonzero(midtone_mask))
        total_pixels = len(v)
        
        # Pixel sufficiency score
        pixel_score = min(1.0, midtone_count / max(80, total_pixels * 0.15))
        
        # Warm-light contamination score (high warm bias = less reliable)
        warm_bias = float(np.mean((h_ch >= 10) & (h_ch <= 35) & (s >= 60) & (v >= 80)))
        warm_penalty = min(0.25, warm_bias * 0.5)
        
        # Color separation: narrow brightness range = ambiguous (black vs dark brown)
        brightness_range = p75 - p25
        separation_score = min(1.0, brightness_range / 45.0)
        
        # Very dark or very bright hair is easier to classify → higher confidence
        median_v = float(np.median(v))
        extremity_bonus = 0.08 if (median_v < 50 or median_v > 180) else 0.0
        
        confidence = 0.55 + pixel_score * 0.25 + separation_score * 0.12 + extremity_bonus - warm_penalty
        return round(float(np.clip(confidence, 0.35, 0.92)), 2)

    def detect_accessories(
        self,
        image_bgr: np.ndarray,
        face_bgr: np.ndarray,
        face_box: tuple[int, int, int, int],
        points,
    ) -> dict[str, bool | float | str | None]:
        transparent_score = self.transparent_glasses_detector(face_bgr, points)
        thick_score = self.thick_frame_glasses_detector(face_bgr, points)
        sunglasses_score = self.sunglasses_detector(face_bgr, points)
        
        cap_score = self._cap_score(image_bgr, face_box)
        cover_score = self._face_cover_score(face_bgr, points)
        heavy_makeup = self._makeup_score(face_bgr, points)
        
        res = {
            "transparent_glasses": transparent_score > 0.50,
            "thick_frame_glasses": thick_score > 0.50,
            "sunglasses": sunglasses_score > 0.60,
            "glasses": (transparent_score > 0.50) or (thick_score > 0.50) or (sunglasses_score > 0.60),
            "heavy_makeup": heavy_makeup > 0.60,
            "cap": cap_score > 0.70,
            "face_partially_covered": cover_score > 0.72,
            "heavy_makeup_score": round(heavy_makeup, 2),
            "cap_score": round(cap_score, 2),
            "face_cover_score": round(cover_score, 2),
            "transparent_glasses_score": round(transparent_score, 2),
            "thick_frame_glasses_score": round(thick_score, 2),
            "sunglasses_score": round(sunglasses_score, 2),
            "glasses_score": round(max([transparent_score, thick_score, sunglasses_score]), 2)
        }
        return res
        
    @staticmethod
    def _makeup_score(face_bgr: np.ndarray, points) -> float:
        if face_bgr.size == 0 or not points or len(points) < 468:
            return 0.0
        h, w = face_bgr.shape[:2]
        # Lip region indices
        lip_indices = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
        xs = [int(points[i].x * w) for i in lip_indices]
        ys = [int(points[i].y * h) for i in lip_indices]
        if not xs or not ys:
             return 0.0
        x1, x2 = max(0, min(xs)), min(w, max(xs))
        y1, y2 = max(0, min(ys)), min(h, max(ys))
        lips = face_bgr[y1:y2, x1:x2]
        if lips.size == 0:
            return 0.0
            
        ycrcb = cv2.cvtColor(lips, cv2.COLOR_BGR2YCrCb)
        cr = ycrcb[:, :, 1]
        
        # Lipstick/heavy tint often has very high Cr (redness) compared to natural skin
        # Normal skin Cr is around 133-145. Lipstick pushes Cr > 155.
        high_red = float(np.mean(cr > 155))
        very_high_red = float(np.mean(cr > 165))
        
        makeup_score = float(np.clip((high_red * 1.5) + (very_high_red * 2.0), 0.0, 1.0))
        return makeup_score

    @staticmethod
    def _dark_hair_ratio(region_bgr: np.ndarray) -> float:
        if region_bgr.size == 0:
            return 0.0
        hsv = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2HSV)
        return float(np.mean((hsv[:, :, 2] < 105) & (hsv[:, :, 1] > 18)))

    @classmethod
    def _facial_hair_features(cls, region_bgr: np.ndarray) -> dict[str, float]:
        """Detect facial hair by requiring BOTH follicle-level texture AND strand color.

        Returns:
            hair_score: [0, 1] where > 0.15 = detectable, > 0.35 = clear beard
            follicle_pattern: bool — True only when speckled strand micro-texture confirmed
        """
        if region_bgr.size == 0:
            return {"hair_score": 0.0, "follicle_pattern": False}
        hsv = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2HSV)
        value = hsv[:, :, 2]
        saturation = hsv[:, :, 1]
        gray = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2GRAY)

        skin_like = cls._skin_mask(region_bgr)
        has_enough_skin = np.count_nonzero(skin_like) >= int(region_bgr.shape[0] * region_bgr.shape[1] * 0.18)
        candidate_area = skin_like if has_enough_skin else np.ones_like(value, dtype=bool)

        # Dark strand detection — lowered from 118 to catch fair-skin stubble
        dark_texture_mask = (value < 138) & (saturation > 10) & candidate_area
        dark_ratio = float(np.mean(dark_texture_mask))

        # Shadow / ambient darkness signals (NOT beard)
        shadow_ratio = float(np.mean((value < 58) & (saturation < 25)))
        smile_shadow_ratio = float(np.mean((value < 88) & (saturation < 35)))
        sunlight_contrast = float(np.std(value)) / 128.0

        # ── MULTI-SCALE LAPLACIAN: Follicle strand detection ──────────────────────
        # Real beard/stubble has a distinctive fine-speckle pattern:
        #   - High power in ksize=1 (follicle micro-texture)
        #   - Rapid fall-off at ksize=5 (not smooth surface)
        # Lip creases, jaw shadows, and makeup DO NOT produce this pattern.
        lap_fine   = float(cv2.Laplacian(gray, cv2.CV_64F, ksize=1).var())
        lap_medium = float(cv2.Laplacian(gray, cv2.CV_64F, ksize=3).var())
        lap_coarse = float(cv2.Laplacian(gray, cv2.CV_64F, ksize=5).var())

        fine_coarse_ratio   = lap_fine / max(lap_coarse, 1.0)
        medium_coarse_ratio = lap_medium / max(lap_coarse, 1.0)

        # SHADOW UNIFORMITY CHECK: Real jaw shadows have very low inter-pixel variance
        # at fine scale. Beard stubble is speckled and has high fine-scale variance.
        # Compute spatial variance in 3x3 blocks as shadow detector.
        h_r, w_r = gray.shape[:2]
        block_size = max(3, min(h_r, w_r) // 6)
        shadow_uniform_score = 0.0
        if h_r >= block_size * 2 and w_r >= block_size * 2:
            try:
                # Sample 4 blocks from lower-face region
                blocks = [
                    gray[:block_size, :block_size],
                    gray[:block_size, -block_size:],
                    gray[-block_size:, :block_size],
                    gray[-block_size:, -block_size:],
                ]
                block_vars = [float(b.var()) for b in blocks if b.size > 0]
                if block_vars:
                    # Very low block variance = uniform shadow, not beard speckle
                    avg_block_var = float(np.mean(block_vars))
                    shadow_uniform_score = float(np.clip(1.0 - avg_block_var / 180.0, 0.0, 1.0))
            except Exception:
                pass

        # ── HAIR CONTAMINATION GUARD ──────────────────────────────────────────────
        # CRITICAL FIX: Curly/long hair falling over the chin mimics beard texture.
        # Key geometric distinction:
        #   - Real beard: dark texture concentrated in BOTTOM-CENTER (grows FROM skin upward)
        #   - Falling curly hair: dark texture distributed TOP-TO-BOTTOM uniformly + on SIDES
        # This is the most common failure mode for curly-haired women.
        is_hair_contamination = False
        if h_r >= 6 and w_r >= 6:
            top_third    = gray[:h_r // 3, :]
            bottom_third = gray[2 * h_r // 3:, :]
            center_col   = gray[:, w_r // 4 : 3 * w_r // 4]
            side_cols_l  = gray[:, :w_r // 4]
            side_cols_r  = gray[:, 3 * w_r // 4:]
            side_cols    = np.concatenate([side_cols_l, side_cols_r], axis=1) if side_cols_l.size > 0 and side_cols_r.size > 0 else side_cols_l

            top_dark    = float(np.mean(top_third    < 85)) if top_third.size    > 0 else 0.0
            bottom_dark = float(np.mean(bottom_third < 85)) if bottom_third.size > 0 else 0.0
            center_dark = float(np.mean(center_col   < 85)) if center_col.size   > 0 else 0.0
            side_dark   = float(np.mean(side_cols    < 85)) if side_cols.size    > 0 else 0.0

            top_vs_bottom = top_dark / max(bottom_dark, 0.01)
            side_vs_center = side_dark / max(center_dark, 0.01)

            # Hair contamination: top has ≥ 65% darkness of bottom (uniform fall)
            # OR sides are ≥ 90% as dark as center (lateral curls, not chin beard)
            is_hair_contamination = (
                top_vs_bottom   > 0.65   # Uniform top-to-bottom = falling hair
                or side_vs_center > 0.88  # Side-dominant = loose curls, not chin beard
            )

        # HAIR CONTAMINATION GATE: If curly/falling hair detected → no follicle possible.
        # Otherwise, apply strict multi-scale follicle tests.
        if is_hair_contamination:
            is_follicle_pattern = False
        else:
            is_follicle_pattern = (
                fine_coarse_ratio > 2.8     # Speckle falls off fast at coarser scales
                and lap_fine > 120          # Minimum absolute texture power
                and dark_ratio > 0.08       # Some actual dark pixels present
                and shadow_ratio < 0.50     # Not dominated by deep uniform shadow
                and shadow_uniform_score < 0.65  # Not a uniform shadow block
            )

        # ── BROADER TEXTURE ANALYSIS ──────────────────────────────────────────────
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        edge_density = cls._edge_density(region_bgr)
        color_consistency = 1.0 - min(1.0, float(np.std(saturation)) / 55.0)

        texture_score = min(1.0, lap_var / 580.0)
        edge_score = min(1.0, edge_density / 0.18)

        # ── SHADOW PENALTY ────────────────────────────────────────────────────────
        # Penalize heavily when shadows dominate — real stubble coexists with texture
        shadow_penalty = min(0.85, shadow_ratio * 1.4 + smile_shadow_ratio * 0.5 + sunlight_contrast * 0.25)

        # ── FOLLICLE BONUS ────────────────────────────────────────────────────────
        follicle_bonus = 0.18 if is_follicle_pattern else 0.0

        # GATE: Without minimum texture evidence, return zero
        beard_texture_score = (texture_score + edge_score) / 2.0
        if beard_texture_score < 0.16 or (texture_score < 0.10 and not is_follicle_pattern):
            return {"hair_score": 0.0, "follicle_pattern": False}

        score = (
            dark_ratio * 0.20
            + texture_score * 0.30
            + edge_score * 0.24
            + color_consistency * 0.10
            + follicle_bonus
            + min(0.08, fine_coarse_ratio * 0.025)
        )
        final_score = float(np.clip(score - shadow_penalty, 0.0, 1.0))
        return {"hair_score": final_score, "follicle_pattern": is_follicle_pattern}

    @staticmethod
    def _lower_face_visibility(face_bgr: np.ndarray) -> float:
        if face_bgr.size == 0:
            return 0.0
        h, w = face_bgr.shape[:2]
        lower = face_bgr[int(h * 0.48) : int(h * 0.95), int(w * 0.18) : int(w * 0.82)]
        if lower.size == 0:
            return 0.0
        hsv = cv2.cvtColor(lower, cv2.COLOR_BGR2HSV)
        value = hsv[:, :, 2]
        saturation = hsv[:, :, 1]
        extreme_dark = float(np.mean(value < 28))
        extreme_bright = float(np.mean(value > 245))
        flat_shadow = float(np.mean((value < 75) & (saturation < 24)))
        contrast = min(1.0, float(np.std(value)) / 58.0)
        return float(np.clip(1.0 - extreme_dark * 1.3 - extreme_bright * 1.1 - flat_shadow * 0.45 + contrast * 0.12, 0.25, 1.0))

    @staticmethod
    def _skin_mask(region_bgr: np.ndarray) -> np.ndarray:
        if region_bgr.size == 0:
            return np.zeros(region_bgr.shape[:2], dtype=bool)
        ycrcb = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2YCrCb)
        hsv = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2HSV)
        return (
            (ycrcb[:, :, 1] >= 128)
            & (ycrcb[:, :, 1] <= 182)
            & (ycrcb[:, :, 2] >= 72)
            & (ycrcb[:, :, 2] <= 152)
            & (hsv[:, :, 2] >= 34)
            & (hsv[:, :, 2] <= 242)
        )

    @staticmethod
    def _edge_density(region_bgr: np.ndarray, mask: np.ndarray | None = None) -> float:
        if region_bgr.size == 0:
            return 0.0
        gray = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 60, 150)
        if mask is not None:
             edges = cv2.bitwise_and(edges, edges, mask=mask)
             return float(np.sum(edges > 0) / max(1, np.count_nonzero(mask)))
        return float(np.mean(edges > 0))

    @staticmethod
    def _wave_texture_score(region_bgr: np.ndarray, mask: np.ndarray | None = None) -> float:
        if region_bgr.size == 0:
            return 0.0
        gray = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        gray = clahe.apply(gray)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        magnitude = cv2.magnitude(grad_x, grad_y)
        if mask is not None:
             magnitude = cv2.bitwise_and(magnitude, magnitude, mask=mask)
             if float(np.sum(magnitude) / max(1, np.count_nonzero(mask))) < 4.0:
                  return 0.0
        else:
             if float(np.mean(magnitude)) < 4.0:
                  return 0.0

        angles = (np.arctan2(grad_y, grad_x) + np.pi) % np.pi
        active = magnitude > np.percentile(magnitude[mask > 0] if mask is not None else magnitude, 68)
        if mask is not None:
             active = active & (mask > 0)
             
        if np.count_nonzero(active) < max(20, int(np.count_nonzero(mask) * 0.03 if mask is not None else gray.size * 0.03)):
            return 0.0
        hist, _ = np.histogram(angles[active], bins=9, range=(0, np.pi), weights=magnitude[active])
        total = float(np.sum(hist))
        if total <= 0:
            return 0.0
        probs = hist / total
        entropy = -float(np.sum(probs * np.log(probs + 1e-6))) / np.log(len(hist))
        edge_ratio = float(np.sum(active) / max(1, np.count_nonzero(mask) if mask is not None else active.size))
        return min(1.0, (entropy * 0.62) + (min(edge_ratio / 0.24, 1.0) * 0.38))

    @staticmethod
    def _curl_texture_score(region_bgr: np.ndarray, mask: np.ndarray | None = None) -> float:
        if region_bgr.size == 0:
            return 0.0
        gray = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        gray = clahe.apply(gray)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        edges = cv2.Canny(gray, 30, 100)
        if mask is not None:
             edges = cv2.bitwise_and(edges, edges, mask=mask)
             edge_density = float(np.sum(edges > 0) / max(1, np.count_nonzero(mask)))
        else:
             edge_density = float(np.mean(edges > 0))
             
        if edge_density < 0.018:
            return 0.0
        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        magnitude = cv2.magnitude(grad_x, grad_y)
        angles = (np.arctan2(grad_y, grad_x) + np.pi) % np.pi
        if mask is not None:
             magnitude = cv2.bitwise_and(magnitude, magnitude, mask=mask)
             active = magnitude > np.percentile(magnitude[mask > 0], 62)
             active = active & (mask > 0)
        else:
             active = magnitude > np.percentile(magnitude, 62)
             
        if np.count_nonzero(active) < max(24, int((np.count_nonzero(mask) if mask is not None else gray.size) * 0.025)):
            return 0.0
        hist, _ = np.histogram(angles[active], bins=12, range=(0, np.pi), weights=magnitude[active])
        probs = hist / max(float(np.sum(hist)), 1e-6)
        entropy = -float(np.sum(probs * np.log(probs + 1e-6))) / np.log(len(hist))
        lap_var = min(1.0, float(cv2.Laplacian(gray, cv2.CV_64F).var()) / 900.0)
        local_repetition = min(1.0, edge_density / 0.16)
        return float(np.clip(entropy * 0.42 + lap_var * 0.34 + local_repetition * 0.24, 0.0, 1.0))

    @staticmethod
    def _curl_radius_estimation(region_bgr: np.ndarray, mask: np.ndarray | None = None) -> float:
        if region_bgr.size == 0:
            return 0.0
        gray = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(gray, 30, 100)
        if mask is not None:
            edges = cv2.bitwise_and(edges, edges, mask=mask)
        dist = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)
        if mask is not None:
             dist = cv2.bitwise_and(dist, dist, mask=mask)
             active = dist[mask > 0]
        else:
             active = dist
        if active.size == 0:
            return 0.0
        return min(1.0, float(np.percentile(active, 80)) / 15.0)

    @staticmethod
    def _loop_compactness_score(region_bgr: np.ndarray, mask: np.ndarray | None = None) -> float:
        if region_bgr.size == 0:
            return 0.0
        gray = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2GRAY)
        if mask is not None:
             lap_var = float(cv2.Laplacian(cv2.bitwise_and(gray, gray, mask=mask), cv2.CV_64F).var())
        else:
             lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        return min(1.0, lap_var / 1200.0)

    @staticmethod
    def _spiral_repetition_score(region_bgr: np.ndarray, mask: np.ndarray | None = None) -> float:
        """Detect repeating spiral/curl patterns via edge autocorrelation proxy.
        
        High spiral repetition indicates tightly packed repeated curl structures
        (tight curly, coily) vs single broad waves (wavy).
        """
        if region_bgr.size == 0:
            return 0.0
        gray = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        edges = cv2.Canny(gray, 40, 110)
        if mask is not None:
            edges = cv2.bitwise_and(edges, edges, mask=mask)
        
        # Count connected components in edges as proxy for repeated structures
        num_labels, _ = cv2.connectedComponents(edges)
        area = np.count_nonzero(mask) if mask is not None else edges.size
        if area < 100:
            return 0.0
        # Normalize by area — more components per area = more spiral repetition
        density = (num_labels - 1) / max(1.0, area / 500.0)
        return float(np.clip(density / 8.0, 0.0, 1.0))

    @staticmethod
    def _hairstyle_hierarchy_label(
        texture: str,
        style: str,
        volume: float,
        layering: float,
        asymmetry: float,
        length: str,
        curl_density: float,
        radius: float,
        compactness: float,
        ponytail_val: float,
        style_scores: dict[str, float],
    ) -> str:
        """Map raw texture+style into detailed matrimony hairstyle hierarchy labels.
        
        Hierarchy:
        - side-part, slick-back, voluminous, layered
        - curly-wavy mix, tight curls, puffed hair
        - bun, ponytail, fade, buzz cut, bald
        - natural straight, natural wavy, natural curly
        """
        # Structural styles take priority
        if style == "bald":
            return "bald"
        if style == "buzz cut":
            return "buzz cut"
        if style == "bun":
            return "bun"
        if ponytail_val > 0.55 or style == "ponytail":
            return "ponytail"
        if style == "fade":
            return "fade"
        if style == "slick_back":
            return "slick-back"
        if style == "undercut":
            return "undercut"
        
        # Texture-based detailed labels
        if texture == "coily":
            if volume > 0.65:
                return "puffed coily"
            return "coily"
        
        if texture == "tight_curly":
            if volume > 0.60:
                return "puffed tight curls"
            return "tight curls"
        
        if texture == "curly":
            if layering > 0.55:
                return "layered curly"
            if volume > 0.65:
                return "voluminous curly"
            if curl_density > 0.50 and radius < 0.40:
                return "tight curls"
            return "curly"
        
        if texture == "wavy":
            if curl_density > 0.30:
                return "curly-wavy mix"
            if layering > 0.55:
                return "layered wavy"
            if volume > 0.65:
                return "voluminous wavy"
            if asymmetry > 0.30:
                return "side-part wavy"
            return "wavy"
        
        # Straight hair with structural detail
        if texture == "straight":
            if asymmetry > 0.35:
                return "side-part"
            if layering > 0.55:
                return "layered"
            if volume > 0.65:
                return "voluminous straight"
            if volume < 0.20:
                return "flat straight"
            return "straight"
        
        # Default
        if volume > 0.65:
            return "voluminous"
        if layering > 0.55:
            return "layered"
        return "natural"

    @staticmethod
    def _hair_length_score(
        side_hair: float,
        strongest_side: float,
        average_side: float,
        head_hair_ratio: float,
        top_dark_ratio: float,
    ) -> float:
        # Heavily prioritize side extension and shoulders rather than top/head area.
        return float(
            np.clip(
                side_hair * 0.35
                + strongest_side * 0.35
                + average_side * 0.20
                + head_hair_ratio * 0.05
                + top_dark_ratio * 0.05,
                0.0,
                1.0,
            )
        )

    @staticmethod
    def _volume_score(image_bgr: np.ndarray, face_box: tuple[int, int, int, int]) -> float:
        x1, y1, x2, y2 = face_box
        h, w = image_bgr.shape[:2]
        face_w = max(x2 - x1, 1)
        face_h = max(y2 - y1, 1)
        halo = image_bgr[
            max(0, y1 - int(face_h * 0.55)) : min(h, y2 + int(face_h * 0.25)),
            max(0, x1 - int(face_w * 0.65)) : min(w, x2 + int(face_w * 0.65)),
        ]
        if halo.size == 0:
            return 0.0
        hsv = cv2.cvtColor(halo, cv2.COLOR_BGR2HSV)
        hair = (hsv[:, :, 2] < 145) & (hsv[:, :, 1] > 14)
        return float(np.clip(np.mean(hair) * 2.1, 0.0, 1.0))

    @staticmethod
    def _bun_score(image_bgr: np.ndarray, face_box: tuple[int, int, int, int]) -> float:
        x1, y1, x2, y2 = face_box
        h, w = image_bgr.shape[:2]
        face_w = max(x2 - x1, 1)
        face_h = max(y2 - y1, 1)
        top_back = image_bgr[
            max(0, y1 - int(face_h * 0.85)) : max(1, y1 - int(face_h * 0.15)),
            max(0, x1 - int(face_w * 0.35)) : min(w, x2 + int(face_w * 0.35)),
        ]
        if top_back.size == 0:
            return 0.0
        hair_ratio = FallbackAttributeAnalyzer._dark_hair_ratio(top_back)
        circularity = 1.0 - min(1.0, abs(top_back.shape[0] - top_back.shape[1]) / max(top_back.shape[:2]))
        return float(np.clip(hair_ratio * 0.72 + circularity * 0.28, 0.0, 1.0))

    @staticmethod
    def _undercut_score(image_bgr: np.ndarray, face_box: tuple[int, int, int, int]) -> float:
        x1, y1, x2, y2 = face_box
        h, w = image_bgr.shape[:2]
        face_w = max(x2 - x1, 1)
        face_h = max(y2 - y1, 1)
        top = image_bgr[max(0, y1 - int(face_h * 0.38)) : max(1, y1), max(0, x1) : min(w, x2)]
        sides = image_bgr[max(0, y1 - int(face_h * 0.15)) : min(h, y1 + int(face_h * 0.42)), max(0, x1 - int(face_w * 0.45)) : min(w, x2 + int(face_w * 0.45))]
        if top.size == 0 or sides.size == 0:
            return 0.0
        top_hair = FallbackAttributeAnalyzer._dark_hair_ratio(top)
        side_hair = FallbackAttributeAnalyzer._dark_hair_ratio(sides)
        return float(np.clip((top_hair - side_hair) * 1.7, 0.0, 1.0))

    @staticmethod
    def _slick_back_score(top_bgr: np.ndarray, head_bgr: np.ndarray) -> float:
        if top_bgr.size == 0 or head_bgr.size == 0:
            return 0.0
        top_texture = cv2.Laplacian(cv2.cvtColor(top_bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        head_hair = FallbackAttributeAnalyzer._dark_hair_ratio(head_bgr)
        wave = FallbackAttributeAnalyzer._wave_texture_score(top_bgr)
        return float(np.clip(head_hair * 0.45 + (1.0 - min(1.0, top_texture / 420.0)) * 0.35 + wave * 0.20, 0.0, 1.0))

    @staticmethod
    def _hair_visibility_penalty(image_bgr: np.ndarray, face_box: tuple[int, int, int, int]) -> float:
        x1, y1, x2, y2 = face_box
        h, w = image_bgr.shape[:2]
        face_h = max(y2 - y1, 1)
        touches_top = y1 < int(face_h * 0.18)
        touches_side = x1 < int((x2 - x1) * 0.12) or (w - x2) < int((x2 - x1) * 0.12)
        return (0.12 if touches_top else 0.0) + (0.08 if touches_side else 0.0)

    @classmethod
    def _bilateral_side_hair_darkness(cls, image_bgr: np.ndarray, face_box: tuple[int, int, int, int]) -> float:
        ratios = cls._side_hair_darkness(image_bgr, face_box, width_scale=0.35, lower_scale=0.45)
        return min(ratios) if len(ratios) == 2 else 0.0

    @staticmethod
    def _side_hair_darkness(
        image_bgr: np.ndarray,
        face_box: tuple[int, int, int, int],
        width_scale: float,
        lower_scale: float,
    ) -> list[float]:
        x1, y1, x2, y2 = face_box
        h, w = image_bgr.shape[:2]
        face_w = max(x2 - x1, 1)
        face_h = max(y2 - y1, 1)
        lower_start = max(0, y2 - int(face_h * 0.10))
        lower_end = min(h, y2 + int(face_h * lower_scale))
        left = image_bgr[lower_start:lower_end, max(0, x1 - int(face_w * width_scale)) : x1]
        right = image_bgr[lower_start:lower_end, x2 : min(w, x2 + int(face_w * width_scale))]
        ratios = []
        for region in [left, right]:
            if region.size == 0:
                continue
            hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
            ratios.append(float(np.mean(hsv[:, :, 2] < 130)))
        return ratios

    @staticmethod
    def _side_shadow_score(image_bgr: np.ndarray, face_box: tuple[int, int, int, int]) -> float:
        x1, y1, x2, y2 = face_box
        h, w = image_bgr.shape[:2]
        face_w = max(x2 - x1, 1)
        face_h = max(y2 - y1, 1)
        regions = [
            image_bgr[max(0, y1) : min(h, y2), max(0, x1 - int(face_w * 0.6)) : x1],
            image_bgr[max(0, y1) : min(h, y2), x2 : min(w, x2 + int(face_w * 0.6))],
        ]
        scores = []
        for region in regions:
            if region.size == 0:
                continue
            hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
            gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
            low_sat_dark = np.mean((hsv[:, :, 2] < 105) & (hsv[:, :, 1] < 28))
            low_texture = 1.0 - min(1.0, float(cv2.Laplacian(gray, cv2.CV_64F).var()) / 520.0)
            scores.append(float(low_sat_dark * 0.65 + low_texture * 0.35))
        return max(scores) if scores else 0.0

    @staticmethod
    def _ponytail_score(image_bgr: np.ndarray, face_box: tuple[int, int, int, int]) -> float:
        x1, y1, x2, y2 = face_box
        h, w = image_bgr.shape[:2]
        face_w = max(x2 - x1, 1)
        face_h = max(y2 - y1, 1)
        # Strict rear convergence: ponytail requires hair gathered at the back,
        # often leaving the immediate sides of the lower face cleaner than loose hair.
        back = image_bgr[
            max(0, y1 + int(face_h * 0.15)) : min(h, y2 + int(face_h * 0.45)),
            max(0, x1 - int(face_w * 0.65)) : min(w, x2 + int(face_w * 0.65)),
        ]
        neck_center = image_bgr[
            min(h, y2 - int(face_h * 0.20)) : min(h, y2 + int(face_h * 0.45)),
            max(0, x1 + int(face_w * 0.25)) : min(w, x2 - int(face_w * 0.25)),
        ]
        sides_jaw = image_bgr[
            min(h, y2 - int(face_h * 0.25)) : min(h, y2 + int(face_h * 0.15)),
            max(0, x1 - int(face_w * 0.45)) : min(w, x2 + int(face_w * 0.45)),
        ]
        if back.size == 0 or neck_center.size == 0:
            return 0.0
        back_hair = FallbackAttributeAnalyzer._dark_hair_ratio(back)
        neck_hair = FallbackAttributeAnalyzer._dark_hair_ratio(neck_center)
        side_hair = FallbackAttributeAnalyzer._dark_hair_ratio(sides_jaw) if sides_jaw.size > 0 else 0.0
        
        # Must have EXTREME rear convergence (neck dense, sides explicitly clear)
        if neck_hair - side_hair < 0.40 or neck_hair < 0.50 or side_hair > 0.15:
             return 0.0
             
        return float(np.clip(neck_hair * 0.65 + back_hair * 0.35 - side_hair * 0.45, 0.0, 1.0))

    @staticmethod
    def _get_eye_lens_stats(face_bgr: np.ndarray, points) -> dict[str, dict[str, float]]:
        if face_bgr.size == 0 or not points or len(points) < 468:
            return {}
        h, w = face_bgr.shape[:2]
        
        def _get_expanded_box(indices, expand_ratio=1.4):
            xs = [int(points[i].x * w) for i in indices]
            ys = [int(points[i].y * h) for i in indices]
            if not xs or not ys: return 0, 0, 0, 0
            cx, cy = sum(xs)/len(xs), sum(ys)/len(ys)
            w_box = max(xs) - min(xs)
            h_box = max(ys) - min(ys)
            x1 = max(0, int(cx - w_box/2 * expand_ratio))
            x2 = min(w, int(cx + w_box/2 * expand_ratio))
            y1 = max(0, int(cy - h_box/2 * expand_ratio))
            y2 = min(h, int(cy + h_box/2 * expand_ratio))
            return x1, y1, x2, y2

        lx1, ly1, lx2, ly2 = _get_expanded_box([33, 160, 158, 133, 153, 144], 1.8)
        rx1, ry1, rx2, ry2 = _get_expanded_box([362, 385, 387, 263, 373, 380], 1.8)
        bx1, by1, bx2, by2 = _get_expanded_box([168, 197, 6, 8], 1.6)
        
        left_region = face_bgr[ly1:ly2, lx1:lx2]
        right_region = face_bgr[ry1:ry2, rx1:rx2]
        bridge_region = face_bgr[by1:by2, bx1:bx2]
        
        if left_region.size == 0 or right_region.size == 0 or bridge_region.size == 0:
             return {}
             
        def _analyze_lens(region):
             gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
             hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
             edges = cv2.Canny(gray, 50, 150)
             horizontal = cv2.morphologyEx(edges, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, region.shape[1]//8), 1)))
             thick = cv2.morphologyEx(edges, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, region.shape[1]//8), 3)))
             return {
                 "frame": float(np.mean(horizontal > 0)),
                 "thick": float(np.mean(thick > 0)),
                 "dark": float(np.mean(hsv[:, :, 2] < 55)),
                 "reflection": float(np.mean((hsv[:, :, 2] > 215) & (hsv[:, :, 1] < 45))),
                 "frame_darkness": float(np.mean((hsv[:, :, 2] < 60) & (horizontal > 0)))
             }
             
        l_stats = _analyze_lens(left_region)
        r_stats = _analyze_lens(right_region)
        
        b_gray = cv2.cvtColor(bridge_region, cv2.COLOR_BGR2GRAY)
        b_horizontal = cv2.morphologyEx(cv2.Canny(b_gray, 50, 150), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(5, bridge_region.shape[1]//4), 1)))
        bridge_score = min(1.0, float(np.mean(b_horizontal > 0)) * 30.0)
        
        left_width = abs(points[133].x - points[33].x) * w
        right_width = abs(points[263].x - points[362].x) * w
        yaw_ratio = min(left_width, right_width) / max(max(left_width, right_width), 1e-6)
        
        return {
             "left": l_stats, 
             "right": r_stats, 
             "bridge_score": bridge_score,
             "yaw_ratio": yaw_ratio,
             "left_width": left_width,
             "right_width": right_width
        }

    @staticmethod
    def transparent_glasses_detector(face_bgr: np.ndarray, points) -> float:
        stats = FallbackAttributeAnalyzer._get_eye_lens_stats(face_bgr, points)
        if not stats: return 0.0
        
        if stats["yaw_ratio"] < 0.55:
            dominant = stats["left"] if stats["left_width"] > stats["right_width"] else stats["right"]
            frame = min(1.0, dominant["frame"] * 25.0)
            reflection = min(1.0, dominant["reflection"] * 3.0)
        else:
            frame = min(1.0, min(stats["left"]["frame"], stats["right"]["frame"]) * 25.0)
            reflection = min(1.0, min(stats["left"]["reflection"], stats["right"]["reflection"]) * 3.0)
            
        bridge_req = 0.15 if stats["yaw_ratio"] < 0.55 else 0.22
        structure = min(1.0, frame * 0.6 + stats["bridge_score"] * 0.4)
        
        # Require strong frame structure AND bridge to avoid false positives from
        # cheek highlights, smiling eye glints, and skin reflections
        if structure > 0.55 and stats["bridge_score"] > bridge_req and reflection > 0.10:
             return float(np.clip(structure + reflection * 0.5, 0.0, 1.0))
        return 0.0

    @staticmethod
    def thick_frame_glasses_detector(face_bgr: np.ndarray, points) -> float:
        stats = FallbackAttributeAnalyzer._get_eye_lens_stats(face_bgr, points)
        if not stats: return 0.0
        
        base_glasses = FallbackAttributeAnalyzer.transparent_glasses_detector(face_bgr, points)
        if base_glasses < 0.20: return 0.0
        
        if stats["yaw_ratio"] < 0.55:
            dominant = stats["left"] if stats["left_width"] > stats["right_width"] else stats["right"]
            thick = min(1.0, dominant["thick"] * 25.0)
            frame_dark = dominant["frame_darkness"]
        else:
            thick = min(1.0, min(stats["left"]["thick"], stats["right"]["thick"]) * 25.0)
            frame_dark = (stats["left"]["frame_darkness"] + stats["right"]["frame_darkness"]) / 2
            
        if thick > 0.25 and frame_dark > 0.08:
             return float(np.clip(thick + base_glasses * 0.4, 0.0, 1.0))
        return 0.0

    @staticmethod
    def sunglasses_detector(face_bgr: np.ndarray, points) -> float:
        stats = FallbackAttributeAnalyzer._get_eye_lens_stats(face_bgr, points)
        if not stats: return 0.0
        
        base_glasses = FallbackAttributeAnalyzer.transparent_glasses_detector(face_bgr, points)
        if base_glasses < 0.40: return 0.0
        
        if stats["yaw_ratio"] < 0.55:
            dominant = stats["left"] if stats["left_width"] > stats["right_width"] else stats["right"]
            dark = min(1.0, dominant["dark"] * 1.5)
        else:
            dark = min(1.0, min(stats["left"]["dark"], stats["right"]["dark"]) * 1.5)
            
        # Dark region must be substantial — smiling eyes have some shadow but not uniform darkness
        if dark > 0.50:
             return float(np.clip(dark * 1.2 + base_glasses * 0.3, 0.0, 1.0))
        return 0.0

    @staticmethod
    def _cap_score(image_bgr: np.ndarray, face_box: tuple[int, int, int, int]) -> float:
        x1, y1, x2, y2 = face_box
        h, w = image_bgr.shape[:2]
        face_h = max(y2 - y1, 1)
        upper = image_bgr[max(0, y1 - int(face_h * 0.65)) : max(1, y1 - int(face_h * 0.08)), max(0, x1 - int((x2 - x1) * 0.25)) : min(w, x2 + int((x2 - x1) * 0.25))]
        if upper.size == 0:
            return 0.0
        hsv = cv2.cvtColor(upper, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(upper, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 55, 140)
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(5, upper.shape[1] // 12), 1))
        brim = cv2.morphologyEx(edges, cv2.MORPH_OPEN, horizontal_kernel)
        brim_score = min(1.0, float(np.mean(brim > 0)) * 36.0)
        if brim_score < 0.28:
            return 0.0
        low_texture = 1.0 - min(1.0, cv2.Laplacian(gray, cv2.CV_64F).var() / 500.0)
        solid_color = float(np.mean((hsv[:, :, 1] > 35) & (hsv[:, :, 2] > 35)))
        solid_mono = float(np.mean(hsv[:, :, 1] < 35))
        solid = max(solid_color, solid_mono)
        return float(np.clip(brim_score * 0.58 + solid * 0.24 + low_texture * 0.18, 0.0, 1.0))

    @staticmethod
    def _face_cover_score(face_bgr: np.ndarray, points) -> float:
        if face_bgr.size == 0:
            return 1.0
        h, w = face_bgr.shape[:2]
        lower = face_bgr[int(h * 0.50) : int(h * 0.92), int(w * 0.18) : int(w * 0.82)]
        if lower.size == 0:
            return 0.0
        hsv = cv2.cvtColor(lower, cv2.COLOR_BGR2HSV)
        non_skin = np.mean(~FallbackAttributeAnalyzer._skin_mask(lower))
        flat_foreign = np.mean((hsv[:, :, 1] > 50) & (hsv[:, :, 2] > 70))
        if non_skin < 0.62 or flat_foreign < 0.36:
            return 0.0
        return float(np.clip(non_skin * 0.56 + flat_foreign * 0.44, 0.0, 1.0))
