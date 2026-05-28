from dataclasses import dataclass, field

import cv2
import numpy as np

from ..services.model_registry import model_registry


@dataclass(frozen=True)
class ImageQuality:
    blur_score: float
    exposure_score: float
    contrast_score: float
    face_size_ratio: float
    is_extremely_blurry: bool
    is_extreme_lighting: bool
    notes: list[str] = field(default_factory=list)


class RobustImagePreprocessor:
    """Production image normalization for unconstrained social/mobile photos."""

    def prepare_for_detection(self, image_bgr: np.ndarray) -> np.ndarray:
        if image_bgr.size == 0:
            return image_bgr
        balanced = self._warm_sunlight_compensation(image_bgr)
        balanced = self._gray_world_color_constancy(balanced)
        balanced = self._reduce_shadows(balanced)
        balanced = self._normalize_brightness(balanced)
        balanced = self._gamma_correct(balanced)
        return self._adaptive_contrast(balanced, clip_limit=1.2)

    def enhance_face_crop(self, face_bgr: np.ndarray) -> np.ndarray:
        if face_bgr.size == 0:
            return face_bgr

        enhanced = self._upscale_small_face(face_bgr)
        enhanced = self._optional_super_resolution(enhanced)
        enhanced = self._warm_sunlight_compensation(enhanced)
        enhanced = self._gray_world_color_constancy(enhanced)
        enhanced = self._reduce_shadows(enhanced)
        enhanced = self._normalize_brightness(enhanced)
        enhanced = self._gamma_correct(enhanced)

        # Mobile/social photos often contain compression noise and mild hand shake.
        # Denoise first, then sharpen adaptively so landmarks and iris edges survive.
        if min(enhanced.shape[:2]) < 360 or self.blur_score(enhanced) < 120:
            enhanced = cv2.fastNlMeansDenoisingColored(enhanced, None, 3, 3, 7, 21)
        enhanced = self._adaptive_contrast(enhanced, clip_limit=1.35)
        enhanced = self._adaptive_sharpen(enhanced)
        if self.blur_score(enhanced) < 65:
            enhanced = self._optional_face_restore(enhanced)
        return enhanced

    def quality(self, image_bgr: np.ndarray, face_bgr: np.ndarray) -> ImageQuality:
        gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
        blur = self.blur_score(face_bgr)
        dark_ratio = float(np.mean(gray < 18))
        bright_ratio = float(np.mean(gray > 248))
        exposure_score = max(0.0, 1.0 - max(dark_ratio, bright_ratio) * 2.4)
        contrast_score = min(1.0, float(np.std(gray)) / 58.0)

        image_h, image_w = image_bgr.shape[:2]
        face_h, face_w = face_bgr.shape[:2]
        face_size_ratio = (face_h * face_w) / max(image_h * image_w, 1)

        notes = []
        if blur < 28:
            notes.append("Mild blur was corrected with denoising and adaptive sharpening.")
        if exposure_score < 0.50:
            notes.append("Uneven lighting was normalized before analysis.")
        if face_size_ratio < 0.014:
            notes.append("A small or distant face was enlarged before landmark extraction.")

        return ImageQuality(
            blur_score=blur,
            exposure_score=exposure_score,
            contrast_score=contrast_score,
            face_size_ratio=face_size_ratio,
            is_extremely_blurry=blur < 14,
            is_extreme_lighting=dark_ratio > 0.62 or bright_ratio > 0.62,
            notes=notes,
        )

    @staticmethod
    def blur_score(image_bgr: np.ndarray) -> float:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    @staticmethod
    def _upscale_small_face(face_bgr: np.ndarray) -> np.ndarray:
        h, w = face_bgr.shape[:2]
        smallest = min(h, w)
        if smallest >= 220:
            return face_bgr
        scale = min(4.0, 220.0 / max(smallest, 1))
        new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
        return cv2.resize(face_bgr, new_size, interpolation=cv2.INTER_LANCZOS4)

    @staticmethod
    def _gray_world_color_constancy(image_bgr: np.ndarray) -> np.ndarray:
        image = image_bgr.astype(np.float32)
        means = np.mean(image.reshape(-1, 3), axis=0)
        gray_mean = float(np.mean(means))
        scales = gray_mean / np.maximum(means, 1.0)
        scales = np.clip(scales, 0.72, 1.32)
        return np.clip(image * scales, 0, 255).astype(np.uint8)

    @staticmethod
    def _normalize_brightness(image_bgr: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        median_l = float(np.median(l_channel))
        target_l = 142.0
        delta = np.clip(target_l - median_l, -36, 36)
        adjusted_l = np.clip(l_channel.astype(np.float32) + delta, 0, 255).astype(np.uint8)
        return cv2.cvtColor(cv2.merge([adjusted_l, a_channel, b_channel]), cv2.COLOR_LAB2BGR)

    @staticmethod
    def _gamma_correct(image_bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        median = max(float(np.median(gray)), 1.0)
        gamma = float(np.clip(np.log(0.56) / np.log(median / 255.0), 0.72, 1.45))
        table = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
        return cv2.LUT(image_bgr, table)

    @staticmethod
    def _adaptive_contrast(image_bgr: np.ndarray, clip_limit: float) -> np.ndarray:
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        
        # Adaptive Local Contrast Recovery for HDR compression
        clahe = cv2.createCLAHE(clipLimit=clip_limit * 0.85, tileGridSize=(8, 8))
        enhanced_l = clahe.apply(l_channel)
        return cv2.cvtColor(cv2.merge([enhanced_l, a_channel, b_channel]), cv2.COLOR_LAB2BGR)

    @staticmethod
    def _reduce_shadows(image_bgr: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        kernel = max(15, (min(image_bgr.shape[:2]) // 9) | 1)
        background = cv2.GaussianBlur(l_channel, (kernel, kernel), 0)
        
        # Adaptive Local Contrast Recovery (Universal Social-Media Robustness)
        # HDR Compression: Lift shadows safely, protect highlights
        lifted = cv2.addWeighted(l_channel, 1.35, background, -0.35, 12)
        lifted_float = lifted.astype(np.float32)
        
        # Compress blown-out highlights stronger for HDR selfies and cinematic edits
        highlight_mask = (l_channel > 185).astype(np.float32)
        lifted_float = lifted_float * (1.0 - highlight_mask * 0.16)
        
        lifted_final = np.clip(lifted_float, 0, 255).astype(np.uint8)
        return cv2.cvtColor(cv2.merge([lifted_final, a_channel, b_channel]), cv2.COLOR_LAB2BGR)

    @staticmethod
    def _adaptive_sharpen(image_bgr: np.ndarray) -> np.ndarray:
        blur = RobustImagePreprocessor.blur_score(image_bgr)
        amount = 0.25 if blur > 180 else 0.42 if blur > 70 else 0.62
        sigma = 1.0 if min(image_bgr.shape[:2]) >= 260 else 0.75
        smoothed = cv2.GaussianBlur(image_bgr, (0, 0), sigma)
        return cv2.addWeighted(image_bgr, 1.0 + amount, smoothed, -amount, 0)

    @staticmethod
    def _optional_super_resolution(face_bgr: np.ndarray) -> np.ndarray:
        try:
            enhancer = model_registry.super_resolution
            if enhancer is None:
                return face_bgr
            result = enhancer.enhance(face_bgr)
            return result[0] if isinstance(result, tuple) else result
        except Exception:
            return face_bgr

    @staticmethod
    def _optional_face_restore(face_bgr: np.ndarray) -> np.ndarray:
        try:
            restorer = model_registry.face_restorer
            if restorer is None:
                return face_bgr
            result = restorer.enhance(face_bgr)
            return result[0] if isinstance(result, tuple) else result
        except Exception:
            return face_bgr

    @staticmethod
    def _warm_sunlight_compensation(image_bgr: np.ndarray) -> np.ndarray:
        """Correct warm sunlight / tungsten / golden-hour color cast.
        
        Warm lighting shifts skin-tone toward orange and hair-color toward
        gold/auburn. Detect via LAB b* channel (yellow axis) and HSV hue
        distribution, then apply proportional correction toward neutral.
        """
        if image_bgr.size == 0:
            return image_bgr
        
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        
        # LAB b* channel: >128 = yellow/warm, <128 = blue/cool
        # Neutral lighting has median b* around 128-132
        median_b = float(np.median(b_ch))
        median_a = float(np.median(a_ch))
        
        # Detect warm bias: median b* > 138 indicates warm lighting
        warm_threshold = 138
        if median_b <= warm_threshold:
            return image_bgr  # No warm correction needed
        
        # Calculate correction strength (proportional to warmth)
        warm_excess = median_b - warm_threshold
        correction_strength = min(0.65, warm_excess / 30.0)  # Cap at 65% correction
        
        # Shift b* channel toward neutral (128)
        b_float = b_ch.astype(np.float32)
        b_corrected = b_float - warm_excess * correction_strength
        b_corrected = np.clip(b_corrected, 0, 255).astype(np.uint8)
        
        # Also slightly correct a* if it's warm-shifted (reddish cast)
        if median_a > 133:
            a_float = a_ch.astype(np.float32)
            a_excess = median_a - 133
            a_corrected = a_float - a_excess * correction_strength * 0.5
            a_corrected = np.clip(a_corrected, 0, 255).astype(np.uint8)
        else:
            a_corrected = a_ch
        
        corrected_lab = cv2.merge([l_ch, a_corrected, b_corrected])
        return cv2.cvtColor(corrected_lab, cv2.COLOR_LAB2BGR)
