from typing import Dict, Tuple, Any

class FailureDetectionEngine:
    def __init__(self):
        # Configurable thresholds for dynamic failure detection
        self.YAW_APPROX_THRESHOLD = 15.0
        self.YAW_DEGRADE_THRESHOLD = 25.0
        self.YAW_FAIL_THRESHOLD = 35.0
        self.MIN_FACE_SIZE = 120
        self.MIN_LIGHTING_SCORE = 0.6
        self.MAX_GLASSES_GLARE = 0.3
        self.MIN_HAIR_VISIBILITY = 0.8
        self.MIN_BLUR_SCORE = 100.0

    def analyze_quality(self, metrics: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]], list]:
        """
        Takes raw image quality metrics and returns reliability flags, reasons, and notes.
        Returns:
            metrics (dict): Original metrics.
            reliability (dict): Dictionary mapping attribute groups to their reliability state.
            notes (list): Human-readable reasoning notes.
        """
        yaw = abs(metrics.get("yaw", 0.0))
        face_size = metrics.get("face_size_pixels", 250)
        lighting = metrics.get("lighting_score", 0.9)
        glasses_detected = metrics.get("glasses_detected", False)
        glare = metrics.get("glasses_glare", 0.0)
        hair_vis = metrics.get("hair_visibility", 0.95)
        blur = metrics.get("blur_score", 500.0)

        reliability = {
            "geometry": {"reliable": True, "reason": None, "status": "ok"},
            "eyes": {"reliable": True, "reason": None, "status": "ok"},
            "skin_tone": {"reliable": True, "reason": None, "status": "ok"},
            "hair": {"reliable": True, "reason": None, "status": "ok"}
        }
        notes = []

        # 1. Pose-Aware Analysis & Geometry
        if yaw > self.YAW_FAIL_THRESHOLD:
            reliability["geometry"] = {"reliable": False, "reason": "strong side angle", "status": "disabled"}
            notes.append(f"Face angle ({yaw}°) too large. Geometry analysis disabled.")
        elif yaw > self.YAW_DEGRADE_THRESHOLD:
            reliability["geometry"] = {"reliable": False, "reason": "side angle", "status": "approximate"}
            notes.append(f"Face angle ({yaw}°) reduced geometry reliability. Values approximate.")
        elif yaw > self.YAW_APPROX_THRESHOLD:
            notes.append(f"Slight side angle ({yaw}°). Geometry confidence reduced.")

        if face_size < self.MIN_FACE_SIZE:
            reliability["geometry"] = {"reliable": False, "reason": "face too small", "status": "approximate"}
            notes.append(f"Detected face too small ({face_size}px) for precise geometry analysis.")

        # 2. Eye Analysis (Glasses Fallback)
        if glasses_detected and glare > self.MAX_GLASSES_GLARE:
            reliability["eyes"] = {"reliable": False, "reason": "iris occluded by reflection", "status": "uncertain"}
            notes.append("Glasses reflection reduced iris accuracy.")
        elif glasses_detected:
            # We have glasses but low glare. We can still try, but mark it.
            notes.append("Glasses detected, eye analysis proceeding with caution.")

        # 3. Skin Tone
        if lighting < self.MIN_LIGHTING_SCORE:
            reliability["skin_tone"] = {"reliable": False, "reason": "poor lighting / shadow imbalance", "status": "uncertain"}
            notes.append("Skin tone affected by strong lighting imbalance.")
            
        # 4. Hairstyle
        if hair_vis < self.MIN_HAIR_VISIBILITY:
            reliability["hair"] = {"reliable": False, "reason": "hair partially cropped", "status": "uncertain"}
            notes.append("Hair visibility was partially blocked.")
            
        # Global blur check
        if blur < self.MIN_BLUR_SCORE:
            notes.append("High image blur detected. All confidence scores reduced.")

        return metrics, reliability, notes
