import unittest

import numpy as np

from backend.app.services.color_analysis import ColorAnalyzer
from backend.app.services.landmarks import LandmarkPoint


class EyeColorReliabilityTests(unittest.TestCase):
    def test_dark_skin_patch_is_not_reported_as_fair(self) -> None:
        face = np.full((120, 100, 3), (45, 65, 95), dtype=np.uint8)

        self.assertEqual(ColorAnalyzer().skin_tone(face, []), "dark brown")

    def test_medium_skin_patch_is_reported_as_medium(self) -> None:
        face = np.full((120, 100, 3), (80, 105, 145), dtype=np.uint8)

        self.assertEqual(ColorAnalyzer().skin_tone(face, []), "medium brown")

    def test_wheatish_skin_patch_is_not_reported_as_fair(self) -> None:
        face = np.full((120, 100, 3), (120, 150, 185), dtype=np.uint8)

        self.assertEqual(ColorAnalyzer().skin_tone(face, []), "light medium")

    def test_mid_light_skin_patch_uses_allowed_light_label(self) -> None:
        face = np.full((120, 100, 3), (135, 155, 190), dtype=np.uint8)

        self.assertIn(ColorAnalyzer().skin_tone(face, []), {"light", "light medium"})

    def test_eye_color_is_unknown_without_refined_iris_landmarks(self) -> None:
        face = np.full((200, 160, 3), 120, dtype=np.uint8)

        self.assertEqual(ColorAnalyzer().eye_color(face, []), "uncertain")

    def test_very_dark_iris_pixels_are_reported_as_black(self) -> None:
        face = np.full((200, 160, 3), 180, dtype=np.uint8)
        self._paint_iris(face, 56, 85, (18, 18, 18))
        self._paint_iris(face, 104, 85, (18, 18, 18))
        points = self._iris_points(56, 85, 104, 85, face.shape)

        self.assertEqual(ColorAnalyzer().eye_color(face, points), "black")

    def test_blue_iris_pixels_are_reported_as_blue(self) -> None:
        face = np.full((200, 160, 3), 180, dtype=np.uint8)
        self._paint_iris(face, 56, 85, (150, 95, 45))
        self._paint_iris(face, 104, 85, (150, 95, 45))
        points = self._iris_points(56, 85, 104, 85, face.shape)

        self.assertEqual(ColorAnalyzer().eye_color(face, points), "blue")

    def test_tiny_iris_regions_are_uncertain(self) -> None:
        face = np.full((80, 60, 3), 180, dtype=np.uint8)
        points = self._iris_points(20, 30, 40, 30, face.shape, radius=1)

        self.assertEqual(ColorAnalyzer().eye_color(face, points), "uncertain")

    def test_brown_iris_with_bright_reflection_is_not_gray(self) -> None:
        face = np.full((200, 160, 3), 185, dtype=np.uint8)
        self._paint_iris(face, 56, 85, (35, 55, 95))
        self._paint_iris(face, 104, 85, (35, 55, 95))
        self._paint_iris(face, 58, 83, (235, 235, 235), radius=2)
        self._paint_iris(face, 106, 83, (235, 235, 235), radius=2)
        points = self._iris_points(56, 85, 104, 85, face.shape)

        self.assertIn(ColorAnalyzer().eye_color(face, points), {"brown", "dark brown"})

    @staticmethod
    def _paint_iris(face: np.ndarray, x: int, y: int, bgr: tuple[int, int, int], radius: int = 7) -> None:
        yy, xx = np.ogrid[: face.shape[0], : face.shape[1]]
        mask = (xx - x) ** 2 + (yy - y) ** 2 <= radius**2
        face[mask] = bgr

    @staticmethod
    def _iris_points(
        left_x: int,
        left_y: int,
        right_x: int,
        right_y: int,
        shape: tuple[int, int, int],
        radius: int = 7,
    ) -> list[LandmarkPoint]:
        h, w = shape[:2]
        points = [LandmarkPoint(0.5, 0.5, 0.0) for _ in range(478)]
        for start, cx, cy in [(468, left_x, left_y), (473, right_x, right_y)]:
            coords = [
                (cx, cy),
                (cx - radius, cy),
                (cx, cy - radius),
                (cx + radius, cy),
                (cx, cy + radius),
            ]
            for offset, (x, y) in enumerate(coords):
                points[start + offset] = LandmarkPoint(x / w, y / h, 0.0)
        return points


if __name__ == "__main__":
    unittest.main()
