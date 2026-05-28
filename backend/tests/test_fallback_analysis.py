import unittest

import numpy as np

from backend.app.services.fallback_analysis import FallbackAttributeAnalyzer


class FallbackHairstyleTests(unittest.TestCase):
    def test_beard_is_never_predicted_for_women(self) -> None:
        face = np.full((180, 140, 3), 160, dtype=np.uint8)
        face[105:165, 35:105] = (35, 35, 35)

        label = FallbackAttributeAnalyzer().beard_style(face, gender="Woman")

        self.assertEqual(label, "no beard")

    def test_flat_shadow_is_not_treated_as_full_beard(self) -> None:
        face = np.full((180, 140, 3), 170, dtype=np.uint8)
        face[105:165, 35:105] = (55, 55, 55)

        label = FallbackAttributeAnalyzer().beard_style(face, gender="Man")

        self.assertIn(label, {"no beard", "stubble"})

    def test_hairstyle_always_returns_label_for_bright_image(self) -> None:
        image = np.full((240, 200, 3), 220, dtype=np.uint8)

        label = FallbackAttributeAnalyzer().hairstyle(image, (50, 60, 150, 190))

        self.assertIn(label, {"bald", "buzz cut", "short hair", "long hair"})

    def test_short_hair_is_not_mislabeled_from_one_dark_side_region(self) -> None:
        image = np.full((300, 300, 3), 210, dtype=np.uint8)
        image[55:110, 100:200] = (35, 35, 35)
        image[145:235, 55:100] = (20, 20, 20)

        label = FallbackAttributeAnalyzer().hairstyle(image, (100, 90, 200, 230))

        self.assertNotEqual(label, "long hair")

    def test_short_hair_is_not_mislabeled_from_sideburns_near_face(self) -> None:
        image = np.full((300, 300, 3), 220, dtype=np.uint8)
        image[55:110, 100:200] = (35, 35, 35)
        image[130:185, 65:100] = (25, 25, 25)
        image[130:185, 200:235] = (25, 25, 25)

        label = FallbackAttributeAnalyzer().hairstyle(image, (100, 90, 200, 230))

        self.assertEqual(label, "short hair")

    def test_long_hair_can_be_detected_when_it_falls_mostly_on_one_side(self) -> None:
        image = np.full((360, 360, 3), 220, dtype=np.uint8)
        image[40:120, 120:240] = (35, 35, 35)
        image[110:300, 220:320] = (25, 25, 25)
        image[185:300, 70:120] = (45, 45, 45)

        label = FallbackAttributeAnalyzer().hairstyle(image, (120, 90, 240, 230))

        self.assertEqual(label, "long hair")

    def test_wavy_hair_texture_is_not_labeled_straight(self) -> None:
        image = np.full((360, 360, 3), 220, dtype=np.uint8)
        x = np.arange(95, 265)
        for offset in range(0, 70, 10):
            y = (58 + offset + 8 * np.sin((x - 95) / 13.0)).astype(int)
            image[y, x] = (30, 30, 30)
            image[np.clip(y + 1, 0, 359), x] = (45, 45, 45)
        image[55:128, 112:248] = np.minimum(image[55:128, 112:248], np.array([80, 80, 80], dtype=np.uint8))

        label = FallbackAttributeAnalyzer().hairstyle(image, (120, 90, 240, 230))

        self.assertEqual(label, "wavy hair")


if __name__ == "__main__":
    unittest.main()
