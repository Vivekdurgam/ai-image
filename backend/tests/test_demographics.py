import unittest
from unittest.mock import patch

import numpy as np

from backend.app.services.demographics import DemographicsAnalyzer


class DemographicsAnalyzerTests(unittest.TestCase):
    def test_gender_labels_are_normalized(self) -> None:
        analyzer = DemographicsAnalyzer()

        self.assertEqual(analyzer._normalize_gender("female"), "Woman")
        self.assertEqual(analyzer._normalize_gender("Man"), "Man")
        self.assertEqual(analyzer._normalize_gender(0), "Woman")
        self.assertEqual(analyzer._normalize_gender(1), "Man")

    def test_primary_face_matched_model_wins_conflict(self) -> None:
        analyzer = DemographicsAnalyzer()

        with (
            patch.object(analyzer, "_analyze_with_insightface", return_value="Woman"),
            patch.object(analyzer, "_analyze_with_deepface", return_value="Man"),
        ):
            result = analyzer.analyze(
                image_path="unused.jpg",
                image_bgr=np.zeros((20, 20, 3), dtype=np.uint8),
                face_crop_bgr=np.zeros((10, 10, 3), dtype=np.uint8),
                face_box=(0, 0, 10, 10),
            )

        self.assertEqual(result["gender"], "Woman")

    def test_matching_model_votes_return_gender(self) -> None:
        analyzer = DemographicsAnalyzer()

        with (
            patch.object(analyzer, "_analyze_with_insightface", return_value="Woman"),
            patch.object(analyzer, "_analyze_with_deepface", return_value="Woman"),
        ):
            result = analyzer.analyze(
                image_path="unused.jpg",
                image_bgr=np.zeros((20, 20, 3), dtype=np.uint8),
                face_crop_bgr=np.zeros((10, 10, 3), dtype=np.uint8),
                face_box=(0, 0, 10, 10),
            )

        self.assertEqual(result["gender"], "Woman")

    def test_moderate_beard_probability_does_not_override_woman_prediction(self) -> None:
        label, confidence = DemographicsAnalyzer._weighted_gender_vote(
            insightface_gender="Woman",
            deepface_gender=None,
            facial_hair_probability=0.62,
            jaw_masculinity_score=0.20,
            eyebrow_density_score=0.10,
        )

        self.assertEqual(label, "Woman")
        self.assertLess(confidence, 0.86)


if __name__ == "__main__":
    unittest.main()
