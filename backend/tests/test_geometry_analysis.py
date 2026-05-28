import unittest

from backend.app.services.geometry_analysis import GeometryAnalyzer
from backend.app.services.landmarks import LandmarkPoint


class GeometryAnalyzerFaceShapeTests(unittest.TestCase):
    def test_balanced_face_with_broad_jaw_is_square(self) -> None:
        shape = GeometryAnalyzer._face_shape(1.0, 1.32, 0.90, 1.0, 0.87, 0.68)

        self.assertEqual(shape, "square")

    def test_longer_face_with_broad_jaw_is_not_square(self) -> None:
        shape = GeometryAnalyzer._face_shape(1.0, 1.48, 0.90, 1.0, 0.87, 0.68)

        self.assertEqual(shape, "rectangle")

    def test_short_soft_face_is_round(self) -> None:
        shape = GeometryAnalyzer._face_shape(1.0, 1.26, 0.84, 1.0, 0.80, 0.58)

        self.assertEqual(shape, "round")

    def test_short_broad_face_is_not_forced_to_square(self) -> None:
        shape = GeometryAnalyzer._face_shape(1.0, 1.10, 0.84, 1.0, 0.85, 0.75)

        self.assertEqual(shape, "round")

    def test_borderline_jaw_width_is_not_called_broad(self) -> None:
        jawline = GeometryAnalyzer._jawline(0.85, 1.0, 0.75, 1.10)

        self.assertEqual(jawline, "soft jawline")

    def test_defined_jawline_is_not_overclassified_as_sharp(self) -> None:
        jawline = GeometryAnalyzer._jawline(0.84, 1.0, 0.61, 1.20, edge_score=0.34, angle_score=0.26)

        self.assertEqual(jawline, "defined jawline")

    def test_sharp_jawline_requires_strong_contour_and_angle(self) -> None:
        jawline = GeometryAnalyzer._jawline(0.82, 1.0, 0.52, 1.20, edge_score=0.50, angle_score=0.48)

        self.assertEqual(jawline, "sharp jawline")

    def test_single_edge_signal_does_not_force_sharp_jawline(self) -> None:
        jawline = GeometryAnalyzer._jawline(0.82, 1.0, 0.52, 1.20, edge_score=0.58, angle_score=0.12)

        self.assertEqual(jawline, "defined jawline")

    def test_moderate_nose_ratio_is_straight_not_broad(self) -> None:
        self.assertEqual(GeometryAnalyzer._nose_shape(1.05, 1.0), "straight nose")

    def test_large_eye_width_can_be_reported_large(self) -> None:
        self.assertEqual(GeometryAnalyzer._eye_size(0.215, 1.0), "large")

    def test_almond_eye_shape_is_not_forced_to_hooded(self) -> None:
        self.assertEqual(GeometryAnalyzer._eye_shape(0.34, 0.10, eyelid_openness=0.24), "almond")

    def test_confidence_scores_are_bounded(self) -> None:
        face_confidence = GeometryAnalyzer._shape_confidence(0.18, 0.30, 1.0, 0.82, 0.58)
        jaw_confidence = GeometryAnalyzer._jawline_confidence(0.18, 0.30, 0.35, 0.25)

        self.assertGreaterEqual(face_confidence, 0.0)
        self.assertLessEqual(face_confidence, 1.0)
        self.assertGreaterEqual(jaw_confidence, 0.0)
        self.assertLessEqual(jaw_confidence, 1.0)

    def test_turned_face_is_not_reliable_for_detailed_geometry(self) -> None:
        points = [LandmarkPoint(0.5, 0.5, 0.0) for _ in range(468)]
        points[234] = LandmarkPoint(0.1, 0.5, 0.0)
        points[454] = LandmarkPoint(0.9, 0.5, 0.0)
        points[1] = LandmarkPoint(0.7, 0.5, 0.0)

        self.assertFalse(GeometryAnalyzer.has_reliable_frontal_pose(points))

    def test_mildly_turned_face_is_still_usable_for_estimated_geometry(self) -> None:
        points = [LandmarkPoint(0.5, 0.5, 0.0) for _ in range(468)]
        points[234] = LandmarkPoint(0.1, 0.5, 0.0)
        points[454] = LandmarkPoint(0.9, 0.5, 0.0)
        points[1] = LandmarkPoint(0.64, 0.5, 0.0)

        self.assertFalse(GeometryAnalyzer.has_reliable_frontal_pose(points))
        self.assertTrue(GeometryAnalyzer.has_usable_frontal_pose(points))

    def test_strongly_turned_face_is_not_usable_for_estimated_geometry(self) -> None:
        points = [LandmarkPoint(0.5, 0.5, 0.0) for _ in range(468)]
        points[234] = LandmarkPoint(0.1, 0.5, 0.0)
        points[454] = LandmarkPoint(0.9, 0.5, 0.0)
        points[1] = LandmarkPoint(0.75, 0.5, 0.0)

        self.assertFalse(GeometryAnalyzer.has_usable_frontal_pose(points))


if __name__ == "__main__":
    unittest.main()
