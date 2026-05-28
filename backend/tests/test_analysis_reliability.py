import unittest

from backend.app.services.analysis_pipeline import FaceAnalysisPipeline


class AnalysisReliabilityTests(unittest.TestCase):
    def test_missing_landmarks_produces_explanatory_note(self) -> None:
        notes = FaceAnalysisPipeline._analysis_notes([])

        self.assertTrue(notes)
        self.assertIn("not reported", notes[0])

    def test_registered_catalogue_without_close_match_has_clear_message(self) -> None:
        message = FaceAnalysisPipeline._similarity_message([], True)

        self.assertIn("No close", message)

    def test_mild_pose_geometry_estimate_has_explanatory_note(self) -> None:
        points = [object() for _ in range(468)]
        notes = FaceAnalysisPipeline._analysis_notes(
            points,
            has_reliable_geometry=False,
            has_geometry_estimate=True,
        )

        self.assertIn("estimated", notes[0])


if __name__ == "__main__":
    unittest.main()
