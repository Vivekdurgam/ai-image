import unittest

from backend.app.db.vector_store import FaceVectorStore


class ResemblancePercentageTests(unittest.TestCase):
    def test_similarity_below_floor_has_zero_percentage(self) -> None:
        self.assertEqual(FaceVectorStore._resemblance_percentage(0.19), 0)

    def test_middle_similarity_has_middle_percentage(self) -> None:
        self.assertEqual(FaceVectorStore._resemblance_percentage(0.425), 50)

    def test_strong_similarity_is_capped_at_hundred_percentage(self) -> None:
        self.assertEqual(FaceVectorStore._resemblance_percentage(0.80), 100)


if __name__ == "__main__":
    unittest.main()
