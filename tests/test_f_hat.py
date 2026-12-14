import math
import unittest
from unittest.mock import patch

from f_hat import CoverageEvidence, FHatEvaluator, IndicatorCredit, iou_score


class IoUTest(unittest.TestCase):
    def test_jaccard_identity_and_boundaries(self):
        self.assertEqual(iou_score(1, 1), 1)
        self.assertEqual(iou_score(0, 0), 0)
        self.assertEqual(iou_score(0, 1), 0)
        self.assertAlmostEqual(iou_score(0.5, 0.5), 1 / 3)
        for invalid in (-0.1, 1.1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                iou_score(invalid, 0.5)

    @patch("f_hat.ChatOpenAI")
    def test_precision_penalizes_noise_and_duplicates(self, client):
        catalog = [{"id": str(i), "name": f"Показатель {i}"} for i in range(3)]
        evaluator = FHatEvaluator(catalog, api_key="local-test-key")
        client.return_value.with_structured_output.assert_called_once_with(
            CoverageEvidence, method="json_schema", strict=True)
        invoke = client.return_value.with_structured_output.return_value.invoke
        invoke.side_effect = [
            CoverageEvidence(recall=0.5, assessments=[IndicatorCredit(indicator_id="0", useful_credit=1.0)], reason="прямой"),
            CoverageEvidence(recall=0.5, assessments=[IndicatorCredit(indicator_id=str(i), useful_credit=float(i == 0)) for i in range(3)], reason="два лишних"),
            CoverageEvidence(recall=0.5, assessments=[IndicatorCredit(indicator_id=str(i), useful_credit=0.5) for i in range(2)], reason="дубль"),
        ]
        clean = evaluator.evaluate("цель", "задача", [1, 0, 0])
        noisy = evaluator.evaluate("цель", "задача", [1, 1, 1])
        duplicate = evaluator.evaluate("цель", "задача", [1, 1, 0])
        self.assertEqual(clean.score, 0.5)
        self.assertAlmostEqual(noisy.score, 0.25)
        self.assertLess(duplicate.score, clean.score)
        self.assertNotIn("local-test-key", str(evaluator.metadata()))

    @patch("f_hat.ChatOpenAI")
    def test_invalid_assignments_and_empty_set(self, client):
        evaluator = FHatEvaluator([{"id": "a", "name": "A"}, {"id": "b", "name": "B"}], api_key="local-test-key")
        invoke = client.return_value.with_structured_output.return_value.invoke
        self.assertEqual(evaluator.evaluate("цель", "задача", [0, 0]).score, 0)
        invoke.assert_not_called()
        for vector in ([1], [True, 0], [1, 2]):
            with self.assertRaises(ValueError):
                evaluator.evaluate("цель", "задача", vector)
        for ids in (("a", "a"), ("a", "unknown"), ("a",)):
            invoke.return_value = CoverageEvidence(
                recall=0.5, reason="ошибка идентификаторов",
                assessments=[IndicatorCredit(indicator_id=i, useful_credit=1.0) for i in ids])
            with self.assertRaises(ValueError):
                evaluator.evaluate("цель", "задача", [1, 1])


if __name__ == "__main__":
    unittest.main()
