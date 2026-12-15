import json
import unittest
from unittest.mock import Mock, patch

from app.modules.optimizer.source_generator import LLMSourcePatchGenerator


class BatchingTests(unittest.TestCase):

    def setUp(self):
        self.llm = Mock()
        self.llm.chat.return_value = json.dumps({
            "no_change": True,
            "reason": "Test response",
        })

        self.reports = []

        for i in range(100):
            hypothesis = {
                "hypothesis_id": (
                    "check_required_answer_facts"
                    if i < 70
                    else "check_claim_grounding"
                ),
                "advice": (
                    "Check answer completeness."
                    if i < 70
                    else "Check evidence grounding."
                ),
            }

            self.reports.append({
                "report_index": i,
                "hypotheses": [hypothesis],
            })

    def get_payload(self, batch_size):
        self.llm.reset_mock()

        generator = LLMSourcePatchGenerator(
            self.llm,
            batch_size=batch_size,
        )

        with patch(
            "app.modules.optimizer.source_generator.skim_prompt",
            return_value="Test prompt",
        ), patch(
            "app.modules.optimizer.source_generator.editable_rules",
            return_value=["- Check the evidence."],
        ):
            generator.generate("agent source", self.reports)

        self.llm.chat.assert_called_once()

        messages = self.llm.chat.call_args.args[0]
        return json.loads(messages[1]["content"])

    def test_100_reports(self):
        payload = self.get_payload(25)

        self.assertEqual(payload["reports_count"], 100)
        self.assertEqual(len(payload["hypotheses"]), 2)

        first, second = payload["hypotheses"]

        self.assertEqual(first["occurrences"], 70)
        self.assertEqual(second["occurrences"], 30)

        self.assertEqual(first["report_index"], 0)
        self.assertEqual(second["report_index"], 70)

    def test_batch_size_independence(self):
        expected = self.get_payload(25)

        for size in (1, 10, 30, 50, 100):
            with self.subTest(batch_size=size):
                self.assertEqual(
                    self.get_payload(size),
                    expected,
                )

    def test_duplicate_hypothesis(self):
        self.reports[0]["hypotheses"].append(
            self.reports[0]["hypotheses"][0].copy()
        )

        payload = self.get_payload(25)

        self.assertEqual(
            payload["hypotheses"][0]["occurrences"],
            70,
        )

    def test_invalid_batch_size(self):
        for size in (0, -1, True, 2.5):
            with self.subTest(batch_size=size):
                with self.assertRaises(ValueError):
                    LLMSourcePatchGenerator(
                        self.llm,
                        batch_size=size,
                    )


if __name__ == "__main__":
    unittest.main()
