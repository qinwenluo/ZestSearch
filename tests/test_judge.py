"""Offline tests for the public answer matching and evidence-only QA client."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tools.judge.llm_as_judge import LLMAsAJudge


class AnswerJudgeTests(unittest.TestCase):
    def setUp(self):
        openai = Mock()
        with patch.dict(sys.modules, {"openai": openai}):
            self.judge = LLMAsAJudge("http://unused/v1", "test", "test-model")
        self.addCleanup(self.judge.close)
        self.completions = openai.OpenAI.return_value.chat.completions.create

    def reply(self, text):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])

    def test_match_requires_a_complete_affirmative_verdict(self):
        for verdict, expected in (("Correct", True), (" correct. ", True), ("Wrong", False),
                                  ("Incorrect", False), ("Not correct", False), ("", False)):
            with self.subTest(verdict=verdict):
                self.completions.return_value = self.reply(verdict)
                self.assertIs(self.judge.model_based_match("question", "target", "answer"), expected)

    def test_batch_preserves_order_and_legacy_spelling(self):
        rows = [dict(question="q", golden_answer="a", model_answer=value) for value in ("a", "b")]
        for method in (self.judge.batch_model_based_match, self.judge.是batch_model_based_match):
            self.completions.side_effect = [self.reply("Correct"), self.reply("Wrong")]
            self.assertEqual(method(rows), [True, False])

    def test_answer_uses_supplied_materials(self):
        self.completions.return_value = self.reply(" Paris ")
        self.assertEqual(self.judge.model_based_answer("Paris is the capital.", "Which city?"), "Paris")
        prompt = self.completions.call_args.kwargs["messages"][-1]["content"]
        self.assertIn("Paris is the capital.", prompt)
        self.assertIn("Which city?", prompt)


if __name__ == "__main__":
    unittest.main()
