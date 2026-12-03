import logging
from typing import Any

logger = logging.getLogger(__name__)


class LLMAsAJudge:
    """Optional OpenAI-compatible client for answer matching and evidence-only QA."""

    def __init__(self, base_url: str, api_key: str, model: str):
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=30.0, max_retries=3)
        self.model = model

    def model_based_match(self, question: str, golden_answer: Any, model_answer: str) -> bool:
        """Model-based answer matching"""
        prompt = f"""
Please determine whether the model’s answer is consistent with the reference answer:

Question: {question}
Model Answer: {model_answer}
Reference Answer: {golden_answer}

Evaluation Criteria:
1. The model answer must accurately respond to the question and be consistent with the reference answer in meaning.
2. For numerical questions, the values must be equal or very close.
3. For textual questions, the core meaning must be correct.
4. Differences in wording or language are allowed as long as the core answer is the same.
5. If the model answer includes the correct answer and does not contain conflicting information, it is also considered correct.

Please respond only with "Correct" or "Wrong". Do not provide any additional explanation.
"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a professional judge who evaluates the correctness of answers based on given criteria.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_tokens=10,
            )

            judgment = response.choices[0].message.content.strip()
            logger.debug(f"LLM judgment result: {judgment}")

            # Match the complete verdict, ignoring case and a trailing period.
            return judgment.casefold().removesuffix(".") == "correct"

        except Exception as e:
            logger.error(f"LLM judgment error: {e}")
            return False

    def model_based_answer(self, materials: str, question: str) -> str:
        """Answer a question using only the provided materials."""
        prompt = f"""
Please answer the question using only the provided materials.

Materials:
{materials}

Question: {question}

Requirements:
1. Use only the information in the materials.
2. If the answer cannot be determined from the materials, reply with "Unknown".
3. Reply with only the short answer, without explanation.
"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You answer questions strictly from the provided materials.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=64,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"LLM answer generation error: {e}")
            return ""

    def batch_model_based_match(self, evaluations: list[dict]) -> list[bool]:
        """
        Batch evaluation of answers

        Args:
            evaluations: List of dictionaries containing question, golden_answer, model_answer

        Returns:
            list[bool]: Judgment result for each answer
        """
        results = []
        for eval_data in evaluations:
            try:
                result = self.model_based_match(
                    question=eval_data["question"],
                    golden_answer=eval_data["golden_answer"],
                    model_answer=eval_data["model_answer"],
                )
                results.append(result)
            except Exception as e:
                logger.error(f"Batch evaluation error: {e}")
                results.append(False)
        return results

    # Compatibility with the original exported spelling.
    是batch_model_based_match = batch_model_based_match

    def close(self):
        """Close client connection"""
        if hasattr(self, "client"):
            self.client.close()

    def __del__(self):
        """Auto close on destruction"""
        self.close()

