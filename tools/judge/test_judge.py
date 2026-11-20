import os

from llm_as_judge import LLMAsAJudge

judge = LLMAsAJudge(base_url='http://10.191.84.38:8001/v1', api_key=os.environ["LLM_JUDGE_API_KEY"], model='DeepSeek-V3.1')

# Single evaluation
result = judge.model_based_match(
    question="What is the capital of France?", golden_answer="Paris", model_answer="Paris is the capital city of France"
)
print(f"Evaluation result: {result}")

# Batch evaluation
evaluations = [
    {"question": "What is 1+1?", "golden_answer": "2", "model_answer": "The answer is 2"},
    {"question": "How many moons does Earth have?", "golden_answer": "1", "model_answer": "Earth has one natural satellite, the Moon"},
]
 
batch_results = judge.batch_model_based_match(evaluations)
print(f"Batch evaluation results: {batch_results}")

# Explicit close (optional)
judge.close()
