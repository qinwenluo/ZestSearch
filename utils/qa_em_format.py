# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import re


def is_valid_sequence(text):
    text = text.replace("\r\n", "\n")

    # 1. Find assistant marker
    assistant_mark = re.search(r"<\|im_start\|>\s*assistant\b", text, re.IGNORECASE)
    if not assistant_mark:
        return False, "Missing assistant marker"

    content = text[assistant_mark.end():]

    # 2. Extract tags
    tag_pattern = re.compile(
        r"<(?P<tag>think|question)\s*>\s*(?P<body>[\s\S]*?)\s*</(?P=tag)\s*>",
        re.IGNORECASE
    )
    matches = list(tag_pattern.finditer(content))

    if not matches:
        return False, "No <think> or <question> tags found"

    think_bodies = []
    question_bodies = []
    tag_positions = []

    for m in matches:
        tag = m.group("tag").lower()
        tag_positions.append((tag, m.start()))
        if tag == "think":
            think_bodies.append(m.group("body").strip())
        elif tag == "question":
            question_bodies.append(m.group("body").strip())

    # 3. Exactly one <question>
    if len(question_bodies) == 0:
        return False, "Missing <question> block"
    if len(question_bodies) > 1:
        return False, f"Multiple <question> blocks detected ({len(question_bodies)})"

    # 4. All <think> must appear before <question>
    question_pos = [pos for tag, pos in tag_positions if tag == "question"][0]
    for tag, pos in tag_positions:
        if tag == "think" and pos > question_pos:
            return False, "<think> block appears after <question>, which is not allowed"

    # 5. Ensure nothing appears after </question> except whitespace
    last_question_end = max(
        m.end() for m in matches if m.group("tag").lower() == "question"
    )
    trailing = content[last_question_end:]

    if trailing.strip():
        return False, f"Unexpected trailing content after </question>: '{trailing.strip()[:80]}'"

    return True, "Valid sequence format"


def extract_solution(solution_str, target_tag='answer'):
    """Extract the equation from the solution string."""

    answer_pattern = rf'<{target_tag}>(.*?)</{target_tag}>'
    match = re.finditer(answer_pattern, solution_str, re.DOTALL)
    matches = list(match)
    
    # If there are 0 or exactly 1 matches, return None
    if len(matches) < 1:
        return None
    
    # If there are 2 or more matches, return the last one
    match_result = matches[-1].group(1).strip()
    filtered_match = re.sub(rf'^<{target_tag}>\s*', '', match_result)
    return filtered_match


def judge_think(solution_str):
    pattern = r"<think>(.*?)</think>"

    match = re.search(pattern, solution_str, flags=re.DOTALL)
    if match:
        return True
    
    return False


def format_score_compute(solution_str):
    """The scoring function for exact match (EM).

    Args:
        solution_str: the solution text
        ground_truth: the ground truth
        method: the method to extract the solution, choices are 'strict' and 'flexible'
        format_score: the score for the format
        score: the score for the correct answer
    """
    # is_think = judge_think(solution_str)
    question = extract_solution(solution_str=solution_str, target_tag='question')
            
    if question is None:
        # if is_think:
            # return -1, None
        # else:
            # return -1, None
        return -1, None
    else:
        return 0, question


def format_score_compute_proposer_qa(solution_str):
    """Parse proposer output into answer_set, answer, question."""
    answer_set = extract_solution(solution_str=solution_str, target_tag='answer_set')
    answer = extract_solution(solution_str=solution_str, target_tag='answer')
    question = extract_solution(solution_str=solution_str, target_tag='question')

    if not answer or not question:
        return -1, None, None, None

    return 0, question, answer, answer_set
