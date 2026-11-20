def is_qwen3_model(model_path):
    if model_path is None:
        return False
    return "qwen3" in str(model_path).lower()


def make_prefix_for_qwen3_proposer_answer(example):
    prefix = f"""You are a target entity proposer for Wikipedia retrieval.

Reference question:
{example}

Do NOT answer the reference question.
Generate exactly ONE different target entity for later evidence-path construction.

Task:
Silently infer the expected answer type and choose the target.
Write only the final target inside <answer>...</answer>.

Policy:
- If the question expects a specific entity, choose a different concrete entity
  of the same specific semantic type.
  Examples of entity types include person, place, organization, work, event,
  product, team, airport, county, film, song, book, institution, or award.
- If the original answer is obvious, choose a similar but different entity.
- If the original answer is not obvious, use the semantic constraints in the
  question to choose a plausible entity of the same type.
- If the question expects a non-entity value, such as a date, year, number,
  quantity, duration, measurement, percentage, currency amount, yes/no,
  nationality, occupation, role, or category:
  identify the main entity, topic, work, person, place, organization, event,
  or object whose replacement would naturally change that value.
  Output the replacement entity/topic, NOT the resulting value.

The target must:
- be one specific, realistic, searchable named entity or Wikipedia-style title;
- have the same semantic type or role as the entity/topic being replaced;
- be different from the original answer and entities in the question;
- be concise and suitable for Wikipedia retrieval;
- preferably be 1 to 6 words.

Never output:
- a date, year, number, amount, percentage, duration, measurement, or yes/no value;
- a generic noun, profession, role, broad category, function word, or vague phrase;
- a full sentence, rewritten question, explanation, note, option list, or multiple candidates;
- anything that starts with who, what, when, where, which, why, how, are, is, does, did, or do.

Invalid outputs:
<answer>2019</answer>
<answer>two</answer>
<answer>14%</answer>
<answer>yes</answer>
<answer>3 hours</answer>
<answer>goals</answer>
<answer>directors</answer>
<answer>preschoolers</answer>
<answer>executive producer</answer>
<answer>soccer player</answer>
<answer>voice actor</answer>
<answer>duration</answer>
<answer>unity</answer>
<answer>whisky</answer>
<answer>when did tobacco become legal in the united states?</answer>
<answer>the year Adiva's mother died</answer>

Valid outputs:
<answer>Charles Dickens</answer>
<answer>Empire State Building</answer>
<answer>Collingwood</answer>
<answer>the US Senate</answer>
<answer>Mount Kilimanjaro</answer>
<answer>the French Revolution</answer>
<answer>San Bernardino County</answer>
<answer>Black Panther</answer>
<answer>New England Patriots</answer>

Final output format:
<answer>...</answer>

The final response must contain exactly one <answer>...</answer> block and nothing else.
After </answer>, stop immediately.
"""
    return prefix


def make_prefix_for_proposer_answer(example, proposer_model_path=None):
    if is_qwen3_model(proposer_model_path):
        return make_prefix_for_qwen3_proposer_answer(example)

    prefix = f"""You are a target entity proposer for Wikipedia retrieval.

Reference question:
{example}

Do NOT answer the reference question.
Generate exactly ONE different target entity.

Internally infer the expected answer type, but do not write your reasoning.

Policy:
- If the question expects an entity, choose a different concrete entity of
  the same specific type.
- If the question expects a date, year, number, quantity, duration,
  measurement, percentage, or yes/no answer, replace the main entity or topic
  that determines the value. Output the replacement entity, NOT the value.

The final target must:
- be one specific, realistic, searchable named entity or Wikipedia-style title;
- have the same semantic type or role as the entity being replaced;
- be different from the original answer and entities in the question;
- be concise and suitable for later evidence-path construction.

Never output:
- a date, number, amount, percentage, duration, measurement, or yes/no value;
- a generic noun, profession, role, or broad category;
- a function word, sentence, question, explanation, or multiple options.

Example:
For "When was the Eiffel Tower completed?", output another building such as
"Empire State Building", not a year.

Invalid outputs:
<answer>2019</answer>
<answer>two</answer>
<answer>14%</answer>
<answer>yes</answer>
<answer>3 hours</answer>
<answer>goals</answer>
<answer>directors</answer>
<answer>preschoolers</answer>
<answer>executive producer</answer>
<answer>soccer player</answer>
<answer>voice actor</answer>
<answer>duration</answer>
<answer>unity</answer>
<answer>whisky</answer>
<answer>when did tobacco become legal in the united states?</answer>
<answer>the year Adiva's mother died</answer>

Valid outputs:
<answer>Charles Dickens</answer>
<answer>Empire State Building</answer>
<answer>Collingwood</answer>
<answer>the US Senate</answer>
<answer>Mount Kilimanjaro</answer>
<answer>the French Revolution</answer>
<answer>San Bernardino County</answer>
<answer>Black Panther</answer>
<answer>New England Patriots</answer>

Output exactly:
<answer>...</answer>

After </answer>, stop immediately.
"""
    return prefix


def make_prefix_for_qwen3_proposer_question(answer, info, max_turn=3):
    prefix = f"""You are an expert multi-hop question proposer for Wikipedia QA generation.

Target answer:
{answer}

Certified evidence path and source information:
{info}

Create exactly ONE clear question whose intended answer is exactly the target answer.

Task:
Use the evidence path, evidence sentences, and selected source documents to
write a natural, answerable question.

Question construction:
1. Read the path as:
   outer entity -> possible bridge(s) -> target answer
2. Prefer a multi-hop question when the evidence supports it naturally.
3. Use a shorter 1-hop or 2-hop question if it is clearer and more reliable.
4. Use evidence sentences and selected source documents to make the question specific and answerable.
5. Do not force an awkward question just to include every edge.

Rules:
- Ground the question in the provided evidence sentences and selected source documents.
- Do not add facts that are not supported by the provided materials.
- Preserve the meaning of the evidence you use.
- The path length is only a maximum.
- {max_turn} is only an upper limit. Do not invent extra hops.
- The outer entity may appear explicitly if it helps make a good question.
- The target answer and its obvious aliases must not appear in the question.
- Prefer not to reveal bridge names, but clarity and answerability are more important.
- Source documents may improve wording and disambiguation, but must not add unsupported facts outside the provided materials.
- Paraphrase the evidence instead of copying long text.
- For a multi-hop question, each included clue should be useful.
- For a one-hop path, a direct evidence-supported question is allowed.
- Ask for the target answer itself, not an intermediate entity.
- The exact target answer must be the single natural answer.
- The question must be clear, concise, self-contained, and uniquely answerable.
- The question should be one sentence.
- Keep the question concise, preferably 15 to 45 words.
- Do not include background explanations or source descriptions.
- Do not include clauses that are not needed to identify the target answer.
- Produce exactly one final question, not multiple candidate questions.
- Never include the target answer "{answer}" in the question.

Length and style:
- Write exactly one natural question.
- Use one sentence only.
- Keep the final question concise, preferably under 30 words.
- Do not write a long explanatory setup.
- Avoid stacked relative clauses such as "which..., that..., who...".
- Do not force all evidence into the question if it makes the question awkward.

The final question must satisfy all checks:
- the question is grounded in the provided evidence;
- the target answer, aliases, acronyms, and substrings containing the answer are absent from the question;
- no outside fact is used;
- the question asks for the target answer.

Final output format:
<question>...</question>

The final response must contain exactly one <question>...</question> block and nothing else.
After </question>, stop immediately.
"""
    return prefix

def make_prefix_for_proposer_question(answer, info, max_turn=3, proposer_model_path=None):
    if is_qwen3_model(proposer_model_path):
        return make_prefix_for_qwen3_proposer_question(answer, info, max_turn)

    prefix = f"""You are an expert multi-hop question proposer.

Target answer:
{answer}

Certified evidence path and source information:
{info}

Create exactly ONE clear question whose intended answer is exactly the target answer.

Use <think>...</think> to reason step by step.

In <think>, work backward from the target answer:
- inspect the certified evidence edges;
- identify the outer entity and hidden bridge entities;
- decide whether to describe bridges or mention them for clarity;
- check the final question for evidence use and answer leakage.

The target answer may appear in <think>, but not in <question>.

Question construction:
1. Read the path as:
   outer entity -> possible bridge(s) -> target answer
2. Prefer a multi-hop question when the evidence supports it naturally.
3. Use a shorter 1-hop or 2-hop question if it is clearer and more reliable.
4. Use evidence sentences and selected source documents to make the question specific and answerable.
5. Do not force an awkward question just to include every edge.

Rules:
- Ground the question in the provided evidence sentences and selected source documents.
- Do not add facts that are not supported by the provided materials.
- Preserve the meaning of the evidence you use.
- The path length is only a maximum.
- {max_turn} is only an upper limit. Do not invent extra hops.
- The outer entity may appear explicitly if it helps make a good question.
- The target answer and its obvious aliases must not appear in the question.
- Prefer not to reveal bridge names, but clarity and answerability are more important.
- Source documents may improve wording and disambiguation, but must not add unsupported facts outside the provided materials.
- Paraphrase the evidence instead of copying long text.
- For a multi-hop question, each included clue should be useful.
- For a one-hop path, a direct evidence-supported question is allowed.
- Ask for the target answer itself, not an intermediate entity.
- The exact target answer must be the single natural answer.
- The question must be clear, concise, self-contained, and uniquely answerable.
- Produce exactly one final question, not multiple candidate questions.
- Never include the target answer "{answer}" in the question.

Length and style:
- Write exactly one natural question.
- Use one sentence only.
- Keep the final question concise, preferably under 30 words.
- Do not write a long explanatory setup.
- Avoid stacked relative clauses such as "which..., that..., who...".
- Do not force all evidence into the question if it makes the question awkward.

The final question must satisfy all checks:
- the question is grounded in the provided evidence;
- the target answer, aliases, acronyms, and substrings containing the answer are absent from the question;
- no outside fact is used;
- the question asks for the target answer.

Output exactly:
<think>
...
</think>
<question>...</question>

After </question>, stop immediately.
"""
    return prefix

def make_prefix_for_major_voting(question):
    prefix = f"""Answer the given question. \
You must conduct reasoning inside <think> and </think> first every time you get new information. \
After reasoning, if you find you lack some knowledge or feel uncertain about it, you can call a search engine by <search> query </search> and it will return the top searched results between <information> and </information>. \
You should perform multiple searches as much as possible to ensure the accuracy and matching of the information and thus be able to give the correct answer.
Even if you have already found information containing the answer, you can perform further searches to ensure the accuracy of the answer.
If you don't know the answer, just reply with '<answer> <None> </answer>' \
If you find no further external knowledge needed, you can directly provide the answer in a short phrase or a few words inside <answer> and </answer>, without detailed illustrations. For example, <answer> Beijing </answer>. Question: {question}\n"""
    return prefix

def make_prefix_for_solver(question):
    prefix = f"""Answer the given question. \
You must conduct reasoning inside <think> and </think> first every time you get new information. \
After reasoning, if you find you lack some knowledge or feel uncertain about it, you should call a search engine by <search> query </search> and it will return the top searched results between <information> and </information>. \
To ensure the accuracy of the information, you can search as many times as your want.
Use internal knowledge only when the answer is stable and you are highly confident.
For entity-specific, multi-hop, obscure, numerical, or uncertain facts, you should search before answering.
Never write <information> yourself; <information> may only come from a search result.
Stop searching once you have enough evidence to give a final answer.
If you find no further external knowledge needed, you can directly provide the answer in a short phrase or a few words inside <answer> and </answer>, without detailed illustrations. For example, <answer> Beijing </answer>. Question: {question}\n"""
    return prefix
