#!/bin/bash
set -xeo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Qwen3 proposer-only QA generation test.
# This wrapper keeps the same OFS mount, retriever startup, conda setup, Ray
# launch, and qa_generation_only flow as 7B_question_generation_test.sh. It only
# switches the proposer model and default output names.

export PROPOSER_BASE_MODEL="${PROPOSER_BASE_MODEL:-/nfs/ofs-llm-ssd/models/opensource/Qwen3-4B-Instruct-2507}"
export PROPOSER_TOKENIZER_PATH="${PROPOSER_TOKENIZER_PATH:-$PROPOSER_BASE_MODEL}"

# The QA-generation-only path does not train the solver. Keep the 7B solver
# default for config compatibility with the normal AGO launch style.
export SOLVER_BASE_MODEL="${SOLVER_BASE_MODEL:-/nfs/ofs-llm-ssd/models/Qwen/Qwen2.5-7B}"
export SOLVER_TOKENIZER_PATH="${SOLVER_TOKENIZER_PATH:-$SOLVER_BASE_MODEL}"

export WAND_PROJECT="${WAND_PROJECT:-AGOnew}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-agonew-qwen3-4b-question-generation-test}"
export OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_DIR/proposer_generation_test/outputs/qwen3_4b_question_generation_test}"

exec "${SCRIPT_DIR}/7B_question_generation_test.sh" "$@"
