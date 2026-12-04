# ZEST-Search

**Heterogeneous Co-Evolution Learning for Tool-Efficient Search Agents with Zero Labels**

Qin-Wen Luo, Sheng Ren, Xiang Chen, Rui Liu, Jun Fang, Naiqiang Tan, Jun Wang, Hua Chai, and Sheng-Jun Huang

[Paper (arXiv)](https://arxiv.org/abs/2610.39682) · [Hugging Face models](https://huggingface.co/Qwenzzzz/ZEST-Search-models) · [Model checkpoints (ModelScope)](https://www.modelscope.cn/models/Zzzzzzlqw/ZEST-Search-models) · [Evaluate a checkpoint](#evaluate-a-checkpoint) · [Train from base models](#train-from-base-models) · [Citation](#citation)

ZEST-Search trains a language model to decide when to search and when it has enough evidence to answer. Training starts with unlabeled reference questions. A **proposer** chooses a target answer. A retriever supplies supporting passages, and the proposer writes a question from the resulting evidence path. A **solver** attempts that question several times. Its success rate gives the proposer feedback on difficulty, while each correct solver trajectory earns a higher reward when it uses fewer searches.

![Figure 1 from the paper, showing how the proposer constructs an evidence-backed question and how solver rollouts supply training rewards.](https://arxiv.org/html/2610.39682v1/AGO_method.png)

## Results

With Qwen2.5-7B-Instruct as the proposer, the paper reports the following results for the Qwen2.5-7B-Base solver. Macro EM is the unweighted mean of normalized exact match across seven benchmarks. Queries is the mean number of parsed search actions per example. [Table 1 in the paper](https://arxiv.org/html/2610.39682v1#Sx3.T1)

| Solver | NQ | TriviaQA | PopQA | HotpotQA | 2Wiki | MuSiQue | Bamboogle | Macro EM (%) ↑ | Queries ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Before training | 25.8 | 43.3 | 28.3 | 15.8 | 9.2 | 6.4 | 24.1 | 21.8 | 1.59 |
| ZEST-Search | 40.2 | 64.5 | 43.8 | 36.3 | 35.4 | 12.0 | 35.2 | **38.2** | **1.16** |

## Setup

Run the commands below from the repository root on a Linux machine with NVIDIA GPUs. The lockfile specifies Python 3.12-compatible dependencies, including PyTorch 2.8.0 (CUDA 12.8 on Linux) and vLLM 0.10.2. To install the locked packages in a new environment, run the following commands. [Package requirements](pyproject.toml) · [Lockfile](uv.lock)

```bash
uv sync --frozen
source .venv/bin/activate
```

Training and evaluation also require a compatible [verl](https://github.com/volcengine/verl) installation with the synchronous FSDP/vLLM worker interfaces. The original training revision of verl is unspecified. Training additionally uses spaCy for entity recognition. In the active training environment, run `uv pip install spacy` and `python -m spacy download en_core_web_sm`.

### Connect a retriever

Both entry points call a `POST /retrieve` service. For an existing service, set its address before evaluation or training. Use an address reachable from every worker for multi-node jobs.

```bash
export START_RETRIEVER=false
export RETRIEVER_URL=http://127.0.0.1:8013/retrieve
```

To launch the included E5/FAISS retriever with the job, prepare `e5_Flat.index` and `wiki-18.jsonl` using the corpus and index download instructions in Search-R1. Set the following variables in place of the two above. The retriever environment needs CUDA-enabled PyTorch, Transformers, Datasets, FAISS with GPU support for the default index search, FastAPI and Uvicorn. Set `RETRIEVER_PYTHON` if the service uses a separate Python environment. [Corpus and index preparation](https://github.com/PeterGriffinJin/Search-R1#quick-start) · [Retriever implementation](tools/search/retrieval_server.py)

```bash
unset RETRIEVER_URL
export START_RETRIEVER=true
export RETRIEVER_INDEX_FILE=/data/retriever/e5_Flat.index
export RETRIEVER_CORPUS_FILE=/data/retriever/wiki-18.jsonl
export RETRIEVER_MODEL_PATH=intfloat/e5-base-v2
```

### Prepare data

Set `DATA_DIR` to the directory containing your data. It defaults to `data/` under the repository root. Evaluating a released solver requires only an evaluation Parquet file and the retriever. Training also reads a reference-question pool and a training Parquet file.

| File | Used by | Contents |
| --- | --- | --- |
| `test.parquet` | Standalone evaluation | One row per benchmark question. May contain one or more benchmarks. |
| `train.json` | Proposer | A JSON array of unlabeled questions, e.g. `[{"Question": "Who wrote Pride and Prejudice?"}]`. The paper uses questions from the NQ training split. |
| `train.parquet` | Training dataloader | Chat-formatted `prompt` column with enough rows for a full batch (128 by default). The proposer draws its reference questions from `train.json`. |
| `nq_test.parquet` | Periodic validation during training | Evaluation rows in the same format as `test.parquet`. |

For evaluation, use `make_prefix_for_solver` to include the search and answer tags in the prompt. A single evaluation row has the following structure. Supported `data_source` values are `nq`, `triviaqa`, `popqa`, `hotpotqa`, `2wikimultihopqa`, `musique`, and `bamboogle`. [Solver prompt](utils/prompt_prefix.py)

```python
from utils.prompt_prefix import make_prefix_for_solver

row = {
    "data_source": "nq",
    "prompt": [{"role": "user", "content": make_prefix_for_solver("Who wrote Pride and Prejudice?")}],
    "reward_model": {"ground_truth": {"target": ["Jane Austen"]}},
}
```

## Evaluate a checkpoint

The ModelScope release groups checkpoints by proposer and solver. Download the solver used in the 7B-Instruct/7B-Base example by selecting its subdirectory. This command uses an isolated ModelScope environment and downloads just that checkpoint. [Model collection](https://www.modelscope.cn/models/Zzzzzzlqw/ZEST-Search-models)

```bash
export CHECKPOINT=proposer-qwen2.5-7b-instruct-solver-qwen2.5-7b-base
uv run --isolated --no-project --with modelscope python - <<'PY'
import os
from modelscope import snapshot_download

snapshot_download(
    "Zzzzzzlqw/ZEST-Search-models",
    allow_patterns=[os.environ["CHECKPOINT"] + "/*"],
    local_dir="models/zest-search",
)
PY
```

To download the same checkpoint from Hugging Face with the Hub CLI:

```bash
hf download Qwenzzzz/ZEST-Search-models --include "$CHECKPOINT/*" --local-dir models/zest-search
```

With the retriever configured, pass the local model directory and evaluation data to the launcher. A dry run prints the resolved command. Remove `DRY_RUN=true` to load the model and evaluate it.

```bash
export DATA_DIR=/data/zest
export MODEL_DIR="$PWD/models/zest-search/$CHECKPOINT"
DRY_RUN=true bash scripts/eval.sh "$MODEL_DIR" "$DATA_DIR/test.parquet"
MODEL_NAME=zest-7b bash scripts/eval.sh "$MODEL_DIR" "$DATA_DIR/test.parquet"
```

Evaluation uses deterministic decoding and allows up to three searches. The command above writes the log and `zest-7b.tsv` to `eval_results_solver_only/zest-7b/`. Change `OUTPUT_ROOT` to redirect the results. `macro_avg` averages the evaluation scores over the benchmarks present, and `search_nums_mean_all` gives the mean number of searches per example. Per-benchmark columns include raw normalized EM and protocol-valid correctness, which rejects model-authored `<information>` tags. Standalone evaluation caps each retrieval observation at 800 tokens. Append `data.max_obs_length=1024` to match the cap used by training-time validation. [Evaluation launcher](scripts/eval.sh) · [Evaluation configuration](config/experiment/zest_eval.yaml)

## Train from base models

The supplied recipe initializes the proposer from `Qwen/Qwen2.5-7B-Instruct` and the solver from `Qwen/Qwen2.5-7B`. To use local copies, export `PROPOSER_BASE_MODEL` and `SOLVER_BASE_MODEL` with their respective paths. With the data and retriever configured above, run the training launcher on a single node.

```bash
export DATA_DIR=/data/zest
DRY_RUN=true bash scripts/train.sh
bash scripts/train.sh
```

For each accepted question the solver samples five trajectories, with up to three searches and three retrieved passages per query. If the fraction of protocol-valid correct attempts is $p$, the proposer receives the difficulty reward $4p(1-p)$ and updates with REINFORCE++ with baseline. The solver updates with GRPO. After 20 warm-up steps, a correct, protocol-valid trajectory with $N$ searches earns $1-0.1N/(1+N_{\max})$, where $N_{\max}$ is the largest search count among attempts on the same question. Retrieved tokens provide context and are masked out of the actor loss. [Training configuration](config/experiment/zest_train.yaml) · [Evidence paths](utils/multihop_proposer.py) · [Reward computation](main_ago.py)

The recipe runs for 600 global steps, validates every 50 steps, and saves every 100. The solver can reuse past questions when a batch has too few new ones. If fewer than eight newly generated question groups have both a correct and an incorrect attempt, the trainer skips that update. Override Hydra settings at the end of the command, for example `bash scripts/train.sh trainer.total_training_steps=50`. Logs default to `training_logs/zest-qwen2.5-7b/` and checkpoints to `checkpoints/zest-qwen2.5-7b/`. Set `EXPERIMENT_NAME`, `RUN_LOG_DIR`, or `CHECKPOINT_DIR` to choose other names and locations. [Training loop](trainer/ago_ray_trainer.py)

### Multi-node training

Launch the same command on each node with a distinct zero-based rank, shared model and data paths, and a reachable head address. This example uses eight GPUs per node and an existing retriever on the head. Allow Ray traffic and the synchronization port (`ZEST_SYNC_PORT`, default `RAY_HEAD_PORT + 1`) between nodes.

```bash
export DISTRIBUTED_NODE_COUNT=2
export DISTRIBUTED_NODE_RANK=0  # Set to 1 on the second node.
export DISTRIBUTED_MASTER_HOSTS=10.0.0.10
export RESOURCE_NUM_GPU=8
export START_RETRIEVER=false
export RETRIEVER_URL=http://10.0.0.10:8013/retrieve
bash scripts/train.sh
```

Training splits each node's GPUs evenly between proposer and solver. Tensor parallelism defaults to two GPUs per replica. For a two-GPU training node, set `TENSOR_MODEL_PARALLEL_SIZE=1`. Solver-only evaluation supports the same node and rank variables and allocates all selected GPUs to the solver.

### Evaluate a training checkpoint

Merge the solver's FSDP shards into a Transformers model directory, then run the same evaluation command. Set `SOLVER_TOKENIZER_PATH` to the solver's original tokenizer directory if the merged checkpoint contains only model weights and configuration.

```bash
STEP_DIR=checkpoints/zest-qwen2.5-7b/global_step_600
bash eval_model/merge_checkpoints.sh solver "$STEP_DIR"
MODEL_NAME=zest-7b-step600 bash scripts/eval.sh \
    "$STEP_DIR/solver_actor_merged_hf" "$DATA_DIR/test.parquet"
```

## Optional LLM judging

For a separate audit of generated questions, the judge checks questions against their supplied passages using an OpenAI-compatible endpoint. The example starts a local endpoint in one terminal and scores a JSONL file in another. Each input row contains `id`, `question`, `target_answer`, and `gold_passages`. The Python client also provides `model_based_match` and `batch_model_based_match` for answer matching. [Question-quality audit](tools/judge/question_quality.py) · [Judge client](tools/judge/llm_as_judge.py)

```bash
# Terminal 1
JUDGE_MODEL_PATH=/models/judge JUDGE_TP=1 bash tools/judge/judge.sh

# Terminal 2
python -m tools.judge.question_quality input.jsonl results.jsonl \
    --base-url http://127.0.0.1:5000/v1 --model zest-judge
```

## Tests

From the repository root, run the regression suite in an environment with the test dependencies and pytest. The suite covers question sampling, evidence processing, rewards, rollouts, launchers, retriever handling, and judge interfaces. The FAISS retrieval tests require FAISS. Distributed launcher tests use CPU processes to simulate model execution.

```bash
python -m pytest -q tests
```

## Citation

```bibtex
@misc{luo2026zestsearch,
  title         = {Heterogeneous Co-Evolution Learning for Tool-Efficient Search Agents with Zero Labels},
  author        = {Qin-Wen Luo and Sheng Ren and Xiang Chen and Rui Liu and Jun Fang and Naiqiang Tan and Jun Wang and Hua Chai and Sheng-Jun Huang},
  year          = {2026},
  eprint        = {2610.39682},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2610.39682}
}
```
