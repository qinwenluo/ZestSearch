# ZEST-Search

ZEST-Search 从参考问题生成目标实体，依据检索证据构造训练题，再分别更新 proposer 和 solver。论文报告七个问答基准的 normalized EM 和每题搜索次数。[论文](https://arxiv.org/abs/2610.39682) · [训练流程与奖励](CURRENT_TRAINING_FLOW.md)

## 环境与输入

在每个计算节点准备同一份代码和相同的 Linux GPU 环境。Python 依赖见 `pyproject.toml` 和 `uv.lock`。训练和评测还需要与项目的同步 FSDP/vLLM worker 兼容的 verl、`spacy` 和 `en_core_web_sm`。自启检索服务需要 FAISS、语料、索引和检索模型。当前仓库没有固定 verl 的来源提交，部署时应使用已验证的训练镜像或环境。

| 输入 | 默认位置或参数 |
|---|---|
| 训练与训练中验证的 parquet | `DATA_DIR/train.parquet`、`DATA_DIR/nq_test.parquet`，可用 `TRAIN_FILE`、`VAL_FILE` 覆盖 |
| 参考问题 JSON | `DATA_DIR/train.json`，可用 `QA_BUFFER_PATH` 覆盖；训练从记录中读取 `Question` 或 `question` |
| Proposer 与 solver | `PROPOSER_BASE_MODEL`、`SOLVER_BASE_MODEL`，分别支持 `PROPOSER_TOKENIZER_PATH`、`SOLVER_TOKENIZER_PATH` |
| 现有检索服务 | 设置各节点可访问的 `RETRIEVER_URL`，例如 `http://head:8013/retrieve` |
| 本次启动检索服务 | 使用 `START_RETRIEVER=true` 并留空 `RETRIEVER_URL`，指定 `RETRIEVER_INDEX_FILE`、`RETRIEVER_CORPUS_FILE`、`RETRIEVER_MODEL_PATH`。检索器的 Python 可通过 `RETRIEVER_PYTHON` 指定 |

## 单节点

下例使用已有检索服务。将模型、数据和服务地址换为本机可用的路径。模型权重和输入数据需要各参与节点可读。训练默认把每节点 GPU 均分给两个角色，默认每个角色使用 TP=2。每节点只有两张卡时可设 `TENSOR_MODEL_PARALLEL_SIZE=1`。

```bash
export DATA_DIR=/data/zest
export PROPOSER_BASE_MODEL=/models/Qwen2.5-7B-Instruct
export SOLVER_BASE_MODEL=/models/Qwen2.5-7B
export START_RETRIEVER=false
export RETRIEVER_URL=http://head:8013/retrieve

bash scripts/train.sh
bash scripts/eval.sh /checkpoints/solver_actor_merged_hf /data/zest/test.parquet
```

在上述命令前加 `DRY_RUN=true` 可查看分配的节点角色、GPU 数和执行命令。固定训练参数见 `config/experiment/zest_train.yaml`。训练命令末尾可追加 Hydra 覆盖，例如 `trainer.total_training_steps=50`。通用入口按论文预设运行 600 步，非法 information 惩罚为 -1。已有 `scripts/3B.sh`、`scripts/7B.sh` 等实验入口保留各自设置，包括训练步数、奖励系数和模型路径；迁移历史预设时可以显式指定本地模型目录。7B 冻结 proposer 预设把冻结步数传给训练器，默认覆盖全部 400 步。Instruct proposer 的冻结对照默认保存到独立的 `ago-qwen2.5-7b-freeze-proposer` 目录。

## 多节点

每个节点运行同一条训练或评测命令，使用相同的节点数、主节点地址和端口。调度器可注入以下变量，也可在各节点自行设置。双节点、每节点 8 卡的例子如下。

```bash
# 两个节点分别设置，主节点取 0，工作节点取 1。
export DISTRIBUTED_NODE_RANK=0
export DISTRIBUTED_NODE_COUNT=2
export DISTRIBUTED_MASTER_HOSTS=10.0.0.10
export RESOURCE_NUM_GPU=8

# 沿用上面的模型、数据和可跨节点访问的检索服务设置。
bash scripts/train.sh
```

评测也使用这四个变量，在各节点运行同一条 `scripts/eval.sh` 命令。主节点启动 Ray、等待申请的节点和 GPU 注册后执行 driver，工作节点加入并等待最终状态。节点间需可访问 Ray 服务和 worker 端口，以及本次任务的 `ZEST_SYNC_PORT`。默认同步端口为 `RAY_HEAD_PORT + 1`。模型、日志或 checkpoint 需要跨节点共享时，使用所有节点可访问的目录。挂载、依赖安装、网卡选择和环境激活在作业启动前由部署环境完成。

## 评测与 Judge

`bash val_only/eval_checkpoint.sh --list` 查看已登记的 checkpoint 预设。通用 solver 评测按 parquet 中的 `data_source` 汇总 EM 和搜索指标，将日志及 TSV 写入 `OUTPUT_ROOT`。七个基准为 NQ、TriviaQA、PopQA、HotpotQA、2WikiMultiHopQA、MuSiQue 和 Bamboogle。数据仅含部分基准时，汇总表中的宏平均只覆盖实际出现的基准。[评测说明](val_only/README.md)

可通过 OpenAI 兼容端点调用 `LLMAsAJudge`。示例在已有服务上进行批量答案匹配。

```python
import os
from tools.judge.llm_as_judge import LLMAsAJudge

judge = LLMAsAJudge(os.environ["JUDGE_BASE_URL"], os.environ["LLM_JUDGE_API_KEY"], "zest-judge")
try:
    scores = judge.batch_model_based_match([
        {"question": "What is the capital of France?", "golden_answer": "Paris", "model_answer": "Paris"}
    ])
finally:
    judge.close()
```

题目质量审计独立于 solver 的 EM 评分。需要本地服务时，在 vLLM 环境运行 `JUDGE_MODEL_PATH=/models/judge JUDGE_TP=1 bash tools/judge/judge.sh`。题目质量审计支持 JSONL 输入，每行包含 `id`、`question`、`target_answer` 和包含证据文本的 `gold_passages`。命令先让 Judge 根据证据盲答，再核验目标答案，结果逐行写入新的输出文件。

```bash
python -m tools.judge.question_quality input.jsonl results.jsonl \
    --base-url http://127.0.0.1:5000/v1 --model zest-judge
```
