# ZEST-Search

ZEST-Search 从无标注的参考问题出发，在线构造有检索证据支持的训练题，同时优化搜索问答的准确率和工具调用次数。本仓库提供 **Qwen2.5-7B-Instruct 作为 proposer、Qwen2.5-7B Base 作为 solver** 的训练与评测示例。[论文 · Heterogeneous Co-Evolution Learning for Tool-Efficient Search Agents with Zero Labels](https://arxiv.org/abs/2610.39682)

## 方法

1. **先生成答案。** Proposer 从参考问题生成一个新的目标实体。程序按格式、实体识别和检索支持过滤候选。
2. **沿证据路径出题。** 从目标实体出发检索文档，通过证据句中的共现实体扩展路径。Proposer 根据选中的路径和原文生成问题，再检查题目格式、证据和答案泄漏。缺少可扩展的边时，可以使用检索到的答案文档出题。
3. **让 solver 搜索并回答。** 每道题采样 5 条轨迹。Solver 可在推理过程中搜索，每次返回 top-3 段落，每条轨迹最多搜索 3 次。检索内容参与后续推理，actor loss 只计算模型生成的 token。
4. **按角色更新。** 设同题 5 条轨迹的协议有效正确率为 $p$，proposer 用 REINFORCE++ baseline 更新，难度奖励为 $4p(1-p)$。Solver 用 GRPO 更新。前 20 步之后，对协议有效且答对的轨迹，奖励为 $1-0.1N/(1+N_{\max})$，其中 $N$ 是这条轨迹的搜索次数，$N_{\max}$ 是同题轨迹中的最大值。

当前训练配置使用混合题组，即同一题既有答对也有答错的轨迹。有效新题不足时，solver 可以复用历史题。本轮新生成的混合题组少于 8 个时跳过参数更新。因此配置里的 600 步指全局训练循环步数。[训练配置](config/experiment/zest_train.yaml) · [训练循环](trainer/ago_ray_trainer.py) · [证据路径构造](utils/multihop_proposer.py)

## 环境与数据

使用 Linux、NVIDIA GPU 和 Python 3.12。各节点应使用同一份代码和依赖环境。基础依赖版本记录在 `uv.lock` 中，包括 PyTorch 2.8.0（Linux CUDA 12.8）和 vLLM 0.10.2。

已有训练镜像可沿用原环境。在新环境中，可用 `uv sync --frozen` 安装锁定的基础依赖。训练还需要与同步 FSDP/vLLM worker 接口兼容的 **verl**，以及用于实体识别的 **spaCy** 和 **en_core_web_sm**。原训练环境的 verl 提交号尚未固定；单独安装锁文件中的依赖不足以启动 GPU 训练。在装好 spaCy 的训练环境中运行 `python -m spacy download en_core_web_sm`。自启检索服务的环境还需要 FAISS，可通过 `RETRIEVER_PYTHON` 指定其 Python。[依赖声明](pyproject.toml) · [环境锁文件](uv.lock)

将下列文件放入 `DATA_DIR`（默认是仓库的 `data/`）。模型权重、数据、语料和索引需另行准备。

| 文件 | 用途与格式 |
|---|---|
| `train.json` | Proposer 的参考问题池。顶层为 JSON 数组，例如 `[{"Question": "Who wrote Pride and Prejudice?"}]`。无标注训练只需提供问题文本。 |
| `train.parquet` | verl 训练 dataloader 的输入。使用 chat 格式的 `prompt` 列，数据量应能组成完整的训练 batch（默认 128 条）。在线出题的参考文本取自 `train.json`。 |
| `nq_test.parquet` | 训练中定期评测使用的数据，默认每 50 步运行一次。 |
| `test.parquet` | 独立模型评测数据，可以合并多个基准，也可在命令行指定其他文件。 |

评测 parquet 每行包含 `prompt`（带搜索协议的 chat 消息列表）、`data_source` 和 `reward_model.ground_truth.target`（可接受答案的字符串列表）。例如，NQ 的 `data_source` 为 `nq`，答案可写成 `{"ground_truth":{"target":["Jane Austen"]}}`。构造 solver 的输入文本可使用仓库里的 `make_prefix_for_solver(question)`。[Solver 提示词](utils/prompt_prefix.py)

### 准备检索器

仓库的 `POST /retrieve` 服务用 E5 编码查询并搜索 FAISS 索引。可按 Search-R1 的 Quick start 第 1 步下载配套的 Wikipedia 语料与索引，合并索引分片、解压语料后得到 `e5_Flat.index` 和 `wiki-18.jsonl`。自建语料时，查询编码器应与建索引时使用的编码器一致。[本地检索服务](tools/search/retrieval_server.py) · [Search-R1 下载说明](https://github.com/PeterGriffinJin/Search-R1#quick-start) · [自建索引](https://github.com/PeterGriffinJin/Search-R1/blob/main/search_r1/search/build_index.sh)

- **已有检索服务**：设置 `START_RETRIEVER=false` 和 `RETRIEVER_URL=http://主节点地址:8013/retrieve`，训练与评测均可连接该端点。
- **随作业启动**：设置 `START_RETRIEVER=true`，清除已导出的 `RETRIEVER_URL`。默认从仓库的 `data/retriever/` 加载上述两个文件，使用 `intfloat/e5-base-v2`。也可以设置 `RETRIEVER_INDEX_FILE`、`RETRIEVER_CORPUS_FILE`、`RETRIEVER_MODEL_PATH`。Rank 0 启动或复用服务，并等待健康检查通过。

## 训练

在仓库根目录运行。下面的单节点示例使用已有检索服务；将路径和地址替换为本机可用值。

```bash
export DATA_DIR=/data/zest
export PROPOSER_BASE_MODEL=/models/Qwen2.5-7B-Instruct
export SOLVER_BASE_MODEL=/models/Qwen2.5-7B
export START_RETRIEVER=false
export RETRIEVER_URL=http://127.0.0.1:8013/retrieve

DRY_RUN=true bash scripts/train.sh
bash scripts/train.sh
```

默认运行 600 步，每 100 步保存一次 checkpoint。训练日志写入 `training_logs/zest-qwen2.5-7b/`，双角色权重写入 `checkpoints/zest-qwen2.5-7b/global_step_<步数>/`。可通过 `EXPERIMENT_NAME`、`RUN_LOG_DIR`、`CHECKPOINT_DIR` 指定名称和目录。单次实验的 Hydra 参数直接追加在命令末尾，例如 `bash scripts/train.sh trainer.total_training_steps=50`。[训练入口](scripts/train.sh)

**多节点**使用同一个入口。以 2 个节点、每节点 8 张 GPU 为例，每个节点分别执行下面的命令，主节点设置 `DISTRIBUTED_NODE_RANK=0`，另一个节点设置为 `1`。数据和模型路径须在各节点可读，检索服务地址须能从工作节点访问。

```bash
export DISTRIBUTED_NODE_COUNT=2
export DISTRIBUTED_NODE_RANK=0  # 工作节点设为 1，也可由调度器注入
export DISTRIBUTED_MASTER_HOSTS=10.0.0.10
export RESOURCE_NUM_GPU=8
export RETRIEVER_URL=http://10.0.0.10:8013/retrieve
bash scripts/train.sh
```

训练将 GPU 均分给 proposer 和 solver，默认每个角色使用 TP=2。单节点只有两张卡时，可设置 `TENSOR_MODEL_PARALLEL_SIZE=1`。多节点需开放 Ray 通信端口和 `ZEST_SYNC_PORT`（默认 `RAY_HEAD_PORT + 1`）。

## 测试模型

对于 FSDP 训练产出的分片，先合并 **solver** 的 checkpoint。已有 Hugging Face 模型目录时，直接执行评测命令。下面沿用训练示例中的 `DATA_DIR`。

```bash
STEP_DIR=checkpoints/zest-qwen2.5-7b/global_step_600
bash eval_model/merge_checkpoints.sh solver "$STEP_DIR"

MODEL_NAME=zest-7b-step600 bash scripts/eval.sh \
    "$STEP_DIR/solver_actor_merged_hf" "$DATA_DIR/test.parquet"
```

评测采用确定性解码。合并目录仅含权重时，设置 `SOLVER_TOKENIZER_PATH` 指向对应 tokenizer。评测支持与训练相同的单节点和多节点启动方式。训练中验证的单次检索观察上限为 1024 token，独立评测默认 800；要对齐上限，可在评测命令末尾加 `data.max_obs_length=1024`。[评测入口](scripts/eval.sh) · [评测配置](config/experiment/zest_eval.yaml)

上述示例的日志和 TSV 位于 `eval_results_solver_only/zest-7b-step600/`，可通过 `OUTPUT_ROOT` 更换根目录。TSV 中 `macro_avg` 是本次实际包含的基准的非加权平均分，`search_nums_mean_all` 是每道题平均执行的搜索次数。每个基准另有原始 normalized EM、协议有效正确率和搜索次数。论文评测覆盖 NQ、TriviaQA、PopQA、HotpotQA、2WikiMultiHopQA、MuSiQue 和 Bamboogle；合并 parquet 时对应的 `data_source` 值为 `nq`、`triviaqa`、`popqa`、`hotpotqa`、`2wikimultihopqa`、`musique` 和 `bamboogle`。

## 可选的 LLM-as-Judge

离线评审支持 OpenAI 兼容端点。答案匹配可调用 `LLMAsAJudge(base_url, api_key, model).model_based_match(question, golden_answer, model_answer)`；`batch_model_based_match` 支持批量评分。本地部署示例和根据证据评审出题质量的命令如下。[Judge 接口](tools/judge/llm_as_judge.py)

```bash
# 在独立终端、vLLM 环境中启动服务
JUDGE_MODEL_PATH=/models/judge JUDGE_TP=1 bash tools/judge/judge.sh

# 在另一个终端运行。每行输入包含 id、question、target_answer 和 gold_passages
python -m tools.judge.question_quality input.jsonl results.jsonl \
    --base-url http://127.0.0.1:5000/v1 --model zest-judge
```

## 代码回归测试

在装好测试依赖及 pytest 的环境中，从仓库根目录运行：

```bash
python -m pytest -q tests
```

测试覆盖题池采样、证据处理、奖励、搜索轨迹、训练与评测启动、检索故障处理和 Judge 接口。FAISS 行检索用例需安装 FAISS；分布式启动测试使用 CPU 进程模拟模型执行。
