# 服务器执行说明（2026-10-25 review）

`AGS1024/drzero_eval/` 和 `AGS1024_answer_retrieval/drzero_eval/` 已按要求删除。
本次三个模型的评测使用项目现有的 solver-only 生成、工具协议和评分逻辑。

## 集群提交：每个任务只需 bash 一个脚本

使用新版 `AGS1024_cluster_ready_20261025_v3.tar.gz`。上传后在服务器一次性解压：

```bash
mkdir -p /nfs/dataset-ofs-llm-ssd/user/luoqinwen/ags_cluster_20261025
tar -xzf /nfs/dataset-ofs-llm-ssd/user/luoqinwen/AGS1024_cluster_ready_20261025_v3.tar.gz \
  -C /nfs/dataset-ofs-llm-ssd/user/luoqinwen/ags_cluster_20261025
```

集群启动命令分别为（每条单独提交）：

三个最终 Solver 评测：

```bash
bash /nfs/dataset-ofs-llm-ssd/user/luoqinwen/ags_cluster_20261025/AGS1024/val_only/eval_7b_reward_ablation_models.sh
```

指定 proposer_7B 出题并自动判分：

```bash
bash /nfs/dataset-ofs-llm-ssd/user/luoqinwen/ags_cluster_20261025/AGS1024/proposer_generation_test/generate_and_judge_two_models.sh
```

LLaMA3 → Qwen Base 跨族训练：

```bash
bash /nfs/dataset-ofs-llm-ssd/user/luoqinwen/ags_cluster_20261025/AGS1024/scripts/llama3-8b-to-qwen25-7b-base.sh
```

独立目标实体 + 检索文档训练：

```bash
bash /nfs/dataset-ofs-llm-ssd/user/luoqinwen/ags_cluster_20261025/AGS1024_answer_retrieval/scripts/7B-answer-retrieval.sh
```

不用传位置参数、手动 export、输入输出目录或交互回答。默认使用已挂载的集群路径，
自动初始化 Conda，按现有模型/数据/检索配置运行。评测和质量生成使用单节点 8 卡；两个训练入口支持多机。
跨族训练按 `7B.sh` 固定设置 `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`；其他入口使用调度器提供的值，未设置时默认 0–7。
资源需要在集群平台上选择：训练选 2 节点、每节点 8 卡时，总计 16 卡；若选每节点 4 卡，则总计 8 卡。
两个节点运行相同的 bash 命令，平台按原 `7B.sh` 的方式注入 `DISTRIBUTED_NODE_COUNT`、
`DISTRIBUTED_NODE_RANK`、`DISTRIBUTED_MASTER_HOSTS` 和 `RESOURCE_NUM_GPU`，无需手动输入参数。
未提供多机配置时回退单节点。

问题质量入口会自动创建时间戳输出目录，先执行 proposer_7B 的生成，再执行固定 judge；生成失败不会启动 judge。
该组合入口默认 `PORT_OFFSET=1109`，检索 30520、Ray dashboard 30532、生成 MASTER_PORT 30546，
judge HTTP 30942、MASTER_PORT 30960，与其他任务入口分开。
训练入口自动保存 Solver 审计，不需要另起任务。实际 GPU 训练仍未在本机执行。

下面保留各阶段的配置和分步运行说明，集群直接使用以上四条命令即可。

## 剩余要求与改动范围

| 要求 | Review 结果与入口 |
|---|---|
| 三个最终 Solver 使用同一份数据评测 | 已有 `val_only/eval_7b_reward_ablation_models.sh`；保留三个指定模型路径及原评测配置，补充端口隔离、数据文件 SHA-256 和失败检测 |
| 指定 proposer_7B 的问题生成质量判断 | 已有 `proposer_generation_test/generate_two_models_qa.sh`；新增 `server_tasks/judge_final_questions.sh` 独立判断，保留逐题原始响应与未知项 |
| 目标实体 + 检索文档直接出题训练 | 沿用已有独立项目 `AGS1024_answer_retrieval`；保留其直接检索分支，新增 Solver 更新审计，调整启动端口和进程管理 |
| LLaMA3-8B-Instruct → Qwen2.5-7B Base | 新增独立启动脚本 `scripts/llama3-8b-to-qwen25-7b-base.sh`，参数详见下一节 |
| 保存用于 Solver 更新的问题 | 主项目已具备；独立项目补齐相同审计逻辑。两个新训练入口均每个 global step 落盘 |

主项目的训练器、模型 worker、奖励函数和评测 Python 算法没有因这次启动脚本修改而重写。
独立项目只合入审计初始化、成功更新后的保存、问题及证据元数据传递；原直接检索训练流程继续保留。
两个训练入口按原 `scripts/7B.sh` 使用 `ray start --head` / worker 加入 / `ray job submit`；
主节点只提交一次 `python3 -m main_ago`，worker 保持阻塞。独立项目不需要导入主项目。
三模型评测按原 `val_only/validate_solver_only.sh` → `val_only.main_solver_val` 流程执行。

## 跨族训练具体调整

这里的方向是 **LLaMA3 出题，Qwen2.5 解题**。两个角色通过问题、目标答案文本传递任务。
现有代码已经分别构造两个角色的模型和 tokenizer，不需要交换权重、改词表或增加 token-ID 映射层。

| 项目 | 原 7B 配置 | 跨族脚本 | 原因 |
|---|---|---|---|
| Proposer 权重 | Qwen2.5-7B-Instruct | `/nfs/ofs-llm-ssd/models/opensource/Meta-Llama-3-8B-Instruct` | 按要求更换出题模型；没有替换成 Llama 3.1 |
| Proposer tokenizer | Qwen tokenizer | 默认等于 `PROPOSER_BASE_MODEL` | 使用 LLaMA 自己的词表、chat template 和特殊 token |
| Solver 权重 | Qwen2.5-7B Base | `/nfs/ofs-llm-ssd/models/Qwen/Qwen2.5-7B` | 保持 Base 版本 |
| Solver tokenizer | Qwen tokenizer | 默认等于 `SOLVER_BASE_MODEL` | Solver 输入重新用自己的 tokenizer 编码，不能复用 LLaMA token ID |
| Proposer prompt 上限 | 10,240 tokens | 7,168 tokens | 为 LLaMA3 的输出预留上下文空间 |
| Proposer response 上限 | 1,024 tokens | 1,024 tokens | 因此输入 + 输出 = 8,192 |
| Solver prompt / response | 4,096 / 1,024 | 4,096 / 1,024 | Solver 仍为原 Qwen Base |
| 端口 | 原启动器端口 | 检索 8313、Ray dashboard 30241、`MASTER_PORT=30253` | 与其他任务的固定端口分开 |
| 输出 | 原实验名/目录 | `ago-llama3-8b-to-qwen25-7b-base-<时间>` | checkpoint、日志和审计有独立目录 |

Llama 3 官方模型卡列出的上下文是 8k / 8,192 tokens：[Meta 模型卡](https://github.com/meta-llama/llama3/blob/main/MODEL_CARD.md)。
沿用原来的 10,240-token proposer prompt，再加 1,024-token response，会超过它的上下文范围。
脚本默认用 `8192 - PROPOSER_RESPONSE_LENGTH` 计算 prompt 预算，并在真正加载训练前读取服务器模型的
`config.json/max_position_embeddings` 再校验一次。不能通过调大 prompt 参数绕过模型限制。
原来的超长输入报错行为保留，没有增加静默截断或改变模型 RoPE 配置。

跨族任务沿用原路径生成方式：参考问题 → proposer 提议目标实体 → 检索与证据路径构建 → proposer 出题 → solver rollout → 原奖励与更新。
“直接检索、不构建证据路径”属于另一个独立项目，不混入跨族实验。

以下训练参数沿用 `scripts/7B.sh`：

| 参数 | 默认值 |
|---|---|
| 每节点 GPU | 默认 8 卡；每节点两个角色各 4 卡，双机时每角色共 8 卡 |
| rollout tensor parallel | 每角色 TP=2 |
| 总步数 / train batch / val batch | 600 / 128 / 256 |
| 学习率 / warm-up ratio | `3e-7` / `0.285` |
| PPO mini-batch / micro-batch | 64 / 16 |
| Solver 每题采样数 | 5 |
| Solver warm-up | 前 5 个 global step 跳过 Solver actor 更新 |
| Proposer reward | `intermediate_difficulty` |
| Tool reward | 开启，系数 0.1、warm-up 20、非法 information 惩罚 -1.0 |
| 动态采样与问题池复用 | 沿用原配置；最少 8 个 mixed-correctness 问题组 |
| checkpoint / validation 间隔 | 100 / 50 steps |
| rollout 显存利用率 | Proposer 0.65、Solver 0.75 |

新脚本优先读取 `RESOURCE_NUM_GPU`，未提供时从 `CUDA_VISIBLE_DEVICES` 计算卡数并检查两个角色的卡数能被 TP=2 整除；默认仍为 8 卡。
节点数、rank、主机地址和每机卡数读取平台变量。主节点按原 `7B.sh` 启动 Ray head，
等待全部节点 ALIVE 后通过 `ray job submit` 提交；其他节点加入该 head 并 `sleep infinity`。
保留原 `7B.sh` 的 `ray stop` 行为，在本次集群任务分配的节点上执行。
检索服务仅在主节点启动。跨族训练按 `7B.sh` 使用 `http://127.0.0.1:8313/retrieve`，
通过 `ss` 检查端口是否已监听，未监听时后台启动 Retriever，随后执行原有 600 秒健康检查。
Retriever 输出重定向至 `$RUN_LOG_DIR/retriever.log`，启动器退出时不显式终止 Retriever，与 `7B.sh` 一致。
跨族启动器会报告失败命令、脚本文件和行号；Retriever 使用无缓冲输出，并记录依赖导入、索引读取、
GPU 索引复制、语料与模型加载阶段。初始化期间每 60 秒打印当前调用栈，初始化完成后停止定时打印。
栈输出中的 `Timeout` 是诊断定时器提示；Python 异常仍保留原始 traceback。
若新启动的 Retriever 在健康检查成功前退出，会立即报告 PID、退出码和日志末尾；
健康检查超时则同时显示最后一次 HTTP/连接错误及 Retriever 日志末尾。
主节点的诊断可在平台任务输出和 `$RUN_LOG_DIR/launcher.log` 中查看；完整检索日志在 `retriever.log`。
独立直接检索训练仍使用主节点地址；跨族训练也可通过 `RETRIEVER_URL` 显式覆盖访问地址。
这不改变学习算法；8B 的实际显存占用仍需在服务器验证。

## 环境与端口

评测、生成/判分、跨族训练和独立直接检索训练入口开头均加入：

```bash
sudo ln -sT /nfs/dataset-ofs-llm-ssd /nfs/ofs-llm-ssd
sudo ln -sT /nfs/dataset-ofs-llab-hdd /nfs/ofs-llab-hdd
```

代码仅在对应目标不存在时创建软链接，已有路径会跳过；dry-run 不执行 sudo。


建议将本次代码包解压到新的目录，保留服务器已有代码。包中两个目录彼此独立：

```bash
export RELEASE_ROOT=/nfs/dataset-ofs-llm-ssd/user/luoqinwen/ags_cluster_20261025
mkdir -p "$RELEASE_ROOT"
tar -xzf /绝对路径/AGS1024_cluster_ready_20261025_v3.tar.gz -C "$RELEASE_ROOT"
```

本说明使用的项目路径：

```text
/nfs/dataset-ofs-llm-ssd/user/luoqinwen/ags_cluster_20261025/AGS1024
/nfs/dataset-ofs-llm-ssd/user/luoqinwen/ags_cluster_20261025/AGS1024_answer_retrieval
```

沿用服务器已能运行 AGS 的 Conda 环境：推理/训练/判分 `ago`，检索 `retriever`。
默认初始化文件 `/home/luban/.bashrc`。评测、生成、judge 可通过 `CONDA_INIT_SCRIPT` 覆盖；
两个训练入口通过 `CONDA_INIT_FILE` 覆盖；judge 还支持直接设置 `CONDA_SH`。
启动脚本默认不重新安装 flash-attn。

主项目出题与跨族训练要求 `ago` 中的 spaCy `en_core_web_sm` 能正常执行 NER。可在服务器先检查：

```bash
cd /nfs/dataset-ofs-llm-ssd/user/luoqinwen/ags_cluster_20261025/AGS1024
source /home/luban/.bashrc
conda activate ago
python3 -c 'import torch, verl, vllm, ray; print("torch", torch.__version__, "vllm", vllm.__version__, "ray", ray.__version__)'
python3 -m utils.spacy_runtime --model en_core_web_sm
```

模型、数据、检索索引及 OFS 挂载路径沿用原项目。以下正式命令假设挂载已经可用。
三个最终模型的 `/nfs/dataset-ofs-llab-hdd/...` 路径必须存在；脚本不会替换成另一个挂载位置。

| 入口/阶段 | 检索或 HTTP | Ray dashboard | MASTER_PORT |
|---|---:|---:|---:|
| 三模型评测：1-acc | 28643 | 28657 | 28669 |
| 三模型评测：reward0.2 | 同一串行入口的 28643 | 28927 | 28939 |
| 三模型评测：reward0.5 | 同一串行入口的 28643 | 29153 | 29167 |
| 单模型评测入口单独调用 | 28711 | 28723 | 28739 |
| proposer_7B 出题（单独运行生成脚本） | 29411 | 29423 | 29437 |
| 独立质量 judge | 29833 | 不使用 Ray | 29851 |
| 跨族训练 | 8313 | 30241 | 30253 |
| 独立直接检索训练 | 30517 | 30529 | 30543 |

同一批评测/出题内部按顺序执行，复用该入口的检索端口；不同入口的固定端口不重复。
训练的 Ray head/GCS 默认端口：跨族 `PET_MASTER_PORT=30271`，独立直接检索 `30563`；
其他 Ray 内部服务沿用原 7B 启动方式。评测的 dashboard 端口由原 Python 入口读取，临时 Ray 目录独立创建。
端口隔离不代表 GPU 隔离：同一组 GPU 上的任务请顺序执行；双机训练需在平台为同一个任务分配两个节点。

## 1. 三个最终 Solver 使用同一份数据评测

脚本中已写入用户指定的三个完整模型路径，不需要逐个改模型目录。
默认同一份 `/nfs/ofs-llm-ssd/user/luoqinwen/dataset/data/test.parquet`，
TP=4、val batch=128；生成沿用原 solver-only 的 greedy 设置。

```bash
cd /nfs/dataset-ofs-llm-ssd/user/luoqinwen/ags_cluster_20261025/AGS1024
DRY_RUN=true bash val_only/eval_7b_reward_ablation_models.sh

SKIP_OFS_MOUNT=1 bash val_only/eval_7b_reward_ablation_models.sh \
  /nfs/ofs-llm-ssd/user/luoqinwen/dataset/data/test.parquet
```

输出：`AGS1024/eval_results_solver_only_7b_reward_ablation/<时间_PID>/`。
包含 `dataset.sha256`、`batch_status.tsv`、每个模型的 `.log`、`.tsv` 和 `test_logs/validate.txt`。
每次模型评测结束都会重新核对数据文件哈希；文件变动会停止比较。
任何模型失败、无法解析分数、可检查的数据来源缺分数、结果无法复制，批任务均返回非零退出码。

TSV 中 `nq` 等原列、`macro_avg`、`weighted_avg` 对应原 `val/test_score`。
新增保留 `raw_correctness_*`、`protocol_valid_correctness_*`、`invalid_information_rate_*` 列，
可以分别查看原始答案正确率、满足工具协议的正确率与非法 information 比例；搜索统计继续保留。
本项目验证时不计训练的搜索成本惩罚，但工具协议错误仍会影响 `test_score`，因此它与 raw correctness 可能不同。

## 2. 指定 proposer_7B 生成问题，再独立判断质量

仅加载 `/nfs/dataset-ofs-llm-ssd/user/luoqinwen/models/proposer_7B` 作为待测 proposer，输出名为 `proposer_7B`。
保留现有 paired step-0 流程：默认 500 个参考问题、seed=42，生成 `answer_retrieval` 和 `path_guided` 两种条件的结果，
路径条件 target_hops=3。两个已有脚本名中的 `two_models` 保留以兼容提交命令，实际仅测试一个 proposer。
只输出通过原规则过滤的 QA；不足 500 条属于生成结果，需要连同生成有效率报告。

```bash
cd /nfs/dataset-ofs-llm-ssd/user/luoqinwen/ags_cluster_20261025/AGS1024
export QA_RUN=/nfs/dataset-ofs-llab-hdd/users/luoqinwen/AGO/proposer_quality_$(date +%Y%m%d_%H%M%S)

DRY_RUN=true OUTPUT_ROOT="$QA_RUN" bash proposer_generation_test/generate_two_models_qa.sh
MOUNT_OFS=false OUTPUT_ROOT="$QA_RUN" bash proposer_generation_test/generate_two_models_qa.sh

# 上一步成功后，在同一个终端执行；若换终端，先把 QA_RUN 设为实际生成目录。
JUDGE_CUDA_VISIBLE_DEVICES=0,1 bash server_tasks/judge_final_questions.sh "$QA_RUN"
```

默认 judge 使用服务器原始 `Qwen2.5-7B-Instruct`，与待评 checkpoint 分离，TP=2。
每题先仅给问题与原文片段，盲答并校验引文；
再判断问题是否清楚、目标答案是否正确/唯一、证据是否支持、是否真的需要多跳。
传给 judge 的证据不含生成路径和答案标签；第二轮才提供待核验答案。

主要结果：

```text
$QA_RUN/proposer_7B.qa_pairs.jsonl
$QA_RUN/proposer_7B/summary.json
$QA_RUN/quality/judgments.jsonl
$QA_RUN/quality/quality_summary.json
$QA_RUN/quality/manifest.json
```

`quality_summary.json` 按模型及生成条件分别汇总，并保留生成有效率、质量通过/不通过/未知计数、
已知判断中的通过率、每个参考问题的确认合格产出率。
这是基于所给证据的模型判断，不能当作人工标注真值；证据不足保留 unknown。
接口失败会重试、保留原始错误，并返回非零退出码，不把失败算成错误答案或直接丢掉。

如已有另一个 judge 服务，可显式指定，不自动发往外部服务：

```bash
START_JUDGE=false \
JUDGE_BASE_URL=http://127.0.0.1:你的judge端口/v1 \
JUDGE_MODEL_NAME=该服务的实际模型名称 \
bash server_tasks/judge_final_questions.sh "$QA_RUN"
```

本地换 judge 权重可用 `JUDGE_MODEL_PATH=/绝对路径`、`JUDGE_TP=...`、`JUDGE_CUDA_VISIBLE_DEVICES=...`。
重跑判分需设置新的 `QUALITY_OUTPUT_DIR`，已有结果目录不会被覆盖。

## 3. 跨族训练

```bash
cd /nfs/dataset-ofs-llm-ssd/user/luoqinwen/ags_cluster_20261025/AGS1024
DRY_RUN=1 bash scripts/llama3-8b-to-qwen25-7b-base.sh

SKIP_OFS_MOUNT=1 \
PROPOSER_BASE_MODEL=/nfs/ofs-llm-ssd/models/opensource/Meta-Llama-3-8B-Instruct \
SOLVER_BASE_MODEL=/nfs/ofs-llm-ssd/models/Qwen/Qwen2.5-7B \
bash scripts/llama3-8b-to-qwen25-7b-base.sh
```

默认训练数据为 `dataset/data/train.parquet`，验证 `dataset/data/nq_test.parquet`，参考问题池 `dataset/data/train.json`。
checkpoint：`/nfs/ofs-llab-hdd/users/luoqinwen/AGO/ago-llama3-8b-to-qwen25-7b-base-<时间>/`。
日志：`AGS1024/training_logs/<实验名>/`。
如服务器 LLaMA 权重实际存放在别处，只改 `PROPOSER_BASE_MODEL`；tokenizer 默认随该路径变化。

## 4. 独立直接检索训练

本项目已经存在，继续使用它，不重新复制一个实验，也不改成从数据集读取标准答案。

```text
参考问题 → proposer 产生目标实体 → 原实体过滤
→ 检索目标实体相关文档（初始 top-k=8）→ 原检索支持过滤
→ 目标实体 + 检索文档交给 proposer 生成问题
→ 原问题过滤 → Solver rollout → 原奖励 → Proposer / Solver 更新
```

不构建证据路径，不做桥接实体扩展。目标实体生成与后续训练均保持已有独立项目的行为。
审计保存完整初始检索 chunk；prompt 中的文档长度限制仍沿用现有直接检索实现。

```bash
cd /nfs/dataset-ofs-llm-ssd/user/luoqinwen/ags_cluster_20261025/AGS1024_answer_retrieval
DRY_RUN=1 bash scripts/7B-answer-retrieval.sh
SKIP_OFS_MOUNT=1 bash scripts/7B-answer-retrieval.sh
```

默认 Qwen2.5-7B-Instruct proposer / Qwen2.5-7B Base solver，8 卡、600 步。
checkpoint：`/nfs/ofs-llab-hdd/users/luoqinwen/AGO/ago-qwen2.5-7b-answer-retrieval-<时间>/`。
日志：该独立项目的 `training_logs/<实验名>/`。

## 5. Solver 更新审计

以上两个训练入口已打开审计，无需另起脚本：

```text
training_logs/<实验名>/solver_audit/run_<UTC时间>_<ID>/
  manifest.json
  steps_00000006_00000006.jsonl
  steps_00000006_00000006.summary.json
  ...
```

只在 Solver actor 更新成功后记录实际使用的 mixed-correctness 问题组；这与两个入口默认开启的 mixed-group 筛选一致。
dummy、零 loss padding、跳过的更新不计入。前 5 步 Solver warm-up 期间没有实际 Solver 更新，审计区间可为空。
保存问题、目标答案/接受答案、来源与复用身份、生成/更新 step、原始证据 chunk、各 rollout 的答案/正确性/奖励、实体频次。
直接检索分支的 evidence path 只有兼容包装、没有边，不表示已构建路径。
独立事实判断字段初始为 `pending/null`；保存审计记录本身不会调用 judge 或改动训练 reward。

默认 `SOLVER_AUDIT_SAVE_FREQ=1`。正常每步落盘；进程在更新成功到写盘之间被强杀时，最后一批仍可能来不及保存。
普通旧训练入口仍沿用配置的 50-step flush；本次两个入口明确覆盖为每步保存，单机和多机均由主训练进程统一写入。

## 6. 训练性能优化（2026-10-28）

当前主项目默认启用以下四项。配置位于 `config/ago_trainer.yaml`，独立的
`AGS1024_answer_retrieval` 目录不会自动获得这些修改。

| 优化 | 默认行为 | 配置 |
| --- | --- | --- |
| 多轮引擎常驻 | Solver 一次完整多轮 rollout 内只进入一次引擎；最后一轮或异常时释放，随后才计算 logprob/更新 | `actor_rollout_ref.rollout.keep_engine_active=true` |
| 跨步文档预处理缓存 | 复用切句、NER、句子匹配信息；每轮检索结果、分数、路径重新处理 | `training_performance.document_cache.enable=true` |
| 跳过无用 proposer logprob | 确定需要更新后才对原始完整生成批次计算，再映射到筛选/补齐后的更新批次 | `training_performance.skip_unused_proposer_logprob=true` |
| 跳过重复权重同步 | 参数版本未变且确认权重仍保留时跳过同步；更新或加载 checkpoint 后强制同步 | `actor_rollout_ref.rollout.skip_redundant_weight_sync=true` |

引擎优化适用于 FSDP/fsdp2 + 同步 vLLM，训练与 Solver-only 评测均接入多轮会话。
跨会话权重去重针对非 LoRA 模型；未知休眠行为或会丢弃权重的休眠级别回退完整同步。
多轮之间保存/恢复原有生成随机状态，不调整 prompt、采样设置、batch 筛选、奖励或更新规则。
若 proposer 启用 critic 或 KL-in-reward，logprob 延后计算自动关闭，保留原有依赖顺序。

文档缓存默认最多 4096 个文档切句条目、65536 个实体识别条目及 65536 个句子匹配条目，
由 `training_performance.document_cache.max_documents` / `max_sentences` 调整。
内容、标题或预处理模型配置变化会使用新键或清空缓存；LRU 淘汰只导致重算。
缓存仅驻留当前训练进程的 CPU 内存。延后 logprob 也会暂存原始 CPU 批次，当前步结束后释放。

对照旧流程时，将上述四个开关设为 `false`；若启动器另有 proposer/solver 角色级覆盖，
也应在对应的 `proposer_actor_rollout_ref.rollout` / `solver_actor_rollout_ref.rollout` 中关闭。
可查看 `performance/proposer_logprob_computed_rows`、`performance/proposer_logprob_skipped_rows`、
`performance/document_cache/*` 及 rollout 返回的 `timing` 中的
`weight_sync_count`、`weight_sync_skipped`、`engine_session_reuse` 核对实际生效情况。

本次回归覆盖随机状态、生成输入/输出、原始 logprob 批次及筛选映射、缓存失效/淘汰和异常清理。
这些是本地 CPU/替身测试；实际吞吐、显存峰值及 GPU 生成一致性仍需在服务器上做同配置对照。

显存记录（2026-10-29）：同步 FSDP/vLLM worker 默认使用 NVML 在 weights/KV 的
wake 前后及 sleep 前后采样，输出以 `[GPU_MEM]` 开头的 JSON。每条保留模型、节点、PID、
物理 GPU UUID/index；`used_gib`、`free_gib`、`total_gib` 是整卡物理读数，包含检索等其他进程。
`torch_allocated_gib` / `torch_reserved_gib` 单列 PyTorch 记账，不与物理读数混用。
`kv_pool_capacity_gib`（底层接口可用时）是计划恢复的 KV 池容量，休眠后仍有该数值不代表显存未释放。
`sampled_peak_used_gib` 仅为上述边界采样点的最大值，不保证捕获 GPU 运算中间的瞬时峰值。

默认输出第一次和每第 10 次引擎激活的边界数据，其余激活只保留当前作用域最近 8 条记录；
OOM/异常时自动补印这些记录。不会在多轮的每个 token 或每个内部生成轮次采样。
各节点启动前设置 `AGS_GPU_MEMORY_LOG_EVERY=1` 可输出全部边界，设置为 `0` 关闭查询与输出；
默认值为 `10`。NVML 不可用时打印一次 warning 并关闭记录，训练继续。
记录不增加 CUDA 同步、模型计算、缓存清理或峰值重置，仅增加少量 CPU 查询和低频日志；
不能承诺绝对零开销，实际速度影响尚未在服务器 GPU 上测量。

## 本地验证边界

- 主项目：11 个启动器/判分回归、11 个 Solver 审计回归、5 个已有 paired 实验检查通过。
- 独立项目：7 个直接检索集成检查、11 个 Solver 审计回归通过。
- 8 个 Bash 启动文件语法通过；Python 语法通过；两条训练命令各 101 个 Hydra override 语法解析通过。
- 新增 4 个训练/评测启动检查：双机 rank0/rank1 与每机 4/8 卡 dry-run、真实 Bash 分支配合 Ray/Conda/检索命令替身、原 val_only 入口与 dashboard 端口传递。
- 验证包含本地 HTTP judge 替身、失败记录保留、进程退出清理和 Ray 参数传递替身。
- 本机没有运行服务器 CUDA 模型、真实 Ray/verl 训练或完整评测；上述检查不能代表远端 GPU 端到端成功。

修改前后文件哈希与删除清单见 `SERVER_UPDATE_MANIFEST.json`；独立项目的初始 `SOURCE_COPY_MANIFEST.json` 保留作历史快照。
