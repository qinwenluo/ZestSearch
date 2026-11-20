# 独立 Search-R1 评测

复制整个 `search_r1_eval/` 到 GPU 服务器即可使用，不需要复制 AGS、安装 verl，或启动 actor/critic/Ray 训练器。当前 Search-R1 GRPO v0.3 单模型入口是 `eval_search_r1.sh`；任意单模型入口是 `eval_cluster.sh`；Search-R1 和 AGO 两模型可提交 `eval_two_models.sh`。这些入口均自动启动检索服务，再执行带搜索的生成与 EM 评测。模型权重、测试集、Wikipedia 语料和 FAISS 索引不包含在目录中。

上游固定到 [Search-R1 `598e61bd1d36895726d28a8d06b3a15bed19f5d3`](https://github.com/PeterGriffinJin/Search-R1/tree/598e61bd1d36895726d28a8d06b3a15bed19f5d3)，核对日期 2026-10-25。来源、文件哈希和有意保留的差异见 `UPSTREAM.json`；Apache-2.0 许可证在 `vendor/LICENSE.Search-R1`。

## 1. 集群提交：只改模型路径

### 只评测新下载的 Search-R1 GRPO v0.3

`eval_search_r1.sh` 已固定服务器模型路径：

```text
/nfs/dataset-ofs-llm-ssd/user/luoqinwen/models/search-R1
```

将本地新下载并校验的 `~/models/search-R1` 整个目录放到上述服务器路径，同时将整个 `search_r1_eval/` 目录更新到服务器，然后只需提交：

```bash
bash /path/to/search_r1_eval/eval_search_r1.sh
```

脚本开头保留两条 NFS 链接命令，直接管理自己的环境、检索服务和模型进程。启动后会离线校验服务器上的 7 个权重分片，哈希固定为官方 `SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-grpo-v0.3`，与本次 ModelScope 下载一致；通过后才启动检索服务和模型推理。结果目录中保留 `model_integrity.json`。如果文件缺失、混入额外分片或哈希不匹配，任务会失败并停止。

默认使用完整 `test.parquet`、Search-R1 提示词、模型自身 tokenizer，采样参数为 temperature=1、top_p=0.95、seed=42；搜索和评分预算与之前的独立评测器一致。

每次提交输出到本目录 `outputs/search-R1/<模型名>_<时间>.<随机后缀>/`：

```text
search-R1.metrics.json        本次模型的汇总分数
model_integrity.json          本次服务器权重校验结果
evaluation/metrics.json       同一份汇总分数
evaluation/predictions.jsonl  逐题轨迹和分数
evaluation/manifest.json      配置、输入哈希与完成状态
launcher.log / eval.log / retriever.log
job_status.txt
```

### 任意单模型的通用入口

`eval_cluster.sh` 沿用 `val_only` 的已有集群环境和共享资源。只需修改脚本顶部这一行，填写**合并后的 HF 模型目录**：

```bash
MODEL_PATH_IN_SCRIPT="/nfs/dataset-ofs-llab-hdd/users/luoqinwen/AGO/your_run/global_step_200/solver_actor_merged_hf"
```

然后向集群提交下面这一条命令，不需要参数、环境变量前缀或另开终端：

```bash
bash /path/to/search_r1_eval/eval_cluster.sh
```

脚本依次完成：

1. 检查模型、数据、索引和语料路径，创建本次运行独有的结果目录。
2. 从 `/home/luban/.bashrc` 初始化 Conda，检查 `ago` 推理环境和 `retriever` 检索环境。
3. 保留调度器的 `CUDA_VISIBLE_DEVICES`；按实际可见 GPU 数和模型注意力头数，从 4、2、1 中自动选 TP。
4. 在 `retriever` 环境启动本目录内的官方检索服务。使用操作系统分配的空闲端口，并保持该 socket，避免同时提交时抢端口。
5. 最多等待 900 秒，并实际发送检索请求检查返回文档；通过后在 `ago` 环境加载模型评测。
6. 保存完整日志和结果；完成、失败或收到取消信号时清理本次启动的检索和推理进程。模型评测失败的退出码会传回集群。

数据和检索资源默认位于 `/nfs/dataset-ofs-llm-ssd/user/luoqinwen/`，对应 `val_only` 当前路径；如果该根目录不存在而旧挂载 `/nfs/ofs-llm-ssd/user/luoqinwen/` 存在，自动使用旧挂载。相对资源路径为：

```text
dataset/data/test.parquet
AGO_retriever/scripts/peterjin/debug_cache/e5_Flat.index
AGO_retriever/scripts/peterjin/debug_cache/wiki-18.jsonl
AGO_retriever/models/retriever/intfloat/e5-base-v2
```

与 `val_only` 一致，集群入口默认使用 **GPU FAISS**，索引在任务可见 GPU 上分片，与模型共享这些 GPU；vLLM 显存比例为 **0.6**，推理批量为 **128**。不会静默切换为 CPU FAISS。检索环境需要已有 GPU FAISS 安装；如果明确要用 CPU 索引，可在脚本中将 `RETRIEVER_USE_FAISS_GPU` 默认值改为 `false`，E5 encoder 仍使用 GPU。这是单节点评测入口。

提示词默认是 `search-r1`，使用模型自身 tokenizer，保留所有测试样本；搜索预算、采样和评分规则见第 4 节。`EVAL_LIMIT` 默认留空表示跑完整测试集，在脚本内填 `32` 可先跑小样本。高级设置也集中在脚本顶部，正常集群提交只需填写模型路径。已有挂载和两个 Conda 环境直接复用。

结果写入本目录 `outputs/<模型名>_<时间>.<随机后缀>/`，每次提交单独建目录：

```text
launcher.log                  启动、环境检查与健康检查进度
retriever.log                 检索服务日志
eval.log                      模型加载与评测日志
command.sh                    实际评测命令记录
job_status.txt                退出码、运行阶段、结束时间
evaluation/metrics.json       汇总分数
evaluation/predictions.jsonl  逐题轨迹与分数
evaluation/manifest.json      评测参数、版本、哈希和完成状态
```

### 已指定的两个模型依次评测

`eval_two_models.sh` 已写入以下两个模型，按顺序运行，无需再填写路径：

1. `/nfs/dataset-ofs-llm-ssd/user/luoqinwen/models/search-R1`
2. `/nfs/dataset-ofs-llab-hdd/users/luoqinwen/AGO/ago-qwen2.5-7b/model`

提交命令：

```bash
bash /path/to/search_r1_eval/eval_two_models.sh
```

两个模型都使用上面的 Search-R1 提示词、数据、解码与评分设置，以及各自目录中的 tokenizer。新脚本调用同目录的 `eval_cluster.sh`，每个模型独立启动并清理检索服务和推理进程，完成清理后才启动下一个。无需修改单模型脚本里的 `MODEL_PATH_IN_SCRIPT`。

每次提交创建独立的 `outputs/two_models_<时间>.<随机后缀>/`，两个模型的结果分别保存：

```text
search-R1.metrics.json                Search-R1 汇总分数
ago-qwen2.5-7b.metrics.json            AGO 汇总分数
search-R1.log                         Search-R1 完整运行日志
ago-qwen2.5-7b.log                     AGO 完整运行日志
summary.tsv                          两个模型的状态、退出码与输出路径
batch.log / batch_status.txt          总调度日志和退出状态
search-R1/evaluation/                 Search-R1 的 metrics、predictions、manifest
ago-qwen2.5-7b/evaluation/             AGO 的 metrics、predictions、manifest
```

一个模型普通报错后，会保留其日志并继续尝试另一个；任一模型失败，总任务返回非零退出码。失败模型不会生成顶层的成功分数文件，其已有中间输出仍保存在各自子目录。取消任务会清理当前模型进程，并停止后续评测。重复提交使用新目录，不覆盖已有结果。

### 手动运行已有检索服务的场景

推荐复用已有 `ago` CUDA 环境。`requirements.txt` 使用当前 AGS lock 中的 vLLM 0.10.2、Transformers 4.56.2 等版本；已有兼容环境无需重装。新环境可执行 `python -m pip install -r /path/to/search_r1_eval/requirements.txt`。实际模型推理需要 Linux/CUDA。

在 GPU 服务器上，将 `/path/to/search_r1_eval` 替换为这个文件夹的绝对路径：

```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ago

CUDA_VISIBLE_DEVICES=1 TP_SIZE=1 \
RETRIEVER_URL=http://127.0.0.1:28711/retrieve \
bash /path/to/search_r1_eval/run_eval.sh \
  /nfs/ofs-llm-ssd/user/luoqinwen/models/search-R1 \
  /nfs/ofs-llm-ssd/user/luoqinwen/dataset/data/test.parquet
```

`run_eval.sh` 已将上面现有的 `test.parquet` 和检索 URL 设为默认值，所以在这些资源已就绪时，**只传模型路径即可**。它不会修改挂载、安装包、关闭现有服务或猜测另一套 tokenizer。

模型较大时显式指定推理 GPU，例如 `CUDA_VISIBLE_DEVICES=1,2 TP_SIZE=2`。下面的可选检索服务示例使用 GPU 0；请按实际机器调整两者。多卡张量并行会影响显存和速度，不是多次采样或投票。

可以直接调用 Python，所有路径与参数均可覆盖：

```bash
CUDA_VISIBLE_DEVICES=1,2 python3 /path/to/search_r1_eval/evaluate.py \
  --model /path/to/merged_hf \
  --data /path/to/test.parquet \
  --retriever-url http://127.0.0.1:28711/retrieve \
  --tensor-parallel-size 2 \
  --output-dir /path/to/results/search_r1_run_01
```

模型目录应包含 HF 配置、tokenizer 和合并后的模型权重，不能直接传 FSDP rank 文件或未经合并的训练检查点。若 tokenizer 单独保存，显式指定 `--tokenizer /path/to/tokenizer`。默认使用模型自己的 tokenizer/template，不按文件名选择 Instruct tokenizer。

## 2. 检索服务

已有 AGS/Search-R1 `/retrieve` 服务可以直接复用。请求格式是：

```json
{"queries": ["capital of France"], "topk": 3, "return_scores": true}
```

响应是 `{"result": [[{"document": {"contents": "Title\nPassage text"}, "score": 0.9}]]}`，每个 query 对应一个结果列表。

使用 `eval_cluster.sh` 时，检索服务已由脚本自动管理，**跳过本节手动启动步骤**。需要单独维护检索服务时，本目录也包含**未经修改的官方 retriever**和薄启动器，可在另一个终端执行一次，保持它运行：

```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate retriever

RETRIEVER_CUDA_VISIBLE_DEVICES=0 RETRIEVER_PORT=28711 \
bash /path/to/search_r1_eval/start_retriever.sh
```

启动器默认沿用当前工程已有的这些资源路径：

```text
index:  /nfs/ofs-llm-ssd/user/luoqinwen/AGO_retriever/scripts/peterjin/debug_cache/e5_Flat.index
corpus: /nfs/ofs-llm-ssd/user/luoqinwen/AGO_retriever/scripts/peterjin/debug_cache/wiki-18.jsonl
model:  /nfs/ofs-llm-ssd/user/luoqinwen/AGO_retriever/models/retriever/intfloat/e5-base-v2
```

可以通过 `RETRIEVER_INDEX_FILE`、`RETRIEVER_CORPUS_FILE`、`RETRIEVER_MODEL_PATH` 覆盖。默认 FAISS 索引在 CPU，**E5 encoder 仍使用 CUDA**；CPU 索引需要足够的主机内存。已有 GPU FAISS 环境时可设 `RETRIEVER_USE_FAISS_GPU=1`，需保证索引装得进指定 GPU。新建检索环境可参考 `requirements-retriever.txt`；不要在 GPU FAISS 环境里直接安装其中的 `faiss-cpu`。

无需重新构建已有索引。保证语料行序与索引一致；“同为 E5/top-k=3”不能证明检索内容完全一致。可用 `--retriever-label "wiki18 / index-version / e5-base-v2"` 记录资源版本说明。

## 3. 数据与提示词

支持已有 AGS/verl parquet：

```text
data_source
prompt: [{role: user, content: "... Question: ..."}]
reward_model.ground_truth.target: [answer, alias, ...]
```

也支持 JSONL，单行示例：

```json
{"question":"What is the capital of France?","golden_answers":["Paris"],"data_source":"example"}
```

默认 `--prompt-mode search-r1`：从 `question`、`extra_info.question` 或最后一个 user prompt 的 `Question:` 后提取问题，重建官方提示词，然后应用**该模型 tokenizer 自带的 chat template**。没有 template 时按官方逻辑直接使用文本。提取失败会报错，不会猜测整段指令就是问题。

`--prompt-mode dataset`：保留 parquet 中的原始消息，仍按当前 tokenizer 渲染。此模式适合固定提示词、单独比较评测循环；默认模式则更接近官方预处理。两种模式会写入 manifest。

默认按输入文件/行序评估全部记录，支持 `--data a.parquet b.parquet`、`--data-sources hotpotqa musique` 和 `--limit 32`。没有自动下载数据、随机抽样、按答案过滤或跨数据集去重。数据文件及实际样本顺序均记录哈希。

## 4. 对齐范围与保留的上游行为

| 项目 | 默认行为 |
|---|---|
| 搜索协议 | `<search>query</search>`，工具观测为 `<information>...</information>` |
| 轮数 | 4 轮允许搜索，对仍未结束的样本追加 1 次生成，最后一次不执行搜索 |
| 单轮生成 / 观测 | 500 / 500 token；观测直接截断，不修补 `</information>` |
| 历史窗口 | 4096 token，超长后保留最近内容；首次输入超过上限则报错 |
| 评分用初始 prompt | 最后 2048 token，与原始 `max_start_length` 对齐 |
| 主指标评分用 response | 所有生成和观测累计后的**前 4096 token** |
| 解码 | `temperature=1, top_p=0.95, top_k=-1, n=1`；显式 `--temperature 0` 切换贪心 |
| 评分输入 | 一次 decode 拼接后的 prompt token IDs + response token IDs |
| 主指标 | 原版 answer 提取 + normalized exact match，任一正确答案别名命中即可 |
| 额外惩罚 | 没有 AGS 的模型自写 information 判零、搜索成本或训练格式负分 |
| 尾批 | 默认保留；`--drop-last --batch-size 256` 可复现官方脚本的丢尾批行为 |

默认采样来自上游**搜索路径的实际调用链**：验证入口虽设 `do_sample=False`，但循环重建 batch 时丢失 metadata，底层退回温度 1 的采样。本工具直接设置参数，避免依赖这个偶然行为。它不是对作者所有论文运行设置的推断。

主指标特意保留原始 scorer 的细节：整段文本至少出现两个完整 `<answer>...</answer>` 才提取最后一个。**官方 prompt 本身就有两个完整块：格式说明中的 `<answer> and </answer>`，以及 Beijing 示例。** 因而极端情况下，即使模型没有生成答案，最后一个匹配仍可能来自 prompt。工具不静默修正这条原版规则；输出 `generated_answer_present` 和 `positive_score_without_generated_answer_count` 供检查。自定义 dataset prompt 没有示例时，单个正确答案块也可能被原版函数判零。

这是从官方实现抽离的独立推理器，移除了 Ray/verl、权重同步与训练初始化。vLLM 版本、GPU 数量、批次分组和数值内核不同，不能承诺与旧版分布式运行逐 token 一致；同一个 seed 也不能消除这些差异。尾批策略、提示词、检索资源、采样参数都必须对齐，才能比较 benchmark 数字。

## 5. 输出和最小对照

每次运行创建新目录，默认在本目录 `outputs/` 下。指定的 `--output-dir` 已存在时直接报错，不覆盖旧结果。

- `metrics.json`：各数据集 `em`、样本数、整体按样本加权 EM、`macro_em`；分数范围为 **0..1**。
- `predictions.jsonl`：逐题答案、主分数、完整轨迹、各轮原始生成 token、query、文档、观测、停止原因和截断诊断。
- `manifest.json`：上游 revision、实际参数、软件版本、输入/实现哈希、tokenizer 模板哈希、GPU 可见性、尾批与完成状态。模型路径会被记录，不会为大型权重或远程检索索引计算全量哈希。

`full_trace_score` / `full_trace_em` 使用未裁掉末尾的完整轨迹重算相同 EM，**仅作为诊断，主指标仍是 `score` / `em`**。`correct_answer_lost_to_truncation_count` 能检查前面讨论的“正确答案生成了却被裁掉”；`search_budget_exhausted_count` 能检查最后仍想搜索的样本。完整轨迹中自生成 information 仅记录，不扣分。

HTTP 失败或返回格式错误会使整个运行失败，manifest 标记 `failed` 并保留已经写出的轨迹；不会把检索服务故障当成答错后继续生成一个正常评测分数。

先做不使用模型/GPU/HTTP 的数据检查：

```bash
DRY_RUN=1 bash /path/to/search_r1_eval/run_eval.sh \
  /path/to/merged_hf /path/to/test.parquet --limit 32
```

再做真实 GPU 小样本测试：

```bash
CUDA_VISIBLE_DEVICES=1 TP_SIZE=1 \
bash /path/to/search_r1_eval/run_eval.sh \
  /path/to/merged_hf /path/to/test.parquet --limit 32 --batch-size 16
```

比较 AGS 提示词/贪心行为时，可在同一命令后明确加上 `--prompt-mode dataset --temperature 0`。比较搜索预算可单独修改 `--max-turns 3`。每次固定其他参数、使用新输出目录；随机采样对照应重复 seed。

## 6. 本地验证边界

执行 `python3 -m unittest discover -s /path/to/search_r1_eval -p 'test_*.py' -v`。当前 37 项 CPU 测试全部通过，shell 语法、Python 编译和上游 vendor 文件哈希检查通过。评测器的 22 项测试覆盖原版判分、信息标签不扣分、活跃样本对齐、最后一轮搜索禁止、截断、真实本地 HTTP 接口、parquet、失败状态和独立复制运行。

集群入口另有 15 项 CPU 测试，使用模拟 Conda/CUDA/模型和真实本地 HTTP，检查无参数启动、含空格路径、调度器 GPU 限制、环境切换、自动端口、健康检查、检索启动失败/超时、模型失败退出码以及 SIGTERM 下的子进程清理。也验证了两模型串行运行及结果隔离、首个失败后继续、取消时跳过后续模型、指定目录不覆盖旧输出，以及 Search-R1 单模型入口的权重校验和命名指标文件输出。模拟分片改动一个字节后，入口会在检索和推理启动前失败。测试使用假的 sudo 命令，避免操作本机挂载。薄启动器还验证了端口 socket 的持有和原有手动入口兼容性。

`eval_search_r1.sh` 的权重校验代码还单独对本地真实下载的 GRPO v0.3 模型执行过，7 个实际权重分片全部匹配。

另已将抽离循环与固定 revision 的原始 `LLMGenerationManager` 做 7 组 CPU 差分比较：提前作答、不同样本异步结束、无效动作恢复、最终轮搜索、观测截断、累计响应截断、评分 prompt 后缀，输出轨迹与 EM 一致；官方 prompt 文本也逐字一致。

这些是模拟模型输出的机制测试。当前本机没有 vLLM/CUDA，**尚未在真实 GPU 上加载模型，也未验证真实 Wikipedia/FAISS 检索端到端运行**。
