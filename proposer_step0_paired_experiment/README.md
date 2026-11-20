# Step-0 proposer paired experiment

这个文件夹只做一件事：完全沿用 AGScopy 的 proposer 训练生成流程，运行到
step 0 的 proposer 产出问题为止，然后停止。不会执行 solver rollout、solver
更新或 proposer 更新，也不会修改文件夹外的源码。

为了保持与训练启动阶段一致，原始 `main_ago` 仍会初始化 proposer 和 solver
worker；但是进入 `fit()` 后只调用 proposer rollout。solver 不生成答案、不计算
reward，也不执行任何参数更新。

启动脚本只依赖 AGScopy 原本的 `scripts/7B.sh`，不依赖任何旧实验文件夹，
因此远端 AGScopy 代码存在时只需额外上传本文件夹。

## 两组数据怎么对应

1. 从 `data.train_files` 指向的同一个 `train.parquet` 中按固定随机种子抽取
   500 个不重复参考问题。
2. 每个参考问题由 proposer 产生一个候选目标实体，并经过训练代码现有的
   实体过滤和初始检索支持过滤。
3. 同一个合格目标实体及同一份初始检索结果同时进入两组：
   - `answer_retrieval`：扩展次数为 0，只使用初始检索材料。
   - `path_guided`：使用当前训练代码的 evidence-path 构建与扩展。
4. `path_guided` 使用训练代码的 `make_prefix_for_proposer_question`；
   `answer_retrieval` 使用规则对齐但不提 path、bridge、edge 的直接检索提示词，
   避免用不存在的路径概念干扰基线。两组都使用训练代码现有的
   `_validate_generated_question` 合法性过滤。
5. 只有通过过滤的最终问题会写入 `valid_questions/`。失败问题的原文不会保存，
   但失败原因计数、生成尝试数和合法率会写入 `summary.json`。

这里的合法率有两个分母：

- `valid_rate_per_reference = 合法问题数 / 500`，适合比较完整流水线产出率；
- `valid_rate_per_generation_attempt = 合法问题数 / 实际进入问题生成的数量`，
  用来排除目标实体或路径构建失败的影响。

## 服务器运行

把整个 `proposer_step0_paired_experiment` 放在远端 AGScopy 根目录下，然后：

```bash
cd /nfs/ofs-llm-ssd/user/luoqinwen/AGS
bash proposer_step0_paired_experiment/verify_code.sh
bash proposer_step0_paired_experiment/run_8gpu.sh
```

在不带 AGO 依赖的本地 Python 中，`verify_code.sh` 会跳过依赖完整 AGS
运行环境的零扩展上下文单测；在服务器的 `ago` conda 环境中该测试应实际执行。

默认使用 8 张 GPU、500 个参考问题、随机种子 42。可以这样覆盖：

```bash
STEP0_REFERENCE_COUNT=500 \
STEP0_REFERENCE_SEED=42 \
STEP0_OUTPUT_DIR=/nfs/ofs-llab-hdd/users/luoqinwen/evidence_path_qa_experiment/my-step0-run \
bash proposer_step0_paired_experiment/run_8gpu.sh
```

运行时应在 Ray driver 和 worker 日志中看到：

```text
[proposer-step0-paired] isolated QA-generation override installed
```

如果没有看到这行，立即停止，说明隔离覆盖没有在该进程生效。

脚本还设置了第二层保险：提交 Ray job 时强制传入原生
`qa_generation_only.enable=true`。因此即使隔离覆盖意外失效，也只会执行原生
generation-only 后退出，绝不会进入 PPO 或 solver 更新；随后脚本会因为找不到
本实验专用的 `mode=step0_paired_proposer_only` 而返回失败。

如果日志最后出现：

```text
isolated TaskRunner patch did not run; native generation-only fallback ...
```

说明安全回退生效了，但那次输出不是两组配对实验，不能用于统计。请同步本目录的
最新版本后重新运行。正确的新任务会以
`python3 -m proposer_step0_paired_experiment.main_step0` 启动，并最终打印：

```text
Paired step-0 run verified: .../summary.json
```

Ray worker 中使用延迟覆盖：`sitecustomize.py` 启动时不会导入 torch 或初始化
CUDA，而是在 TaskRunner 正常导入 trainer 后才安装覆盖。这可以避免 FSDP
初始化时多个 rank 误占同一张 GPU，触发 `Duplicate GPU detected`。

启动参数还会关闭 proposer 和 solver 的 reference policy。该实验只做 proposer
推理，不计算 KL 或更新参数，因此 reference policy 不参与结果，也不应初始化。

## 输出与复核

主要文件：

- `reference_manifest.jsonl`：固定的 500 个 train.parquet 参考问题；
- `eligible_targets.jsonl`：通过实体与检索支持过滤的目标答案；
- `valid_questions/answer_retrieval.jsonl`：第一组合法问题；
- `valid_questions/path_guided.jsonl`：第二组合法问题；
- `valid_questions/combined.jsonl`：两组合并后的合法问题；
- `summary.json`：尝试数、合法问题数、两种合法率及失败原因。

`summary.json` 的 `timing` 字段还会记录完整的 wall-clock 时间（单位为秒）：

- 共享阶段：参考问题采样、manifest 写入、目标 prompt 构建、目标生成、目标解析与过滤、
  seed retrieval、retrieval 过滤与审计、eligible target 写入和 combined 输出写入；
- 每种问题生成方式：context construction、question generation、question validation
  和合法问题文件写入；
- 汇总指标：完整流水线时间、已归属阶段时间、未归属框架开销，以及每种方式从
  context construction 到 validation 的 `method_total_seconds`。

每个阶段同时保存 `input_count` 与 `seconds_per_input`；模型生成阶段还保存
`batch_count`、配置的 batch size，以及 batch preparation、proposer rollout、
response decode 三个子阶段。Path-guided 的 context construction 还会单独记录
expansion retrieval 的调用数、query 数和耗时，以及扣除 retrieval 后的 context
计算时间。两种方式使用相同 batch size 的纯条件 batch，
并按轮次交替执行，因而 `question_generation.total_seconds` 可以直接比较。共享的目标
生成和 seed retrieval 不会被人为摊入任何一种方式。计时使用单调的
`time.perf_counter`，问题生成时间包含 batch 准备、proposer rollout 和 decode。

`eligible_targets.jsonl` 和每条合法问题还保存同一份初始检索的 SHA-256 与
文档 ID，便于事后确认两组确实共用了 seed retrieval。若 Path-guided 某条无法
构建上下文，该失败会计入 summary；`shared_generation_attempt_reference_count`
明确给出真正同时进入两组生成的配对数量。

运行结束后执行：

```bash
python3 proposer_step0_paired_experiment/audit_outputs.py \
  --run-dir /path/to/your/output
```

审计通过时输出 `"ok": true`，并列出两组合法问题数量及比例。
