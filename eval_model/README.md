# Solver-only 评测与加速

`checkpoint_presets.tsv` 记录历史 checkpoint 的模型目录、端口、分词器和评测参数。使用统一入口选择预设，或沿用 `eval_scripts/` 下的同名符号链接。

```bash
bash eval_model/eval_checkpoint.sh --list
DRY_RUN=true bash eval_model/eval_checkpoint.sh ago-llama3-8b-to-qwen25-7b-base_step450
CHECKPOINT_PATH=/path/to/model bash eval_model/eval_checkpoint.sh ago-qwen2.5-7b_step400 /path/to/test.parquet
```

评测通过 `validate_solver_only.sh` 使用以下配置。

| 环境变量 | 默认值 | 行为 |
| --- | --- | --- |
| `VAL_KEEP_ENGINE_ACTIVE` | `true` | 同步 FSDP/vLLM 在整次评测期间保持同一个 rollout session，跨 batch 复用引擎；完成或异常时释放。 |
| `VAL_ROLLOUT_ONLY` | `true` | FSDP/FSDP2 使用 `rollout` worker，跳过 PPO actor、优化器、训练调度器和梯度检查点。仍保留 FSDP 模型加载与首次权重同步。 |
| `VAL_SEARCH_CACHE_SIZE` | `4096` | 对固定检索服务进行精确 query 去重和跨 batch LRU 缓存；key 包含服务 URL、top-k、原始 query，结果按原顺序展开。设为 `0` 关闭。 |
| `VAL_OBSERVATION_CACHE_SIZE` | `1024` | 检索文本的截断与分词按批处理，缓存精确 token IDs；重复文本、空 observation 只处理一次。设为 `0` 恢复逐条处理。 |
| `VAL_DISABLE_LOGPROBS` | `true` | vLLM 设置 `logprobs=null`、`prompt_logprobs=null`、`calculate_log_probs=false`，停止请求评测不使用的 token 概率。 |
| `VAL_PRECOMPUTE_RAW_PROMPT_IDS` | `true` | 在控制进程的 CPU 上构造一维 `raw_prompt_ids`，避免每个 TP rank 在 GPU 上逐样本去 padding、转 Python 列表。仅同步 FSDP/vLLM 启用。 |
| `VAL_RESPONSE_ONLY` | `true` | 多轮搜索仅回传 responses 和 timing，省去 prompt、mask、position 等张量的 GPU→CPU 及 Ray 传输。普通无搜索评测仍返回完整数据。 |
| `VAL_FAST_PADDING` | `true` | 用前缀和及 scatter 完成稳定的 padding 重排，保持 token 与 information mask 的对应关系。 |
| `ROLLOUT_ENFORCE_EAGER` | `true` | 保持既有 eager 模式；显存充裕时可设为 `false` 尝试 CUDA Graph。 |
| `VAL_STOP_AT_SEARCH` | `false` | 可选的 GPU 生成优化：生成到 `</search>` 即停止，并保留结束标签。仅支持同步 FSDP/vLLM 搜索评测。`gpu` 配置默认开启。 |
| `VLLM_USE_V1` | `0` | 保持现有 FSDP/vLLM 桥接依赖的 V0 引擎；显式传给 Ray worker。 |
| `RETRIEVER_AUTO_PORT` | 通用入口 `false`，step500/550/600 `true` | 默认本机 URL 返回 404 等不兼容响应时，从后续 100 个端口中选择可绑定的端口，并同步评测 URL。显式的 `RETRIEVER_URL` 仍由调用者指定。 |
| `RETRIEVER_BATCH_SIZE` | `512` | 评测自行启动的检索器每次编码和 FAISS 检索的最大查询数。复用已有服务时沿用该服务的配置。 |

缓存假设一次评测中检索模型、索引与语料不变。评测仍按每个样本的搜索动作计数，缓存命中不会降低
`search_nums` 或改变工具奖励的计数口径。训练的检索缓存默认为关闭，训练仍按原有每次 rollout 的 session 边界释放引擎。

独立 rollout 沿用 worker 已有的推理精度默认值（通常为 BF16），也会尊重显式
`actor.fsdp_config.model_dtype`；旧 actor-rollout 路径默认用 FP32 保存训练权重。
需要比较两条路径的服务器输出时，可用下方开关恢复旧初始化方式。

## 运行与对比

正常运行，无需修改原来的模型脚本：

```bash
bash eval_model/eval_scripts/eval_ago-llama3-8b-to-qwen25-7b-base_step450.sh
```

在相同 GPU、模型、验证集上，对比优化关闭时的耗时。用不同 `MODEL_NAME` 保留两次输出：

```bash
MODEL_NAME=step450_baseline \
VAL_KEEP_ENGINE_ACTIVE=false VAL_ROLLOUT_ONLY=false VAL_SEARCH_CACHE_SIZE=0 \
VAL_OBSERVATION_CACHE_SIZE=0 VAL_DISABLE_LOGPROBS=false VAL_FAST_PADDING=false \
VAL_PRECOMPUTE_RAW_PROMPT_IDS=false VAL_RESPONSE_ONLY=false \
bash eval_model/eval_scripts/eval_ago-llama3-8b-to-qwen25-7b-base_step450.sh

MODEL_NAME=step450_optimized \
bash eval_model/eval_scripts/eval_ago-llama3-8b-to-qwen25-7b-base_step450.sh
```

先检查默认优化的效果，再逐项调整 `VAL_BATCH_SIZE`、`TENSOR_MODEL_PARALLEL_SIZE` 和
`ROLLOUT_ENFORCE_EAGER`。例如在显存允许时把 batch 从 `128` 提到 `256`；TP 必须整除
实际分配的 GPU 数。TP 降低会增加每个副本的显存需求，因此这里保留各模型脚本原来的 TP 和显存配置。
CUDA Graph 有额外显存和启动开销，尤其检索器共用 GPU 时，应单独验证。

## 四卡 A100 / H800 的资源对照

`eval_ago-llama3-8b-to-qwen25-7b-base_step450.sh` 实际评测的是 Qwen2.5-7B Solver。
原脚本默认 TP=4：在四卡机器上是一组推理副本。新增入口用 TP=2 建立两组副本，同时把总 batch
从 128 提高到 256；两种配置的名义 batch/副本都为 128。两组副本是否更快，还取决于单卡显存、
检索器占用、KV cache 和实际生成长度，不能把副本数直接当作加速倍数。

```bash
# 当前软件优化 + 原资源配置：TP=4、batch=128
EVAL_4GPU_PROFILE=baseline bash eval_model/eval_4gpu_throughput.sh

# 当前软件优化 + 吞吐候选配置：TP=2、batch=256
bash eval_model/eval_4gpu_throughput.sh

# GPU 生成候选配置：TP=2、batch=256、CUDA Graph、搜索提前停止
EVAL_4GPU_PROFILE=gpu bash eval_model/eval_4gpu_throughput.sh

# 先查看命令；不会启动模型或检索服务
DRY_RUN=true bash eval_model/eval_4gpu_throughput.sh
```

入口默认使用上述 step450 模型脚本；也可显式传入其他 `eval_scripts/*.sh` 及验证集：

```bash
bash eval_model/eval_4gpu_throughput.sh eval_model/eval_scripts/eval_ago-llama3-8b-to-qwen25-7b-base_step450.sh /path/to/test.parquet
```

同一实验的 **step500** 有独立入口，直接使用四卡、TP=2、batch=256、CUDA Graph 和搜索提前停止：

```bash
bash eval_model/eval_scripts/eval_ago-llama3-8b-to-qwen25-7b-base_step500.sh
# 只查看模型路径和配置，不启动评测
DRY_RUN=true bash eval_model/eval_scripts/eval_ago-llama3-8b-to-qwen25-7b-base_step500.sh
```

该入口读取 `global_step_500/solver_actor_merged_hf`，默认输出名称为
`ago-llama3-8b-to-qwen25-7b-base_step500_gpu`。可追加验证集路径，也可通过环境变量覆盖 batch、TP
和生成开关；显存较紧时可先设 `VAL_BATCH_SIZE=128`。

step550 和 step600 入口默认 4 卡、TP=1、评测 batch=512、vLLM 显存比例 0.70，开启 CUDA Graph，
关闭搜索提前停止。两个入口均支持 `DRY_RUN=true` 查看配置。

检索服务会先执行真实的 `/retrieve` 请求并校验 JSON 格式，验证成功才会复用已有服务。
step500 遇到端口上其他服务返回 404 等响应时，会输出 `Switching retriever port ...`，随后启动
自己的检索器；不会终止占用旧端口的进程。显式 URL 配置错误则立即报错，避免无效等待 600 秒。
新启动的检索器若提前退出，会立即报告退出码和日志；诊断日志保存到最终结果目录的
`test_logs/retriever.log`。本机检索请求会绕过 HTTP 代理，运行时 `NO_PROXY` 也会传给 Ray worker。

默认可见 GPU 是 `0,1,2,3`，可通过 `CUDA_VISIBLE_DEVICES` 指定另外四张卡。原有
`TENSOR_MODEL_PARALLEL_SIZE`、`VAL_BATCH_SIZE` 覆盖仍有效。输出名称包含 profile、TP、batch、
时间与进程号，便于保存两组结果。比较 TSV 中的吞吐量、EM、搜索次数和无效 information 比例。
更换 TP 和 batch 可能造成数值舍入与调度差异；本地 token 处理回归不能证明 GPU 生成逐 token 相同。

若 A100 显存较紧，先用 `VAL_BATCH_SIZE=128` 测试 TP=2。所有配置沿用原脚本的显存比例；
`baseline` / `throughput` 保持 eager，`gpu` 开启 CUDA Graph。三者均默认使用 XFORMERS / V0。
CUDA Graph 需要额外显存并增加初始化时间，检索器仍可能与生成共用 GPU。可通过
`ROLLOUT_ENFORCE_EAGER=true` 单独关闭 Graph，保留其他选项；批量减小不能保证解决 Graph 显存不足。

## GPU 生成优化的依据与对照

原默认 `enforce_eager=true` 禁用了 CUDA Graph；现在可显式开启，以减少逐 token 的 kernel
启动开销。收益通常更值得在后续搜索轮次和 batch 尾部观察：活跃序列减少时，固定开销占比会变大。
不能把 Graph 的收益视为所有 GEMM 都等比例变快，也不能据此给 A100 / H800 预设加速倍数。

原多轮逻辑先生成到 EOS / 每轮上限，再在 CPU 上截断到第一个 `</search>`。
`VAL_STOP_AT_SEARCH=true` 把这个截断点提前到引擎内，省掉原本会丢弃的尾部生成。若模型本来就在
搜索标签之后马上输出 EOS，收益会很小，新增的增量 detokenize 也可能抵消收益，因此保留单独开关。
该选项会启用 vLLM 的 `detokenize`、保留 stop 字符串，并让引擎使用 solver 的 tokenizer 路径；
worker 初始化会检查实际 SamplingParams，若所安装的 verl 忽略配置则明确报错。

这里只在 `</search>` 停止。旧处理即使先出现 `</answer>`，仍会优先截取后面的搜索结束标签；
同时在 answer 停止会改变这种异常输出的历史判定。搜索提前停止保留原来的文本截断规则和长度上限，
但内核、TP 和调度变化仍不能保证真实 GPU 输出逐 token 一致。

用同一模型、同一验证集、同一组空闲 GPU 逐项对比，避免把多个参数的收益混在一起：

```bash
# 对照：TP4 / batch128 / eager / 无搜索提前停止
EVAL_4GPU_PROFILE=baseline bash eval_model/eval_4gpu_throughput.sh
# 仅开启 CUDA Graph
EVAL_4GPU_PROFILE=baseline ROLLOUT_ENFORCE_EAGER=false bash eval_model/eval_4gpu_throughput.sh
# 仅开启搜索提前停止
EVAL_4GPU_PROFILE=baseline VAL_STOP_AT_SEARCH=true bash eval_model/eval_4gpu_throughput.sh
# 完整候选配置
EVAL_4GPU_PROFILE=gpu bash eval_model/eval_4gpu_throughput.sh
```

比较 `val_samples_per_s`、`val_wall_timing_s`、初始化时间以及 EM / 搜索次数。
同配置重复运行时也需留意文件系统缓存、检索缓存和其他作业占用；单次运行差异不是稳定收益的证据。
已有的常驻引擎方案保留了上游开启的 prefix caching，无需把它重复计为本轮新增优化。

参考：[vLLM 0.10.2 的 eager / CUDA Graph 选项](https://docs.vllm.ai/en/v0.10.2/api/vllm/config/)、
[V0 模型执行器的 Graph 限制](https://docs.vllm.ai/en/v0.10.2/api/vllm/worker/model_runner.html)。

## 性能指标

终端逐 batch 输出 generation/scoring 时间，最终日志和单模型 TSV 包含：

- `val_worker_init_timing_s`：worker 创建与模型初始化时间，不含检索服务启动、Ray 主进程启动及验证数据集构建。
- `val_wall_timing_s`：完整验证时间，包含数据读取、生成、评分和引擎 session 的建立与释放，不含 worker 初始化。
- `val_gen_total_timing_s` 记录所有 batch 的生成总时间，含多轮处理和检索等待。训练中验证和独立评测都按这个口径写入日志。
- 历史指标 `val_gen_timing_s` 在训练中记录最后一个 batch 的生成时间，在独立评测中记录所有 batch 的生成总时间。独立评测的 TSV 继续使用这个字段。
- `val_score_timing_s`：评分与评分函数内日志写入的总时间。
- `val_search_timing_s`：检索 HTTP 请求与响应解析的累计等待时间，是生成时间的一部分，不能重复相加。
- `val_samples_per_s`、`val_num_samples`、`val_num_batches`：完整验证的吞吐量与实际评测规模。
- `val_search_cache_hits`、`val_search_cache_misses`：重复 query 的复用数和需要请求服务的唯一 query 数。
- `val_weight_sync_count`、`val_weight_sync_skipped`、`val_engine_session_reuse`：支持的 worker 上累计的权重同步与引擎复用计数。
- `val_rollout_rpc_s`：生成 RPC 的客户端等待时间，包含 prompt 准备、权重同步/引擎操作、GPU 推理与传输，并非纯 GPU kernel 时间。
- `val_worker_generate_s`、`val_worker_generate_calls`：从 worker 返回的 `generate_sequences` 计时累计所有搜索轮次、所有 batch。上游先对所有 rank 的墙钟耗时取平均，包含引擎调度、prefill、decode 及 worker 内的张量组装，不含外围检索和权重同步；并非 CUDA kernel 计时，副本耗时不均时也低于最慢副本时间。与 RPC 耗时重叠，不能相加。调用数应与 `val_rollout_calls` 对照，确认计时覆盖完整。
- `val_decoded_response_chars`、`val_search_tail_chars`、`val_search_tail_responses`：原始解码字符数、搜索结束标签后被丢弃的字符数、存在这种尾部的响应次数，排除分发补齐请求。用于在关闭提前停止时判断是否存在浪费；字符比例不等于 token 比例或可节省的时间。
- `val_prompt_prepare_s`：CPU prompt 准备时间，是 `val_rollout_rpc_s` 的子项。
- `val_response_postprocess_s`、`val_observation_s`、`val_state_update_s`：响应处理、检索文本处理、上下文张量更新的累计 CPU 时间。
- `val_environment_s`：动作解析与工具执行时间，包含 `val_search_timing_s`，不能重复相加。
- `val_rollout_calls`、`val_rollout_active_requests`、`val_rollout_padding_requests`：多轮累计生成调用数、真实请求数、为分布式分发补齐的请求数；一个问题可以贡献多轮请求。
- `val_gpu_count`、`val_tensor_parallel_size`、`val_rollout_replicas`、`val_batch_size`：实际资源与 batch 配置。
- `val_enforce_eager`、`val_stop_at_search`：本次配置的 eager 与搜索提前停止开关，`1` 为启用。

优化不减少题目、最大搜索轮数或生成长度。实际 GPU 速度、显存占用及分数一致性需要在服务器上确认。

## 本地回归检查

```bash
python3 -m pytest -q tests/test_generation_session.py tests/test_eval_model_performance.py \
    tests/test_eval_model_preprocessing.py tests/test_rollout_lifecycle.py tests/test_solver_launchers.py
```

这些检查运行真实的 Python 生成循环、评测指标汇总和启动脚本，但使用模拟 worker、检索响应与 CPU 张量，
不代表真实 GPU/Ray/vLLM 已完成测试。

## 深度分析与本地微基准（2026-10-31）

本地使用 PyTorch 2.8、4 个 CPU 线程、真实 Qwen2.5-7B tokenizer，对合成检索文本进行 5 次重复，
下表给出各次测量的中位数，反映指定输入下的 CPU 预处理耗时。

| 工作负载 | 原实现 | 优化后（缓存未命中） | 局部加速 |
| --- | --- | --- | --- |
| 128 条互不重复的长检索结果 | 1848.55 ms | 661.21 ms | 2.80× |
| 32 条不同检索结果 + 96 个空 observation | 481.17 ms | 178.01 ms | 2.70× |
| 16 条结果各重复 4 次 + 64 个空 observation | 937.29 ms | 89.45 ms | 10.48× |

所有上述输出 token 与原实现一致。全命中时只需恢复 padding 和重复行，微基准耗时约
0.11–0.34 ms；真实命中率未知，不能把全命中数字用于预测整体加速。padding 重排在测试形状下
为原实现的约 1.70–2.15 倍速度。

batch=128、prompt 宽度=4096、response 宽度=1024、int64 的示例中，完整 rollout 输出的五项
张量共约 20 MiB，只回传 responses 为 1 MiB，减少 95% 张量元素字节。
这没有计入元数据和通信协议，也没有测量实际 PCIe 或 Ray 网络吞吐。

复现 CPU 测量（tokenizer 路径必须已存在，不下载模型权重）：

```bash
python3 tests/benchmark_eval_model_cpu.py --tokenizer /path/to/Qwen2.5-7B \
    --output /tmp/eval_model_cpu_benchmark.json
```

进一步的 GPU 优化存在两个需要单独验证的方向：

- 历史服务器日志中，`XFORMERS` 让 vLLM 回退到 V0；但 FSDP/vLLM 桥接使用引擎内部接口，直接
  改成 V1 并不能仅凭本地 CPU 测试证明兼容。当前保留该选择，避免一次更换 TP、引擎和注意力实现。
- 纯 rollout 仍保留 FSDP 权重副本；完全由 vLLM 直接载入 checkpoint 可以进一步降低初始化与
  权重同步开销，但需要另一个加载/分发后端，以及模型、tokenizer、权重和输出的一致性验证。

普通入口仍默认关闭标签提前停止；`gpu` 配置只在 `</search>` 提前停止，具体边界见上文。

实现参考：[verl v0.5.0 同步 rollout](https://github.com/volcengine/verl/blob/v0.5.0/verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py)、
[vLLM 0.10.2 SamplingParams](https://docs.vllm.ai/en/v0.10.2/api/vllm/sampling_params.html)。
仓库锁定 vLLM 0.10.2，但没有锁定 verl 版本，本机未安装 verl；服务器实际版本及端到端收益仍需实测。
