# AGS 当前训练流程说明

本文档记录当前 `/Users/qwen/AGS` 中 reward dynamic sampling 训练流程。重点说明 proposer、solver、reuse、problem pool、padding、更新样本和诊断指标的实际语义，方便后续排查 3B 训练退化问题。

对应核心代码主要在：

- `trainer/ago_ray_trainer.py`
- `config/ago_trainer.yaml`
- `scripts/3B.sh`

## 1. 当前关键配置

当前默认配置和脚本覆盖后，关键行为如下。

### 问题路径选择

`config/ago_trainer.yaml`:

```yaml
proposer_multihop:
  question_paths_per_answer: 1
  question_path_random_top_n: 4
```

含义：

1. 对每个 target answer，会先构造并排序若干 certified multihop paths。
2. 当前每个 answer 只生成 1 条 question prompt。
3. 这 1 条 path 不是固定取排序第一条，而是在排序前 4 条 path 中随机选 1 条。

### proposer 更新算法

```yaml
proposer_algorithm:
  adv_estimator: reinforce_plus_plus_baseline
  use_kl_in_reward: false
```

proposer 使用 `reinforce_plus_plus_baseline`。KL 不进 reward，但 actor 侧仍可有 KL loss，取决于 actor 配置。

### solver 更新算法

```yaml
solver_algorithm:
  adv_estimator: grpo
  use_kl_in_reward: false
```

solver 使用 GRPO。当前 solver 更新只使用 mixed groups。

### APO / reward dynamic sampling

脚本 `scripts/3B.sh` 会打开：

```bash
apo_compat.enable=true
apo_compat.dynamic_sampling.enable=true
apo_compat.reward_dynamic_sampling.enable=true
```

当前默认：

```bash
APO_REWARD_DYNAMIC_MAX_BATCHES=8
APO_REWARD_DYNAMIC_MAX_MIXED_GROUP_BATCHES=1
APO_REWARD_DYNAMIC_MIN_MIXED_GROUPS=0
APO_REWARD_DYNAMIC_PAD_TO_MULTIPLE=true
```

实际语义：

1. `max_mixed_group_batches=1`，所以当前外层 mixed group 采集循环默认只跑 1 轮。
2. `min_mixed_groups=0`，所以没有正数最低 mixed group 门槛；但是如果 mixed group 实际为 0，solver update 仍会被跳过。
3. `max_num_gen_batches=8` 当前在 reward dynamic 分支中主要作为指标记录，不会继续生成直到 valid question 达到 128。
4. 当前流程是一轮 proposer 生成后，solver candidate 不足 `train_batch_size` 时用 problem pool reuse 补足。

### extraction failure

```yaml
apo_compat:
  extraction_failure:
    strategy: reuse
    fallback_to_dummy: false
    reuse_success_rate_threshold: 0.5
    pool_min_success_rate: 0.4
    pool_clear_interval: 50
    keep_ratio: 0.5
    format_penalty: -0.5
```

含义：

1. 不使用 dummy。
2. reuse 从 problem pool 中采样。
3. 优先采样历史 success rate <= 0.5 的问题；如果没有候选，则从整个 pool 采样。
4. 只有历史 success rate >= 0.4 且 < 1.0 的问题进入 problem pool。
5. 每 50 step 会清理 problem pool，`keep_ratio=0.5` 表示保留一半。
6. invalid question 对 proposer 给 format penalty，默认是 -0.5。

## 2. 一次训练 step 的总体流程

下面按实际代码顺序说明。

### 第 1 步：生成 target answer batch

入口在 reward dynamic 分支中调用：

```python
build_generation_round(allow_fallback=False)
```

首先从 QA buffer / train data 中拿一批 target answers，构造 proposer answer batch。

假设 `train_batch_size=128`，则通常目标是围绕 128 个 answer 构造 question。

### 第 2 步：为 answer 构造 certified multihop path

对每个 answer：

1. 检索 seed documents。
2. 过滤 retrieval 不支持的 answer。
3. 构造 certified multihop context。
4. 从候选 paths 中取排序前 4 条，随机选 1 条。
5. 用这条 path 生成 proposer question prompt。

示例：

```text
原始 target answers: 128
retrieval 支撑后剩余: 110
成功构造 certified path: 100
最终 proposer question prompts: 100
```

### 第 3 步：proposer 生成问题

proposer 对每条 question prompt 生成 response。每个 prompt 期望提取出一个 question。

如果 proposer 生成格式错误、问题过短、问题泄漏答案、没有 supporting materials 等，则判为 invalid。

当前 question validation 包括：

1. 长度检查。
2. `<question>` 提取检查。
3. supporting materials 非空检查。
4. answer surface leakage 检查。
5. certified materials 相关的轻量校验。

当前并没有做强 NLI entailment 判断。

### 第 4 步：question validation 后构造 solver candidate

当前 reward dynamic 路径调用：

```python
build_generation_round(allow_fallback=False)
```

因此：

1. valid generated question 会进入 solver candidate。
2. invalid question 不会在 `construct_qa_pairs_apo()` 内部触发 group-level fallback reuse。
3. invalid question 保留在 proposer batch 中，并在最后一个有效 response token 上得到 format penalty。

示例：

```text
proposer question responses: 100
valid generated questions: 82
invalid questions: 18
```

此时：

```text
solver candidate generated groups = 82
proposer batch rows = 100
```

### 第 5 步：按 train_batch_size 补 reuse

在 solver rollout 前，会执行：

```python
add_solver_reuse_to_target(batch_solver_batch, target_valid_questions)
```

其中：

```python
target_valid_questions = train_batch_size
```

如果 `train_batch_size=128`，且当前 valid generated question 是 82，则需要从 problem pool 补：

```text
reuse_requested = 128 - 82 = 46
```

如果 problem pool 足够：

```text
generated solver groups = 82
reuse solver groups = 46
solver candidate groups = 128
```

如果 problem pool 不足，例如只补到 30 条：

```text
generated solver groups = 82
reuse solver groups = 30
solver candidate groups = 112
batch_reuse_dropped_groups = 16
```

注意：

1. reuse 只补 solver candidate。
2. reuse 的 `proposer_idx=-1`，不会回传 proposer。
3. reuse 不会进入 proposer 更新。
4. 当前不使用 dummy。

### 第 6 步：solver rollout

solver 对所有 solver candidate 做 rollout。

如果 `solver_actor_rollout_ref.rollout.n=5`，则每个 question group 生成 5 条 solver trajectories。

示例：

```text
solver candidate groups = 128
rollout.n = 5
solver rollout trajectories = 128 * 5 = 640
```

其中：

```text
generated trajectories = 82 * 5 = 410
reuse trajectories = 46 * 5 = 230
```

### 第 7 步：计算 solver reward，并回传 proposer reward

solver rollout 后调用 reward function，得到 correctness、tool cost、invalid information 等 reward components。

对 generated question，根据其 5 条 solver trajectories 的 correctness 计算 success rate：

```text
success_rate = correct_count / rollout.n
```

proposer reward 当前默认是 `1-acc-search`：

```text
如果 0 < success_rate < 1:
    proposer_reward = (1 - success_rate) * (1 + search_bonus_beta * search_need)
否则:
    proposer_reward = 0
```

其中 `search_bonus_beta=0.1`。

可选 `drzero` / `dr-zero` reward 使用 Dr. Zero 风格 difficulty 项，但仍沿用当前 invalid question 的 format penalty：

```text
k = correct_count
n = 实际 solver feedback 数，正常等于 rollout.n
如果 0 < k < n:
    proposer_reward = (n - k) / (n - 1)
否则:
    proposer_reward = 0
```

含义：

1. mixed group 会给 proposer 正奖励。
2. all-correct / all-wrong group 默认给 proposer 0 奖励并被过滤；`drzero` / `dr-zero` 和 `intermediate_difficulty` 会保留这两类 proposer 行，让 0 reward 进入 proposer update。
4. invalid question 保留 format penalty。
5. reuse 没有 proposer_idx，不给 proposer 回传 reward。

### 第 8 步：generated question 的 dynamic filtering

函数：

```python
_apply_reward_dynamic_sampling_filter(batch_proposer_batch, current_solver_batch)
```

只处理 generated rows，即 `proposer_idx >= 0` 的 solver trajectories。

按每个 generated question group 的 solver 结果分类：

```text
mixed:      有答对，也有答错
all_correct: 全答对
all_wrong:   全答错
invalid:     proposer 没生成 valid question
no_solver_valid: 有 valid question text，但没有 solver feedback
```

更新规则：

```text
generated mixed:
  proposer 更新: 是
  solver 更新: 是
  problem pool: 是

generated all_correct:
  proposer 更新: 仅 drzero / dr-zero / intermediate_difficulty 下是，reward=0
  solver 更新: 否
  problem pool: 否

generated all_wrong:
  proposer 更新: 仅 drzero / dr-zero / intermediate_difficulty 下是，reward=0
  solver 更新: 否
  problem pool: 否

generated invalid:
  proposer 更新: 是，format penalty
  solver 更新: 否
  problem pool: 否

generated no_solver_valid:
  proposer 更新: 否
  solver 更新: 否
  problem pool: 否
```

正常情况下 `no_solver_valid` 应该为 0。如果它大于 0，说明存在 valid generated question 但没有 solver feedback，通常需要检查 index、concat、solver candidate 构造或过滤逻辑。

### 第 9 步：reuse question 的 dynamic filtering

函数：

```python
_filter_reuse_solver_batch(current_solver_batch)
```

只处理 `question_source == "reused"` 的 solver trajectories。

规则：

```text
reuse mixed:
  solver 更新: 是
  problem pool: 保留

reuse all_correct:
  solver 更新: 否
  problem pool: 删除

reuse all_wrong:
  solver 更新: 否
  problem pool: 删除
```

reuse 不参与 proposer 更新。

这样做的目的：

1. problem pool 只保留对当前 solver 仍有区分度的问题。
2. 已经变成全对的问题太简单，剔除。
3. 已经变成全错的问题可能太难、答案不稳定或不适合当前 solver，剔除。

### 第 10 步：构造最终 proposer update batch

默认最终 proposer update batch 来自：

```text
generated mixed
generated invalid
```

`drzero` / `dr-zero` / `intermediate_difficulty` 下额外包括：

```text
generated all_correct
generated all_wrong
```

始终不包括：

```text
generated no_solver_valid
reuse
zero-loss padding
```

`1-acc` / `1-acc-search` / `format_only` 还会额外过滤 `generated all_correct` 和 `generated all_wrong`。

示例：

```text
generated valid groups: 82
  mixed: 26
  all_correct: 44
  all_wrong: 12
invalid proposer rows: 18

默认 proposer update rows = 26 + 18 = 44
drzero/intermediate proposer update rows = 26 + 44 + 12 + 18 = 100
```

proposer 使用 `reinforce_plus_plus_baseline` 更新。

### 第 11 步：构造最终 solver update batch

最终 solver update batch 来自：

```text
generated mixed
reuse mixed
```

不包括：

```text
generated all_correct
generated all_wrong
generated invalid
generated no_solver_valid
reuse all_correct
reuse all_wrong
zero-loss padding
```

示例：

```text
generated mixed groups: 26
reuse mixed groups: 15

solver update groups = 26 + 15 = 41
solver update real trajectories = 41 * rollout.n = 41 * 5 = 205
```

如果 `solver_update_groups == 0`，则直接 skip solver update。

即使 `min_mixed_groups=0`，0 mixed group 也不会训练 solver。

### 第 12 步：problem pool 更新

generated mixed 会进入 problem pool。

函数：

```python
_record_problem_pool_entries()
```

条件：

```text
0.0 < success_rate < 1.0
```

示例：

```text
generated mixed groups = 26
problem_pool 插入 = 26
```

不会进入 problem pool 的样本：

```text
generated all_correct
generated all_wrong
generated invalid
generated no_solver_valid
reuse
zero-loss padding
```

QA buffer generated writeback 也只接收这些 generated mixed records，然后 QA buffer 自己再按 `success_rate_min=0.2` 和 `success_rate_max=0.8` 等规则过滤、去重。

### 第 13 步：proposer zero-loss padding

proposer update 前会执行：

```python
_pad_rows_zero_loss_to_divisor(proposer_batch, proposer_world_size)
```

它的目的只是让 proposer batch rows 能被 proposer actor worker 数整除。

示例：

```text
proposer update rows = 44
proposer world size = 8
padding 后 rows = 48
```

如果：

```text
proposer update rows = 90
proposer world size = 8
```

则：

```text
padding 后 rows = 96
zero-loss padding rows = 6
```

padding row 处理：

1. 复制真实 row 作为模板。
2. `rewards` 清零。
3. `token_level_scores` 清零，如果存在。
4. `token_level_rewards` 清零，如果存在。
5. `advantages` 清零，如果存在。
6. `returns` 清零，如果存在。
7. `response_mask` 清零，如果存在。
8. `loss_mask` 清零，如果存在。
9. `uid` 改成 `zero_loss_padding:*`，防止污染 reinforce++ baseline 分组。
10. `reward_dynamic_group_type` 标成 `zero_loss_padding`。

注意：

1. proposer 更新不使用 `loss_mask`，使用 `response_mask`。
2. 如果 proposer batch 原本没有 `loss_mask`，不会新增 `loss_mask`，否则 `DataProto.concat` 会因为 key 不一致报错。
3. padding 不改变真实样本的 reward / advantage。

### 第 14 步：solver zero-loss padding

solver update 前会执行：

```python
_pad_solver_groups_zero_loss_to_multiple(current_solver_batch, solver_group_multiple)
```

其中：

```text
solver_group_multiple = solver_world_size / gcd(solver_world_size, rollout.n)
```

如果 8 卡、`rollout.n=5`：

```text
solver_group_multiple = 8 / gcd(8, 5) = 8
```

示例：

```text
solver update groups = 41
需要 pad 到 48 groups
pad groups = 7
pad trajectories = 7 * 5 = 35
```

padding row 同样 zero-loss，不参与有效训练。

### 第 15 步：actor update

proposer：

1. 使用 proposer update batch。
2. 算法是 `reinforce_plus_plus_baseline`。
3. padding row 的 `uid` 独立，`response_mask=0`，reward=0，不参与有效 loss / baseline。

solver：

1. 使用 `generated mixed + reuse mixed`。
2. 算法是 GRPO。
3. 如果 solver 开启 state masking，会通过 `loss_mask` 只训练指定 token 区间。
4. padding row zero-loss，不参与有效 loss。

## 3. 用具体数字串一次完整流程

假设：

```text
train_batch_size = 128
rollout.n = 5
solver_world_size = 8
proposer_world_size = 8
```

一轮生成：

```text
target answers = 128
retrieval/certified path 后可用 prompts = 100
proposer 生成 question responses = 100
valid generated questions = 82
invalid questions = 18
```

按 train batch size 补 reuse：

```text
需要 reuse = 128 - 82 = 46
problem pool 成功补 reuse = 46
solver candidate groups = 82 + 46 = 128
solver rollout trajectories = 128 * 5 = 640
```

solver rollout 后：

```text
generated 82 groups:
  mixed = 26
  all_correct = 44
  all_wrong = 12

reuse 46 groups:
  mixed = 15
  all_correct = 20
  all_wrong = 11
```

proposer 更新：

```text
generated mixed: 26
generated invalid: 18

默认 proposer update real rows = 26 + 18 = 44
drzero/intermediate 额外包括 all_correct: 44 和 all_wrong: 12
drzero/intermediate proposer update real rows = 26 + 44 + 12 + 18 = 100
```

solver 更新：

```text
generated mixed groups = 26
reuse mixed groups = 15

solver update real groups = 41
solver update real trajectories = 41 * 5 = 205
```

problem pool：

```text
新增 generated mixed = 26
删除 reuse all_correct + reuse all_wrong = 20 + 11 = 31
reuse mixed = 15 保留
```

solver padding：

```text
solver_group_multiple = 8
41 groups pad 到 48 groups
zero-loss pad groups = 7
zero-loss pad trajectories = 35
```

最终 solver actor 看到：

```text
real trajectories = 205
zero-loss padding trajectories = 35
batch trajectories = 240
```

真实有效 solver 学习只来自 205 条 trajectories。

## 4. 当前关键诊断指标

### question generation / validation

```text
generated_question_nums
valid_question_candidate_nums
selected_valid_question_nums
invalid_question/*
question_length_mean
question_word_count_mean
retrieval_supported_answer_nums
filtered_retrieval_unsupported_answer_nums
no_certified_multihop_path_nums
```

重点判断：

1. `generated_question_nums` 低，说明 valid generated question 少。
2. `invalid_question/*` 高，说明 proposer 输出格式或问题合法性差。
3. `filtered_retrieval_unsupported_answer_nums` 高，说明 answer 本身或检索支撑不足。

### solver candidate 构成

```text
reward_dynamic_sampling/solver_candidate_groups
reward_dynamic_sampling/generated_solver_groups
reward_dynamic_sampling/reuse_candidate_groups
reward_dynamic_sampling/candidate_fill_rate
reward_dynamic_sampling/candidate_generated_group_rate
reward_dynamic_sampling/candidate_reuse_group_rate
```

重点判断：

1. `candidate_fill_rate < 1`：说明 generated + reuse 仍没补满 train batch size。
2. `candidate_reuse_group_rate` 高：说明训练 heavily depends on problem pool。
3. `candidate_generated_group_rate` 低：说明 proposer 当前有效问题产量不足。

### batch-level reuse 补齐情况

```text
reward_dynamic_sampling/batch_reuse_target_groups
reward_dynamic_sampling/batch_reuse_candidate_groups_before
reward_dynamic_sampling/batch_reuse_requested_groups
reward_dynamic_sampling/batch_reuse_added_groups
reward_dynamic_sampling/batch_reuse_dropped_groups
reward_dynamic_sampling/batch_reuse_candidate_groups_after
reward_dynamic_sampling/batch_reuse_pool_size_before
reward_dynamic_sampling/batch_reuse_pool_size_after
```

重点判断：

1. `batch_reuse_requested_groups` 高：generated valid questions 不足。
2. `batch_reuse_dropped_groups` 高：problem pool 不够用。
3. `batch_reuse_pool_size_before` 长期很低：problem pool 没有积累起来。

### generated group 分类

```text
reward_dynamic_sampling/original_valid_groups
reward_dynamic_sampling/mixed_groups
reward_dynamic_sampling/all_correct_groups
reward_dynamic_sampling/all_wrong_groups
reward_dynamic_sampling/filtering_ratio
reward_dynamic_sampling/proposer_keep_ratio
reward_dynamic_sampling/no_solver_valid_rows
reward_dynamic_sampling/no_solver_valid_detected
```

重点判断：

1. `mixed_groups` 低：solver 有效 RL 样本少。
2. `all_correct_groups` 高：问题太简单。
3. `all_wrong_groups` 高：问题太难、答案不稳定，或 solver 当前能力不足。
4. `no_solver_valid_detected=1`：说明 valid question 没有 solver feedback，应优先排查代码路径。

### reuse group 分类和 pool 清理

```text
reward_dynamic_sampling/reuse_groups
reward_dynamic_sampling/reuse_mixed_groups
reward_dynamic_sampling/reuse_all_correct_groups
reward_dynamic_sampling/reuse_all_wrong_groups
reward_dynamic_sampling/reuse_removed_groups
reward_dynamic_sampling/reuse_removed_all_correct_groups
reward_dynamic_sampling/reuse_removed_all_wrong_groups
reward_dynamic_sampling/reuse_pool_size_before
reward_dynamic_sampling/reuse_pool_size_after
```

重点判断：

1. `reuse_mixed_groups` 高：problem pool 对 solver 仍有效。
2. `reuse_all_correct_groups` 高：pool 里很多问题已经太简单。
3. `reuse_all_wrong_groups` 高：pool 里很多问题对当前 solver 仍太难或质量有问题。
4. `reuse_removed_groups` 高：pool 正在快速清理。

### solver update 构成

```text
reward_dynamic_sampling/solver_update_groups_collected
reward_dynamic_sampling/solver_update_generated_mixed_groups
reward_dynamic_sampling/solver_update_reuse_mixed_groups
reward_dynamic_sampling/solver_update_generated_mixed_group_rate
reward_dynamic_sampling/solver_update_reuse_mixed_group_rate
```

重点判断：

1. `solver_update_groups_collected=0`：solver update 会 skip。
2. `solver_update_reuse_mixed_group_rate` 高：solver 主要靠历史 problem pool 学。
3. `solver_update_generated_mixed_group_rate` 低：当前 proposer 新生成的有区分度问题不足。

### proposer update 构成

```text
update_composition/rows
update_composition/mixed_rows
update_composition/all_correct_rows
update_composition/invalid_rows
update_composition/no_solver_valid_rows
update_composition/zero_loss_padding_rows
update_composition/reward_positive_rate
update_composition/reward_zero_rate
update_composition/reward_negative_rate
```

重点判断：

1. `invalid_rows` 高：proposer 主要被 format penalty 推动。
2. `all_correct_rows` 高：proposer 生成问题偏简单。
3. `mixed_rows` 低：proposer 缺少正向 difficulty signal。
4. `no_solver_valid_rows` 大于 0：代码路径异常。

### padding health

```text
reward_dynamic_sampling/proposer_padding/zero_loss_rows
reward_dynamic_sampling/proposer_padding/zero_loss_response_mask_tokens
reward_dynamic_sampling/proposer_padding/zero_loss_loss_mask_tokens
reward_dynamic_sampling/proposer_padding/zero_loss_reward_abs_sum
reward_dynamic_sampling/proposer_padding/zero_loss_has_nonzero_mask_or_reward

reward_dynamic_sampling/solver_padding/zero_loss_rows
reward_dynamic_sampling/solver_padding/zero_loss_response_mask_tokens
reward_dynamic_sampling/solver_padding/zero_loss_loss_mask_tokens
reward_dynamic_sampling/solver_padding/zero_loss_reward_abs_sum
reward_dynamic_sampling/solver_padding/zero_loss_has_nonzero_mask_or_reward
```

重点判断：

1. `zero_loss_has_nonzero_mask_or_reward` 应为 0。
2. 如果为 1，说明 padding 样本可能参与了 loss 或 reward，需要立刻排查。

### solver 行为指标

```text
training_acc
search_nums
behavior/search_rate
behavior/acc_with_search
behavior/acc_without_search
behavior/correct_search_mean
behavior/wrong_no_search_rate
behavior/wrong_no_search_among_wrong
behavior/invalid_information_rate
reward_components/*
```

重点判断：

1. `search_rate` 很高不一定是问题，多跳问题本身可能需要搜索。
2. 更关键是 `acc_with_search`、`wrong_no_search_rate`、`invalid_information_rate`。
3. 如果 solver 仍掉点，看它是搜索后仍错，还是不搜索导致错，还是 invalid information 变多。

## 5. 如果训练继续变差，优先看哪些指标

建议按下面顺序排查。

### 第 1 组：proposer 是否生成了足够有效问题

看：

```text
generated_question_nums
invalid_question/*
reward_dynamic_sampling/generated_solver_groups
reward_dynamic_sampling/candidate_generated_group_rate
```

判断：

1. generated_solver_groups 低：当前 proposer 有效问题产量不足。
2. invalid_question 高：proposer 格式或问题合法性差。
3. generated_solver_groups 高但 mixed_groups 低：问题虽然合法，但对 solver 没区分度。

### 第 2 组：solver 是否主要靠 reuse 在训练

看：

```text
reward_dynamic_sampling/candidate_reuse_group_rate
reward_dynamic_sampling/solver_update_reuse_mixed_group_rate
reward_dynamic_sampling/batch_reuse_requested_groups
```

判断：

1. reuse 占 candidate 高，但 update 中 reuse mixed 低：pool 质量差或过期。
2. reuse 占 update 高：当前训练主要依赖历史问题，不是当前 proposer 的新问题。

### 第 3 组：mixed group 是否足够

看：

```text
reward_dynamic_sampling/mixed_groups
reward_dynamic_sampling/reuse_mixed_groups
reward_dynamic_sampling/solver_update_groups_collected
reward_dynamic_sampling/filtering_ratio
```

判断：

1. mixed 很低：solver 真正 RL 更新很少。
2. all_correct 高：问题太简单。
3. all_wrong 高：问题太难或问题质量差。

### 第 4 组：proposer 更新信号是否异常

看：

```text
update_composition/mixed_rows
update_composition/all_correct_rows
update_composition/invalid_rows
update_composition/reward_positive_rate
update_composition/reward_zero_rate
update_composition/reward_negative_rate
```

判断：

1. all_correct_rows 高且 mixed_rows 低：proposer 主要收到 0 reward，难以学到生成更有区分度问题。
2. invalid_rows 高：proposer 被 format penalty 主导。
3. mixed_rows 高：proposer 有有效正反馈。

### 第 5 组：padding 是否泄漏

看：

```text
reward_dynamic_sampling/proposer_padding/zero_loss_has_nonzero_mask_or_reward
reward_dynamic_sampling/solver_padding/zero_loss_has_nonzero_mask_or_reward
```

判断：

1. 正常必须为 0。
2. 如果为 1，说明 padding 可能进入 loss，需要立即停训排查。

### 第 6 组：solver 自身行为是否退化

看：

```text
training_acc
search_nums
behavior/acc_with_search
behavior/acc_without_search
behavior/wrong_no_search_rate
behavior/invalid_information_rate
actor/kl_loss
actor/ppo_kl
```

判断：

1. KL 暴涨：solver policy drift 太大。
2. invalid information 变多：搜索内容或 `<information>` 格式在污染训练。
3. acc_with_search 也低：搜索后仍解决不了，可能是问题质量或 solver 能力问题。

## 6. 当前流程与旧流程的关键差异

当前流程相对之前讨论中的旧流程，主要差异是：

1. 不再让 invalid question 在 question construction 阶段按 group fallback reuse。
2. 改为 solver rollout 前按 `train_batch_size` 统一补 reuse。
3. 不使用 dummy。
4. valid generated question 全部送 solver，不再只选部分路径。
5. `question_paths_per_answer=1`，并在 top 4 path 中随机选 1 条。
6. generated no_solver_valid 不参与 proposer 更新。
7. all-correct generated question 进入 proposer 更新，reward 为 0。
8. all-wrong generated question 仍过滤掉，不给 proposer / solver 更新。
9. reuse 只参与 solver，不参与 proposer。
10. reuse all-correct / all-wrong 会被 problem pool 剔除。

## 7. 当前仍需注意的实现语义

1. 当前 reward dynamic 分支不会继续生成直到 valid question 达到 128，而是用 reuse 补 solver candidate。
2. `max_num_gen_batches=8` 当前主要是指标记录，不是实际 valid question 小循环。
3. `max_mixed_group_batches=1` 表示默认不做第二轮 answer/question/solver 采样来追 mixed group。
4. `pool_clear_interval=5` 且 `keep_ratio=0.0` 会每 5 step 清空 problem pool，这会影响 reuse 可用性。
5. 如果 problem pool 被频繁清空，`batch_reuse_dropped_groups` 可能升高，solver candidate 可能补不满。
6. proposer padding 不创建原本不存在的 `loss_mask`，否则 `DataProto.concat` 会因为 TensorDict keys 不一致报错。

## 8. 最简排查模板

如果一个实验继续下降，建议先记录并回答以下问题：

1. `generated_solver_groups` 每 step 大概是多少？
2. `candidate_reuse_group_rate` 是否很高？
3. `mixed_groups` 和 `reuse_mixed_groups` 分别是多少？
4. `solver_update_groups_collected` 是否经常为 0 或很低？
5. `all_correct_groups` 高还是 `all_wrong_groups` 高？
6. `update_composition/invalid_rows` 是否很高？
7. `no_solver_valid_detected` 是否为 1？
8. padding health 是否全部为 0？
9. solver `actor/kl_loss` 是否暴涨？
10. `behavior/invalid_information_rate` 是否升高？

这 10 个问题基本可以把失败原因分到以下几类：

1. proposer 生成质量问题。
2. generated mixed 太少。
3. reuse 过多或 pool 质量问题。
4. solver update 样本太少。
5. solver policy drift / KL 问题。
6. padding 或 index bug。
7. search / invalid information 相关问题。
