# ZEST-Search 训练流程

本文对应 `apo_compat.enable=true`、`intermediate_difficulty` 和 reward dynamic sampling 同时启用的训练预设。训练入口为 `main_ago.py`。Proposer 使用 REINFORCE++ baseline，solver 使用 GRPO。两者各自加载模型和 tokenizer，交换问题与目标答案文本。

## 从参考问题到 solver 输入

1. `AgoRayPPOTrainer._get_proposer_batch` 从 QA buffer 中采样参考记录，将其中的 `Question` 或 `question` 文本交给 proposer 生成目标实体。
2. `_build_proposer_question_batch` 过滤实体，检索含实体的文档，并由 `utils/multihop_proposer.py` 从证据句中扩展路径。每条边关联实体端点、原句和文档。校验检查实体连续性、原句匹配、关系强度等。严格模式还检查 hop 上限并遍历全部候选。缺少可扩展边时可使用答案文档。所有候选都未通过校验时，保留排序首位候选，并记录 `count/evidence_uncertified_path_used`。
3. Proposer 根据目标和路径写出问题。`_construct_qa_pairs_apo` 校验问题块、长度、答案泄漏和证据等条件，将通过的题目及目标答案打包给 solver。
4. 当新生成的有效题目不足时，动态采样流程从 problem pool 抽取符合成功率阈值的历史题，补入当前 solver batch。每个 solver 输入先分配一个 `uid`，再展开成 K 条 rollout。复用题的 `proposer_idx` 为 -1，表示该题没有本轮 proposer 行。

## 奖励与更新

- `llm_agent/generation.py` 执行解析成功的搜索动作，将检索内容放回上下文，逐条记录 `search_nums`。Actor 的 loss mask 选取生成 token。
- `main_ago.RewardManager` 计算 normalized EM、协议有效性和工具成本。启用工具奖励且超过 warm-up 后，协议有效的正确轨迹得分为 `1 - λ × N / (1 + max_N)`。其中 `max_N` 取本题同一 solver `uid` 下所有 rollout 的最大搜索次数。模型自行生成 information 标签按单独的协议惩罚配置计分。
- `_exact_match_rewards_apo` 汇总各新题的有效正确率 p。论文预设下，proposer 得分为 `4p(1-p)`。错误题格式、终止组处理和其他奖励消融由 `apo_compat` 配置控制。
- `_apply_reward_dynamic_sampling_filter` 选取包含正确和错误轨迹的题组供 solver 更新。Proposer 筛选还考虑全对、全错、无效生成及配置的终止组策略。`_filter_reuse_solver_batch` 按复用题组筛选 solver 样本。
- 最终 batch 按分布式更新需要补齐。补齐行使用零损失掩码。训练器分别记录生成题、复用题、混合题组数量和补齐行的指标。

## 旧配置

直接加载 `ago_trainer.yaml` 时，`apo_compat.enable` 默认关闭。`_construct_qa_pairs_legacy` 从 proposer 的回复中提取问题，做长度和证据检查，再按组选择一道有效题；其配套的 `_exact_match_rewards_legacy` 按 `1-p` 给 proposer 计分。历史配置仍可从这个入口运行。
