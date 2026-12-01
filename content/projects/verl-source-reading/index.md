---
title: verl Source Reading
created: 2026-09-02
published: 2026-09-02
modified: 2026-11-30
type: project
status: growing
tags:
  - projects
  - source-reading
  - verl
  - post-training
  - reinforcement-learning
---

verl（Volcano Engine Reinforcement Learning for LLMs）是一套大模型强化学习后训练框架。它把模型生成、规则或模型奖励、优势计算、分布式优化以及权重同步组织为持续迭代的训练循环。

本项目通过一套固定运行学习源码：两台机器、每台四张 GPU，使用 FSDP 训练 Qwen3-4B、vLLM 生成回答，以同步 GRPO 优化数学问答。每轮 128 个 prompt、每题 4 次生成，得到的同一批 512 条 trajectory 会贯穿后续解释。具体配置和样本 P0 在 [[projects/verl-source-reading/01-sync-grpo-run-overview#贯穿全文的案例|01 的案例]] 中定义，完整阅读顺序集中在 [[projects/verl-source-reading/00-learning-guide|00 Learning Guide]]。这里的 128 和 512 是同步主线的全局 step 规模；进入第 10 节的 `separate_async` 后，一个全局 step 可能拆成多个局部采样与更新，但合计消费的 prompt group 数仍按同一约定解释。

## verl 的主要应用场景

强化学习后训练中的回答是在训练时生成的。模型先回答问题或与工具环境交互，系统根据结果获得 reward，再更新模型，使下一轮更容易产生高分回答。verl 负责将生成和优化连接起来，也支持 PPO、GRPO、Agentic RL、OPD/MOPD 等不同路径。

它同时提供 SFT：使用固定的输入和目标答案训练模型。[[projects/verl-source-reading/verl-sft-training-path|SFT Training Path]] 将同一道数学题放入监督训练，对照说明 RL 为什么还需要 rollout、reward 和 advantage。

## 一批样本经过哪些部分

```mermaid
flowchart TD
    D["Prompt dataset"] --> T["Trainer 提交 prompt"]
    T --> A["AgentLoop"]
    A --> V["vLLM 生成 response"]
    V --> R["Reward worker 评分"]
    R --> Q["TransferQueue 保存 trajectory fields"]
    Q --> B["Trainer 取 keys 并安排计算"]
    B --> L["old/ref log-prob 与 advantage"]
    L --> U["FSDP actor forward / backward / optimizer"]
    U --> W["更新 rollout 权重"]
    W --> V
```

图中各框是职责，不能直接当作独立进程或独占 GPU。生成副本与训练 worker 在本例中共用 GPU，reference 模型负责 KL 参照，规则奖励不需要额外的 GPU 模型。

| 源码部分         | 在这轮训练里做什么                             | 进入点                                                           |
| ---------------- | ---------------------------------------------- | ---------------------------------------------------------------- |
| 配置与启动       | 组合配置，创建 V1 trainer 和服务               | `verl/trainer/main_ppo.py`                                       |
| Trainer          | 提交数据、等待生成、安排模型计算和同步         | `verl/trainer/ppo/v1/trainer_base.py`                            |
| AgentLoop        | 将一次生成或多轮交互组织为 output              | `verl/experimental/agent_loop/`                                  |
| 轨迹存储与采样   | 按 key 保存字段，通过 group 状态形成训练 batch | `verl/trainer/ppo/v1/agent_loop_tq.py`、`replay_buffer.py`       |
| Reward           | 解码回答、读取标准答案、计算得分               | `verl/experimental/reward_loop/`                                 |
| 算法与 loss      | 把 reward 和 log-prob 变成可优化目标           | `verl/trainer/ppo/core_algos.py`、`verl/workers/utils/losses.py` |
| Worker 与 engine | 将同一批数据分发到 rank，完成模型计算          | `verl/single_controller/`、`verl/workers/engine/`                |

## 统一计数约定

正文中的 `B/G/M/E` 只在下面的意义下使用。先固定同步 GRPO 主线：

| 记号        | 本例值 | 含义                                                                                       | 本例中的换算                                              |
| ----------- | -----: | ------------------------------------------------------------------------------------------ | --------------------------------------------------------- |
| `B`         |    128 | 一个 trainer global step 要消费的 prompt group 数，即 `data.train_batch_size`              | 128 个题目                                                |
| `G`         |      4 | 每个 prompt group 的 rollout 次数，即 `rollout.n`                                          | 每题 4 条 trajectory                                      |
| `B×G`       |    512 | 一个 global step 的 trajectory 数                                                          | 128 × 4 = 512                                             |
| `M`         |     32 | 配置层面的 prompt 数；actor worker 会乘以 `G` 得到一次全局 PPO mini-batch 的 trajectory 数 | `M×G=128` 条 trajectory                                   |
| `E`         |      1 | 同一批 trajectory 被 actor optimizer 遍历的 PPO epoch 数                                   | 本例遍历 1 次                                             |
| `DP`        |      8 | actor data-parallel rank 数                                                                | 512 条 trajectory 分到 8 个 rank，每 rank 64 条           |
| micro-batch |      4 | 每个 GPU 一次 forward/backward 处理的 trajectory 数                                        | 每个 rank 的 16 条 local mini-batch 拆成 4 个 micro-batch |

因此同步主线的一个 actor global mini-batch 是 `M×G=128` 条 trajectory；它在 `DP=8` 时变成每 rank 16 条，再按每卡 4 条切成 4 个 micro-batch。`M=32` 不是 32 条最终 response，也不是 32 个 micro-batch。

第 10 节的 `separate_async` 还引入 `parameter_sync_step=S`。它把同一个 `B=128` 的 global step 拆成 `S=4` 次 controller-level `_step_once`，每次从 ReplayBuffer 取 `B/S=32` 个 prompt group，对应 `32×G=128` 条 trajectory；四次合计仍为 128 个 prompt group、512 条 trajectory。`S` 决定局部采样/更新次数，`E` 决定同一批 actor mini-batch 的重复遍历次数，二者不是同一个参数。

这些是全局数量。`DP` 只决定一次更新如何分到 rank；`TP`、`PP` 和 rollout replica 数属于生成或模型并行拓扑，不会改变 `B×G` 或 `M×G` 的定义。短序列中的 `[4,9]`、`[1,54]` 等是教学矩阵形状，也不替代这里的 batch 计数。

## 每章交接的对象

阅读时可以把每章结尾留下的对象与下一章开头对上。这样同一个 `P0_0_0` 不会在不同文章里被误认为不同尺度的数据：

| 章节 | 本章新增或确认的对象                                                  | 下一章继续读取什么                                  |
| ---- | --------------------------------------------------------------------- | --------------------------------------------------- |
| 01   | 固定配置、P0、`uid`、`rollout.n`、全局 batch 规模                     | 02 从配置和 dataloader 取出 128 个 prompt           |
| 02   | Hydra resolved config、prompt batch、TQ prompt tag                    | 03 用 `uid` 和 `raw_prompt` 启动 session            |
| 03   | `AgentLoopOutput`、`prompt_ids`、`response_ids`、生成版本             | 04 对输出评分并写回 trajectory key                  |
| 04   | `P0_0_0` 等 trajectory fields/tags、`rm_scores`、512 keys             | 05 读取 reward、mask、uid 和 log-prob               |
| 05   | `old_log_probs`、`ref_log_prob`、`advantages`、`returns`              | 06 通过 WorkerGroup 分发同一批 keys                 |
| 06   | actor DP ownership、dispatch metadata、future/collect 边界            | 07 在 rank-local batch 上执行 engine                |
| 07   | packed input、current log-prob、梯度和 optimizer update               | 08 把更新后的参数交给 rollout runtime               |
| 08   | rollout 参数版本、权重加载、KV cache 生命周期                         | 09 比较另一种 advantage/critic 路径，或进入异步扩展 |
| 09   | PPO 的 `values`/`returns` 与 GRPO 的 group advantage 分叉             | 10 研究生成与训练重叠后的 version/staleness         |
| 10   | ReplayBufferAsync 状态、partial rollout、correction 字段              | 11 让同一 version 语义继续穿过多轮工具交互          |
| 11   | tool observation、turn-level token、`response_mask` 和 `tool_rewards` | 12 在完整 student trajectory 上附加 teacher fields  |
| 12   | `teacher_ids`、`teacher_logprobs`、distillation loss                  | 回到 actor engine，组合 policy/task/teacher 目标    |

表中的“对象”是源码中的数据或状态边界；短 token 矩阵只是解释这些对象的局部形状。若某章的示例改变了条件，例如启用 critic、切换 async 或加入 tool observation，文章会单独标明哪些字段和数量随之改变。

## 正文章节

| 章节                                                                                                    | 核心内容                                                  |
| ------------------------------------------------------------------------------------------------------- | --------------------------------------------------------- |
| [[projects/verl-source-reading/01-sync-grpo-run-overview\|01 Sync GRPO Run Overview]]                   | 共同案例、整轮数据流、更新次数与参数状态                  |
| [[projects/verl-source-reading/02-config-and-hydra\|02 Launch and First Batch]]                         | Hydra、角色创建、dataset、collate、uid 和提交 prompt      |
| [[projects/verl-source-reading/03-data-protocol-and-batch-lifecycle\|03 From Prompts to Trajectories]]  | session、tokenization、生成请求、AgentLoopOutput          |
| [[projects/verl-source-reading/04-rollout-reward-and-agent-loop\|04 Reward and Training Batch]]         | 评分、rm_scores、TQ 写回、group 完成和采样重排            |
| [[projects/verl-source-reading/05-advantage-and-policy-loss\|05 Advantage and Policy Loss]]             | log-prob 对齐、GRPO 矩阵、PPO loss 到 logits 梯度、归一化 |
| [[projects/verl-source-reading/06-single-controller-and-ray\|06 Single Controller and Ray]]             | metadata 分发、worker 取数、两节点八卡执行                |
| [[projects/verl-source-reading/07-model-engine-and-backend\|07 Model Engine and Backend]]               | packed attention 隔离、FSDP 分片与更新、Megatron 对照     |
| [[projects/verl-source-reading/08-hybrid-engine-and-weight-sync\|08 Hybrid Engine and Weight Sync]]     | 训练分片到 vLLM 权重、缓存与显存切换、step 版本           |
| [[projects/verl-source-reading/09-ppo-and-grpo-codepath\|09 PPO and GRPO Codepath]]                     | 同一 trainer 的算法分支                                   |
| [[projects/verl-source-reading/10-async-trainer-and-off-policy\|10 Async Trainer and Off-policy]]       | 生成与训练重叠、policy version 与 staleness               |
| [[projects/verl-source-reading/11-agentic-rl-extension\|11 Agentic RL Extension]]                       | 多轮工具状态、observation mask、终止和评分                |
| [[projects/verl-source-reading/12-on-policy-distillation-and-mopd\|12 On-Policy Distillation and MOPD]] | 教师路由、逐 token 监督和 student loss                    |

实验命令与观察保存在 [[projects/verl-source-reading/labs/|Labs]]。正文中的短序列、rank 分配和 reward 矩阵用于解释机制；未标为运行结果的示例不代表已经执行过相应多机实验。

## 阅读基线

- Repository：[process-cxr/verl-upstream](https://github.com/process-cxr/verl-upstream)
- Revision：[`5b79827b04cee6e4b7b5ff737e047f1d72d50433`](https://github.com/process-cxr/verl-upstream/tree/5b79827b04cee6e4b7b5ff737e047f1d72d50433)
- Branch at reading start：`main`
- Reading start：2026-09-02
- 主实现：[`main_ppo.py → TaskRunnerV1 → ppo/v1`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/main_ppo.py#L102)

“默认”“支持”和具体字段均以这个快照为边界。旧 `main_ppo_v0.py` 仅在与历史教程对照时使用，不将两代代码混写成同一条调用链。源码链接固定 commit，方便直接核对文章中的语句。

通用算法和系统背景可查阅 [[training/post-training/grpo|GRPO]]、[[training/post-training/ppo|PPO]]、[[training/distributed-training/fsdp|FSDP]]、[[training/distributed-training/torch-distributed|torch.distributed]] 与 [[inference/serving-systems/vllm|vLLM]]；verl 特有的对象和执行路径保留在本项目中。
