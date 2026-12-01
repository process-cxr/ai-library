---
title: 10 Async Trainer and Off-policy
created: 2026-09-02
published: 2026-09-02
modified: 2026-11-30
type: project
status: growing
tags:
  - projects
  - source-reading
  - verl
  - asynchronous-training
  - off-policy
---

同步训练把一轮训练看成一个很整齐的循环：先让 rollout 生成完一整批回答，再计算 reward 和 advantage，完成 actor update，最后把新权重交给 rollout。这个顺序很容易理解，但也意味着生成 GPU 在训练时等待，训练 GPU 在等待生成时等待。

V1 的 `colocate_async` 和 `separate_async` 把这个循环拆开了。prompt 可以先进入 `TransferQueue`，已经完成的 prompt group 可以先被训练，新的生成请求同时继续进行。代价是：被训练的 trajectory 可能不是由当前 actor 生成的；一次生成也可能在权重切换前后分两段完成。因此本节要回答的不是“async 是否更快”，而是三个更基础的问题：一条 trajectory 在什么时刻进入系统、它带着哪一个 policy version、trainer 怎样决定它仍然可以被训练。

源码基线仍是 commit [`5b79827b04cee6e4b7b5ff737e047f1d72d50433`](https://github.com/process-cxr/verl-upstream/tree/5b79827b04cee6e4b7b5ff737e047f1d72d50433)。本文沿用前文的两节点八卡教学配置和 P0 四条回答；关于 async 的运行行为，当前只有源码证据和调用关系，没有执行多机 GPU 训练，因此示例中的时间先后是机制示意，不是性能测量。

## 先把同步和异步放在同一条时间轴上

前文的同步 GRPO 可以写成：

```text
trainer step s
  ├─ 提交 128 个 prompt
  ├─ 等待 128 个 group 全部完成（每组 rollout.n=4）
  ├─ 取出 512 条 trajectory
  ├─ old/ref log-prob → advantage → actor update
  └─ 将 actor 的新权重同步给 vLLM，并写入当前 version tag s
```

下文用 `θ1`、`θ2` 表示连续的 rollout 权重版本，便于阅读时间关系。源码中的整数 tag 由 `on_init_end()` 和 `update_weights(global_steps)` 写入；从 checkpoint 0 开始时，第一次初始化的 server tag 可能是 `0`。因此 `θ1` 不是对某个具体日志编号的硬编码，而是“第一个版本”和“下一个版本”的教学记号。

在 V1 `sync` trainer 中，`prepare_step()` 先补发一个训练 batch；`ReplayBuffer.sample()` 等待足够多的 terminal group，`_step_once()` 才会继续。采样结束后，`PPOTrainerSync.on_sample_end()` 让 rollout replica 休眠，训练完成后 `on_step_end()` 更新权重并恢复生成。[`trainer_sync.py`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/v1/trainer_sync.py#L24-L42) 体现了这两个边界。

异步模式允许下面的重叠（`colocate_async` 主要重叠“生成与等待可采样数据”的阶段，`separate_async` 才能让独立 rollout pool 在 actor update 期间继续生成）：

```text
时间 ───────────────────────────────────────────────────────────▶

生成服务:  submit P0,P1,...  ──生成 P0──生成 P1──生成 P2──更新权重──继续生成
TransferQueue:                  finished P0  finished P1  finished P2
trainer:                                  sample P0,P1
                                          old log-prob → adv → update
```

这里的“异步”有一个容易混淆的边界。`AgentLoopWorkerTQ.generate_sequences()` 会把每个 prompt 的 agent loop 放入后台 task，`AgentLoopManagerTQ.generate_sequences()` 调用 worker 后立即返回；这是生成侧的异步提交。它并不等于 trainer 已经获得了一个可用 batch。trainer 仍然通过 `ReplayBufferAsync.wait_for_sampleable()` 等待 terminal group，只有达到采样条件后才会取数。[`agent_loop_tq.py`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/v1/agent_loop_tq.py#L59-L105) 和 [`replay_buffer.py`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/v1/replay_buffer.py#L541-L573) 分别负责这两件事。

## P0 在 ReplayBuffer 中如何从 pending 变成可训练数据

先只看一组题 P0。trainer 从 dataloader 取得 prompt 时，会给它分配一个 uid，并在队列中登记：

```text
uid = P0
tag = {
  is_prompt: true,
  status: "pending",
  global_steps: s
}
```

`_submit_batch_to_rollout()` 在 async 模式还会把 prompt 的字段写入 TransferQueue，之后调用 AgentLoop。一个 prompt 的四次采样以四个 session 并行执行；每条输出的 key 是：

```text
P0_0_0, P0_1_0, P0_2_0, P0_3_0
```

其中第一部分是 prompt uid，第二部分是 `rollout.n` 的 session id，第三部分是一个 agent loop 可能返回的 output index。只有四个 session 都结束，`AgentLoopWorkerTQ._run_prompt()` 才将 prompt tag 改成 `finished`；任意 session 出错则写成 `failure`。[`_run_prompt()`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/v1/agent_loop_tq.py#L107-L148) 特意等所有 sibling task settle 后才发布 terminal status，避免 trainer 清理失败 group 后，迟到的 sibling 又写回数据。

每条完成的 trajectory 同时写入 token 字段和状态 tag。以 P0_0_0 为例，tag 中有：

```text
status       = success
prompt_len   = 6                 # 教学符号长度
response_len = 7
seq_len      = 13
global_steps = s                 # prompt 被 dataloader 取出时的 trainer step
min_global_steps = ...           # 这条输出第一次使用的 rollout 权重版本
max_global_steps = ...           # 这条输出最后一次使用的 rollout 权重版本
```

`prompt_len`、`response_len` 和 `seq_len` 用于训练前的长度平衡；`min_global_steps` 和 `max_global_steps` 用于观察一条 trajectory 是否跨越权重版本。它们不是同一个时间戳：prompt tag 的 `global_steps` 记录数据提交时的 trainer step，而 output extra fields 中的版本来自 rollout server 在实际生成每一段 token 时的权重标记。[`_agent_loop_postprocess()`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/v1/agent_loop_tq.py#L150-L227) 和 [`FullyAsyncLLMServerClient.generate()`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/workers/rollout/llm_server.py#L268-L343) 是这两个字段的关键来源。

ReplayBuffer 每次采样前从 TransferQueue 重新同步 prompt 和 trajectory 的 tags，把 prompt 分成四类：

| 状态       | P0 的含义                                    | 能否直接采样                   |
| ---------- | -------------------------------------------- | ------------------------------ |
| `pending`  | 已从 dataloader 取出，但 agent loop 尚未开始 | 否                             |
| `running`  | 至少一个 session 正在生成                    | 否                             |
| `finished` | 所有 session 成功结束，四条 trajectory 可取  | 是，除非被 stale/DAPO 策略淘汰 |
| `failure`  | 所有 session 已结束，但至少一条失败          | async 默认会淘汰并补发         |

`ReplayBuffer._materialize_batch()` 最后只清除 prompt uid，保留对应 trajectory keys，并返回 `KVBatchMeta`。因此 P0 被 trainer sample 后，P0_0_0 … P0_3_0 仍然在队列中，直到本轮 `fit()` 末尾根据返回的 batch keys 清理。[`ReplayBuffer` 的存储约定和 `_materialize_batch()`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/v1/replay_buffer.py#L63-L129) [(`_materialize_batch()`)](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/v1/replay_buffer.py#L366-L389) 对应了这个生命周期。

## `parameter_sync_step` 改变了哪一个 batch

前文常把 `train_batch_size=128` 理解成一个 `_step_once()` 消费 128 个 prompt。这个理解只适用于 `parameter_sync_step=1`。V1 的基类 `PPOTrainer.step()` 先计算：

```text
sample_batch_size = train_batch_size / parameter_sync_step
```

然后循环调用 `_step_once()`，每次从 ReplayBuffer 取 `sample_batch_size` 个 prompt group，并把各次返回的 keys 合并成这一轮 global step 的结果。[`PPOTrainer.step()`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/v1/trainer_base.py#L511-L538) 是这个拆分的直接实现。

本节为 `separate_async` 使用：

```text
train_batch_size       = 128 prompt groups
rollout.n               = 4 trajectories / group
ppo_mini_batch_size     = 32 prompt groups
parameter_sync_step     = 4

每次 _step_once:
  sample_batch_size = 128 / 4 = 32 groups
  32 × 4 = 128 trajectories

四次 _step_once 合计:
  4 × 32 = 128 groups
  4 × 128 = 512 trajectories
```

这里的 4 不是 `ppo_epochs`。它表示一个 global trainer step 内有多少次 controller-level local trigger；每次 local trigger 会运行一遍 reward、old log-prob、advantage 和 actor update。actor 自己收到这次 128 条 trajectory 后仍可能按 `ppo_epochs` 再遍历 mini-batch；本案例 `ppo_epochs=1`，因此四次 local trigger 对应四次 actor 侧的 global mini-batch update。

`local_trigger_step` 的取值为 0、1、2、3，只在这一轮 `parameter_sync_step` 循环内变化；`global_steps` 仍然在外层 `fit()` 完成整个 global step 后才加一。也就是说，下表中的四次 local update 不是四个训练日志 step：

| 时间                | `global_steps` | `local_trigger_step` | 取出的 prompt                  |
| ------------------- | -------------: | -------------------: | ------------------------------ |
| 第一次 `_step_once` |              1 |                    0 | 32 个较早完成的 group          |
| 第二次 `_step_once` |              1 |                    1 | 32 个当前可用的 group          |
| 第三次 `_step_once` |              1 |                    2 | 32 个当前可用的 group          |
| 第四次 `_step_once` |              1 |                    3 | 32 个当前可用的 group          |
| global step 收尾    |          1 → 2 |                    — | 合并 512 条 trajectory 的 keys |

这就是 async 版本里“局部更新”和“全局 step”必须分开的原因：ReplayBuffer 可以在同一个 `global_steps=1` 的外层循环中先完成一批较早的 P0，再完成后来变成 terminal 的 P1；它们共享一次 global step 的日志和 checkpoint 边界，但不一定由同一时刻的 rollout 权重生成。

## `colocate_async` 的一次完整 step

`colocate_async` 仍使用训练资源池中的 hybrid replicas，同时承担 actor 训练和 rollout。它的启动顺序是：初始化 checkpoint 后写入当前权重；`on_train_begin()` 先向 AgentLoopManager 加入 `num_warmup_batches`；之后生成任务在 TransferQueue 中持续推进。[`trainer_colocate_async.py`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/v1/trainer_colocate_async.py#L25-L59)

以默认 `num_warmup_batches=1` 为例，时间线可写成：

```text
初始化:
  θ0 加载到 actor 和 rollout
  提交一个 generation batch，P0... 进入 pending/running

global step s:
  prepare_step() 再提交一个 batch，保证生成队列不断
  ReplayBufferAsync 等待至少 128 个 sampleable prompt group
  on_sample_end():
    abort 未完成请求
    sleep hybrid rollout replica，释放 KV cache 和 rollout 显存
  _step_once():
    采样 → reward → balance → old/ref log-prob
    → advantage → actor update，得到 θ(s+1)
  on_step_end():
    update_weights(θ_new, global_steps=s)
    resume generation
```

所以 `colocate_async` 的收益边界是：在 trainer 等待 terminal groups 时提前生成、补发和排队；一旦 sample 结束，它仍然要暂停 hybrid rollout、把显存交给训练，再在 step 末尾恢复。它不是把同一组 GPU 上的 vLLM forward 和 actor backward 同时运行。

`abort_replicas()` 不是简单地丢弃请求。`FullyAsyncLLMServerClient` 会把已经生成的 token 和 log-prob 保留，并将未完成的部分用新的请求继续生成；它把多次尝试的 `min_global_steps` 和 `max_global_steps` 合并到最终 output。vLLM 服务器的 `abort_all_requests()` 会先关闭新请求入口，等待正在 admission 的请求落地，再中止并清理 KV cache；之后 `resume_generation()` 才重新开放入口。[`FullyAsyncLLMServerClient.generate()`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/workers/rollout/llm_server.py#L281-L343) [vLLM abort/resume](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/workers/rollout/vllm_rollout/vllm_async_server.py#L929-L1003)。

因此，P0 可能出现这样的 tag：

```text
P0_0_0:
  min_global_steps = 1
  max_global_steps = 1

P0_1_0:
  min_global_steps = 1
  max_global_steps = 2
```

第二种情况表示同一条回答的前缀由旧权重生成，恢复请求由新权重继续。它仍然只有一条 response 向量；版本跨度记录在 tag 中，而不是把它拆成两条训练样本。`max_global_steps - min_global_steps` 是版本差，代码记录的版本数量是 `max_global_steps - min_global_steps + 1`；它与“当前 trainer step 减去 prompt 提交 step”的 staleness 是两个不同指标。

## `separate_async` 为什么需要独立 rollout 资源

`separate_async` 将生成服务放在 standalone rollout pool，将 actor 训练保留在 hybrid trainer pool。以本项目的八卡教学配置为例，可以用下图理解资源边界：

```text
训练池（hybrid trainer pool）
  Node 0: GPU 0..3  FSDP actor / reference / worker
  Node 1: GPU 0..3  FSDP actor / reference / worker

独立生成池（standalone rollout pool）
  rollout replicas: vLLM TP=2，按配置创建独立 server replicas
```

这张图是资源角色的对照图，不表示 `separate_async` 仍然只使用主线的八张 GPU。主线八卡是训练池；若沿用四个 TP=2 的 rollout replica，就还需要额外的 rollout GPU。源码只要求独立池的节点和 GPU 配置有效，具体副本数由 rollout 配置决定，本文没有执行这套扩展后的多机资源布局。

源码要求 `rollout.nnodes` 和 `rollout.n_gpus_per_node` 都大于 0，并拒绝 `checkpoint_engine.backend=naive`。原因不是配置风格，而是 standalone server 不会在每个训练 mini-batch 前停下来让出显存：它需要一个真正的 checkpoint engine 将训练 actor 的参数传到远程 rollout server。`PPOTrainerSeparateAsync._setup()` 创建第二个 `LLMServerManager`，再创建一个只面向 standalone replicas 的 `CheckpointEngineManager`。[`separate_async.__init__()`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/v1/trainer_separate_async.py#L43-L94) [`_setup()`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/v1/trainer_separate_async.py#L126-L152)

它的 global step 大致是：

```text
standalone rollout server 持续生成并向 TQ 写 finished groups
        │
        ├─ _step_once #0: 取 32 groups，更新 actor
        ├─ _step_once #1: 取 32 groups，更新 actor
        ├─ _step_once #2: 取 32 groups，更新 actor
        └─ _step_once #3: 取 32 groups，更新 actor

global step 结束:
  standalone_checkpoint_manager.update_weights(global_steps)
  rollout server 清除旧 KV cache，记录新的 server global_steps
```

和 `colocate_async` 一样，`FullyAsyncLLMServerClient` 让生成请求在权重边界被中止后可以恢复；不同点是恢复请求可以直接落到 standalone server。训练 GPU 不必为生成长期保留 KV cache，代价是需要额外 GPU 和跨资源池的权重传输。

### 为什么要用 `DetachActorWorker`

在 `parameter_sync_step=4` 时，四个局部 mini-batch 之间 actor 参数会连续变化，但 PPO 的 `old_log_probs` 应该对应同一个稳定的 `π_old`。`separate_async` 用 `DetachActorWorker` 提供的 CPU save/restore 来保存这两个版本：

```text
local_trigger_step = 0:
  当前 GPU 权重就是 π_old
  save_model_to_cpu(0)
  用 GPU 上的 π_old 计算 old_log_probs

local_trigger_step = 1,2,3:
  save_model_to_cpu(local_trigger_step)    # 保存刚更新的 current θ
  restore_model_from_cpu(0)                # 暂时放回 π_old
  计算这一批的 old_log_probs
  restore_model_from_cpu(local_trigger_step)
  clear_cpu_model(local_trigger_step)
```

因此，第二次局部更新使用的 `old_log_probs` 不会意外变成第一次 actor update 后的 policy。若开启 `bypass_mode`，则不再重算这个 anchor，而是直接把 rollout 写入的 `rollout_log_probs` 当作 `old_log_probs`；这会少一个 actor forward，但把 rollout policy 与 PPO old policy 的差异交给后续 correction/loss 处理。[`_compute_old_log_prob()`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/v1/trainer_separate_async.py#L154-L178) [`DetachActorWorker` 替换](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/v1/trainer_separate_async.py#L96-L104)

## stale trajectory 是怎样产生的

把 P0 放进一个具体时间线：

```text
s=1: P0 被 dataloader 取出，prompt tag.global_steps=1
s=1: rollout server 用 θ1 生成 P0 的前半段
s=1: P0 暂未完成，继续留在 running
s=2: trainer 更新 actor 到 θ2，rollout server 也收到新权重
s=2: P0 恢复请求，用 θ2 完成剩余 token
s=2: P0 进入 finished，min_global_steps=1, max_global_steps=2
s=3: P0 才被 ReplayBuffer 采样
```

这里有三种不同的“旧”：

1. **trajectory version span**：P0 内部实际经历了 θ1 到 θ2，跨度为 2 个 generation versions。
2. **prompt age / sampler staleness**：P0 的 prompt 在 step 1 登记，在 step 3 采样；ReplayBuffer 按 `global_steps - prompt_global_steps + 1` 计算它是否超过阈值。
3. **policy mismatch**：训练时重新计算的 `π_old`、当前 actor `π_θ` 和 rollout 保存的 `π_rollout` 可能各不相同，即使 P0 只用了一个版本生成，也可能因为 vLLM 与 FSDP 的数值路径不同而出现 log-prob gap。

第一种由 partial rollout 产生，第二种由队列积压产生，第三种由训练和生成实现或参数版本不同产生。不能只看 `max_global_steps - min_global_steps` 就认为所有 off-policy 风险都被测量了。

## ReplayBuffer 如何处理 stale、failure 和补发

async sampler 是 `ReplayBufferAsync`。它每次 `sample()` 先同步 TQ metadata，再计算 terminal group 的淘汰原因：

```text
stale group      = prompt age 超过阈值（仅 max_off_policy_strategy=drop）
DAPO filtered    = 组内指定 reward metric 没有差异
failure group    = prompt 已 terminal，但至少一个 session 失败
```

三类 uid 会先求 union，再一次性清除；因此一个 group 同时 stale 且 failure 时只补发一份。淘汰后，`refill_fn(len(evicted_uids))` 从 dataloader 精确取回相同数量的新 prompt。`_evict_terminal_groups()` 还把 stale 数量和跨度写成 `training/off_policy/*` 指标。[`ReplayBufferAsync._terminal_eviction_reasons()`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/v1/replay_buffer.py#L497-L523) [`_evict_terminal_groups()`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/v1/replay_buffer.py#L328-L364)

默认配置是：

```yaml
trainer:
  v1:
    sampler:
      max_off_policy_threshold: 8
      max_off_policy_strategy: drop
```

`drop` 只在 group 已经 terminal 后将它淘汰。`wait` 则不主动丢掉达到阈值的 in-flight group：`_has_enough_samples()` 会阻塞采样，直到这些 pending/running group 结束。两者的取舍是：`drop` 保持样本新鲜但会增加重生成；`wait` 保留已发出的 prompt，但可能让 trainer 等待最慢的 rollout。[`_has_enough_samples()`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/v1/replay_buffer.py#L524-L539)

失败补发和 checkpoint 恢复也遵循 group 粒度。async checkpoint 会保存 TQ 状态；恢复时，已经完成的 group 直接保留，pending/running group 从保存的 prompt 数据重新提交，避免 dataloader 已经前进但生成任务丢失。[`_load_checkpoint()` 与 `_reissue_inflight_prompts()`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/v1/trainer_base.py#L835-L889)

## rollout correction 发生在 advantage 之前

在 decoupled 模式下，一条训练样本同时携带：

```text
rollout_log_probs  = 生成 token 时的 π_rollout(y_t | x, y_<t)
old_log_probs      = 训练开始时重新计算的稳定 π_old
current log_probs  = actor forward 当前参数 π_θ 的输出
```

V1 的 `_compute_advantage()` 先把 `rm_scores` 变成 `token_level_scores`，然后在计算 advantage 前调用 `compute_rollout_correction_and_add_to_batch()`。这个 helper 对 `old_log_probs` 和 `rollout_log_probs` 计算 ratio，按配置产生 IS 权重、rejection mask 和诊断指标；修改后的 `response_mask` 与可选的 `rollout_is_weights` 再写回 TransferQueue，最后才进入 GRPO/PPO advantage。[`_compute_advantage()`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/v1/trainer_base.py#L1650-L1709) [`compute_rollout_correction_and_add_to_batch()`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/rollout_corr_helper.py#L1013-L1067)

### importance sampling 的形状

对 P0 的四条回答，教学上将 response 对齐为 `[4, 9]`，短回答右侧由 `response_mask` 置零。若使用 token-level IS：

\[
\rho*{i,t}=\exp\bigl(\log\pi*{old}(y*{i,t})-\log\pi*{rollout}(y\_{i,t})\bigr),
\]

则 `rollout_is_weights` 仍为 `[4, 9]`，padding token 的权重被 mask。sequence-level IS 会先对 response token 的 log-ratio 求和，再把每行的一个权重 broadcast 到 `[4, 9]`。源码在 log space 中计算，并对指数输入施加 `[-20,20]` 安全界，随后可按阈值截断或按 batch 归一化。[`compute_rollout_correction_weights()`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/rollout_corr_helper.py#L522-L657)

rejection sampling 不一定产生一个单独的 sample list；它直接把不合格 token 的 `response_mask` 置零。于是 response 仍是 `[4, 9]`，但某些位置不再对 reward、advantage 或 policy loss 贡献。`rollout_rs` 可以是 token 级，也可以按序列 sum/mean/max 判断；多条规则组合时使用逻辑 AND。[`compute_rollout_correction_and_rejection_mask()`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/rollout_corr_helper.py#L786-L901)

IS 的作用位置取决于 loss：`ppo_loss()` 把 `rollout_is_weights` 一起取出并交给注册的 policy loss；核心算法中的多种 policy loss 会在有效 token 上乘以这个权重。也就是说，correction 先在 batch 中形成字段，真正改变梯度的乘法发生在 actor loss，而不是 ReplayBuffer 的采样排序。[`ppo_loss()`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/workers/utils/losses.py#L57-L144) [`core_algos.py` 中的 policy loss](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/core_algos.py#L1293-L1370)

### bypass mode 与 decoupled mode

默认 `bypass_mode=false` 时，V1 有三组 policy 概念：rollout policy、稳定的 old policy、正在更新的 current policy。`separate_async` 通过 CPU save/restore 得到稳定的 old policy，再在 actor update 内产生 current log-prob。

开启 `algorithm.rollout_correction.bypass_mode=true` 后，base trainer 直接执行：

```text
old_log_probs = rollout_log_probs
```

于是省去了 old policy 的额外 actor forward；在使用配套的 `bypass_mode` policy loss 时，loss 会把 rollout policy 作为 proximal anchor。需要区分两层配置：V1 base trainer 直接执行 `old_log_probs = rollout_log_probs`，而 [`apply_bypass_mode()`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/rollout_corr_helper.py#L1109-L1144) 这个 helper 还会把 `loss_mode` 写成 `bypass_mode`；在 V1 中应确保 actor 的 policy-loss 配置与此匹配。这不是“关闭 off-policy”：rollout 与 current actor 仍可能不同，IS 或 rejection sampling 仍可用于处理这种差异。[`RolloutCorrectionConfig` 默认项](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/config/algorithm/rollout_correction.yaml#L1-L24)

## `separate_async` 的可选 hybrid switching

独立 rollout pool 已经可以持续生成，但 hybrid trainer pool 在等待 sampleable group 时仍可能空闲。`trainer.v1.separate_async.hybrid_rollout.enable_switch=true` 时，训练池中的 hybrid replicas 可以临时加入 standalone 的 global load balancer 参与生成；达到切回阈值后，再从 balancer 移除、abort 请求、sleep rollout replicas，把显存还给训练。

默认 `switch_threshold_ratio=0.4`，但代码会把阈值限制在至少一个 local mini-batch：

```text
target = round(0.4 × train_batch_size) = 51
mini_batch_size = 128 / 4 = 32
实际阈值 = min(max(51, 32), 128) = 51 groups
```

因此它不表示“凑够 51 条 trajectory”，而是“凑够 51 个 prompt groups”；每个 group 仍然包含 4 条 trajectory。adaptive threshold 会根据 trainer 等待时间和切换成本上调或下调，但这是调度策略，不改变 `parameter_sync_step` 的 batch 不变量。[`_switch_threshold()` 与切换流程](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/v1/trainer_separate_async.py#L244-L383)

## 三种 trainer mode 放在一起看

| 维度                    | `sync`                                                 | `colocate_async`                                          | `separate_async`                                                       |
| ----------------------- | ------------------------------------------------------ | --------------------------------------------------------- | ---------------------------------------------------------------------- |
| 生成与 actor 是否重叠   | 不重叠；先生成完整 batch                               | 不在同一时刻重叠；生成提前进行，训练时暂停 hybrid rollout | 重叠；standalone rollout 可在训练池 actor update 期间继续生成          |
| rollout resource pool   | 与 trainer colocate                                    | 与 trainer colocate                                       | 必须有独立 rollout pool；可选借用 hybrid pool                          |
| 一个 global step 的采样 | 一次取 128 groups                                      | 一次取 128 groups                                         | 4 次各取 32 groups                                                     |
| 权重同步边界            | actor update 后唤醒 rollout                            | 每个 global step 后 update/resume                         | 每个 global step 后向 standalone manager 传输                          |
| partial rollout         | 关闭                                                   | 开启；abort 后保留 prefix 并恢复                          | 开启；可在独立 server 上恢复                                           |
| stale 数据来源          | 主要是队列之外的实现差异；sampler staleness 策略 no-op | 生成与训练重叠造成 prompt age 和 version span             | 同上，且 rollout 与训练权重传输有独立延迟                              |
| `old_log_probs`         | 当前 batch 计算一次                                    | 当前 batch 计算一次                                       | 同一 `parameter_sync_step` cycle 固定 `π_old`，必要时 CPU save/restore |
| rollout correction      | 默认关闭；可在 batch 中启用                            | 用于处理 rollout 与 old/current 的 mismatch               | 对 decoupled PPO 尤其重要；bypass 可跳过 old-log-prob 重算             |
| 显存与 GPU 取舍         | 资源利用率简单，等待明显                               | GPU 需要在 rollout/训练间切换并清 KV cache                | 需要额外 rollout GPU，训练显存更稳定，权重传输更复杂                   |
| 适用理解                | 先建立 on-policy 基线                                  | 同资源池中隐藏 rollout 等待                               | rollout 与训练速率差异较大、愿意承担资源和同步复杂度                   |

表中“stale 数据”描述的是运行机制，不是训练质量结论。实际收益还取决于生成长度、权重同步耗时、队列深度、`max_off_policy_threshold`、GPU 比例和 correction 配置，不能从源码直接推出吞吐提升或 reward 改善。

## 读完本节后应能回答的几个问题

拿 P0 重新走一遍：为什么 P0 的 prompt tag `global_steps=1`，但 trajectory 的 `max_global_steps` 可能是 2？为什么 `parameter_sync_step=4` 时外层日志仍只前进一个 `global_steps`？为什么 ReplayBuffer 淘汰的是整个 P0 group，而不是只淘汰其中一条低分回答？为什么 `response_mask` 的改变发生在 advantage 之前，而 `rollout_is_weights` 的乘法直到 actor loss 才发生？

如果这些问题都能用字段和调用顺序回答，async 的核心就已经闭合：AgentLoop 负责并发生成和部分恢复，TransferQueue 保存状态与变长字段，ReplayBuffer 决定何时可以消费以及哪些 group 必须重做，trainer 把局部 batch 送入 PPO pipeline，checkpoint engine 把更新后的参数送回一个仍在生成的 rollout 服务。下一节会在这条异步链上加入多轮工具交互，追踪同一 trajectory 的 observation、turn mask 和 version metadata 如何继续向前传递；再下一节则会说明教师 log-prob 如何附着到相同的学生 rollout 上。

## 源码入口

- [V1 trainer base](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/v1/trainer_base.py)
- [sync trainer](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/v1/trainer_sync.py)
- [colocate async trainer](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/v1/trainer_colocate_async.py)
- [separate async trainer](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/v1/trainer_separate_async.py)
- [ReplayBuffer and ReplayBufferAsync](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/v1/replay_buffer.py)
- [AgentLoop TransferQueue adapter](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/v1/agent_loop_tq.py)
- [Fully async rollout client](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/workers/rollout/llm_server.py)
- [Rollout correction helper](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/rollout_corr_helper.py)
- [V1 async guide](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/docs/advance/v1_async_trainer.md)
