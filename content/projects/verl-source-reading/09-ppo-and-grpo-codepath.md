---
title: 09 PPO and GRPO Codepath
created: 2026-09-02
published: 2026-09-02
modified: 2026-11-30
type: project
status: growing
tags:
  - projects
  - source-reading
  - verl
  - ppo
  - grpo
---

05 已经把 GRPO 主线中的 reward、advantage 和 actor loss 连起来了。现在把同一个 trainer 切换到 PPO 路径，观察一件具体的事：同一批 P0_0_0 … P0_3_0 仍然可以从 rollout 进入训练，但 advantage 的来源、需要启动的模型角色、训练字段和 update 顺序都会发生变化。

本页继续使用两节点八卡的教学案例：train_batch_size=128、rollout.n=4、ppo_mini_batch_size=32、FSDP actor DP=8、静态 micro-batch=4。PPO 对照配置将 algorithm.adv_estimator 改为 gae，并显式设置 critic.enable=true；这一步很重要，因为 need_critic 会优先服从 critic.enable，显式写 false 时，即使 estimator 是 GAE，也不会创建 critic。

## 同一条训练链，分叉发生在哪里

无论是 GRPO 还是 PPO，前半段都使用同一批 trajectory：

```text
prompt
  -> rollout.n=4 sessions
  -> trajectory fields in TransferQueue
  -> reward_score / rm_scores
  -> balance batch
  -> old_log_probs
  -> optional ref_log_prob
```

分叉发生在 \_compute_advantage 之前和之后：

```text
GRPO:
  rm_scores + uid + response_mask
    -> group-relative outcome advantage
    -> actor update

PPO:
  rm_scores + values + response_mask
    -> GAE advantages + returns
    -> critic update
    -> actor update
```

两条路径共享 old_log_probs、current log_probs、reference KL、response mask 和 PPO policy loss。PPO 多出的 critic 不是 reference policy，也不是 reward model；它是一个单独的 value function，用来估计每个 response token 从当前状态继续获得的回报。

## 配置如何让 trainer 走 PPO 分支

在 02 的 GRPO 配置上，切换 PPO 的核心 override 可以写成：

```yaml
algorithm.adv_estimator: gae
critic.enable: true
critic.ppo_mini_batch_size: 32
critic.ppo_micro_batch_size_per_gpu: 4
critic.ppo_epochs: 1
critic.shuffle: false
```

actor 的配置仍然保留：

```yaml
actor.ppo_mini_batch_size: 32
actor.ppo_micro_batch_size_per_gpu: 4
actor.use_kl_loss: true
rollout.n: 4
```

因此本例中 actor 和 critic 都看到相同的全局 mini-batch 规模：

```text
一次 step 的 trajectory 数：128 × 4 = 512
actor global mini-batch：32 × 4 = 128
critic global mini-batch：32 × 4 = 128
actor DP：8
critic DP：由 critic engine 的 backend topology 决定；本例同样使用 FSDP DP=8
```

critic.ppo_mini_batch_size 虽然可以通过 interpolation 跟随 actor，但教学配置显式写出它，方便看清 critic 和 actor 是两个 worker 配置对象。关闭 dynamic batch 时，critic 也需要自己的 per-GPU micro-batch 字段；不能因为 actor 写了 4，就假设 critic 自动获得了 4。

## need_critic 为什么不能只看 estimator

入口在启动前调用：

```python
validate_config(
    config=config,
    use_reference_policy=need_reference_policy(config),
    use_critic=need_critic(config),
)
```

need_critic 的逻辑是：

```python
if config.critic.enable is not None:
    return bool(config.critic.enable)
elif config.algorithm.adv_estimator == "gae":
    return True
else:
    return False
```

这有三个结果：

| 配置                                    | 是否创建 critic | 原因                                  |
| --------------------------------------- | --------------- | ------------------------------------- |
| adv_estimator=grpo，critic.enable=false | 否              | 显式关闭                              |
| adv_estimator=gae，critic.enable=null   | 是              | estimator 触发默认判断                |
| adv_estimator=gae，critic.enable=false  | 否              | 显式值优先，GAE 运行会缺少 value 输入 |

主线 GRPO 使用 critic.enable=false，所以 05 中没有 critic worker。PPO 对照必须把它改成 true，或者删除显式值让 gae 自动启用。

源码入口：

- [need_critic](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/utils.py#L96)
- [main_ppo.main 的配置校验](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/main_ppo.py#L177)
- [critic.yaml](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/config/critic/critic.yaml#L1)

## critic 在资源池中是什么角色

PPOTrainer.\_init_resource_pool_mgr 为 critic 注册 TrainingWorker，并把它映射到 global_pool。本例的资源池仍然是两台机器、每台四张 GPU：

```text
global_pool = [4,4]

每个 Ray worker 进程中可能包含：
  ActorRolloutRefWorker
    ├─ actor TrainingWorker
    └─ reference TrainingWorker
  Critic TrainingWorker
```

create_colocated_worker_cls 将同一资源池中的角色组合到一个底层 Ray actor 进程中，再通过不同的 WorkerGroup 视图暴露 actor、reference 和 critic 方法。共享 GPU allocation 不等于共享模型参数：

```text
actor：     language model + actor optimizer
reference： language model，forward only
critic：    value model + critic optimizer
```

actor 与 critic 的模型和 optimizer 是独立的；它们只是可能使用同一个 Ray actor 进程和同一组 GPU slot。启用 critic 会增加常驻参数、梯度和 optimizer state，是否能够放进现有八卡资源取决于 offload、模型大小、序列长度和实现。配置结构中没有因为“仍是八张卡”就自动消除这部分显存成本。

源码入口：

- [PPOTrainer.\_init_resource_pool_mgr](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/v1/trainer_base.py#L737)
- [PPOTrainer.\_setup 的 critic worker 初始化](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/v1/trainer_base.py#L245)
- [create_colocated_worker_cls](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/single_controller/ray/base.py#L984)

## PPO 的 \_step_once 多了哪两步

V1 \_step_once 的主顺序是：

```text
ReplayBuffer.sample
  -> optional colocated reward
  -> _balance_batch
  -> _compute_old_log_prob
  -> _compute_ref_log_prob
  -> _compute_values
  -> _compute_advantage
  -> _update_critic
  -> _update_actor
```

GRPO 在相同位置是：

```text
ReplayBuffer.sample
  -> reward / balance / old / ref
  -> _compute_advantage
  -> _update_actor
```

\_compute_values 是 critic 的 inference forward，不更新 critic 参数；它只为当前 sampled trajectory 计算 value estimate，并将结果写回原 trajectory keys。\_update_critic 随后使用这些保存的 old values、GAE returns 和 response mask 训练 critic。

这两个阶段的顺序不能交换。GAE 需要 value estimate 作为 baseline；critic update 需要 returns，而 returns 又由 GAE 产生。actor update 最后读取已经写好的 advantages、old_log_probs 和可选 ref_log_prob。

源码入口：

- [PPOTrainer.\_step_once](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/v1/trainer_base.py#L540)
- [PPOTrainer.\_compute_values](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/v1/trainer_base.py#L1630)
- [PPOTrainer.\_update_critic](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/v1/trainer_base.py#L1711)

## values 从哪里来，写回什么形状

\_compute_values 调用：

```python
batch.extra_info.update({
    "compute_loss": False,
    "temperature": rollout.temperature,
})
output = self.critic_wg.infer_batch(batch)
ray.get(output.futures)
```

critic worker 读取与 actor 相同的 input_ids、position_ids 和 response mask，但模型输出不是词表 logits，而是每个序列位置的 scalar value。因为 critic 也需要看到 prompt+response 的完整条件上下文，engine 先产生完整序列长度的 value，再通过与 actor 相同的 response 对齐逻辑取出 response 区域：

以 P0 的第一条示意数据为例：

```text
prompt length       = 6
response length     = 7
full value output   = [1,13] 或对应的 nested row 长度 13
response values     = [7]
```

批量取出后，trainer 通过：

```python
data = tq.kv_batch_get(
    keys=batch.keys,
    partition_id=batch.partition_id,
    select_fields=["values", "response_mask"],
)
data["values"] = response_from_nested(
    data.pop("values"), data["response_mask"]
)
tq.kv_batch_put(keys=batch.keys, fields=data.select("values"))
```

将 response 对齐的 values 写回每条 trajectory key。P0 的四条回答因此拥有四行 value：

```text
P0_0_0 values: [V0, V1, V2, V3, V4, V5, V6]
P0_1_0 values: [W0, W1, W2, W3, W4, W5, W6]
P0_2_0 values: [X0, X1, X2, X3, X4, X5, X6, X7, X8]
P0_3_0 values: [Y0, Y1, Y2, Y3, Y4, Y5, Y6]
```

这些 value 是 critic 在采样时刻的旧估计，将同时被 GAE 读取和 clipped value loss 作为 values 参照。critic update 产生的新预测不会回写成下一轮 actor 的 old values；下一次 trajectory 采样后，trainer 会重新计算 values。

源码入口：

- [\_compute_values](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/v1/trainer_base.py#L1630)
- [response_from_nested](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/workers/utils/padding.py#L194)
- [TrainingWorker.infer_batch](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/workers/engine_workers.py#L112)

## P0 的 reward 怎样变成 GAE

为了手算，先只看 P0_0_0。沿用七个 response 位置，规则 reward 只放在最后一个位置：

```text
token_level_rewards = [0, 0, 0, 0, 0, 0, 1]
old values           = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
response_mask        = [1, 1, 1, 1, 1, 1, 1]
gamma = 1.0
lambda = 1.0
bootstrap value = 0
```

GAE 从最后一个 response token 反向计算。源码中的核心变量是 nextvalues 和 lastgaelam：

```text
t=6: delta = 1 + 0   - 0.8 = 0.2
     A6    = 0.2

t=5: delta = 0 + 0.8 - 0.7 = 0.1
     A5    = 0.1 + A6 = 0.3

t=4: delta = 0 + 0.7 - 0.6 = 0.1
     A4    = 0.4

t=3: delta = 0 + 0.6 - 0.5 = 0.1
     A3    = 0.5

t=2: delta = 0 + 0.5 - 0.4 = 0.1
     A2    = 0.6

t=1: delta = 0 + 0.4 - 0.3 = 0.1
     A1    = 0.7

t=0: delta = 0 + 0.3 - 0.2 = 0.1
     A0    = 0.8
```

因此未 whiten 的 advantage 和 returns 是：

```text
unwhitened advantages = [0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]
returns               = advantages + old values
                       = [1, 1, 1, 1, 1, 1, 1]
```

源码先用未 whiten 的 advantage 计算 returns，再对 advantage 做 masked_whiten。因此写回 TQ 的 returns 不是把 whiten 后的 advantage 再与 values 相加；这两个数组在 PPO 中承担不同用途：

```text
advantages -> actor policy loss
returns    -> critic value loss
```

对整批 512 条 trajectory，GAE 在 padded [512,R_max] 上计算，但 response_mask=0 的 padding 和 observation 不推进 nextvalues / lastgaelam。P0 的四条回答仍然通过 key 保存各自的 values、advantages 和 returns；GAE 不需要读取其他 session 的 reward 来建立 group baseline。

源码入口：

- [compute_gae_advantage_return](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/core_algos.py#L215)
- [compute_advantage 对 estimator 的分派](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/core_algos.py#L150)

## GAE 和 GRPO 为什么使用同一个 reward 字段却得到不同结果

二者都可以从 rm_scores 开始，但它们回答的问题不同：

| 对比项               | GRPO                                         | PPO + GAE                                                 |
| -------------------- | -------------------------------------------- | --------------------------------------------------------- |
| baseline             | 同一 uid 下其他 session 的分数               | 当前 critic 的 values                                     |
| 是否依赖 group       | 是                                           | 否，uid 不参与 GAE 递推                                   |
| 主要输入             | rm_scores、uid、response_mask                | token_level_rewards、values、gamma、lambda、response_mask |
| 输出                 | scalar group advantage 广播到 response token | 每个有效 token 的 advantage 和 returns                    |
| critic               | 不需要                                       | 需要 inference 和 update                                  |
| 对 P0 四条回答的关系 | 四条一起比较，得到 [+a,-a,+a,-a]             | 每条独立按自己的 reward/value 序列计算                    |

这也解释了为什么在 PPO 路径中，即使 rollout.n=4 仍然保留，四条回答也不自动形成 GRPO group。rollout.n 仍然决定每题生成多少样本；是否使用 group-relative advantage 由 estimator 决定。

## critic value loss 怎样更新另一个模型

\_update_critic 给 critic worker 写入与 actor 类似的 mini-batch metadata：

```python
extra_info = {
    "global_batch_size": 32 * rollout.n,
    "mini_batch_size": 32 * rollout.n,
    "epochs": critic.ppo_epochs,
    "dataloader_kwargs": {"shuffle": critic.shuffle},
}
```

critic worker 的 train_mini_batch 在 8 个 DP rank 上将 512 条 key 依次处理成四个全局 mini-batch。每次 value_loss 读取：

```text
vpreds  = current critic 的 value prediction
values  = _compute_values 阶段保存的旧 value
returns = GAE 得到的 target
```

每个 token 先做 clipped value loss：

$$
v_{clip} = \operatorname{clip}(v_{pred}, v_{old}-\epsilon_v, v_{old}+\epsilon_v)
$$

$$
L_v = \frac{1}{2}\max\left((v_{pred}-R)^2,(v_{clip}-R)^2\right).
$$

本例 cliprange_value=0.5。value_loss 同样使用 response_mask，并把 dp_size、全局 token 数和 global_batch_size 传入 agg_loss，因此 critic 的 micro-batch 切分也不会改变全局 loss scale。

critic 完成一次 mini-batch 的 optimizer step 后，actor 才进入对应的 \_update_actor。所以 PPO 一次 \_step_once 至少包含：

```text
critic values inference
  -> GAE
  -> critic optimizer updates
  -> actor optimizer updates
```

critic 参数不会同步给 rollout。rollout 只需要 actor 的生成权重；critic 仅存在于训练 worker 中，用来为后续 batch 计算 value baseline。

源码入口：

- [value_loss](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/workers/utils/losses.py#L147)
- [compute_value_loss](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/core_algos.py#L2125)
- [PPOTrainer.\_update_critic](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/v1/trainer_base.py#L1711)

## P0 在两条路径中到底改变了什么

用同一批 P0 观察字段最容易看清差异：

```text
共同部分：
  P0_0_0 ... P0_3_0
  prompts / responses / input_ids / position_ids
  response_mask / loss_mask / rm_scores
  rollout_log_probs / old_log_probs / ref_log_prob

GRPO 追加：
  uid 分组 -> group scores -> advantages/returns
  actor update

PPO 追加：
  values inference -> values
  GAE -> advantages + returns
  critic update
  actor update
```

actor 最终依旧使用相同的 PPO ratio、clipping、reference KL 和 token normalization。换 estimator 不会改变已生成的 token，也不会让 rollout 重新生成一份“PPO 专用答案”。变化集中在 reward 到 advantage 之间，以及 actor update 之前新增的 critic 路径。

## 这一条分支的边界

本页只切换 adv_estimator=gae 并启用 critic，保留单轮、rule reward、FSDP、静态 micro-batch 和同步 weight sync。真实运行时还需要为 critic 准备独立模型配置、checkpoint 和显存预算；本文的 values 与 GAE 数值是教学推演，不是 GPU trace。

gae 只是 V1 支持的多个 estimator 之一。reinforce_plus_plus、RLOO、DAPO 等路径会复用部分字段协议，却可能使用不同 baseline、过滤或归一化。它们适合在固定住 GRPO/PPO 两条基本分支后单独比较。

下一篇可沿着 [[projects/verl-source-reading/10-async-trainer-and-off-policy|10 Async Trainer and Off-policy]] 继续：在 sync 中，P0 的 trajectory 在 actor update 后才迎来新权重；async 会让生成跨越多个 actor version，需要重新理解 global_steps、staleness 和 rollout correction。
