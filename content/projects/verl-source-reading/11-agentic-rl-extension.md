---
title: 11 Agentic RL Extension
created: 2026-09-02
published: 2026-09-02
modified: 2026-11-30
type: project
status: growing
tags:
  - projects
  - source-reading
  - verl
  - agentic-rl
  - tool-use
---

前面的单轮 rollout 可以把一次模型调用看成一条 response：模型收到 prompt，生成回答，回答被评分，然后进入训练。Agentic RL 把中间的环境交互放进了同一条 trajectory：模型先生成 tool call，工具返回 observation，模型再基于新的上下文生成下一段回答。训练端最后仍然看到一条 `responses` 向量，但这条向量已经混合了模型生成 token 和工具产生 token；真正决定 policy loss 的，不再是“response 区域的所有位置”，而是其中 `response_mask=1` 的模型动作位置。

本节沿用第 10 节的 async 语义和 P0 数学题，构造一个教学用的计算器工具：

```text
user       盒中有3袋铅笔，每袋4支，一共多少支？请把最终答案写在 #### 后面。
assistant  调用 calculator，参数 {"expression": "3 * 4"}
tool       12
assistant  3 × 4 = 12。#### 12
```

计算器名称、schema 和返回文本只是缩尺示意；源码快照没有因为这篇文章而新增工具，也没有执行真实的多机工具训练。固定 revision 仍是 [`5b79827b04cee6e4b7b5ff737e047f1d72d50433`](https://github.com/process-cxr/verl-upstream/tree/5b79827b04cee6e4b7b5ff737e047f1d72d50433)。如果要进入这条路径，需要让样本选择 `agent_name=tool_agent`、准备工具配置和对应的 tool parser；主线默认配置的 `default_agent_loop` 仍是 `single_turn_agent`。[`rollout.yaml` 的 multi-turn 和 agent 配置](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/config/rollout/rollout.yaml#L176-L250)

## 先区分四个对象：prompt、session、turn 和 trajectory

对 P0 仍然执行 `rollout.n=4`，因此外层 group 结构没有改变：

```text
P0 prompt group
  ├─ session 0 → P0_0_0
  ├─ session 1 → P0_1_0
  ├─ session 2 → P0_2_0
  └─ session 3 → P0_3_0
```

本节只把 session 0 改成多轮工具交互。`session` 是一次独立采样尝试，`turn` 是这次尝试中的一次 assistant 或 tool 交互，`trajectory` 是 session 最后交给训练端的完整 token 序列。一次 session 可以有两个 assistant turn，却通常仍然只产生一条 `AgentLoopOutput` 和一个 trajectory key `P0_0_0`。

这三个尺度在源码中由不同对象承载：

| 尺度         | 主要对象                                        | 本例中的内容                                            |
| ------------ | ----------------------------------------------- | ------------------------------------------------------- |
| prompt group | `uid` 与 `ReplayBuffer` 的 group 状态           | P0 的四个 session 要一起完成后才能变成 `finished`       |
| session      | `AgentData`、`request_id`、一个 agent loop task | P0 的 session 0，包含两次模型生成和一次工具执行         |
| trajectory   | `AgentLoopOutput` / TQ key                      | `P0_0_0`，包含初始 prompt 后的全部 assistant/tool token |

`rollout.n=4` 仍然意味着每题最多四个 session；它不意味着每个 session 只调用一次模型，也不意味着一个工具调用会产生一个额外的 TQ trajectory。

## 训练入口怎样把一个样本交给 ToolAgentLoop

V1 的 AgentLoopManager 先为每个 worker 加载工具和 agent loop 配置。工具配置可以来自 `multi_turn.tool_config_path` 中的有状态 `BaseTool`，也可以来自 `function_tool_path` 中的无状态 `FunctionTool`；加载发生在 worker 初始化阶段，不是每个 token 都重新加载。[`AgentLoopManager.__init__()`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/experimental/agent_loop/agent_loop.py#L470-L510)

每个输入样本在 `generate_sequences()` 中获得自己的 `trajectory_info`，其中包含 trainer step、dataset index、组内 rollout 序号和 `validate` 标记。`agent_name` 来自样本的非张量字段；如果样本没有这个字段，manager 才使用 `rollout.agent.default_agent_loop`。[`AgentLoopManager.generate_sequences()`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/experimental/agent_loop/agent_loop.py#L537-L665) [`get_trajectory_info()`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/experimental/agent_loop/agent_loop.py#L1120-L1139)

对 P0_0，调用关系可以缩成：

```text
PPOTrainer._submit_batch_to_rollout
  → AgentLoopManagerTQ / AgentLoopManager
    → AgentLoopWorker._run_agent_loop
      → registry["tool_agent"]
        → ToolAgentLoop.run
          → LLM server generate（第 1 个 assistant turn）
          → tool.call / tool.execute
          → LLM server generate（第 2 个 assistant turn）
      → _agent_loop_postprocess
        → reward / teacher log-prob（按配置）
        → padding、position ids、TQ 写回
```

这里的 agent loop 是 rollout runtime 的控制器。它决定何时再次调用模型、何时执行工具、何时结束 session；trainer 仍然只在 trajectory 写入并且 group 达到 terminal 状态后消费它。AgentLoop 的异步 task 和第 10 节的 `ReplayBufferAsync` 是两个层次：前者负责运行 session，后者负责决定训练端什么时候取走已经完成的 group。

## ToolAgentLoop 的状态机

`ToolAgentLoop.run()` 用 `AgentData` 保存整条 session 的可变状态，然后在四个状态之间循环：[`AgentState`、`AgentData` 与 `run()`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/experimental/agent_loop/tool_agent_loop.py#L48-L209)

```mermaid
flowchart TD
    A[PENDING\n构造初始 prompt tokens] --> B[GENERATING\n调用 LLM server]
    B --> C{解析本轮 token\n是否有 tool call?}
    C -- 否 --> D[TERMINATED\n生成 AgentLoopOutput]
    C -- 是 --> E[PROCESSING_TOOLS\n并发执行工具]
    E --> F[追加 tool observation\n更新 token/mask/log-prob]
    F --> B
```

### PENDING：工具 schema 进入初始上下文

`_handle_pending_state()` 将原始 `messages`、当前样本可见的 tool schemas 和多模态输入交给 `ct_build_initial_tokens()`。如果样本的 `extra_info.tool_selection` 指定了工具，ToolAgentLoop 会从 worker 已加载的全局工具中筛选出子集；模型看到的 schema 和后续 parser 使用的 active tools 是同一个筛选结果。[`_handle_pending_state()`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/experimental/agent_loop/tool_agent_loop.py#L211-L225)

因此工具任务的初始 prompt 不再只是 P0 的题目文本，还包括 chat template 生成的工具描述和 generation prompt。文章中的 `prompt length=6` 仅用于后面手算 token 位置，不能当成加入 schema 后的真实 Qwen tokenizer 长度。

### GENERATING：一次 turn 是一次 server 请求

进入生成状态时，ToolAgentLoop 将 parser 要求的 stop token 合并到 sampling 参数，防止模型生成完一个完整 tool call 后继续无边界地生成。之后把当前 `agent_data.prompt_ids` 交给 `server_manager.generate()`。[`_handle_generating_state()`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/experimental/agent_loop/tool_agent_loop.py#L227-L300)

`agent_data.prompt_ids` 在第一次调用时是初始 prompt；工具循环回来后，它已经包含：

```text
初始 prompt
  + 之前的 assistant tool-call tokens
  + tool role / observation tokens
  + 下一轮 assistant generation prompt
```

所以第二次生成不是从一个新的短 prompt 开始，而是在上一轮上下文上继续生成。一个 session 使用同一个 `request_id`，便于 server manager 做 sticky routing；但每个 turn 仍然是一次独立的 server generate 请求。第 10 节的 `FullyAsyncLLMServerClient` 还会在请求被 abort 后保留已生成 prefix，并把恢复请求的版本信息合并到同一个 output 中。

模型返回 `TokenOutput` 后，代码先把本轮 assistant token 合并进 runtime token stream，再检查 response 长度、assistant turn 上限和 user turn 上限，最后才解析本轮 token 中的 tool call。这个顺序意味着：如果本轮输出已经把长度或 turn 上限耗尽，代码可能直接结束 session，根本不会执行看起来像 tool call 的文本。

### PROCESSING_TOOLS：工具是环境步骤，不是 policy forward

解析出的 tool calls 只取前 `max_parallel_calls` 个来执行。当前默认值是 1；超出的调用不会自动排队等待下一轮。执行任务通过 `asyncio.gather()` 并发等待，返回顺序与被选中的 tool call 顺序对应。[`_handle_processing_tools_state()`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/experimental/agent_loop/tool_agent_loop.py#L302-L403)

工具有两种调用契约：

| 工具            | 调用路径                                                         | 状态与 reward                                          |
| --------------- | ---------------------------------------------------------------- | ------------------------------------------------------ |
| `FunctionTool`  | 直接 `await tool.call(tool_args)`                                | 无 `create/release` 生命周期；适合无状态函数           |
| `BaseTool` 子类 | `create → execute(instance_id, tool_args, agent_data) → release` | 可以持有每条 trajectory 的实例状态，并读取 `AgentData` |

`_call_tool()` 会先验证工具名，再用 `json.loads()` 解析参数。未知工具、非法 JSON 和大多数执行异常会变成一条文本错误 `ToolResponse`，并返回 `tool_reward=0.0`；它们通常不会立刻把外层 prompt 标记为 `failure`，下一轮模型仍可能看到错误 observation 并继续生成。[`_call_tool()`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/experimental/agent_loop/tool_agent_loop.py#L435-L510)

工具返回值随后变成 `role="tool"` 的 message，并保留 `tool_call_id`。文本 observation、工具 role 标记和必要的模板边界 token 都要追加到 runtime token stream；tool reward 只追加到 `agent_data.tool_rewards`，并不会在这里自动变成训练端的 `rm_scores`。

## 一条多轮 trajectory 的 token 和 mask

为了把数据形状说清楚，使用一组独立的教学符号：初始 prompt 仍画成 6 个 token；第一段 assistant tool call 画成 3 个 token；工具消息及其模板边界画成 2 个 token；最终 assistant answer 画成 7 个 token。实际 token 数由工具 schema、chat template 和 tokenizer 决定。

```text
prompt             = 6
assistant call     = 3
tool observation   = 2
final answer       = 7

response length    = 3 + 2 + 7 = 12
full input length  = 6 + 12 = 18
```

从初始 prompt 到最终 response，累计序列是：

```text
input_ids:
  p0 p1 p2 p3 p4 p5 | a0 a1 a2 | o0 o1 | b0 b1 b2 b3 b4 b5 b6

responses（去掉初始 prompt 后）:
                         a0 a1 a2 | o0 o1 | b0 b1 b2 b3 b4 b5 b6

attention_mask:
                         1  1  1  |  1  1 | 1  1  1  1  1  1  1

response_mask:
                         1  1  1  |  0  0 | 1  1  1  1  1  1  1

rollout_log_probs:
                         ℓa0 ℓa1 ℓa2 | 0  0 | ℓb0 ℓb1 ℓb2 ℓb3 ℓb4 ℓb5 ℓb6
```

这里有三个不同含义：

- `attention_mask` 表示 token 是否是有效上下文，模型需要看到 observation，所以 `o0,o1` 为 1；
- `response_mask` 表示该位置是否由语言模型生成并参与 policy loss，工具 observation 为 0；
- `rollout_log_probs` 与 `response_mask` 对齐，工具位置用 0 作为占位，不表示工具 token 的概率是 1。

如果响应上限设置为 16，后处理会得到 `responses [1,16]`、`response_mask [1,16]`、`attention_mask [1,22]` 和 `input_ids [1,22]`：前 12 个 response 位置有效，后 4 个是右侧 padding。`position_ids` 对真实 token 递增，padding 位置由后处理逻辑置为相应的无效位置。这里的 `[1,16]` 是内部 padded batch 的教学形状，不是 TQ 变长字段的存储形状。

## Continuous Token 为什么是多轮路径的核心

工具返回后，messages 列表发生了变化，但已经生成的 assistant token 和它们的 log-prob 不能被重新 tokenization 随意改写。verl 用 Continuous Token builder 只编码追加的非 assistant 消息，再把新增 token 合并到已有 runtime prefix；`align_response_metadata()` 对同一次 merge 同步调整 mask 和 log-prob。[`ct_merge_non_assistant_msg()` 与 `ct_merge_assistant_token()`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/experimental/agent_loop/agent_loop.py#L315-L405) [`align_response_metadata()`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/utils/tokenizer/continuous_token.py#L333-L387)

可以把一次 merge 理解成下面的规则：

```text
追加 assistant token:
  token_ids      追加模型输出
  response_mask  追加 1
  log-probs      追加对应的 rollout log-prob

追加 tool/user/system token:
  token_ids      追加环境/模板 token
  response_mask  追加 0
  log-probs      追加 0

模板边界修正:
  删除或插入 prefix 边界 token
  同时删除或插入对应的 mask/log-prob 元数据
```

Qwen builder 是一个具体例子：模型输出可能停在 `<|im_end|>`，而 chat template 在下一条非 assistant 消息前需要 `<|im_end|>\n`。builder 会插入缺少的换行 token，并把它的 mask 和 log-prob 设为 0。[`QwenContinuousTokenBuilder`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/utils/tokenizer/continuous_token.py#L470-L500)

因此，observation 区域不等于工具返回文本本身。它可能包含 tool role 标记、调用关联字段、分隔符、generation prompt，以及模型专用的边界修正。mask 必须来自 builder 的 merge 结果，不能靠自然语言字符串长度手工切分。

## `ToolAgentLoop.run()` 最后怎样切出 prompt 和 response

循环结束时，`agent_data.prompt_ids` 是“初始 prompt + 所有后续 assistant/tool token”的完整 runtime 序列，而 `agent_data.response_mask` 的长度对应初始 prompt 之后的累计 response 区域。代码按这个长度做切分：

```python
response_ids = agent_data.prompt_ids[-len(agent_data.response_mask):]
prompt_ids = agent_data.prompt_ids[:-len(agent_data.response_mask)]
```

所以最终 `AgentLoopOutput` 的 `prompt_ids` 只代表初始上下文，`response_ids` 则包含所有 assistant 和 observation token；历史 assistant/tool 消息不会重新变成新的 prompt 字段。`response_mask` 和可选的 `response_logprobs` 与 `response_ids` 等长。[`ToolAgentLoop.run()` 的 output finalize](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/experimental/agent_loop/tool_agent_loop.py#L179-L209)

`AgentLoopOutput` 的字段契约也明确写了这一点：`response_ids` 包含 LLM 生成 token 和 tool response token，`response_mask` 只在 LLM 生成 token 上为 1。[`AgentLoopOutput` 与 `as_dict()`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/experimental/agent_loop/agent_loop.py#L88-L158)

## 从 list 到 padded batch，再到 TransferQueue

### AgentLoopManager 的 padded batch

每条 `_InternalAgentLoopOutput` 在 postprocess 中被补齐：prompt 左 padding，response 右 padding；`response_mask` 先右 padding，再与 response 的 attention mask 相乘；最后拼出 `input_ids = prompt + response` 和对应 `position_ids`。[`_agent_loop_postprocess()`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/experimental/agent_loop/agent_loop.py#L698-L836)

对上面的单条教学样本，若 `prompt_length=6`、`response_length=16`，内部张量大致为：

| 字段             | 形状                        | 有效内容                                  |
| ---------------- | --------------------------- | ----------------------------------------- |
| `prompt_ids`     | `[1,6]`                     | 6 个初始 prompt token                     |
| `responses`      | `[1,16]`                    | 12 个 assistant/tool token + 4 个 padding |
| `response_mask`  | `[1,16]`                    | `1,1,1,0,0,1×7,0×4`                       |
| `input_ids`      | `[1,22]`                    | prompt 与 response 拼接                   |
| `attention_mask` | `[1,22]`                    | 22 个位置中 18 个真实 token               |
| `position_ids`   | `[1,22]` 或模型相关多维形状 | 由 attention 和多模态输入计算             |

这里的 `response_mask` 会决定后续 actor loss 的有效位置，`attention_mask` 会决定模型 forward 的上下文位置；二者不能互换。

### TQ 写回的字段和 tag

V1 的 `AgentLoopWorkerTQ._agent_loop_postprocess()` 将 `AgentLoopOutput.as_dict()` 的 `prompts`、`responses`、`response_mask` 写入 fields，再补充 `input_ids`、`position_ids`、`loss_mask` 和可选的 multimodal inputs。`loss_mask` 当前直接复用 `response_mask`；TQ 写回并不等于把一个完整 padded attention mask 字段写进去。[`_agent_loop_postprocess()`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/v1/agent_loop_tq.py#L150-L227)

P0_0 的一条 TQ 记录可以理解为：

```text
key = P0_0_0

fields:
  prompts          int64 [prompt_len]
  responses        int64 [response_len]       # assistant + tool tokens
  response_mask    int64 [response_len]
  loss_mask        int64 [response_len]
  input_ids        int64 [prompt_len + response_len]
  position_ids     int64 / model-specific shape
  rollout_log_probs  float32 [response_len]   # calculate_log_probs=True 时
  rm_scores        float32 [response_len]    # reward 已经得到时
  extra_fields     dict                       # reward、tool、version 等

tag:
  status           = success
  prompt_len       = 初始 prompt 的有效长度
  response_len     = assistant + tool token 总长度
  seq_len          = prompt_len + response_len
  global_steps     = prompt 被提交时的 trainer step
  min_global_steps / max_global_steps = 多次 server generate 的版本范围
```

变长 response 在 TQ 中按 key 保存；后续 trainer 读取一批 trajectory 时，才可能把它们转换成 nested 或 padded tensor。工具 observation 增加的是 response 总长度，但不增加 `response_mask.sum()`；这会同时影响长度平衡和有效 loss token 数。

## reward 的两个入口：工具 reward 和任务 reward

工具执行得到的 `tool_reward` 与最终任务 reward 是两个不同字段。ToolAgentLoop 将它们累积在 `agent_data.tool_rewards`，最终放入 `output.extra_fields`；它没有在工具函数返回时直接设置 `output.reward_score`。[`ToolAgentLoop.run()` 的 extra fields](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/experimental/agent_loop/tool_agent_loop.py#L190-L209)

随后 `_agent_loop_postprocess()` 调用 `_compute_score()`。如果启用了异步 reward worker，reward loop 会收到 prompt、response、attention mask、`tool_extra_fields` 和其他样本字段；NaiveRewardManager 会把 `tool_extra_fields` 合并进传给 `compute_score` 的 `extra_info`。自定义 reward 函数可以据此把工具成功、工具耗时、无效调用惩罚和最终答案正确率组合起来。[`_compute_score()`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/experimental/agent_loop/agent_loop.py#L937-L999) [`NaiveRewardManager.run_single()`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/experimental/reward_loop/reward_manager/naive.py#L34-L99)

这解释了三个常见情况：

```text
工具返回 12，最终答案 12  → tool reward 和任务 reward 都可能为正
工具执行失败，模型自行算出 12 → tool reward 可为 0，但任务 reward 可为 1
工具返回 12，模型最终写 16 → tool reward 可为正，但任务 reward 可为 0
```

如果 reward worker 没有在 rollout 阶段提供，trainer 也可以在取出 batch 后通过 colocated reward model 重新评分；工具字段必须已经保留在 trajectory 的 extra fields 中。无论哪条路径，只有最终写回的 `reward_score` 才会自动进入 `rm_scores`。

## 标量 reward 怎样影响多轮 token

`AgentLoopOutput.as_dict()` 发现 `reward_score` 后，会创建与 `response_mask` 等长的 `rm_scores`，并把标量放在最后一个 response 位置。这个操作使用的是 `rm_scores[-1]`，不是搜索最后一个 `response_mask=1` 的位置。[`AgentLoopOutput.as_dict()` 的 reward 部分](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/experimental/agent_loop/agent_loop.py#L114-L158)

对正常完成的 P0_0，最终答案是最后一段，所以教学上可以写成：

```text
response_mask = [1,1,1,0,0,1,1,1,1,1,1,1]
rm_scores     = [0,0,0,0,0,0,0,0,0,0,0,1]
```

但如果 response length 在 tool observation 刚追加后就达到上限，最后一个 response token 可能是 observation。此时源码仍然会把 reward 放在向量末尾，而不是自动移动到最后一个 policy token。阅读或调试 agentic rollout 时，必须同时打印 `responses`、`response_mask` 和 `rm_scores`，不能只看 reward 数值。

GRPO 的 group 计算仍然按 `uid` 组织。V1 的 `compute_advantage_for_multi_trajectories()` 会为每个 `{uid}_{session_id}` 选择 session 的最终 output；如果一个 agent loop 返回多个 output，则按 output index 选择最后一条，再把得到的 session score scatter 回同一 session 的其他 output。对默认 ToolAgentLoop 的单 output session，这一步退化为每个 session 一行。[`compute_advantage_for_multi_trajectories()`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/v1/utils.py#L148-L216)

接着 GRPO score 会乘以每条 trajectory 的 `response_mask`，因此 assistant call 和最终 answer 得到同一个 session-level advantage，tool observation 得到 0：

```text
session advantage = A
advantages = [A,A,A,0,0,A,A,A,A,A,A,A]
```

这是一种 outcome-level credit assignment。它表达“这条完整 trajectory 的结果好不好”，不表达“哪一个 tool call 造成了结果”。如果想让不同 turn 获得不同信号，需要自定义 token-level rewards 或 advantage estimator；仅增加 `tool_rewards` 字段不会自动改变 actor loss。

## 需要 turn-level credit 时，代码里还有什么路径

源码注册了 `optimal_token_baseline` 和 `tir_optimal_token_baseline` 两类更细的 advantage estimator。后者按每个 response position 计算 reward-to-go 和累计 path-variance proxy，而不是把一个 group 的同一标量简单广播到所有有效 token。[`compute_multi_turn_optimal_token_baseline_advantage()`](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/core_algos.py#L990-L1121)

这条路径需要额外的 `sum_pi_squared`，并要求 actor 在 forward 时开启 `calculate_sum_pi_squared=True`；它不是 `multi_turn.enable=true` 后自动启用的默认行为。旧 trainer 的 advantage 组装逻辑会检查该字段是否存在，再将它传给 estimator。[`ray_trainer.py` 的 sum-pi-squared 接线](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/ray_trainer.py#L250-L275) 因此，当前 V1 主线使用普通 GRPO 时，应把“多轮 trajectory”与“逐 token baseline”分开理解：前者改变数据和 mask，后者改变 advantage 算法和所需模型输出。

## 长度上限和截断在哪些阶段生效

多轮样本的长度同时受到配置、server 请求和 Continuous Token 合并的影响：

| 位置               | 源码行为                                                                                          | 对 P0_0 的影响                                          |
| ------------------ | ------------------------------------------------------------------------------------------------- | ------------------------------------------------------- |
| 初始文本 prompt    | text prompt 超长时左截断；多模态超长则报错，避免破坏 placeholder 对齐                             | 可能丢掉题目前缀，或直接无法启动                        |
| 单次 LLM generate  | server 按当前上下文和采样参数生成一段 assistant token                                             | 每一轮都有一次自己的生成结果和 log-prob                 |
| assistant merge 后 | 先追加 token，再检查 `response_length` 和 turn 上限，超限时不再解析 tool call                     | 可能把工具格式文本当作最终输出                          |
| tool response 文本 | `_call_tool()` 按字符长度截断，支持 left/middle/right                                             | 不是 tokenizer token 数，也不保证语义完整               |
| tool merge 后      | 若新的 `response_mask` 长度达到上限，返回 `TERMINATED`，且不会把这次 merge 结果赋回 runtime state | 工具已经执行，但最终 token 序列可能不含完整 observation |
| final output       | response、mask、log-prob 统一切到 `response_length`                                               | 字段长度一致，但语义可能已被截断                        |

尤其要注意 tool merge 的边界：代码先生成 `merge_result`，检查 `len(response_mask) >= self.response_length`，只有未超限时才把 `merge_result.token_ids` 和 mask 写回 `agent_data`。[`_handle_processing_tools_state()` 的长度检查](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/experimental/agent_loop/tool_agent_loop.py#L370-L403)

`max_tool_response_length=256` 也是字符截断，不是 256 个模型 token；截断提示本身还会占用字符。`max_parallel_calls`、`max_assistant_turns`、`max_user_turns` 和 `response_length` 分别限制不同的资源，不能合并成一个“最大轮数”参数。

## async 下，多轮 trajectory 的 policy version 怎样延续

一条多轮 trajectory 可能经历多次 server generate，因此第 10 节的 version metadata 在这里变得更具体：

```text
s=1: 初始 prompt 用 θ1 生成 tool call
s=1: 工具执行，trainer 可能在其他 group 上完成 actor update
s=2: 同一个 session 的下一次 generate 使用 θ2
s=2: 生成最终答案，trajectory 完成

min_global_steps = 1
max_global_steps = 2
response_mask 中的 1 来自 θ1 和 θ2 两段 assistant generation
response_mask 中的 0 来自工具 observation 和模板边界
```

`ToolAgentLoop._handle_generating_state()` 第一次收到 server output 时复制完整的 `extra_fields`；后续 turn 只更新更大的 `max_global_steps`，并累加 speculative decoding 统计。因此一条多轮 trajectory 的最小版本通常来自第一段模型生成，最大版本来自最后一段模型生成。[`_handle_generating_state()` 的 version 合并](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/experimental/agent_loop/tool_agent_loop.py#L247-L263)

工具执行本身不使用 policy 权重，但它占用 wall-clock 时间；工具较慢时，下一次模型请求更容易落在新的 rollout version。若此时 `colocate_async` 发生 abort/resume，FullyAsync client 还可能把同一个 turn 的生成拆成多次 server attempt。最终写入 TQ 的 trajectory 仍是一行，但 `min_global_steps/max_global_steps` 和 `rollout_log_probs` 必须与累计 response 顺序对齐。

这也是 agentic RL 中不能只记录最后回答文本的原因：要判断一条轨迹是否 off-policy，至少要同时看 prompt age、trajectory version span、每个 assistant 段的 log-prob 是否存在，以及 observation 位置是否被 mask 掉。

## 工具失败、资源失败和 group failure 不是一回事

工具层的异常通常被 `_call_tool()` 转成错误 observation，session 仍可继续；session 层的未捕获异常才可能使 `_run_prompt()` 将整个 prompt group 标为 `failure`；group 层的 failure 由 ReplayBuffer 决定是否保留、淘汰或补发。三者不要混用：

```text
未知工具 / JSON 错误 / execute 异常
  → ToolResponse(error text), tool_reward=0
  → 仍可能生成最终答案

agent loop task 异常传播
  → session task error
  → group status = failure（等所有 sibling settle 后写入）

async ReplayBuffer 看到 failure group
  → 按第 10 节的 sampler 策略清理并 refill
```

多模态工具还有明确边界：工具返回图片时需要 processor 和兼容的 VL builder；当前 `ToolAgentLoop` 对工具返回 video 显式抛出 `NotImplementedError`。模型支持多模态输入，不等于任意工具输出媒体都已经支持。[`_handle_processing_tools_state()` 的多模态分支](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/experimental/agent_loop/tool_agent_loop.py#L315-L375)

## validation 复用 agent loop，但不进入 actor update

验证阶段可以使用同一个 `ToolAgentLoop`。`AgentLoopWorker` 会将 `validate=True` 传入 trajectory info，使用 `rollout.val_kwargs` 的采样参数和验证侧的 `n`，最终写入 `val` partition。工具 schema、Continuous Token、observation mask 和 reward manager 语义仍然存在；区别在于后续读取路径是 validation metrics 汇总，不是训练 batch 的 advantage 和 backward。[`AgentLoopWorker.generate_sequences()` 的 validation 分支](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/experimental/agent_loop/agent_loop.py#L537-L629)

因此一条带 tool 的输出不能仅凭“有 `responses` 和 `response_mask`”判断用途，还要看 `validate`、TQ partition 和调用者。训练和验证共享数据契约，但不共享参数更新路径。

## 从本节回到完整训练链

把 P0_0 从开始到结束压缩成一条可核对的链：

```text
数据集 raw_prompt + agent_name=tool_agent
  → ToolAgentLoop.run 创建 AgentData
  → PENDING 用题目 + tool schema 构造 prompt_ids
  → GENERATING 生成 assistant tool call，mask=1
  → PROCESSING_TOOLS 执行 calculator，追加 observation，mask=0
  → GENERATING 基于完整上下文生成最终答案，mask=1
  → AgentLoopOutput.response_ids = assistant + observation + assistant
  → postprocess 生成 input_ids / position_ids / response_mask
  → reward manager 读取最终 response 和 tool_extra_fields
  → TQ 写入 P0_0_0 与 version tags
  → ReplayBuffer 等待 P0 的四个 session 完成
  → trainer 读取 rm_scores、mask、log-probs
  → GRPO 按 uid 比较四个 session，advantage 只作用于 mask=1 的 token
  → actor loss 训练 assistant token，observation 只作为上下文
```

这条链与单轮路径的共同部分仍然是 reward、group、advantage、worker 和 actor update；真正变化的是 rollout runtime：一条 trajectory 有多个模型调用，环境 token 进入 context 却不成为 policy action，mask、log-prob、长度和 version metadata 必须在每次 turn merge 时一起维护。第 12 节的 OPD/MOPD 会在此基础上再加入 teacher token-level supervision；届时要继续区分学生的 `response_mask`、教师的 `teacher_ids/teacher_logprobs`，以及工具 observation 的非 policy 位置。

## 源码入口

- [AgentLoopOutput and AgentLoopBase](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/experimental/agent_loop/agent_loop.py)
- [ToolAgentLoop](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/experimental/agent_loop/tool_agent_loop.py)
- [Continuous Token builder](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/utils/tokenizer/continuous_token.py)
- [AgentLoop TransferQueue adapter](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/v1/agent_loop_tq.py)
- [V1 advantage grouping](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/v1/utils.py)
- [Naive reward manager](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/experimental/reward_loop/reward_manager/naive.py)
- [Multi-turn optimal token baseline](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/core_algos.py#L990-L1121)
- [V1 async trainer](https://github.com/process-cxr/verl-upstream/blob/5b79827b04cee6e4b7b5ff737e047f1d72d50433/verl/trainer/ppo/v1/trainer_base.py)
