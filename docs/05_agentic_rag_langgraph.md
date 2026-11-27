# 第 5 章深度手册：基于 LangGraph 的 Agentic RAG 架构与工程实践

> 本章配套实战 Notebook：
> - `notebooks/05_agentic_rag_langgraph/05_1_langgraph_and_tool_rag.ipynb`
> - `notebooks/05_agentic_rag_langgraph/05_2_crag_corrective_rag.ipynb`
> - `notebooks/05_agentic_rag_langgraph/05_3_self_rag_and_adaptive_rag.ipynb`

---

## 一、Static Modular RAG vs Agentic RAG：什么时候该用，什么时候不该用？

把 RAG 变成“智能体（Agent）”听起来很酷，但在工程上**千万不要滥用**：

| 维度 | Static Modular RAG（静态流水线） | Agentic RAG（LangGraph 状态机） |
| :--- | :--- | :--- |
| **执行路径** | 固定单向 DAG：`Query → Retrieve → Rerank → Generate` | 带条件分支与**循环（Cycle）**的动态状态图 |
| **端到端延迟** | **稳定可控（1~3 秒）** | 波动较大（多轮检索/反思可能达 **5~15 秒**） |
| **Token 成本** | 低且可预测 | 较高（每次审查/改写/自检都要调 LLM） |
| **最擅长场景** | 单点事实问答、政策查询、明确错误码排查 | **多跳跨库推理、模糊问题自动纠错重搜、高风险场景幻觉自检、闲聊/检索分流** |
| **何时不该上** | —— | 延迟预算极紧（<1.5s）的简单 FAQ 客服，强上 Agentic 属于杀鸡用牛刀 |

> **最佳实践**：先用第 1~4 章把静态底座打扎实，再用 **Adaptive RAG** 只对真正复杂的 20% 长尾问题走多步循环，其余 80% 简单问题走单步甚至直答！

---

## 二、LangGraph 1.x 核心原语速览

LangChain 1.0 之后，高层 `create_agent` 底层也是运行在 LangGraph 运行时之上的。掌握自定义 `StateGraph` 只需理解 4 个核心概念：
1. **`State`（状态字典）**：所有节点共享的数据结构（如 `question`, `documents`, `generation`, `retry_count`, `messages`），配合 `Annotated[..., add_messages]` 自动追加对话消息。
2. **`Node`（节点）**：普通 Python 函数，输入当前 `State`，返回要更新的字段字典。
3. **`Edge` & `Conditional Edge`（边与条件边）**：决定执行完一个节点后，是直接走向下一个节点，还是根据状态判断分支（例如“相关性不通过 → 改写重搜”或“通过 → 生成”）。
4. **`Checkpointer`（如 `MemorySaver`）**：按 `thread_id` 自动持久化每次对话和节点状态，原生支持多轮记忆与断点恢复。

---

## 三、三大经典 Agentic RAG 状态流转图解

### 1. CRAG（Corrective RAG，纠错检索）
重点在**“生成前把关”**：
```text
[START] ──▶ [retrieve] ──▶ [grade_documents]
                                │
        ┌───────────────────────┴───────────────────────┐
        ▼ (存在相关片段)                                ▼ (全部不相关 & retry < 2)
   [generate] ──▶ [END]                           [rewrite_query] ──┐
                                                        ▲           │
        (若 retry >= 2 仍无结果 ──▶ [fallback_abstain]) ◀┴───────────┘
```
*(注：如果业务允许联网，在 `rewrite_query` 多次仍失败时，`fallback` 节点通常可以接入 Web Search 兜底；在纯内网/私有知识库场景则直接执行安全拒答。)*

### 2. Self-RAG（自反思检索）
重点在**“生成后自检”**，不仅查检索结果是否相关，还要在生成答案后检查两件事：
1. **Hallucination Grader（忠实度/幻觉审查）**：生成的内容是不是全部严格被检索资料支撑？（没被支撑 → 重新生成！）
2. **Answer Grader（有效性审查）**：虽然没幻觉，但到底有没有真正回答用户问题？（答偏了 → 改写 Query 重新检索！）

### 3. Adaptive RAG（自适应路由）
把上面所有模式统一起来做成本与效果最优解：
```text
[START] ──▶ [route_query]
               ├── 闲聊 / 通用常识 ──────▶ [direct_answer] ──▶ [END]
               ├── 明确单点业务问答 ─────▶ [single_step_rag] ──▶ [END]
               └── 复杂多跳 / 模糊推理 ──▶ [crag_or_agentic_loop] ──▶ [END]
```

---

## 四、Agentic RAG 工程防坑 4 条铁律

1. **必须设置硬性循环熔断（`max_retries` / `recursion_limit`）**：一旦出现冷门或无解问题，如果不限制重试次数，Agent 会陷入“改写 → 检索 → 不相关 → 再改写”的死循环烧光 Token！
2. **大小模型分层（Model Tiering）**：`grade_documents`、`route_query`、`grade_hallucination` 这类二分类/打分节点，用轻量快速的模型（如 `deepseek-chat` / `gpt-4o-mini` / `qwen-plus`）就能做得很好；把更强的推理模型留给最终 `generate`。
3. **结构化输出一定要带兜底**：不同 OpenAI 兼容供应商对 `with_structured_output()` 支持程度不一，务必做好 JSON 字符串提取兜底或异常捕获。
4. **把每次图节点流转打印成可观测 Trace**：教学中建议在每个节点内打印一行日志（如 `[Node: grade_documents] 保留 2/4 条`），生产上可接 LangSmith / OpenTelemetry。
