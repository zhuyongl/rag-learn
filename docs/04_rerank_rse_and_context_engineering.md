# 第 4 章深度手册：重排（Rerank）、RSE 上下文重构与抗幻觉生成

> 本章配套实战 Notebook：
> - `notebooks/04_post_retrieval_and_generation/04_1_reranking_mmr_and_compression.ipynb`
> - `notebooks/04_post_retrieval_and_generation/04_2_rse_context_engineering_and_citations.ipynb`

---

## 一、两阶段检索漏斗：为什么“高召回（Recall）”之后必须接“高精度（Precision）”？

在第 3 章，我们通过混合检索把关键证据拉进了候选池。但生产中如果直接把 Top-15 全部塞给大模型，会遇到两个严重问题：
1. **Lost in the Middle（中间信息遗忘）**：大模型对 Prompt 开头和结尾的信息关注度高，对夹在长上下文正中间的关键证据极易视而不见；
2. **噪声诱导幻觉 & Token 成本暴增**：无关片段越多，模型越容易被干扰而答非所问。

因此，成熟 RAG 系统普遍采用 **两阶段检索漏斗架构**：

```text
[用户 Query]
     │
     ▼  阶段 1：高召回粗排（Milvus Dense + BM25 Hybrid, Top-12 ~ Top-20，毫秒级）
[候选切片池 12~20 条]
     │
     ▼  阶段 2：高精度精排 + 后处理
     │   ├── Cross-Encoder / LLM Rerank（打分重排至 Top-5）
     │   ├── Score Threshold 相关性阈值截断（拦截无关问题防幻觉）
     │   ├── MMR 去重多样性 / Contextual Compression 上下文压缩
     │   └── RSE（相关连续片段缝合）+ LongContextReorder 重排序
     ▼
[高信噪比、连贯、可溯源的 Context] ──▶ [抗幻觉生成 + 强制行内引用 [1][2]]
```

---

## 二、Bi-Encoder vs Cross-Encoder vs ColBERT：为什么 Reranker 更准？

| 架构范式 | 计算方式 | 速度 | 语义交互深度 | 适用阶段 |
| :--- | :--- | :--- | :--- | :--- |
| **Bi-Encoder**（双塔向量模型） | Query 和 Doc **各自独立编码**成向量，再算点积/余弦 | **极快**（可提前离线建索引） | **浅层**（Query 和 Doc 直到最后一步才见面） | 阶段 1：百万级文档粗排召回 |
| **Cross-Encoder**（交叉编码 Reranker） | 把 `[CLS] Query [SEP] Doc [SEP]` 拼在一起送入 Transformer，**每个词之间做全交叉注意力** | 较慢（不可离线建索引，只能在线算几十对） | **极深**（能敏锐捕捉否定词、条件例外、精确数字对齐） | 阶段 2：对粗排 Top-20 精排 |
| **Late Interaction**（如 ColBERT） | Token 级向量离线存储，查询时做 MaxSim 细粒度交互 | 介于两者之间 | 较深 | 超大规模高精度多向量检索 |

### 双方案 Rerank 工程落地策略
1. **方案 A：云端 Rerank API（推荐生产）**
   - 例如硅基流动（`BAAI/bge-reranker-v2-m3`）、Jina Reranker、Cohere Rerank、阿里云百炼，均采用统一的 HTTP JSON 接口（`POST /v1/rerank`，传入 `model`, `query`, `documents`, `top_n`）。
   - 单次对 15 条中文切片重排仅需 ~100ms，成本极低。
2. **方案 B：纯 LLM Listwise Rerank（零额外基础设施依赖）**
   - 当你没有购买独立的 Rerank API 时，可以让现有 Chat LLM 一次性阅读带编号 `[0]~[N-1]` 的候选片段，输出按相关性从高到低排列的索引列表与 `0~10` 相关性得分。
   - **额外好处**：还能直接顺便充当 **Score Threshold 门控**，把低于阈值（如 `< 4` 分）的片段直接淘汰，让不可回答问题在进生成模型前就被拦截！

---

## 三、MMR（最大边际相关性）与 Contextual Compression

1. **MMR（Maximal Marginal Relevance）**：
   即使经过 Rerank，Top-5 里仍可能出现 3 条来自同一段附近、overlap 高度重合的切片。MMR 用以下贪心公式在“与 Query 相关”和“与已选片段不重复”之间找平衡：
   $$\text{MMR} = \arg\max_{d_i \in R \setminus S} \left[ \lambda \cdot \text{Sim}(d_i, q) - (1 - \lambda) \cdot \max_{d_j \in S} \text{Sim}(d_i, d_j) \right]$$
   - $\lambda = 1.0$：纯按相关性排；$\lambda = 0.5$：相关性与多样性各占一半。
2. **Contextual Compression（上下文压缩）**：
   只从冗长的候选 Chunk 中抽取出真正回答 Query 的核心句子，砍掉 50%~70% 的无关填充文本，既省 Token 又减少干扰。

---

## 四、RSE（Relevant Segment Extraction，相关连续片段提取）详解

这是 `all-rag-techniques` 中非常实用、却很少在常规教程里见到的高阶技巧：
- **痛点**：有些重要信息天然横跨同一个文档的相邻 2~3 个切片（例如 `nebula_gateway_guide.md` 的套餐表格 + 下方例外条款，或 `nebula_architecture_evolution.txt` 里的天枢瓶颈 + 玄武解决方案）。单看每个切片得分都很高，但如果把它们当成独立片段中间隔着别的文档打乱塞给 LLM，上下文连贯性依然受损！
- **RSE 核心算法（4 步）**：
  1. 对同一篇原始文档，保持其所有切片按原文顺序排列：`chunk_0, chunk_1, ..., chunk_{m-1}`；
  2. 为每个切片赋予绝对价值得分：$v_i = \text{relevance\_score}_i - \text{irrelevant\_penalty}$（未进粗排或得分低的切片得分为负惩罚值，比如 `-0.18`；高相关切片为正值，如 `0.85 - 0.18 = +0.67`）；
  3. **最大子段搜索**：在每个文档内部滑动寻找连续区间 `[start, end]`（限制单段最大切片数 `max_len`），使得区间价值之和 $\sum_{k=start}^{end} v_k$ 最大！（如果中间隔了一个得分略低但两端都很高的切片，正收益之和足以“跨过”那个中间切片把整段连续缝合起来！）
  4. 按总价值选出最佳若干个连续片段，把相邻重叠部分平滑拼接还原成完整段落喂给 LLM！

---

## 五、防幻觉 Prompt 工程与强制行内引用（Citations）规范

再好的检索，如果生成 Prompt 写得像“请参考以下资料回答问题”，大模型依然会靠自身脑补胡说。生产级抗幻觉 Prompt 必须包含四要素：
1. **严格边界声明**：“只能依据下方带编号 `[1] [2]` 的参考资料作答，严禁使用资料之外的猜测或常识数字。”
2. **强制行内溯源标注**：要求每一句关键事实结论末尾必须标注出处编号（如 `[1]`），方便前端展示可点击溯源与人工核验。
3. **显式拒答出口**：明确写出“若参考资料中没有任何一条能直接回答该问题，或缺少关键条件，请直接回复：`根据当前知识库提供的资料，无法回答该问题（缺失：xxx）。` 绝对禁止编造。”
4. **冲突/版本规则**：如果同时出现多份不同生效日期或状态的资料，明确优先采信 `现行有效 / 最新日期` 的条款并注明版本。
