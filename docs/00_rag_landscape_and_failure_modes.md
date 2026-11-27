# 第 0 章深度手册：RAG 最小数据流、架构演进与失败模式全景

> 本章配套实战 Notebook：
> - `notebooks/00_setup_and_baseline/00_1_env_and_zilliz_check.ipynb`
> - `notebooks/00_setup_and_baseline/00_2_build_your_first_rag.ipynb`

---

## 一、先看清骨架：一个最简 RAG 的 5 步最小数据流

在深入各种高级技巧前，先建立一张清晰的“全局地图”。任何 RAG 系统在逻辑上都严格分为 **离线入库（Indexing）** 与 **在线问答（Querying）** 两个阶段：

```text
==================== 阶段一：离线入库 (Indexing) ====================
  [1. 原始文本] ──▶ [2. 切块 Chunking] ──▶ [3. 向量化 Embedding] ──▶ [Milvus / Zilliz]
   (.md/.txt/.json)   (按长度/结构拆分)       (文本 -> 1024维向量)       (存入向量+原文+元数据)

==================== 阶段二：在线问答 (Querying) ====================
  [用户问题 Query] ──▶ [向量化] ──▶ [4. 检索 Top-K] ──▶ [5. 组装 Prompt + LLM 生成] ──▶ [最终回答]
                                        ▲                        │
                                        └──── 从 Milvus 召回最相近的 K 个片段 ────┘
```

在 `00_2_build_your_first_rag.ipynb` 中，我们会把这 5 个步骤拆成可见的代码单元格，打印每一步的真实中间数据（文本长度、切片边界、向量维度、距离分数、完整 Prompt），然后故意用 6 类棘手问题去“攻击”这个最简系统，亲眼看它哪里会出问题。

---

## 二、为什么简单 RAG 一上线就频频翻车？三代架构演进

最简单的 **Naive RAG** 在演示 1~2 篇结构干净的短文时表现不错，但面对真实企业语料（制度多版本并存、表格与代码块混排、专有错误码、复杂多跳提问、口语化表达）时，几乎必然出现系统性失误。

| 演进阶段 | 核心架构特征 | 解决的核心痛点 | 典型代价 / 权衡 |
| :--- | :--- | :--- | :--- |
| **1. Naive RAG** | 线性管道：`Chunk → Embed → Vector Search → Generate` | 快速跑通外挂知识库，缓解模型知识过期 | 召回上限低、对切块敏感、无纠错能力 |
| **2. Modular RAG** | 可插拔模块化流水线：清洗/元数据 + 高级切块 + Query 改写 + 混合检索（BM25+Dense）+ Rerank + 上下文重构（RSE） | 系统性拉高**召回率（Recall）**与**精确率（Precision）**，大幅压低幻觉 | 链路变长，需要精细调参和分模块评测 |
| **3. Agentic RAG** | 基于状态图（如 LangGraph）的自主循环：工具决策、相关性审查（CRAG）、自反思纠错（Self-RAG）、自适应路由 | 解决多跳推理、模糊问题动态追问/改写、单次检索失败后的自愈能力 | 延迟与 Token 成本上升，需要做好路由分层与循环熔断 |

> **工程黄金法则**：不要一上来就盲目堆最复杂的 Agentic RAG。生产中 **80% 的效果提升来自数据清洗、合理切块、混合检索和 Rerank**；Agentic RAG 应该建立在高质量底层检索之上，用于解决剩余 20% 的复杂动态推理场景。

---

## 三、RAG 全链路 6 大典型失败模式（Failure Modes）全景诊断表

本项目 `data/eval_dataset/eval_qa.json` 中的 12 道测试题，刻意对应了真实业务中最高频的 **6 类翻车现场**：

| 失败模式代码 | 典型翻车现象 | 底层根因 | 对应解决章节与核心技术 |
| :--- | :--- | :--- | :--- |
| **`chunk_boundary_break`**<br>（切块断章取义） | 表格表头与数据行分离、条款正文与“特别例外/附则”被切到两个块里，导致答漏关键条件 | 粗暴按固定字符数切分，破坏了文档的逻辑结构和语义边界 | **第 1 章**：Markdown 结构感知切分、父子文档（Parent-Child）、Contextual Retrieval<br>**第 4 章**：RSE 相关连续片段重构 |
| **`exact_keyword_miss`**<br>（精确词/代码漏召回） | 搜索错误码（如 `ERR_AUTH_3104`）、硬件型号（`Nebula-Edge-M4`）时，纯向量检索排不到 Top-K | 稠密向量（Dense Embedding）擅长捕捉语义相似性，但对未在预训练中充分见过的专有编号、罕见缩写极不敏感 | **第 3 章**：Milvus 2.5+ 原生中文 BM25 + Dense 混合检索（RRF / Weighted 融合） |
| **`multi_hop_reasoning`**<br>（多跳/跨文档答不全） | 一个问题需要综合“网关技术文档 + FAQ”或“同一长文前后两段因果”才能答全，但单次 Top-3 只命中了一半信息 | 单次单 Query 检索偏向局部最相似片段，缺乏问题拆解与多轮迭代收集能力 | **第 3 章**：Query Decomposition（子问题拆解）、Multi-Query<br>**第 5 章**：LangGraph Agentic RAG 多跳检索 |
| **`colloquial_or_coreference`**<br>（口语/指代语义失配） | 用户口语化提问（“加班多晚能打车？超 150 块给报吗？”）或长文切片里充满“该调度器”“上述机制”等代词，检索得分偏低 | **Query-Document 不对称性** + 切片脱离上下文后指代丢失 | **第 1 章**：CCH / Contextual Retrieval（注入主语背景）<br>**第 2 章**：Document Augmentation（反向生成潜在问题）<br>**第 3 章**：Query Rewriting / HyDE |
| **`version_conflict`**<br>（新旧版本文档冲突） | 知识库同时存在 2025 已废止制度与 2026 现行制度，两者表述高度相似，Naive RAG 把旧标准召回并当成现行规定输出 | 缺少结构化元数据过滤（`status == 'active'` / `effective_date`），也缺少时间衰减加权 | **第 1 章**：Metadata 抽取设计<br>**第 2 章**：Milvus 标量过滤与文档增量更新<br>**第 3 章**：Self-Querying 自动提取过滤条件 |
| **`unanswerable_hallucination`**<br>（无证据编造幻觉） | 知识库里压根没有“法兰克福机房欧元定价”或“婚假天数”，模型却硬凑相似上下文编造数字 | 1) 向量检索永远会硬返回 Top-K（哪怕相似度很低）；2) 缺少分数阈值截断、相关性审查与严格拒答 Prompt | **第 4 章**：Rerank 阈值过滤 + 抗幻觉引用 Prompt<br>**第 5 章**：CRAG 相关性审查 + Self-RAG 幻觉自检 |

---

## 四、为什么必须使用“防数据泄露”的自建语料？

很多初学者喜欢用维基百科或知名开源项目文档测试 RAG，这会带来一个隐蔽陷阱——**预训练记忆泄露（Pretraining Data Leakage）**：
- 即使检索完全失败，大模型也可能凭自己预训练时背过的公开知识答对问题，让你误以为 RAG 有效。
- 本项目虚构了一家名为 **星云智算（NebulaCloud）** 的企业及其私有文档体系，大模型**不可能靠死记硬背猜出任何专有数字、错误码或架构名称**（如 `ERR_GW_4209`、`Nebula-Edge-M4`、`星潮 StarTide`、`37.5%`）。
- 检索质量的每一次提升或退化，都会诚实地反映在最终输出和评测指标上。

---

## 五、环境与工具链避坑速查（OpenAI 兼容 API & Zilliz Cloud）

### 1. OpenAI 兼容 Embedding API 的经典报错坑
使用 `langchain_openai.OpenAIEmbeddings` 连接国内或第三方兼容接口（如硅基流动 SiliconFlow、通义千问 DashScope、OneAPI 等）时，默认参数 `check_embedding_ctx_length=True` 会导致 LangChain 先在本地用 `tiktoken` 将文本转为整数 Token ID 列表再发送给服务端，而大多数第三方兼容接口只接受字符串列表，会直接返回 `400 Bad Request`。

**标准解法**（已内置在 `src/core/config.py` 的 `get_embeddings()` 中）：
```python
OpenAIEmbeddings(
    api_key=...,
    base_url=...,
    model=...,
    check_embedding_ctx_length=False,  # 关键！直接发送原始字符串
)
```

### 2. Zilliz Cloud（托管 Milvus）教学实验约定
1. **一致性级别（Consistency Level）**：
   - Milvus 默认一致性级别通常为 `Bounded`（写入后可能有几百毫秒延迟才对检索可见）。
   - 在 Jupyter Notebook 实验中，我们通常“刚写入数据，下一行代码立刻检索”。因此实验统一显式指定 `consistency_level="Strong"`，确保写后即读 100% 一致（生产高并发再权衡切回 `Bounded`）。
2. **免费版 / Serverless 集群 Collection 数量上限**：
   - Zilliz Cloud Serverless 免费层通常限制最多同时存在约 5 个 Collection。
   - 因此本系列所有 Notebook 都采用**按需 `drop_old=True` 复用集合 + 末尾提供一键 `drop_collection` 清理单元格**的策略，防止后续章节因集合数超限报错。
3. **Metadata 字段类型一致性**：
   - 使用 `langchain-milvus` 自动建表时，同一批文档中同名 `metadata` 字段的数据类型需保持一致；若不同文档字段不完全相同，需显式确保字段对齐或开启 `enable_dynamic_field=True`。
