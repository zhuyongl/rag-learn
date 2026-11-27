# RAG 深度学习与实战（Python + LangChain + Milvus）

一个以**偏教学、循序渐进、解决实际业务问题**为导向的 RAG（Retrieval-Augmented Generation）系统学习项目。

项目从**手把手搭建第一个极简 RAG** 出发，带你亲眼观察每一行数据从纯文本 → 切片 → 向量 → 检索打分 → 拼装 Prompt → 生成回答的完整过程；紧接着暴露 Naive RAG 在真实场景中的 6 类典型翻车现场，然后按章节逐层拆解每个环节的主流方案、底层原理、优缺点对比与可运行代码。

### 项目定位与教学约定
- **自包含教学优先**：所有核心算法与模式（各类切块策略、语义切分、Doc Augmentation、混合检索、双方案 Rerank、RSE 上下文重构、LangGraph 状态机、评测指标）均**明文拆解写在 Notebook 中**，`src/` 仅保留配置、数据加载与轻量评测工具，方便你边读边改。
- **只用纯文本语料**：使用 Markdown、TXT、JSON、FAQ、规章制度、长文等文本文件，**不包含** PDF 解析、OCR 或图片多模态处理，把精力集中在 RAG 核心算法与检索生成质量上。
- **Zilliz Cloud 免部署 & 免费集群友好**：向量数据库直连云端 **Zilliz Cloud（托管 Milvus）**。考虑免费版 Serverless 集群通常有 ~5 个 Collection 的数量上限，每个 Notebook 仅使用 1~2 个集合（`drop_old=True` + `consistency_level="Strong"`），并在末尾提供**一键清理单元格**。
- **双方案 Rerank 支持**：第 4 章既支持通过 `.env` 接入云端 Rerank API（兼容硅基流动 / Jina / Cohere），也内置了**纯 LLM Listwise Rerank**，不额外购买 Rerank 服务也能完整跑通全书。
- **双轨学习模式**：
  - `notebooks/`：每个核心技术点均遵循 **“原理解析与流程图 → 分步可运行代码与中间态打印 → 对比 Baseline 效果”** 的教学范式。
  - `docs/`：配套深度手册，承载 Notebook 写不完的原理推导、选型决策矩阵与中文场景避坑清单。

---

## 一、技术栈

| 模块 | 选型 | 说明 |
| :--- | :--- | :--- |
| **语言与环境** | Python 3.10+ / Jupyter Notebook | 全部实验代码自包含在 `notebooks/` 中 |
| **编排框架** | LangChain 1.x + LangGraph 1.x | 严格采用现代 `langchain-core`、`langchain-milvus`、`langchain-text-splitters`、`langgraph` 架构（不依赖 `langchain-classic`） |
| **向量数据库** | Milvus（Zilliz Cloud） | 原生支持 Milvus 2.5+ 中文 BM25 全文检索、混合检索、Partition Key 与标量过滤 |
| **模型服务** | OpenAI 兼容 API | `.env` 统一管理 LLM / Embedding / Reranker 密钥与模型名（DeepSeek / 通义千问 / 硅基流动 / OpenAI 等） |

---

## 二、目录结构

```text
rag-learn/
├── README.md                                  # 项目总览、学习路线与各章节详细规划
├── .env.example                               # 环境变量模板（LLM / Embedding / Rerank / Zilliz Cloud）
├── .gitignore                                 # Git 忽略规则
├── requirements.txt                           # Python 依赖清单
├── data/                                      # 多类型纯文本测试语料（反预训练泄露虚构企业语料）
│   ├── tech_docs/                             # Markdown 技术文档（多级标题、代码块、表格）
│   ├── company_policies/                      # 企业规章制度（条款编号、生效日期、新旧版本冲突）
│   ├── faq/                                   # 客服 FAQ / 错误码知识库（短文本、专有名词、口语化提问）
│   ├── long_articles/                         # 长篇分析报告（跨段落指代、主题切换、长距离关联）
│   └── eval_dataset/                          # 统一评测集（问题 + 标准答案 + 标注的关联片段）
├── docs/                                      # 深度知识手册（原理、对比矩阵、选型决策树与避坑指南）
│   ├── 00_rag_landscape_and_failure_modes.md
│   ├── 01_chunking_and_preprocessing.md
│   ├── 02_embedding_and_milvus_in_depth.md
│   ├── 03_query_and_hybrid_retrieval.md
│   ├── 04_rerank_rse_and_context_engineering.md
│   ├── 05_agentic_rag_langgraph.md
│   └── 06_evaluation_and_troubleshooting.md
├── notebooks/                                 # 按核心阶段划分的 7 大实战章节（00 ~ 06，共 19 个 Notebook）
│   ├── 00_setup_and_baseline/                 # 第 0 章：环境连通、搭第一个简单 RAG 与 6 类翻车诊断
│   ├── 01_data_and_chunking/                  # 第 1 章：文本预处理、元数据与全栈切块策略
│   ├── 02_embedding_and_milvus/               # 第 2 章：Embedding 表示优化与 Milvus 深度实践
│   ├── 03_query_and_retrieval/                # 第 3 章：Query 优化、混合检索与高级召回架构
│   ├── 04_post_retrieval_and_generation/      # 第 4 章：Rerank 重排、RSE 片段重构与抗幻觉生成
│   ├── 05_agentic_rag_langgraph/              # 第 5 章：基于 LangGraph 的 Agentic RAG
│   └── 06_evaluation_and_production/          # 第 6 章：量化评估、反馈闭环与排错实战
└── src/                                       # 轻量公共底座（配置读取、语料加载、评测计算）
    ├── core/                                  # .env 与 LLM / Embedding / Zilliz 客户端工厂
    ├── ingestion/                             # 语料与评测集加载器
    └── evaluation/                            # Hit@K / MRR / Evidence Recall 与 LLM-as-a-Judge
```

---

## 三、学习路线图

```text
[Ch.00 搭第一个简单 RAG & 6 类翻车诊断]
          │
          ▼
[Ch.01 清洗、元数据与全栈切块] ──▶ [Ch.02 Embedding 优化与 Milvus 深度实践]
                                                    │
                                                    ▼
[Ch.04 重排、RSE 与抗幻觉生成] ◀── [Ch.03 Query 优化与多路高级召回]
          │
          ▼
[Ch.05 LangGraph Agentic RAG] ──▶ [Ch.06 量化评估、反馈闭环与排错]
```

> **每章统一实验范式**：第 0 章保存一份 `ch00_naive_baseline.json` 成绩单；后续每一章都会在同一个 `data/eval_dataset/eval_qa.json` 上对比优化前后的客观指标，清晰看见每一项技术到底解决了哪类问题。

---

## 四、各章节详细内容

### 第 0 章：环境搭建与从零搭建第一个简单 RAG
> **解决什么问题**：先亲手搭出一个极简、可透明观测每一步中间态的 RAG 系统，再通过 6 道真实难题暴露它的局限性。

- **Notebook (`notebooks/00_setup_and_baseline/`)**
  - `00_1_env_and_zilliz_check.ipynb`：`.env` 统一配置、OpenAI 兼容 API（LLM/Embedding）连通验证、向量维度与 L2 范数检测、Zilliz Cloud 集群读写删冒烟测试。
  - `00_2_build_your_first_rag.ipynb`：
    - **Part 1（6 步拆解简单 RAG 黑盒）**：读文件 → 固定切块并检查截断现象 → 向量化写库 → 相似度检索与分数解析 → 完整打印拼装后的 Prompt → 封装 `ask_rag()` 函数。
    - **Part 2（6 大翻车现场实录）**：逐题运行并剖析断章取义、错误码漏召回、多跳缺漏、口语失配、版本冲突、无答案幻觉。
    - **Part 3**：运行 12 题全量基线并保存 `ch00_naive_baseline.json`，清理临时 Collection。
- **深度文档 (`docs/00_rag_landscape_and_failure_modes.md`)**
  - RAG 最小数据流图解（入库阶段 vs 查询阶段）与三代架构演进。
  - 6 大 Failure Modes 全景诊断表与 OpenAI 兼容接口 / Zilliz Cloud 避坑速查。

---

### 第 1 章：文本预处理、元数据与全栈切块策略 ⭐ 核心重点
> **解决什么问题**：吃透数据入库前最关键的“切块与结构保留”难题——系统掌握 8 种主流切块方式的原理、参数调优、优缺点与适用数据类型。

- **Notebook (`notebooks/01_data_and_chunking/`)**
  - `01_1_cleaning_metadata_and_dedup.ipynb`：多格式纯文本清洗（异常字符、代码块保护、Markdown 表格保真与行级自然语言化）、规则 + LLM 元数据提取、SHA-256 精确去重与 3-gram Jaccard / SimHash 近似去重。
  - `01_2_fixed_recursive_and_structure_chunking.ipynb`：固定字符 vs Token 切分对比、**Chunk Size Selector 网格实验**（`150/300/500/800` 召回曲线）、中文优先分隔符 `RecursiveCharacterTextSplitter`、`MarkdownHeaderTextSplitter` 标题树切分与 JSON FAQ 原子切分。
  - `01_3_semantic_window_and_proposition_chunking.ipynb`：纯手写 **Semantic Chunking**（滑动句窗余弦距离突变点可视化）、**Sentence Window**（单句索引 + 前后窗口扩展）、**Parent-Child（小块检索大块生成）**、**Proposition Chunking（LLM 原子命题拆解）**。
  - `01_4_contextual_chunking_and_benchmark.ipynb`：**Contextual Chunk Headers（CCH 轻量前缀）** vs **Anthropic Contextual Retrieval（LLM 上下文注入）** 成本与效果对比 + **全章节切块横评柱状图**。
- **深度文档 (`docs/01_chunking_and_preprocessing.md`)**
  - **8 大主流切块策略选型决策矩阵**、Chunk Size & Overlap 经验法则、中文切块高频踩坑指南与 Metadata Schema 设计规范。

---

### 第 2 章：Embedding 表示优化与 Milvus（Zilliz Cloud）深度实践
> **解决什么问题**：理解向量空间几何与表示优化，跳出“把 Milvus 当黑盒”的阶段，掌握生产级 Schema、过滤、分区与幂等增量更新。

- **Notebook (`notebooks/02_embedding_and_milvus/`)**
  - `02_1_embedding_metrics_and_augmentation.ipynb`：Cosine / IP / L2 度量与归一化等价验证、反义词/否定词语义陷阱、**Matryoshka 套娃降维**实验、本地磁盘缓存 `DiskCachedEmbeddings`、**Document Augmentation（反向生成潜在问题 QA 索引）** 解决口语化失配。
  - `02_2_milvus_schema_index_and_filtering.ipynb`：原生 `pymilvus.MilvusClient` 显式 Schema（含 `ARRAY` 与 `JSON` 字段）+ `AUTOINDEX`、复杂标量过滤表达式实战（`in`、`like`、`ARRAY_CONTAINS`、JSON 路径），用 `status == "active"` 彻底根治新旧版本冲突。
  - `02_3_milvus_partitions_and_incremental_sync.ipynb`：**Partition Key** 多租户/多业务线隔离与检索加速、一致性级别详解、**生产级幂等增量同步实战**（内容 Hash 跳过未变更文档 + 修改时原子删除旧切片防止“幽灵切片”）。
- **深度文档 (`docs/02_embedding_and_milvus_in_depth.md`)**
  - 向量度量数学本质、中英文 Embedding 选型、Milvus 存储模型、ANN 索引原理对比表与过滤表达式速查手册。

---

### 第 3 章：Query 优化、混合检索与高级召回架构
> **解决什么问题**：一边攻克用户提问模糊、口语化、多轮指代与多跳拆解，一边解决纯向量搜不到精确编号、大库跨文档误召回。

- **Notebook (`notebooks/03_query_and_retrieval/`)**
  - `03_1_query_transform_and_routing.ipynb`：多轮指代消解、Multi-Query 多视角扩展、Query Decomposition 多跳拆解、Step-Back 退一步抽象、**HyDE 正反案例剖析**（什么时候神效、什么时候带偏）、**Self-Querying** 自动转 Milvus `expr` 与 **Query Routing**。
  - `03_2_milvus_bm25_and_hybrid_search.ipynb`：15 行本地 `jieba + rank_bm25` 透明原理演示 + Zilliz Cloud **Milvus 2.5+ 原生中文 `BM25BuiltInFunction` + Dense 混合检索** + 4 路对比评测（Pure Dense vs Pure BM25 vs Hybrid RRF vs Weighted）。
  - `03_3_hierarchical_and_parent_retrieval.ipynb`：**Hierarchical Indices（摘要层 → 切片层两级检索）**、Zilliz 版 Parent-Document 检索、时间衰减/版本加权软排序。
- **深度文档 (`docs/03_query_and_hybrid_retrieval.md`)**
  - 7 种 Query 转换对比表、BM25 与中文分词原理解析、RRF vs Weighted 融合公式与分数尺度陷阱、层次化检索选型指南。

---

### 第 4 章：检索后处理 — 重排、RSE 上下文重构与抗幻觉生成
> **解决什么问题**：从粗排召回的候选中精挑细选、重构连贯原文段落，克服 Lost in the Middle，并让模型输出严格带引用的可信回答。

- **Notebook (`notebooks/04_post_retrieval_and_generation/`)**
  - `04_1_reranking_mmr_and_compression.ipynb`：两阶段检索漏斗（Top-12 → Top-5）；**双方案 Rerank**（云端 Rerank API 兼容接入 + 纯 LLM Listwise Rerank）；相关性阈值截断拒答；透明手写 **MMR 多样性去重**与 **Contextual Compression 上下文压缩**。
  - `04_2_rse_context_engineering_and_citations.ipynb`：从零实现 **RSE（相关连续片段提取）**（把被切碎的表格+例外条款重新缝合成连续段落）、`LongContextReorder` 抗中间遗忘、Token 预算裁剪、强制行内溯源引用 `[1][2]` 与严格拒答生成。
- **深度文档 (`docs/04_rerank_rse_and_context_engineering.md`)**
  - Bi-Encoder vs Cross-Encoder vs ColBERT、Rerank 双方案架构、RSE 动态规划/连续段提取算法详解与防幻觉 Prompt 工程规范。

---

### 第 5 章：Agentic RAG — 基于 LangGraph 的自主与纠错检索 ⭐ 进阶重点
> **解决什么问题**：打破固定线性流水线，利用 LangGraph 构建具备工具决策、相关性审查、自我纠错、幻觉自检与自适应路由的智能体 RAG。

- **Notebook (`notebooks/05_agentic_rag_langgraph/`)**
  - `05_1_langgraph_and_tool_rag.ipynb`：LangGraph 极简热身（`StateGraph`、条件边、Mermaid 可视化）、把 Milvus 混合检索封装为 `@tool`、对比 LangChain 1.0 `create_agent` 与显式自定义图（含 `MemorySaver` 多轮对话记忆）。
  - `05_2_crag_corrective_rag.ipynb`：**CRAG（Corrective RAG，纠错检索）** 完整实现：检索 → 文档相关性打分（Grader）→ 合格则生成，不合格则自动改写 Query 二次检索，超限则安全拒答或走兜底策略。
  - `05_3_self_rag_and_adaptive_rag.ipynb`：**Self-RAG（自反思检索：幻觉审查 + 答案有效性审查 + 最大循环熔断）** 与 **Adaptive RAG（自适应路由：直答 / 单步检索 / 多步纠错）**，并在 12 题评测集上对比 Baseline。
- **深度文档 (`docs/05_agentic_rag_langgraph.md`)**
  - Static Modular RAG vs Agentic RAG 选型边界、CRAG / Self-RAG / Adaptive RAG 状态流转图与防死循环、降延迟实战经验。

---

### 第 6 章：效果量化评估、反馈闭环与排错实战
> **解决什么问题**：掌握 RAG 评估指标底层计算、自动化构建与检验系统质量，并学会用决策树快速定位 Bad Case 根因与上线工程优化。

- **Notebook (`notebooks/06_evaluation_and_production/`)**
  - `06_1_retrieval_and_generation_eval.ipynb`：手写 `Hit@K`、`Recall@K`、`MRR@K`、`NDCG@K`；实现 **RAG Triad（上下文精确率 / 忠实度 / 答案相关性）** 细粒度 LLM 裁判；合成测试集生成与去偏筛选演练。
  - `06_2_end_to_end_benchmark_and_feedback.ipynb`：**全书 4 阶段大横评**（Baseline → 优化切块+过滤 → 混合检索+Rerank+RSE → Adaptive CRAG）指标与耗时对比图；**Feedback Loop RAG**（用户纠错记忆库）；基于 Milvus 的**语义缓存（Semantic Cache）** 与版本失效机制。
- **深度文档 (`docs/06_evaluation_and_troubleshooting.md`)**
  - 检索与生成指标数学公式、评测集构建避坑、**Bad Case 四象限根因定位决策树**与上线前自查清单。

---

## 五、快速开始

1. **安装依赖**（建议 Python 3.10 ~ 3.12）：
   ```bash
   pip install -r requirements.txt
   ```
2. **配置环境变量**：
   复制 `.env.example` 为 `.env`，填入你的 OpenAI 兼容 API（`LLM_*`、`EMBEDDING_*`、`RERANK_*` 可选）和 Zilliz Cloud 集群的 `ZILLIZ_CLOUD_URI`、`ZILLIZ_CLOUD_TOKEN`。
3. **按顺序开启学习**：
   从 `notebooks/00_setup_and_baseline/00_1_env_and_zilliz_check.ipynb` 开始验证环境，再进入 `00_2_build_your_first_rag.ipynb` 亲手搭建你的第一个简单 RAG！
