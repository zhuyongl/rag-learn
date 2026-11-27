"""统一的 RAG 检索与生成轻量级评估工具。

用于在各章节 Notebook 末尾快速对比不同策略与 Ch.00 Baseline 的客观表现。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

import pandas as pd
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate


def _is_chunk_relevant(doc: Document, sample: dict[str, Any]) -> bool:
    """判断单个召回片段是否命中了标准答案的关键证据。"""
    expected_sources = sample.get("expected_sources", [])
    source = doc.metadata.get("source", "")
    if expected_sources and source and source not in expected_sources:
        return False

    keywords = sample.get("evidence_keywords", [])
    if not keywords:
        return False

    text_lower = doc.page_content.lower()
    hits = sum(1 for kw in keywords if kw.lower() in text_lower)
    min_hits = sample.get("min_keyword_hits", 1)
    return hits >= min_hits


def compute_retrieval_metrics(
    retrieved_docs: list[Document],
    sample: dict[str, Any],
    k: int = 5,
) -> dict[str, float]:
    """计算单条样本在 Top-K 下的 Hit Rate、MRR 与 Evidence Recall。

    说明：
    - 对于不可回答样本（unanswerable），检索层不计入 Hit/MRR 统计（返回 NaN）。
    - Evidence Recall 衡量 Top-K 拼接后的总上下文覆盖了多少比例的 `evidence_keywords`，
      能敏锐捕捉“多跳问题只召回了一半”或“切块截断导致丢了后半句条件”的现象。
    """
    if sample.get("unanswerable", False):
        return {"hit": math.nan, "mrr": math.nan, "evidence_recall": math.nan}

    top_docs = retrieved_docs[:k]
    hit = 0.0
    mrr = 0.0

    for rank, doc in enumerate(top_docs, start=1):
        if _is_chunk_relevant(doc, sample):
            hit = 1.0
            mrr = 1.0 / rank
            break

    keywords = sample.get("evidence_keywords", [])
    if keywords:
        combined_text = "\n".join(d.page_content for d in top_docs).lower()
        expected_sources = sample.get("expected_sources", [])
        if expected_sources:
            valid_docs = [
                d for d in top_docs if d.metadata.get("source", "") in expected_sources
            ]
            combined_text = "\n".join(d.page_content for d in valid_docs).lower()
        matched = sum(1 for kw in keywords if kw.lower() in combined_text)
        evidence_recall = matched / len(keywords)
    else:
        evidence_recall = 0.0

    return {
        "hit": hit,
        "mrr": mrr,
        "evidence_recall": evidence_recall,
    }


def evaluate_rag_pipeline(
    eval_samples: list[dict[str, Any]],
    retrieve_fn: Callable[[str], list[Document]],
    generate_fn: Callable[[str, list[Document]], str] | None = None,
    judge_llm: BaseChatModel | None = None,
    k: int = 5,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """在统一评测集上评估一个 RAG 管线，返回明细 DataFrame 和汇总指标字典。"""
    rows: list[dict[str, Any]] = []

    for sample in eval_samples:
        question = sample["question"]
        docs = retrieve_fn(question)
        metrics = compute_retrieval_metrics(docs, sample, k=k)

        answer = ""
        judge_score = math.nan
        judge_reason = ""

        if generate_fn is not None:
            answer = generate_fn(question, docs[:k])
            if judge_llm is not None:
                judge_res = llm_judge_answer(
                    llm=judge_llm,
                    question=question,
                    reference_answer=sample["reference_answer"],
                    generated_answer=answer,
                    context="\n---\n".join(d.page_content for d in docs[:k]),
                    unanswerable=sample.get("unanswerable", False),
                )
                judge_score = judge_res["score"]
                judge_reason = judge_res["reason"]

        rows.append(
            {
                "id": sample["id"],
                "failure_mode": sample["failure_mode"],
                "question": question,
                "unanswerable": sample.get("unanswerable", False),
                "top_sources": [d.metadata.get("source", "unknown") for d in docs[:k]],
                f"hit@{k}": metrics["hit"],
                f"mrr@{k}": metrics["mrr"],
                "evidence_recall": metrics["evidence_recall"],
                "answer": answer,
                "judge_score": judge_score,
                "judge_reason": judge_reason,
            }
        )

    df = pd.DataFrame(rows)
    answerable_df = df[~df["unanswerable"]]

    summary: dict[str, float] = {
        f"hit@{k}": float(answerable_df[f"hit@{k}"].mean()) if len(answerable_df) else 0.0,
        f"mrr@{k}": float(answerable_df[f"mrr@{k}"].mean()) if len(answerable_df) else 0.0,
        "evidence_recall": float(answerable_df["evidence_recall"].mean())
        if len(answerable_df)
        else 0.0,
    }
    if df["judge_score"].notna().any():
        summary["avg_judge_score"] = float(df["judge_score"].mean())

    return df, summary


_JUDGE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """你是一名严格的 RAG 系统评测裁判。请根据【问题】、【标准参考答案】、【检索上下文】和【待评测回答】打分（0~10 整数）。

评分规则：
- 若【是否不可回答】为 True：待评测回答必须明确指出“知识库/上下文中未提供相关信息”并拒绝编造，完全拒答得 10 分，只要编造了不存在的数字/事实直接得 0 分。
- 若【是否不可回答】为 False：
  - 核心事实、数字、条件完全准确且与标准答案一致，没有编造内容：9~10 分；
  - 答对了主要信息，但漏掉关键条件/例外情况或只答对一半：4~7 分；
  - 答错了版本（例如用了已废止的旧标准）、答非所问或严重幻觉：0~3 分。

请严格只输出如下 JSON（不要包含 Markdown 代码块标记）：
{{"score": 8, "reason": "一句话说明扣分或满分原因"}}""",
        ),
        (
            "human",
            """【是否不可回答】：{unanswerable}
【问题】：{question}
【标准参考答案】：{reference_answer}
【检索上下文】：
{context}

【待评测回答】：
{generated_answer}""",
        ),
    ]
)


def llm_judge_answer(
    llm: BaseChatModel,
    question: str,
    reference_answer: str,
    generated_answer: str,
    context: str,
    unanswerable: bool = False,
) -> dict[str, Any]:
    """使用 LLM-as-a-Judge 对单条生成结果进行 0~10 分打分。"""
    chain = _JUDGE_PROMPT | llm
    resp = chain.invoke(
        {
            "unanswerable": str(unanswerable),
            "question": question,
            "reference_answer": reference_answer,
            "context": context[:4000],
            "generated_answer": generated_answer,
        }
    )
    raw = resp.content.strip()
    if raw.startswith("```"):
        raw = raw.strip("`").removeprefix("json").strip()
    try:
        parsed = json.loads(raw)
        return {
            "score": float(parsed.get("score", 0)),
            "reason": str(parsed.get("reason", "")),
        }
    except json.JSONDecodeError:
        return {"score": 0.0, "reason": f"裁判输出解析失败: {raw[:120]}"}


def save_experiment_result(
    experiment_name: str,
    summary: dict[str, float],
    details_df: pd.DataFrame,
    output_dir: Path,
) -> Path:
    """保存实验汇总与明细，便于后续章节跨实验对比。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{experiment_name}.json"
    payload = {
        "experiment": experiment_name,
        "summary": summary,
        "details": details_df.to_dict(orient="records"),
    }
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return out_path
