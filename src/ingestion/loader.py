"""测试语料与评测集加载工具。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from src.core.config import DATA_DIR, EVAL_DATASET_PATH


def load_raw_corpus(data_dir: Path = DATA_DIR) -> list[Document]:
    """加载 data/ 下的全部纯文本语料（排除 eval_dataset）。

    返回标准 LangChain Document 列表，保留基础路径与文件类型元数据，
    方便第 0 章作为 Naive RAG 基线输入，也方便后续章节演示更精细的解析与清洗。
    """
    documents: list[Document] = []
    categories = ["tech_docs", "company_policies", "faq", "long_articles"]

    for category in categories:
        folder = data_dir / category
        if not folder.exists():
            continue

        for file_path in sorted(folder.iterdir()):
            if not file_path.is_file() or file_path.name.startswith("."):
                continue

            suffix = file_path.suffix.lower()
            raw_text = file_path.read_text(encoding="utf-8")

            if suffix == ".json":
                # 将 JSON FAQ 转为可读文本（Naive 基线直接平铺，后续章节再演示结构化切分）
                data = json.loads(raw_text)
                if isinstance(data, list):
                    lines = []
                    for item in data:
                        q = item.get("question", "")
                        a = item.get("answer", "")
                        tags = ", ".join(item.get("tags", []))
                        faq_id = item.get("id", "")
                        lines.append(
                            f"[{faq_id}] 问题：{q}\n回答：{a}\n标签：{tags}"
                        )
                    content = "\n\n".join(lines)
                else:
                    content = json.dumps(data, ensure_ascii=False, indent=2)
            else:
                content = raw_text

            documents.append(
                Document(
                    page_content=content,
                    metadata={
                        "source": file_path.name,
                        "category": category,
                        "file_type": suffix.lstrip("."),
                        "rel_path": str(file_path.relative_to(data_dir)).replace("\\", "/"),
                    },
                )
            )

    return documents


def load_eval_dataset(path: Path = EVAL_DATASET_PATH) -> list[dict[str, Any]]:
    """加载统一评测基准集。"""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)
