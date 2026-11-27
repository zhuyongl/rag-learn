"""统一配置管理与模型/向量库客户端工厂。

所有章节 Notebook 统一从本模块读取 `.env` 中的 OpenAI 兼容 API 与 Zilliz Cloud 配置，
避免在每个 Notebook 里重复编写初始化代码。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pymilvus import MilvusClient

# 项目根目录：d:/Project/rag-learn (src/core/config.py -> parents[2])
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
EVAL_DATASET_PATH = DATA_DIR / "eval_dataset" / "eval_qa.json"

# 自动加载根目录 .env
load_dotenv(PROJECT_ROOT / ".env", override=False)


@dataclass(frozen=True)
class Settings:
    """项目运行时配置。"""

    llm_api_key: str
    llm_base_url: str
    llm_model: str

    embedding_api_key: str
    embedding_base_url: str
    embedding_model: str

    rerank_api_key: str
    rerank_base_url: str
    rerank_model: str

    zilliz_cloud_uri: str
    zilliz_cloud_token: str

    def validate(self, require_rerank: bool = False) -> list[str]:
        """检查必填环境变量是否已正确配置，返回缺失或未替换占位符的字段列表。"""
        required = {
            "LLM_API_KEY": self.llm_api_key,
            "LLM_BASE_URL": self.llm_base_url,
            "LLM_MODEL": self.llm_model,
            "EMBEDDING_API_KEY": self.embedding_api_key,
            "EMBEDDING_BASE_URL": self.embedding_base_url,
            "EMBEDDING_MODEL": self.embedding_model,
            "ZILLIZ_CLOUD_URI": self.zilliz_cloud_uri,
            "ZILLIZ_CLOUD_TOKEN": self.zilliz_cloud_token,
        }
        if require_rerank:
            required.update(
                {
                    "RERANK_API_KEY": self.rerank_api_key,
                    "RERANK_BASE_URL": self.rerank_base_url,
                    "RERANK_MODEL": self.rerank_model,
                }
            )

        invalid: list[str] = []
        for key, value in required.items():
            if not value or "your_" in value or "xxxxxxxx" in value:
                invalid.append(key)
        return invalid


def get_settings(reload_env: bool = False) -> Settings:
    """读取当前环境变量配置。"""
    if reload_env:
        load_dotenv(PROJECT_ROOT / ".env", override=True)

    return Settings(
        llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
        llm_base_url=os.getenv("LLM_BASE_URL", "").strip(),
        llm_model=os.getenv("LLM_MODEL", "").strip(),
        embedding_api_key=os.getenv("EMBEDDING_API_KEY", "").strip(),
        embedding_base_url=os.getenv("EMBEDDING_BASE_URL", "").strip(),
        embedding_model=os.getenv("EMBEDDING_MODEL", "").strip(),
        rerank_api_key=os.getenv("RERANK_API_KEY", "").strip(),
        rerank_base_url=os.getenv("RERANK_BASE_URL", "").strip(),
        rerank_model=os.getenv("RERANK_MODEL", "").strip(),
        zilliz_cloud_uri=os.getenv("ZILLIZ_CLOUD_URI", "").strip(),
        zilliz_cloud_token=os.getenv("ZILLIZ_CLOUD_TOKEN", "").strip(),
    )


def get_llm(
    temperature: float = 0.0,
    model: str | None = None,
    **kwargs: Any,
) -> ChatOpenAI:
    """获取 OpenAI 兼容的 ChatOpenAI 实例。"""
    cfg = get_settings()
    return ChatOpenAI(
        api_key=cfg.llm_api_key,
        base_url=cfg.llm_base_url,
        model=model or cfg.llm_model,
        temperature=temperature,
        **kwargs,
    )


def get_embeddings(
    model: str | None = None,
    check_embedding_ctx_length: bool = False,
    **kwargs: Any,
) -> OpenAIEmbeddings:
    """获取 OpenAI 兼容的 OpenAIEmbeddings 实例。

    注意：国内/第三方 OpenAI 兼容 Embedding 服务（如硅基流动、DashScope、OneAPI）
    通常直接接收字符串列表而不是 tiktoken 编码后的 token id 列表，
    因此默认将 `check_embedding_ctx_length=False` 以避免兼容性报错。
    """
    cfg = get_settings()
    return OpenAIEmbeddings(
        api_key=cfg.embedding_api_key,
        base_url=cfg.embedding_base_url,
        model=model or cfg.embedding_model,
        check_embedding_ctx_length=check_embedding_ctx_length,
        **kwargs,
    )


def get_zilliz_connection_args() -> dict[str, str]:
    """返回供 `langchain_milvus.Milvus` 使用的 Zilliz Cloud 连接参数。"""
    cfg = get_settings()
    return {
        "uri": cfg.zilliz_cloud_uri,
        "token": cfg.zilliz_cloud_token,
    }


def get_milvus_client() -> MilvusClient:
    """获取原生 PyMilvus 的 MilvusClient（直连 Zilliz Cloud）。"""
    cfg = get_settings()
    return MilvusClient(
        uri=cfg.zilliz_cloud_uri,
        token=cfg.zilliz_cloud_token,
    )
