import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from app.api.schemas import QueryRequest
from app.config import Settings
from app.rag.prompts import build_professor_prompt
from app.rag.service import RAGService


class _FakeChatModel(BaseChatModel):
    bound_kwargs: list[dict[str, Any]] = []

    @property
    def _llm_type(self) -> str:
        return "openai-chat"

    def bind(self, **kwargs: Any):
        self.bound_kwargs.append(kwargs)
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content="Selecciona una entrada [1]."))]
        )

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        yield ChatGenerationChunk(message=AIMessageChunk(content="Selecciona una entrada [1]."))


def test_query_request_concise_mode_default_false():
    req = QueryRequest(question="¿Qué es un multiplexor?")
    assert req.concise_mode is False
    req2 = QueryRequest(question="¿Qué es un multiplexor?", concise_mode=True)
    assert req2.concise_mode is True


def test_build_professor_prompt_concise_mode_flag():
    normal = build_professor_prompt(mode="auto", concise_mode=False)
    concise = build_professor_prompt(mode="auto", concise_mode=True)
    normal_sys = normal.messages[0].prompt.template
    concise_sys = concise.messages[0].prompt.template
    assert "MODO CONCISO" not in normal_sys
    assert "MODO CONCISO" in concise_sys


def test_rag_service_answer_concise_mode_binds_token_limit(tmp_path: Path):
    settings = Settings(
        openai_api_key="test-key",
        chroma_dir=tmp_path / "chroma",
        docs_dir=tmp_path / "docs",
        catalog_path=tmp_path / "catalog.sqlite3",
        chat_images_dir=tmp_path / "chat_images",
        chat_files_dir=tmp_path / "chat_files",
        enable_mcp=False,
        enable_step_back=False,
        warmup_embeddings=False,
        concise_max_output_tokens=400,
    )
    doc = Document(
        page_content="Un MUX selecciona una de varias entradas.",
        metadata={"source": "mux.pdf", "page": 1, "knowledge_base_id": "general"},
    )
    vs = MagicMock()
    vs._collection.count.return_value = 1
    vs.similarity_search_with_relevance_scores.return_value = [(doc, 0.92)]

    kb_service = MagicMock()
    kb = MagicMock()
    kb.id = "general"
    kb.name = "General"
    kb.chunks = 1
    kb_service.get_knowledge_base.return_value = kb

    llm = _FakeChatModel()
    service = RAGService(vectorstore=vs, llm=llm, settings=settings, kb_service=kb_service)
    res = service.answer("¿Qué es un MUX?", concise_mode=True)
    assert res.grounded is True
    assert {"max_tokens": 400} in llm.bound_kwargs


def test_rag_service_stream_concise_mode_binds_token_limit(tmp_path: Path):
    settings = Settings(
        openai_api_key="test-key",
        chroma_dir=tmp_path / "chroma",
        docs_dir=tmp_path / "docs",
        catalog_path=tmp_path / "catalog.sqlite3",
        chat_images_dir=tmp_path / "chat_images",
        chat_files_dir=tmp_path / "chat_files",
        enable_mcp=False,
        enable_step_back=False,
        warmup_embeddings=False,
        concise_max_output_tokens=400,
    )
    doc = Document(
        page_content="Un MUX selecciona una de varias entradas.",
        metadata={"source": "mux.pdf", "page": 1, "knowledge_base_id": "general"},
    )
    vs = MagicMock()
    vs._collection.count.return_value = 1
    vs.similarity_search_with_relevance_scores.return_value = [(doc, 0.92)]

    kb_service = MagicMock()
    kb = MagicMock()
    kb.id = "general"
    kb.name = "General"
    kb.chunks = 1
    kb_service.get_knowledge_base.return_value = kb

    llm = _FakeChatModel()
    service = RAGService(vectorstore=vs, llm=llm, settings=settings, kb_service=kb_service)

    async def collect():
        return [ev async for ev in service.stream_answer("¿Qué es un MUX?", concise_mode=True)]

    events = asyncio.run(collect())
    assert events[-1]["event"] == "end"
    assert events[-1]["data"]["grounded"] is True
    assert {"max_tokens": 400} in llm.bound_kwargs
