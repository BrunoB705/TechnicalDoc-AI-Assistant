import asyncio
import json
import threading
import time
from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.config import Settings
from app.mcp_client.manager import MCPToolResult
from app.rag.embeddings import LazyEmbeddings
from app.rag.prompts import format_history
from app.rag.service import RAGService
from tests.unit.test_rag_mcp import PNG_BYTES, FakeMCPManager


class _CountingEmbeddings(Embeddings):
    def __init__(self) -> None:
        self.query_calls = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(t))] for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls += 1
        return [float(len(text)), 1.0]


def test_lazy_embeddings_caches_queries_and_warms_up_thread_safely():
    factory_calls = 0
    inner = _CountingEmbeddings()

    def slow_factory() -> Embeddings:
        nonlocal factory_calls
        time.sleep(0.05)
        factory_calls += 1
        return inner

    emb = LazyEmbeddings(slow_factory, query_cache_maxsize=2)

    # Múltiples hilos cargan la instancia exactamente una vez
    threads = [threading.Thread(target=emb.warmup) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert factory_calls == 1
    assert inner.query_calls == 4  # warmup llama directamente a inner.embed_query("warmup")

    v1 = emb.embed_query("pregunta A")
    v2 = emb.embed_query("pregunta A")
    assert v1 == v2
    assert inner.query_calls == 5

    # Mutar la copia devuelta no corrompe el caché interno
    v1[0] = -999.0
    assert emb.embed_query("pregunta A")[0] != -999.0

    # Evicción LRU al superar maxsize=2
    emb.embed_query("pregunta B")
    emb.embed_query("pregunta C")
    assert inner.query_calls == 7
    emb.embed_query("pregunta A")
    assert inner.query_calls == 8


def test_format_history_bounds_messages_and_chars():
    history = [
        ("user", "Mensaje 1 muy largo " + "a" * 50),
        ("assistant", "Respuesta 1 " + "b" * 50),
        ("user", "Mensaje 2"),
        ("assistant", "Respuesta 2"),
    ]
    compact = format_history(history, max_messages=2, max_chars_per_message=15)
    assert "Mensaje 1" not in compact
    assert "Respuesta 1" not in compact
    assert "Usuario: Mensaje 2" in compact
    assert "Asistente: Respuesta 2" in compact

    truncated = format_history(history, max_messages=4, max_chars_per_message=12)
    assert "…" in truncated


def test_with_max_tokens_binds_only_openai_chat():
    class FakeOpenAI(FakeListChatModel):
        @property
        def _llm_type(self) -> str:
            return "openai-chat"

        def bind(self, **kwargs: Any):
            return kwargs

    openai_llm = FakeOpenAI(responses=[])
    assert RAGService._with_max_tokens(openai_llm, 192) == {"max_tokens": 192}

    plain_llm = FakeListChatModel(responses=[])
    assert RAGService._with_max_tokens(plain_llm, 192) is plain_llm


@pytest.mark.anyio
async def test_stream_answer_runs_mcp_in_parallel_with_retrieval():
    doc = Document(
        page_content="Una compuerta AND entrega 1 solo cuando todas las entradas son 1.",
        metadata={"chunk_id": "c1", "source": "logica.md", "knowledge_base_id": "general"},
    )
    vs = MagicMock(spec=Chroma)
    vs._collection.count.return_value = 1

    def slow_search(query: str, k: int, filter: dict):
        time.sleep(0.15)
        return [(doc, 0.95)]

    vs.similarity_search_with_relevance_scores.side_effect = slow_search

    class SlowMCPManager(FakeMCPManager):
        async def call_tool(
            self, name: str, arguments: dict[str, Any], timeout: float = 30.0
        ) -> MCPToolResult:
            await asyncio.sleep(0.15)
            return super().call_tool_sync(name, arguments, timeout)

    router_json = json.dumps(
        {
            "tool": "build_circuit_from_expression",
            "arguments": {"expression": "Y = A AND B"},
        }
    )
    llm = FakeListChatModel(
        responses=[
            router_json,
            "La compuerta AND da salida 1 solo si ambas entradas valen 1 [1].",
        ]
    )
    mcp = SlowMCPManager(
        results=[MCPToolResult(text="**Circuito AND**", images=[(PNG_BYTES, "image/png")])]
    )
    settings = Settings(enable_step_back=False, min_relevance=0.80)
    rag = RAGService(vs, llm, settings, mcp_manager=mcp)

    t0 = time.perf_counter()
    events = [ev async for ev in rag.stream_answer("Dibujame una compuerta AND")]
    elapsed = time.perf_counter() - t0

    end_ev = next(e for e in events if e["event"] == "end")
    assert end_ev["data"]["grounded"] is True
    assert len(end_ev["data"]["attachments"]) == 1
    assert len(mcp.calls) == 1
    # Si fueran secuenciales tardaría >= 0.30s; en paralelo completa en ~0.15s
    assert elapsed < 0.28
