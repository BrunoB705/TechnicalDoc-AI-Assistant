from unittest.mock import MagicMock

import pytest
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.config import Settings
from app.rag.service import RAGService


def test_step_back_question_sync():
    fake_llm = FakeListChatModel(
        responses=["¿Cuáles son las especificaciones de punto flotante precisión simple IEEE 754?"]
    )
    vs = MagicMock(spec=Chroma)
    settings = Settings(enable_step_back=True)
    rag = RAGService(vs, fake_llm, settings)

    sb = rag._step_back_question("Calculame el número 137 en precisión simple")
    assert "IEEE 754" in sb


@pytest.mark.anyio
async def test_step_back_question_async():
    fake_llm = FakeListChatModel(
        responses=["¿Cuáles son las especificaciones de punto flotante precisión simple IEEE 754?"]
    )
    vs = MagicMock(spec=Chroma)
    settings = Settings(enable_step_back=True)
    rag = RAGService(vs, fake_llm, settings)

    sb = await rag._astep_back_question("Calculame el número 137 en precisión simple")
    assert "IEEE 754" in sb


def test_step_back_fallback_on_error():
    class BrokenLLM(FakeListChatModel):
        def _call(self, *args, **kwargs):
            import openai

            raise openai.APIConnectionError(request=MagicMock())

    vs = MagicMock(spec=Chroma)
    settings = Settings(enable_step_back=True)
    rag = RAGService(vs, BrokenLLM(responses=[]), settings)

    original = "Calculame el número 137"
    sb = rag._step_back_question(original)
    assert sb == original


def test_retrieve_fuses_and_deduplicates_step_back_results():
    vs = MagicMock(spec=Chroma)
    vs._collection.count.return_value = 2

    doc1 = Document(
        page_content="Norma IEEE 754 con sesgo 127.",
        metadata={"chunk_id": "chunk_ieee", "source": "ieee.md", "knowledge_base_id": "general"},
    )
    doc2 = Document(
        page_content="Ejemplo de cálculo 137.",
        metadata={"chunk_id": "chunk_calc", "source": "calc.md", "knowledge_base_id": "general"},
    )

    def fake_search(query, k, filter):
        if "137" in query:
            return [(doc2, 0.70), (doc1, 0.60)]
        # step-back query
        return [(doc1, 0.95)]

    vs.similarity_search_with_relevance_scores.side_effect = fake_search

    settings = Settings(min_relevance=0.50, top_k=2)
    rag = RAGService(vs, MagicMock(), settings)

    hits, retrieved, _ = rag._retrieve(
        "Calculame 137",
        step_back_query="Norma IEEE 754 especificaciones",
        kb_id="general",
    )

    assert len(hits) == 2
    # doc1 debe tener el score más alto (0.95) producto de la fusión
    assert hits[0][0].metadata["chunk_id"] == "chunk_ieee"
    assert hits[0][1] == 0.95
    assert hits[1][0].metadata["chunk_id"] == "chunk_calc"
    assert hits[1][1] == 0.70


def test_answer_invokes_step_back_when_enabled():
    fake_llm = FakeListChatModel(
        responses=[
            "¿Cuáles son las reglas de IEEE 754?",  # llamada de step-back
            "Aplicando la norma [1], 137 en binario es 10001001.",  # llamada de generación
        ]
    )
    vs = MagicMock(spec=Chroma)
    vs._collection.count.return_value = 1
    doc = Document(
        page_content="Norma IEEE 754 de precisión simple [1].",
        metadata={"chunk_id": "chunk_1", "source": "norma.md", "knowledge_base_id": "general"},
    )
    vs.similarity_search_with_relevance_scores.return_value = [(doc, 0.90)]

    settings = Settings(enable_step_back=True, step_back_mode="always", min_relevance=0.80)
    rag = RAGService(vs, fake_llm, settings)

    res = rag.answer("Calculame el número 137 en punto flotante")
    assert res.grounded is True
    assert "10001001" in res.answer
    assert len(res.sources) == 1


@pytest.mark.anyio
async def test_stream_answer_invokes_step_back_when_enabled():
    fake_llm = FakeListChatModel(
        responses=[
            "¿Cuáles son las reglas de IEEE 754?",  # llamada de step-back
            "Aplicando la norma [1], 137 en binario es 10001001.",  # llamada de streaming
        ]
    )
    vs = MagicMock(spec=Chroma)
    vs._collection.count.return_value = 1
    doc = Document(
        page_content="Norma IEEE 754 de precisión simple [1].",
        metadata={"chunk_id": "chunk_1", "source": "norma.md", "knowledge_base_id": "general"},
    )
    vs.similarity_search_with_relevance_scores.return_value = [(doc, 0.90)]

    settings = Settings(enable_step_back=True, step_back_mode="always", min_relevance=0.80)
    rag = RAGService(vs, fake_llm, settings)

    events = [ev async for ev in rag.stream_answer("Calculame 137")]
    end_event = next(e for e in events if e["event"] == "end")
    assert end_event["data"]["grounded"] is True
    assert "10001001" in end_event["data"]["answer"]


def test_answer_fallback_skips_step_back_when_initial_hits_found():
    fake_llm = FakeListChatModel(
        responses=["El exponente tiene 8 bits [1]."]  # solo 1 llamada al LLM
    )
    vs = MagicMock(spec=Chroma)
    vs._collection.count.return_value = 1
    doc = Document(
        page_content="IEEE 754 precisión simple usa 8 bits de exponente.",
        metadata={"chunk_id": "chunk_1", "source": "norma.md", "knowledge_base_id": "general"},
    )
    vs.similarity_search_with_relevance_scores.return_value = [(doc, 0.92)]

    settings = Settings(enable_step_back=True, step_back_mode="fallback", min_relevance=0.80)
    rag = RAGService(vs, fake_llm, settings)

    res = rag.answer("¿Cuántos bits tiene el exponente?")
    assert res.grounded is True
    assert "8 bits" in (res.answer or "")
    # No se ejecutó segunda búsqueda vectorial
    assert vs.similarity_search_with_relevance_scores.call_count == 1


def test_answer_fallback_triggers_step_back_when_initial_search_misses():
    fake_llm = FakeListChatModel(
        responses=[
            "Norma IEEE 754 formato precisión simple",
            "Aplicando IEEE 754 [1], el resultado es 10001001.",
        ]
    )
    vs = MagicMock(spec=Chroma)
    vs._collection.count.return_value = 1
    doc = Document(
        page_content="IEEE 754 precisión simple: signo 1 bit, exponente 8 bits, mantisa 23 bits.",
        metadata={"chunk_id": "chunk_1", "source": "norma.md", "knowledge_base_id": "general"},
    )

    def mock_search(query: str, k: int, filter: dict):
        if "137" in query:
            return [(doc, 0.65)]
        return [(doc, 0.94)]

    vs.similarity_search_with_relevance_scores.side_effect = mock_search
    settings = Settings(enable_step_back=True, step_back_mode="fallback", min_relevance=0.80)
    rag = RAGService(vs, fake_llm, settings)

    res = rag.answer("Calculame el número 137 en precisión simple")
    assert res.grounded is True
    assert "10001001" in (res.answer or "")
    # Exactamente 2 búsquedas (1 inicial + 1 step-back, sin repetir la inicial)
    assert vs.similarity_search_with_relevance_scores.call_count == 2


@pytest.mark.anyio
async def test_stream_answer_fallback_skips_and_triggers_step_back():
    doc = Document(
        page_content="IEEE 754 precisión simple: signo 1 bit, exponente 8 bits, mantisa 23 bits.",
        metadata={"chunk_id": "chunk_1", "source": "norma.md", "knowledge_base_id": "general"},
    )

    # Caso 1: hay hits iniciales -> salta step-back
    vs_hit = MagicMock(spec=Chroma)
    vs_hit._collection.count.return_value = 1
    vs_hit.similarity_search_with_relevance_scores.return_value = [(doc, 0.91)]
    llm_hit = FakeListChatModel(responses=["Usa 8 bits de exponente [1]."])
    rag_hit = RAGService(
        vs_hit,
        llm_hit,
        Settings(enable_step_back=True, step_back_mode="fallback", min_relevance=0.80),
    )
    events_hit = [ev async for ev in rag_hit.stream_answer("¿Bits del exponente?")]
    end_hit = next(e for e in events_hit if e["event"] == "end")
    assert end_hit["data"]["grounded"] is True
    assert vs_hit.similarity_search_with_relevance_scores.call_count == 1

    # Caso 2: falla búsqueda inicial -> dispara step-back de respaldo
    vs_miss = MagicMock(spec=Chroma)
    vs_miss._collection.count.return_value = 1
    vs_miss.similarity_search_with_relevance_scores.side_effect = lambda query, k, filter: (
        [(doc, 0.60)] if "137" in query else [(doc, 0.95)]
    )
    llm_miss = FakeListChatModel(
        responses=[
            "Especificación IEEE 754 precisión simple",
            "Con IEEE 754 [1], 137 se codifica así.",
        ]
    )
    rag_miss = RAGService(
        vs_miss,
        llm_miss,
        Settings(enable_step_back=True, step_back_mode="fallback", min_relevance=0.80),
    )
    events_miss = [ev async for ev in rag_miss.stream_answer("Calculame 137 en flotante")]
    end_miss = next(e for e in events_miss if e["event"] == "end")
    assert end_miss["data"]["grounded"] is True
    assert "137" in end_miss["data"]["answer"]
    assert vs_miss.similarity_search_with_relevance_scores.call_count == 2
