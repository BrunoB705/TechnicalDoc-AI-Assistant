from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from app.config import Settings
from app.conversations.service import ConversationService
from app.rag.prompts import build_llm_fallback_messages
from app.rag.service import RAGService


def _make_settings(tmp_path: Path, **overrides) -> Settings:
    return Settings(
        openai_api_key="test-key",
        chroma_dir=tmp_path / "chroma",
        docs_dir=tmp_path / "docs",
        catalog_path=tmp_path / "catalog.sqlite3",
        chat_images_dir=tmp_path / "chat_images",
        chat_files_dir=tmp_path / "chat_files",
        enable_mcp=False,
        enable_step_back=False,
        warmup_embeddings=False,
        **overrides,
    )


def test_build_llm_fallback_messages_includes_partial_context_and_question():
    msgs = build_llm_fallback_messages(
        question="¿Qué es un multiplexor 4 a 1?",
        partial_context="[1] Un MUX selecciona una de N entradas.",
        mode="explain",
        concise_mode=True,
    )
    assert len(msgs) == 2
    assert "conocimiento" in msgs[0].content.lower()
    assert "multiplexor 4 a 1" in msgs[1].content
    assert "Un MUX selecciona" in msgs[1].content


def test_conversation_persists_alternative_answer(tmp_path: Path):
    settings = _make_settings(tmp_path)
    conv_svc = ConversationService(settings)
    conv = conv_svc.create_conversation(title="Fallback test", kb_id="general")
    conv_svc.record_turn(
        conv.id,
        "¿Qué es un flip-flop JK?",
        None,
        grounded=False,
        reason="empty_knowledge_base",
        message="La base 'general' no contiene documentos cargados.",
    )
    conv_svc.set_latest_alternative_answer(
        conv.id, "Un flip-flop JK es un biestable con entradas J y K."
    )
    detail = conv_svc.get_conversation(conv.id)
    assert detail.messages[-1].alternative_answer == (
        "Un flip-flop JK es un biestable con entradas J y K."
    )


def test_query_fallback_endpoint_generates_and_persists_alternative(tmp_path: Path):
    settings = _make_settings(tmp_path)
    vs = MagicMock()
    vs._collection.count.return_value = 0
    vs.similarity_search_with_relevance_scores.return_value = []

    kb_svc = MagicMock()
    kb = MagicMock()
    kb.id = "general"
    kb.name = "General"
    kb.chunks = 0
    kb_svc.get_knowledge_base.return_value = kb

    llm = MagicMock()
    bound_llm = MagicMock()
    bound_llm.invoke.return_value = AIMessage(content="Respuesta del LLM sobre flip-flop JK.")
    llm.bind.return_value = bound_llm
    llm.invoke.return_value = AIMessage(content="Respuesta del LLM sobre flip-flop JK.")

    service = RAGService(vectorstore=vs, llm=llm, settings=settings, kb_service=kb_svc)
    conv = service.conversation_service.create_conversation(title="Test", kb_id="general")
    service.conversation_service.record_turn(
        conv.id,
        "¿Qué es un flip-flop JK?",
        None,
        grounded=False,
        reason="empty_knowledge_base",
        message="La base 'general' no contiene documentos cargados.",
    )

    from app.dependencies import get_rag_service
    from app.main import app

    app.dependency_overrides[get_rag_service] = lambda: service
    try:
        client = TestClient(app)
        resp = client.post(
            "/query/fallback",
            json={
                "question": "¿Qué es un flip-flop JK?",
                "knowledge_base_id": "general",
                "conversation_id": conv.id,
                "strict_mode": False,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["grounded"] is True
        assert data["reason"] == "llm_fallback"
        assert "flip-flop JK" in data["answer"]

        detail = service.conversation_service.get_conversation(conv.id)
        assert "flip-flop JK" in (detail.messages[-1].alternative_answer or "")

        # Strict mode bloquea el fallback
        resp_strict = client.post(
            "/query/fallback",
            json={
                "question": "¿Qué es un flip-flop JK?",
                "knowledge_base_id": "general",
                "strict_mode": True,
            },
        )
        assert resp_strict.status_code == 200
        assert resp_strict.json()["grounded"] is False
    finally:
        app.dependency_overrides.clear()


def test_query_fallback_uses_partial_context_when_kb_not_empty(tmp_path: Path):
    settings = _make_settings(tmp_path)
    doc = Document(
        page_content="Un registro almacena N bits.",
        metadata={"source": "reg.pdf", "page": 1, "knowledge_base_id": "general"},
    )
    vs = MagicMock()
    vs._collection.count.return_value = 1
    vs.similarity_search_with_relevance_scores.return_value = [(doc, 0.40)]

    kb_svc = MagicMock()
    kb = MagicMock()
    kb.id = "general"
    kb.name = "General"
    kb.chunks = 1
    kb_svc.get_knowledge_base.return_value = kb

    llm = MagicMock()
    llm.invoke.return_value = AIMessage(content="Combinando registro + conocimiento general.")

    service = RAGService(vectorstore=vs, llm=llm, settings=settings, kb_service=kb_svc)
    res = service.answer_llm_fallback("Explicame registros PISO", knowledge_base_id="general")
    assert res.grounded is True
    assert res.reason == "llm_fallback"
    sent_msgs = llm.invoke.call_args[0][0]
    assert "Un registro almacena N bits" in sent_msgs[1].content
