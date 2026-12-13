import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from app.config import Settings
from app.exceptions import ReadOnlyModeError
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


def _make_service(
    tmp_path: Path,
    *,
    hits: list[tuple[Document, float]] | None = None,
    llm_text: str = "# Resumen de Caché\n\nContenido técnico.",
    is_empty_kb: bool = False,
    **setting_overrides,
) -> tuple[RAGService, MagicMock]:
    settings = _make_settings(tmp_path, **setting_overrides)
    vs = MagicMock()
    vs._collection.count.return_value = 0 if is_empty_kb else 1
    vs.similarity_search_with_relevance_scores.return_value = hits or []

    kb_service = MagicMock()
    kb = MagicMock()
    kb.id = "general"
    kb.name = "General"
    kb.chunks = 0 if is_empty_kb else 1
    kb_service.get_knowledge_base.return_value = kb

    llm = MagicMock()
    bound_llm = MagicMock()
    bound_llm.invoke.return_value = AIMessage(content=llm_text)
    bound_llm.ainvoke = AsyncMock(return_value=AIMessage(content=llm_text))
    llm.bind.return_value = bound_llm
    llm.invoke.return_value = AIMessage(content=llm_text)
    llm.ainvoke = AsyncMock(return_value=AIMessage(content=llm_text))

    pdf_gen = MagicMock()
    pdf_gen.compile_markdown_to_pdf_sync.return_value = b"%PDF-1.4\nmock-pdf"
    pdf_gen.compile_markdown_to_pdf = AsyncMock(return_value=b"%PDF-1.4\nmock-pdf")

    service = RAGService(
        vectorstore=vs,
        llm=llm,
        settings=settings,
        kb_service=kb_service,
        pdf_generator=pdf_gen,
    )
    return service, pdf_gen


def test_pdf_strict_false_empty_kb_generates_from_general_knowledge(tmp_path: Path):
    service, pdf_gen = _make_service(tmp_path, is_empty_kb=True)
    conv = service.conversation_service.create_conversation(title="Test", kb_id="general")

    res = service.answer(
        "Resumen de memoria caché",
        conversation_id=conv.id,
        strict_mode=False,
        generate_pdf=True,
    )
    assert res.grounded is True
    assert len(res.attachments) == 1
    att = res.attachments[0]
    assert att["mime_type"] == "application/pdf"
    assert att["url"].startswith(f"/conversations/{conv.id}/files/")
    assert "Resumen de Caché" in (res.answer or "")
    pdf_gen.compile_markdown_to_pdf_sync.assert_called_once()


def test_pdf_strict_true_empty_kb_abstains(tmp_path: Path):
    service, pdf_gen = _make_service(tmp_path, is_empty_kb=True)
    conv = service.conversation_service.create_conversation(title="Test", kb_id="general")

    res = service.answer(
        "Resumen de memoria caché",
        conversation_id=conv.id,
        strict_mode=True,
        generate_pdf=True,
    )
    assert res.grounded is False
    assert res.reason == "empty_knowledge_base"
    assert res.attachments == []
    pdf_gen.compile_markdown_to_pdf_sync.assert_not_called()


def test_pdf_strict_true_with_hits_strips_citations_before_compile(tmp_path: Path):
    doc = Document(
        page_content="La memoria caché almacena bloques frecuentes.",
        metadata={"source": "apunte.pdf", "page": 1, "knowledge_base_id": "general"},
    )
    service, pdf_gen = _make_service(
        tmp_path,
        hits=[(doc, 0.92)],
        llm_text="# Memoria Caché\n\nLa caché guarda bloques frecuentes [1].",
    )
    conv = service.conversation_service.create_conversation(title="Test", kb_id="general")

    res = service.answer(
        "Resumen de caché",
        conversation_id=conv.id,
        strict_mode=True,
        generate_pdf=True,
    )
    assert res.grounded is True
    assert len(res.attachments) == 1
    compiled_md = pdf_gen.compile_markdown_to_pdf_sync.call_args.args[0]
    assert "[1]" not in compiled_md


def test_pdf_read_only_mode_with_conversation_raises(tmp_path: Path):
    service, _ = _make_service(tmp_path, is_empty_kb=True, read_only_mode=True)
    with pytest.raises(ReadOnlyModeError):
        service.answer(
            "Resumen de caché",
            conversation_id="conv-1",
            strict_mode=False,
            generate_pdf=True,
        )


def test_pdf_without_conversation_returns_data_uri(tmp_path: Path):
    service, _ = _make_service(tmp_path, is_empty_kb=True)
    res = service.answer(
        "Resumen de caché",
        conversation_id=None,
        strict_mode=False,
        generate_pdf=True,
    )
    assert res.grounded is True
    assert len(res.attachments) == 1
    assert res.attachments[0]["url"].startswith("data:application/pdf;base64,")


def test_stream_answer_pdf_emits_status_and_end_without_raw_tokens(tmp_path: Path):
    service, _ = _make_service(tmp_path, is_empty_kb=True)
    conv = service.conversation_service.create_conversation(title="Test", kb_id="general")

    async def collect():
        events = []
        async for ev in service.stream_answer(
            "Resumen de caché",
            conversation_id=conv.id,
            strict_mode=False,
            generate_pdf=True,
        ):
            events.append(ev)
        return events

    events = asyncio.run(collect())
    event_names = [e["event"] for e in events]
    assert "token" not in event_names
    assert "status" in event_names
    assert event_names[-1] == "end"
    end_data = events[-1]["data"]
    assert end_data["grounded"] is True
    assert len(end_data["attachments"]) == 1
    assert end_data["attachments"][0]["mime_type"] == "application/pdf"


def test_stream_answer_pdf_error_yields_error_event(tmp_path: Path):
    from app.exceptions import PDFGenerationError

    service, pdf_gen = _make_service(tmp_path, is_empty_kb=True)
    pdf_gen.compile_markdown_to_pdf = AsyncMock(
        side_effect=PDFGenerationError("Falta instalar Chromium")
    )
    conv = service.conversation_service.create_conversation(title="Test", kb_id="general")

    async def collect():
        return [
            ev
            async for ev in service.stream_answer(
                "Resumen de caché",
                conversation_id=conv.id,
                strict_mode=False,
                generate_pdf=True,
            )
        ]

    events = asyncio.run(collect())
    assert events[-1]["event"] == "error"
    assert "Chromium" in events[-1]["data"]["detail"]


def test_pdf_strict_true_preserves_code_indentation_and_array_indices(tmp_path: Path):
    doc = Document(
        page_content="La memoria caché usa arreglos.",
        metadata={"source": "apunte.pdf", "page": 1, "knowledge_base_id": "general"},
    )
    md = (
        "# Caché\n\n"
        "La caché usa arreglos [1].\n\n"
        "```python\ndef f(arr):\n    return arr[0] + arr[9]\n```\n"
    )
    service, pdf_gen = _make_service(tmp_path, hits=[(doc, 0.92)], llm_text=md)
    conv = service.conversation_service.create_conversation(title="Test", kb_id="general")

    res = service.answer(
        "Resumen de caché",
        conversation_id=conv.id,
        strict_mode=True,
        generate_pdf=True,
    )
    assert res.grounded is True
    compiled_md = pdf_gen.compile_markdown_to_pdf_sync.call_args.args[0]
    assert "    return arr[0] + arr[9]" in compiled_md
    assert "[1]" not in compiled_md.splitlines()[2]


def test_with_max_tokens_binds_num_predict_for_ollama(tmp_path: Path):
    service, _ = _make_service(tmp_path, is_empty_kb=True)
    ollama_llm = MagicMock()
    ollama_llm._llm_type = "chat-ollama"
    service._with_max_tokens(ollama_llm, 4096)
    ollama_llm.bind.assert_called_once_with(num_predict=4096)


def test_pdf_not_hits_with_mcp_keyword_still_generates_pdf(tmp_path: Path):
    service, pdf_gen = _make_service(tmp_path, is_empty_kb=False, hits=[])
    service.mcp_manager = MagicMock()
    service.mcp_manager.list_tools.return_value = [MagicMock(name="logic_circuit")]
    conv = service.conversation_service.create_conversation(title="Test", kb_id="general")

    res = service.answer(
        "Compuertas XOR",
        conversation_id=conv.id,
        strict_mode=False,
        generate_pdf=True,
    )
    assert res.grounded is True
    assert any(a["mime_type"] == "application/pdf" for a in res.attachments)
    pdf_gen.compile_markdown_to_pdf_sync.assert_called_once()


def test_stream_answer_pdf_empty_llm_response_yields_error(tmp_path: Path):
    service, pdf_gen = _make_service(tmp_path, is_empty_kb=True, llm_text="   ")
    conv = service.conversation_service.create_conversation(title="Test", kb_id="general")

    async def collect():
        return [
            ev
            async for ev in service.stream_answer(
                "Resumen de caché",
                conversation_id=conv.id,
                strict_mode=False,
                generate_pdf=True,
            )
        ]

    events = asyncio.run(collect())
    assert events[-1]["event"] == "error"
    assert events[-1]["data"]["error"] == "pdf_generation_failed"
    pdf_gen.compile_markdown_to_pdf.assert_not_called()
