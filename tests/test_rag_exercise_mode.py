import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from app.config import Settings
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
        min_relevance=0.6,
        **overrides,
    )


def _make_service(
    tmp_path: Path,
    *,
    hits: list[tuple[Document, float]] | None = None,
    llm_responses: list[str] | None = None,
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

    responses = list(llm_responses or ["Respuesta normal [1]"])

    def _next_msg(*_args, **_kwargs):
        text = responses.pop(0) if responses else "OK [1]"
        return AIMessage(content=text)

    async def _anext_msg(*_args, **_kwargs):
        return _next_msg()

    llm = MagicMock()
    bound_llm = MagicMock()
    bound_llm.invoke.side_effect = _next_msg
    bound_llm.ainvoke = AsyncMock(side_effect=_anext_msg)
    bound_llm.side_effect = _next_msg
    llm.bind.return_value = bound_llm
    llm.invoke.side_effect = _next_msg
    llm.ainvoke = AsyncMock(side_effect=_anext_msg)
    llm.side_effect = _next_msg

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


def test_generate_mode_returns_collapsible_solution_in_chat(tmp_path: Path):
    doc = Document(
        page_content=(
            "IEEE 754 simple precisión usa 1 bit de signo, 8 de exponente (sesgo 127) "
            "y 23 de mantisa."
        ),
        metadata={"source": "ieee754.pdf", "page": 3, "knowledge_base_id": "general"},
    )
    gen_json = json.dumps(
        {
            "exercises": [
                {
                    "title": "Conversión a IEEE 754",
                    "topic": "IEEE 754",
                    "statement": "Convertí $-18.375_{10}$ a IEEE 754 simple precisión.",
                }
            ]
        }
    )
    sol_text = "Signo=1, Exponente=$127+4=131$, Mantisa=... [1]"

    service, _ = _make_service(
        tmp_path,
        hits=[(doc, 0.72)],
        llm_responses=[gen_json, sol_text],
    )
    res = service.answer(
        "Generame un ejercicio de IEEE 754",
        pedagogical_mode="generate",
        strict_mode=True,
    )

    assert res.grounded is True
    assert res.pedagogical_mode == "generate"
    assert res.answer is not None
    assert "<details" in res.answer
    assert "<summary>Ver solución</summary>" in res.answer
    assert "-18.375" in res.answer
    assert "Signo=1" in res.answer
    assert len(res.sources) == 1


def test_generate_mode_with_pdf_separates_statements_and_solutions(tmp_path: Path):
    doc = Document(
        page_content="Complemento a 2 en 8 bits representa enteros de -128 a 127.",
        metadata={"source": "enteros.pdf", "page": 1, "knowledge_base_id": "general"},
    )
    gen_json = json.dumps(
        {
            "exercises": [
                {
                    "title": "Entero negativo C2",
                    "topic": "Complemento a 2",
                    "statement": "Representá $-41_{10}$ en C2 de 8 bits.",
                }
            ]
        }
    )
    sol_text = "El resultado es $11010111_2$ [1]."

    service, pdf_gen = _make_service(
        tmp_path,
        hits=[(doc, 0.75)],
        llm_responses=[gen_json, sol_text],
    )
    conv = service.conversation_service.create_conversation(title="Test", kb_id="general")
    res = service.answer(
        "Armame una guía en PDF de complemento a 2",
        conversation_id=conv.id,
        pedagogical_mode="generate",
        generate_pdf=True,
    )

    assert res.grounded is True
    assert len(res.attachments) == 1
    assert res.attachments[0]["mime_type"] == "application/pdf"
    compiled_md = pdf_gen.compile_markdown_to_pdf_sync.call_args[0][0]
    assert "## Enunciados" in compiled_md
    assert "## Soluciones" in compiled_md
    assert compiled_md.index("## Enunciados") < compiled_md.index("## Soluciones")


def test_generate_mode_empty_kb_returns_empty_error(tmp_path: Path):
    service, _ = _make_service(tmp_path, is_empty_kb=True)
    res = service.answer(
        "Generame un ejercicio de redes",
        pedagogical_mode="generate",
        generate_pdf=True,
    )
    assert res.grounded is False
    assert res.reason == "empty_knowledge_base"


def test_auto_mode_never_triggers_exercise_generator(tmp_path: Path):
    doc = Document(
        page_content="IEEE 754 simple precisión.",
        metadata={"source": "ieee754.pdf", "page": 1, "knowledge_base_id": "general"},
    )
    service, _ = _make_service(
        tmp_path,
        hits=[(doc, 0.75)],
        llm_responses=["Explicación estándar [1]."],
    )
    with patch("app.rag.service.generate_exercises_pipeline") as mock_gen:
        res = service.answer(
            "Generame un ejercicio de IEEE 754",
            pedagogical_mode="auto",
        )
    mock_gen.assert_not_called()
    assert res.grounded is True


def test_generate_mode_stream_emits_answer_and_done(tmp_path: Path):
    doc = Document(
        page_content=(
            "IEEE 754 simple precisión usa 1 bit de signo, 8 de exponente y 23 de mantisa."
        ),
        metadata={"source": "ieee754.pdf", "page": 3, "knowledge_base_id": "general"},
    )
    gen_json = json.dumps(
        {
            "exercises": [
                {
                    "title": "Conversión IEEE 754",
                    "topic": "IEEE 754",
                    "statement": "Convertí $23.125_{10}$ a IEEE 754.",
                }
            ]
        }
    )
    sol_text = "Resultado: 0 10000011 0111001... [1]"
    service, _ = _make_service(
        tmp_path,
        hits=[(doc, 0.70)],
        llm_responses=[gen_json, sol_text],
    )

    async def _collect():
        events = []
        async for ev in service.stream_answer(
            "Generame un ejercicio de IEEE 754",
            pedagogical_mode="generate",
        ):
            events.append(ev)
        return events

    events = asyncio.run(_collect())
    event_types = [e["event"] for e in events]
    assert "end" in event_types
    end_ev = [e for e in events if e["event"] == "end"][-1]
    assert end_ev["data"]["grounded"] is True
    assert "<details" in end_ev["data"]["answer"]
