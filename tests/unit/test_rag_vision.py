import base64
from collections.abc import AsyncIterator
from typing import Any

import pytest
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import Field

from app.conversations.images import validate_and_decode_image
from app.conversations.service import ConversationService
from app.exceptions import VisionNotSupportedError
from app.ingestion.pipeline import ingest_directory
from app.knowledge_bases.service import KnowledgeBaseService
from app.rag.prompts import NO_EVIDENCE
from app.rag.service import RAGService
from tests.conftest import FIXTURES

VALID_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
    b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
)


class FakeVisionLLM(BaseChatModel):
    responses: list[str]
    calls: list[list[BaseMessage]] = Field(default_factory=list)
    idx: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake-vision"

    def _next_text(self) -> str:
        text = self.responses[min(self.idx, len(self.responses) - 1)]
        self.idx += 1
        return text

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls.append(messages)
        msg = AIMessage(content=self._next_text())
        return ChatResult(generations=[ChatGeneration(message=msg)])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        return self._generate(messages, stop, None, **kwargs)

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        self.calls.append(messages)
        text = self._next_text()
        for tok in text.split(" "):
            yield ChatGenerationChunk(message=AIMessageChunk(content=tok + " "))


def _sample_image():
    return validate_and_decode_image(base64.b64encode(VALID_PNG).decode("ascii"), "image/png")


def _has_image_url(messages: list[BaseMessage]) -> bool:
    for m in messages:
        if isinstance(m.content, list) and any(
            isinstance(b, dict) and b.get("type") == "image_url" for b in m.content
        ):
            return True
    return False


def test_image_blocked_on_local_profile(vectorstore, settings):
    llm = FakeVisionLLM(responses=["ok"])
    s_local = (
        settings.model_copy(default_llm_profile="local")
        if False
        else settings.model_copy(update={"default_llm_profile": "local"})
    )
    svc = RAGService(vectorstore, llm, s_local)
    with pytest.raises(VisionNotSupportedError):
        svc.validate_vision_profile(None)
    with pytest.raises(VisionNotSupportedError):
        svc.answer("Qué ves?", llm_profile="local", image=_sample_image())


def test_image_matches_kb_returns_grounded_with_citations_and_persists_attachment(
    vectorstore, settings, tmp_path
):
    s = settings.model_copy(
        update={
            "default_llm_profile": "opencode",
            "chat_images_dir": tmp_path / "chat_images",
            "min_relevance": -10.0,
        }
    )
    ingest_directory(FIXTURES, vectorstore, s)
    kb_svc = KnowledgeBaseService(vectorstore, s)
    conv_svc = ConversationService(s)
    conv = conv_svc.create_conversation(kb_id="general")

    llm = FakeVisionLLM(
        responses=[
            "Captura de pantalla con configuración de puerto del servidor.",
            "Según la documentación, el puerto configurado por defecto es 8000 [1].",
        ]
    )
    svc = RAGService(vectorstore, llm, s, kb_service=kb_svc, conversation_service=conv_svc)
    res = svc.answer(
        "",
        conversation_id=conv.id,
        llm_profile="opencode",
        image=_sample_image(),
    )

    assert res.grounded is True
    assert res.reason is None
    assert len(res.sources) == 1
    assert "8000" in (res.answer or "")
    assert len(llm.calls) == 2
    assert _has_image_url(llm.calls[0])
    assert _has_image_url(llm.calls[1])

    detail = conv_svc.get_conversation(conv.id)
    assert len(detail.messages[0].attachments) == 1
    att = detail.messages[0].attachments[0]
    assert (s.chat_images_dir / conv.id / f"{att['id']}.png").exists()
    history = conv_svc.get_recent_history(conv.id)
    assert "configuración de puerto" in history[0][1]


def test_image_no_kb_match_falls_back_to_visual_direct(vectorstore, settings, tmp_path):
    s = settings.model_copy(
        update={
            "default_llm_profile": "opencode",
            "chat_images_dir": tmp_path / "chat_images",
            "min_relevance": 0.99,
        }
    )
    kb_svc = KnowledgeBaseService(vectorstore, s)
    conv_svc = ConversationService(s)
    conv = conv_svc.create_conversation(kb_id="general")

    llm = FakeVisionLLM(
        responses=[
            "Diagrama de un circuito RC en serie.",
            "Se observa un circuito RC; la constante de tiempo es tau = R * C.",
        ]
    )
    svc = RAGService(vectorstore, llm, s, kb_service=kb_svc, conversation_service=conv_svc)
    res = svc.answer(
        "Explicame esto",
        conversation_id=conv.id,
        llm_profile="opencode",
        image=_sample_image(),
    )

    assert res.grounded is True
    assert res.reason == "visual_direct"
    assert res.sources == []
    assert "circuito RC" in (res.answer or "")


def test_image_kb_false_positive_no_evidence_falls_back_to_visual_direct(
    vectorstore, settings, tmp_path
):
    s = settings.model_copy(
        update={
            "default_llm_profile": "opencode",
            "chat_images_dir": tmp_path / "chat_images",
            "min_relevance": -10.0,
        }
    )
    ingest_directory(FIXTURES, vectorstore, s)
    kb_svc = KnowledgeBaseService(vectorstore, s)

    llm = FakeVisionLLM(
        responses=[
            "Ecuación cuadrática x^2 - 5x + 6 = 0.",
            NO_EVIDENCE,
            "Las raíces de la ecuación en la imagen son x = 2 y x = 3.",
        ]
    )
    svc = RAGService(vectorstore, llm, s, kb_service=kb_svc)
    res = svc.answer("Resolvé esto", llm_profile="opencode", image=_sample_image())

    assert res.grounded is True
    assert res.reason == "visual_direct"
    assert res.sources == []
    assert "x = 2" in (res.answer or "")


def test_image_strict_mode_abstains_when_kb_missing_or_no_citations(
    vectorstore, settings, tmp_path
):
    s = settings.model_copy(
        update={
            "default_llm_profile": "opencode",
            "chat_images_dir": tmp_path / "chat_images",
            "min_relevance": -10.0,
        }
    )
    kb_svc = KnowledgeBaseService(vectorstore, s)
    llm_empty = FakeVisionLLM(responses=["Imagen cualquiera"])
    svc_empty = RAGService(vectorstore, llm_empty, s, kb_service=kb_svc)
    res_empty = svc_empty.answer(
        "Explicá", llm_profile="opencode", strict_mode=True, image=_sample_image()
    )
    assert res_empty.grounded is False
    assert res_empty.reason == "empty_knowledge_base"

    ingest_directory(FIXTURES, vectorstore, s)
    llm_nocite = FakeVisionLLM(
        responses=[
            "Texto sobre servidores",
            "Explicación sin citar fuentes",
            "Sigue sin citar fuentes",
        ]
    )
    svc_hit = RAGService(vectorstore, llm_nocite, s, kb_service=kb_svc)
    res_nocite = svc_hit.answer(
        "Explicá", llm_profile="opencode", strict_mode=True, image=_sample_image()
    )
    assert res_nocite.grounded is False
    assert res_nocite.reason == "no_citations"


@pytest.mark.anyio
async def test_image_stream_answer_visual_direct_and_read_only_mode(
    vectorstore, settings, tmp_path
):
    s = settings.model_copy(
        update={
            "default_llm_profile": "opencode",
            "chat_images_dir": tmp_path / "chat_images",
            "read_only_mode": True,
        }
    )
    kb_svc = KnowledgeBaseService(vectorstore, s)
    conv_svc = ConversationService(s)
    llm = FakeVisionLLM(
        responses=[
            "Código Python con división por cero.",
            "El error ocurre porque el denominador vale 0.",
        ]
    )
    svc = RAGService(vectorstore, llm, s, kb_service=kb_svc, conversation_service=conv_svc)
    events = []
    async for ev in svc.stream_answer("¿Qué falla?", llm_profile="opencode", image=_sample_image()):
        events.append(ev)

    end_ev = [e for e in events if e["event"] == "end"][-1]
    assert end_ev["data"]["grounded"] is True
    assert end_ev["data"]["reason"] == "visual_direct"
    assert "denominador" in end_ev["data"]["answer"]
    assert not (tmp_path / "chat_images").exists()


def test_bind_session_headers_strips_non_ascii_from_title(vectorstore, settings):
    class FakeOpenAILLM(FakeVisionLLM):
        @property
        def _llm_type(self) -> str:
            return "openai-chat"

        def bind(self, **kwargs: Any):
            return kwargs

    conv_svc = ConversationService(settings)
    conv = conv_svc.create_conversation(
        title="¿Cómo se resuelve la representación?", kb_id="general"
    )
    svc = RAGService(
        vectorstore, FakeOpenAILLM(responses=[]), settings, conversation_service=conv_svc
    )
    bound = svc._bind_session_headers(svc.llm, conv.id)
    title_hdr = bound["extra_headers"]["X-AgentScope-Title"]
    title_hdr.encode("ascii")
    assert "Como se resuelve la representacion?" in title_hdr


@pytest.mark.anyio
async def test_visual_direct_stream_empty_falls_back_to_ainvoke(vectorstore, settings, tmp_path):
    class EmptyStreamFallbackLLM(FakeVisionLLM):
        async def astream(self, messages, **_kwargs):
            # Primera llamada (visual_direct) hace stream vacío
            if False:
                yield None

    s = settings.model_copy(
        update={
            "default_llm_profile": "opencode",
            "chat_images_dir": tmp_path / "chat_images",
        }
    )
    kb_svc = KnowledgeBaseService(vectorstore, s)
    llm = EmptyStreamFallbackLLM(
        responses=[
            "Circuito con dos multiplexores.",
            "El cable de selección S0 está invertido.",
        ]
    )
    svc = RAGService(vectorstore, llm, s, kb_service=kb_svc)
    events = []
    async for ev in svc.stream_answer(
        "¿Qué está mal?", llm_profile="opencode", image=_sample_image()
    ):
        events.append(ev)

    end_ev = [e for e in events if e["event"] == "end"][-1]
    assert end_ev["data"]["grounded"] is True
    assert "selección S0" in end_ev["data"]["answer"]


@pytest.mark.anyio
async def test_visual_direct_empty_response_returns_ungrounded(vectorstore, settings, tmp_path):
    class AlwaysEmptyVisionLLM(FakeVisionLLM):
        async def astream(self, messages, **_kwargs):
            if False:
                yield None

    s = settings.model_copy(
        update={
            "default_llm_profile": "opencode",
            "chat_images_dir": tmp_path / "chat_images",
        }
    )
    kb_svc = KnowledgeBaseService(vectorstore, s)
    llm = AlwaysEmptyVisionLLM(responses=["Circuito MUX.", ""])
    svc = RAGService(vectorstore, llm, s, kb_service=kb_svc)
    events = []
    async for ev in svc.stream_answer(
        "¿Qué está mal?", llm_profile="opencode", image=_sample_image()
    ):
        events.append(ev)

    end_ev = [e for e in events if e["event"] == "end"][-1]
    assert end_ev["data"]["grounded"] is False
    assert end_ev["data"]["message"]
