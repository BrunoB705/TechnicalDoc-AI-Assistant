import json
import logging
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel

from app.config import Settings
from app.conversations.images import ValidatedImage, save_chat_image
from app.exceptions import VisionNotSupportedError
from app.rag.llm_utils import (
    ainvoke_llm_text,
    coerce_text_content,
    invoke_llm_text,
    with_max_tokens,
)
from app.rag.prompts import build_vision_extract_messages, build_visual_direct_messages
from app.rag.types import (
    LLM_CONNECTION_ERRORS,
    LLM_UNAVAILABLE_MSG,
    QueryResult,
    SourceHit,
    build_end_event,
)

logger = logging.getLogger("rag")


class VisionFlow:
    """Flujo multimodal: validación de perfil, persistencia, extracción y modo visual directo."""

    def __init__(
        self,
        get_settings: Callable[[], Settings],
        get_default_llm: Callable[[], BaseChatModel],
        save_turn_fn: Callable[..., None],
        log_fn: Callable[..., None],
    ) -> None:
        self._get_settings = get_settings
        self._get_default_llm = get_default_llm
        self._save_turn = save_turn_fn
        self._log = log_fn

    def validate_vision_profile(self, llm_profile: str | None) -> None:
        """Valida que el perfil de LLM resuelto soporte análisis de imágenes."""
        profile = llm_profile or self._get_settings().default_llm_profile
        if profile != "opencode":
            raise VisionNotSupportedError(
                "Adjuntar imágenes solo está disponible con el perfil OpenCode Go."
            )

    def prepare_attachments(
        self,
        conversation_id: str | None,
        image: ValidatedImage | None,
        description: str,
    ) -> list[dict] | None:
        settings = self._get_settings()
        if image is None or not conversation_id or settings.read_only_mode:
            return None
        image_id, _ = save_chat_image(settings.chat_images_dir, conversation_id, image)
        return [
            {
                "id": image_id,
                "mime_type": image.mime_type,
                "filename": image.filename,
                "url": f"/conversations/{conversation_id}/images/{image_id}",
                "description": description,
            }
        ]

    def extract_image_description(
        self, image: ValidatedImage, question: str, llm: BaseChatModel | None = None
    ) -> str:
        active_llm = with_max_tokens(llm or self._get_default_llm(), 512)
        msgs = build_vision_extract_messages(image.data_uri, question)
        return invoke_llm_text(active_llm, msgs, coerce=False)

    async def aextract_image_description(
        self, image: ValidatedImage, question: str, llm: BaseChatModel | None = None
    ) -> str:
        active_llm = with_max_tokens(llm or self._get_default_llm(), 512)
        msgs = build_vision_extract_messages(image.data_uri, question)
        return await ainvoke_llm_text(active_llm, msgs, coerce=False)

    def generate_visual_direct(
        self,
        question: str,
        image_data_uri: str,
        history: list[tuple[str, str]] | None = None,
        pedagogical_mode: str = "auto",
        verification_hint: str | None = None,
        llm: BaseChatModel | None = None,
    ) -> str:
        active_llm = llm or self._get_default_llm()
        msgs = build_visual_direct_messages(
            question=question,
            image_data_uri=image_data_uri,
            history=history,
            mode=pedagogical_mode,
            verification_hint=verification_hint,
        )
        return invoke_llm_text(active_llm, msgs, coerce=True)

    async def agenerate_visual_direct(
        self,
        question: str,
        image_data_uri: str,
        history: list[tuple[str, str]] | None = None,
        pedagogical_mode: str = "auto",
        verification_hint: str | None = None,
        llm: BaseChatModel | None = None,
    ) -> str:
        active_llm = llm or self._get_default_llm()
        msgs = build_visual_direct_messages(
            question=question,
            image_data_uri=image_data_uri,
            history=history,
            mode=pedagogical_mode,
            verification_hint=verification_hint,
        )
        return await ainvoke_llm_text(active_llm, msgs, coerce=True)

    def build_visual_direct_result(
        self,
        answer: str,
        question: str,
        retrieved: list[SourceHit],
        hits: list[tuple[Document, float]],
        retrieval_ms: int,
        t1: float,
        kb_id: str,
        conversation_id: str | None = None,
        pedagogical_mode: str = "auto",
        strict_mode: bool = False,
        tool_data: dict[str, Any] | None = None,
    ) -> QueryResult:
        generation_ms = int((time.perf_counter() - t1) * 1000)
        clean_answer = (answer or "").strip()
        if not clean_answer:
            self._log(
                question,
                retrieval_ms,
                generation_ms,
                len(retrieved),
                len(hits),
                "model_refused",
                0,
                kb_id=kb_id,
            )
            return QueryResult(
                None,
                False,
                sources=[],
                retrieved=retrieved,
                reason="model_refused",
                message=(
                    "El modelo de visión no devolvió respuesta para la imagen. "
                    "Verificá el proveedor o reintentá."
                ),
                knowledge_base_id=kb_id,
                conversation_id=conversation_id,
                pedagogical_mode=pedagogical_mode,
                strict_mode=strict_mode,
                verification_data=tool_data,
            )
        self._log(
            question,
            retrieval_ms,
            generation_ms,
            len(retrieved),
            len(hits),
            "visual_direct",
            0,
            kb_id=kb_id,
        )
        return QueryResult(
            clean_answer,
            True,
            sources=[],
            retrieved=retrieved,
            reason="visual_direct",
            knowledge_base_id=kb_id,
            conversation_id=conversation_id,
            pedagogical_mode=pedagogical_mode,
            strict_mode=strict_mode,
            verification_data=tool_data,
        )

    async def stream_visual_direct(
        self,
        *,
        effective_question: str,
        display_question: str,
        image: ValidatedImage,
        history: list[tuple[str, str]],
        retrieved: list[SourceHit],
        hits: list[tuple[Document, float]],
        retrieval_ms: int,
        kb_id: str,
        conversation_id: str | None,
        pedagogical_mode: str,
        strict_mode: bool,
        verification_hint: str | None,
        tool_data: dict[str, Any],
        active_llm: BaseChatModel,
        attachments: list[dict] | None,
    ) -> AsyncIterator[dict]:
        msgs = build_visual_direct_messages(
            question=effective_question,
            image_data_uri=image.data_uri,
            history=history,
            mode=pedagogical_mode,
            verification_hint=verification_hint,
        )
        full_text: list[str] = []
        t1 = time.perf_counter()
        try:
            async for chunk in active_llm.astream(msgs):
                content = coerce_text_content(chunk.content if hasattr(chunk, "content") else chunk)
                if content:
                    full_text.append(content)
                    yield {"event": "token", "data": {"token": content}}
            accumulated = "".join(full_text).strip()
            if not accumulated:
                fallback_msg = await active_llm.ainvoke(msgs)
                accumulated = coerce_text_content(fallback_msg.content).strip()
                if accumulated:
                    yield {"event": "token", "data": {"token": accumulated}}
        except LLM_CONNECTION_ERRORS as exc:
            logger.warning(json.dumps({"event": "llm_error", "error": type(exc).__name__}))
            self._log(
                effective_question,
                retrieval_ms,
                int((time.perf_counter() - t1) * 1000),
                len(retrieved),
                len(hits),
                "llm_unavailable",
                kb_id=kb_id,
            )
            yield {
                "event": "error",
                "data": {"error": "llm_unavailable", "detail": LLM_UNAVAILABLE_MSG},
            }
            return

        result = self.build_visual_direct_result(
            accumulated,
            effective_question,
            retrieved,
            hits,
            retrieval_ms,
            t1,
            kb_id,
            conversation_id=conversation_id,
            pedagogical_mode=pedagogical_mode,
            strict_mode=strict_mode,
            tool_data=tool_data,
        )
        self._save_turn(conversation_id, display_question, result, kb_id, attachments=attachments)
        yield build_end_event(
            result.reason,
            answer=result.answer,
            sources=[],
            cited=[],
            message=result.message,
            conversation_id=conversation_id,
            pedagogical_mode=pedagogical_mode,
            strict_mode=strict_mode,
            verification_data=tool_data,
            grounded=result.grounded,
        )
