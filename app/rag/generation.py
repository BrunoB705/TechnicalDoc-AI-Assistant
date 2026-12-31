import json
import logging
import time
from collections.abc import Callable
from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel

from app.config import Settings
from app.conversations.images import ValidatedImage
from app.conversations.service import ConversationService
from app.exceptions import LLMUnavailableError
from app.rag.citations import extract_citations, strip_invalid_citations
from app.rag.llm_utils import bind_session_headers, invoke_llm_text, with_max_tokens
from app.rag.prompts import (
    CITATION_REMINDER,
    CONVERSATIONAL_PROMPT,
    DEFAULT_IMAGE_QUESTION,
    NO_EVIDENCE,
    PROMPT,
    build_llm_fallback_messages,
    build_multimodal_rag_messages,
    build_professor_prompt,
    format_history,
)
from app.rag.types import (
    LLM_CONNECTION_ERRORS,
    LLM_UNAVAILABLE_MSG,
    MESSAGES,
    QueryResult,
    SourceHit,
    format_context,
)
from app.rag.vision_flow import VisionFlow

logger = logging.getLogger("rag")


class GenerationFlow:
    """Generación RAG (sync/async), validación determinista de citas y respuesta alternativa LLM."""

    def __init__(
        self,
        get_settings: Callable[[], Settings],
        get_default_llm: Callable[[], BaseChatModel],
        get_conv_service: Callable[[], ConversationService | None],
        vision_flow: VisionFlow,
        search_raw_fn: Callable[[str, int, str], list[tuple[Document, float]]],
        resolve_llm_fn: Callable[[str | None], BaseChatModel],
        validate_conv_kb_fn: Callable[[str | None, str | None], tuple[str, list[tuple[str, str]]]],
        resolve_kb_fn: Callable[[str | None], tuple[str, str, bool]],
        log_fn: Callable[..., None],
    ) -> None:
        self._get_settings = get_settings
        self._get_default_llm = get_default_llm
        self._get_conv_service = get_conv_service
        self._vision = vision_flow
        self._search_raw = search_raw_fn
        self._resolve_llm = resolve_llm_fn
        self._validate_conv_kb = validate_conv_kb_fn
        self._resolve_kb = resolve_kb_fn
        self._log = log_fn

    def build_prompt_template(
        self,
        *,
        history: list[tuple[str, str]] | None,
        pedagogical_mode: str,
        strict_mode: bool,
        verification_hint: str | None,
        concise_mode: bool,
    ):
        if self._get_settings().enable_professor:
            return build_professor_prompt(
                mode=pedagogical_mode,
                strict_mode=strict_mode,
                verification_hint=verification_hint,
                has_history=bool(history),
                concise_mode=concise_mode,
            )
        if history:
            return CONVERSATIONAL_PROMPT
        return PROMPT

    def generate(
        self,
        context: str,
        question: str,
        history: list[tuple[str, str]] | None = None,
        pedagogical_mode: str = "auto",
        strict_mode: bool = False,
        verification_hint: str | None = None,
        llm: BaseChatModel | None = None,
        image_data_uri: str | None = None,
        concise_mode: bool = False,
    ) -> str:
        active_llm = llm or self._get_default_llm()
        if concise_mode:
            active_llm = with_max_tokens(active_llm, self._get_settings().concise_max_output_tokens)
        try:
            prompt_template = self.build_prompt_template(
                history=history,
                pedagogical_mode=pedagogical_mode,
                strict_mode=strict_mode,
                verification_hint=verification_hint,
                concise_mode=concise_mode,
            )
            chain_input: dict[str, Any] = {"context": context, "question": question}
            if history:
                chain_input["history"] = format_history(history)

            if image_data_uri:
                msgs = build_multimodal_rag_messages(prompt_template, chain_input, image_data_uri)
                msg = active_llm.invoke(msgs)
            else:
                msg = (prompt_template | active_llm).invoke(chain_input)
        except LLM_CONNECTION_ERRORS as exc:
            logger.warning(json.dumps({"event": "llm_error", "error": type(exc).__name__}))
            raise LLMUnavailableError(LLM_UNAVAILABLE_MSG) from exc
        return str(msg.content).strip()

    async def agenerate(
        self,
        context: str,
        question: str,
        history: list[tuple[str, str]] | None = None,
        pedagogical_mode: str = "auto",
        strict_mode: bool = False,
        verification_hint: str | None = None,
        llm: BaseChatModel | None = None,
        image_data_uri: str | None = None,
        concise_mode: bool = False,
    ) -> str:
        active_llm = llm or self._get_default_llm()
        if concise_mode:
            active_llm = with_max_tokens(active_llm, self._get_settings().concise_max_output_tokens)
        try:
            prompt_template = self.build_prompt_template(
                history=history,
                pedagogical_mode=pedagogical_mode,
                strict_mode=strict_mode,
                verification_hint=verification_hint,
                concise_mode=concise_mode,
            )
            chain_input: dict[str, Any] = {"context": context, "question": question}
            if history:
                chain_input["history"] = format_history(history)

            if image_data_uri:
                msgs = build_multimodal_rag_messages(prompt_template, chain_input, image_data_uri)
                msg = await active_llm.ainvoke(msgs)
            else:
                msg = await (prompt_template | active_llm).ainvoke(chain_input)
        except LLM_CONNECTION_ERRORS as exc:
            logger.warning(json.dumps({"event": "llm_error", "error": type(exc).__name__}))
            raise LLMUnavailableError(LLM_UNAVAILABLE_MSG) from exc
        return str(msg.content).strip()

    def postprocess_generation(
        self,
        text: str,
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

        if NO_EVIDENCE in text:
            reason = "missing_premise_strict" if strict_mode else "model_refused"
            msg = MESSAGES.get(reason, MESSAGES["model_refused"])
            self._log(
                question,
                retrieval_ms,
                generation_ms,
                len(retrieved),
                len(hits),
                reason,
                kb_id=kb_id,
            )
            return QueryResult(
                None,
                False,
                retrieved=retrieved,
                reason=reason,
                message=msg,
                knowledge_base_id=kb_id,
                conversation_id=conversation_id,
                pedagogical_mode=pedagogical_mode,
                strict_mode=strict_mode,
                verification_data=tool_data,
            )

        valid_ids = {h.id for h in retrieved}
        cited = [n for n in extract_citations(text) if n in valid_ids]
        text = strip_invalid_citations(text, valid_ids)
        if not cited:
            self._log(
                question,
                retrieval_ms,
                generation_ms,
                len(retrieved),
                len(hits),
                "no_citations",
                kb_id=kb_id,
            )
            return QueryResult(
                text,
                False,
                retrieved=retrieved,
                reason="no_citations",
                message=MESSAGES["no_citations"],
                knowledge_base_id=kb_id,
                conversation_id=conversation_id,
                pedagogical_mode=pedagogical_mode,
                strict_mode=strict_mode,
                verification_data=tool_data,
            )

        sources = [h for h in retrieved if h.id in cited]
        self._log(
            question,
            retrieval_ms,
            generation_ms,
            len(retrieved),
            len(hits),
            "ok",
            len(sources),
            kb_id=kb_id,
        )
        return QueryResult(
            text,
            True,
            sources=sources,
            retrieved=retrieved,
            knowledge_base_id=kb_id,
            conversation_id=conversation_id,
            pedagogical_mode=pedagogical_mode,
            strict_mode=strict_mode,
            verification_data=tool_data,
        )

    def _maybe_visual_direct_fallback(
        self,
        text: str,
        question: str,
        retrieved: list[SourceHit],
        hits: list[tuple[Document, float]],
        retrieval_ms: int,
        t1: float,
        kb_id: str,
        conversation_id: str | None,
        pedagogical_mode: str,
        strict_mode: bool,
        tool_data: dict[str, Any] | None,
        image_data_uri: str | None,
    ) -> QueryResult | None:
        if not (image_data_uri and NO_EVIDENCE not in text and not strict_mode):
            return None
        valid_ids = {h.id for h in retrieved}
        cited = [n for n in extract_citations(text) if n in valid_ids]
        if cited:
            return None
        clean_text = strip_invalid_citations(text, valid_ids)
        return self._vision.build_visual_direct_result(
            clean_text,
            question,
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

    def finalize_generation(
        self,
        text: str,
        context: str,
        question: str,
        retrieved: list[SourceHit],
        hits: list[tuple[Document, float]],
        retrieval_ms: int,
        t1: float,
        kb_id: str,
        history: list[tuple[str, str]] | None = None,
        conversation_id: str | None = None,
        pedagogical_mode: str = "auto",
        strict_mode: bool = False,
        verification_hint: str | None = None,
        tool_data: dict[str, Any] | None = None,
        llm: BaseChatModel | None = None,
        image_data_uri: str | None = None,
    ) -> QueryResult:
        """Política unificada de validación de citas, reintento guiado, abstención y logging."""
        if image_data_uri and NO_EVIDENCE in text and not strict_mode:
            direct_text = self._vision.generate_visual_direct(
                question=question,
                image_data_uri=image_data_uri,
                history=history,
                pedagogical_mode=pedagogical_mode,
                verification_hint=verification_hint,
                llm=llm,
            )
            return self._vision.build_visual_direct_result(
                direct_text,
                question,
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

        if NO_EVIDENCE not in text and not extract_citations(text):
            text = self.generate(
                context,
                question + CITATION_REMINDER,
                history=history,
                pedagogical_mode=pedagogical_mode,
                strict_mode=strict_mode,
                verification_hint=verification_hint,
                llm=llm,
                image_data_uri=image_data_uri,
            )

        visual_fallback = self._maybe_visual_direct_fallback(
            text,
            question,
            retrieved,
            hits,
            retrieval_ms,
            t1,
            kb_id,
            conversation_id,
            pedagogical_mode,
            strict_mode,
            tool_data,
            image_data_uri,
        )
        if visual_fallback is not None:
            return visual_fallback

        return self.postprocess_generation(
            text,
            question,
            retrieved,
            hits,
            retrieval_ms,
            t1,
            kb_id,
            conversation_id,
            pedagogical_mode=pedagogical_mode,
            strict_mode=strict_mode,
            tool_data=tool_data,
        )

    async def afinalize_generation(
        self,
        text: str,
        context: str,
        question: str,
        retrieved: list[SourceHit],
        hits: list[tuple[Document, float]],
        retrieval_ms: int,
        t1: float,
        kb_id: str,
        history: list[tuple[str, str]] | None = None,
        conversation_id: str | None = None,
        pedagogical_mode: str = "auto",
        strict_mode: bool = False,
        verification_hint: str | None = None,
        tool_data: dict[str, Any] | None = None,
        llm: BaseChatModel | None = None,
        image_data_uri: str | None = None,
    ) -> QueryResult:
        """Versión asíncrona no bloqueante de finalización para streaming SSE."""
        if image_data_uri and NO_EVIDENCE in text and not strict_mode:
            direct_text = await self._vision.agenerate_visual_direct(
                question=question,
                image_data_uri=image_data_uri,
                history=history,
                pedagogical_mode=pedagogical_mode,
                verification_hint=verification_hint,
                llm=llm,
            )
            return self._vision.build_visual_direct_result(
                direct_text,
                question,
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

        if NO_EVIDENCE not in text and not extract_citations(text):
            text = await self.agenerate(
                context,
                question + CITATION_REMINDER,
                history=history,
                pedagogical_mode=pedagogical_mode,
                strict_mode=strict_mode,
                verification_hint=verification_hint,
                llm=llm,
                image_data_uri=image_data_uri,
            )

        visual_fallback = self._maybe_visual_direct_fallback(
            text,
            question,
            retrieved,
            hits,
            retrieval_ms,
            t1,
            kb_id,
            conversation_id,
            pedagogical_mode,
            strict_mode,
            tool_data,
            image_data_uri,
        )
        if visual_fallback is not None:
            return visual_fallback

        return self.postprocess_generation(
            text,
            question,
            retrieved,
            hits,
            retrieval_ms,
            t1,
            kb_id,
            conversation_id,
            pedagogical_mode=pedagogical_mode,
            strict_mode=strict_mode,
            tool_data=tool_data,
        )

    def answer_llm_fallback(
        self,
        question: str,
        knowledge_base_id: str | None = None,
        conversation_id: str | None = None,
        pedagogical_mode: str | None = None,
        strict_mode: bool | None = None,
        llm_profile: str | None = None,
        image: ValidatedImage | None = None,
        concise_mode: bool = False,
    ) -> QueryResult:
        """Genera la respuesta alternativa (opción 2/2) con LLM y contexto parcial."""
        settings = self._get_settings()
        if image is not None:
            self._vision.validate_vision_profile(llm_profile)

        resolved_mode = (
            pedagogical_mode if pedagogical_mode is not None else settings.default_pedagogical_mode
        )
        resolved_strict = strict_mode if strict_mode is not None else settings.default_strict_mode
        if resolved_strict:
            return QueryResult(
                None,
                False,
                reason="strict_mode_blocked",
                message="La respuesta alternativa con LLM está deshabilitada en Modo Estricto.",
                knowledge_base_id=knowledge_base_id or "general",
                conversation_id=conversation_id,
                pedagogical_mode=resolved_mode,
                strict_mode=True,
            )

        resolved_kb, history = self._validate_conv_kb(conversation_id, knowledge_base_id)
        kb_id, _kb_name, is_empty_kb = self._resolve_kb(resolved_kb)
        effective_question = (
            question.strip() or DEFAULT_IMAGE_QUESTION if image is not None else question
        )

        partial_context: str | None = None
        if not is_empty_kb:
            try:
                raw_hits = self._search_raw(effective_question, k=3, kb_id=kb_id)
                if raw_hits:
                    partial_context = format_context(raw_hits)
            except Exception:
                partial_context = None

        conv_service = self._get_conv_service()
        active_llm = bind_session_headers(
            self._resolve_llm(llm_profile), conversation_id, conv_service
        )
        msgs = build_llm_fallback_messages(
            question=effective_question,
            partial_context=partial_context,
            history=history,
            mode=resolved_mode,
            concise_mode=concise_mode,
            image_data_uri=image.data_uri if image is not None else None,
        )
        text = invoke_llm_text(active_llm, msgs, coerce=True)
        if not text:
            return QueryResult(
                None,
                False,
                reason="model_refused",
                message="El modelo no devolvió respuesta alternativa.",
                knowledge_base_id=kb_id,
                conversation_id=conversation_id,
                pedagogical_mode=resolved_mode,
                strict_mode=False,
            )

        if conversation_id and not settings.read_only_mode and conv_service is not None:
            try:
                conv_service.set_latest_alternative_answer(conversation_id, text)
            except Exception:
                pass

        return QueryResult(
            text,
            True,
            reason="llm_fallback",
            knowledge_base_id=kb_id,
            conversation_id=conversation_id,
            pedagogical_mode=resolved_mode,
            strict_mode=False,
        )
