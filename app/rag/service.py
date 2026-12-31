import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Callable
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel

from app.config import Settings
from app.conversations.images import ValidatedImage
from app.conversations.service import ConversationService
from app.documents.pdf_generator import (
    PDFGenerator,
    extract_document_title,
    strip_citation_markers,
)
from app.exceptions import (
    InvalidConversationError,
    LLMUnavailableError,
    PDFGenerationError,
    ReadOnlyModeError,
)
from app.knowledge_bases.service import KnowledgeBaseService
from app.rag.citations import extract_citations
from app.rag.exercise_generator import (
    agenerate_exercises_pipeline,
    extract_previous_statements,
    format_exercises_chat,
    format_exercises_pdf,
    generate_exercises_pipeline,
)
from app.rag.generation import GenerationFlow
from app.rag.llm_utils import bind_session_headers, coerce_text_content, with_max_tokens
from app.rag.mcp_flow import MCP_DIAGRAM_ATTACHED_NOTE, MCP_TRIGGER_RE, MCPFlow
from app.rag.pdf_flow import PDFFlow
from app.rag.prompts import (
    CITATION_REMINDER,
    DEFAULT_IMAGE_QUESTION,
    build_multimodal_rag_messages,
    detect_pdf_intent,
    format_history,
)
from app.rag.retrieval import RetrievalOrchestrator
from app.rag.tools.base import clean_for_number_search
from app.rag.tools.registry import ToolRegistry, get_default_registry
from app.rag.types import (
    LLM_CONNECTION_ERRORS,
    LLM_UNAVAILABLE_MSG,
    MESSAGES,
    QueryResult,
    SourceHit,
    build_end_event,
    format_context,
    to_hit,
)
from app.rag.vision_flow import VisionFlow

__all__ = ["MESSAGES", "QueryResult", "RAGService", "SourceHit", "format_context"]

logger = logging.getLogger("rag")


@dataclass
class _TurnContext:
    resolved_mode: str
    resolved_strict: bool
    display_question: str
    effective_question: str
    wants_pdf: bool
    history: list[tuple[str, str]]
    kb_id: str
    kb_name: str
    is_empty_kb: bool
    can_mcp: bool


class RAGService:
    _MCP_TRIGGER_RE = MCP_TRIGGER_RE

    def __init__(
        self,
        vectorstore: Chroma,
        llm: BaseChatModel,
        settings: Settings,
        kb_service: KnowledgeBaseService | None = None,
        conversation_service: ConversationService | None = None,
        tool_registry: ToolRegistry | None = None,
        llm_resolver: Callable[[str], BaseChatModel] | None = None,
        mcp_manager: Any | None = None,
        pdf_generator: PDFGenerator | None = None,
    ):
        self.vs = vectorstore
        self.llm = llm
        self.settings = settings
        self.kb_service = kb_service
        self.conversation_service = conversation_service or ConversationService(settings)
        self.tool_registry = tool_registry or get_default_registry()
        self._llm_resolver = llm_resolver
        self.mcp_manager = mcp_manager
        self.pdf_generator = pdf_generator or PDFGenerator()

        self._retrieval = RetrievalOrchestrator(
            get_vectorstore=lambda: self.vs,
            get_settings=lambda: self.settings,
            get_kb_service=lambda: self.kb_service,
            get_default_llm=lambda: self.llm,
        )
        self._vision = VisionFlow(
            get_settings=lambda: self.settings,
            get_default_llm=lambda: self.llm,
            save_turn_fn=self._save_turn,
            log_fn=self._log,
        )
        self._mcp = MCPFlow(
            get_mcp_manager=lambda: self.mcp_manager,
            get_settings=lambda: self.settings,
            save_turn_fn=self._save_turn,
            log_fn=self._log,
        )
        self._pdf = PDFFlow(
            get_pdf_generator=lambda: self.pdf_generator,
            get_settings=lambda: self.settings,
            get_default_llm=lambda: self.llm,
        )
        self._generation = GenerationFlow(
            get_settings=lambda: self.settings,
            get_default_llm=lambda: self.llm,
            get_conv_service=lambda: self.conversation_service,
            vision_flow=self._vision,
            search_raw_fn=self._retrieval.search_raw,
            resolve_llm_fn=self._resolve_llm,
            validate_conv_kb_fn=self._validate_and_resolve_conv_kb,
            resolve_kb_fn=self._retrieval.resolve_kb,
            log_fn=self._log,
        )

    # --- Delegados compatibles con API interna / tests ---

    def validate_vision_profile(self, llm_profile: str | None) -> None:
        self._vision.validate_vision_profile(llm_profile)

    def _resolve_llm(self, llm_profile: str | None) -> BaseChatModel:
        if llm_profile is None or self._llm_resolver is None:
            return self.llm
        return self._llm_resolver(llm_profile)

    def _bind_session_headers(
        self, llm: BaseChatModel, conversation_id: str | None
    ) -> BaseChatModel:
        return bind_session_headers(llm, conversation_id, self.conversation_service)

    @staticmethod
    def _coerce_text_content(content: Any) -> str:
        return coerce_text_content(content)

    @staticmethod
    def _with_max_tokens(llm: BaseChatModel, max_tokens: int) -> BaseChatModel:
        return with_max_tokens(llm, max_tokens)

    @staticmethod
    def _clean_for_number_search(text: str) -> str:
        return clean_for_number_search(text)

    def _detect_and_run_tools(self, question: str) -> tuple[str | None, dict[str, Any]]:
        return self.tool_registry.detect_and_run(question)

    def _resolve_kb(self, knowledge_base_id: str | None) -> tuple[str, str, bool]:
        return self._retrieval.resolve_kb(knowledge_base_id)

    def _retrieve(
        self,
        question: str,
        top_k: int | None = None,
        kb_id: str = "general",
        step_back_query: str | None = None,
    ) -> tuple[list[tuple[Document, float]], list[SourceHit], int]:
        return self._retrieval.retrieve(
            question, top_k, kb_id=kb_id, step_back_query=step_back_query
        )

    def _step_back_question(self, question: str, llm: BaseChatModel | None = None) -> str:
        return self._retrieval.step_back_question(question, llm=llm)

    async def _astep_back_question(self, question: str, llm: BaseChatModel | None = None) -> str:
        return await self._retrieval.astep_back_question(question, llm=llm)

    @staticmethod
    def _end_event(
        reason: str | None,
        answer: str | None = None,
        sources: list[SourceHit] | None = None,
        cited: list[int] | None = None,
        message: str | None = None,
        conversation_id: str | None = None,
        pedagogical_mode: str = "auto",
        strict_mode: bool = False,
        verification_data: dict[str, Any] | None = None,
        grounded: bool | None = None,
        attachments: list[dict] | None = None,
    ) -> dict:
        return build_end_event(
            reason,
            answer=answer,
            sources=sources,
            cited=cited,
            message=message,
            conversation_id=conversation_id,
            pedagogical_mode=pedagogical_mode,
            strict_mode=strict_mode,
            verification_data=verification_data,
            grounded=grounded,
            attachments=attachments,
        )

    def _validate_and_resolve_conv_kb(
        self, conversation_id: str | None, requested_kb_id: str | None
    ) -> tuple[str, list[tuple[str, str]]]:
        """Valida que la conversación exista y pertenezca a la base solicitada."""
        if not conversation_id or self.conversation_service is None:
            return requested_kb_id or self.settings.default_kb_id, []

        conv = self.conversation_service.get_conversation(conversation_id)
        conv_kb = conv.last_kb_id or self.settings.default_kb_id

        if requested_kb_id is not None and requested_kb_id != conv_kb:
            raise InvalidConversationError(
                f"La conversación '{conversation_id}' pertenece a la base '{conv_kb}', "
                f"no a la base '{requested_kb_id}' solicitada."
            )

        history = self.conversation_service.get_recent_history(
            conversation_id, self.settings.conversation_window_exchanges, kb_id=conv_kb
        )
        return conv_kb, history

    def _save_turn(
        self,
        conversation_id: str | None,
        question: str,
        result: QueryResult,
        kb_id: str,
        attachments: list[dict] | None = None,
        assistant_attachments: list[dict] | None = None,
    ) -> None:
        if conversation_id and self.conversation_service is not None:
            self.conversation_service.record_turn(
                conversation_id=conversation_id,
                question=question,
                answer=result.answer,
                grounded=result.grounded,
                reason=result.reason,
                message=result.message,
                sources=[s.__dict__ for s in result.sources],
                retrieved=[s.__dict__ for s in result.retrieved],
                kb_id=kb_id,
                pedagogical_mode=result.pedagogical_mode,
                strict_mode=result.strict_mode,
                attachments=attachments,
                assistant_attachments=assistant_attachments,
            )

    def _prepare_turn_context(
        self,
        *,
        question: str,
        knowledge_base_id: str | None,
        conversation_id: str | None,
        pedagogical_mode: str | None,
        strict_mode: bool | None,
        llm_profile: str | None,
        image: ValidatedImage | None,
        generate_pdf: bool,
        prevalidated: tuple[list[tuple[str, str]], str, str, bool] | None = None,
    ) -> _TurnContext:
        if image is not None:
            self.validate_vision_profile(llm_profile)

        resolved_mode = (
            pedagogical_mode
            if pedagogical_mode is not None
            else self.settings.default_pedagogical_mode
        )
        resolved_strict = (
            strict_mode if strict_mode is not None else self.settings.default_strict_mode
        )
        display_question = question.strip()
        effective_question = (
            display_question or DEFAULT_IMAGE_QUESTION if image is not None else question
        )
        wants_pdf = detect_pdf_intent(effective_question, generate_pdf)
        if wants_pdf and conversation_id and self.settings.read_only_mode:
            raise ReadOnlyModeError("No se pueden generar PDFs en modo solo lectura.")

        if prevalidated is not None:
            history, kb_id, kb_name, is_empty_kb = prevalidated
        else:
            resolved_kb, history = self._validate_and_resolve_conv_kb(
                conversation_id, knowledge_base_id
            )
            kb_id, kb_name, is_empty_kb = self._retrieval.resolve_kb(resolved_kb)

        can_mcp = image is None and self._mcp.should_try_mcp(
            effective_question, resolved_mode, resolved_strict, is_empty_kb
        )
        return _TurnContext(
            resolved_mode=resolved_mode,
            resolved_strict=resolved_strict,
            display_question=display_question,
            effective_question=effective_question,
            wants_pdf=wants_pdf,
            history=history,
            kb_id=kb_id,
            kb_name=kb_name,
            is_empty_kb=is_empty_kb,
            can_mcp=can_mcp,
        )

    @staticmethod
    def _should_abort_empty_kb(ctx: _TurnContext, image: ValidatedImage | None) -> bool:
        return ctx.is_empty_kb and (
            ctx.resolved_mode == "generate"
            or (
                (image is None or ctx.resolved_strict)
                and not ctx.can_mcp
                and not (ctx.wants_pdf and not ctx.resolved_strict)
            )
        )

    def _compile_and_save_pdf_sync(
        self,
        raw_md: str,
        fallback_title: str,
        conversation_id: str | None,
        mcp_attachments: list[dict],
        ctx: _TurnContext,
        attachments: list[dict] | None = None,
        retrieved: list[SourceHit] | None = None,
    ) -> QueryResult:
        clean_md = strip_citation_markers(raw_md)
        title = extract_document_title(clean_md, fallback=fallback_title)
        embedded = self._pdf.attachments_to_embedded_images(conversation_id, mcp_attachments)
        pdf_bytes = self.pdf_generator.compile_markdown_to_pdf_sync(
            clean_md, title, embedded_images=embedded
        )
        confirmation, pdf_att = self._pdf.finalize_pdf_attachment(pdf_bytes, title, conversation_id)
        result = QueryResult(
            confirmation,
            True,
            retrieved=retrieved or [],
            knowledge_base_id=ctx.kb_id,
            conversation_id=conversation_id,
            pedagogical_mode=ctx.resolved_mode,
            strict_mode=ctx.resolved_strict,
            attachments=[pdf_att],
        )
        self._save_turn(
            conversation_id,
            ctx.display_question,
            result,
            ctx.kb_id,
            attachments=attachments,
            assistant_attachments=[pdf_att],
        )
        return result

    async def _compile_and_save_pdf_async(
        self,
        raw_md: str,
        fallback_title: str,
        conversation_id: str | None,
        mcp_attachments: list[dict],
        ctx: _TurnContext,
        attachments: list[dict] | None = None,
        retrieved: list[SourceHit] | None = None,
    ) -> QueryResult:
        clean_md = strip_citation_markers(raw_md)
        title = extract_document_title(clean_md, fallback=fallback_title)
        embedded = self._pdf.attachments_to_embedded_images(conversation_id, mcp_attachments)
        pdf_bytes = await self.pdf_generator.compile_markdown_to_pdf(
            clean_md, title, embedded_images=embedded
        )
        confirmation, pdf_att = self._pdf.finalize_pdf_attachment(pdf_bytes, title, conversation_id)
        result = QueryResult(
            confirmation,
            True,
            retrieved=retrieved or [],
            knowledge_base_id=ctx.kb_id,
            conversation_id=conversation_id,
            pedagogical_mode=ctx.resolved_mode,
            strict_mode=ctx.resolved_strict,
            attachments=[pdf_att],
        )
        self._save_turn(
            conversation_id,
            ctx.display_question,
            result,
            ctx.kb_id,
            attachments=attachments,
            assistant_attachments=[pdf_att],
        )
        return result

    def _empty_kb_result(
        self,
        ctx: _TurnContext,
        conversation_id: str | None,
        attachments: list[dict] | None = None,
    ) -> QueryResult:
        msg = f"La base '{ctx.kb_name}' no contiene documentos cargados."
        self._log(ctx.effective_question, 0, 0, 0, 0, "empty_knowledge_base", kb_id=ctx.kb_id)
        result = QueryResult(
            None,
            False,
            reason="empty_knowledge_base",
            message=msg,
            knowledge_base_id=ctx.kb_id,
            conversation_id=conversation_id,
            pedagogical_mode=ctx.resolved_mode,
            strict_mode=ctx.resolved_strict,
        )
        self._save_turn(
            conversation_id, ctx.display_question, result, ctx.kb_id, attachments=attachments
        )
        return result

    # --- Flujo síncrono ---

    def answer(
        self,
        question: str,
        top_k: int | None = None,
        knowledge_base_id: str | None = None,
        conversation_id: str | None = None,
        pedagogical_mode: str | None = None,
        strict_mode: bool | None = None,
        llm_profile: str | None = None,
        image: ValidatedImage | None = None,
        generate_pdf: bool = False,
        concise_mode: bool = False,
    ) -> QueryResult:
        ctx = self._prepare_turn_context(
            question=question,
            knowledge_base_id=knowledge_base_id,
            conversation_id=conversation_id,
            pedagogical_mode=pedagogical_mode,
            strict_mode=strict_mode,
            llm_profile=llm_profile,
            image=image,
            generate_pdf=generate_pdf,
        )

        if self._should_abort_empty_kb(ctx, image):
            attachments = self._vision.prepare_attachments(conversation_id, image, "")
            return self._empty_kb_result(ctx, conversation_id, attachments=attachments)

        active_llm = self._bind_session_headers(self._resolve_llm(llm_profile), conversation_id)
        mcp_attachments: list[dict] = []

        if ctx.is_empty_kb and ctx.wants_pdf and not ctx.resolved_strict:
            if ctx.can_mcp:
                _, mcp_attachments, _ = self._mcp.run_mcp_step(
                    ctx.effective_question, conversation_id, active_llm, history=ctx.history
                )
            raw_md = self._pdf.generate_pdf_markdown(
                ctx.effective_question,
                context=None,
                history=ctx.history,
                strict_mode=False,
                llm=active_llm,
            )
            return self._compile_and_save_pdf_sync(
                raw_md, ctx.display_question, conversation_id, mcp_attachments, ctx
            )

        if ctx.can_mcp and ctx.is_empty_kb:
            mcp_text, mcp_attachments, mcp_error_note = self._mcp.run_mcp_step(
                ctx.effective_question, conversation_id, active_llm, history=ctx.history
            )
            if mcp_text or mcp_error_note:
                ans = self._mcp.generate_mcp_direct(
                    ctx.effective_question,
                    mcp_text or mcp_error_note or "",
                    ctx.history,
                    ctx.resolved_mode,
                    active_llm,
                )
                result = QueryResult(
                    ans,
                    True,
                    reason="mcp_tool",
                    knowledge_base_id=ctx.kb_id,
                    conversation_id=conversation_id,
                    pedagogical_mode=ctx.resolved_mode,
                    strict_mode=ctx.resolved_strict,
                    attachments=mcp_attachments,
                )
                self._save_turn(
                    conversation_id,
                    ctx.display_question,
                    result,
                    ctx.kb_id,
                    assistant_attachments=mcp_attachments,
                )
                return result
            return self._empty_kb_result(ctx, conversation_id)

        image_description = ""
        if image is not None:
            image_description = self._vision.extract_image_description(
                image, ctx.effective_question, llm=active_llm
            )
        attachments = self._vision.prepare_attachments(conversation_id, image, image_description)
        query_for_search = (
            f"{ctx.effective_question}\n{image_description}".strip()
            if image is not None
            else ctx.effective_question
        )

        if ctx.is_empty_kb and image is not None:
            verification_hint, tool_data = self._detect_and_run_tools(query_for_search)
            t1 = time.perf_counter()
            direct_text = self._vision.generate_visual_direct(
                question=ctx.effective_question,
                image_data_uri=image.data_uri,
                history=ctx.history,
                pedagogical_mode=ctx.resolved_mode,
                verification_hint=verification_hint,
                llm=active_llm,
            )
            result = self._vision.build_visual_direct_result(
                direct_text,
                ctx.effective_question,
                [],
                [],
                0,
                t1,
                ctx.kb_id,
                conversation_id=conversation_id,
                pedagogical_mode=ctx.resolved_mode,
                strict_mode=ctx.resolved_strict,
                tool_data=tool_data,
            )
            self._save_turn(
                conversation_id, ctx.display_question, result, ctx.kb_id, attachments=attachments
            )
            return result

        search_query = self._retrieval.condense_question(
            ctx.history, query_for_search, llm=active_llm
        )
        hits, retrieved, retrieval_ms = self._retrieval.retrieve_with_step_back(
            search_query,
            top_k,
            kb_id=ctx.kb_id,
            llm=active_llm,
            allow_step_back=self.settings.enable_step_back and image is None,
        )
        if not hits:
            if ctx.wants_pdf and not ctx.resolved_strict:
                if ctx.can_mcp:
                    _, mcp_attachments, _ = self._mcp.run_mcp_step(
                        ctx.effective_question, conversation_id, active_llm, history=ctx.history
                    )
                raw_md = self._pdf.generate_pdf_markdown(
                    ctx.effective_question,
                    context=None,
                    history=ctx.history,
                    strict_mode=False,
                    llm=active_llm,
                )
                return self._compile_and_save_pdf_sync(
                    raw_md,
                    ctx.display_question,
                    conversation_id,
                    mcp_attachments,
                    ctx,
                    attachments=attachments,
                )

            if ctx.can_mcp and not ctx.resolved_strict:
                mcp_text, mcp_attachments, mcp_error_note = self._mcp.run_mcp_step(
                    ctx.effective_question, conversation_id, active_llm, history=ctx.history
                )
                if mcp_text or mcp_error_note:
                    ans = self._mcp.generate_mcp_direct(
                        ctx.effective_question,
                        mcp_text or mcp_error_note or "",
                        ctx.history,
                        ctx.resolved_mode,
                        active_llm,
                    )
                    result = QueryResult(
                        ans,
                        True,
                        retrieved=retrieved,
                        reason="mcp_tool",
                        knowledge_base_id=ctx.kb_id,
                        conversation_id=conversation_id,
                        pedagogical_mode=ctx.resolved_mode,
                        strict_mode=ctx.resolved_strict,
                        attachments=mcp_attachments,
                    )
                    self._save_turn(
                        conversation_id,
                        ctx.display_question,
                        result,
                        ctx.kb_id,
                        assistant_attachments=mcp_attachments,
                    )
                    return result

            if image is not None and not ctx.resolved_strict:
                verification_hint, tool_data = self._detect_and_run_tools(search_query)
                t1 = time.perf_counter()
                direct_text = self._vision.generate_visual_direct(
                    question=ctx.effective_question,
                    image_data_uri=image.data_uri,
                    history=ctx.history,
                    pedagogical_mode=ctx.resolved_mode,
                    verification_hint=verification_hint,
                    llm=active_llm,
                )
                result = self._vision.build_visual_direct_result(
                    direct_text,
                    ctx.effective_question,
                    retrieved,
                    hits,
                    retrieval_ms,
                    t1,
                    ctx.kb_id,
                    conversation_id=conversation_id,
                    pedagogical_mode=ctx.resolved_mode,
                    strict_mode=ctx.resolved_strict,
                    tool_data=tool_data,
                )
                self._save_turn(
                    conversation_id,
                    ctx.display_question,
                    result,
                    ctx.kb_id,
                    attachments=attachments,
                )
                return result

            msg = (
                f"No se encontró evidencia suficiente en la base '{ctx.kb_name}'."
                if self.kb_service is not None
                else MESSAGES["below_threshold"]
            )
            self._log(
                ctx.effective_question,
                retrieval_ms,
                0,
                len(retrieved),
                0,
                "below_threshold",
                kb_id=ctx.kb_id,
            )
            result = QueryResult(
                None,
                False,
                reason="below_threshold",
                message=msg,
                knowledge_base_id=ctx.kb_id,
                conversation_id=conversation_id,
                pedagogical_mode=ctx.resolved_mode,
                strict_mode=ctx.resolved_strict,
            )
            self._save_turn(
                conversation_id, ctx.display_question, result, ctx.kb_id, attachments=attachments
            )
            return result

        verification_hint, tool_data = self._detect_and_run_tools(search_query)
        if ctx.can_mcp:
            mcp_text, mcp_attachments, mcp_error_note = self._mcp.run_mcp_step(
                ctx.effective_question, conversation_id, active_llm, history=ctx.history
            )
            extra_hint = mcp_text or mcp_error_note
            if mcp_attachments and extra_hint:
                extra_hint += MCP_DIAGRAM_ATTACHED_NOTE
            if extra_hint:
                verification_hint = (
                    f"{verification_hint}\n---\n{extra_hint}" if verification_hint else extra_hint
                )

        context = format_context(hits)
        image_data_uri = image.data_uri if image is not None else None
        t1 = time.perf_counter()

        if ctx.resolved_mode == "generate":
            exercises = generate_exercises_pipeline(
                ctx.effective_question,
                context,
                active_llm,
                vector_score_fn=self._retrieval.make_exercise_score_fn(ctx.kb_id),
                tool_solver_fn=lambda stmt: self._detect_and_run_tools(stmt)[0],
                previous_statements=extract_previous_statements(ctx.history),
                concise_mode=concise_mode,
            )
            generation_ms = int((time.perf_counter() - t1) * 1000)
            if not exercises:
                self._log(
                    ctx.effective_question,
                    retrieval_ms,
                    generation_ms,
                    len(retrieved),
                    0,
                    "model_refused",
                    kb_id=ctx.kb_id,
                )
                result = QueryResult(
                    None,
                    False,
                    retrieved=retrieved,
                    reason="model_refused",
                    message=MESSAGES["model_refused"],
                    knowledge_base_id=ctx.kb_id,
                    conversation_id=conversation_id,
                    pedagogical_mode=ctx.resolved_mode,
                    strict_mode=ctx.resolved_strict,
                )
                self._save_turn(
                    conversation_id,
                    ctx.display_question,
                    result,
                    ctx.kb_id,
                    attachments=attachments,
                )
                return result
            if ctx.wants_pdf:
                pdf_title = f"Guía de Ejercicios: {ctx.display_question[:60]}".strip()
                raw_md = format_exercises_pdf(exercises, title=pdf_title)
                return self._compile_and_save_pdf_sync(
                    raw_md,
                    pdf_title,
                    conversation_id,
                    mcp_attachments,
                    ctx,
                    attachments=attachments,
                    retrieved=retrieved,
                )
            chat_md = format_exercises_chat(exercises)
            valid_ids = set(range(1, len(hits) + 1))
            cited_ids = [n for n in extract_citations(chat_md) if n in valid_ids]
            sources = [to_hit(i, hits[i - 1][0], hits[i - 1][1]) for i in cited_ids]
            self._log(
                ctx.effective_question,
                retrieval_ms,
                generation_ms,
                len(retrieved),
                len(sources),
                "ok",
                kb_id=ctx.kb_id,
            )
            result = QueryResult(
                chat_md,
                True,
                sources=sources,
                retrieved=retrieved,
                knowledge_base_id=ctx.kb_id,
                conversation_id=conversation_id,
                pedagogical_mode=ctx.resolved_mode,
                strict_mode=ctx.resolved_strict,
            )
            self._save_turn(
                conversation_id, ctx.display_question, result, ctx.kb_id, attachments=attachments
            )
            return result

        if ctx.wants_pdf:
            raw_md = self._pdf.generate_pdf_markdown(
                ctx.effective_question,
                context=context,
                history=ctx.history,
                strict_mode=ctx.resolved_strict,
                llm=active_llm,
            )
            if ctx.resolved_strict:
                fail_reason = self._pdf.validate_strict_pdf_citations(raw_md, hits)
                if fail_reason == "no_citations":
                    raw_md = self._pdf.generate_pdf_markdown(
                        ctx.effective_question + CITATION_REMINDER,
                        context=context,
                        history=ctx.history,
                        strict_mode=True,
                        llm=active_llm,
                    )
                    fail_reason = self._pdf.validate_strict_pdf_citations(raw_md, hits)
                if fail_reason is not None:
                    abstention = QueryResult(
                        None,
                        False,
                        retrieved=retrieved,
                        reason=fail_reason,
                        message=MESSAGES[fail_reason],
                        knowledge_base_id=ctx.kb_id,
                        conversation_id=conversation_id,
                        pedagogical_mode=ctx.resolved_mode,
                        strict_mode=ctx.resolved_strict,
                    )
                    self._save_turn(
                        conversation_id,
                        ctx.display_question,
                        abstention,
                        ctx.kb_id,
                        attachments=attachments,
                    )
                    return abstention
            return self._compile_and_save_pdf_sync(
                raw_md,
                ctx.display_question,
                conversation_id,
                mcp_attachments,
                ctx,
                attachments=attachments,
            )

        text = self._generation.generate(
            context,
            ctx.effective_question,
            history=ctx.history,
            pedagogical_mode=ctx.resolved_mode,
            strict_mode=ctx.resolved_strict,
            verification_hint=verification_hint,
            llm=active_llm,
            image_data_uri=image_data_uri,
            concise_mode=concise_mode,
        )
        result = self._generation.finalize_generation(
            text,
            context,
            ctx.effective_question,
            retrieved,
            hits,
            retrieval_ms,
            t1,
            ctx.kb_id,
            history=ctx.history,
            conversation_id=conversation_id,
            pedagogical_mode=ctx.resolved_mode,
            strict_mode=ctx.resolved_strict,
            verification_hint=verification_hint,
            tool_data=tool_data,
            llm=active_llm,
            image_data_uri=image_data_uri,
        )
        result.attachments = mcp_attachments
        self._save_turn(
            conversation_id,
            ctx.display_question,
            result,
            ctx.kb_id,
            attachments=attachments,
            assistant_attachments=mcp_attachments,
        )
        return result

    # --- Flujo streaming SSE ---

    async def stream_answer(
        self,
        question: str,
        top_k: int | None = None,
        knowledge_base_id: str | None = None,
        conversation_id: str | None = None,
        pedagogical_mode: str | None = None,
        strict_mode: bool | None = None,
        llm_profile: str | None = None,
        image: ValidatedImage | None = None,
        generate_pdf: bool = False,
        concise_mode: bool = False,
        _prevalidated: tuple[list[tuple[str, str]], str, str, bool] | None = None,
    ) -> AsyncIterator[dict]:
        """Transmite la respuesta token a token como eventos Server-Sent Events (SSE)."""
        ctx = self._prepare_turn_context(
            question=question,
            knowledge_base_id=knowledge_base_id,
            conversation_id=conversation_id,
            pedagogical_mode=pedagogical_mode,
            strict_mode=strict_mode,
            llm_profile=llm_profile,
            image=image,
            generate_pdf=generate_pdf,
            prevalidated=_prevalidated,
        )

        if self._should_abort_empty_kb(ctx, image):
            attachments = self._vision.prepare_attachments(conversation_id, image, "")
            empty_res = self._empty_kb_result(ctx, conversation_id, attachments=attachments)
            yield self._end_event(
                "empty_knowledge_base",
                message=empty_res.message,
                conversation_id=conversation_id,
                pedagogical_mode=ctx.resolved_mode,
                strict_mode=ctx.resolved_strict,
            )
            return

        mcp_attachments: list[dict] = []
        mcp_task: asyncio.Task[tuple[str | None, list[dict], str | None]] | None = None
        try:
            try:
                active_llm = self._bind_session_headers(
                    self._resolve_llm(llm_profile), conversation_id
                )
                if ctx.is_empty_kb and ctx.wants_pdf and not ctx.resolved_strict:
                    try:
                        if ctx.can_mcp:
                            yield {
                                "event": "status",
                                "data": {"message": "Generando circuito con MCP..."},
                            }
                            _, mcp_attachments, _ = await self._mcp.arun_mcp_step(
                                ctx.effective_question,
                                conversation_id,
                                active_llm,
                                history=ctx.history,
                            )
                        yield {"event": "status", "data": {"message": "Redactando documento..."}}
                        raw_md = await self._pdf.agenerate_pdf_markdown(
                            ctx.effective_question,
                            context=None,
                            history=ctx.history,
                            strict_mode=False,
                            llm=active_llm,
                        )
                        yield {"event": "status", "data": {"message": "Compilando PDF..."}}
                        pdf_res = await self._compile_and_save_pdf_async(
                            raw_md, ctx.display_question, conversation_id, mcp_attachments, ctx
                        )
                    except (PDFGenerationError, LLMUnavailableError) as exc:
                        err_code = (
                            "pdf_generation_failed"
                            if isinstance(exc, PDFGenerationError)
                            else "llm_unavailable"
                        )
                        yield {"event": "error", "data": {"error": err_code, "detail": str(exc)}}
                        return
                    yield self._end_event(
                        None,
                        answer=pdf_res.answer,
                        conversation_id=conversation_id,
                        pedagogical_mode=ctx.resolved_mode,
                        strict_mode=ctx.resolved_strict,
                        grounded=True,
                        attachments=pdf_res.attachments,
                    )
                    return

                if ctx.can_mcp and ctx.is_empty_kb:
                    yield {"event": "status", "data": {"message": "Generando circuito con MCP..."}}
                    mcp_text, mcp_attachments, mcp_error_note = await self._mcp.arun_mcp_step(
                        ctx.effective_question, conversation_id, active_llm, history=ctx.history
                    )
                    if mcp_text or mcp_error_note:
                        async for item in self._mcp.stream_mcp_direct(
                            effective_question=ctx.effective_question,
                            display_question=ctx.display_question,
                            mcp_output=mcp_text or mcp_error_note or "",
                            mcp_attachments=mcp_attachments,
                            history=ctx.history,
                            retrieved=[],
                            kb_id=ctx.kb_id,
                            conversation_id=conversation_id,
                            pedagogical_mode=ctx.resolved_mode,
                            strict_mode=ctx.resolved_strict,
                            active_llm=active_llm,
                        ):
                            yield item
                        return
                    empty_res = self._empty_kb_result(ctx, conversation_id)
                    yield self._end_event(
                        "empty_knowledge_base",
                        message=empty_res.message,
                        conversation_id=conversation_id,
                        pedagogical_mode=ctx.resolved_mode,
                        strict_mode=ctx.resolved_strict,
                    )
                    return

                image_description = ""
                if image is not None:
                    yield {"event": "status", "data": {"message": "Analizando imagen..."}}
                    image_description = await self._vision.aextract_image_description(
                        image, ctx.effective_question, llm=active_llm
                    )
                attachments = self._vision.prepare_attachments(
                    conversation_id, image, image_description
                )
                query_for_search = (
                    f"{ctx.effective_question}\n{image_description}".strip()
                    if image is not None
                    else ctx.effective_question
                )
                if ctx.is_empty_kb and image is not None:
                    yield {
                        "event": "status",
                        "data": {"message": "Generando explicación visual..."},
                    }
                    verification_hint, tool_data = self._detect_and_run_tools(query_for_search)
                    async for item in self._vision.stream_visual_direct(
                        effective_question=ctx.effective_question,
                        display_question=ctx.display_question,
                        image=image,
                        history=ctx.history,
                        retrieved=[],
                        hits=[],
                        retrieval_ms=0,
                        kb_id=ctx.kb_id,
                        conversation_id=conversation_id,
                        pedagogical_mode=ctx.resolved_mode,
                        strict_mode=ctx.resolved_strict,
                        verification_hint=verification_hint,
                        tool_data=tool_data,
                        active_llm=active_llm,
                        attachments=attachments,
                    ):
                        yield item
                    return

                if image is not None:
                    yield {"event": "status", "data": {"message": "Buscando en apuntes..."}}

                if ctx.can_mcp and not ctx.resolved_strict:
                    mcp_task = asyncio.create_task(
                        self._mcp.arun_mcp_step(
                            ctx.effective_question,
                            conversation_id,
                            active_llm,
                            history=ctx.history,
                        )
                    )

                search_query = await self._retrieval.acondense_question(
                    ctx.history, query_for_search, llm=active_llm
                )
            except LLMUnavailableError as exc:
                self._log(ctx.effective_question, 0, 0, 0, 0, "llm_unavailable", kb_id=ctx.kb_id)
                yield {"event": "error", "data": {"error": "llm_unavailable", "detail": str(exc)}}
                return

            hits, retrieved, retrieval_ms = await self._retrieval.aretrieve_with_step_back(
                search_query,
                top_k,
                kb_id=ctx.kb_id,
                llm=active_llm,
                allow_step_back=self.settings.enable_step_back and image is None,
            )
            if not hits:
                if ctx.wants_pdf and not ctx.resolved_strict:
                    try:
                        if ctx.can_mcp:
                            if mcp_task is not None:
                                if not mcp_task.done():
                                    yield {
                                        "event": "status",
                                        "data": {"message": "Generando circuito con MCP..."},
                                    }
                                _, mcp_attachments, _ = await mcp_task
                                mcp_task = None
                            else:
                                yield {
                                    "event": "status",
                                    "data": {"message": "Generando circuito con MCP..."},
                                }
                                _, mcp_attachments, _ = await self._mcp.arun_mcp_step(
                                    ctx.effective_question,
                                    conversation_id,
                                    active_llm,
                                    history=ctx.history,
                                )
                        yield {"event": "status", "data": {"message": "Redactando documento..."}}
                        raw_md = await self._pdf.agenerate_pdf_markdown(
                            ctx.effective_question,
                            context=None,
                            history=ctx.history,
                            strict_mode=False,
                            llm=active_llm,
                        )
                        yield {"event": "status", "data": {"message": "Compilando PDF..."}}
                        pdf_res = await self._compile_and_save_pdf_async(
                            raw_md,
                            ctx.display_question,
                            conversation_id,
                            mcp_attachments,
                            ctx,
                            attachments=attachments,
                        )
                    except (PDFGenerationError, LLMUnavailableError) as exc:
                        err_code = (
                            "pdf_generation_failed"
                            if isinstance(exc, PDFGenerationError)
                            else "llm_unavailable"
                        )
                        yield {"event": "error", "data": {"error": err_code, "detail": str(exc)}}
                        return
                    yield self._end_event(
                        None,
                        answer=pdf_res.answer,
                        conversation_id=conversation_id,
                        pedagogical_mode=ctx.resolved_mode,
                        strict_mode=ctx.resolved_strict,
                        grounded=True,
                        attachments=pdf_res.attachments,
                    )
                    return

                if ctx.can_mcp and not ctx.resolved_strict:
                    try:
                        if mcp_task is not None:
                            if not mcp_task.done():
                                yield {
                                    "event": "status",
                                    "data": {"message": "Generando circuito con MCP..."},
                                }
                            mcp_text, mcp_attachments, mcp_error_note = await mcp_task
                            mcp_task = None
                        else:
                            yield {
                                "event": "status",
                                "data": {"message": "Generando circuito con MCP..."},
                            }
                            (
                                mcp_text,
                                mcp_attachments,
                                mcp_error_note,
                            ) = await self._mcp.arun_mcp_step(
                                ctx.effective_question,
                                conversation_id,
                                active_llm,
                                history=ctx.history,
                            )
                    except LLMUnavailableError as exc:
                        self._log(
                            ctx.effective_question,
                            retrieval_ms,
                            0,
                            len(retrieved),
                            0,
                            "llm_unavailable",
                            kb_id=ctx.kb_id,
                        )
                        yield {
                            "event": "error",
                            "data": {"error": "llm_unavailable", "detail": str(exc)},
                        }
                        return
                    if mcp_text or mcp_error_note:
                        async for item in self._mcp.stream_mcp_direct(
                            effective_question=ctx.effective_question,
                            display_question=ctx.display_question,
                            mcp_output=mcp_text or mcp_error_note or "",
                            mcp_attachments=mcp_attachments,
                            history=ctx.history,
                            retrieved=retrieved,
                            kb_id=ctx.kb_id,
                            conversation_id=conversation_id,
                            pedagogical_mode=ctx.resolved_mode,
                            strict_mode=ctx.resolved_strict,
                            active_llm=active_llm,
                        ):
                            yield item
                        return

                if image is not None and not ctx.resolved_strict:
                    verification_hint, tool_data = self._detect_and_run_tools(search_query)
                    async for item in self._vision.stream_visual_direct(
                        effective_question=ctx.effective_question,
                        display_question=ctx.display_question,
                        image=image,
                        history=ctx.history,
                        retrieved=retrieved,
                        hits=hits,
                        retrieval_ms=retrieval_ms,
                        kb_id=ctx.kb_id,
                        conversation_id=conversation_id,
                        pedagogical_mode=ctx.resolved_mode,
                        strict_mode=ctx.resolved_strict,
                        verification_hint=verification_hint,
                        tool_data=tool_data,
                        active_llm=active_llm,
                        attachments=attachments,
                    ):
                        yield item
                    return

                msg = (
                    f"No se encontró evidencia suficiente en la base '{ctx.kb_name}'."
                    if self.kb_service is not None
                    else MESSAGES["below_threshold"]
                )
                self._log(
                    ctx.effective_question,
                    retrieval_ms,
                    0,
                    len(retrieved),
                    0,
                    "below_threshold",
                    kb_id=ctx.kb_id,
                )
                below_res = QueryResult(
                    None,
                    False,
                    reason="below_threshold",
                    message=msg,
                    knowledge_base_id=ctx.kb_id,
                    conversation_id=conversation_id,
                    pedagogical_mode=ctx.resolved_mode,
                    strict_mode=ctx.resolved_strict,
                )
                self._save_turn(
                    conversation_id,
                    ctx.display_question,
                    below_res,
                    ctx.kb_id,
                    attachments=attachments,
                )
                yield self._end_event(
                    "below_threshold",
                    message=msg,
                    conversation_id=conversation_id,
                    pedagogical_mode=ctx.resolved_mode,
                    strict_mode=ctx.resolved_strict,
                )
                return

            yield {
                "event": "retrieved",
                "data": {
                    "retrieved": [h.__dict__ for h in retrieved],
                    "retrieval_ms": retrieval_ms,
                },
            }

            verification_hint, tool_data = self._detect_and_run_tools(search_query)
            if ctx.can_mcp:
                try:
                    if mcp_task is not None:
                        if not mcp_task.done():
                            yield {
                                "event": "status",
                                "data": {"message": "Generando circuito con MCP..."},
                            }
                        mcp_text, mcp_attachments, mcp_error_note = await mcp_task
                        mcp_task = None
                    else:
                        yield {
                            "event": "status",
                            "data": {"message": "Generando circuito con MCP..."},
                        }
                        mcp_text, mcp_attachments, mcp_error_note = await self._mcp.arun_mcp_step(
                            ctx.effective_question,
                            conversation_id,
                            active_llm,
                            history=ctx.history,
                        )
                except LLMUnavailableError as exc:
                    self._log(
                        ctx.effective_question,
                        retrieval_ms,
                        0,
                        len(retrieved),
                        len(hits),
                        "llm_unavailable",
                        kb_id=ctx.kb_id,
                    )
                    yield {
                        "event": "error",
                        "data": {"error": "llm_unavailable", "detail": str(exc)},
                    }
                    return
                extra_hint = mcp_text or mcp_error_note
                if mcp_attachments and extra_hint:
                    extra_hint += MCP_DIAGRAM_ATTACHED_NOTE
                if extra_hint:
                    verification_hint = (
                        f"{verification_hint}\n---\n{extra_hint}"
                        if verification_hint
                        else extra_hint
                    )
        finally:
            if mcp_task is not None:
                if not mcp_task.done():
                    mcp_task.cancel()
                    with suppress(asyncio.CancelledError, Exception):
                        await mcp_task
                elif not mcp_task.cancelled():
                    with suppress(Exception):
                        mcp_task.exception()

        context = format_context(hits)
        if ctx.resolved_mode == "generate":
            try:
                yield {
                    "event": "status",
                    "data": {"message": "Generando ejercicios nuevos y verificando soluciones..."},
                }
                exercises = await agenerate_exercises_pipeline(
                    ctx.effective_question,
                    context,
                    active_llm,
                    vector_score_fn=self._retrieval.make_exercise_score_fn(ctx.kb_id),
                    tool_solver_fn=lambda stmt: self._detect_and_run_tools(stmt)[0],
                    previous_statements=extract_previous_statements(ctx.history),
                    concise_mode=concise_mode,
                )
            except LLMUnavailableError as exc:
                yield {"event": "error", "data": {"error": "llm_unavailable", "detail": str(exc)}}
                return
            if not exercises:
                empty_gen = QueryResult(
                    None,
                    False,
                    retrieved=retrieved,
                    reason="model_refused",
                    message=MESSAGES["model_refused"],
                    knowledge_base_id=ctx.kb_id,
                    conversation_id=conversation_id,
                    pedagogical_mode=ctx.resolved_mode,
                    strict_mode=ctx.resolved_strict,
                )
                self._save_turn(
                    conversation_id,
                    ctx.display_question,
                    empty_gen,
                    ctx.kb_id,
                    attachments=attachments,
                )
                yield self._end_event(
                    "model_refused",
                    message=MESSAGES["model_refused"],
                    conversation_id=conversation_id,
                    pedagogical_mode=ctx.resolved_mode,
                    strict_mode=ctx.resolved_strict,
                )
                return
            if ctx.wants_pdf:
                try:
                    yield {"event": "status", "data": {"message": "Compilando guía en PDF..."}}
                    pdf_title = f"Guía de Ejercicios: {ctx.display_question[:60]}".strip()
                    raw_md = format_exercises_pdf(exercises, title=pdf_title)
                    pdf_res = await self._compile_and_save_pdf_async(
                        raw_md,
                        pdf_title,
                        conversation_id,
                        mcp_attachments,
                        ctx,
                        attachments=attachments,
                        retrieved=retrieved,
                    )
                except PDFGenerationError as exc:
                    yield {
                        "event": "error",
                        "data": {"error": "pdf_generation_failed", "detail": str(exc)},
                    }
                    return
                yield self._end_event(
                    None,
                    answer=pdf_res.answer,
                    conversation_id=conversation_id,
                    pedagogical_mode=ctx.resolved_mode,
                    strict_mode=ctx.resolved_strict,
                    grounded=True,
                    attachments=pdf_res.attachments,
                )
                return
            chat_md = format_exercises_chat(exercises)
            valid_ids = set(range(1, len(hits) + 1))
            cited_ids = [n for n in extract_citations(chat_md) if n in valid_ids]
            sources = [to_hit(i, hits[i - 1][0], hits[i - 1][1]) for i in cited_ids]
            gen_res = QueryResult(
                chat_md,
                True,
                sources=sources,
                retrieved=retrieved,
                knowledge_base_id=ctx.kb_id,
                conversation_id=conversation_id,
                pedagogical_mode=ctx.resolved_mode,
                strict_mode=ctx.resolved_strict,
            )
            self._save_turn(
                conversation_id,
                ctx.display_question,
                gen_res,
                ctx.kb_id,
                attachments=attachments,
            )
            yield {"event": "token", "data": {"delta": chat_md}}
            yield self._end_event(
                None,
                answer=chat_md,
                sources=sources,
                conversation_id=conversation_id,
                pedagogical_mode=ctx.resolved_mode,
                strict_mode=ctx.resolved_strict,
                grounded=True,
            )
            return

        if ctx.wants_pdf:
            try:
                yield {"event": "status", "data": {"message": "Redactando documento..."}}
                raw_md = await self._pdf.agenerate_pdf_markdown(
                    ctx.effective_question,
                    context=context,
                    history=ctx.history,
                    strict_mode=ctx.resolved_strict,
                    llm=active_llm,
                )
                if ctx.resolved_strict:
                    fail_reason = self._pdf.validate_strict_pdf_citations(raw_md, hits)
                    if fail_reason == "no_citations":
                        raw_md = await self._pdf.agenerate_pdf_markdown(
                            ctx.effective_question + CITATION_REMINDER,
                            context=context,
                            history=ctx.history,
                            strict_mode=True,
                            llm=active_llm,
                        )
                        fail_reason = self._pdf.validate_strict_pdf_citations(raw_md, hits)
                    if fail_reason is not None:
                        abstention = QueryResult(
                            None,
                            False,
                            retrieved=retrieved,
                            reason=fail_reason,
                            message=MESSAGES[fail_reason],
                            knowledge_base_id=ctx.kb_id,
                            conversation_id=conversation_id,
                            pedagogical_mode=ctx.resolved_mode,
                            strict_mode=ctx.resolved_strict,
                        )
                        self._save_turn(
                            conversation_id,
                            ctx.display_question,
                            abstention,
                            ctx.kb_id,
                            attachments=attachments,
                        )
                        yield self._end_event(
                            fail_reason,
                            message=MESSAGES[fail_reason],
                            conversation_id=conversation_id,
                            pedagogical_mode=ctx.resolved_mode,
                            strict_mode=ctx.resolved_strict,
                        )
                        return
                yield {"event": "status", "data": {"message": "Compilando PDF..."}}
                pdf_res = await self._compile_and_save_pdf_async(
                    raw_md,
                    ctx.display_question,
                    conversation_id,
                    mcp_attachments,
                    ctx,
                    attachments=attachments,
                )
            except (PDFGenerationError, LLMUnavailableError) as exc:
                err_code = (
                    "pdf_generation_failed"
                    if isinstance(exc, PDFGenerationError)
                    else "llm_unavailable"
                )
                yield {"event": "error", "data": {"error": err_code, "detail": str(exc)}}
                return
            yield self._end_event(
                None,
                answer=pdf_res.answer,
                conversation_id=conversation_id,
                pedagogical_mode=ctx.resolved_mode,
                strict_mode=ctx.resolved_strict,
                grounded=True,
                attachments=pdf_res.attachments,
            )
            return

        prompt_template = self._generation.build_prompt_template(
            history=ctx.history,
            pedagogical_mode=ctx.resolved_mode,
            strict_mode=ctx.resolved_strict,
            verification_hint=verification_hint,
            concise_mode=concise_mode,
        )
        stream_llm = (
            with_max_tokens(active_llm, self.settings.concise_max_output_tokens)
            if concise_mode
            else active_llm
        )
        chain_input: dict[str, Any] = {"context": context, "question": ctx.effective_question}
        if ctx.history:
            chain_input["history"] = format_history(ctx.history)

        image_data_uri = image.data_uri if image is not None else None
        full_text: list[str] = []
        t1 = time.perf_counter()

        try:
            if image_data_uri:
                mm_messages = build_multimodal_rag_messages(
                    prompt_template, chain_input, image_data_uri
                )
                async for chunk in stream_llm.astream(mm_messages):
                    content = chunk.content if hasattr(chunk, "content") else str(chunk)
                    if content:
                        full_text.append(content)
                        yield {"event": "token", "data": {"token": content}}
            else:
                chain = prompt_template | stream_llm
                async for chunk in chain.astream(chain_input):
                    content = chunk.content if hasattr(chunk, "content") else str(chunk)
                    if content:
                        full_text.append(content)
                        yield {"event": "token", "data": {"token": content}}
        except LLM_CONNECTION_ERRORS as exc:
            logger.warning(json.dumps({"event": "llm_error", "error": type(exc).__name__}))
            self._log(
                ctx.effective_question,
                retrieval_ms,
                int((time.perf_counter() - t1) * 1000),
                len(retrieved),
                len(hits),
                "llm_unavailable",
                kb_id=ctx.kb_id,
            )
            yield {
                "event": "error",
                "data": {"error": "llm_unavailable", "detail": LLM_UNAVAILABLE_MSG},
            }
            return

        accumulated = "".join(full_text).strip()
        try:
            result = await self._generation.afinalize_generation(
                accumulated,
                context,
                ctx.effective_question,
                retrieved,
                hits,
                retrieval_ms,
                t1,
                ctx.kb_id,
                history=ctx.history,
                conversation_id=conversation_id,
                pedagogical_mode=ctx.resolved_mode,
                strict_mode=ctx.resolved_strict,
                verification_hint=verification_hint,
                tool_data=tool_data,
                llm=active_llm,
                image_data_uri=image_data_uri,
            )
        except LLMUnavailableError as exc:
            self._log(
                ctx.effective_question,
                retrieval_ms,
                int((time.perf_counter() - t1) * 1000),
                len(retrieved),
                len(hits),
                "llm_unavailable",
                kb_id=ctx.kb_id,
            )
            yield {"event": "error", "data": {"error": "llm_unavailable", "detail": str(exc)}}
            return

        self._save_turn(
            conversation_id,
            ctx.display_question,
            result,
            ctx.kb_id,
            attachments=attachments,
            assistant_attachments=mcp_attachments,
        )
        cited_ids = [s.id for s in result.sources]
        yield self._end_event(
            result.reason,
            answer=result.answer,
            sources=result.sources,
            cited=cited_ids,
            message=result.message,
            conversation_id=conversation_id,
            pedagogical_mode=ctx.resolved_mode,
            strict_mode=ctx.resolved_strict,
            verification_data=tool_data,
            grounded=result.grounded,
            attachments=mcp_attachments,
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
        return self._generation.answer_llm_fallback(
            question=question,
            knowledge_base_id=knowledge_base_id,
            conversation_id=conversation_id,
            pedagogical_mode=pedagogical_mode,
            strict_mode=strict_mode,
            llm_profile=llm_profile,
            image=image,
            concise_mode=concise_mode,
        )

    @staticmethod
    def _log(
        question,
        retrieval_ms,
        generation_ms,
        found,
        kept,
        outcome,
        cited=0,
        kb_id: str = "general",
    ) -> None:
        logger.info(
            json.dumps(
                {
                    "event": "query",
                    "knowledge_base_id": kb_id,
                    "question_len": len(question),
                    "retrieval_ms": retrieval_ms,
                    "generation_ms": generation_ms,
                    "found": found,
                    "above_threshold": kept,
                    "cited": cited,
                    "outcome": outcome,
                }
            )
        )
