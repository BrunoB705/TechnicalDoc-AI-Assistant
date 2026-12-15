import asyncio
import base64
import json
import logging
import re
import time
import unicodedata
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any

import httpx
import openai
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel

from app.config import Settings
from app.conversations.files import sanitize_pdf_filename, save_chat_pdf
from app.conversations.images import (
    ValidatedImage,
    resolve_chat_image_path,
    save_chat_image,
    validate_and_decode_image,
)
from app.conversations.service import ConversationService
from app.documents.pdf_generator import (
    PDFGenerator,
    extract_document_title,
    strip_citation_markers,
)
from app.exceptions import (
    EmptyIndexError,
    InvalidConversationError,
    LLMUnavailableError,
    PDFGenerationError,
    ReadOnlyModeError,
    VisionNotSupportedError,
)
from app.knowledge_bases.service import KnowledgeBaseService
from app.rag.citations import extract_citations, strip_invalid_citations
from app.rag.exercise_generator import (
    agenerate_exercises_pipeline,
    extract_previous_statements,
    format_exercises_chat,
    format_exercises_pdf,
    generate_exercises_pipeline,
)
from app.rag.prompts import (
    CITATION_REMINDER,
    CONDENSE_PROMPT,
    CONVERSATIONAL_PROMPT,
    DEFAULT_IMAGE_QUESTION,
    NO_EVIDENCE,
    PROMPT,
    STEP_BACK_PROMPT,
    build_mcp_direct_messages,
    build_llm_fallback_messages,
    build_mcp_router_messages,
    build_multimodal_rag_messages,
    build_pdf_document_messages,
    build_professor_prompt,
    build_vision_extract_messages,
    build_visual_direct_messages,
    detect_pdf_intent,
    format_history,
)
from app.rag.tools.registry import ToolRegistry, get_default_registry

logger = logging.getLogger("rag")

_LLM_CONNECTION_ERRORS = (
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.APIStatusError,
    httpx.ConnectError,
    httpx.TimeoutException,
    ConnectionError,
    TimeoutError,
)
_LLM_UNAVAILABLE_MSG = "El modelo de lenguaje no está disponible o agotó el tiempo de espera."

MESSAGES = {
    "below_threshold": "No se encontró evidencia suficientemente relevante en la documentación.",
    "empty_knowledge_base": "La base seleccionada no contiene documentos cargados.",
    "model_refused": "La documentación disponible no contiene información para responder esto.",
    "no_citations": (
        "No se pudo verificar la respuesta contra las fuentes recuperadas (faltan citas)."
    ),
    "missing_premise_strict": (
        "La base de conocimiento no contiene la convención o regla necesaria para resolver "
        "este problema y el Modo Estricto está activo."
    ),
}


@dataclass
class SourceHit:
    id: int
    source: str
    section: str | None
    page: int | None
    snippet: str
    score: float
    knowledge_base_id: str = "general"


@dataclass
class QueryResult:
    answer: str | None
    grounded: bool
    sources: list[SourceHit] = field(default_factory=list)
    retrieved: list[SourceHit] = field(default_factory=list)
    reason: str | None = None
    message: str | None = None
    knowledge_base_id: str = "general"
    conversation_id: str | None = None
    pedagogical_mode: str = "auto"
    strict_mode: bool = False
    verification_data: dict[str, Any] | None = None
    attachments: list[dict] = field(default_factory=list)


def _to_hit(idx: int, doc: Document, score: float) -> SourceHit:
    m = doc.metadata
    return SourceHit(
        id=idx,
        source=m.get("source", "desconocido"),
        section=m.get("section"),
        page=m.get("page"),
        snippet=doc.page_content[:300],
        score=round(float(score), 4),
        knowledge_base_id=m.get("knowledge_base_id", "general"),
    )


def format_context(hits: list[tuple[Document, float]]) -> str:
    blocks = []
    for i, (doc, _) in enumerate(hits, start=1):
        m = doc.metadata
        loc = " · ".join(str(x) for x in (m.get("source"), m.get("section"), m.get("page")) if x)
        blocks.append(f"[{i}] ({loc})\n{doc.page_content}")
    return "\n\n".join(blocks)


class RAGService:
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

    def validate_vision_profile(self, llm_profile: str | None) -> None:
        """Valida que el perfil de LLM resuelto soporte análisis de imágenes."""
        profile = llm_profile or self.settings.default_llm_profile
        if profile != "opencode":
            raise VisionNotSupportedError(
                "Adjuntar imágenes solo está disponible con el perfil OpenCode Go."
            )

    def _resolve_llm(self, llm_profile: str | None) -> BaseChatModel:
        if llm_profile is None or self._llm_resolver is None:
            return self.llm
        return self._llm_resolver(llm_profile)

    def _prepare_attachments(
        self,
        conversation_id: str | None,
        image: ValidatedImage | None,
        description: str,
    ) -> list[dict] | None:
        if image is None or not conversation_id or self.settings.read_only_mode:
            return None
        image_id, _ = save_chat_image(self.settings.chat_images_dir, conversation_id, image)
        return [
            {
                "id": image_id,
                "mime_type": image.mime_type,
                "filename": image.filename,
                "url": f"/conversations/{conversation_id}/images/{image_id}",
                "description": description,
            }
        ]

    def _extract_image_description(
        self, image: ValidatedImage, question: str, llm: BaseChatModel | None = None
    ) -> str:
        active_llm = self._with_max_tokens(llm or self.llm, 512)
        msgs = build_vision_extract_messages(image.data_uri, question)
        try:
            msg = active_llm.invoke(msgs)
        except _LLM_CONNECTION_ERRORS as exc:
            logger.warning(json.dumps({"event": "llm_error", "error": type(exc).__name__}))
            raise LLMUnavailableError(_LLM_UNAVAILABLE_MSG) from exc
        return str(msg.content).strip()

    async def _aextract_image_description(
        self, image: ValidatedImage, question: str, llm: BaseChatModel | None = None
    ) -> str:
        active_llm = self._with_max_tokens(llm or self.llm, 512)
        msgs = build_vision_extract_messages(image.data_uri, question)
        try:
            msg = await active_llm.ainvoke(msgs)
        except _LLM_CONNECTION_ERRORS as exc:
            logger.warning(json.dumps({"event": "llm_error", "error": type(exc).__name__}))
            raise LLMUnavailableError(_LLM_UNAVAILABLE_MSG) from exc
        return str(msg.content).strip()

    @staticmethod
    def _coerce_text_content(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if isinstance(block, dict):
                    text = block.get("text")
                    if text:
                        parts.append(str(text))
                elif block is not None:
                    parts.append(str(block))
            return "".join(parts)
        return str(content) if content is not None else ""

    def _generate_visual_direct(
        self,
        question: str,
        image_data_uri: str,
        history: list[tuple[str, str]] | None = None,
        pedagogical_mode: str = "auto",
        verification_hint: str | None = None,
        llm: BaseChatModel | None = None,
    ) -> str:
        active_llm = llm or self.llm
        msgs = build_visual_direct_messages(
            question=question,
            image_data_uri=image_data_uri,
            history=history,
            mode=pedagogical_mode,
            verification_hint=verification_hint,
        )
        try:
            msg = active_llm.invoke(msgs)
        except _LLM_CONNECTION_ERRORS as exc:
            logger.warning(json.dumps({"event": "llm_error", "error": type(exc).__name__}))
            raise LLMUnavailableError(_LLM_UNAVAILABLE_MSG) from exc
        return self._coerce_text_content(msg.content).strip()

    async def _agenerate_visual_direct(
        self,
        question: str,
        image_data_uri: str,
        history: list[tuple[str, str]] | None = None,
        pedagogical_mode: str = "auto",
        verification_hint: str | None = None,
        llm: BaseChatModel | None = None,
    ) -> str:
        active_llm = llm or self.llm
        msgs = build_visual_direct_messages(
            question=question,
            image_data_uri=image_data_uri,
            history=history,
            mode=pedagogical_mode,
            verification_hint=verification_hint,
        )
        try:
            msg = await active_llm.ainvoke(msgs)
        except _LLM_CONNECTION_ERRORS as exc:
            logger.warning(json.dumps({"event": "llm_error", "error": type(exc).__name__}))
            raise LLMUnavailableError(_LLM_UNAVAILABLE_MSG) from exc
        return self._coerce_text_content(msg.content).strip()

    def _bind_session_headers(
        self, llm: BaseChatModel, conversation_id: str | None
    ) -> BaseChatModel:
        """Adjunta headers de sesión AgentScope para agrupar llamadas por conversación."""
        if not conversation_id or getattr(llm, "_llm_type", None) != "openai-chat":
            return llm
        headers: dict[str, str] = {"X-AgentScope-Session": f"techdoc-{conversation_id}"}
        if self.conversation_service is not None:
            try:
                conv = self.conversation_service.get_conversation(conversation_id)
                raw_title = " ".join((conv.title or "").split())[:120]
                title = (
                    unicodedata.normalize("NFKD", raw_title)
                    .encode("ascii", "ignore")
                    .decode("ascii")
                )
                if title:
                    headers["X-AgentScope-Title"] = title
            except Exception:
                pass
        return llm.bind(extra_headers=headers)  # type: ignore[return-value]

    @staticmethod
    def _with_max_tokens(llm: BaseChatModel, max_tokens: int) -> BaseChatModel:
        """Limita tokens de salida en llamadas auxiliares cuando el cliente lo soporta."""
        llm_type = getattr(llm, "_llm_type", None)
        if not hasattr(llm, "bind"):
            return llm
        try:
            if llm_type == "openai-chat":
                return llm.bind(max_tokens=max_tokens)  # type: ignore[return-value]
            if llm_type == "chat-ollama":
                return llm.bind(num_predict=max_tokens)  # type: ignore[return-value]
        except Exception:
            return llm
        return llm

    def _condense_question(
        self, history: list[tuple[str, str]], question: str, llm: BaseChatModel | None = None
    ) -> str:
        if not history:
            return question
        active_llm = self._with_max_tokens(llm or self.llm, 192)
        compact_history = format_history(history, max_messages=4, max_chars_per_message=500)
        try:
            msg = (CONDENSE_PROMPT | active_llm).invoke(
                {"history": compact_history, "question": question}
            )
        except _LLM_CONNECTION_ERRORS as exc:
            logger.warning(json.dumps({"event": "llm_error", "error": type(exc).__name__}))
            raise LLMUnavailableError(_LLM_UNAVAILABLE_MSG) from exc
        return str(msg.content).strip() or question

    async def _acondense_question(
        self, history: list[tuple[str, str]], question: str, llm: BaseChatModel | None = None
    ) -> str:
        if not history:
            return question
        active_llm = self._with_max_tokens(llm or self.llm, 192)
        compact_history = format_history(history, max_messages=4, max_chars_per_message=500)
        try:
            msg = await (CONDENSE_PROMPT | active_llm).ainvoke(
                {"history": compact_history, "question": question}
            )
        except _LLM_CONNECTION_ERRORS as exc:
            logger.warning(json.dumps({"event": "llm_error", "error": type(exc).__name__}))
            raise LLMUnavailableError(_LLM_UNAVAILABLE_MSG) from exc
        return str(msg.content).strip() or question

    def _step_back_question(self, question: str, llm: BaseChatModel | None = None) -> str:
        active_llm = self._with_max_tokens(llm or self.llm, 192)
        try:
            msg = (STEP_BACK_PROMPT | active_llm).invoke({"question": question})
            text = str(msg.content).strip()
            return text or question
        except _LLM_CONNECTION_ERRORS as exc:
            logger.warning(json.dumps({"event": "step_back_error", "error": type(exc).__name__}))
            return question

    async def _astep_back_question(self, question: str, llm: BaseChatModel | None = None) -> str:
        active_llm = self._with_max_tokens(llm or self.llm, 192)
        try:
            msg = await (STEP_BACK_PROMPT | active_llm).ainvoke({"question": question})
            text = str(msg.content).strip()
            return text or question
        except _LLM_CONNECTION_ERRORS as exc:
            logger.warning(json.dumps({"event": "step_back_error", "error": type(exc).__name__}))
            return question

    @staticmethod
    def _clean_for_number_search(text: str) -> str:
        """Limpia menciones a estándares o tamaños de bits para no confundirlos con operandos."""
        cleaned = re.sub(r"\bieee[- ]?754\b", " ", text, flags=re.IGNORECASE)
        cleaned = re.sub(r"\b(?:ca2|ca1|c2|c1)\b", " ", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\b\d+\s*bits?\b", " ", cleaned, flags=re.IGNORECASE)
        return cleaned

    def _detect_and_run_tools(self, question: str) -> tuple[str | None, dict[str, Any]]:
        """Detecta patrones computables comunes (IEEE 754, Ca2, bases, calculadora)
        y ejecuta herramientas deterministas de apoyo.
        """
        low = question.lower()
        tool_data: dict[str, Any] = {}
        hints: list[str] = []

        # 1. Detección de IEEE 754
        if any(w in low for w in ("ieee", "flotante", "precisión", "precision")):
            fmt = "binary32"
            if any(w in low for w in ("media", "16", "binary16", "half")):
                fmt = "binary16"
            elif any(w in low for w in ("doble", "64", "binary64", "double")):
                fmt = "binary64"

            val = None
            if "\bnan\b" in low or "not a number" in low:
                val = "nan"
            elif any(inf_w in low for inf_w in ("\binf\b", "infinito", "infinity")):
                val = "-inf" if any(neg in low for neg in ("-inf", "negativo", "menos")) else "inf"
            else:
                cleaned_q = self._clean_for_number_search(question)
                m_num = re.search(r"(-?\d+(?:\.\d+)?)", cleaned_q)
                if m_num:
                    val = float(m_num.group(1))

            if val is not None:
                res = self.tool_registry.execute("ieee754", value=val, format_name=fmt)
                if res.success:
                    hints.append(f"Cálculo IEEE 754 para {val} ({fmt}):\n{res.output}")
                    tool_data["ieee754"] = res.data

        # 2. Detección de Complemento a Dos / Enteros
        if any(w in low for w in ("complemento", "ca2", "ca1", "signo y magnitud")):
            cleaned_q = self._clean_for_number_search(question)
            m_num = re.search(r"(-?\d+)", cleaned_q)
            m_bits = re.search(r"(\d+)\s*bits?", low)
            bits = int(m_bits.group(1)) if m_bits else 8
            if m_num:
                val = int(m_num.group(1))
                res = self.tool_registry.execute("integer_representation", value=val, bits=bits)
                if res.success:
                    hints.append(f"Representación entera para {val} ({bits} bits):\n{res.output}")
                    tool_data["integer_representation"] = res.data

        # 3. Conversión de bases
        if any(
            w in low
            for w in (
                "a binario",
                "a hexadecimal",
                "a octal",
                "en binario",
                "en hexadecimal",
                "en octal",
                "base 16",
                "base 2",
                "base 8",
            )
        ):
            cleaned_q = self._clean_for_number_search(question)
            m_num = re.search(r"(-?\d+)", cleaned_q)
            m_bits = re.search(r"(\d+)\s*bits?", low)
            bits = int(m_bits.group(1)) if m_bits else None
            if m_num:
                val = int(m_num.group(1))
                res = self.tool_registry.execute("base_converter", value=val, bits=bits)
                if res.success:
                    hints.append(f"Conversión de base para {val}:\n{res.output}")
                    tool_data["base_converter"] = res.data

        # 4. Operaciones aritméticas / módulo
        if any(w in low for w in ("mod", "%", "módulo", "modulo", "resto")):
            m_mod = re.search(r"(\d+)\s*(?:mod|%|módulo|modulo)\s*(\d+)", low)
            if m_mod:
                expr = f"{m_mod.group(1)} % {m_mod.group(2)}"
                res = self.tool_registry.execute("calculator", expression=expr)
                if res.success:
                    hints.append(f"Operación módulo calculada: {expr} = {res.output}")
                    tool_data["calculator"] = res.data

        combined = "\n---\n".join(hints) if hints else None
        return combined, tool_data

    def _generate(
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
        active_llm = llm or self.llm
        if concise_mode:
            active_llm = self._with_max_tokens(active_llm, self.settings.concise_max_output_tokens)
        try:
            if self.settings.enable_professor:
                prompt_template = build_professor_prompt(
                    mode=pedagogical_mode,
                    strict_mode=strict_mode,
                    verification_hint=verification_hint,
                    has_history=bool(history),
                    concise_mode=concise_mode,
                )
            elif history:
                prompt_template = CONVERSATIONAL_PROMPT
            else:
                prompt_template = PROMPT

            chain_input: dict[str, Any] = {"context": context, "question": question}
            if history:
                chain_input["history"] = format_history(history)

            if image_data_uri:
                msgs = build_multimodal_rag_messages(prompt_template, chain_input, image_data_uri)
                msg = active_llm.invoke(msgs)
            else:
                msg = (prompt_template | active_llm).invoke(chain_input)
        except _LLM_CONNECTION_ERRORS as exc:
            logger.warning(json.dumps({"event": "llm_error", "error": type(exc).__name__}))
            raise LLMUnavailableError(_LLM_UNAVAILABLE_MSG) from exc
        return str(msg.content).strip()

    async def _agenerate(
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
        active_llm = llm or self.llm
        if concise_mode:
            active_llm = self._with_max_tokens(active_llm, self.settings.concise_max_output_tokens)
        try:
            if self.settings.enable_professor:
                prompt_template = build_professor_prompt(
                    mode=pedagogical_mode,
                    strict_mode=strict_mode,
                    verification_hint=verification_hint,
                    has_history=bool(history),
                    concise_mode=concise_mode,
                )
            elif history:
                prompt_template = CONVERSATIONAL_PROMPT
            else:
                prompt_template = PROMPT

            chain_input: dict[str, Any] = {"context": context, "question": question}
            if history:
                chain_input["history"] = format_history(history)

            if image_data_uri:
                msgs = build_multimodal_rag_messages(prompt_template, chain_input, image_data_uri)
                msg = await active_llm.ainvoke(msgs)
            else:
                msg = await (prompt_template | active_llm).ainvoke(chain_input)
        except _LLM_CONNECTION_ERRORS as exc:
            logger.warning(json.dumps({"event": "llm_error", "error": type(exc).__name__}))
            raise LLMUnavailableError(_LLM_UNAVAILABLE_MSG) from exc
        return str(msg.content).strip()

    def _validate_and_resolve_conv_kb(
        self, conversation_id: str | None, requested_kb_id: str | None
    ) -> tuple[str, list[tuple[str, str]]]:
        """Valida que la conversación exista y que pertenezca a la base solicitada.

        Si requested_kb_id es None pero conversation_id fue provisto, infiere la base asociada
        a la conversación. Recupera el historial filtrado por esa base.
        """
        if not conversation_id or self.conversation_service is None:
            return requested_kb_id or self.settings.default_kb_id, []

        conv = self.conversation_service.get_conversation(conversation_id)
        conv_kb = conv.last_kb_id or self.settings.default_kb_id

        if requested_kb_id is not None and requested_kb_id != conv_kb:
            raise InvalidConversationError(
                f"La conversación '{conversation_id}' pertenece a la base '{conv_kb}', "
                f"no a la base '{requested_kb_id}' solicitada."
            )

        resolved_kb = conv_kb
        history = self.conversation_service.get_recent_history(
            conversation_id, self.settings.conversation_window_exchanges, kb_id=resolved_kb
        )
        return resolved_kb, history

    def _resolve_history(
        self, conversation_id: str | None, kb_id: str | None = None
    ) -> list[tuple[str, str]]:
        if conversation_id and self.conversation_service is not None:
            return self.conversation_service.get_recent_history(
                conversation_id, self.settings.conversation_window_exchanges, kb_id=kb_id
            )
        return []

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

    _MCP_TRIGGER_RE = re.compile(
        r"(circuito|compuerta|puerta\s+l[oó]gica|multiplexor|\bmux\b|\bdemux\b|\bmcp\b|"
        r"tabla\s+de\s+verdad|esquema\s+l[oó]gico|diagrama|\b(?:and|or|xor|nand|nor|xnor)\b)",
        re.IGNORECASE,
    )

    def _should_try_mcp(
        self,
        question: str,
        pedagogical_mode: str,
        strict_mode: bool,
        is_empty_kb: bool,
    ) -> bool:
        if self.mcp_manager is None:
            return False
        if pedagogical_mode == "hint":
            return False
        if strict_mode and is_empty_kb:
            return False
        tools = self.mcp_manager.list_tools()
        if not tools:
            return False
        return bool(self._MCP_TRIGGER_RE.search(question or ""))

    @staticmethod
    def _parse_mcp_call(raw_text: str) -> tuple[str | None, dict[str, Any]] | None:
        text = (raw_text or "").strip()
        m_fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if m_fence:
            text = m_fence.group(1)
        else:
            start = text.find("{")
            end = text.rfind("}")
            if start != -1 and end > start:
                text = text[start : end + 1]
        try:
            data = json.loads(text)
        except ValueError:
            return None
        if not isinstance(data, dict):
            return None
        tool_name = data.get("tool")
        if tool_name is None:
            return None, {}
        args = data.get("arguments")
        return str(tool_name), args if isinstance(args, dict) else {}

    def _save_mcp_images(
        self,
        conversation_id: str | None,
        images: list[tuple[bytes, str]],
        description: str,
    ) -> list[dict]:
        saved: list[dict] = []
        short_desc = description[:500]
        for raw_bytes, mime in images:
            clean_mime = mime or "image/png"
            b64 = base64.b64encode(raw_bytes).decode("ascii")
            if conversation_id and not self.settings.read_only_mode:
                validated = validate_and_decode_image(
                    b64, clean_mime, filename="circuito.png", max_mb=self.settings.max_chat_image_mb
                )
                image_id, _ = save_chat_image(
                    self.settings.chat_images_dir, conversation_id, validated
                )
                saved.append(
                    {
                        "id": image_id,
                        "mime_type": validated.mime_type,
                        "filename": validated.filename,
                        "url": f"/conversations/{conversation_id}/images/{image_id}",
                        "description": short_desc,
                    }
                )
            else:
                saved.append(
                    {
                        "id": uuid.uuid4().hex,
                        "mime_type": clean_mime,
                        "filename": "circuito.png",
                        "url": f"data:{clean_mime};base64,{b64}",
                        "description": short_desc,
                    }
                )
        return saved

    def _run_mcp_step(
        self,
        question: str,
        conversation_id: str | None,
        llm: BaseChatModel,
        history: list[tuple[str, str]] | None = None,
    ) -> tuple[str | None, list[dict], str | None]:
        assert self.mcp_manager is not None
        tools = self.mcp_manager.list_tools()
        valid_names = {t.name for t in tools}
        router_llm = self._with_max_tokens(llm, 384)

        def _plan(err_msg: str | None = None) -> tuple[str | None, dict[str, Any]] | None:
            msgs = build_mcp_router_messages(
                question, tools, error_feedback=err_msg, history=history
            )
            try:
                raw = router_llm.invoke(msgs)
            except _LLM_CONNECTION_ERRORS as exc:
                logger.warning(json.dumps({"event": "llm_error", "error": type(exc).__name__}))
                raise LLMUnavailableError(_LLM_UNAVAILABLE_MSG) from exc
            return self._parse_mcp_call(str(raw.content))

        parsed = _plan()
        if not parsed or not parsed[0] or parsed[0] not in valid_names:
            return None, [], None

        res = self.mcp_manager.call_tool_sync(parsed[0], parsed[1])
        if res.is_error:
            retry_parsed = _plan(err_msg=res.text)
            if retry_parsed and retry_parsed[0] and retry_parsed[0] in valid_names:
                res = self.mcp_manager.call_tool_sync(retry_parsed[0], retry_parsed[1])
        if res.is_error:
            return None, [], "No se pudo generar el diagrama del circuito vía MCP."

        attachments = self._save_mcp_images(conversation_id, res.images, res.text)
        return res.text, attachments, None

    async def _arun_mcp_step(
        self,
        question: str,
        conversation_id: str | None,
        llm: BaseChatModel,
        history: list[tuple[str, str]] | None = None,
    ) -> tuple[str | None, list[dict], str | None]:
        assert self.mcp_manager is not None
        tools = self.mcp_manager.list_tools()
        valid_names = {t.name for t in tools}
        router_llm = self._with_max_tokens(llm, 384)

        async def _plan(err_msg: str | None = None) -> tuple[str | None, dict[str, Any]] | None:
            msgs = build_mcp_router_messages(
                question, tools, error_feedback=err_msg, history=history
            )
            try:
                raw = await router_llm.ainvoke(msgs)
            except _LLM_CONNECTION_ERRORS as exc:
                logger.warning(json.dumps({"event": "llm_error", "error": type(exc).__name__}))
                raise LLMUnavailableError(_LLM_UNAVAILABLE_MSG) from exc
            return self._parse_mcp_call(str(raw.content))

        parsed = await _plan()
        if not parsed or not parsed[0] or parsed[0] not in valid_names:
            return None, [], None

        res = await self.mcp_manager.call_tool(parsed[0], parsed[1])
        if res.is_error:
            retry_parsed = await _plan(err_msg=res.text)
            if retry_parsed and retry_parsed[0] and retry_parsed[0] in valid_names:
                res = await self.mcp_manager.call_tool(retry_parsed[0], retry_parsed[1])
        if res.is_error:
            return None, [], "No se pudo generar el diagrama del circuito vía MCP."

        attachments = self._save_mcp_images(conversation_id, res.images, res.text)
        return res.text, attachments, None

    def _generate_mcp_direct(
        self,
        question: str,
        mcp_output: str,
        history: list[tuple[str, str]] | None,
        pedagogical_mode: str,
        llm: BaseChatModel,
    ) -> str:
        msgs = build_mcp_direct_messages(
            question=question, mcp_output=mcp_output, history=history, mode=pedagogical_mode
        )
        try:
            msg = llm.invoke(msgs)
        except _LLM_CONNECTION_ERRORS as exc:
            logger.warning(json.dumps({"event": "llm_error", "error": type(exc).__name__}))
            raise LLMUnavailableError(_LLM_UNAVAILABLE_MSG) from exc
        return str(msg.content).strip()

    def _resolve_kb(self, knowledge_base_id: str | None) -> tuple[str, str, bool]:
        """Valida la KB y devuelve (kb_id, kb_name, is_empty_kb)."""
        kb_id = knowledge_base_id or self.settings.default_kb_id
        if self.kb_service is not None:
            kb = self.kb_service.get_knowledge_base(kb_id)
            return kb.id, kb.name, kb.chunks == 0
        if self.vs._collection.count() == 0:
            raise EmptyIndexError("No hay documentos indexados. Ejecutá la ingesta primero.")
        return kb_id, kb_id, False

    @staticmethod
    def _fuse_raw_results(
        found: list[tuple[Document, float]],
        extra_found: list[tuple[Document, float]],
        k: int,
    ) -> list[tuple[Document, float]]:
        by_id: dict[str, tuple[Document, float]] = {}
        for doc, score in found + extra_found:
            doc_key = doc.metadata.get("chunk_id") or doc.page_content
            if doc_key not in by_id or score > by_id[doc_key][1]:
                by_id[doc_key] = (doc, score)
        return sorted(by_id.values(), key=lambda x: x[1], reverse=True)[:k]

    def _search_raw(self, question: str, k: int, kb_id: str) -> list[tuple[Document, float]]:
        if self.vs._collection.count() == 0:
            raise EmptyIndexError("No hay documentos indexados. Ejecutá la ingesta primero.")
        return self.vs.similarity_search_with_relevance_scores(
            question, k=k, filter={"knowledge_base_id": kb_id}
        )

    def _make_exercise_score_fn(self, kb_id: str):
        def _score(statement: str) -> float:
            try:
                found = self.vs.similarity_search_with_relevance_scores(
                    statement, k=1, filter={"knowledge_base_id": kb_id}
                )
            except Exception:
                return 0.0
            if not found:
                return 0.0
            return float(found[0][1])

        return _score

    def _filter_hits(
        self, found: list[tuple[Document, float]], retrieval_ms: int
    ) -> tuple[list[tuple[Document, float]], list[SourceHit], int]:
        hits = [(d, s) for d, s in found if s >= self.settings.min_relevance]
        retrieved = [_to_hit(i, d, s) for i, (d, s) in enumerate(hits, start=1)]
        return hits, retrieved, retrieval_ms

    def _retrieve(
        self,
        question: str,
        top_k: int | None = None,
        kb_id: str = "general",
        step_back_query: str | None = None,
    ) -> tuple[list[tuple[Document, float]], list[SourceHit], int]:
        k = top_k or self.settings.top_k
        t0 = time.perf_counter()
        found = self._search_raw(question, k, kb_id)

        if (
            step_back_query
            and step_back_query.strip()
            and step_back_query.strip().lower() != question.strip().lower()
        ):
            sb_found = self.vs.similarity_search_with_relevance_scores(
                step_back_query, k=k, filter={"knowledge_base_id": kb_id}
            )
            found = self._fuse_raw_results(found, sb_found, k)

        retrieval_ms = int((time.perf_counter() - t0) * 1000)
        return self._filter_hits(found, retrieval_ms)

    def _retrieve_with_step_back(
        self,
        search_query: str,
        top_k: int | None,
        kb_id: str,
        llm: BaseChatModel,
        allow_step_back: bool,
    ) -> tuple[list[tuple[Document, float]], list[SourceHit], int]:
        if not allow_step_back:
            return self._retrieve(search_query, top_k, kb_id=kb_id)

        if self.settings.step_back_mode == "always":
            step_back_query = self._step_back_question(search_query, llm=llm)
            return self._retrieve(search_query, top_k, kb_id=kb_id, step_back_query=step_back_query)

        # Modo fallback: evita una llamada extra al LLM y una segunda búsqueda cuando ya hay hits
        k = top_k or self.settings.top_k
        t0 = time.perf_counter()
        found = self._search_raw(search_query, k, kb_id)
        search_secs = time.perf_counter() - t0
        hits, retrieved, retrieval_ms = self._filter_hits(found, int(search_secs * 1000))
        if hits:
            return hits, retrieved, retrieval_ms

        step_back_query = self._step_back_question(search_query, llm=llm)
        if (
            step_back_query
            and step_back_query.strip()
            and step_back_query.strip().lower() != search_query.strip().lower()
        ):
            t_sb = time.perf_counter()
            sb_found = self.vs.similarity_search_with_relevance_scores(
                step_back_query, k=k, filter={"knowledge_base_id": kb_id}
            )
            search_secs += time.perf_counter() - t_sb
            found = self._fuse_raw_results(found, sb_found, k)
        return self._filter_hits(found, int(search_secs * 1000))

    async def _aretrieve_with_step_back(
        self,
        search_query: str,
        top_k: int | None,
        kb_id: str,
        llm: BaseChatModel,
        allow_step_back: bool,
    ) -> tuple[list[tuple[Document, float]], list[SourceHit], int]:
        if not allow_step_back:
            return await asyncio.to_thread(self._retrieve, search_query, top_k, kb_id)

        if self.settings.step_back_mode == "always":
            step_back_query = await self._astep_back_question(search_query, llm=llm)
            return await asyncio.to_thread(
                self._retrieve, search_query, top_k, kb_id, step_back_query
            )

        # Modo fallback asíncrono y no bloqueante
        k = top_k or self.settings.top_k
        t0 = time.perf_counter()
        found = await asyncio.to_thread(self._search_raw, search_query, k, kb_id)
        search_secs = time.perf_counter() - t0
        hits, retrieved, retrieval_ms = self._filter_hits(found, int(search_secs * 1000))
        if hits:
            return hits, retrieved, retrieval_ms

        step_back_query = await self._astep_back_question(search_query, llm=llm)
        if (
            step_back_query
            and step_back_query.strip()
            and step_back_query.strip().lower() != search_query.strip().lower()
        ):
            t_sb = time.perf_counter()
            sb_found = await asyncio.to_thread(
                self.vs.similarity_search_with_relevance_scores,
                step_back_query,
                k=k,
                filter={"knowledge_base_id": kb_id},
            )
            search_secs += time.perf_counter() - t_sb
            found = self._fuse_raw_results(found, sb_found, k)
        return self._filter_hits(found, int(search_secs * 1000))

    def _postprocess_generation(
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

    def _build_visual_direct_result(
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

    def _finalize_generation(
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
            direct_text = self._generate_visual_direct(
                question=question,
                image_data_uri=image_data_uri,
                history=history,
                pedagogical_mode=pedagogical_mode,
                verification_hint=verification_hint,
                llm=llm,
            )
            return self._build_visual_direct_result(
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
            # el modelo olvidó citar: un reintento con recordatorio
            text = self._generate(
                context,
                question + CITATION_REMINDER,
                history=history,
                pedagogical_mode=pedagogical_mode,
                strict_mode=strict_mode,
                verification_hint=verification_hint,
                llm=llm,
                image_data_uri=image_data_uri,
            )

        if image_data_uri and NO_EVIDENCE not in text and not strict_mode:
            valid_ids = {h.id for h in retrieved}
            cited = [n for n in extract_citations(text) if n in valid_ids]
            if not cited:
                clean_text = strip_invalid_citations(text, valid_ids)
                return self._build_visual_direct_result(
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

        return self._postprocess_generation(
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

    async def _afinalize_generation(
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
            direct_text = await self._agenerate_visual_direct(
                question=question,
                image_data_uri=image_data_uri,
                history=history,
                pedagogical_mode=pedagogical_mode,
                verification_hint=verification_hint,
                llm=llm,
            )
            return self._build_visual_direct_result(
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
            # el modelo olvidó citar: un reintento con recordatorio
            text = await self._agenerate(
                context,
                question + CITATION_REMINDER,
                history=history,
                pedagogical_mode=pedagogical_mode,
                strict_mode=strict_mode,
                verification_hint=verification_hint,
                llm=llm,
                image_data_uri=image_data_uri,
            )

        if image_data_uri and NO_EVIDENCE not in text and not strict_mode:
            valid_ids = {h.id for h in retrieved}
            cited = [n for n in extract_citations(text) if n in valid_ids]
            if not cited:
                clean_text = strip_invalid_citations(text, valid_ids)
                return self._build_visual_direct_result(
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

        return self._postprocess_generation(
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

    def _attachments_to_embedded_images(
        self, conversation_id: str | None, attachments: list[dict]
    ) -> list[dict]:
        embedded: list[dict] = []
        for att in attachments:
            mime = att.get("mime_type", "")
            if not mime.startswith("image/"):
                continue
            url = att.get("url", "")
            data_uri = ""
            if url.startswith("data:"):
                data_uri = url
            elif conversation_id and "/images/" in url:
                image_id = url.rsplit("/", 1)[-1]
                try:
                    path = resolve_chat_image_path(
                        self.settings.chat_images_dir, conversation_id, image_id
                    )
                    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
                    data_uri = f"data:{mime};base64,{b64}"
                except Exception:
                    data_uri = ""
            if data_uri:
                embedded.append(
                    {"data_uri": data_uri, "description": att.get("description", "")}
                )
        return embedded

    def _generate_pdf_markdown(
        self,
        question: str,
        context: str | None,
        history: list[tuple[str, str]] | None = None,
        strict_mode: bool = False,
        llm: BaseChatModel | None = None,
    ) -> str:
        active_llm = self._with_max_tokens(llm or self.llm, self.settings.pdf_max_output_tokens)
        msgs = build_pdf_document_messages(
            question, context=context, history=history, strict_mode=strict_mode
        )
        try:
            msg = active_llm.invoke(msgs)
        except _LLM_CONNECTION_ERRORS as exc:
            logger.warning(json.dumps({"event": "llm_error", "error": type(exc).__name__}))
            raise LLMUnavailableError(_LLM_UNAVAILABLE_MSG) from exc
        text = str(msg.content).strip()
        if not text:
            raise PDFGenerationError(
                "El modelo devolvió una respuesta vacía al redactar el documento PDF."
            )
        return text

    async def _agenerate_pdf_markdown(
        self,
        question: str,
        context: str | None,
        history: list[tuple[str, str]] | None = None,
        strict_mode: bool = False,
        llm: BaseChatModel | None = None,
    ) -> str:
        active_llm = self._with_max_tokens(llm or self.llm, self.settings.pdf_max_output_tokens)
        msgs = build_pdf_document_messages(
            question, context=context, history=history, strict_mode=strict_mode
        )
        try:
            msg = await active_llm.ainvoke(msgs)
        except _LLM_CONNECTION_ERRORS as exc:
            logger.warning(json.dumps({"event": "llm_error", "error": type(exc).__name__}))
            raise LLMUnavailableError(_LLM_UNAVAILABLE_MSG) from exc
        text = str(msg.content).strip()
        if not text:
            raise PDFGenerationError(
                "El modelo devolvió una respuesta vacía al redactar el documento PDF."
            )
        return text

    def _finalize_pdf_attachment(
        self,
        pdf_bytes: bytes,
        title: str,
        conversation_id: str | None,
    ) -> tuple[str, dict]:
        filename = sanitize_pdf_filename(title)
        if conversation_id:
            file_id, _ = save_chat_pdf(
                self.settings.chat_files_dir, conversation_id, pdf_bytes, filename
            )
            url = f"/conversations/{conversation_id}/files/{file_id}"
        else:
            file_id = uuid.uuid4().hex
            b64 = base64.b64encode(pdf_bytes).decode("ascii")
            url = f"data:application/pdf;base64,{b64}"
        att = {
            "id": file_id,
            "mime_type": "application/pdf",
            "filename": filename,
            "url": url,
            "description": title,
        }
        confirmation = f"Listo, generé el PDF **{title}**."
        return confirmation, att

    @staticmethod
    def _validate_strict_pdf_citations(raw_md: str, hits: list[SourceHit]) -> str | None:
        """Valida respaldo estricto sin alterar indentación de código ni índices de arreglos."""
        text = (raw_md or "").strip()
        if not text or NO_EVIDENCE in text:
            return "model_refused"
        cited = [c for c in extract_citations(text) if 1 <= c <= len(hits)]
        if not cited:
            return "no_citations"
        return None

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

        resolved_kb, history = self._validate_and_resolve_conv_kb(
            conversation_id, knowledge_base_id
        )
        kb_id, kb_name, is_empty_kb = self._resolve_kb(resolved_kb)

        can_mcp = image is None and self._should_try_mcp(
            effective_question, resolved_mode, resolved_strict, is_empty_kb
        )

        if is_empty_kb and (
            resolved_mode == "generate"
            or (
                (image is None or resolved_strict)
                and not can_mcp
                and not (wants_pdf and not resolved_strict)
            )
        ):
            msg = f"La base '{kb_name}' no contiene documentos cargados."
            self._log(effective_question, 0, 0, 0, 0, "empty_knowledge_base", kb_id=kb_id)
            result = QueryResult(
                None,
                False,
                reason="empty_knowledge_base",
                message=msg,
                knowledge_base_id=kb_id,
                conversation_id=conversation_id,
                pedagogical_mode=resolved_mode,
                strict_mode=resolved_strict,
            )
            attachments = self._prepare_attachments(conversation_id, image, "")
            self._save_turn(
                conversation_id, display_question, result, kb_id, attachments=attachments
            )
            return result

        active_llm = self._bind_session_headers(self._resolve_llm(llm_profile), conversation_id)

        mcp_text: str | None = None
        mcp_attachments: list[dict] = []
        mcp_error_note: str | None = None
        if is_empty_kb and wants_pdf and not resolved_strict:
            if can_mcp:
                _, mcp_attachments, _ = self._run_mcp_step(
                    effective_question, conversation_id, active_llm, history=history
                )
            raw_md = self._generate_pdf_markdown(
                effective_question, context=None, history=history, strict_mode=False, llm=active_llm
            )
            clean_md = strip_citation_markers(raw_md)
            title = extract_document_title(clean_md, fallback=display_question)
            embedded = self._attachments_to_embedded_images(conversation_id, mcp_attachments)
            pdf_bytes = self.pdf_generator.compile_markdown_to_pdf_sync(
                clean_md, title, embedded_images=embedded
            )
            confirmation, pdf_att = self._finalize_pdf_attachment(pdf_bytes, title, conversation_id)
            result = QueryResult(
                confirmation,
                True,
                knowledge_base_id=kb_id,
                conversation_id=conversation_id,
                pedagogical_mode=resolved_mode,
                strict_mode=resolved_strict,
                attachments=[pdf_att],
            )
            self._save_turn(
                conversation_id,
                display_question,
                result,
                kb_id,
                assistant_attachments=[pdf_att],
            )
            return result

        if can_mcp and is_empty_kb:
            mcp_text, mcp_attachments, mcp_error_note = self._run_mcp_step(
                effective_question, conversation_id, active_llm, history=history
            )
            if mcp_text or mcp_error_note:
                t1 = time.perf_counter()
                combined_out = mcp_text or mcp_error_note or ""
                ans = self._generate_mcp_direct(
                    effective_question, combined_out, history, resolved_mode, active_llm
                )
                result = QueryResult(
                    ans,
                    True,
                    reason="mcp_tool",
                    knowledge_base_id=kb_id,
                    conversation_id=conversation_id,
                    pedagogical_mode=resolved_mode,
                    strict_mode=resolved_strict,
                    attachments=mcp_attachments,
                )
                self._save_turn(
                    conversation_id,
                    display_question,
                    result,
                    kb_id,
                    assistant_attachments=mcp_attachments,
                )
                return result
            msg = f"La base '{kb_name}' no contiene documentos cargados."
            self._log(effective_question, 0, 0, 0, 0, "empty_knowledge_base", kb_id=kb_id)
            result = QueryResult(
                None,
                False,
                reason="empty_knowledge_base",
                message=msg,
                knowledge_base_id=kb_id,
                conversation_id=conversation_id,
                pedagogical_mode=resolved_mode,
                strict_mode=resolved_strict,
            )
            self._save_turn(conversation_id, display_question, result, kb_id)
            return result

        image_description = ""
        if image is not None:
            image_description = self._extract_image_description(
                image, effective_question, llm=active_llm
            )
        attachments = self._prepare_attachments(conversation_id, image, image_description)

        query_for_search = (
            f"{effective_question}\n{image_description}".strip()
            if image is not None
            else effective_question
        )

        if is_empty_kb and image is not None:
            verification_hint, tool_data = self._detect_and_run_tools(query_for_search)
            t1 = time.perf_counter()
            direct_text = self._generate_visual_direct(
                question=effective_question,
                image_data_uri=image.data_uri,
                history=history,
                pedagogical_mode=resolved_mode,
                verification_hint=verification_hint,
                llm=active_llm,
            )
            result = self._build_visual_direct_result(
                direct_text,
                effective_question,
                [],
                [],
                0,
                t1,
                kb_id,
                conversation_id=conversation_id,
                pedagogical_mode=resolved_mode,
                strict_mode=resolved_strict,
                tool_data=tool_data,
            )
            self._save_turn(
                conversation_id, display_question, result, kb_id, attachments=attachments
            )
            return result

        search_query = self._condense_question(history, query_for_search, llm=active_llm)
        hits, retrieved, retrieval_ms = self._retrieve_with_step_back(
            search_query,
            top_k,
            kb_id=kb_id,
            llm=active_llm,
            allow_step_back=self.settings.enable_step_back and image is None,
        )
        if not hits:
            if wants_pdf and not resolved_strict:
                if can_mcp:
                    _, mcp_attachments, _ = self._run_mcp_step(
                        effective_question, conversation_id, active_llm, history=history
                    )
                raw_md = self._generate_pdf_markdown(
                    effective_question,
                    context=None,
                    history=history,
                    strict_mode=False,
                    llm=active_llm,
                )
                clean_md = strip_citation_markers(raw_md)
                title = extract_document_title(clean_md, fallback=display_question)
                embedded = self._attachments_to_embedded_images(conversation_id, mcp_attachments)
                pdf_bytes = self.pdf_generator.compile_markdown_to_pdf_sync(
                    clean_md, title, embedded_images=embedded
                )
                confirmation, pdf_att = self._finalize_pdf_attachment(
                    pdf_bytes, title, conversation_id
                )
                result = QueryResult(
                    confirmation,
                    True,
                    knowledge_base_id=kb_id,
                    conversation_id=conversation_id,
                    pedagogical_mode=resolved_mode,
                    strict_mode=resolved_strict,
                    attachments=[pdf_att],
                )
                self._save_turn(
                    conversation_id,
                    display_question,
                    result,
                    kb_id,
                    attachments=attachments,
                    assistant_attachments=[pdf_att],
                )
                return result

            if can_mcp and not resolved_strict:
                mcp_text, mcp_attachments, mcp_error_note = self._run_mcp_step(
                    effective_question, conversation_id, active_llm, history=history
                )
                if mcp_text or mcp_error_note:
                    combined_out = mcp_text or mcp_error_note or ""
                    ans = self._generate_mcp_direct(
                        effective_question, combined_out, history, resolved_mode, active_llm
                    )
                    result = QueryResult(
                        ans,
                        True,
                        retrieved=retrieved,
                        reason="mcp_tool",
                        knowledge_base_id=kb_id,
                        conversation_id=conversation_id,
                        pedagogical_mode=resolved_mode,
                        strict_mode=resolved_strict,
                        attachments=mcp_attachments,
                    )
                    self._save_turn(
                        conversation_id,
                        display_question,
                        result,
                        kb_id,
                        assistant_attachments=mcp_attachments,
                    )
                    return result

            if image is not None and not resolved_strict:
                verification_hint, tool_data = self._detect_and_run_tools(search_query)
                t1 = time.perf_counter()
                direct_text = self._generate_visual_direct(
                    question=effective_question,
                    image_data_uri=image.data_uri,
                    history=history,
                    pedagogical_mode=resolved_mode,
                    verification_hint=verification_hint,
                    llm=active_llm,
                )
                result = self._build_visual_direct_result(
                    direct_text,
                    effective_question,
                    retrieved,
                    hits,
                    retrieval_ms,
                    t1,
                    kb_id,
                    conversation_id=conversation_id,
                    pedagogical_mode=resolved_mode,
                    strict_mode=resolved_strict,
                    tool_data=tool_data,
                )
                self._save_turn(
                    conversation_id, display_question, result, kb_id, attachments=attachments
                )
                return result

            msg = (
                f"No se encontró evidencia suficiente en la base '{kb_name}'."
                if self.kb_service is not None
                else MESSAGES["below_threshold"]
            )
            self._log(
                effective_question,
                retrieval_ms,
                0,
                len(retrieved),
                0,
                "below_threshold",
                kb_id=kb_id,
            )
            result = QueryResult(
                None,
                False,
                reason="below_threshold",
                message=msg,
                knowledge_base_id=kb_id,
                conversation_id=conversation_id,
                pedagogical_mode=resolved_mode,
                strict_mode=resolved_strict,
            )
            self._save_turn(
                conversation_id, display_question, result, kb_id, attachments=attachments
            )
            return result

        verification_hint, tool_data = self._detect_and_run_tools(search_query)
        if can_mcp:
            mcp_text, mcp_attachments, mcp_error_note = self._run_mcp_step(
                effective_question, conversation_id, active_llm, history=history
            )
            extra_hint = mcp_text or mcp_error_note
            if mcp_attachments and extra_hint:
                extra_hint += (
                    "\n[El diagrama gráfico ya se adjunta en pantalla vía la herramienta MCP "
                    "(Model Context Protocol); NO interpretes 'MCP' como un componente de "
                    "hardware, NO dibujes diagramas ASCII en texto y respondé de forma breve.]"
                )
            if extra_hint:
                verification_hint = (
                    f"{verification_hint}\n---\n{extra_hint}" if verification_hint else extra_hint
                )
        context = format_context(hits)
        image_data_uri = image.data_uri if image is not None else None
        t1 = time.perf_counter()
        if resolved_mode == "generate":
            exercises = generate_exercises_pipeline(
                effective_question,
                context,
                active_llm,
                vector_score_fn=self._make_exercise_score_fn(kb_id),
                tool_solver_fn=lambda stmt: self._detect_and_run_tools(stmt)[0],
                previous_statements=extract_previous_statements(history),
                concise_mode=concise_mode,
            )
            generation_ms = int((time.perf_counter() - t1) * 1000)
            if not exercises:
                self._log(
                    effective_question,
                    retrieval_ms,
                    generation_ms,
                    len(retrieved),
                    0,
                    "model_refused",
                    kb_id=kb_id,
                )
                result = QueryResult(
                    None,
                    False,
                    retrieved=retrieved,
                    reason="model_refused",
                    message=MESSAGES["model_refused"],
                    knowledge_base_id=kb_id,
                    conversation_id=conversation_id,
                    pedagogical_mode=resolved_mode,
                    strict_mode=resolved_strict,
                )
                self._save_turn(
                    conversation_id, display_question, result, kb_id, attachments=attachments
                )
                return result
            if wants_pdf:
                pdf_title = f"Guía de Ejercicios: {display_question[:60]}".strip()
                raw_md = format_exercises_pdf(exercises, title=pdf_title)
                clean_md = strip_citation_markers(raw_md)
                title = extract_document_title(clean_md, fallback=pdf_title)
                embedded = self._attachments_to_embedded_images(conversation_id, mcp_attachments)
                pdf_bytes = self.pdf_generator.compile_markdown_to_pdf_sync(
                    clean_md, title, embedded_images=embedded
                )
                confirmation, pdf_att = self._finalize_pdf_attachment(
                    pdf_bytes, title, conversation_id
                )
                result = QueryResult(
                    confirmation,
                    True,
                    retrieved=retrieved,
                    knowledge_base_id=kb_id,
                    conversation_id=conversation_id,
                    pedagogical_mode=resolved_mode,
                    strict_mode=resolved_strict,
                    attachments=[pdf_att],
                )
                self._save_turn(
                    conversation_id,
                    display_question,
                    result,
                    kb_id,
                    attachments=attachments,
                    assistant_attachments=[pdf_att],
                )
                return result
            chat_md = format_exercises_chat(exercises)
            valid_ids = set(range(1, len(hits) + 1))
            cited_ids = [n for n in extract_citations(chat_md) if n in valid_ids]
            sources = [_to_hit(i, hits[i - 1][0], hits[i - 1][1]) for i in cited_ids]
            self._log(
                effective_question,
                retrieval_ms,
                generation_ms,
                len(retrieved),
                len(sources),
                "ok",
                kb_id=kb_id,
            )
            result = QueryResult(
                chat_md,
                True,
                sources=sources,
                retrieved=retrieved,
                knowledge_base_id=kb_id,
                conversation_id=conversation_id,
                pedagogical_mode=resolved_mode,
                strict_mode=resolved_strict,
            )
            self._save_turn(
                conversation_id, display_question, result, kb_id, attachments=attachments
            )
            return result
        if wants_pdf:
            raw_md = self._generate_pdf_markdown(
                effective_question,
                context=context,
                history=history,
                strict_mode=resolved_strict,
                llm=active_llm,
            )
            if resolved_strict:
                fail_reason = self._validate_strict_pdf_citations(raw_md, hits)
                if fail_reason == "no_citations":
                    raw_md = self._generate_pdf_markdown(
                        effective_question + CITATION_REMINDER,
                        context=context,
                        history=history,
                        strict_mode=True,
                        llm=active_llm,
                    )
                    fail_reason = self._validate_strict_pdf_citations(raw_md, hits)
                if fail_reason is not None:
                    abstention = QueryResult(
                        None,
                        False,
                        retrieved=retrieved,
                        reason=fail_reason,
                        message=MESSAGES[fail_reason],
                        knowledge_base_id=kb_id,
                        conversation_id=conversation_id,
                        pedagogical_mode=resolved_mode,
                        strict_mode=resolved_strict,
                    )
                    self._save_turn(
                        conversation_id,
                        display_question,
                        abstention,
                        kb_id,
                        attachments=attachments,
                    )
                    return abstention
            clean_md = strip_citation_markers(raw_md)
            title = extract_document_title(clean_md, fallback=display_question)
            embedded = self._attachments_to_embedded_images(conversation_id, mcp_attachments)
            pdf_bytes = self.pdf_generator.compile_markdown_to_pdf_sync(
                clean_md, title, embedded_images=embedded
            )
            confirmation, pdf_att = self._finalize_pdf_attachment(
                pdf_bytes, title, conversation_id
            )
            result = QueryResult(
                confirmation,
                True,
                knowledge_base_id=kb_id,
                conversation_id=conversation_id,
                pedagogical_mode=resolved_mode,
                strict_mode=resolved_strict,
                attachments=[pdf_att],
            )
            self._save_turn(
                conversation_id,
                display_question,
                result,
                kb_id,
                attachments=attachments,
                assistant_attachments=[pdf_att],
            )
            return result

        text = self._generate(
            context,
            effective_question,
            history=history,
            pedagogical_mode=resolved_mode,
            strict_mode=resolved_strict,
            verification_hint=verification_hint,
            llm=active_llm,
            image_data_uri=image_data_uri,
            concise_mode=concise_mode,
        )
        result = self._finalize_generation(
            text,
            context,
            effective_question,
            retrieved,
            hits,
            retrieval_ms,
            t1,
            kb_id,
            history=history,
            conversation_id=conversation_id,
            pedagogical_mode=resolved_mode,
            strict_mode=resolved_strict,
            verification_hint=verification_hint,
            tool_data=tool_data,
            llm=active_llm,
            image_data_uri=image_data_uri,
        )
        result.attachments = mcp_attachments
        self._save_turn(
            conversation_id,
            display_question,
            result,
            kb_id,
            attachments=attachments,
            assistant_attachments=mcp_attachments,
        )
        return result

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
        """Evento final del stream. Mismo contrato para éxito y para toda abstención."""
        sources = sources or []
        resolved_grounded = (reason is None) if grounded is None else grounded
        default_msg = MESSAGES.get(reason) if reason else None
        resolved_msg = message if message is not None else default_msg
        data: dict[str, Any] = {
            "grounded": resolved_grounded,
            "reason": reason,
            "message": resolved_msg,
            "answer": answer,
            "sources": [s.__dict__ for s in sources],
            "cited_ids": cited or [],
        }
        if attachments:
            data["attachments"] = attachments
        if pedagogical_mode and pedagogical_mode != "auto":
            data["pedagogical_mode"] = pedagogical_mode
            data["strict_mode"] = strict_mode
        elif strict_mode:
            data["strict_mode"] = strict_mode
        if verification_data:
            data["verification_data"] = verification_data
        if conversation_id is not None:
            data["conversation_id"] = conversation_id
        return {
            "event": "end",
            "data": data,
        }

    async def _stream_mcp_direct(
        self,
        *,
        effective_question: str,
        display_question: str,
        mcp_output: str,
        mcp_attachments: list[dict],
        history: list[tuple[str, str]],
        retrieved: list[SourceHit],
        kb_id: str,
        conversation_id: str | None,
        pedagogical_mode: str,
        strict_mode: bool,
        active_llm: BaseChatModel,
    ) -> AsyncIterator[dict]:
        msgs = build_mcp_direct_messages(
            question=effective_question,
            mcp_output=mcp_output,
            history=history,
            mode=pedagogical_mode,
        )
        full_text: list[str] = []
        t1 = time.perf_counter()
        try:
            async for chunk in active_llm.astream(msgs):
                content = chunk.content if hasattr(chunk, "content") else str(chunk)
                if content:
                    full_text.append(content)
                    yield {"event": "token", "data": {"token": content}}
        except _LLM_CONNECTION_ERRORS as exc:
            logger.warning(json.dumps({"event": "llm_error", "error": type(exc).__name__}))
            yield {
                "event": "error",
                "data": {"error": "llm_unavailable", "detail": _LLM_UNAVAILABLE_MSG},
            }
            return

        accumulated = "".join(full_text).strip()
        self._log(
            effective_question,
            0,
            int((time.perf_counter() - t1) * 1000),
            len(retrieved),
            0,
            "mcp_tool",
            0,
            kb_id=kb_id,
        )
        result = QueryResult(
            accumulated,
            True,
            retrieved=retrieved,
            reason="mcp_tool",
            knowledge_base_id=kb_id,
            conversation_id=conversation_id,
            pedagogical_mode=pedagogical_mode,
            strict_mode=strict_mode,
            attachments=mcp_attachments,
        )
        self._save_turn(
            conversation_id,
            display_question,
            result,
            kb_id,
            assistant_attachments=mcp_attachments,
        )
        yield self._end_event(
            result.reason,
            answer=result.answer,
            sources=[],
            cited=[],
            conversation_id=conversation_id,
            pedagogical_mode=pedagogical_mode,
            strict_mode=strict_mode,
            grounded=True,
            attachments=mcp_attachments,
        )

    async def _stream_visual_direct(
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
                content = self._coerce_text_content(
                    chunk.content if hasattr(chunk, "content") else chunk
                )
                if content:
                    full_text.append(content)
                    yield {"event": "token", "data": {"token": content}}
            accumulated = "".join(full_text).strip()
            if not accumulated:
                fallback_msg = await active_llm.ainvoke(msgs)
                accumulated = self._coerce_text_content(fallback_msg.content).strip()
                if accumulated:
                    yield {"event": "token", "data": {"token": accumulated}}
        except _LLM_CONNECTION_ERRORS as exc:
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
                "data": {"error": "llm_unavailable", "detail": _LLM_UNAVAILABLE_MSG},
            }
            return

        result = self._build_visual_direct_result(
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
        yield self._end_event(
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
        """Transmite la respuesta token a token como eventos Server-Sent Events (SSE).

        Contrato: `retrieved` (opcional) -> `token`* -> `end` (siempre, con grounded/reason/
        message/answer/sources/cited_ids/conversation_id). `error` queda reservado a fallos
        reales (LLM caído).
        """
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

        if _prevalidated is not None:
            history, kb_id, kb_name, is_empty_kb = _prevalidated
        else:
            resolved_kb, history = self._validate_and_resolve_conv_kb(
                conversation_id, knowledge_base_id
            )
            kb_id, kb_name, is_empty_kb = self._resolve_kb(resolved_kb)
        can_mcp = image is None and self._should_try_mcp(
            effective_question, resolved_mode, resolved_strict, is_empty_kb
        )

        if is_empty_kb and (
            resolved_mode == "generate"
            or (
                (image is None or resolved_strict)
                and not can_mcp
                and not (wants_pdf and not resolved_strict)
            )
        ):
            msg = f"La base '{kb_name}' no contiene documentos cargados."
            self._log(effective_question, 0, 0, 0, 0, "empty_knowledge_base", kb_id=kb_id)
            empty_res = QueryResult(
                None,
                False,
                reason="empty_knowledge_base",
                message=msg,
                knowledge_base_id=kb_id,
                conversation_id=conversation_id,
                pedagogical_mode=resolved_mode,
                strict_mode=resolved_strict,
            )
            attachments = self._prepare_attachments(conversation_id, image, "")
            self._save_turn(
                conversation_id, display_question, empty_res, kb_id, attachments=attachments
            )
            yield self._end_event(
                "empty_knowledge_base",
                message=msg,
                conversation_id=conversation_id,
                pedagogical_mode=resolved_mode,
                strict_mode=resolved_strict,
            )
            return

        mcp_attachments: list[dict] = []
        mcp_task: asyncio.Task[tuple[str | None, list[dict], str | None]] | None = None
        try:
            try:
                active_llm = self._bind_session_headers(
                    self._resolve_llm(llm_profile), conversation_id
                )
                if is_empty_kb and wants_pdf and not resolved_strict:
                    try:
                        if can_mcp:
                            yield {
                                "event": "status",
                                "data": {"message": "Generando circuito con MCP..."},
                            }
                            _, mcp_attachments, _ = await self._arun_mcp_step(
                                effective_question, conversation_id, active_llm, history=history
                            )
                        yield {"event": "status", "data": {"message": "Redactando documento..."}}
                        raw_md = await self._agenerate_pdf_markdown(
                            effective_question,
                            context=None,
                            history=history,
                            strict_mode=False,
                            llm=active_llm,
                        )
                        yield {"event": "status", "data": {"message": "Compilando PDF..."}}
                        clean_md = strip_citation_markers(raw_md)
                        title = extract_document_title(clean_md, fallback=display_question)
                        embedded = self._attachments_to_embedded_images(
                            conversation_id, mcp_attachments
                        )
                        pdf_bytes = await self.pdf_generator.compile_markdown_to_pdf(
                            clean_md, title, embedded_images=embedded
                        )
                    except (PDFGenerationError, LLMUnavailableError) as exc:
                        err_code = (
                            "pdf_generation_failed"
                            if isinstance(exc, PDFGenerationError)
                            else "llm_unavailable"
                        )
                        yield {"event": "error", "data": {"error": err_code, "detail": str(exc)}}
                        return
                    confirmation, pdf_att = self._finalize_pdf_attachment(
                        pdf_bytes, title, conversation_id
                    )
                    pdf_res = QueryResult(
                        confirmation,
                        True,
                        knowledge_base_id=kb_id,
                        conversation_id=conversation_id,
                        pedagogical_mode=resolved_mode,
                        strict_mode=resolved_strict,
                        attachments=[pdf_att],
                    )
                    self._save_turn(
                        conversation_id,
                        display_question,
                        pdf_res,
                        kb_id,
                        assistant_attachments=[pdf_att],
                    )
                    yield self._end_event(
                        None,
                        answer=confirmation,
                        conversation_id=conversation_id,
                        pedagogical_mode=resolved_mode,
                        strict_mode=resolved_strict,
                        grounded=True,
                        attachments=[pdf_att],
                    )
                    return

                if can_mcp and is_empty_kb:
                    yield {"event": "status", "data": {"message": "Generando circuito con MCP..."}}
                    mcp_text, mcp_attachments, mcp_error_note = await self._arun_mcp_step(
                        effective_question, conversation_id, active_llm, history=history
                    )
                    if mcp_text or mcp_error_note:
                        async for item in self._stream_mcp_direct(
                            effective_question=effective_question,
                            display_question=display_question,
                            mcp_output=mcp_text or mcp_error_note or "",
                            mcp_attachments=mcp_attachments,
                            history=history,
                            retrieved=[],
                            kb_id=kb_id,
                            conversation_id=conversation_id,
                            pedagogical_mode=resolved_mode,
                            strict_mode=resolved_strict,
                            active_llm=active_llm,
                        ):
                            yield item
                        return
                    msg = f"La base '{kb_name}' no contiene documentos cargados."
                    self._log(effective_question, 0, 0, 0, 0, "empty_knowledge_base", kb_id=kb_id)
                    empty_res = QueryResult(
                        None,
                        False,
                        reason="empty_knowledge_base",
                        message=msg,
                        knowledge_base_id=kb_id,
                        conversation_id=conversation_id,
                        pedagogical_mode=resolved_mode,
                        strict_mode=resolved_strict,
                    )
                    self._save_turn(conversation_id, display_question, empty_res, kb_id)
                    yield self._end_event(
                        "empty_knowledge_base",
                        message=msg,
                        conversation_id=conversation_id,
                        pedagogical_mode=resolved_mode,
                        strict_mode=resolved_strict,
                    )
                    return

                image_description = ""
                if image is not None:
                    yield {"event": "status", "data": {"message": "Analizando imagen..."}}
                    image_description = await self._aextract_image_description(
                        image, effective_question, llm=active_llm
                    )
                attachments = self._prepare_attachments(conversation_id, image, image_description)
                query_for_search = (
                    f"{effective_question}\n{image_description}".strip()
                    if image is not None
                    else effective_question
                )
                if is_empty_kb and image is not None:
                    yield {
                        "event": "status",
                        "data": {"message": "Generando explicación visual..."},
                    }
                    verification_hint, tool_data = self._detect_and_run_tools(query_for_search)
                    async for item in self._stream_visual_direct(
                        effective_question=effective_question,
                        display_question=display_question,
                        image=image,
                        history=history,
                        retrieved=[],
                        hits=[],
                        retrieval_ms=0,
                        kb_id=kb_id,
                        conversation_id=conversation_id,
                        pedagogical_mode=resolved_mode,
                        strict_mode=resolved_strict,
                        verification_hint=verification_hint,
                        tool_data=tool_data,
                        active_llm=active_llm,
                        attachments=attachments,
                    ):
                        yield item
                    return

                if image is not None:
                    yield {"event": "status", "data": {"message": "Buscando en apuntes..."}}

                # Ejecutamos el paso MCP en paralelo con condensación + retrieval para bajar TTFT
                if can_mcp and not resolved_strict:
                    mcp_task = asyncio.create_task(
                        self._arun_mcp_step(
                            effective_question, conversation_id, active_llm, history=history
                        )
                    )

                search_query = await self._acondense_question(
                    history, query_for_search, llm=active_llm
                )
            except LLMUnavailableError as exc:
                self._log(effective_question, 0, 0, 0, 0, "llm_unavailable", kb_id=kb_id)
                yield {"event": "error", "data": {"error": "llm_unavailable", "detail": str(exc)}}
                return

            hits, retrieved, retrieval_ms = await self._aretrieve_with_step_back(
                search_query,
                top_k,
                kb_id=kb_id,
                llm=active_llm,
                allow_step_back=self.settings.enable_step_back and image is None,
            )
            if not hits:
                if wants_pdf and not resolved_strict:
                    try:
                        if can_mcp:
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
                                _, mcp_attachments, _ = await self._arun_mcp_step(
                                    effective_question,
                                    conversation_id,
                                    active_llm,
                                    history=history,
                                )
                        yield {"event": "status", "data": {"message": "Redactando documento..."}}
                        raw_md = await self._agenerate_pdf_markdown(
                            effective_question,
                            context=None,
                            history=history,
                            strict_mode=False,
                            llm=active_llm,
                        )
                        yield {"event": "status", "data": {"message": "Compilando PDF..."}}
                        clean_md = strip_citation_markers(raw_md)
                        title = extract_document_title(clean_md, fallback=display_question)
                        embedded = self._attachments_to_embedded_images(
                            conversation_id, mcp_attachments
                        )
                        pdf_bytes = await self.pdf_generator.compile_markdown_to_pdf(
                            clean_md, title, embedded_images=embedded
                        )
                    except (PDFGenerationError, LLMUnavailableError) as exc:
                        err_code = (
                            "pdf_generation_failed"
                            if isinstance(exc, PDFGenerationError)
                            else "llm_unavailable"
                        )
                        yield {"event": "error", "data": {"error": err_code, "detail": str(exc)}}
                        return
                    confirmation, pdf_att = self._finalize_pdf_attachment(
                        pdf_bytes, title, conversation_id
                    )
                    pdf_res = QueryResult(
                        confirmation,
                        True,
                        knowledge_base_id=kb_id,
                        conversation_id=conversation_id,
                        pedagogical_mode=resolved_mode,
                        strict_mode=resolved_strict,
                        attachments=[pdf_att],
                    )
                    self._save_turn(
                        conversation_id,
                        display_question,
                        pdf_res,
                        kb_id,
                        attachments=attachments,
                        assistant_attachments=[pdf_att],
                    )
                    yield self._end_event(
                        None,
                        answer=confirmation,
                        conversation_id=conversation_id,
                        pedagogical_mode=resolved_mode,
                        strict_mode=resolved_strict,
                        grounded=True,
                        attachments=[pdf_att],
                    )
                    return

                if can_mcp and not resolved_strict:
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
                            mcp_text, mcp_attachments, mcp_error_note = await self._arun_mcp_step(
                                effective_question, conversation_id, active_llm, history=history
                            )
                    except LLMUnavailableError as exc:
                        self._log(
                            effective_question,
                            retrieval_ms,
                            0,
                            len(retrieved),
                            0,
                            "llm_unavailable",
                            kb_id=kb_id,
                        )
                        yield {
                            "event": "error",
                            "data": {"error": "llm_unavailable", "detail": str(exc)},
                        }
                        return
                    if mcp_text or mcp_error_note:
                        async for item in self._stream_mcp_direct(
                            effective_question=effective_question,
                            display_question=display_question,
                            mcp_output=mcp_text or mcp_error_note or "",
                            mcp_attachments=mcp_attachments,
                            history=history,
                            retrieved=retrieved,
                            kb_id=kb_id,
                            conversation_id=conversation_id,
                            pedagogical_mode=resolved_mode,
                            strict_mode=resolved_strict,
                            active_llm=active_llm,
                        ):
                            yield item
                        return

                if image is not None and not resolved_strict:
                    verification_hint, tool_data = self._detect_and_run_tools(search_query)
                    async for item in self._stream_visual_direct(
                        effective_question=effective_question,
                        display_question=display_question,
                        image=image,
                        history=history,
                        retrieved=retrieved,
                        hits=hits,
                        retrieval_ms=retrieval_ms,
                        kb_id=kb_id,
                        conversation_id=conversation_id,
                        pedagogical_mode=resolved_mode,
                        strict_mode=resolved_strict,
                        verification_hint=verification_hint,
                        tool_data=tool_data,
                        active_llm=active_llm,
                        attachments=attachments,
                    ):
                        yield item
                    return

                msg = (
                    f"No se encontró evidencia suficiente en la base '{kb_name}'."
                    if self.kb_service is not None
                    else MESSAGES["below_threshold"]
                )
                self._log(
                    effective_question,
                    retrieval_ms,
                    0,
                    len(retrieved),
                    0,
                    "below_threshold",
                    kb_id=kb_id,
                )
                below_res = QueryResult(
                    None,
                    False,
                    reason="below_threshold",
                    message=msg,
                    knowledge_base_id=kb_id,
                    conversation_id=conversation_id,
                    pedagogical_mode=resolved_mode,
                    strict_mode=resolved_strict,
                )
                self._save_turn(
                    conversation_id, display_question, below_res, kb_id, attachments=attachments
                )
                yield self._end_event(
                    "below_threshold",
                    message=msg,
                    conversation_id=conversation_id,
                    pedagogical_mode=resolved_mode,
                    strict_mode=resolved_strict,
                )
                return

            # Notificar fuentes recuperadas inicialmente
            yield {
                "event": "retrieved",
                "data": {
                    "retrieved": [h.__dict__ for h in retrieved],
                    "retrieval_ms": retrieval_ms,
                },
            }

            verification_hint, tool_data = self._detect_and_run_tools(search_query)
            if can_mcp:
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
                        mcp_text, mcp_attachments, mcp_error_note = await self._arun_mcp_step(
                            effective_question, conversation_id, active_llm, history=history
                        )
                except LLMUnavailableError as exc:
                    self._log(
                        effective_question,
                        retrieval_ms,
                        0,
                        len(retrieved),
                        len(hits),
                        "llm_unavailable",
                        kb_id=kb_id,
                    )
                    yield {
                        "event": "error",
                        "data": {"error": "llm_unavailable", "detail": str(exc)},
                    }
                    return
                extra_hint = mcp_text or mcp_error_note
                if mcp_attachments and extra_hint:
                    extra_hint += (
                        "\n[El diagrama gráfico ya se adjunta en pantalla vía la herramienta MCP "
                        "(Model Context Protocol); NO interpretes 'MCP' como un componente de "
                        "hardware, NO dibujes diagramas ASCII en texto y respondé de forma breve.]"
                    )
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
        if resolved_mode == "generate":
            try:
                yield {
                    "event": "status",
                    "data": {"message": "Generando ejercicios nuevos y verificando soluciones..."},
                }
                exercises = await agenerate_exercises_pipeline(
                    effective_question,
                    context,
                    active_llm,
                    vector_score_fn=self._make_exercise_score_fn(kb_id),
                    tool_solver_fn=lambda stmt: self._detect_and_run_tools(stmt)[0],
                    previous_statements=extract_previous_statements(history),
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
                    knowledge_base_id=kb_id,
                    conversation_id=conversation_id,
                    pedagogical_mode=resolved_mode,
                    strict_mode=resolved_strict,
                )
                self._save_turn(
                    conversation_id, display_question, empty_gen, kb_id, attachments=attachments
                )
                yield self._end_event(
                    "model_refused",
                    message=MESSAGES["model_refused"],
                    conversation_id=conversation_id,
                    pedagogical_mode=resolved_mode,
                    strict_mode=resolved_strict,
                )
                return
            if wants_pdf:
                try:
                    yield {"event": "status", "data": {"message": "Compilando guía en PDF..."}}
                    pdf_title = f"Guía de Ejercicios: {display_question[:60]}".strip()
                    raw_md = format_exercises_pdf(exercises, title=pdf_title)
                    clean_md = strip_citation_markers(raw_md)
                    title = extract_document_title(clean_md, fallback=pdf_title)
                    embedded = self._attachments_to_embedded_images(
                        conversation_id, mcp_attachments
                    )
                    pdf_bytes = await self.pdf_generator.compile_markdown_to_pdf(
                        clean_md, title, embedded_images=embedded
                    )
                except PDFGenerationError as exc:
                    yield {
                        "event": "error",
                        "data": {"error": "pdf_generation_failed", "detail": str(exc)},
                    }
                    return
                confirmation, pdf_att = self._finalize_pdf_attachment(
                    pdf_bytes, title, conversation_id
                )
                pdf_res = QueryResult(
                    confirmation,
                    True,
                    retrieved=retrieved,
                    knowledge_base_id=kb_id,
                    conversation_id=conversation_id,
                    pedagogical_mode=resolved_mode,
                    strict_mode=resolved_strict,
                    attachments=[pdf_att],
                )
                self._save_turn(
                    conversation_id,
                    display_question,
                    pdf_res,
                    kb_id,
                    attachments=attachments,
                    assistant_attachments=[pdf_att],
                )
                yield self._end_event(
                    None,
                    answer=confirmation,
                    conversation_id=conversation_id,
                    pedagogical_mode=resolved_mode,
                    strict_mode=resolved_strict,
                    grounded=True,
                    attachments=[pdf_att],
                )
                return
            chat_md = format_exercises_chat(exercises)
            valid_ids = set(range(1, len(hits) + 1))
            cited_ids = [n for n in extract_citations(chat_md) if n in valid_ids]
            sources = [_to_hit(i, hits[i - 1][0], hits[i - 1][1]) for i in cited_ids]
            gen_res = QueryResult(
                chat_md,
                True,
                sources=sources,
                retrieved=retrieved,
                knowledge_base_id=kb_id,
                conversation_id=conversation_id,
                pedagogical_mode=resolved_mode,
                strict_mode=resolved_strict,
            )
            self._save_turn(
                conversation_id, display_question, gen_res, kb_id, attachments=attachments
            )
            yield {"event": "token", "data": {"delta": chat_md}}
            yield self._end_event(
                None,
                answer=chat_md,
                sources=sources,
                conversation_id=conversation_id,
                pedagogical_mode=resolved_mode,
                strict_mode=resolved_strict,
                grounded=True,
            )
            return
        if wants_pdf:
            try:
                yield {"event": "status", "data": {"message": "Redactando documento..."}}
                raw_md = await self._agenerate_pdf_markdown(
                    effective_question,
                    context=context,
                    history=history,
                    strict_mode=resolved_strict,
                    llm=active_llm,
                )
                if resolved_strict:
                    fail_reason = self._validate_strict_pdf_citations(raw_md, hits)
                    if fail_reason == "no_citations":
                        raw_md = await self._agenerate_pdf_markdown(
                            effective_question + CITATION_REMINDER,
                            context=context,
                            history=history,
                            strict_mode=True,
                            llm=active_llm,
                        )
                        fail_reason = self._validate_strict_pdf_citations(raw_md, hits)
                    if fail_reason is not None:
                        abstention = QueryResult(
                            None,
                            False,
                            retrieved=retrieved,
                            reason=fail_reason,
                            message=MESSAGES[fail_reason],
                            knowledge_base_id=kb_id,
                            conversation_id=conversation_id,
                            pedagogical_mode=resolved_mode,
                            strict_mode=resolved_strict,
                        )
                        self._save_turn(
                            conversation_id,
                            display_question,
                            abstention,
                            kb_id,
                            attachments=attachments,
                        )
                        yield self._end_event(
                            fail_reason,
                            message=MESSAGES[fail_reason],
                            conversation_id=conversation_id,
                            pedagogical_mode=resolved_mode,
                            strict_mode=resolved_strict,
                        )
                        return
                yield {"event": "status", "data": {"message": "Compilando PDF..."}}
                clean_md = strip_citation_markers(raw_md)
                title = extract_document_title(clean_md, fallback=display_question)
                embedded = self._attachments_to_embedded_images(conversation_id, mcp_attachments)
                pdf_bytes = await self.pdf_generator.compile_markdown_to_pdf(
                    clean_md, title, embedded_images=embedded
                )
            except (PDFGenerationError, LLMUnavailableError) as exc:
                err_code = (
                    "pdf_generation_failed"
                    if isinstance(exc, PDFGenerationError)
                    else "llm_unavailable"
                )
                yield {"event": "error", "data": {"error": err_code, "detail": str(exc)}}
                return
            confirmation, pdf_att = self._finalize_pdf_attachment(
                pdf_bytes, title, conversation_id
            )
            pdf_res = QueryResult(
                confirmation,
                True,
                knowledge_base_id=kb_id,
                conversation_id=conversation_id,
                pedagogical_mode=resolved_mode,
                strict_mode=resolved_strict,
                attachments=[pdf_att],
            )
            self._save_turn(
                conversation_id,
                display_question,
                pdf_res,
                kb_id,
                attachments=attachments,
                assistant_attachments=[pdf_att],
            )
            yield self._end_event(
                None,
                answer=confirmation,
                conversation_id=conversation_id,
                pedagogical_mode=resolved_mode,
                strict_mode=resolved_strict,
                grounded=True,
                attachments=[pdf_att],
            )
            return

        if self.settings.enable_professor:
            prompt_template = build_professor_prompt(
                mode=resolved_mode,
                strict_mode=resolved_strict,
                verification_hint=verification_hint,
                has_history=bool(history),
                concise_mode=concise_mode,
            )
        elif history:
            prompt_template = CONVERSATIONAL_PROMPT
        else:
            prompt_template = PROMPT

        stream_llm = (
            self._with_max_tokens(active_llm, self.settings.concise_max_output_tokens)
            if concise_mode
            else active_llm
        )
        chain_input: dict[str, Any] = {"context": context, "question": effective_question}
        if history:
            chain_input["history"] = format_history(history)

        image_data_uri = image.data_uri if image is not None else None
        full_text = []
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
        except _LLM_CONNECTION_ERRORS as exc:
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
                "data": {"error": "llm_unavailable", "detail": _LLM_UNAVAILABLE_MSG},
            }
            return

        accumulated = "".join(full_text).strip()
        try:
            result = await self._afinalize_generation(
                accumulated,
                context,
                effective_question,
                retrieved,
                hits,
                retrieval_ms,
                t1,
                kb_id,
                history=history,
                conversation_id=conversation_id,
                pedagogical_mode=resolved_mode,
                strict_mode=resolved_strict,
                verification_hint=verification_hint,
                tool_data=tool_data,
                llm=active_llm,
                image_data_uri=image_data_uri,
            )
        except LLMUnavailableError as exc:
            self._log(
                effective_question,
                retrieval_ms,
                int((time.perf_counter() - t1) * 1000),
                len(retrieved),
                len(hits),
                "llm_unavailable",
                kb_id=kb_id,
            )
            yield {"event": "error", "data": {"error": "llm_unavailable", "detail": str(exc)}}
            return

        self._save_turn(
            conversation_id,
            display_question,
            result,
            kb_id,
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
            pedagogical_mode=resolved_mode,
            strict_mode=resolved_strict,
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
        """Genera la respuesta alternativa (opción 2/2) combinando conocimiento del LLM y contexto parcial."""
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

        resolved_kb, history = self._validate_and_resolve_conv_kb(
            conversation_id, knowledge_base_id
        )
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

        active_llm = self._bind_session_headers(self._resolve_llm(llm_profile), conversation_id)
        msgs = build_llm_fallback_messages(
            question=effective_question,
            partial_context=partial_context,
            history=history,
            mode=resolved_mode,
            concise_mode=concise_mode,
            image_data_uri=image.data_uri if image is not None else None,
        )
        try:
            msg = active_llm.invoke(msgs)
        except _LLM_CONNECTION_ERRORS as exc:
            logger.warning(json.dumps({"event": "llm_error", "error": type(exc).__name__}))
            raise LLMUnavailableError(_LLM_UNAVAILABLE_MSG) from exc

        text = self._coerce_text_content(msg.content).strip()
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

        if conversation_id and not self.settings.read_only_mode:
            try:
                self.conversation_service.set_latest_alternative_answer(conversation_id, text)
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
