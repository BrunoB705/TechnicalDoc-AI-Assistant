import base64
import json
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Callable
from typing import Any

from langchain_core.language_models import BaseChatModel

from app.config import Settings
from app.conversations.images import save_chat_image, validate_and_decode_image
from app.rag.llm_utils import ainvoke_llm_text, invoke_llm_text, with_max_tokens
from app.rag.prompts import build_mcp_direct_messages, build_mcp_router_messages
from app.rag.types import (
    LLM_CONNECTION_ERRORS,
    LLM_UNAVAILABLE_MSG,
    QueryResult,
    SourceHit,
    build_end_event,
)

logger = logging.getLogger("rag")

MCP_TRIGGER_RE = re.compile(
    r"(circuito|compuerta|puerta\s+l[oó]gica|multiplexor|\bmux\b|\bdemux\b|\bmcp\b|"
    r"tabla\s+de\s+verdad|esquema\s+l[oó]gico|diagrama|\b(?:and|or|xor|nand|nor|xnor)\b)",
    re.IGNORECASE,
)

MCP_DIAGRAM_ATTACHED_NOTE = (
    "\n[El diagrama gráfico ya se adjunta en pantalla vía la herramienta MCP "
    "(Model Context Protocol); NO interpretes 'MCP' como un componente de "
    "hardware, NO dibujes diagramas ASCII en texto y respondé de forma breve.]"
)


class MCPFlow:
    """Ruteo, ejecución y streaming de herramientas MCP (circuitos lógicos, diagramas)."""

    def __init__(
        self,
        get_mcp_manager: Callable[[], Any | None],
        get_settings: Callable[[], Settings],
        save_turn_fn: Callable[..., None],
        log_fn: Callable[..., None],
    ) -> None:
        self._get_mcp = get_mcp_manager
        self._get_settings = get_settings
        self._save_turn = save_turn_fn
        self._log = log_fn

    def should_try_mcp(
        self,
        question: str,
        pedagogical_mode: str,
        strict_mode: bool,
        is_empty_kb: bool,
    ) -> bool:
        mcp_manager = self._get_mcp()
        if mcp_manager is None:
            return False
        if pedagogical_mode == "hint":
            return False
        if strict_mode and is_empty_kb:
            return False
        tools = mcp_manager.list_tools()
        if not tools:
            return False
        return bool(MCP_TRIGGER_RE.search(question or ""))

    @staticmethod
    def parse_mcp_call(raw_text: str) -> tuple[str | None, dict[str, Any]] | None:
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

    def save_mcp_images(
        self,
        conversation_id: str | None,
        images: list[tuple[bytes, str]],
        description: str,
    ) -> list[dict]:
        settings = self._get_settings()
        saved: list[dict] = []
        short_desc = description[:500]
        for raw_bytes, mime in images:
            clean_mime = mime or "image/png"
            b64 = base64.b64encode(raw_bytes).decode("ascii")
            if conversation_id and not settings.read_only_mode:
                validated = validate_and_decode_image(
                    b64, clean_mime, filename="circuito.png", max_mb=settings.max_chat_image_mb
                )
                image_id, _ = save_chat_image(settings.chat_images_dir, conversation_id, validated)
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

    def run_mcp_step(
        self,
        question: str,
        conversation_id: str | None,
        llm: BaseChatModel,
        history: list[tuple[str, str]] | None = None,
    ) -> tuple[str | None, list[dict], str | None]:
        mcp_manager = self._get_mcp()
        assert mcp_manager is not None
        tools = mcp_manager.list_tools()
        valid_names = {t.name for t in tools}
        router_llm = with_max_tokens(llm, 384)

        def _plan(err_msg: str | None = None) -> tuple[str | None, dict[str, Any]] | None:
            msgs = build_mcp_router_messages(
                question, tools, error_feedback=err_msg, history=history
            )
            raw = invoke_llm_text(router_llm, msgs, coerce=False)
            return self.parse_mcp_call(raw)

        parsed = _plan()
        if not parsed or not parsed[0] or parsed[0] not in valid_names:
            return None, [], None

        res = mcp_manager.call_tool_sync(parsed[0], parsed[1])
        if res.is_error:
            retry_parsed = _plan(err_msg=res.text)
            if retry_parsed and retry_parsed[0] and retry_parsed[0] in valid_names:
                res = mcp_manager.call_tool_sync(retry_parsed[0], retry_parsed[1])
        if res.is_error:
            return None, [], "No se pudo generar el diagrama del circuito vía MCP."

        attachments = self.save_mcp_images(conversation_id, res.images, res.text)
        return res.text, attachments, None

    async def arun_mcp_step(
        self,
        question: str,
        conversation_id: str | None,
        llm: BaseChatModel,
        history: list[tuple[str, str]] | None = None,
    ) -> tuple[str | None, list[dict], str | None]:
        mcp_manager = self._get_mcp()
        assert mcp_manager is not None
        tools = mcp_manager.list_tools()
        valid_names = {t.name for t in tools}
        router_llm = with_max_tokens(llm, 384)

        async def _plan(err_msg: str | None = None) -> tuple[str | None, dict[str, Any]] | None:
            msgs = build_mcp_router_messages(
                question, tools, error_feedback=err_msg, history=history
            )
            raw = await ainvoke_llm_text(router_llm, msgs, coerce=False)
            return self.parse_mcp_call(raw)

        parsed = await _plan()
        if not parsed or not parsed[0] or parsed[0] not in valid_names:
            return None, [], None

        res = await mcp_manager.call_tool(parsed[0], parsed[1])
        if res.is_error:
            retry_parsed = await _plan(err_msg=res.text)
            if retry_parsed and retry_parsed[0] and retry_parsed[0] in valid_names:
                res = await mcp_manager.call_tool(retry_parsed[0], retry_parsed[1])
        if res.is_error:
            return None, [], "No se pudo generar el diagrama del circuito vía MCP."

        attachments = self.save_mcp_images(conversation_id, res.images, res.text)
        return res.text, attachments, None

    def generate_mcp_direct(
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
        return invoke_llm_text(llm, msgs, coerce=False)

    async def stream_mcp_direct(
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
        except LLM_CONNECTION_ERRORS as exc:
            logger.warning(json.dumps({"event": "llm_error", "error": type(exc).__name__}))
            yield {
                "event": "error",
                "data": {"error": "llm_unavailable", "detail": LLM_UNAVAILABLE_MSG},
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
        yield build_end_event(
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
