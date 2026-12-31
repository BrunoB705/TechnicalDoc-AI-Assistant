import json
import logging
import unicodedata
from typing import Any

from langchain_core.language_models import BaseChatModel

from app.conversations.service import ConversationService
from app.exceptions import LLMUnavailableError
from app.rag.types import LLM_CONNECTION_ERRORS, LLM_UNAVAILABLE_MSG

logger = logging.getLogger("rag")


def coerce_text_content(content: Any) -> str:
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


def bind_session_headers(
    llm: BaseChatModel,
    conversation_id: str | None,
    conversation_service: ConversationService | None = None,
) -> BaseChatModel:
    """Adjunta headers de sesión AgentScope para agrupar llamadas por conversación."""
    if not conversation_id or getattr(llm, "_llm_type", None) != "openai-chat":
        return llm
    headers: dict[str, str] = {"X-AgentScope-Session": f"techdoc-{conversation_id}"}
    if conversation_service is not None:
        try:
            conv = conversation_service.get_conversation(conversation_id)
            raw_title = " ".join((conv.title or "").split())[:120]
            title = (
                unicodedata.normalize("NFKD", raw_title).encode("ascii", "ignore").decode("ascii")
            )
            if title:
                headers["X-AgentScope-Title"] = title
        except Exception:
            pass
    return llm.bind(extra_headers=headers)  # type: ignore[return-value]


def with_max_tokens(llm: BaseChatModel, max_tokens: int) -> BaseChatModel:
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


def invoke_llm_text(llm: BaseChatModel, messages: Any, *, coerce: bool = False) -> str:
    try:
        msg = llm.invoke(messages)
    except LLM_CONNECTION_ERRORS as exc:
        logger.warning(json.dumps({"event": "llm_error", "error": type(exc).__name__}))
        raise LLMUnavailableError(LLM_UNAVAILABLE_MSG) from exc
    content = msg.content
    return coerce_text_content(content).strip() if coerce else str(content).strip()


async def ainvoke_llm_text(llm: BaseChatModel, messages: Any, *, coerce: bool = False) -> str:
    try:
        msg = await llm.ainvoke(messages)
    except LLM_CONNECTION_ERRORS as exc:
        logger.warning(json.dumps({"event": "llm_error", "error": type(exc).__name__}))
        raise LLMUnavailableError(LLM_UNAVAILABLE_MSG) from exc
    content = msg.content
    return coerce_text_content(content).strip() if coerce else str(content).strip()
