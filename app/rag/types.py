from dataclasses import dataclass, field
from typing import Any

import httpx
import openai
from langchain_core.documents import Document

LLM_CONNECTION_ERRORS = (
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.APIStatusError,
    httpx.ConnectError,
    httpx.TimeoutException,
    ConnectionError,
    TimeoutError,
)
LLM_UNAVAILABLE_MSG = "El modelo de lenguaje no está disponible o agotó el tiempo de espera."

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


def to_hit(idx: int, doc: Document, score: float) -> SourceHit:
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


def build_end_event(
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
