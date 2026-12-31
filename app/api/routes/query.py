import json
import time
from collections import defaultdict, deque
from dataclasses import asdict

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from app.api.schemas import ErrorResponse, QueryRequest, QueryResponse
from app.config import Settings, get_settings
from app.conversations.images import ValidatedImage, validate_and_decode_image
from app.dependencies import get_rag_service
from app.exceptions import RateLimitExceededError, ReadOnlyModeError
from app.rag.llm import is_opencode_configured
from app.rag.prompts import detect_pdf_intent
from app.rag.service import MESSAGES, RAGService

router = APIRouter()

_WINDOW_SECONDS = 60.0
_request_timestamps: dict[str, deque[float]] = defaultdict(deque)


def reset_rate_limiter() -> None:
    _request_timestamps.clear()


def check_rate_limit(request: Request, service: RAGService = Depends(get_rag_service)) -> None:
    limit = service.settings.rate_limit_per_minute
    if limit <= 0:
        return

    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        client_ip = forwarded.split(",")[0].strip()
    elif request.client:
        client_ip = request.client.host
    else:
        client_ip = "local"

    now = time.monotonic()

    # Limpieza periódica si se acumulan muchas IPs inactivas
    if len(_request_timestamps) > 1000:
        stale = [
            ip for ip, b in _request_timestamps.items() if not b or (now - b[-1]) > _WINDOW_SECONDS
        ]
        for ip in stale:
            del _request_timestamps[ip]

    bucket = _request_timestamps[client_ip]
    while bucket and (now - bucket[0]) > _WINDOW_SECONDS:
        bucket.popleft()
    if len(bucket) >= limit:
        raise RateLimitExceededError(
            f"Límite de {limit} consultas por minuto superado. Intentá de nuevo en unos segundos."
        )
    bucket.append(now)


def _decode_request_image(req: QueryRequest, service: RAGService) -> ValidatedImage | None:
    if req.image is None:
        return None
    service.validate_vision_profile(req.llm_profile)
    return validate_and_decode_image(
        req.image.data_base64,
        req.image.mime_type,
        filename=req.image.filename,
        max_mb=service.settings.max_chat_image_mb,
    )


@router.post(
    "/query",
    response_model=QueryResponse,
    dependencies=[Depends(check_rate_limit)],
    responses={
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
def query(req: QueryRequest, service: RAGService = Depends(get_rag_service)) -> QueryResponse:
    start = time.perf_counter()
    validated_image = _decode_request_image(req, service)
    result = service.answer(
        req.question,
        req.top_k,
        knowledge_base_id=req.knowledge_base_id,
        conversation_id=req.conversation_id,
        pedagogical_mode=req.pedagogical_mode,
        strict_mode=req.strict_mode,
        llm_profile=req.llm_profile,
        image=validated_image,
        generate_pdf=req.generate_pdf,
        concise_mode=req.concise_mode,
    )
    msg = None if result.grounded else (result.message or MESSAGES.get(result.reason or ""))
    return QueryResponse(
        answer=result.answer,
        grounded=result.grounded,
        sources=[asdict(s) for s in result.sources],
        retrieved=[asdict(s) for s in result.retrieved],
        latency_ms=int((time.perf_counter() - start) * 1000),
        message=msg,
        reason=result.reason,
        knowledge_base_id=result.knowledge_base_id,
        conversation_id=result.conversation_id,
        pedagogical_mode=result.pedagogical_mode,
        strict_mode=result.strict_mode,
        verification_data=result.verification_data,
        attachments=result.attachments,
    )


@router.post(
    "/query/fallback",
    response_model=QueryResponse,
    dependencies=[Depends(check_rate_limit)],
    responses={
        404: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
def query_fallback(
    req: QueryRequest, service: RAGService = Depends(get_rag_service)
) -> QueryResponse:
    start = time.perf_counter()
    validated_image = _decode_request_image(req, service)
    result = service.answer_llm_fallback(
        req.question,
        knowledge_base_id=req.knowledge_base_id,
        conversation_id=req.conversation_id,
        pedagogical_mode=req.pedagogical_mode,
        strict_mode=req.strict_mode,
        llm_profile=req.llm_profile,
        image=validated_image,
        concise_mode=req.concise_mode,
    )
    msg = None if result.grounded else (result.message or MESSAGES.get(result.reason or ""))
    return QueryResponse(
        answer=result.answer,
        grounded=result.grounded,
        sources=[],
        retrieved=[],
        latency_ms=int((time.perf_counter() - start) * 1000),
        message=msg,
        reason=result.reason,
        knowledge_base_id=result.knowledge_base_id,
        conversation_id=result.conversation_id,
        pedagogical_mode=result.pedagogical_mode,
        strict_mode=result.strict_mode,
        verification_data=result.verification_data,
        attachments=[],
    )


@router.post(
    "/query/stream",
    dependencies=[Depends(check_rate_limit)],
    responses={
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
    },
)
async def query_stream(
    req: QueryRequest,
    request: Request,
    service: RAGService = Depends(get_rag_service),
) -> StreamingResponse:
    """Endpoint de streaming por Server-Sent Events (SSE). Emite tokens a medida que se generan."""
    if (
        req.conversation_id
        and service.settings.read_only_mode
        and detect_pdf_intent(req.question, req.generate_pdf)
    ):
        raise ReadOnlyModeError("No se pueden generar PDFs en modo solo lectura.")
    validated_image = _decode_request_image(req, service)
    # Validamos que la conversación pertenezca a la KB (422/404), la KB exista (404)
    # o que el índice esté disponible (409) antes de abrir SSE, reutilizando el resultado
    resolved_kb, history = service._validate_and_resolve_conv_kb(
        req.conversation_id, req.knowledge_base_id
    )
    kb_id, kb_name, is_empty_kb = service._resolve_kb(resolved_kb)
    prevalidated = (history, kb_id, kb_name, is_empty_kb)

    async def event_generator():
        async for item in service.stream_answer(
            req.question,
            req.top_k,
            knowledge_base_id=req.knowledge_base_id,
            conversation_id=req.conversation_id,
            pedagogical_mode=req.pedagogical_mode,
            strict_mode=req.strict_mode,
            llm_profile=req.llm_profile,
            image=validated_image,
            generate_pdf=req.generate_pdf,
            concise_mode=req.concise_mode,
            _prevalidated=prevalidated,
        ):
            if await request.is_disconnected():
                break
            event = item.get("event", "message")
            data = json.dumps(item.get("data", {}), ensure_ascii=False)
            yield f"event: {event}\ndata: {data}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.get("/llm/profiles")
def llm_profiles(settings: Settings = Depends(get_settings)) -> dict:
    return {
        "default": settings.default_llm_profile,
        "opencode_configured": is_opencode_configured(settings),
        "vision_profiles": ["opencode"],
    }
