import asyncio
import json
import logging
import time
from collections.abc import Callable

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel

from app.config import Settings
from app.exceptions import EmptyIndexError, LLMUnavailableError
from app.knowledge_bases.service import KnowledgeBaseService
from app.rag.llm_utils import with_max_tokens
from app.rag.prompts import CONDENSE_PROMPT, STEP_BACK_PROMPT, format_history
from app.rag.types import LLM_CONNECTION_ERRORS, LLM_UNAVAILABLE_MSG, SourceHit, to_hit

logger = logging.getLogger("rag")


class RetrievalOrchestrator:
    """Orquesta resolución de KB, condensación, step-back y recuperación filtrada."""

    def __init__(
        self,
        get_vectorstore: Callable[[], Chroma],
        get_settings: Callable[[], Settings],
        get_kb_service: Callable[[], KnowledgeBaseService | None],
        get_default_llm: Callable[[], BaseChatModel],
    ) -> None:
        self._get_vs = get_vectorstore
        self._get_settings = get_settings
        self._get_kb_service = get_kb_service
        self._get_default_llm = get_default_llm

    def resolve_kb(self, knowledge_base_id: str | None) -> tuple[str, str, bool]:
        """Valida la KB y devuelve (kb_id, kb_name, is_empty_kb)."""
        settings = self._get_settings()
        kb_service = self._get_kb_service()
        kb_id = knowledge_base_id or settings.default_kb_id
        if kb_service is not None:
            kb = kb_service.get_knowledge_base(kb_id)
            return kb.id, kb.name, kb.chunks == 0
        if self._get_vs()._collection.count() == 0:
            raise EmptyIndexError("No hay documentos indexados. Ejecutá la ingesta primero.")
        return kb_id, kb_id, False

    @staticmethod
    def fuse_raw_results(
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

    def search_raw(self, question: str, k: int, kb_id: str) -> list[tuple[Document, float]]:
        vs = self._get_vs()
        if vs._collection.count() == 0:
            raise EmptyIndexError("No hay documentos indexados. Ejecutá la ingesta primero.")
        return vs.similarity_search_with_relevance_scores(
            question, k=k, filter={"knowledge_base_id": kb_id}
        )

    def make_exercise_score_fn(self, kb_id: str) -> Callable[[str], float]:
        def _score(statement: str) -> float:
            try:
                found = self._get_vs().similarity_search_with_relevance_scores(
                    statement, k=1, filter={"knowledge_base_id": kb_id}
                )
            except Exception:
                return 0.0
            if not found:
                return 0.0
            return float(found[0][1])

        return _score

    def filter_hits(
        self, found: list[tuple[Document, float]], retrieval_ms: int
    ) -> tuple[list[tuple[Document, float]], list[SourceHit], int]:
        min_rel = self._get_settings().min_relevance
        hits = [(d, s) for d, s in found if s >= min_rel]
        retrieved = [to_hit(i, d, s) for i, (d, s) in enumerate(hits, start=1)]
        return hits, retrieved, retrieval_ms

    def condense_question(
        self, history: list[tuple[str, str]], question: str, llm: BaseChatModel | None = None
    ) -> str:
        if not history:
            return question
        active_llm = with_max_tokens(llm or self._get_default_llm(), 192)
        compact_history = format_history(history, max_messages=4, max_chars_per_message=500)
        try:
            msg = (CONDENSE_PROMPT | active_llm).invoke(
                {"history": compact_history, "question": question}
            )
        except LLM_CONNECTION_ERRORS as exc:
            logger.warning(json.dumps({"event": "llm_error", "error": type(exc).__name__}))
            raise LLMUnavailableError(LLM_UNAVAILABLE_MSG) from exc
        return str(msg.content).strip() or question

    async def acondense_question(
        self, history: list[tuple[str, str]], question: str, llm: BaseChatModel | None = None
    ) -> str:
        if not history:
            return question
        active_llm = with_max_tokens(llm or self._get_default_llm(), 192)
        compact_history = format_history(history, max_messages=4, max_chars_per_message=500)
        try:
            msg = await (CONDENSE_PROMPT | active_llm).ainvoke(
                {"history": compact_history, "question": question}
            )
        except LLM_CONNECTION_ERRORS as exc:
            logger.warning(json.dumps({"event": "llm_error", "error": type(exc).__name__}))
            raise LLMUnavailableError(LLM_UNAVAILABLE_MSG) from exc
        return str(msg.content).strip() or question

    def step_back_question(self, question: str, llm: BaseChatModel | None = None) -> str:
        active_llm = with_max_tokens(llm or self._get_default_llm(), 192)
        try:
            msg = (STEP_BACK_PROMPT | active_llm).invoke({"question": question})
            text = str(msg.content).strip()
            return text or question
        except LLM_CONNECTION_ERRORS as exc:
            logger.warning(json.dumps({"event": "step_back_error", "error": type(exc).__name__}))
            return question

    async def astep_back_question(self, question: str, llm: BaseChatModel | None = None) -> str:
        active_llm = with_max_tokens(llm or self._get_default_llm(), 192)
        try:
            msg = await (STEP_BACK_PROMPT | active_llm).ainvoke({"question": question})
            text = str(msg.content).strip()
            return text or question
        except LLM_CONNECTION_ERRORS as exc:
            logger.warning(json.dumps({"event": "step_back_error", "error": type(exc).__name__}))
            return question

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        kb_id: str = "general",
        step_back_query: str | None = None,
    ) -> tuple[list[tuple[Document, float]], list[SourceHit], int]:
        k = top_k or self._get_settings().top_k
        t0 = time.perf_counter()
        found = self.search_raw(question, k, kb_id)

        if (
            step_back_query
            and step_back_query.strip()
            and step_back_query.strip().lower() != question.strip().lower()
        ):
            sb_found = self._get_vs().similarity_search_with_relevance_scores(
                step_back_query, k=k, filter={"knowledge_base_id": kb_id}
            )
            found = self.fuse_raw_results(found, sb_found, k)

        retrieval_ms = int((time.perf_counter() - t0) * 1000)
        return self.filter_hits(found, retrieval_ms)

    def retrieve_with_step_back(
        self,
        search_query: str,
        top_k: int | None,
        kb_id: str,
        llm: BaseChatModel,
        allow_step_back: bool,
    ) -> tuple[list[tuple[Document, float]], list[SourceHit], int]:
        if not allow_step_back:
            return self.retrieve(search_query, top_k, kb_id=kb_id)

        settings = self._get_settings()
        if settings.step_back_mode == "always":
            step_back_query = self.step_back_question(search_query, llm=llm)
            return self.retrieve(search_query, top_k, kb_id=kb_id, step_back_query=step_back_query)

        # Modo fallback: evita una llamada extra al LLM y una segunda búsqueda cuando ya hay hits
        k = top_k or settings.top_k
        t0 = time.perf_counter()
        found = self.search_raw(search_query, k, kb_id)
        search_secs = time.perf_counter() - t0
        hits, retrieved, retrieval_ms = self.filter_hits(found, int(search_secs * 1000))
        if hits:
            return hits, retrieved, retrieval_ms

        step_back_query = self.step_back_question(search_query, llm=llm)
        if (
            step_back_query
            and step_back_query.strip()
            and step_back_query.strip().lower() != search_query.strip().lower()
        ):
            t_sb = time.perf_counter()
            sb_found = self._get_vs().similarity_search_with_relevance_scores(
                step_back_query, k=k, filter={"knowledge_base_id": kb_id}
            )
            search_secs += time.perf_counter() - t_sb
            found = self.fuse_raw_results(found, sb_found, k)
        return self.filter_hits(found, int(search_secs * 1000))

    async def aretrieve_with_step_back(
        self,
        search_query: str,
        top_k: int | None,
        kb_id: str,
        llm: BaseChatModel,
        allow_step_back: bool,
    ) -> tuple[list[tuple[Document, float]], list[SourceHit], int]:
        if not allow_step_back:
            return await asyncio.to_thread(self.retrieve, search_query, top_k, kb_id)

        settings = self._get_settings()
        if settings.step_back_mode == "always":
            step_back_query = await self.astep_back_question(search_query, llm=llm)
            return await asyncio.to_thread(
                self.retrieve, search_query, top_k, kb_id, step_back_query
            )

        # Modo fallback asíncrono y no bloqueante
        k = top_k or settings.top_k
        t0 = time.perf_counter()
        found = await asyncio.to_thread(self.search_raw, search_query, k, kb_id)
        search_secs = time.perf_counter() - t0
        hits, retrieved, retrieval_ms = self.filter_hits(found, int(search_secs * 1000))
        if hits:
            return hits, retrieved, retrieval_ms

        step_back_query = await self.astep_back_question(search_query, llm=llm)
        if (
            step_back_query
            and step_back_query.strip()
            and step_back_query.strip().lower() != search_query.strip().lower()
        ):
            t_sb = time.perf_counter()
            sb_found = await asyncio.to_thread(
                self._get_vs().similarity_search_with_relevance_scores,
                step_back_query,
                k=k,
                filter={"knowledge_base_id": kb_id},
            )
            search_secs += time.perf_counter() - t_sb
            found = self.fuse_raw_results(found, sb_found, k)
        return self.filter_hits(found, int(search_secs * 1000))
