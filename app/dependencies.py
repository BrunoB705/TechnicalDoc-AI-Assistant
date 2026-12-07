from functools import lru_cache
from typing import Literal

from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from app.config import get_settings
from app.conversations.service import ConversationService
from app.documents.service import DocumentService
from app.knowledge_bases.service import KnowledgeBaseService
from app.mcp_client.manager import MCPManager
from app.rag.embeddings import get_embeddings
from app.rag.llm import get_llm
from app.rag.service import RAGService
from app.rag.vectorstore import get_vectorstore


@lru_cache
def get_shared_embeddings() -> Embeddings:
    settings = get_settings()
    return get_embeddings(settings)


@lru_cache
def get_shared_vectorstore() -> Chroma:
    settings = get_settings()
    return get_vectorstore(settings, get_shared_embeddings())


@lru_cache
def get_knowledge_base_service() -> KnowledgeBaseService:
    settings = get_settings()
    return KnowledgeBaseService(get_shared_vectorstore(), settings)


@lru_cache
def get_llm_for_profile(profile: Literal["local", "opencode"]) -> BaseChatModel:
    return get_llm(get_settings(), profile=profile)


@lru_cache
def get_mcp_manager() -> MCPManager:
    settings = get_settings()
    return MCPManager(settings.mcp_config_path, enabled=settings.enable_mcp)


@lru_cache
def get_rag_service() -> RAGService:
    settings = get_settings()
    kb_svc = get_knowledge_base_service()
    conv_svc = get_conversation_service()
    mcp_mgr = get_mcp_manager()
    return RAGService(
        get_shared_vectorstore(),
        get_llm(settings),
        settings,
        kb_service=kb_svc,
        conversation_service=conv_svc,
        llm_resolver=get_llm_for_profile,
        mcp_manager=mcp_mgr,
    )


@lru_cache
def get_document_service() -> DocumentService:
    settings = get_settings()
    kb_svc = get_knowledge_base_service()
    return DocumentService(get_shared_vectorstore(), settings, kb_service=kb_svc)


@lru_cache
def get_conversation_service() -> ConversationService:
    settings = get_settings()
    return ConversationService(settings)
