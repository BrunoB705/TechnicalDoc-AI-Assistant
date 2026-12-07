import json

import pytest
from fastapi.testclient import TestClient
from langchain_chroma import Chroma
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.config import Settings
from app.conversations.service import ConversationService
from app.dependencies import (
    get_conversation_service,
    get_knowledge_base_service,
    get_mcp_manager,
    get_rag_service,
)
from app.knowledge_bases.service import KnowledgeBaseService
from app.main import create_app
from app.mcp_client.manager import MCPToolResult
from app.rag.service import RAGService
from tests.unit.test_rag_mcp import PNG_BYTES, FakeMCPManager


@pytest.fixture
def mcp_api_client(tmp_path):
    s = Settings(
        chroma_dir=tmp_path / "chroma",
        docs_dir=tmp_path / "docs",
        catalog_path=tmp_path / "catalog.sqlite3",
        chat_images_dir=tmp_path / "chat_images",
        enable_step_back=False,
        enable_mcp=False,  # evitamos levantar subprocesos reales en este test de API
        openai_api_key=None,
    )
    vs = Chroma(
        collection_name="test_mcp_api",
        embedding_function=DeterministicFakeEmbedding(size=32),
        persist_directory=str(s.chroma_dir),
        collection_metadata={"hnsw:space": "cosine"},
    )
    kb_svc = KnowledgeBaseService(vs, s)
    conv_svc = ConversationService(s)
    router_json = json.dumps(
        {
            "tool": "build_circuit_from_expression",
            "arguments": {"expression": "Y = A OR B"},
        }
    )
    llm = FakeListChatModel(
        responses=[
            router_json,
            "Acá tenés el circuito OR.",
            router_json,
            "Acá tenés el circuito OR.",
        ]
    )
    mcp = FakeMCPManager(
        results=[
            MCPToolResult(text="**Circuito OR**", images=[(PNG_BYTES, "image/png")]),
            MCPToolResult(text="**Circuito OR**", images=[(PNG_BYTES, "image/png")]),
        ]
    )
    rag_svc = RAGService(
        vs, llm, s, kb_service=kb_svc, conversation_service=conv_svc, mcp_manager=mcp
    )
    app = create_app()
    app.dependency_overrides[get_rag_service] = lambda: rag_svc
    app.dependency_overrides[get_knowledge_base_service] = lambda: kb_svc
    app.dependency_overrides[get_conversation_service] = lambda: conv_svc
    app.dependency_overrides[get_mcp_manager] = lambda: mcp
    return TestClient(app)


def test_query_and_stream_return_mcp_circuit_attachment(mcp_api_client):
    r1 = mcp_api_client.post("/query", json={"question": "Armame un circuito OR"})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["grounded"] is True
    assert d1["reason"] == "mcp_tool"
    assert len(d1["attachments"]) == 1
    assert d1["attachments"][0]["url"].startswith("data:image/png;base64,")

    conv = mcp_api_client.post("/conversations", json={"knowledge_base_id": "general"}).json()
    r2 = mcp_api_client.post(
        "/query/stream",
        json={"question": "Armame un circuito OR", "conversation_id": conv["id"]},
    )
    assert r2.status_code == 200
    end_events = []
    for block in r2.text.strip().split("\n\n"):
        lines = block.splitlines()
        if any(line.strip() == "event: end" for line in lines):
            for line in lines:
                if line.startswith("data:"):
                    end_events.append(json.loads(line[5:].strip()))
    assert len(end_events) == 1
    assert len(end_events[0]["attachments"]) == 1
    img_url = end_events[0]["attachments"][0]["url"]
    assert img_url.startswith(f"/conversations/{conv['id']}/images/")
    assert mcp_api_client.get(img_url).content == PNG_BYTES
