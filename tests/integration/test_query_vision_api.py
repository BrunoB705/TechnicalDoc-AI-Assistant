import base64
import json

import pytest
from fastapi.testclient import TestClient
from langchain_chroma import Chroma
from langchain_core.embeddings import DeterministicFakeEmbedding

from app.config import Settings
from app.conversations.service import ConversationService
from app.dependencies import get_conversation_service, get_knowledge_base_service, get_rag_service
from app.ingestion.pipeline import ingest_directory
from app.knowledge_bases.service import KnowledgeBaseService
from app.main import create_app
from app.rag.service import RAGService
from tests.conftest import FIXTURES
from tests.unit.test_rag_vision import VALID_PNG, FakeVisionLLM

VALID_PNG_B64 = base64.b64encode(VALID_PNG).decode("ascii")


@pytest.fixture
def vision_client(tmp_path):
    s = Settings(
        chroma_dir=tmp_path / "chroma",
        docs_dir=tmp_path / "docs",
        catalog_path=tmp_path / "catalog.sqlite3",
        chat_images_dir=tmp_path / "chat_images",
        chunk_size=200,
        chunk_overlap=20,
        top_k=3,
        min_relevance=-10.0,
        enable_step_back=False,
        default_llm_profile="opencode",
        openai_api_key=None,
    )
    vs = Chroma(
        collection_name="test_vision",
        embedding_function=DeterministicFakeEmbedding(size=32),
        persist_directory=str(s.chroma_dir),
        collection_metadata={"hnsw:space": "cosine"},
    )
    ingest_directory(FIXTURES, vs, s)
    kb_svc = KnowledgeBaseService(vs, s)
    conv_svc = ConversationService(s)
    llm = FakeVisionLLM(
        responses=[
            "Captura sobre configuración del puerto del servicio.",
            "Según los apuntes, el puerto por defecto es 8000 [1].",
            "Captura sobre configuración del puerto del servicio.",
            "Según los apuntes, el puerto por defecto es 8000 [1].",
        ]
    )
    rag_svc = RAGService(vs, llm, s, kb_service=kb_svc, conversation_service=conv_svc)
    app = create_app()
    app.dependency_overrides[get_rag_service] = lambda: rag_svc
    app.dependency_overrides[get_knowledge_base_service] = lambda: kb_svc
    app.dependency_overrides[get_conversation_service] = lambda: conv_svc
    return TestClient(app)


def test_query_text_only_still_requires_min_3_chars(vision_client):
    resp = vision_client.post("/query", json={"question": "ab"})
    assert resp.status_code == 422


def test_query_with_image_allows_empty_question_on_opencode(vision_client):
    resp = vision_client.post(
        "/query",
        json={
            "question": "",
            "llm_profile": "opencode",
            "image": {
                "data_base64": VALID_PNG_B64,
                "mime_type": "image/png",
                "filename": "a.png",
            },
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["grounded"] is True
    assert "8000" in data["answer"]


def test_query_and_stream_reject_image_on_local_profile_with_422(vision_client):
    payload = {
        "question": "¿Qué ves?",
        "llm_profile": "local",
        "image": {
            "data_base64": VALID_PNG_B64,
            "mime_type": "image/png",
            "filename": "a.png",
        },
    }
    r1 = vision_client.post("/query", json=payload)
    assert r1.status_code == 422
    assert r1.json()["error"] == "vision_not_supported"

    r2 = vision_client.post("/query/stream", json=payload)
    assert r2.status_code == 422
    assert r2.json()["error"] == "vision_not_supported"


def test_query_rejects_corrupt_image_with_422(vision_client):
    bad_b64 = base64.b64encode(b"not a png").decode("ascii")
    resp = vision_client.post(
        "/query",
        json={
            "question": "Analizá",
            "llm_profile": "opencode",
            "image": {
                "data_base64": bad_b64,
                "mime_type": "image/png",
                "filename": "fake.png",
            },
        },
    )
    assert resp.status_code == 422
    assert resp.json()["error"] == "invalid_image"


def test_query_stream_with_image_and_conversation_persists_and_serves_image(vision_client):
    conv_resp = vision_client.post("/conversations", json={"knowledge_base_id": "general"})
    assert conv_resp.status_code == 201
    conv_id = conv_resp.json()["id"]

    stream_resp = vision_client.post(
        "/query/stream",
        json={
            "question": "",
            "conversation_id": conv_id,
            "llm_profile": "opencode",
            "image": {
                "data_base64": VALID_PNG_B64,
                "mime_type": "image/png",
                "filename": "captura.png",
            },
        },
    )
    assert stream_resp.status_code == 200
    events = []
    for block in stream_resp.text.strip().split("\n\n"):
        ev_name = None
        data_raw = None
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                data_raw = line[5:].strip()
        if ev_name and data_raw:
            events.append((ev_name, json.loads(data_raw)))

    end_events = [d for name, d in events if name == "end"]
    assert len(end_events) == 1
    assert end_events[0]["grounded"] is True

    detail = vision_client.get(f"/conversations/{conv_id}")
    assert detail.status_code == 200
    msg0 = detail.json()["messages"][0]
    assert len(msg0["attachments"]) == 1
    img_url = msg0["attachments"][0]["url"]

    img_resp = vision_client.get(img_url)
    assert img_resp.status_code == 200
    assert img_resp.content == VALID_PNG


def test_llm_profiles_includes_vision_profiles(vision_client):
    resp = vision_client.get("/llm/profiles")
    assert resp.status_code == 200
    assert resp.json()["vision_profiles"] == ["opencode"]
