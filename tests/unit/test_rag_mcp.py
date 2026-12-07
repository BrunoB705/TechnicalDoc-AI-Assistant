import json
from dataclasses import dataclass, field
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.conversations.service import ConversationService
from app.ingestion.pipeline import ingest_directory
from app.knowledge_bases.service import KnowledgeBaseService
from app.mcp_client.manager import MCPToolInfo, MCPToolResult
from app.rag.service import RAGService
from tests.conftest import FIXTURES

PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
    b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
)


@dataclass
class FakeMCPManager:
    tools: list[MCPToolInfo] = field(
        default_factory=lambda: [
            MCPToolInfo(
                server_name="logic-circuits",
                name="build_circuit_from_expression",
                description="Dibuja circuito lógico desde expresión booleana",
                input_schema={"type": "object", "properties": {"expression": {"type": "string"}}},
            )
        ]
    )
    results: list[MCPToolResult] = field(default_factory=list)
    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)

    def list_tools(self) -> list[MCPToolInfo]:
        return self.tools

    async def call_tool(
        self, name: str, arguments: dict[str, Any], timeout: float = 30.0
    ) -> MCPToolResult:
        return self.call_tool_sync(name, arguments, timeout)

    def call_tool_sync(
        self, name: str, arguments: dict[str, Any], timeout: float = 30.0
    ) -> MCPToolResult:
        self.calls.append((name, arguments))
        idx = min(len(self.calls) - 1, len(self.results) - 1)
        return self.results[idx]


def test_mcp_circuit_with_empty_kb_returns_grounded_and_saves_attachment(
    vectorstore, settings, tmp_path
):
    s = settings.model_copy(
        update={"chat_images_dir": tmp_path / "chat_images", "enable_step_back": False}
    )
    kb_svc = KnowledgeBaseService(vectorstore, s)
    conv_svc = ConversationService(s)
    conv = conv_svc.create_conversation(kb_id="general")

    router_json = json.dumps(
        {
            "tool": "build_circuit_from_expression",
            "arguments": {"expression": "Y = A AND B"},
        }
    )
    llm = FakeListChatModel(
        responses=[
            router_json,
            "Acá tenés el diagrama de la compuerta AND y su tabla de verdad.",
        ]
    )
    mcp = FakeMCPManager(
        results=[
            MCPToolResult(
                text="**Circuito AND**\n\n| A | B | Y |\n| 1 | 1 | 1 |",
                images=[(PNG_BYTES, "image/png")],
            )
        ]
    )
    svc = RAGService(
        vectorstore, llm, s, kb_service=kb_svc, conversation_service=conv_svc, mcp_manager=mcp
    )

    res = svc.answer("Dibujame un circuito con compuerta AND", conversation_id=conv.id)
    assert res.grounded is True
    assert res.reason == "mcp_tool"
    assert len(res.attachments) == 1
    assert res.attachments[0]["url"].startswith(f"/conversations/{conv.id}/images/")
    assert len(mcp.calls) == 1

    detail = conv_svc.get_conversation(conv.id)
    assert len(detail.messages[1].attachments) == 1


def test_mcp_circuit_with_kb_hits_uses_citations_and_attaches_image(
    vectorstore, settings, tmp_path
):
    s = settings.model_copy(
        update={
            "chat_images_dir": tmp_path / "chat_images",
            "min_relevance": -10.0,
            "enable_step_back": False,
        }
    )
    ingest_directory(FIXTURES, vectorstore, s)
    kb_svc = KnowledgeBaseService(vectorstore, s)
    router_json = json.dumps(
        {
            "tool": "build_circuit_from_expression",
            "arguments": {"expression": "Y = A OR B"},
        }
    )
    llm = FakeListChatModel(
        responses=[
            router_json,
            "El circuito OR se construye así [1].",
        ]
    )
    mcp = FakeMCPManager(
        results=[MCPToolResult(text="**Circuito OR**", images=[(PNG_BYTES, "image/png")])]
    )
    svc = RAGService(vectorstore, llm, s, kb_service=kb_svc, mcp_manager=mcp)

    res = svc.answer("Dibujame una compuerta OR")
    assert res.grounded is True
    assert res.reason is None
    assert len(res.sources) == 1
    assert len(res.attachments) == 1
    assert res.attachments[0]["url"].startswith("data:image/png;base64,")


def test_mcp_error_retries_once_and_degrades_gracefully(vectorstore, settings):
    s = settings.model_copy(update={"enable_step_back": False})
    kb_svc = KnowledgeBaseService(vectorstore, s)
    bad_json = json.dumps(
        {"tool": "build_circuit_from_expression", "arguments": {"expression": "Y = (A AND"}}
    )
    still_bad_json = json.dumps(
        {"tool": "build_circuit_from_expression", "arguments": {"expression": "Y = (A OR"}}
    )
    llm = FakeListChatModel(
        responses=[
            bad_json,
            still_bad_json,
            "No pude generar la imagen, pero una compuerta AND da 1 solo si ambas entradas son 1.",
        ]
    )
    mcp = FakeMCPManager(
        results=[
            MCPToolResult(text="Error de sintaxis", is_error=True),
            MCPToolResult(text="Error de sintaxis", is_error=True),
        ]
    )
    svc = RAGService(vectorstore, llm, s, kb_service=kb_svc, mcp_manager=mcp)

    res = svc.answer("Dibujame un circuito AND")
    assert len(mcp.calls) == 2
    assert res.attachments == []
    assert res.grounded is True
    assert "compuerta AND" in (res.answer or "")


def test_hint_mode_skips_mcp_and_strict_empty_kb_abstains(vectorstore, settings):
    s = settings.model_copy(update={"enable_step_back": False})
    kb_svc = KnowledgeBaseService(vectorstore, s)
    mcp = FakeMCPManager(
        results=[MCPToolResult(text="ok", images=[(PNG_BYTES, "image/png")])]
    )
    llm = FakeListChatModel(responses=["Pensá en cómo funciona la tabla de verdad."])
    svc = RAGService(vectorstore, llm, s, kb_service=kb_svc, mcp_manager=mcp)

    res_hint = svc.answer("Dibujame un multiplexor 2:1", pedagogical_mode="hint")
    assert mcp.calls == []
    assert res_hint.grounded is False
    assert res_hint.reason == "empty_knowledge_base"

    res_strict = svc.answer("Dibujame un multiplexor 2:1", strict_mode=True)
    assert mcp.calls == []
    assert res_strict.grounded is False
    assert res_strict.reason == "empty_knowledge_base"


@pytest.mark.anyio
async def test_stream_answer_mcp_in_read_only_mode(vectorstore, settings, tmp_path):
    s = settings.model_copy(
        update={
            "chat_images_dir": tmp_path / "chat_images",
            "read_only_mode": True,
            "enable_step_back": False,
        }
    )
    kb_svc = KnowledgeBaseService(vectorstore, s)
    router_json = json.dumps(
        {"tool": "build_circuit_from_expression", "arguments": {"expression": "Y = A XOR B"}}
    )
    llm = FakeListChatModel(
        responses=[
            router_json,
            "La compuerta XOR da 1 cuando las entradas difieren.",
        ]
    )
    mcp = FakeMCPManager(
        results=[MCPToolResult(text="**XOR**", images=[(PNG_BYTES, "image/png")])]
    )
    svc = RAGService(vectorstore, llm, s, kb_service=kb_svc, mcp_manager=mcp)

    events = []
    async for ev in svc.stream_answer("Haceme un circuito XOR"):
        events.append(ev)

    end_ev = [e for e in events if e["event"] == "end"][-1]
    assert end_ev["data"]["grounded"] is True
    assert end_ev["data"]["reason"] == "mcp_tool"
    assert len(end_ev["data"]["attachments"]) == 1
    assert end_ev["data"]["attachments"][0]["url"].startswith("data:image/png;base64,")
    assert not (tmp_path / "chat_images").exists()
