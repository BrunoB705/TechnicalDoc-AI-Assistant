import json

import pytest

from app.mcp_client.manager import MCPManager

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@pytest.mark.anyio
async def test_mcp_manager_handles_missing_or_disabled_config(tmp_path):
    mgr_missing = MCPManager(tmp_path / "no_existe.json", enabled=True)
    await mgr_missing.start()
    assert mgr_missing.list_tools() == []
    await mgr_missing.close()

    cfg_path = tmp_path / "mcp_servers.json"
    cfg_path.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "broken": {
                        "command": "python",
                        "args": ["-m", "modulo_inexistente_xyz"],
                        "enabled": True,
                    },
                    "disabled": {
                        "command": "python",
                        "args": ["-m", "app.mcp_servers.logic_circuits"],
                        "enabled": False,
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    mgr_broken = MCPManager(cfg_path, enabled=True)
    await mgr_broken.start()
    assert mgr_broken.list_tools() == []
    await mgr_broken.close()


@pytest.mark.anyio
async def test_mcp_manager_calls_logic_circuits_over_stdio(tmp_path):
    cfg_path = tmp_path / "mcp_servers.json"
    cfg_path.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "logic-circuits": {
                        "command": "python",
                        "args": ["-m", "app.mcp_servers.logic_circuits"],
                        "enabled": True,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    mgr = MCPManager(cfg_path, enabled=True)
    await mgr.start()
    try:
        tools = mgr.list_tools()
        names = {t.name for t in tools}
        assert "build_circuit_from_expression" in names
        assert "build_circuit_from_netlist" in names

        res = await mgr.call_tool(
            "build_circuit_from_expression",
            {"expression": "Y = A AND B", "title": "Compuerta AND"},
        )
        assert res.is_error is False
        assert "Compuerta AND" in res.text
        assert len(res.images) == 1
        img_bytes, mime = res.images[0]
        assert mime == "image/png"
        assert img_bytes.startswith(PNG_MAGIC)
    finally:
        await mgr.close()
