import asyncio
import base64
import json
import logging
import sys
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import anyio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import ImageContent, TextContent

logger = logging.getLogger("mcp")


@dataclass
class MCPToolInfo:
    server_name: str
    name: str
    description: str
    input_schema: dict[str, Any] = field(default_factory=dict)


@dataclass
class MCPToolResult:
    text: str
    images: list[tuple[bytes, str]] = field(default_factory=list)
    is_error: bool = False


class MCPManager:
    """Administra conexiones `stdio` hacia servidores MCP configurados."""

    def __init__(self, config_path: Path, enabled: bool = True) -> None:
        self._config_path = config_path
        self._enabled = enabled
        self._server_stacks: list[AsyncExitStack] = []
        self._sessions: dict[str, ClientSession] = {}
        self._tools: dict[str, MCPToolInfo] = {}
        self._tool_server: dict[str, str] = {}
        self._loop: asyncio.AbstractEventLoop | None = None

    def _load_config(self) -> dict[str, dict[str, Any]]:
        if not self._enabled or not self._config_path.is_file():
            return {}
        try:
            raw = json.loads(self._config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning(f"No se pudo leer configuración MCP ({self._config_path}): {exc}")
            return {}
        servers = raw.get("mcpServers", {})
        return servers if isinstance(servers, dict) else {}

    async def start(self) -> None:
        """Inicia las sesiones MCP habilitadas y descubre sus herramientas."""
        self._loop = asyncio.get_running_loop()
        servers = self._load_config()
        for name, cfg in servers.items():
            if not isinstance(cfg, dict) or not cfg.get("enabled", True):
                continue
            command = str(cfg.get("command", "")).strip()
            if not command:
                continue
            if command in {"python", "python3"}:
                command = sys.executable
            args = [str(a) for a in cfg.get("args", [])]
            env = cfg.get("env")
            params = StdioServerParameters(command=command, args=args, env=env)
            stack = AsyncExitStack()
            try:
                read_stream, write_stream = await asyncio.wait_for(
                    stack.enter_async_context(stdio_client(params)), timeout=15.0
                )
                session = await asyncio.wait_for(
                    stack.enter_async_context(ClientSession(read_stream, write_stream)),
                    timeout=15.0,
                )
                await asyncio.wait_for(session.initialize(), timeout=15.0)
                tools_resp = await asyncio.wait_for(session.list_tools(), timeout=15.0)
                self._server_stacks.append(stack)
                self._sessions[name] = session
                for tool in tools_resp.tools:
                    raw_schema = getattr(tool, "input_schema", None) or getattr(
                        tool, "inputSchema", None
                    )
                    schema = raw_schema if isinstance(raw_schema, dict) else {}
                    self._tools[tool.name] = MCPToolInfo(
                        server_name=name,
                        name=tool.name,
                        description=tool.description or "",
                        input_schema=schema,
                    )
                    self._tool_server[tool.name] = name
            except Exception as exc:
                logger.warning(f"No se pudo iniciar servidor MCP '{name}': {exc}")
                await stack.aclose()

    async def close(self) -> None:
        """Cierra todas las sesiones MCP activas en orden inverso."""
        for stack in reversed(self._server_stacks):
            try:
                await stack.aclose()
            except Exception as exc:
                logger.warning(f"Error al cerrar servidor MCP: {exc}")
        self._server_stacks.clear()
        self._sessions.clear()
        self._tools.clear()
        self._tool_server.clear()

    def list_tools(self) -> list[MCPToolInfo]:
        return list(self._tools.values())

    async def call_tool(
        self, name: str, arguments: dict[str, Any], timeout: float = 30.0
    ) -> MCPToolResult:
        server_name = self._tool_server.get(name)
        if not server_name or server_name not in self._sessions:
            return MCPToolResult(
                text=f"Herramienta MCP '{name}' no disponible.",
                is_error=True,
            )
        session = self._sessions[server_name]
        try:
            res = await asyncio.wait_for(session.call_tool(name, arguments), timeout=timeout)
        except Exception as exc:
            return MCPToolResult(
                text=f"Error al ejecutar herramienta MCP '{name}': {exc}",
                is_error=True,
            )

        texts: list[str] = []
        images: list[tuple[bytes, str]] = []
        for item in res.content:
            if isinstance(item, TextContent):
                texts.append(item.text)
            elif isinstance(item, ImageContent):
                try:
                    raw = base64.b64decode(item.data)
                    mime = (
                        getattr(item, "mime_type", None)
                        or getattr(item, "mimeType", None)
                        or "image/png"
                    )
                    images.append((raw, mime))
                except ValueError:
                    pass
        return MCPToolResult(
            text="\n".join(texts).strip(),
            images=images,
            is_error=bool(getattr(res, "is_error", getattr(res, "isError", False))),
        )

    def call_tool_sync(
        self, name: str, arguments: dict[str, Any], timeout: float = 30.0
    ) -> MCPToolResult:
        """Ejecuta `call_tool` desde endpoints síncronos en threadpool de FastAPI."""
        if self._loop is not None and self._loop.is_running():
            try:
                return anyio.from_thread.run(self.call_tool, name, arguments, timeout)
            except RuntimeError:
                fut = asyncio.run_coroutine_threadsafe(
                    self.call_tool(name, arguments, timeout), self._loop
                )
                return fut.result(timeout=timeout + 2.0)
        return asyncio.run(self.call_tool(name, arguments, timeout))
