import asyncio
import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import SecretStr

from app.exceptions import LLMUnavailableError

_DATA_URI_IMG_RE = re.compile(r"^data:image/([a-zA-Z0-9+.-]+);base64,(.+)$", re.DOTALL)


def _extract_text_and_temp_images(messages: list[BaseMessage]) -> tuple[str, list[Path]]:
    """Formatea mensajes a texto y vuelca bloques `image_url` data URI a archivos temporales."""
    parts: list[str] = []
    temp_paths: list[Path] = []
    for msg in messages:
        role = msg.type.upper()
        if isinstance(msg.content, str):
            parts.append(f"[{role}]\n{msg.content}")
            continue
        if isinstance(msg.content, list):
            text_chunks: list[str] = []
            for block in msg.content:
                if not isinstance(block, dict):
                    text_chunks.append(str(block))
                elif block.get("type") == "text":
                    text_chunks.append(str(block.get("text", "")))
                elif block.get("type") == "image_url":
                    url = ""
                    img_obj = block.get("image_url")
                    if isinstance(img_obj, dict):
                        url = str(img_obj.get("url", ""))
                    elif isinstance(img_obj, str):
                        url = img_obj
                    m = _DATA_URI_IMG_RE.match(url.strip())
                    if m:
                        ext = m.group(1).lower().replace("jpeg", "jpg")
                        raw = base64.b64decode(m.group(2))
                        fd, tmp_name = tempfile.mkstemp(suffix=f".{ext}")
                        os.close(fd)
                        tmp_path = Path(tmp_name)
                        tmp_path.write_bytes(raw)
                        temp_paths.append(tmp_path)
            parts.append(f"[{role}]\n" + "\n".join(c for c in text_chunks if c))
        else:
            parts.append(f"[{role}]\n{json.dumps(msg.content)}")
    return "\n\n".join(parts), temp_paths


class OpenCodeCLIChatModel(BaseChatModel):
    """Wrapper de LangChain que ejecuta el CLI de `opencode` como subproceso."""

    model_name: str = "deepseek-v4.1-flash"
    api_key: SecretStr | None = None
    timeout: float = 120.0

    @property
    def _llm_type(self) -> str:
        return "opencode-cli"

    def _build_env_and_model(self) -> tuple[dict[str, str], str]:
        env = os.environ.copy()
        model_ref = (
            self.model_name if "/" in self.model_name else f"opencode-go/{self.model_name}"
        )
        if self.api_key:
            prov_key = model_ref.split("/", 1)[0]
            cfg = {
                "agent": {"title": {"disable": True}},
                "permission": {"*": "allow"},
                "provider": {
                    prov_key: {"options": {"apiKey": self.api_key.get_secret_value()}}
                },
            }
            env["OPENCODE_CONFIG_CONTENT"] = json.dumps(cfg, ensure_ascii=False)
        return env, model_ref

    def _resolve_exe(self) -> str:
        exe = shutil.which("opencode")
        if not exe:
            raise LLMUnavailableError("No se encontró el ejecutable `opencode` en PATH.")
        return exe

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        exe = self._resolve_exe()
        env, model_ref = self._build_env_and_model()
        prompt, temp_paths = _extract_text_and_temp_images(messages)
        cmd = [exe, "run", "-m", model_ref]
        for path in temp_paths:
            cmd.extend(["-f", str(path)])
        try:
            proc = subprocess.run(
                cmd,
                input=prompt,
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=env,
                timeout=self.timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise LLMUnavailableError("OpenCode CLI agotó el tiempo de espera.") from exc
        except OSError as exc:
            raise LLMUnavailableError(f"No se pudo ejecutar OpenCode CLI: {exc}") from exc
        finally:
            for path in temp_paths:
                path.unlink(missing_ok=True)

        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            raise LLMUnavailableError(f"OpenCode CLI falló ({proc.returncode}): {detail}")

        text = (proc.stdout or "").strip()
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        return await asyncio.to_thread(self._generate, messages, stop, None, **kwargs)

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        exe = self._resolve_exe()
        env, model_ref = self._build_env_and_model()
        prompt, temp_paths = _extract_text_and_temp_images(messages)
        cmd = [exe, "run", "-m", model_ref]
        for path in temp_paths:
            cmd.extend(["-f", str(path)])

        try:
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env=env,
                )
            except OSError as exc:
                raise LLMUnavailableError(f"No se pudo ejecutar OpenCode CLI: {exc}") from exc

            assert proc.stdin is not None
            assert proc.stdout is not None
            assert proc.stderr is not None

            def _write_stdin() -> None:
                assert proc.stdin is not None
                proc.stdin.write(prompt.encode("utf-8"))
                proc.stdin.close()

            await asyncio.to_thread(_write_stdin)

            try:
                while True:
                    data = await asyncio.wait_for(
                        asyncio.to_thread(proc.stdout.read, 256), timeout=self.timeout
                    )
                    if not data:
                        break
                    text = data.decode("utf-8", errors="replace")
                    if text:
                        yield ChatGenerationChunk(message=AIMessageChunk(content=text))
                rc = await asyncio.wait_for(asyncio.to_thread(proc.wait), timeout=self.timeout)
            except TimeoutError as exc:
                proc.kill()
                raise LLMUnavailableError("OpenCode CLI agotó el tiempo de espera.") from exc

            if rc != 0:
                raw_err = await asyncio.to_thread(proc.stderr.read)
                err = raw_err.decode("utf-8", errors="replace").strip()
                raise LLMUnavailableError(f"OpenCode CLI falló ({rc}): {err}")
        finally:
            for path in temp_paths:
                path.unlink(missing_ok=True)
