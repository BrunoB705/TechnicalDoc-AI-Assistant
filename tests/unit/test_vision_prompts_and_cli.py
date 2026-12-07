import base64
from pathlib import Path
from unittest.mock import MagicMock, patch

from langchain_core.messages import HumanMessage

from app.rag.opencode_cli import OpenCodeCLIChatModel
from app.rag.prompts import (
    PROMPT,
    build_multimodal_rag_messages,
    build_vision_extract_messages,
    build_visual_direct_messages,
)

PNG_URI = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n1234").decode("ascii")


def test_build_vision_extract_and_visual_direct_messages():
    extract_msgs = build_vision_extract_messages(PNG_URI, "¿Cómo se resuelve?")
    assert len(extract_msgs) == 2
    assert isinstance(extract_msgs[1], HumanMessage)
    assert any(b.get("type") == "image_url" for b in extract_msgs[1].content)

    direct_msgs = build_visual_direct_messages(
        question="Explicame esto",
        image_data_uri=PNG_URI,
        history=[("user", "Hola"), ("assistant", "Buenas")],
        mode="solve",
        verification_hint="Resultado verificado: 42",
    )
    assert len(direct_msgs) == 2
    assert "MODO RESOLVER" in direct_msgs[0].content
    assert "42" in direct_msgs[0].content
    assert any(b.get("type") == "image_url" for b in direct_msgs[1].content)


def test_build_multimodal_rag_messages_attaches_image_to_last_human():
    msgs = build_multimodal_rag_messages(
        PROMPT, {"context": "[1] Regla", "question": "¿Qué dice?"}, PNG_URI
    )
    assert isinstance(msgs[-1], HumanMessage)
    assert isinstance(msgs[-1].content, list)
    assert msgs[-1].content[0]["type"] == "text"
    assert "[1] Regla" in msgs[-1].content[0]["text"]
    assert msgs[-1].content[1] == {"type": "image_url", "image_url": {"url": PNG_URI}}


def test_opencode_cli_passes_temp_file_and_cleans_up():
    model = OpenCodeCLIChatModel(model_name="deepseek-v4.1-flash")
    seen_cmd: list[str] = []
    temp_paths: list[Path] = []

    def fake_run(cmd, **kwargs):
        seen_cmd.extend(cmd)
        if "-f" in cmd:
            p = Path(cmd[cmd.index("-f") + 1])
            temp_paths.append(p)
            assert p.exists()
        proc = MagicMock(returncode=0, stdout="Respuesta visual", stderr="")
        return proc

    msg = HumanMessage(
        content=[
            {"type": "text", "text": "Describí la imagen"},
            {"type": "image_url", "image_url": {"url": PNG_URI}},
        ]
    )
    with (
        patch("shutil.which", return_value="opencode"),
        patch("subprocess.run", side_effect=fake_run),
    ):
        res = model._generate([msg])

    assert res.generations[0].message.content == "Respuesta visual"
    assert "-f" in seen_cmd
    assert len(temp_paths) == 1
    assert not temp_paths[0].exists()
