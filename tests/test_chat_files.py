from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app.conversations.files import (
    delete_conversation_files,
    resolve_chat_pdf_path,
    sanitize_pdf_filename,
    save_chat_pdf,
)
from app.dependencies import get_conversation_service
from app.exceptions import ChatFileNotFoundError
from app.main import app


def test_sanitize_pdf_filename():
    assert sanitize_pdf_filename("Resumen: Memoria Caché (U3)!") == "resumen-memoria-cache-u3.pdf"
    assert sanitize_pdf_filename("   ") == "documento.pdf"
    assert sanitize_pdf_filename("guia.pdf") == "guia.pdf"


def test_save_and_resolve_chat_pdf_roundtrip(tmp_path: Path):
    file_id, path = save_chat_pdf(tmp_path, "conv-1", b"%PDF-1.4\n...", "guia.pdf")
    assert len(file_id) == 32
    assert path.exists()
    assert path.read_bytes().startswith(b"%PDF-1.4")
    assert resolve_chat_pdf_path(tmp_path, "conv-1", file_id) == path


def test_resolve_rejects_traversal(tmp_path: Path):
    with pytest.raises(ChatFileNotFoundError):
        resolve_chat_pdf_path(tmp_path, "../evil", "a" * 32)
    with pytest.raises(ChatFileNotFoundError):
        resolve_chat_pdf_path(tmp_path, "conv-1", "../secret")
    with pytest.raises(ChatFileNotFoundError):
        resolve_chat_pdf_path(tmp_path, "conv-1", "a" * 32)


def test_delete_conversation_files(tmp_path: Path):
    _, path = save_chat_pdf(tmp_path, "conv-1", b"%PDF-1.4\n...", "guia.pdf")
    assert path.exists()
    delete_conversation_files(tmp_path, "conv-1")
    assert not path.exists()


def test_get_conversation_pdf_route(tmp_path: Path):
    file_id, path = save_chat_pdf(tmp_path, "conv-1", b"%PDF-1.4\nhello", "resumen.pdf")
    mock_service = MagicMock()
    mock_service.get_pdf_file.return_value = path

    app.dependency_overrides[get_conversation_service] = lambda: mock_service
    try:
        client = TestClient(app)
        resp = client.get(f"/conversations/conv-1/files/{file_id}")
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("application/pdf")
        assert "inline" in resp.headers.get("content-disposition", "")
        assert resp.content.startswith(b"%PDF-1.4")

        resp_dl = client.get(f"/conversations/conv-1/files/{file_id}?download=true")
        assert resp_dl.status_code == 200
        assert "attachment" in resp_dl.headers.get("content-disposition", "")
    finally:
        app.dependency_overrides.clear()
