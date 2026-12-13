import re
import shutil
import unicodedata
import uuid
from pathlib import Path

from app.exceptions import ChatFileNotFoundError, PDFGenerationError

_SAFE_CONV_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_SAFE_FILE_ID_RE = re.compile(r"^[a-f0-9]{32}$")
_NON_SLUG_RE = re.compile(r"[^a-z0-9]+")


def sanitize_pdf_filename(title: str) -> str:
    """Convierte un título o nombre de archivo en un slug seguro terminado en .pdf."""
    raw = (title or "").strip()
    if raw.lower().endswith(".pdf"):
        raw = raw[:-4]
    normalized = unicodedata.normalize("NFKD", raw).encode("ascii", "ignore").decode("ascii")
    slug = _NON_SLUG_RE.sub("-", normalized.lower()).strip("-")
    if not slug:
        slug = "documento"
    return f"{slug[:80]}.pdf"


def _validate_conv_id(conversation_id: str) -> None:
    if not _SAFE_CONV_ID_RE.match(conversation_id or ""):
        raise ChatFileNotFoundError("Identificador de conversación inválido.")


def save_chat_pdf(
    base_dir: Path,
    conversation_id: str,
    pdf_bytes: bytes,
    filename: str = "documento.pdf",
) -> tuple[str, Path]:
    """Guarda un PDF generado en disco para una conversación y devuelve (file_id, path)."""
    _validate_conv_id(conversation_id)
    if not pdf_bytes or not pdf_bytes.startswith(b"%PDF-"):
        raise PDFGenerationError("El archivo generado no es un PDF válido.")

    file_id = uuid.uuid4().hex
    conv_dir = base_dir / conversation_id
    conv_dir.mkdir(parents=True, exist_ok=True)
    path = conv_dir / f"{file_id}.pdf"
    path.write_bytes(pdf_bytes)
    return file_id, path


def resolve_chat_pdf_path(base_dir: Path, conversation_id: str, file_id: str) -> Path:
    """Resuelve la ruta de un PDF guardado, validando contra path traversal."""
    _validate_conv_id(conversation_id)
    if not _SAFE_FILE_ID_RE.match(file_id or ""):
        raise ChatFileNotFoundError("Identificador de archivo inválido.")
    path = base_dir / conversation_id / f"{file_id}.pdf"
    if not path.is_file():
        raise ChatFileNotFoundError("El archivo solicitado no existe.")
    return path


def delete_conversation_files(base_dir: Path, conversation_id: str) -> None:
    """Elimina todos los archivos adjuntos asociados a una conversación."""
    if not _SAFE_CONV_ID_RE.match(conversation_id or ""):
        return
    conv_dir = base_dir / conversation_id
    if conv_dir.is_dir():
        shutil.rmtree(conv_dir, ignore_errors=True)
