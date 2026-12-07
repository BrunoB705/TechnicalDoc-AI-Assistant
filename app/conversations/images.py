import base64
import binascii
import re
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path

from app.exceptions import ImageNotFoundError, ImageTooLargeError, InvalidImageError

ALLOWED_IMAGE_MIMES: dict[str, str] = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/webp": "webp",
    "image/gif": "gif",
}

EXT_TO_MIME: dict[str, str] = {ext: mime for mime, ext in ALLOWED_IMAGE_MIMES.items()}

_SAFE_CONV_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_SAFE_IMAGE_ID_RE = re.compile(r"^[a-f0-9]{32}$")
_DATA_URI_RE = re.compile(r"^data:([^;]+);base64,(.+)$", re.DOTALL)


@dataclass
class ValidatedImage:
    data: bytes
    mime_type: str
    ext: str
    filename: str
    data_uri: str


def _matches_magic_bytes(data: bytes, mime_type: str) -> bool:
    if mime_type == "image/png":
        return data.startswith(b"\x89PNG\r\n\x1a\n")
    if mime_type == "image/jpeg":
        return data.startswith(b"\xff\xd8\xff")
    if mime_type == "image/gif":
        return data.startswith((b"GIF87a", b"GIF89a"))
    if mime_type == "image/webp":
        return len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP"
    return False


def validate_and_decode_image(
    data_base64: str,
    mime_type: str,
    filename: str | None = None,
    max_mb: int = 4,
) -> ValidatedImage:
    """Valida MIME, decodifica base64, verifica firma de bytes y límite de tamaño."""
    clean_mime = (mime_type or "").strip().lower()
    if clean_mime == "image/jpg":
        clean_mime = "image/jpeg"
    if clean_mime not in ALLOWED_IMAGE_MIMES:
        raise InvalidImageError(
            f"Formato de imagen no soportado: '{mime_type}'. Permitidos: PNG, JPEG, WEBP o GIF."
        )

    raw_b64 = (data_base64 or "").strip()
    m = _DATA_URI_RE.match(raw_b64)
    if m:
        uri_mime = m.group(1).strip().lower()
        if uri_mime == "image/jpg":
            uri_mime = "image/jpeg"
        if uri_mime != clean_mime:
            raise InvalidImageError("El tipo MIME de la data URI no coincide con mime_type.")
        raw_b64 = m.group(2).strip()

    if not raw_b64:
        raise InvalidImageError("La imagen está vacía.")

    try:
        data = base64.b64decode(raw_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise InvalidImageError("Contenido base64 inválido para la imagen.") from exc

    if not data:
        raise InvalidImageError("La imagen decodificada está vacía.")

    max_bytes = max_mb * 1024 * 1024
    if len(data) > max_bytes:
        raise ImageTooLargeError(f"La imagen supera el máximo permitido de {max_mb} MB.")

    if not _matches_magic_bytes(data, clean_mime):
        raise InvalidImageError(
            f"Los bytes de la imagen no corresponden al formato declarado ({clean_mime})."
        )

    ext = ALLOWED_IMAGE_MIMES[clean_mime]
    safe_name = Path(filename).name if filename and filename.strip() else f"imagen.{ext}"
    canonical_b64 = base64.b64encode(data).decode("ascii")
    return ValidatedImage(
        data=data,
        mime_type=clean_mime,
        ext=ext,
        filename=safe_name[:255],
        data_uri=f"data:{clean_mime};base64,{canonical_b64}",
    )


def _validate_conversation_dir(images_dir: Path, conversation_id: str) -> Path:
    if not _SAFE_CONV_ID_RE.match(conversation_id):
        raise ImageNotFoundError("Identificador de conversación inválido.")
    root = images_dir.resolve()
    conv_dir = (root / conversation_id).resolve()
    if conv_dir.parent != root:
        raise ImageNotFoundError("Ruta de conversación inválida.")
    return conv_dir


def save_chat_image(
    images_dir: Path, conversation_id: str, image: ValidatedImage
) -> tuple[str, Path]:
    """Guarda la imagen validada bajo `<images_dir>/<conversation_id>/<image_id>.<ext>`."""
    conv_dir = _validate_conversation_dir(images_dir, conversation_id)
    conv_dir.mkdir(parents=True, exist_ok=True)
    image_id = uuid.uuid4().hex
    target = (conv_dir / f"{image_id}.{image.ext}").resolve()
    if target.parent != conv_dir:
        raise ImageNotFoundError("Ruta de imagen inválida.")
    target.write_bytes(image.data)
    return image_id, target


def resolve_chat_image_path(images_dir: Path, conversation_id: str, image_id: str) -> Path:
    """Resuelve de forma segura la ruta de una imagen guardada para una conversación."""
    conv_dir = _validate_conversation_dir(images_dir, conversation_id)
    if not _SAFE_IMAGE_ID_RE.match(image_id):
        raise ImageNotFoundError("Identificador de imagen inválido.")
    if not conv_dir.is_dir():
        raise ImageNotFoundError(f"No existe la imagen '{image_id}'.")

    for ext in ALLOWED_IMAGE_MIMES.values():
        candidate = (conv_dir / f"{image_id}.{ext}").resolve()
        if candidate.parent == conv_dir and candidate.is_file():
            return candidate
    raise ImageNotFoundError(f"No existe la imagen '{image_id}'.")


def delete_conversation_images(images_dir: Path, conversation_id: str) -> None:
    """Elimina el directorio de imágenes asociado a una conversación."""
    if not _SAFE_CONV_ID_RE.match(conversation_id):
        return
    root = images_dir.resolve()
    conv_dir = (root / conversation_id).resolve()
    if conv_dir.parent == root and conv_dir.is_dir():
        shutil.rmtree(conv_dir, ignore_errors=True)
