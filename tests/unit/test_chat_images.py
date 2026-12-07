import base64

import pytest

from app.conversations.images import (
    delete_conversation_images,
    resolve_chat_image_path,
    save_chat_image,
    validate_and_decode_image,
)
from app.exceptions import ImageNotFoundError, ImageTooLargeError, InvalidImageError

# 1x1 PNG válido mínimo
VALID_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
    b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
)
VALID_WEBP = b"RIFF\x10\x00\x00\x00WEBPVP8 \x04\x00\x00\x00\x00\x00\x00\x00"


def test_validate_png_and_data_uri_prefix():
    raw_b64 = base64.b64encode(VALID_PNG).decode("ascii")
    img = validate_and_decode_image(f"data:image/png;base64,{raw_b64}", "image/png", "captura.png")
    assert img.mime_type == "image/png"
    assert img.ext == "png"
    assert img.data == VALID_PNG
    assert img.data_uri == f"data:image/png;base64,{raw_b64}"
    assert img.filename == "captura.png"


def test_validate_rejects_invalid_base64_and_spoofed_magic_bytes():
    with pytest.raises(InvalidImageError):
        validate_and_decode_image("!!!no-es-base64!!!", "image/png")

    fake_b64 = base64.b64encode(b"esto es texto plano").decode("ascii")
    with pytest.raises(InvalidImageError):
        validate_and_decode_image(fake_b64, "image/png")

    with pytest.raises(InvalidImageError):
        validate_and_decode_image(base64.b64encode(VALID_PNG).decode("ascii"), "image/svg+xml")


def test_validate_rejects_oversized_image():
    big_png = VALID_PNG + b"\x00" * (1024 * 1024 + 10)
    b64 = base64.b64encode(big_png).decode("ascii")
    with pytest.raises(ImageTooLargeError):
        validate_and_decode_image(b64, "image/png", max_mb=1)


def test_save_resolve_delete_and_block_path_traversal(tmp_path):
    img = validate_and_decode_image(base64.b64encode(VALID_WEBP).decode("ascii"), "image/webp")
    image_id, saved = save_chat_image(tmp_path, "conv123", img)
    assert saved.exists()
    assert resolve_chat_image_path(tmp_path, "conv123", image_id) == saved

    with pytest.raises(ImageNotFoundError):
        resolve_chat_image_path(tmp_path, "conv123", "../.env")
    with pytest.raises(ImageNotFoundError):
        resolve_chat_image_path(tmp_path, "../other", image_id)

    delete_conversation_images(tmp_path, "conv123")
    assert not saved.exists()
    assert not (tmp_path / "conv123").exists()
