import base64

from fastapi.testclient import TestClient

from app.conversations.images import save_chat_image, validate_and_decode_image
from app.conversations.service import ConversationService
from app.dependencies import get_conversation_service
from app.main import create_app

VALID_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
    b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
)


def test_record_turn_persists_attachments_and_injects_description_in_history(settings):
    svc = ConversationService(settings)
    conv = svc.create_conversation(kb_id="general")
    att = {
        "id": "a" * 32,
        "mime_type": "image/png",
        "filename": "ej1.png",
        "url": f"/conversations/{conv.id}/images/{'a' * 32}",
        "description": "Circuito con compuerta NAND y entradas A=1, B=0",
    }
    svc.record_turn(
        conv.id,
        question="",
        answer="La salida es 1.",
        grounded=True,
        kb_id="general",
        attachments=[att],
    )

    detail = svc.get_conversation(conv.id)
    assert detail.title == "Consulta con imagen"
    assert detail.messages[0].attachments == [att]

    history = svc.get_recent_history(conv.id)
    assert history[0][0] == "user"
    assert "[Imagen adjunta: Circuito con compuerta NAND y entradas A=1, B=0]" in history[0][1]


def test_get_image_endpoint_serves_image_and_blocks_cross_conversation(settings, tmp_path):
    s = settings.model_copy(update={"chat_images_dir": tmp_path / "chat_images"})
    svc = ConversationService(s)
    c1 = svc.create_conversation(kb_id="general")
    c2 = svc.create_conversation(kb_id="general")

    img = validate_and_decode_image(base64.b64encode(VALID_PNG).decode("ascii"), "image/png")
    image_id, path = save_chat_image(s.chat_images_dir, c1.id, img)
    assert path.exists()

    app = create_app()
    app.dependency_overrides[get_conversation_service] = lambda: svc
    client = TestClient(app)

    r_ok = client.get(f"/conversations/{c1.id}/images/{image_id}")
    assert r_ok.status_code == 200
    assert r_ok.content == VALID_PNG
    assert r_ok.headers["content-type"] == "image/png"
    assert "max-age=86400" in r_ok.headers.get("cache-control", "")

    r_cross = client.get(f"/conversations/{c2.id}/images/{image_id}")
    assert r_cross.status_code == 404

    r_del = client.delete(f"/conversations/{c1.id}")
    assert r_del.status_code == 204
    assert not path.exists()


def test_record_turn_persists_assistant_attachments(settings):
    svc = ConversationService(settings)
    conv = svc.create_conversation(kb_id="general")
    bot_att = {
        "id": "b" * 32,
        "mime_type": "image/png",
        "filename": "circuito.png",
        "url": f"/conversations/{conv.id}/images/{'b' * 32}",
        "description": "Circuito AND",
    }
    svc.record_turn(
        conv.id,
        question="Dibujame una AND",
        answer="Acá tenés el circuito.",
        grounded=True,
        kb_id="general",
        assistant_attachments=[bot_att],
    )
    detail = svc.get_conversation(conv.id)
    assert detail.messages[0].attachments == []
    assert detail.messages[1].role == "assistant"
    assert detail.messages[1].attachments == [bot_att]
