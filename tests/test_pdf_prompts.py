from app.api.schemas import QueryRequest
from app.rag.prompts import (
    build_pdf_document_messages,
    detect_pdf_intent,
)


def test_query_request_generate_pdf_default_false():
    req = QueryRequest(question="Resumen de caché")
    assert req.generate_pdf is False
    req2 = QueryRequest(question="Resumen de caché", generate_pdf=True)
    assert req2.generate_pdf is True


def test_detect_pdf_intent():
    assert detect_pdf_intent("Resumen de caché", explicit_flag=True) is True
    assert detect_pdf_intent("Generame un PDF con el resumen de caché") is True
    assert detect_pdf_intent("Haceme un pdf sobre IEEE 754") is True
    assert detect_pdf_intent("Creá un documento PDF de compuertas lógicas") is True
    assert detect_pdf_intent("¿Cómo puedo leer un archivo PDF en Python?") is False
    assert detect_pdf_intent("¿Cómo puedo generar un PDF en Python?") is False
    assert detect_pdf_intent("¿Cómo crear un PDF con ReportLab?") is False
    assert detect_pdf_intent("Generame un resumen completo de memoria caché en PDF") is True
    assert detect_pdf_intent("¿Qué es un PDF?") is False
    assert detect_pdf_intent("Explicame la memoria caché") is False


def test_build_pdf_document_messages_omits_sources_instruction():
    msgs = build_pdf_document_messages("Resumen de caché", context=None, strict_mode=False)
    sys_text = str(msgs[0].content).lower()
    assert "fuentes" in sys_text
    assert "no incluyas" in sys_text
    assert "resumen de caché" in str(msgs[-1].content).lower()
