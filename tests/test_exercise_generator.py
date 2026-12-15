from app.api.schemas import QueryRequest
from app.rag.prompts import build_professor_system_prompt


def test_query_request_accepts_generate_mode():
    req = QueryRequest(
        question="Generame un ejercicio de IEEE 754",
        pedagogical_mode="generate",
    )
    assert req.pedagogical_mode == "generate"


def test_professor_prompt_generate_mode_forbids_copying():
    prompt = build_professor_system_prompt(mode="generate", strict_mode=True)
    assert "MODO GENERAR" in prompt
    assert "<details>" in prompt
    assert "inédito" in prompt.lower() or "nuevos" in prompt.lower()
