import asyncio
import json
import random
from types import SimpleNamespace

from app.api.schemas import QueryRequest
from app.rag.exercise_generator import (
    GeneratedExercise,
    agenerate_exercises_pipeline,
    build_variation_seeds,
    extract_requested_count,
    format_exercises_chat,
    format_exercises_pdf,
    generate_exercises_pipeline,
    is_duplicate_exercise,
    parse_generated_exercises,
)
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


def test_extract_requested_count():
    assert extract_requested_count("Generame un ejercicio de IEEE 754") == 1
    assert extract_requested_count("Armame una guía de 5 ejercicios de binario") == 5
    assert extract_requested_count("Dame una tanda de ejercicios para practicar") == 3
    assert extract_requested_count("Generame 50 ejercicios de circuitos") == 10
    assert extract_requested_count("Necesito 0 ejercicios") == 1


def test_build_variation_seeds_are_distinct():
    rng = random.Random(42)
    seeds = build_variation_seeds(4, rng=rng)
    assert len(seeds) == 4
    assert len(set(seeds)) == 4


def test_parse_generated_exercises_handles_markdown_fences():
    raw = """Aquí tenés los ejercicios solicitados:
```json
{
  "exercises": [
    {
      "title": "Conversión IEEE 754",
      "topic": "Punto flotante",
      "statement": "Convertí el número $-19.375_{10}$ a IEEE 754 simple precisión."
    }
  ]
}
```
"""
    items = parse_generated_exercises(raw)
    assert len(items) == 1
    assert items[0].title == "Conversión IEEE 754"
    assert items[0].topic == "Punto flotante"
    assert "-19.375" in items[0].statement


def test_parse_generated_exercises_returns_empty_on_invalid_json():
    assert parse_generated_exercises("texto sin json válido") == []


def test_is_duplicate_exercise_detects_vector_and_session_duplicates():
    # Duplicado por score vectorial alto contra la KB
    assert is_duplicate_exercise(
        "Convertir 101.5 a IEEE 754",
        vector_score_fn=lambda _s: 0.91,
        seen_statements=[],
        threshold=0.85,
    )
    # Nuevo (score bajo y no visto antes)
    assert not is_duplicate_exercise(
        "Convertir -43.625 a IEEE 754",
        vector_score_fn=lambda _s: 0.62,
        seen_statements=["Convertir 12.25 a binario puro"],
        threshold=0.85,
    )
    # Duplicado por sesión (ya generado en el historial)
    assert is_duplicate_exercise(
        "Convertí el número -43.625 a IEEE 754 simple precisión",
        vector_score_fn=lambda _s: 0.40,
        seen_statements=["Convertí el número -43.625 a IEEE 754 simple precisión."],
        threshold=0.85,
    )


def test_format_exercises_chat_and_pdf():
    exercises = [
        GeneratedExercise(
            title="Complemento a 2",
            topic="Enteros con signo",
            statement="Representá $-37_{10}$ en complemento a 2 de 8 bits.",
            solution="Paso 1: $37_{10} = 00100101_2$. Resultado: $11011011_2$ [1].",
        ),
        GeneratedExercise(
            title="Suma binaria",
            topic="Aritmética",
            statement="Sumá $1101_2 + 0111_2$ e indicá si hay acarreo.",
            solution="El resultado es $10100_2$ con acarreo de salida $1$ [2].",
        ),
    ]
    chat_md = format_exercises_chat(exercises)
    assert "<details" in chat_md
    assert "<summary>Ver solución</summary>" in chat_md
    assert "Complemento a 2" in chat_md
    assert "11011011_2" in chat_md

    pdf_md = format_exercises_pdf(exercises, title="Guía de Práctica: Enteros")
    assert pdf_md.startswith("# Guía de Práctica: Enteros")
    assert "## Enunciados" in pdf_md
    assert "## Soluciones" in pdf_md
    assert pdf_md.index("## Enunciados") < pdf_md.index("## Soluciones")
    assert "<details" not in pdf_md


class _FakeLLM:
    def __init__(self, responses: list[str]):
        self._responses = list(responses)
        self.calls: list[list] = []

    def invoke(self, messages):
        self.calls.append(messages)
        content = self._responses.pop(0) if self._responses else ""
        return SimpleNamespace(content=content)

    async def ainvoke(self, messages):
        return self.invoke(messages)


def test_generate_exercises_pipeline_regenerates_duplicate_item():
    dup_json = json.dumps(
        {
            "exercises": [
                {
                    "title": "Copia KB",
                    "topic": "IEEE 754",
                    "statement": "Convertir 101.0 a IEEE 754",
                }
            ]
        }
    )
    fresh_json = json.dumps(
        {
            "exercises": [
                {
                    "title": "Conversión nueva",
                    "topic": "IEEE 754",
                    "statement": "Convertir -47.625 a IEEE 754 simple precisión",
                }
            ]
        }
    )
    solution_text = "Signo=1, Exponente=132, Mantisa=... [1]"

    llm = _FakeLLM([dup_json, fresh_json, solution_text])

    def fake_score(stmt: str) -> float:
        return 0.93 if "101.0" in stmt else 0.52

    exercises = generate_exercises_pipeline(
        question="Generame un ejercicio de IEEE 754",
        context="[1] Estándar IEEE 754 simple precisión: 1 bit signo, 8 exponente, 23 mantisa.",
        llm=llm,
        vector_score_fn=fake_score,
        previous_statements=[],
        max_retries=2,
    )

    assert len(exercises) == 1
    assert "-47.625" in exercises[0].statement
    assert "Signo=1" in exercises[0].solution


def test_generate_exercises_pipeline_uses_tool_solver_output():
    fresh_json = json.dumps(
        {
            "exercises": [
                {
                    "title": "Enteros C2",
                    "topic": "Complemento a 2",
                    "statement": "Representá -29 en complemento a 2 de 8 bits.",
                }
            ]
        }
    )
    llm = _FakeLLM([fresh_json, "Resultado verificado: 11100011_2 [1]"])

    tool_calls: list[str] = []

    def fake_tool_solver(statement: str) -> str | None:
        tool_calls.append(statement)
        return "C2(8 bits) de -29 = 11100011"

    exercises = asyncio.run(
        agenerate_exercises_pipeline(
            question="Generame un ejercicio de complemento a 2",
            context="[1] Complemento a 2 de 8 bits.",
            llm=llm,
            vector_score_fn=lambda _s: 0.4,
            tool_solver_fn=fake_tool_solver,
        )
    )

    assert len(exercises) == 1
    assert len(tool_calls) == 1
    assert "11100011" in llm.calls[-1][-1].content
    assert "11100011_2" in exercises[0].solution


