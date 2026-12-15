"""Generador híbrido de ejercicios inéditos basados en la Knowledge Base."""

from __future__ import annotations

import json
import random
import re
from collections.abc import Callable
from dataclasses import dataclass

MAX_EXERCISES_PER_BATCH = 10
DEFAULT_GUIDE_COUNT = 3
DEFAULT_DEDUP_THRESHOLD = 0.85
MAX_DEDUP_RETRIES = 2

_COUNT_EXPLICIT_RE = re.compile(
    r"\b(\d+)\s*(?:ejercicios?|problemas?|consignas?|ítems?|items?|preguntas?)\b",
    re.IGNORECASE,
)
_GUIDE_KEYWORDS_RE = re.compile(
    r"\b(?:gu[ií]a|tanda|lista|bater[ií]a|varios|pr[aá]ctica\s+completa|ejercicios|problemas)\b",
    re.IGNORECASE,
)
_SINGLE_KEYWORDS_RE = re.compile(
    r"\b(?:un|uno|una)\s+(?:ejercicio|problema|consigna)\b",
    re.IGNORECASE,
)
_TOKEN_RE = re.compile(r"[a-z0-9áéíóúüñ]+", re.IGNORECASE)

_VARIATION_ANGLES = [
    "valor negativo con parte fraccionaria",
    "caso límite o borde del estándar",
    "conversión inversa (del formato final al dato original)",
    "comparación entre dos representaciones o casos",
    "escenario aplicado con restricción de bits/tamaño",
    "detección de error o desbordamiento (overflow/underflow)",
    "operación combinada en dos pasos",
    "análisis de caso con entradas mixtas",
]


@dataclass
class GeneratedExercise:
    title: str
    topic: str
    statement: str
    solution: str = ""


def extract_requested_count(
    question: str,
    default: int = 1,
    guide_default: int = DEFAULT_GUIDE_COUNT,
    max_count: int = MAX_EXERCISES_PER_BATCH,
) -> int:
    """Infiere cuántos ejercicios generar a partir del pedido del usuario."""
    text = (question or "").strip()
    if not text:
        return default

    match = _COUNT_EXPLICIT_RE.search(text)
    if match:
        requested = int(match.group(1))
        return max(1, min(requested, max_count))

    if _SINGLE_KEYWORDS_RE.search(text):
        return 1

    if _GUIDE_KEYWORDS_RE.search(text):
        return max(1, min(guide_default, max_count))

    return default


def build_variation_seeds(count: int, rng: random.Random | None = None) -> list[str]:
    """Genera semillas de variación numéricas y estructurales distintas por ítem."""
    r = rng or random.Random()
    angles = list(_VARIATION_ANGLES)
    r.shuffle(angles)

    seeds: list[str] = []
    used_numbers: set[int] = set()
    for i in range(max(1, count)):
        n = r.randint(13, 497)
        while n in used_numbers:
            n = r.randint(13, 497)
        used_numbers.add(n)
        frac = r.choice([0.125, 0.25, 0.375, 0.625, 0.75, 0.875])
        sign = r.choice(["-", "+"])
        angle = angles[i % len(angles)]
        seeds.append(
            f"enfoque '{angle}', magnitud de referencia {sign}{n + frac:g} "
            f"(adaptar al tema si no es numérico; no usar ejemplos de la KB)"
        )
    return seeds


def _extract_json_payload(raw_text: str) -> str | None:
    text = (raw_text or "").strip()
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fenced:
        return fenced.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return None


def parse_generated_exercises(raw_text: str) -> list[GeneratedExercise]:
    """Parsea la salida JSON estructurada del LLM de manera tolerante."""
    payload = _extract_json_payload(raw_text)
    if not payload:
        return []
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return []

    raw_items = data.get("exercises") if isinstance(data, dict) else None
    if not isinstance(raw_items, list):
        return []

    exercises: list[GeneratedExercise] = []
    for idx, item in enumerate(raw_items, start=1):
        if not isinstance(item, dict):
            continue
        statement = str(item.get("statement") or "").strip()
        if not statement:
            continue
        title = str(item.get("title") or f"Ejercicio {idx}").strip()
        topic = str(item.get("topic") or "General").strip()
        exercises.append(GeneratedExercise(title=title, topic=topic, statement=statement))
    return exercises


def _token_jaccard(a: str, b: str) -> float:
    ta = set(_TOKEN_RE.findall(a.lower()))
    tb = set(_TOKEN_RE.findall(b.lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def is_duplicate_exercise(
    statement: str,
    vector_score_fn: Callable[[str], float] | None,
    seen_statements: list[str],
    threshold: float = DEFAULT_DEDUP_THRESHOLD,
) -> bool:
    """Devuelve True si el enunciado es un calco de la KB o de un ejercicio ya generado."""
    clean = (statement or "").strip()
    if not clean:
        return True

    for prev in seen_statements:
        if _token_jaccard(clean, prev) >= 0.80:
            return True

    if vector_score_fn is not None:
        try:
            max_score = float(vector_score_fn(clean))
        except Exception:
            max_score = 0.0
        if max_score >= threshold:
            return True

    return False


def format_exercises_chat(exercises: list[GeneratedExercise]) -> str:
    """Formatea los ejercicios para el chat con enunciado visible y solución desplegable."""
    blocks: list[str] = []
    single = len(exercises) == 1
    for idx, ex in enumerate(exercises, start=1):
        heading = f"### {ex.title}" if single else f"### Ejercicio {idx}: {ex.title}"
        solution_text = ex.solution.strip() or "_Solución no disponible._"
        block = (
            f"{heading}\n\n"
            f"{ex.statement.strip()}\n\n"
            f"<details class=\"exercise-solution\">\n"
            f"<summary>Ver solución</summary>\n\n"
            f"{solution_text}\n\n"
            f"</details>"
        )
        blocks.append(block)
    return "\n\n---\n\n".join(blocks)


def format_exercises_pdf(exercises: list[GeneratedExercise], title: str) -> str:
    """Formatea los ejercicios para PDF con Enunciados primero y Soluciones al final."""
    safe_title = (title or "Guía de Ejercicios").strip()
    enunciados: list[str] = []
    soluciones: list[str] = []
    for idx, ex in enumerate(exercises, start=1):
        enunciados.append(f"### Ejercicio {idx}: {ex.title}\n\n{ex.statement.strip()}")
        sol_text = ex.solution.strip() or "_Solución no disponible._"
        soluciones.append(f"### Solución {idx}: {ex.title}\n\n{sol_text}")

    return (
        f"# {safe_title}\n\n"
        f"## Enunciados\n\n"
        + "\n\n".join(enunciados)
        + "\n\n---\n\n"
        + "## Soluciones\n\n"
        + "\n\n".join(soluciones)
    )
