import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


def clean_for_number_search(text: str) -> str:
    """Limpia menciones a estándares o tamaños de bits para no confundirlos con operandos."""
    cleaned = re.sub(r"\bieee[- ]?754\b", " ", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(?:ca2|ca1|c2|c1)\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b\d+\s*bits?\b", " ", cleaned, flags=re.IGNORECASE)
    return cleaned


@dataclass
class ToolResult:
    """Resultado estructurado de la ejecución de una herramienta determinista."""

    success: bool
    output: str
    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


class BaseTool(ABC):
    """Interfaz abstracta para herramientas deterministas del asistente."""

    name: str
    description: str
    domain: str = "universal"

    @abstractmethod
    def run(self, **kwargs: Any) -> ToolResult:
        """Ejecuta la herramienta con validación estricta de parámetros."""
        raise NotImplementedError

    def match_and_run(self, question: str) -> tuple[str, ToolResult] | None:
        """Detecta si la pregunta dispara esta herramienta y retorna (encabezado, ToolResult)."""
        return None
