import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from app.documents.pdf_generator import (
    PDFGenerator,
    build_pdf_html,
    extract_document_title,
    strip_citation_markers,
)
from app.exceptions import PDFGenerationError


def test_strip_citation_markers_preserves_code_and_math():
    md = (
        "La memoria caché reduce la latencia [1][2].\n\n"
        "```python\narr[1] = arr[2] + 1\n```\n\n"
        "En matemática: $a[1] + b[2]$ y fuera de código [3].\n"
    )
    cleaned = strip_citation_markers(md)
    assert "[1]" not in cleaned.splitlines()[0]
    assert "[2]" not in cleaned.splitlines()[0]
    assert "arr[1] = arr[2] + 1" in cleaned
    assert "$a[1] + b[2]$" in cleaned
    assert "[3]" not in cleaned.splitlines()[-1]


def test_extract_document_title():
    assert extract_document_title("# Memoria Caché\n\nContenido", "fallback") == "Memoria Caché"
    assert extract_document_title("Sin título", "Resumen de Caché") == "Resumen de Caché"


def test_build_pdf_html_embeds_local_assets_and_images():
    html = build_pdf_html(
        "# Título\n\n$x^2$",
        "Título",
        embedded_images=[{"data_uri": "data:image/png;base64,AAA", "description": "Circuito"}],
    )
    assert "data:image/png;base64,AAA" in html
    assert "katex" in html.lower()
    assert "https://cdn.jsdelivr.net" not in html
    assert "nonStandard: true" in html


def test_build_pdf_html_escapes_script_breakout():
    html = build_pdf_html("```html\n<script>alert(1)</script>\n```", "XSS")
    assert "</script>\n```" not in html
    assert "\\u003c/script>" in html


def test_compile_markdown_to_pdf_missing_browser_raises():
    gen = PDFGenerator()
    with patch("app.documents.pdf_generator.async_playwright") as mock_pw:
        cm = AsyncMock()
        cm.__aenter__.return_value.chromium.launch = AsyncMock(
            side_effect=RuntimeError("Executable doesn't exist")
        )
        mock_pw.return_value = cm
        with pytest.raises(PDFGenerationError, match="playwright install chromium"):
            asyncio.run(gen.compile_markdown_to_pdf("# Hola", "Hola"))


def test_compile_markdown_to_pdf_empty_content_raises():
    gen = PDFGenerator()
    with pytest.raises(PDFGenerationError, match="vacío|contenido"):
        asyncio.run(gen.compile_markdown_to_pdf("   \n  ", "Vacío"))
