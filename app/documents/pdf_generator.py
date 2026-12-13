import asyncio
import concurrent.futures
import html
import json
import re
from pathlib import Path
from typing import Any

from playwright.async_api import async_playwright

from app.exceptions import PDFGenerationError

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"

# Captura bloques de código fenced, código inline y LaTeX para no alterar índices ahí dentro.
_PROTECTED_SEGMENT_RE = re.compile(
    r"(```[\s\S]*?```|`[^`\n]+`|\$\$[\s\S]*?\$\$|\$[^$\n]+\$)"
)
_CITATION_MARKER_RE = re.compile(r"\s*\[\d+(?:\s*,\s*\d+)*\]")
_HEADING_1_RE = re.compile(r"^\s*#\s+(.+?)\s*$", re.MULTILINE)


def strip_citation_markers(markdown_text: str) -> str:
    """Elimina marcadores de cita [1] en prosa, preservando bloques de código y fórmulas LaTeX."""
    if not markdown_text:
        return ""
    parts = _PROTECTED_SEGMENT_RE.split(markdown_text)
    cleaned: list[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            cleaned.append(part)
        else:
            cleaned.append(_CITATION_MARKER_RE.sub("", part))
    return "".join(cleaned)


def extract_document_title(markdown_text: str, fallback: str = "Documento técnico") -> str:
    """Extrae el primer título H1 del Markdown o usa un fallback limpio."""
    m = _HEADING_1_RE.search(markdown_text or "")
    if m:
        title = m.group(1).strip()
        if title:
            return title
    clean_fallback = (fallback or "").strip()
    return clean_fallback[:120] if clean_fallback else "Documento técnico"


def _read_asset(name: str) -> str:
    path = _ASSETS_DIR / name
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8")


def build_pdf_html(
    markdown_text: str,
    title: str,
    embedded_images: list[dict[str, Any]] | None = None,
) -> str:
    """Construye el HTML autocontenido con KaTeX y marked locales para compilar a PDF."""
    katex_css = _read_asset("katex.min.css")
    katex_js = _read_asset("katex.min.js")
    marked_js = _read_asset("marked.min.js")
    marked_katex_js = _read_asset("marked-katex.umd.js")
    assets_base_uri = _ASSETS_DIR.as_uri().rstrip("/") + "/"

    images_html = ""
    if embedded_images:
        figures: list[str] = []
        for img in embedded_images:
            data_uri = img.get("data_uri") or ""
            if not data_uri:
                continue
            caption = html.escape(str(img.get("description") or "Diagrama generado"))
            figures.append(
                f'<figure class="diagram-figure">'
                f'<img src="{html.escape(data_uri)}" alt="{caption}">'
                f"<figcaption>{caption}</figcaption>"
                f"</figure>"
            )
        if figures:
            images_html = (
                '<section class="diagrams-section">'
                "<h2>Diagramas</h2>"
                + "".join(figures)
                + "</section>"
            )

    md_json = (
        json.dumps(markdown_text or "", ensure_ascii=False)
        .replace("<", "\\u003c")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    safe_title = html.escape(title or "Documento técnico")

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <base href="{html.escape(assets_base_uri)}">
  <title>{safe_title}</title>
  <style>{katex_css}</style>
  <style>
    @page {{
      size: A4;
      margin: 20mm 18mm 20mm 18mm;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      font-family: "Segoe UI", "Inter", system-ui, -apple-system, sans-serif;
      color: #1f2328;
      line-height: 1.58;
      font-size: 11pt;
      margin: 0;
      padding: 0;
    }}
    h1 {{
      font-size: 20pt;
      margin: 0 0 12pt 0;
      padding-bottom: 6pt;
      border-bottom: 2px solid #d0d7de;
      color: #0f172a;
      break-after: avoid;
    }}
    h2 {{
      font-size: 14pt;
      margin: 18pt 0 8pt 0;
      color: #1e293b;
      break-after: avoid;
    }}
    h3 {{
      font-size: 12pt;
      margin: 14pt 0 6pt 0;
      color: #334155;
      break-after: avoid;
    }}
    p {{ margin: 0 0 9pt 0; }}
    ul, ol {{ margin: 0 0 10pt 0; padding-left: 18pt; }}
    li {{ margin-bottom: 3pt; }}
    code {{
      font-family: "Cascadia Code", "Consolas", monospace;
      font-size: 9.5pt;
      background: #f1f5f9;
      padding: 1pt 3pt;
      border-radius: 3pt;
    }}
    pre {{
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      border-radius: 5pt;
      padding: 10pt 12pt;
      overflow-x: auto;
      white-space: pre-wrap;
      word-break: break-word;
      break-inside: avoid;
      margin: 10pt 0;
    }}
    pre code {{
      background: transparent;
      padding: 0;
      font-size: 9pt;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      margin: 10pt 0;
      font-size: 10pt;
      break-inside: avoid;
    }}
    th, td {{
      border: 1px solid #cbd5e1;
      padding: 6pt 8pt;
      text-align: left;
      vertical-align: top;
    }}
    th {{
      background: #f1f5f9;
      font-weight: 600;
    }}
    blockquote {{
      border-left: 3px solid #64748b;
      margin: 10pt 0;
      padding: 4pt 12pt;
      color: #475569;
      background: #f8fafc;
    }}
    .katex-display {{
      margin: 10pt 0;
      overflow-x: auto;
      break-inside: avoid;
    }}
    .diagrams-section {{
      margin-top: 16pt;
    }}
    .diagram-figure {{
      margin: 10pt 0;
      text-align: center;
      break-inside: avoid;
    }}
    .diagram-figure img {{
      max-width: 100%;
      max-height: 260pt;
      border: 1px solid #e2e8f0;
      border-radius: 4pt;
      padding: 4pt;
      background: #ffffff;
    }}
    .diagram-figure figcaption {{
      font-size: 9.5pt;
      color: #475569;
      margin-top: 4pt;
    }}
  </style>
</head>
<body>
  <main id="content"></main>
  {images_html}
  <script>{katex_js}</script>
  <script>{marked_js}</script>
  <script>{marked_katex_js}</script>
  <script>
    (async function () {{
      function normalizeMathDelimiters(text) {{
        return String(text || "")
          .replace(/\\\\\\[([\\s\\S]*?)\\\\\\]/g, (_, inner) => `$$${{inner}}$$`)
          .replace(/\\\\\\((.+?)\\\\\\)/g, (_, inner) => `$${{inner}}$`);
      }}
      const md = normalizeMathDelimiters({md_json});
      const target = document.getElementById("content");
      if (typeof marked !== "undefined") {{
        if (typeof markedKatex === "function") {{
          marked.use(markedKatex({{ throwOnError: false, nonStandard: true }}));
        }}
        const tpl = document.createElement("template");
        tpl.innerHTML = marked.parse(md);
        tpl.content.querySelectorAll("script, iframe, object, embed").forEach((el) => el.remove());
        tpl.content.querySelectorAll("*").forEach((el) => {{
          for (const attr of Array.from(el.attributes)) {{
            if (attr.name.toLowerCase().startsWith("on")) {{
              el.removeAttribute(attr.name);
            }}
          }}
        }});
        target.appendChild(tpl.content);
      }} else {{
        target.textContent = md;
      }}
      if (document.fonts && document.fonts.ready) {{
        await document.fonts.ready;
      }}
      window.__PDF_READY__ = true;
    }})();
  </script>
</body>
</html>"""


class PDFGenerator:
    """Compila documentos Markdown + KaTeX + diagramas a bytes PDF mediante Playwright."""

    async def compile_markdown_to_pdf(
        self,
        markdown_text: str,
        title: str,
        embedded_images: list[dict[str, Any]] | None = None,
    ) -> bytes:
        if not (markdown_text or "").strip():
            raise PDFGenerationError("No hay contenido para generar el documento PDF.")
        html_doc = build_pdf_html(markdown_text, title, embedded_images=embedded_images)
        try:
            async with async_playwright() as p:
                browser = await p.chromium.launch(headless=True)
                try:
                    page = await browser.new_page()
                    assets_prefix = _ASSETS_DIR.as_uri().rstrip("/") + "/"

                    async def _restrict_requests(route):
                        req_url = route.request.url
                        if (
                            req_url == "about:blank"
                            or req_url.startswith("data:")
                            or req_url.startswith(assets_prefix)
                        ):
                            await route.continue_()
                        else:
                            await route.abort()

                    await page.route("**/*", _restrict_requests)
                    await page.set_content(html_doc, wait_until="load")
                    await page.wait_for_function("window.__PDF_READY__ === true", timeout=15000)
                    pdf_bytes = await page.pdf(
                        format="A4",
                        print_background=True,
                        display_header_footer=True,
                        header_template="<div></div>",
                        footer_template=(
                            '<div style="font-size:9px;color:#64748b;width:100%;'
                            'text-align:right;padding-right:18mm;">'
                            '<span class="pageNumber"></span> / <span class="totalPages"></span>'
                            "</div>"
                        ),
                    )
                    return pdf_bytes
                finally:
                    await browser.close()
        except PDFGenerationError:
            raise
        except Exception as exc:
            msg = str(exc)
            if "Executable doesn't exist" in msg or "playwright install" in msg:
                raise PDFGenerationError(
                    "Falta instalar Chromium para generar PDFs. "
                    "Ejecutá: uv run playwright install chromium"
                ) from exc
            raise PDFGenerationError(f"No se pudo generar el PDF: {msg}") from exc

    def compile_markdown_to_pdf_sync(
        self,
        markdown_text: str,
        title: str,
        embedded_images: list[dict[str, Any]] | None = None,
    ) -> bytes:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(
                self.compile_markdown_to_pdf(markdown_text, title, embedded_images=embedded_images)
            )
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(
                asyncio.run,
                self.compile_markdown_to_pdf(markdown_text, title, embedded_images=embedded_images),
            ).result()
