import base64
import uuid
from collections.abc import Callable

from langchain_core.language_models import BaseChatModel

from app.config import Settings
from app.conversations.files import sanitize_pdf_filename, save_chat_pdf
from app.conversations.images import resolve_chat_image_path
from app.documents.pdf_generator import PDFGenerator
from app.exceptions import PDFGenerationError
from app.rag.citations import extract_citations
from app.rag.llm_utils import ainvoke_llm_text, invoke_llm_text, with_max_tokens
from app.rag.prompts import NO_EVIDENCE, build_pdf_document_messages
from app.rag.types import SourceHit


class PDFFlow:
    """Redacción, validación estricta y empaquetado de documentos PDF generados."""

    def __init__(
        self,
        get_pdf_generator: Callable[[], PDFGenerator],
        get_settings: Callable[[], Settings],
        get_default_llm: Callable[[], BaseChatModel],
    ) -> None:
        self._get_pdf_gen = get_pdf_generator
        self._get_settings = get_settings
        self._get_default_llm = get_default_llm

    def attachments_to_embedded_images(
        self, conversation_id: str | None, attachments: list[dict]
    ) -> list[dict]:
        settings = self._get_settings()
        embedded: list[dict] = []
        for att in attachments:
            mime = att.get("mime_type", "")
            if not mime.startswith("image/"):
                continue
            url = att.get("url", "")
            data_uri = ""
            if url.startswith("data:"):
                data_uri = url
            elif conversation_id and "/images/" in url:
                image_id = url.rsplit("/", 1)[-1]
                try:
                    path = resolve_chat_image_path(
                        settings.chat_images_dir, conversation_id, image_id
                    )
                    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
                    data_uri = f"data:{mime};base64,{b64}"
                except Exception:
                    data_uri = ""
            if data_uri:
                embedded.append({"data_uri": data_uri, "description": att.get("description", "")})
        return embedded

    def generate_pdf_markdown(
        self,
        question: str,
        context: str | None,
        history: list[tuple[str, str]] | None = None,
        strict_mode: bool = False,
        llm: BaseChatModel | None = None,
    ) -> str:
        settings = self._get_settings()
        active_llm = with_max_tokens(llm or self._get_default_llm(), settings.pdf_max_output_tokens)
        msgs = build_pdf_document_messages(
            question, context=context, history=history, strict_mode=strict_mode
        )
        text = invoke_llm_text(active_llm, msgs, coerce=False)
        if not text:
            raise PDFGenerationError(
                "El modelo devolvió una respuesta vacía al redactar el documento PDF."
            )
        return text

    async def agenerate_pdf_markdown(
        self,
        question: str,
        context: str | None,
        history: list[tuple[str, str]] | None = None,
        strict_mode: bool = False,
        llm: BaseChatModel | None = None,
    ) -> str:
        settings = self._get_settings()
        active_llm = with_max_tokens(llm or self._get_default_llm(), settings.pdf_max_output_tokens)
        msgs = build_pdf_document_messages(
            question, context=context, history=history, strict_mode=strict_mode
        )
        text = await ainvoke_llm_text(active_llm, msgs, coerce=False)
        if not text:
            raise PDFGenerationError(
                "El modelo devolvió una respuesta vacía al redactar el documento PDF."
            )
        return text

    def finalize_pdf_attachment(
        self,
        pdf_bytes: bytes,
        title: str,
        conversation_id: str | None,
    ) -> tuple[str, dict]:
        settings = self._get_settings()
        filename = sanitize_pdf_filename(title)
        if conversation_id:
            file_id, _ = save_chat_pdf(
                settings.chat_files_dir, conversation_id, pdf_bytes, filename
            )
            url = f"/conversations/{conversation_id}/files/{file_id}"
        else:
            file_id = uuid.uuid4().hex
            b64 = base64.b64encode(pdf_bytes).decode("ascii")
            url = f"data:application/pdf;base64,{b64}"
        att = {
            "id": file_id,
            "mime_type": "application/pdf",
            "filename": filename,
            "url": url,
            "description": title,
        }
        confirmation = f"Listo, generé el PDF **{title}**."
        return confirmation, att

    @staticmethod
    def validate_strict_pdf_citations(raw_md: str, hits: list[SourceHit]) -> str | None:
        """Valida respaldo estricto sin alterar indentación de código ni índices de arreglos."""
        text = (raw_md or "").strip()
        if not text or NO_EVIDENCE in text:
            return "model_refused"
        cited = [c for c in extract_citations(text) if 1 <= c <= len(hits)]
        if not cited:
            return "no_citations"
        return None
