from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class ImageInput(BaseModel):
    data_base64: str = Field(min_length=1)
    mime_type: str = Field(min_length=1, max_length=64)
    filename: str | None = Field(default=None, max_length=255)


class QueryRequest(BaseModel):
    question: str = Field(default="", max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=10)
    knowledge_base_id: str | None = Field(default=None, min_length=1, max_length=64)
    conversation_id: str | None = Field(default=None, min_length=1, max_length=64)
    pedagogical_mode: Literal["auto", "explain", "solve", "hint", "check", "generate"] | None = (
        Field(
            default=None,
            description=(
                "Modo pedagógico del profesor: auto, explain, solve, hint, check, generate"
            ),
        )
    )
    strict_mode: bool | None = Field(
        default=None,
        description="Modo estricto: requiere premisas explícitas en la base de conocimiento",
    )
    llm_profile: Literal["local", "opencode"] | None = Field(
        default=None,
        description="Perfil de LLM a utilizar: local u opencode",
    )
    image: ImageInput | None = Field(
        default=None,
        description="Imagen adjunta opcional (solo disponible en perfil opencode)",
    )
    generate_pdf: bool = Field(
        default=False,
        description="Genera un documento PDF descargable a partir del pedido",
    )
    concise_mode: bool = Field(
        default=False,
        description="Respuestas cortas, concisas y sin relleno",
    )

    @model_validator(mode="after")
    def validate_question_or_image(self) -> "QueryRequest":
        if self.image is None and len(self.question.strip()) < 3:
            raise ValueError("La pregunta debe tener al menos 3 caracteres.")
        return self


class Source(BaseModel):
    id: int
    source: str
    section: str | None = None
    page: int | None = None
    snippet: str
    score: float
    knowledge_base_id: str = "general"


class MessageAttachment(BaseModel):
    id: str
    mime_type: str
    filename: str
    url: str
    description: str = ""


class QueryResponse(BaseModel):
    answer: str | None
    grounded: bool
    sources: list[Source]  # solo las fuentes citadas en la respuesta
    retrieved: list[Source] = []  # todas las recuperadas sobre el umbral
    latency_ms: int
    message: str | None = None
    reason: str | None = None
    knowledge_base_id: str = "general"
    conversation_id: str | None = None
    pedagogical_mode: str | None = None
    strict_mode: bool | None = None
    verification_data: dict[str, Any] | None = None
    attachments: list[MessageAttachment] = []


class ErrorResponse(BaseModel):
    error: str
    detail: str


class DocumentResponse(BaseModel):
    doc_id: str
    source: str
    title: str
    file_type: str
    chunks: int
    pages: int | None = None
    knowledge_base_id: str = "general"
    created_at: str = ""


class DocumentListResponse(BaseModel):
    total: int
    documents: list[DocumentResponse]


class KnowledgeBaseCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    description: str = Field(default="", max_length=300)
    id: str | None = Field(default=None, min_length=1, max_length=64)


class KnowledgeBaseResponse(BaseModel):
    id: str
    name: str
    description: str
    created_at: str
    documents: int
    chunks: int


class KnowledgeBaseListResponse(BaseModel):
    total: int
    knowledge_bases: list[KnowledgeBaseResponse]


class CreateConversationRequest(BaseModel):
    title: str | None = Field(default=None, max_length=120)
    knowledge_base_id: str | None = Field(default=None, min_length=1, max_length=64)


class UpdateConversationRequest(BaseModel):
    title: str = Field(min_length=1, max_length=120)

    @field_validator("title")
    @classmethod
    def validate_title(cls, v: str) -> str:
        clean = v.strip()
        if not clean:
            raise ValueError("El título de la conversación no puede estar vacío.")
        return clean


class MessageResponse(BaseModel):
    id: int
    conversation_id: str
    role: str
    content: str
    grounded: bool = True
    reason: str | None = None
    message: str | None = None
    sources: list[Source] = []
    retrieved: list[Source] = []
    knowledge_base_id: str = "general"
    pedagogical_mode: str | None = None
    strict_mode: bool | None = None
    attachments: list[MessageAttachment] = []
    alternative_answer: str | None = None
    created_at: str


class ConversationSummaryResponse(BaseModel):
    id: str
    title: str
    last_kb_id: str = "general"
    knowledge_base_id: str = "general"
    created_at: str
    updated_at: str
    message_count: int = 0


class ConversationListResponse(BaseModel):
    total: int
    conversations: list[ConversationSummaryResponse]


class ConversationDetailResponse(ConversationSummaryResponse):
    messages: list[MessageResponse] = []
