from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: Literal["openai", "ollama"] = "openai"
    openai_api_key: SecretStr | None = None
    openai_base_url: str | None = None
    openai_model: str = "gpt-4o-mini"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"
    opencode_api_key: SecretStr | None = None
    opencode_base_url: str = "https://opencode.ai/zen/go/v1"
    opencode_model: str = "deepseek-v4.1-flash"
    default_llm_profile: Literal["local", "opencode"] = "local"
    llm_timeout: float = 120.0  # segundos
    max_output_tokens: int = 1024
    concise_max_output_tokens: int = 400
    pdf_max_output_tokens: int = 4096

    embedding_model: str = "intfloat/multilingual-e5-small"
    chroma_dir: Path = Path("data/chroma")
    collection_name: str = "techdocs"
    docs_dir: Path = Path("data/docs")
    catalog_path: Path = Path("data/catalog.sqlite3")
    chat_images_dir: Path = Path("data/chat_images")
    chat_files_dir: Path = Path("data/chat_files")
    default_kb_id: str = "general"
    max_upload_mb: int = 20
    max_chat_image_mb: int = 4
    read_only_mode: bool = False
    rate_limit_per_minute: int = 60
    conversation_window_exchanges: int = 6

    chunk_size: int = 650
    chunk_overlap: int = 100
    top_k: int = 4
    min_relevance: float = 0.80  # calibrado empíricamente para intfloat/multilingual-e5-small
    enable_step_back: bool = True
    step_back_mode: Literal["fallback", "always"] = "fallback"
    warmup_embeddings: bool = True
    enable_professor: bool = True
    default_pedagogical_mode: Literal["auto", "explain", "solve", "hint", "check"] = "auto"
    default_strict_mode: bool = False
    mcp_config_path: Path = Path("mcp_servers.json")
    enable_mcp: bool = True


@lru_cache
def get_settings() -> Settings:
    return Settings()
