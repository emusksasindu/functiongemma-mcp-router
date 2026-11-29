from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_LOCAL = _REPO_ROOT / "models" / "functiongemma-270m-it"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="FUNCTIONGEMMA_",
        env_file=_REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    backend: str = "transformers"
    model_id: str = "google/functiongemma-270m-it"
    model_path: str | None = None
    max_new_tokens: int = 256
    device: str = "auto"
    developer_prompt: str = (
        "You are a model that can do function calling with the following functions"
    )
    hf_token: str | None = Field(
        default=None,
        validation_alias=AliasChoices("HF_TOKEN", "FUNCTIONGEMMA_HF_TOKEN"),
    )
    ollama_host: str = "http://127.0.0.1:11434"
    ollama_model: str = "functiongemma"
    catalog_path: str | None = None


settings = Settings()


def _local_model_ready(path: Path) -> bool:
    return path.is_dir() and (path / "config.json").is_file()


def resolved_model_source() -> str:
    """Local directory if weights are present; otherwise Hugging Face model id."""
    if settings.model_path:
        p = Path(settings.model_path)
        if _local_model_ready(p):
            return str(p)
        return settings.model_path
    if _local_model_ready(_DEFAULT_LOCAL):
        return str(_DEFAULT_LOCAL)
    return settings.model_id
