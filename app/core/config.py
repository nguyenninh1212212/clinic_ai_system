from functools import lru_cache

from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")
    app_name: str = "Healthcare AI Platform"
    environment: str = "development"
    api_v1_prefix: str = "/api/v1"
    host: str = "127.0.0.1"
    port: int = Field(default=8002, ge=1, le=65535)
    log_level: str = "INFO"
    database_url: SecretStr = Field(default=SecretStr("postgresql+asyncpg://healthcare:healthcare@localhost:5432/healthcare"))
    jwt_secret: SecretStr = Field(default=SecretStr("development-only-change-me-before-deployment"))
    jwt_expiry_minutes: int = 30
    user_sync_secret: SecretStr | None = None
    workflow_progress_callback_url: str = ""
    doctor_invite_code: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    vision_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = Field(default=1024, ge=1024, le=1024)
    default_model_provider: Literal["cloud", "local"] = "cloud"
    local_base_url: str = ""
    local_api_key: SecretStr | None = None
    local_llm_model: str = "gemma4:e4b"
    local_vision_model: str = "gemma4:e4b"
    local_endpoint_embedding_model: str = "qwen3-embedding:0.6b"
    embedding_provider: Literal["cloud", "openai", "local", "bge_m3"] = "cloud"
    local_embedding_model: str = "BAAI/bge-m3"
    reranker_model: str = ""
    hf_home: str = "./.cache/huggingface"
    upload_directory: str = "./data/uploads"
    max_upload_bytes: int = 20 * 1024 * 1024
    tesseract_cmd: str = "tesseract"
    allow_external_phi: bool = False
    clinic_timezone: str = "Asia/Ho_Chi_Minh"
    yolo_model_path: str | None = None
    storage_backend: str = "local"
    s3_endpoint_url: str = Field(default="https://t3.storage.dev",
                                validation_alias=AliasChoices("AWS_ENDPOINT_URL", "S3_ENDPOINT_URL"))
    s3_region: str = Field(default="auto", validation_alias=AliasChoices("AWS_REGION", "S3_REGION"))
    s3_bucket: str = "healthcare-documents"
    s3_access_key: SecretStr | None = Field(default=None,
                                             validation_alias=AliasChoices("AWS_ACCESS_KEY_ID", "S3_ACCESS_KEY"))
    s3_secret_key: SecretStr | None = Field(default=None,
                                             validation_alias=AliasChoices("AWS_SECRET_ACCESS_KEY", "S3_SECRET_KEY"))
    rabbitmq_url: str = ""
    redis_url: str = ""
    workflow_checkpoint_enabled: bool = True
    workflow_checkpoint_pool_size: int = Field(default=5, ge=1, le=20)
    document_retention_days: int = 0
    cors_origins: str = "http://localhost:3000,http://localhost:5173"


@lru_cache
def get_settings() -> Settings:
    return Settings()
