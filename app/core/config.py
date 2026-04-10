from pydantic_settings import BaseSettings
from functools import lru_cache
from typing import Optional


class Settings(BaseSettings):
    """
    All configuration for the application.
    Pydantic reads these automatically from the .env file.

    If a required value is missing (no default),
    the app crashes on startup with a clear error message.
    Better to fail loudly at startup than silently mid-request.
    """

    # ── App ───────────────────────────────────────────────
    APP_NAME: str = "DocuMind"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    API_PREFIX: str = "/api/v1"

    # ── Security ──────────────────────────────────────────
    SECRET_KEY: str                          # Required — no default
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 1440  # 24 hours

    # ── Database ──────────────────────────────────────────
    DATABASE_URL: str                        # Required — no default

    # ── Redis ─────────────────────────────────────────────
    REDIS_URL: str = "redis://localhost:6379/0"

    # ── Celery ────────────────────────────────────────────
    CELERY_QUEUE: str = "documind"

    # ── MinIO (Self-Hosted S3-Compatible Storage) ─────────
    # These replace the old AWS S3 settings AND local filesystem
    # MinIO uses the same boto3 library as AWS S3
    # Just different endpoint_url — everything else identical
    MINIO_ENDPOINT: str = "localhost:9000"
    MINIO_ACCESS_KEY: str = "minioadmin"
    MINIO_SECRET_KEY: str = "minioadmin123"
    MINIO_BUCKET_NAME: str = "documind-files"
    MINIO_USE_SSL: bool = False

    # ── AI Models ─────────────────────────────────────────
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "mistral"
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50

    # ── Optional OpenAI ───────────────────────────────────
    USE_OPENAI: bool = False
    OPENAI_API_KEY: Optional[str] = None

    class Config:
        env_file = ".env"
        case_sensitive = True


@lru_cache()
def get_settings() -> Settings:
    """
    Returns the Settings singleton.
    @lru_cache ensures .env is read exactly once.

    Usage anywhere in the codebase:
        from app.core.config import get_settings
        settings = get_settings()
        print(settings.MINIO_BUCKET_NAME)  # "documind-files"
    """
    return Settings()