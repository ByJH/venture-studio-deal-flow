from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    database_url: str = (
        "postgresql+asyncpg://dealflow:dealflow@localhost:5432/dealflow"
    )
    echo_sql: bool = False
    extraction_provider: str = "mock"
    extraction_model: str = "mock-structured-v1"
    extraction_api_base: str = "https://api.openai.com/v1"
    extraction_api_key: str | None = None
    extraction_timeout_seconds: int = 15
    extraction_max_url_bytes: int = 500_000
    embedding_provider: str = "auto"
    embedding_model: str = "text-embedding-3-small"
    allowed_origins: str = "http://localhost:8000,http://127.0.0.1:8000"

    model_config = {"env_file": ".env"}


settings = Settings()
