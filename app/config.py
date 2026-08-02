from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    GEMINI_API_KEY: SecretStr

    QDRANT_URL: str
    QDRANT_API_KEY: SecretStr
    QDRANT_COLLECTION: str = "ContextHUB_RAG"

    PORTKEY_API_KEY: SecretStr
    PORTKEY_BASE_URL: str

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )


settings: Settings = Settings()  # type: ignore
