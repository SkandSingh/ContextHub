from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    GEMINI_API_KEY: SecretStr
    QDRANT_URL: str
    QDRANT_API_KEY: SecretStr

    QDRANT_COLLECTION: str = "ContextHUB_RAG"

    GROQ_API_KEY: SecretStr
    GROQ_MODEL: str = "llama-3.3-70b-versatile"
    GROQ_FALLBACK_API_KEY: SecretStr

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore"
    )

settings: Settings = Settings()   # type: ignore