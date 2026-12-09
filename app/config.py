from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    GEMINI_API_KEY: SecretStr
    GEMINI_API_KEY_2: SecretStr | None = None

    PINECONE_API_KEY: SecretStr
    PINECONE_INDEX_NAME: str = "contexthub"
    PINECONE_INDEX_HOST: str

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )


settings: Settings = Settings()  # type: ignore
