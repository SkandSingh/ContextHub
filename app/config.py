from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    GEMINI_API_KEY: SecretStr

    PINECONE_API_KEY: SecretStr
    PINECONE_INDEX_NAME: str = "contexthub"
    PINECONE_INDEX_HOST: str

    PORTKEY_API_KEY: SecretStr
    PORTKEY_BASE_URL: str

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )


settings: Settings = Settings()  # type: ignore
