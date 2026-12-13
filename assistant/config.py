"""Settings read from the .env file in the project root."""

from pathlib import Path

from pydantic import SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"


class ConfigError(Exception):
    """Raised when .env is missing a required value."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_FILE, env_file_encoding="utf-8", extra="ignore")

    openai_api_key: SecretStr
    openai_model: str | None = None
    openai_base_url: str | None = None


def load_settings() -> Settings:
    try:
        return Settings()
    except ValidationError as error:
        missing_names = [str(issue["loc"][0]).upper() for issue in error.errors()]
        raise ConfigError(f"missing in .env: {', '.join(missing_names)} (see .env.example)") from error
