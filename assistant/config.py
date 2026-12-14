"""Settings read from the .env file in the project root."""

from pathlib import Path

from pydantic import Field, SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"


class ConfigError(Exception):
    """Raised when .env is missing a required value or has an invalid one."""


class Settings(BaseSettings):
    # env_ignore_empty: a blank line like "LLM_TIMEOUT_SECONDS=" means "use the default"
    model_config = SettingsConfigDict(
        env_file=ENV_FILE, env_file_encoding="utf-8", extra="ignore", env_ignore_empty=True
    )

    openai_api_key: SecretStr
    openai_model: str | None = None
    openai_base_url: str | None = None
    llm_timeout_seconds: float = Field(default=30, gt=0)


def load_settings() -> Settings:
    try:
        return Settings()
    except ValidationError as error:
        bad_names = [str(issue["loc"][0]).upper() for issue in error.errors()]
        raise ConfigError(f"missing or invalid in .env: {', '.join(bad_names)} (see .env.example)") from error
