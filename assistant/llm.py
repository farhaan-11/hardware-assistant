"""The only module that talks to OpenAI."""

import openai
from openai import OpenAI
from openai.types.chat import ChatCompletionMessage

from assistant.config import Settings


class LLMError(Exception):
    """A short, user-readable reason an OpenAI call failed."""


def make_client(settings: Settings) -> OpenAI:
    return OpenAI(
        api_key=settings.openai_api_key.get_secret_value(),
        base_url=settings.openai_base_url or None,
        timeout=settings.llm_timeout_seconds,
        max_retries=1,
    )


def explain_openai_error(error: openai.OpenAIError, settings: Settings) -> str:
    if isinstance(error, openai.AuthenticationError):
        return "invalid API key"
    if isinstance(error, openai.PermissionDeniedError):
        return "this key is not allowed to use that model"
    if isinstance(error, openai.NotFoundError):
        return "model not found (run --models to see valid names)"
    if isinstance(error, openai.RateLimitError):
        return "rate limit hit or no credit left on the account"
    if isinstance(error, openai.APITimeoutError):
        return f"no answer within {settings.llm_timeout_seconds:g}s (slow model? raise LLM_TIMEOUT_SECONDS in .env)"
    if isinstance(error, openai.APIConnectionError):
        if settings.openai_base_url:
            return f"cannot reach the model server at {settings.openai_base_url}"
        return "cannot reach the OpenAI server (check internet)"
    if isinstance(error, openai.BadRequestError):
        return f"request rejected: {error.message}"
    return f"unexpected OpenAI error: {error}"


def list_models(settings: Settings) -> list[str]:
    client = make_client(settings)
    try:
        models = client.models.list()
    except openai.OpenAIError as error:
        raise LLMError(explain_openai_error(error, settings)) from error
    return sorted(model.id for model in models)


def require_model(settings: Settings) -> str:
    if not settings.openai_model:
        raise LLMError("OPENAI_MODEL is empty in .env (run --models to pick one)")
    return settings.openai_model


def ask_with_tools(settings: Settings, messages: list[dict], tool_schemas: list[dict]) -> ChatCompletionMessage:
    """One model turn: returns either tool calls or a final text answer."""
    model = require_model(settings)
    client = make_client(settings)
    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tool_schemas,
            temperature=0,
        )
    except openai.OpenAIError as error:
        raise LLMError(explain_openai_error(error, settings)) from error
    if not response.choices:
        raise LLMError("model returned no answer")
    return response.choices[0].message


def ping(settings: Settings) -> None:
    model = require_model(settings)
    client = make_client(settings)
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Reply with the single word: ok"}],
            temperature=0,
        )
    except openai.OpenAIError as error:
        raise LLMError(explain_openai_error(error, settings)) from error

    reply = response.choices[0].message.content or ""
    if "ok" not in reply.lower():
        raise LLMError(f"model answered, but not as expected: {reply[:50]!r}")
