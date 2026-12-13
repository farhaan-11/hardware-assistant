"""Chat loop: question → tool calls (max rounds) → final answer."""

from openai.types.chat import ChatCompletionMessage, ChatCompletionMessageToolCall
from pydantic import BaseModel

from assistant import llm, prompts, tools
from assistant.config import Settings

MAX_TOOL_ROUNDS = 5
MAX_HISTORY_TURNS = 10
EMPTY_ANSWER_TEXT = "Sorry, I could not form an answer. Please ask again."
TOO_MANY_ROUNDS_TEXT = "Sorry, I could not finish gathering the data for this question. Please ask it more simply."


class ChatReply(BaseModel):
    text: str
    tools_used: list[str] = []


def start_messages() -> list[dict]:
    return [{"role": "system", "content": prompts.SYSTEM_PROMPT}]


def trim_history(messages: list[dict], max_turns: int = MAX_HISTORY_TURNS) -> list[dict]:
    """Keeps the system prompt + the last max_turns user turns; cuts only at a user message."""
    user_indexes = [index for index, message in enumerate(messages) if message["role"] == "user"]
    if len(user_indexes) <= max_turns:
        return messages
    first_kept_index = user_indexes[-max_turns]
    return messages[:1] + messages[first_kept_index:]


def assistant_tool_call_message(message: ChatCompletionMessage) -> dict:
    """The model's tool request, stored so the next turn knows what it asked for."""
    tool_calls = [
        {
            "id": tool_call.id,
            "type": "function",
            "function": {"name": tool_call.function.name, "arguments": tool_call.function.arguments},
        }
        for tool_call in message.tool_calls or []
    ]
    return {"role": "assistant", "content": message.content, "tool_calls": tool_calls}


def run_tool_call(tool_call: ChatCompletionMessageToolCall) -> dict:
    """Runs the named tool; arguments from the model are ignored (tools take none)."""
    result = tools.run_tool(tool_call.function.name)
    return {
        "role": "tool",
        "tool_call_id": tool_call.id,
        "content": result.model_dump_json(exclude_none=True),
    }


def answer(settings: Settings, messages: list[dict]) -> ChatReply:
    """Adds the model's turns to messages and returns the final answer. Raises llm.LLMError."""
    tool_schemas = prompts.build_tool_schemas()
    tools_used: list[str] = []

    for _ in range(MAX_TOOL_ROUNDS):
        message = llm.ask_with_tools(settings, messages, tool_schemas)
        if not message.tool_calls:
            text = (message.content or "").strip() or EMPTY_ANSWER_TEXT
            messages.append({"role": "assistant", "content": text})
            return ChatReply(text=text, tools_used=tools_used)

        messages.append(assistant_tool_call_message(message))
        for tool_call in message.tool_calls:
            tools_used.append(tool_call.function.name)
            messages.append(run_tool_call(tool_call))

    messages.append({"role": "assistant", "content": TOO_MANY_ROUNDS_TEXT})
    return ChatReply(text=TOO_MANY_ROUNDS_TEXT, tools_used=tools_used)
