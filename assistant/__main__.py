"""Entry point: python -m assistant [--check | --models | --tools]; no flag starts the chat."""

import argparse
import json
import sys

from assistant import chat, llm, tools
from assistant.config import ConfigError, Settings, load_settings

EXIT_WORDS = {"exit", "quit"}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m assistant", description="Hardware Q&A assistant for Linux.")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true", help="test the OpenAI key and model")
    action.add_argument("--models", action="store_true", help="list the models your key can use")
    action.add_argument("--tools", action="store_true", help="run every hardware tool and print its JSON")
    return parser.parse_args()


def run_all_tools() -> int:
    for tool_name in tools.TOOLS:
        result = tools.run_tool(tool_name)
        print(json.dumps({tool_name: result.model_dump(exclude_none=True)}, indent=2))
    return 0


def run_check() -> int:
    try:
        llm.ping(load_settings())
    except (ConfigError, llm.LLMError) as error:
        print(f"openai: failed ({error})")
        return 1
    print("openai: ok")
    return 0


def run_models() -> int:
    try:
        model_names = llm.list_models(load_settings())
    except (ConfigError, llm.LLMError) as error:
        print(f"models: failed ({error})")
        return 1
    for model_name in model_names:
        print(model_name)
    return 0


def read_question() -> str | None:
    """Returns the typed question, or None when the user wants to leave."""
    try:
        question = input("You: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None
    if question.lower() in EXIT_WORDS:
        return None
    return question


def ask_one_question(settings: Settings, messages: list[dict], question: str) -> None:
    """Prints the answer; on an OpenAI error, removes this turn so history stays valid."""
    turn_start = len(messages)
    messages.append({"role": "user", "content": question})
    try:
        reply = chat.answer(settings, messages)
    except llm.LLMError as error:
        del messages[turn_start:]
        print(f"Assistant: (error: {error})\n")
        return
    except KeyboardInterrupt:
        del messages[turn_start:]
        print("\nAssistant: (question cancelled)\n")
        return
    print(f"Assistant: {reply.text}\n")


def run_chat() -> int:
    try:
        settings = load_settings()
    except ConfigError as error:
        print(f"chat: failed ({error})")
        return 1
    print("Hardware assistant. Ask about your laptop's hardware. Type 'exit' to quit.\n")
    messages = chat.start_messages()
    while True:
        question = read_question()
        if question is None:
            print("Bye.")
            return 0
        if not question:
            continue
        ask_one_question(settings, messages, question)
        messages = chat.trim_history(messages)


def main() -> int:
    arguments = parse_arguments()
    if arguments.check:
        return run_check()
    if arguments.models:
        return run_models()
    if arguments.tools:
        return run_all_tools()
    return run_chat()


if __name__ == "__main__":
    sys.exit(main())
