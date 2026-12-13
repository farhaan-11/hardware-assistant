"""Entry point: python -m assistant [--check | --models | --tools]"""

import argparse
import json
import sys

from assistant import llm, tools
from assistant.config import ConfigError, load_settings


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


def main() -> int:
    arguments = parse_arguments()
    if arguments.check:
        return run_check()
    if arguments.models:
        return run_models()
    if arguments.tools:
        return run_all_tools()
    print("Chat is not built yet. Use --check, --models or --tools.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
