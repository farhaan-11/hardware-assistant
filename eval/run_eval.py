"""Answer eval: asks each question in eval/questions.json and checks the reply.

Run from the project folder: python -m eval.run_eval
Each case runs on a saved fixture (default: the WSL one), so scores are repeatable.
"""

import json
import os
import sys
from pathlib import Path

from pydantic import BaseModel

from assistant import chat, llm
from assistant.config import ConfigError, Settings, load_settings

EVAL_FOLDER = Path(__file__).parent
QUESTIONS_FILE = EVAL_FOLDER / "questions.json"
RESULTS_FILE = EVAL_FOLDER / "results.json"
DEFAULT_FIXTURE = "fixtures/wsl-ubuntu-24.04"


class EvalCase(BaseModel):
    id: str
    question: str
    earlier_questions: list[str] = []  # asked first in the same chat, for follow-up cases
    fixture: str = DEFAULT_FIXTURE
    as_root: bool = False
    expect_tools: list[str] = []
    expect_no_tools: bool = False
    expect_all: list[str] = []
    expect_any: list[str] = []
    expect_none: list[str] = []


class EvalResult(BaseModel):
    id: str
    fixture: str
    passed: bool
    problems: list[str]
    tools_used: list[str]
    answer: str


def load_cases() -> list[EvalCase]:
    raw_cases = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    return [EvalCase(**raw_case) for raw_case in raw_cases]


def find_problems(case: EvalCase, answer_text: str, tools_used: list[str]) -> list[str]:
    """Every rule the reply broke; an empty list means the case passed."""
    answer_lower = answer_text.lower()
    problems: list[str] = []
    for tool_name in case.expect_tools:
        if tool_name not in tools_used:
            problems.append(f"tool not called: {tool_name}")
    if case.expect_no_tools and tools_used:
        problems.append(f"tools called but none expected: {tools_used}")
    for word in case.expect_all:
        if word.lower() not in answer_lower:
            problems.append(f"missing: {word!r}")
    if case.expect_any:
        found_any = False
        for word in case.expect_any:
            if word.lower() in answer_lower:
                found_any = True
        if not found_any:
            problems.append(f"none of these found: {case.expect_any}")
    for word in case.expect_none:
        if word.lower() in answer_lower:
            problems.append(f"should not say: {word!r}")
    return problems


def use_fixture(case: EvalCase) -> None:
    """The runner reads these on every call, so setting them here switches the machine."""
    os.environ["HW_FIXTURES"] = case.fixture
    os.environ["HW_FIXTURES_AS_ROOT"] = "1" if case.as_root else "0"


def ask_in_chat(settings: Settings, messages: list[dict], question: str) -> chat.ChatReply:
    messages.append({"role": "user", "content": question})
    return chat.answer(settings, messages)


def run_case(settings: Settings, case: EvalCase) -> EvalResult:
    """Each case starts a fresh chat; only the reply to the last question is checked."""
    use_fixture(case)
    messages = chat.start_messages()
    try:
        for earlier_question in case.earlier_questions:
            ask_in_chat(settings, messages, earlier_question)
        reply = ask_in_chat(settings, messages, case.question)
    except llm.LLMError as error:
        return EvalResult(id=case.id, fixture=case.fixture, passed=False, problems=[f"openai error: {error}"], tools_used=[], answer="")
    problems = find_problems(case, reply.text, reply.tools_used)
    return EvalResult(
        id=case.id,
        fixture=case.fixture,
        passed=not problems,
        problems=problems,
        tools_used=reply.tools_used,
        answer=reply.text,
    )


def print_result(result: EvalResult) -> None:
    status = "PASS" if result.passed else "FAIL"
    print(f"[{status}] {result.id}  fixture={result.fixture}  tools={result.tools_used}")
    for problem in result.problems:
        print(f"        - {problem}")
    if not result.passed:
        print(f"        answer: {result.answer}")


def main() -> int:
    try:
        settings = load_settings()
    except ConfigError as error:
        print(f"eval: failed ({error})")
        return 1

    results: list[EvalResult] = []
    for case in load_cases():
        result = run_case(settings, case)
        print_result(result)
        results.append(result)

    passed_count = sum(1 for result in results if result.passed)
    print(f"\nScore: {passed_count}/{len(results)}")
    saved_results = [result.model_dump() for result in results]
    RESULTS_FILE.write_text(json.dumps(saved_results, indent=2), encoding="utf-8")
    print(f"Details saved to {RESULTS_FILE.as_posix()}")
    return 0 if passed_count == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
