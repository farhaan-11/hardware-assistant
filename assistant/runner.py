"""The only place that runs system commands or reads system files.

Safety rules:
- Only commands in ALLOWED_COMMANDS run, with their fixed arguments.
- shell=False, a fixed PATH, LANG=C, a timeout and an output size cap.
- Only files under ALLOWED_FILE_PATHS are read; ".." is refused.
- sudo is never used; root-only commands return needs_root instead.
- Every failure becomes a CommandResult, never an exception.

Fixture mode (HW_FIXTURES=<folder>): the same allow-list checks run, but outputs come
from saved files (<folder>/commands/<name>.txt, <folder>/files/<system path>) and no
command is started. HW_FIXTURES_AS_ROOT=1 pretends the assistant runs as root.
"""

import os
import shutil
import subprocess
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import BaseModel

TIMEOUT_SECONDS = 5
MAX_OUTPUT_CHARACTERS = 64_000
SAFE_PATH = "/usr/sbin:/usr/bin:/sbin:/bin"
SAFE_ENVIRONMENT = {"PATH": SAFE_PATH, "LANG": "C", "LC_ALL": "C"}

ALLOWED_COMMANDS: dict[str, list[str]] = {
    "cpu": ["lscpu", "-J"],
    "memory": ["free", "-b"],
    "disks": ["lsblk", "-J", "-b", "-o", "NAME,TYPE,SIZE,MODEL,ROTA,TRAN"],
    "gpu": ["lspci", "-mm"],
    "kernel": ["uname", "-r"],
    "memory_slots": ["dmidecode", "-t", "memory"],
}
ROOT_ONLY_COMMANDS = {"memory_slots"}
# Plain `sudo python` fails: root has no `python` command and no venv packages.
# "$(which python)" is expanded by the user's shell first, so sudo gets the venv's python.
SUDO_RERUN_COMMAND = 'sudo "$(which python)" -m assistant'

ALLOWED_FILE_PATHS = (
    "/etc/os-release",
    "/sys/class/power_supply",
    "/sys/class/dmi/id",
    "/proc/cpuinfo",
    "/proc/meminfo",
    "/sys/bus/pci/devices",
    "/sys/block",
)

ErrorKind = Literal["not_allowed", "missing_tool", "needs_root", "no_data", "failed", "timeout"]


class CommandResult(BaseModel):
    ok: bool
    output: str = ""
    error: ErrorKind | None = None
    detail: str = ""
    truncated: bool = False


def success(output: str) -> CommandResult:
    if len(output) > MAX_OUTPUT_CHARACTERS:
        return CommandResult(ok=True, output=output[:MAX_OUTPUT_CHARACTERS], truncated=True)
    return CommandResult(ok=True, output=output)


def failure(error: ErrorKind, detail: str) -> CommandResult:
    return CommandResult(ok=False, error=error, detail=detail)


def fixture_folder() -> str | None:
    return os.environ.get("HW_FIXTURES") or None


def is_root() -> bool:
    if fixture_folder():
        return os.environ.get("HW_FIXTURES_AS_ROOT") == "1"
    return os.geteuid() == 0


def run_command(name: str) -> CommandResult:
    if name not in ALLOWED_COMMANDS:
        return failure("not_allowed", f"'{name}' is not an allowed command")

    program = ALLOWED_COMMANDS[name][0]
    if name in ROOT_ONLY_COMMANDS and not is_root():
        return failure("needs_root", f"'{program}' needs root; rerun the assistant with: {SUDO_RERUN_COMMAND}")
    folder = fixture_folder()
    if folder:
        return read_fixture_command(folder, name, program)
    return start_command(ALLOWED_COMMANDS[name])


def read_fixture_command(folder: str, name: str, program: str) -> CommandResult:
    saved_output = Path(folder) / "commands" / f"{name}.txt"
    if not saved_output.is_file():
        return failure("missing_tool", f"'{program}' is not installed (no {name}.txt in fixture)")
    return success(saved_output.read_text(encoding="utf-8", errors="replace"))


def start_command(arguments: list[str]) -> CommandResult:
    program = arguments[0]
    if shutil.which(program, path=SAFE_PATH) is None:
        return failure("missing_tool", f"'{program}' is not installed")

    try:
        completed = subprocess.run(
            arguments,
            shell=False,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=TIMEOUT_SECONDS,
            env=SAFE_ENVIRONMENT,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return failure("timeout", f"'{program}' did not finish in {TIMEOUT_SECONDS}s")
    except OSError as error:
        return failure("failed", f"'{program}' could not start: {error}")

    if completed.returncode != 0:
        error_text = completed.stderr.strip()[:300]
        if "permission denied" in error_text.lower():
            return failure("needs_root", f"'{program}' needs root: {error_text}")
        return failure("failed", f"'{program}' exited with code {completed.returncode}: {error_text}")
    return success(completed.stdout)


def is_allowed_path(path: str) -> bool:
    parts = PurePosixPath(path).parts
    if ".." in parts:
        return False
    for allowed_path in ALLOWED_FILE_PATHS:
        if path == allowed_path or path.startswith(allowed_path + "/"):
            return True
    return False


def location_on_disk(path: str) -> str:
    """The real system path, or its saved copy when fixture mode is on."""
    folder = fixture_folder()
    return str(Path(folder) / "files" / path.lstrip("/")) if folder else path


def read_allowed_file(path: str) -> CommandResult:
    if not is_allowed_path(path):
        return failure("not_allowed", f"'{path}' is not an allowed file")
    try:
        with open(location_on_disk(path), encoding="utf-8", errors="replace") as file:
            return success(file.read(MAX_OUTPUT_CHARACTERS + 1))
    except FileNotFoundError:
        return failure("missing_tool", f"'{path}' does not exist on this system")
    except PermissionError:
        return failure("needs_root", f"'{path}' is readable only by root")
    except OSError as error:
        return failure("failed", f"'{path}' could not be read: {error}")


def list_allowed_folder(path: str) -> CommandResult:
    if not is_allowed_path(path):
        return failure("not_allowed", f"'{path}' is not an allowed folder")
    try:
        entry_names = sorted(os.listdir(location_on_disk(path)))
    except FileNotFoundError:
        return failure("missing_tool", f"'{path}' does not exist on this system")
    except PermissionError:
        return failure("needs_root", f"'{path}' is readable only by root")
    except OSError as error:
        return failure("failed", f"'{path}' could not be listed: {error}")
    return success("\n".join(entry_names))
