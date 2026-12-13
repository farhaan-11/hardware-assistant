"""Hardware tools the LLM may call by name. Each one: runner → parser → ToolResult."""

from collections.abc import Callable

from pydantic import BaseModel

from assistant import parsers, runner
from assistant.runner import CommandResult, ErrorKind

POWER_SUPPLY_FOLDER = "/sys/class/power_supply"
DMI_FOLDER = "/sys/class/dmi/id"
LAPTOP_MODEL_FILE_NAMES = ("sys_vendor", "product_name", "product_version", "board_vendor", "board_name")
BATTERY_FILE_NAMES = (
    "status", "capacity", "energy_full", "energy_full_design", "charge_full",
    "charge_full_design", "cycle_count", "technology", "model_name", "manufacturer",
)


class ToolResult(BaseModel):
    ok: bool
    data: dict | None = None
    error: ErrorKind | None = None
    detail: str = ""


def tool_failure(error: ErrorKind, detail: str) -> ToolResult:
    return ToolResult(ok=False, error=error, detail=detail)


def parse_result(result: CommandResult, parser: Callable[[str], dict]) -> ToolResult:
    if not result.ok:
        return tool_failure(result.error or "failed", result.detail)
    try:
        return ToolResult(ok=True, data=parser(result.output))
    except parsers.ParseError as error:
        return tool_failure("failed", f"unexpected output format: {error}")


def get_cpu() -> ToolResult:
    return parse_result(runner.run_command("cpu"), parsers.parse_cpu)


def get_memory() -> ToolResult:
    return parse_result(runner.run_command("memory"), parsers.parse_memory)


def get_disks() -> ToolResult:
    return parse_result(runner.run_command("disks"), parsers.parse_disks)


def get_gpu() -> ToolResult:
    return parse_result(runner.run_command("gpu"), parsers.parse_gpu)


def get_os() -> ToolResult:
    os_result = parse_result(runner.read_allowed_file("/etc/os-release"), parsers.parse_os_release)
    if not os_result.ok or os_result.data is None:
        return os_result
    kernel_result = runner.run_command("kernel")
    os_result.data["kernel"] = kernel_result.output.strip() if kernel_result.ok else None
    return os_result


def read_laptop_model() -> dict[str, str]:
    """Non-root DMI files; serial files (product_serial, board_serial) are never read."""
    model: dict[str, str] = {}
    for file_name in LAPTOP_MODEL_FILE_NAMES:
        result = runner.read_allowed_file(f"{DMI_FOLDER}/{file_name}")
        if result.ok and result.output.strip():
            model[file_name] = result.output.strip()
    return model


def get_memory_slots() -> ToolResult:
    result = parse_result(runner.run_command("memory_slots"), parsers.parse_memory_slots)
    if result.ok:
        return result
    laptop_model = read_laptop_model()
    if laptop_model:
        result.data = {"laptop_model": laptop_model}
    return result


def read_battery_values(folder: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for file_name in BATTERY_FILE_NAMES:
        result = runner.read_allowed_file(f"{folder}/{file_name}")
        if result.ok:
            values[file_name] = result.output.strip()
    return values


def is_battery(folder: str) -> bool:
    type_result = runner.read_allowed_file(f"{folder}/type")
    return type_result.ok and type_result.output.strip() == "Battery"


def get_battery() -> ToolResult:
    listing = runner.list_allowed_folder(POWER_SUPPLY_FOLDER)
    if not listing.ok:
        if listing.error == "missing_tool":
            return ToolResult(ok=True, data={"present": False})
        return tool_failure(listing.error or "failed", listing.detail)

    batteries = []
    for entry_name in listing.output.splitlines():
        folder = f"{POWER_SUPPLY_FOLDER}/{entry_name}"
        if is_battery(folder):
            battery = parsers.parse_battery(read_battery_values(folder))
            batteries.append({"name": entry_name, **battery})
    return ToolResult(ok=True, data={"present": bool(batteries), "batteries": batteries})


TOOLS: dict[str, Callable[[], ToolResult]] = {
    "get_cpu": get_cpu,
    "get_memory": get_memory,
    "get_memory_slots": get_memory_slots,
    "get_disks": get_disks,
    "get_gpu": get_gpu,
    "get_os": get_os,
    "get_battery": get_battery,
}


def run_tool(name: str) -> ToolResult:
    if name not in TOOLS:
        return tool_failure("not_allowed", f"'{name}' is not a known tool")
    try:
        return TOOLS[name]()
    except Exception as error:  # last safety net: a tool bug must not crash the chat
        return tool_failure("failed", f"tool '{name}' crashed: {type(error).__name__}")
