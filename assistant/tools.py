"""Hardware tools the LLM may call by name. Each one: runner → parser → ToolResult."""

from collections.abc import Callable

from pydantic import BaseModel

from assistant import parsers, runner
from assistant.runner import CommandResult, ErrorKind

POWER_SUPPLY_FOLDER = "/sys/class/power_supply"
DMI_FOLDER = "/sys/class/dmi/id"
CPUINFO_FILE = "/proc/cpuinfo"
MEMINFO_FILE = "/proc/meminfo"
PCI_DEVICES_FOLDER = "/sys/bus/pci/devices"
PCI_DEVICE_FILE_NAMES = ("class", "vendor", "device")
BLOCK_DEVICES_FOLDER = "/sys/block"
BLOCK_DEVICE_FILE_NAMES = ("size", "queue/rotational", "device/model")
LAPTOP_MODEL_FILE_NAMES = ("sys_vendor", "product_name", "product_version", "board_vendor", "board_name")
VM_DEPENDENT_TOOLS = {"get_memory", "get_disks", "get_gpu"}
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
    except parsers.NoDataError as error:
        return tool_failure("no_data", str(error))
    except parsers.ParseError as error:
        return tool_failure("failed", f"unexpected output format: {error}")


def with_source(result: ToolResult, source: str) -> ToolResult:
    if result.ok and result.data is not None:
        result.data["source"] = source
    return result


def with_fallback(
    command_name: str,
    parser: Callable[[str], dict],
    fallback: Callable[[], ToolResult],
    fallback_source: str,
) -> ToolResult:
    """Tries the command first; if it is missing or fails, reads the kernel's own files.
    When both fail, the command's error is returned (it is the clearer one)."""
    command_result = parse_result(runner.run_command(command_name), parser)
    program = runner.ALLOWED_COMMANDS[command_name][0]
    if command_result.ok:
        return with_source(command_result, program)
    fallback_result = fallback()
    if fallback_result.ok:
        return with_source(fallback_result, fallback_source)
    return command_result


def read_files_in_folder(folder: str, file_names: tuple[str, ...]) -> dict[str, str]:
    """Reads the given small files of one /sys folder; missing ones are skipped."""
    values: dict[str, str] = {}
    for file_name in file_names:
        result = runner.read_allowed_file(f"{folder}/{file_name}")
        if result.ok:
            values[file_name.split("/")[-1]] = result.output.strip()
    return values


def read_sysfs_devices(folder: str, file_names: tuple[str, ...]) -> ToolResult:
    """One dict per entry of a /sys folder, with 'name' plus the requested files."""
    listing = runner.list_allowed_folder(folder)
    if not listing.ok:
        return tool_failure(listing.error or "failed", listing.detail)
    devices = []
    for entry_name in listing.output.splitlines():
        values = read_files_in_folder(f"{folder}/{entry_name}", file_names)
        devices.append({"name": entry_name, **values})
    return ToolResult(ok=True, data={"devices": devices})


def cpu_from_proc() -> ToolResult:
    return parse_result(runner.read_allowed_file(CPUINFO_FILE), parsers.parse_cpuinfo)


def memory_from_proc() -> ToolResult:
    return parse_result(runner.read_allowed_file(MEMINFO_FILE), parsers.parse_meminfo)


def gpus_from_sysfs() -> ToolResult:
    listing = read_sysfs_devices(PCI_DEVICES_FOLDER, PCI_DEVICE_FILE_NAMES)
    if not listing.ok or listing.data is None:
        return listing
    return ToolResult(ok=True, data=parsers.parse_sysfs_gpus(listing.data["devices"]))


def disks_from_sysfs() -> ToolResult:
    listing = read_sysfs_devices(BLOCK_DEVICES_FOLDER, BLOCK_DEVICE_FILE_NAMES)
    if not listing.ok or listing.data is None:
        return listing
    return ToolResult(ok=True, data=parsers.parse_sysfs_disks(listing.data["devices"]))


def get_cpu() -> ToolResult:
    return with_fallback("cpu", parsers.parse_cpu, cpu_from_proc, CPUINFO_FILE)


def get_memory() -> ToolResult:
    return with_fallback("memory", parsers.parse_memory, memory_from_proc, MEMINFO_FILE)


def get_disks() -> ToolResult:
    return with_fallback("disks", parsers.parse_disks, disks_from_sysfs, BLOCK_DEVICES_FOLDER)


def get_gpu() -> ToolResult:
    return with_fallback("gpu", parsers.parse_gpu, gpus_from_sysfs, PCI_DEVICES_FOLDER)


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


def machine_is_virtual() -> bool | None:
    """The VM flag from get_cpu (lscpu or /proc/cpuinfo); None when the CPU cannot be read."""
    cpu_result = get_cpu()
    if not cpu_result.ok or cpu_result.data is None:
        return None
    return cpu_result.data.get("running_inside_vm")


def add_vm_flag(result: ToolResult) -> ToolResult:
    """Inside a VM, RAM is only the VM's share and disks/GPUs are virtual; the LLM must know."""
    if result.ok and result.data is not None:
        result.data["running_inside_vm"] = machine_is_virtual()
    return result


def run_tool(name: str) -> ToolResult:
    if name not in TOOLS:
        return tool_failure("not_allowed", f"'{name}' is not a known tool")
    try:
        result = TOOLS[name]()
        return add_vm_flag(result) if name in VM_DEPENDENT_TOOLS else result
    except Exception as error:  # last safety net: a tool bug must not crash the chat
        return tool_failure("failed", f"tool '{name}' crashed: {type(error).__name__}")
