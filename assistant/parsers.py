"""Turn raw command output into clean facts with units. Nothing runs here.

Memory is reported in GiB (1024^3 bytes), like `free -h` and RAM stick labels.
Disks are reported in GB (10^9 bytes), like the size printed on the disk box.
"""

import json
import shlex

from pydantic import BaseModel

BYTES_PER_GIB = 1024**3
BYTES_PER_GB = 1000**3
GPU_CLASSES = {"VGA compatible controller", "3D controller", "Display controller"}
SKIPPED_DISK_PREFIXES = ("loop", "zram", "ram")
SKIPPED_SYSFS_DISK_PREFIXES = SKIPPED_DISK_PREFIXES + ("sr", "dm-", "md")
SYSFS_SECTOR_BYTES = 512
PCI_DISPLAY_CLASSES = {"0x0300": "VGA compatible controller", "0x0302": "3D controller", "0x0380": "Display controller"}
PCI_VENDOR_NAMES = {
    "0x8086": "Intel Corporation",
    "0x10de": "NVIDIA Corporation",
    "0x1002": "Advanced Micro Devices, Inc. [AMD/ATI]",
    "0x1414": "Microsoft Corporation",
    "0x15ad": "VMware",
    "0x1af4": "Red Hat, Inc. (virtio)",
    "0x1234": "QEMU",
}
SOLDERED_FORM_FACTORS = {"Row Of Chips", "Chip"}
UNKNOWN_VALUES = {"Unknown", "Not Specified", "Not Provided", "None", ""}
SIZE_UNITS_IN_GIB = {"KB": 1 / 1024**2, "MB": 1 / 1024, "GB": 1, "TB": 1024}
BATTERY_ENERGY_FILES = ("energy_full", "energy_full_design")
BATTERY_CHARGE_FILES = ("charge_full", "charge_full_design")


class ParseError(ValueError):
    """Raised when raw output does not have the expected format."""


class NoDataError(ParseError):
    """The command worked, but this machine does not expose the data (e.g. no DMI in a VM)."""


def bytes_to_gib(byte_count: int) -> float:
    return round(byte_count / BYTES_PER_GIB, 1)


def bytes_to_gb(byte_count: int) -> float:
    return round(byte_count / BYTES_PER_GB, 1)


def to_int(text: str | None) -> int | None:
    try:
        return int(text) if text is not None else None
    except ValueError:
        return None


def to_float(text: str | None) -> float | None:
    try:
        return float(text) if text is not None else None
    except ValueError:
        return None


def load_json(raw: str, top_key: str) -> list[dict]:
    try:
        entries = json.loads(raw)[top_key]
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise ParseError(f"expected JSON with a '{top_key}' list") from error
    if not isinstance(entries, list):
        raise ParseError(f"'{top_key}' is not a list")
    return entries


def collect_lscpu_fields(entries: list[dict], fields: dict[str, str]) -> None:
    """Newer lscpu nests fields under 'children'; keep the first value of each field."""
    for entry in entries:
        name = str(entry.get("field", "")).rstrip(":")
        if name and name not in fields and entry.get("data") is not None:
            fields[name] = str(entry["data"])
        collect_lscpu_fields(entry.get("children", []), fields)


def parse_cpu(raw: str) -> dict:
    fields: dict[str, str] = {}
    collect_lscpu_fields(load_json(raw, "lscpu"), fields)
    if "Model name" not in fields:
        raise ParseError("lscpu output has no 'Model name'")

    cores_per_socket = to_int(fields.get("Core(s) per socket"))
    sockets = to_int(fields.get("Socket(s)"))
    physical_cores = cores_per_socket * sockets if cores_per_socket and sockets else None
    return {
        "model": fields["Model name"],
        "vendor": fields.get("Vendor ID"),
        "architecture": fields.get("Architecture"),
        "physical_cores": physical_cores,
        "logical_cpus": to_int(fields.get("CPU(s)")),
        "threads_per_core": to_int(fields.get("Thread(s) per core")),
        "sockets": sockets,
        "max_mhz": to_float(fields.get("CPU max MHz")),
        "l3_cache": fields.get("L3 cache"),
        "virtualization_support": fields.get("Virtualization"),
        "running_inside_vm": "Hypervisor vendor" in fields,
    }


def parse_memory(raw: str) -> dict:
    lines = raw.strip().splitlines()
    if len(lines) < 2:
        raise ParseError("free output is too short")
    column_names = lines[0].split()
    rows: dict[str, dict[str, int]] = {}
    for line in lines[1:]:
        parts = line.split()
        if not parts:
            continue
        label = parts[0].rstrip(":").lower()
        values = [int(part) for part in parts[1:] if part.isdigit()]
        rows[label] = dict(zip(column_names, values))

    memory = rows.get("mem")
    if not memory or "total" not in memory:
        raise ParseError("free output has no 'Mem:' row")
    swap = rows.get("swap", {})
    return {
        "total_gib": bytes_to_gib(memory["total"]),
        "used_gib": bytes_to_gib(memory.get("used", 0)),
        "available_gib": bytes_to_gib(memory["available"]) if "available" in memory else None,
        "swap_total_gib": bytes_to_gib(swap.get("total", 0)),
    }


def is_rotational(value: object) -> bool:
    return value in (True, 1, "1", "true")


def parse_disks(raw: str) -> dict:
    disks = []
    for device in load_json(raw, "blockdevices"):
        name = str(device.get("name", ""))
        if device.get("type") != "disk" or name.startswith(SKIPPED_DISK_PREFIXES):
            continue
        size_bytes = to_int(str(device.get("size")))
        disks.append({
            "name": name,
            "size_gb": bytes_to_gb(size_bytes) if size_bytes is not None else None,
            "model": (device.get("model") or "").strip() or None,
            "kind": "HDD (spinning)" if is_rotational(device.get("rota")) else "SSD",
            "connection": device.get("tran"),
        })
    return {"disks": disks}


def parse_gpu(raw: str) -> dict:
    gpus = []
    for line in raw.splitlines():
        try:
            parts = shlex.split(line)
        except ValueError:
            continue
        if len(parts) >= 4 and parts[1] in GPU_CLASSES:
            gpus.append({"vendor": parts[2], "model": parts[3], "pci_class": parts[1]})
    return {"gpus": gpus}


def split_cpuinfo_blocks(raw: str) -> list[dict[str, str]]:
    """/proc/cpuinfo has one 'key : value' block per logical CPU, split by blank lines."""
    blocks: list[dict[str, str]] = []
    for block_text in raw.strip().split("\n\n"):
        fields: dict[str, str] = {}
        for line in block_text.splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                fields[key.strip()] = value.strip()
        if fields:
            blocks.append(fields)
    return blocks


def virtualization_from_flags(flags: list[str]) -> str | None:
    if "vmx" in flags:
        return "VT-x"
    if "svm" in flags:
        return "AMD-V"
    return None


def parse_cpuinfo(raw: str) -> dict:
    """Fallback for lscpu; gives the same keys, null where /proc/cpuinfo has no value."""
    blocks = split_cpuinfo_blocks(raw)
    processor_blocks = [block for block in blocks if "processor" in block]
    if not processor_blocks or "model name" not in processor_blocks[0]:
        raise ParseError("/proc/cpuinfo has no 'model name'")

    first = processor_blocks[0]
    flags = first.get("flags", "").split()
    socket_ids = {block.get("physical id", "0") for block in processor_blocks}
    cores_per_socket = to_int(first.get("cpu cores"))
    physical_cores = cores_per_socket * len(socket_ids) if cores_per_socket else None
    logical_cpus = len(processor_blocks)
    return {
        "model": first["model name"],
        "vendor": first.get("vendor_id"),
        "architecture": None,
        "physical_cores": physical_cores,
        "logical_cpus": logical_cpus,
        "threads_per_core": logical_cpus // physical_cores if physical_cores else None,
        "sockets": len(socket_ids),
        "max_mhz": None,
        "l3_cache": None,
        "virtualization_support": virtualization_from_flags(flags),
        "running_inside_vm": "hypervisor" in flags,
    }


def parse_meminfo(raw: str) -> dict:
    """Fallback for free; 'used' = total - available, the same rule newer free uses."""
    kib_values: dict[str, int] = {}
    for line in raw.splitlines():
        parts = line.replace(":", " ").split()
        if len(parts) >= 2 and parts[1].isdigit():
            kib_values[parts[0]] = int(parts[1])
    if "MemTotal" not in kib_values:
        raise ParseError("/proc/meminfo has no MemTotal")

    total_bytes = kib_values["MemTotal"] * 1024
    available_bytes = kib_values["MemAvailable"] * 1024 if "MemAvailable" in kib_values else None
    used_bytes = total_bytes - available_bytes if available_bytes is not None else None
    return {
        "total_gib": bytes_to_gib(total_bytes),
        "used_gib": bytes_to_gib(used_bytes) if used_bytes is not None else None,
        "available_gib": bytes_to_gib(available_bytes) if available_bytes is not None else None,
        "swap_total_gib": bytes_to_gib(kib_values.get("SwapTotal", 0) * 1024),
    }


def parse_sysfs_gpus(devices: list[dict[str, str]]) -> dict:
    """Fallback for lspci: PCI devices whose class starts with 0x03 (display).
    Without the pci.ids name list only the vendor is known, so model stays null."""
    gpus = []
    for device in devices:
        class_code = device.get("class", "")[:6]
        if not class_code.startswith("0x03"):
            continue
        vendor_id = device.get("vendor", "")
        gpus.append({
            "vendor": PCI_VENDOR_NAMES.get(vendor_id, f"unknown vendor {vendor_id}"),
            "model": None,
            "pci_class": PCI_DISPLAY_CLASSES.get(class_code, "Display controller"),
            "device_id": device.get("device"),
        })
    return {"gpus": gpus}


def disk_connection_from_name(name: str) -> str | None:
    if name.startswith("nvme"):
        return "nvme"
    if name.startswith("mmcblk"):
        return "mmc"
    return None


def parse_sysfs_disks(devices: list[dict[str, str]]) -> dict:
    """Fallback for lsblk: /sys/block sizes are always in 512-byte sectors."""
    disks = []
    for device in devices:
        name = device.get("name", "")
        sector_count = to_int(device.get("size"))
        if name.startswith(SKIPPED_SYSFS_DISK_PREFIXES) or not sector_count:
            continue
        disks.append({
            "name": name,
            "size_gb": bytes_to_gb(sector_count * SYSFS_SECTOR_BYTES),
            "model": (device.get("model") or "").strip() or None,
            "kind": "HDD (spinning)" if is_rotational(device.get("rotational")) else "SSD",
            "connection": disk_connection_from_name(name),
        })
    return {"disks": disks}


def parse_os_release(raw: str) -> dict:
    values: dict[str, str] = {}
    for line in raw.splitlines():
        if "=" in line and not line.startswith("#"):
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip('"')
    if "PRETTY_NAME" not in values and "NAME" not in values:
        raise ParseError("os-release has no NAME")
    return {
        "distribution": values.get("PRETTY_NAME") or values.get("NAME"),
        "id": values.get("ID"),
        "version": values.get("VERSION_ID"),
    }


class DmiBlock(BaseModel):
    handle: str
    title: str
    fields: dict[str, str]


def split_dmidecode_blocks(raw: str) -> list[DmiBlock]:
    """Each block: 'Handle 0x0012, DMI type 16, ...' line, a title line, then tab-indented 'Key: Value' lines."""
    blocks = []
    for block_text in raw.split("\n\n"):
        lines = [line for line in block_text.splitlines() if line.strip()]
        if len(lines) < 2 or not lines[0].startswith("Handle"):
            continue
        fields: dict[str, str] = {}
        for line in lines[2:]:
            if ":" in line and line.startswith("\t") and not line.startswith("\t\t"):
                key, value = line.strip().split(":", 1)
                fields[key.strip()] = value.strip()
        handle = lines[0].split(",")[0].removeprefix("Handle").strip()
        blocks.append(DmiBlock(handle=handle, title=lines[1].strip(), fields=fields))
    return blocks


def size_to_gib(text: str | None) -> float | None:
    """'8192 MB' → 8.0, '32 GB' → 32.0, 'No Module Installed' → None."""
    parts = (text or "").split()
    if len(parts) != 2 or parts[1] not in SIZE_UNITS_IN_GIB:
        return None
    number = to_float(parts[0])
    return round(number * SIZE_UNITS_IN_GIB[parts[1]], 1) if number is not None else None


def known_value(text: str | None) -> str | None:
    return None if text is None or text in UNKNOWN_VALUES else text


def parse_memory_module(fields: dict[str, str]) -> dict:
    """Serial Number, Asset Tag and Part Number are left out on purpose (privacy)."""
    return {
        "slot": fields.get("Locator"),
        "size_gib": size_to_gib(fields.get("Size")),
        "type": known_value(fields.get("Type")),
        "speed": known_value(fields.get("Configured Memory Speed")) or known_value(fields.get("Speed")),
        "form_factor": known_value(fields.get("Form Factor")),
        "manufacturer": known_value(fields.get("Manufacturer")),
    }


def system_memory_blocks(blocks: list[DmiBlock]) -> tuple[list[DmiBlock], list[DmiBlock]]:
    """Keeps only RAM arrays (Use: System Memory) and the slots that belong to them.
    Some boards also list flash or video memory arrays, which are not RAM slots."""
    arrays = [block for block in blocks if block.title == "Physical Memory Array"]
    devices = [block for block in blocks if block.title == "Memory Device"]
    system_arrays = [block for block in arrays if block.fields.get("Use") == "System Memory"]
    if not system_arrays:
        return arrays, devices
    system_handles = {block.handle for block in system_arrays}
    system_devices = [block for block in devices if block.fields.get("Array Handle") in system_handles]
    return system_arrays, system_devices


BOARD_MAXIMUM_NOTE = " Note: the maximum is what the board reports; the real limit can differ."


def upgrade_steps(
    total_slots: int,
    empty_slots: int,
    replaceable_slots: int,
    soldered_gib: float,
    installed_gib: float,
    max_gib: float,
) -> str:
    """The upgrade sentence for one case. Assumes the board's maximum is shared
    equally by its slots (true for most laptops)."""
    if installed_gib >= max_gib:
        return f"Already at the maximum the board reports ({max_gib:g} GiB)."
    max_per_slot = max_gib / total_slots
    if empty_slots > 0:
        largest_stick = min(max_per_slot, max_gib - installed_gib)
        return (
            f"Empty slots: {empty_slots} of {total_slots}. Each empty slot takes a module of up to "
            f"{largest_stick:g} GiB; the board maximum is {max_gib:g} GiB."
        )
    reachable_gib = min(max_gib, soldered_gib + replaceable_slots * max_per_slot)
    if replaceable_slots == 0 or reachable_gib <= installed_gib:
        return "All slots are full and the memory cannot be raised by replacing modules."
    return (
        f"All {total_slots} slots are full. Replacing the {replaceable_slots} removable module(s) "
        f"with {max_per_slot:g} GiB modules gives {reachable_gib:g} GiB."
    )


def upgrade_advice(
    total_slots: int,
    empty_slots: int,
    replaceable_slots: int,
    soldered_gib: float,
    installed_gib: float,
    max_gib: float | None,
) -> str | None:
    """The upgrade answer, worked out here so the LLM does not have to do the maths."""
    if max_gib is None:
        return None
    steps = upgrade_steps(total_slots, empty_slots, replaceable_slots, soldered_gib, installed_gib, max_gib)
    return steps + BOARD_MAXIMUM_NOTE


def parse_memory_slots(raw: str) -> dict:
    arrays, devices = system_memory_blocks(split_dmidecode_blocks(raw))
    modules = [parse_memory_module(block.fields) for block in devices]
    if not modules:
        raise NoDataError(
            "this system has no DMI/SMBIOS memory table (common inside virtual machines "
            "such as WSL2), so RAM slots cannot be read"
        )

    installed = [module for module in modules if module["size_gib"] is not None]
    soldered = [module for module in installed if module["form_factor"] in SOLDERED_FORM_FACTORS]
    max_capacities = [size_to_gib(block.fields.get("Maximum Capacity")) for block in arrays]
    known_capacities = [capacity for capacity in max_capacities if capacity is not None]
    installed_gib = round(sum(module["size_gib"] for module in installed), 1)
    max_gib = round(sum(known_capacities), 1) if known_capacities else None
    empty_slots = len(modules) - len(installed)
    return {
        "total_slots": len(modules),
        "used_slots": len(installed),
        "empty_slots": empty_slots,
        "installed_gib": installed_gib,
        "max_capacity_gib": max_gib,
        "has_soldered_memory": bool(soldered),
        "upgrade_advice": upgrade_advice(
            total_slots=len(modules),
            empty_slots=empty_slots,
            replaceable_slots=len(installed) - len(soldered),
            soldered_gib=sum(module["size_gib"] for module in soldered),
            installed_gib=installed_gib,
            max_gib=max_gib,
        ),
        "modules": modules,
    }


def battery_health_percent(values: dict[str, str]) -> float | None:
    for full_name, design_name in (BATTERY_ENERGY_FILES, BATTERY_CHARGE_FILES):
        full = to_int(values.get(full_name))
        design = to_int(values.get(design_name))
        if full and design:
            return round(full / design * 100, 1)
    return None


def parse_battery(values: dict[str, str]) -> dict:
    """values = file name → content from one /sys/class/power_supply/BAT* folder."""
    cycle_count = to_int(values.get("cycle_count"))
    return {
        "status": values.get("status") or None,
        "charge_percent": to_int(values.get("capacity")),
        "health_percent": battery_health_percent(values),
        "cycle_count": cycle_count if cycle_count is not None and cycle_count >= 0 else None,
        "technology": values.get("technology") or None,
        "model": values.get("model_name") or None,
        "manufacturer": values.get("manufacturer") or None,
    }
