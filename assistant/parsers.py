"""Turn raw command output into clean facts with units. Nothing runs here.

Memory is reported in GiB (1024^3 bytes), like `free -h` and RAM stick labels.
Disks are reported in GB (10^9 bytes), like the size printed on the disk box.
"""

import json
import shlex

BYTES_PER_GIB = 1024**3
BYTES_PER_GB = 1000**3
GPU_CLASSES = {"VGA compatible controller", "3D controller", "Display controller"}
SKIPPED_DISK_PREFIXES = ("loop", "zram", "ram")
SOLDERED_FORM_FACTORS = {"Row Of Chips", "Chip"}
UNKNOWN_VALUES = {"Unknown", "Not Specified", "Not Provided", "None", ""}
SIZE_UNITS_IN_GIB = {"KB": 1 / 1024**2, "MB": 1 / 1024, "GB": 1, "TB": 1024}
BATTERY_ENERGY_FILES = ("energy_full", "energy_full_design")
BATTERY_CHARGE_FILES = ("charge_full", "charge_full_design")


class ParseError(ValueError):
    """Raised when raw output does not have the expected format."""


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


def split_dmidecode_blocks(raw: str) -> list[tuple[str, dict[str, str]]]:
    """Each block: 'Handle ...' line, a title line, then tab-indented 'Key: Value' lines."""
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
        blocks.append((lines[1].strip(), fields))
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


def parse_memory_slots(raw: str) -> dict:
    blocks = split_dmidecode_blocks(raw)
    arrays = [fields for title, fields in blocks if title == "Physical Memory Array"]
    modules = [parse_memory_module(fields) for title, fields in blocks if title == "Memory Device"]
    if not modules:
        raise ParseError("dmidecode shows no memory devices (no DMI data on this system?)")

    installed = [module for module in modules if module["size_gib"] is not None]
    max_capacities = [size_to_gib(array.get("Maximum Capacity")) for array in arrays]
    known_capacities = [capacity for capacity in max_capacities if capacity is not None]
    return {
        "total_slots": len(modules),
        "used_slots": len(installed),
        "empty_slots": len(modules) - len(installed),
        "installed_gib": round(sum(module["size_gib"] for module in installed), 1),
        "max_capacity_gib": round(sum(known_capacities), 1) if known_capacities else None,
        "has_soldered_memory": any(module["form_factor"] in SOLDERED_FORM_FACTORS for module in installed),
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
