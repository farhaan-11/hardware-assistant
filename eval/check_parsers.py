"""Parser checks on hand-written outputs for hardware this dev machine (WSL2) cannot show.

Run from the project folder: python -m eval.check_parsers
No OpenAI call and no system command; only the parsers are tested.
"""

import json
import sys
from collections.abc import Callable

from assistant import parsers

NVME_LSBLK = json.dumps({"blockdevices": [
    {"name": "nvme0n1", "type": "disk", "size": 512110190592,
     "model": "SAMSUNG MZVL2512HCJQ-00B00", "rota": False, "tran": "nvme"},
    {"name": "sda", "type": "disk", "size": 32015679488, "model": "USB Flash Disk", "rota": True, "tran": "usb"},
    {"name": "loop0", "type": "loop", "size": 4096, "model": None, "rota": False, "tran": None},
]})

TWO_ARRAYS_DMIDECODE = """Handle 0x0010, DMI type 16, 23 bytes
Physical Memory Array
\tUse: System Memory
\tMaximum Capacity: 64 GB

Handle 0x0011, DMI type 17, 92 bytes
Memory Device
\tArray Handle: 0x0010
\tSize: 16 GB
\tForm Factor: SODIMM
\tLocator: DIMM A

Handle 0x0012, DMI type 17, 92 bytes
Memory Device
\tArray Handle: 0x0010
\tSize: No Module Installed
\tForm Factor: SODIMM
\tLocator: DIMM B

Handle 0x0020, DMI type 16, 23 bytes
Physical Memory Array
\tUse: Flash Memory
\tMaximum Capacity: 16 MB

Handle 0x0021, DMI type 17, 92 bytes
Memory Device
\tArray Handle: 0x0020
\tSize: 16 MB
\tForm Factor: Chip
\tLocator: BIOS FLASH
"""


def check_nvme_from_lsblk() -> None:
    disks = parsers.parse_disks(NVME_LSBLK)["disks"]
    assert [disk["name"] for disk in disks] == ["nvme0n1", "sda"], disks
    assert disks[0]["connection"] == "nvme" and disks[0]["kind"] == "SSD", disks[0]
    assert disks[0]["size_gb"] == 512.1, disks[0]
    assert disks[1]["connection"] == "usb", disks[1]


def check_nvme_from_sysfs() -> None:
    devices = [
        {"name": "nvme0n1", "size": "1000215216", "rotational": "0", "model": "WD PC SN740"},
        {"name": "sr0", "size": "2097151", "rotational": "1", "model": "DVD-RW"},
        {"name": "zram0", "size": "16777216", "rotational": "0"},
    ]
    disks = parsers.parse_sysfs_disks(devices)["disks"]
    assert len(disks) == 1, disks
    assert disks[0]["connection"] == "nvme" and disks[0]["kind"] == "SSD", disks[0]
    assert disks[0]["size_gb"] == 512.1, disks[0]


def check_only_system_memory_counted() -> None:
    slots = parsers.parse_memory_slots(TWO_ARRAYS_DMIDECODE)
    assert slots["total_slots"] == 2 and slots["empty_slots"] == 1, slots
    assert slots["max_capacity_gib"] == 64.0 and slots["has_soldered_memory"] is False, slots


def check_upgrade_advice() -> None:
    advice = parsers.upgrade_advice
    assert "up to 32 GiB" in advice(2, 1, 1, 0.0, 16.0, 64.0)  # the PDF example
    assert "16 GiB modules gives 32 GiB" in advice(2, 0, 2, 0.0, 16.0, 32.0)
    assert "gives 24 GiB" in advice(2, 0, 1, 8.0, 16.0, 32.0)  # one stick soldered
    assert "cannot be raised" in advice(1, 0, 0, 16.0, 16.0, 32.0)  # all soldered
    assert "Already at the maximum" in advice(2, 0, 2, 0.0, 32.0, 32.0)
    assert advice(2, 1, 1, 0.0, 8.0, None) is None  # board did not report a maximum


def check_no_dmi_is_no_data() -> None:
    try:
        parsers.parse_memory_slots("# dmidecode 3.5\n# No SMBIOS nor DMI entry point found, sorry.\n")
    except parsers.NoDataError:
        return
    raise AssertionError("expected NoDataError")


CHECKS: list[Callable[[], None]] = [
    check_nvme_from_lsblk,
    check_nvme_from_sysfs,
    check_only_system_memory_counted,
    check_upgrade_advice,
    check_no_dmi_is_no_data,
]


def main() -> int:
    failed_count = 0
    for check in CHECKS:
        try:
            check()
            print(f"[PASS] {check.__name__}")
        except AssertionError as error:
            failed_count += 1
            print(f"[FAIL] {check.__name__}: {error}")
    print(f"\nParser checks: {len(CHECKS) - failed_count}/{len(CHECKS)}")
    return 1 if failed_count else 0


if __name__ == "__main__":
    sys.exit(main())
