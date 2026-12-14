#!/bin/bash
# Save this machine's hardware outputs as a fixture folder for HW_FIXTURES.
# Usage: sudo bash fixtures/capture.sh fixtures/<machine-name>
# Command names and arguments must match ALLOWED_COMMANDS in assistant/runner.py.
# Serial numbers, asset tags and UUIDs are replaced with [REDACTED] before saving.

set -u -o pipefail
output_folder="${1:?usage: sudo bash capture.sh <output-folder>}"
export LANG=C LC_ALL=C
mkdir -p "$output_folder/commands" "$output_folder/files"

if [ "$(id -u)" -ne 0 ]; then
  echo "note: not running as root, so memory_slots (dmidecode) will be missing"
fi

redact() {
  sed -E 's/^([[:space:]]*(Serial( Number)?|Asset Tag|UUID)[[:space:]]*:).*/\1 [REDACTED]/I'
}

save_command() {
  local name="$1"
  shift
  local target="$output_folder/commands/$name.txt"
  if ! command -v "$1" > /dev/null; then
    echo "skip   $name ($1 is not installed)"
    return
  fi
  if "$@" 2> /dev/null | redact > "$target"; then
    echo "saved  $name"
  else
    rm -f "$target"
    echo "failed $name"
  fi
}

# Optional 2nd argument: the path to save under, when the real name is not safe
# on every filesystem (PCI addresses contain ':', which Windows cannot store).
save_file() {
  local source="$1"
  local saved_as="${2:-$1}"
  [ -r "$source" ] || return 0
  local target="$output_folder/files$saved_as"
  mkdir -p "$(dirname "$target")"
  redact < "$source" > "$target" 2> /dev/null || rm -f "$target"
}

save_command cpu lscpu -J
save_command memory free -b
save_command disks lsblk -J -b -o NAME,TYPE,SIZE,MODEL,ROTA,TRAN
save_command gpu lspci -mm
save_command kernel uname -r
if [ "$(id -u)" -eq 0 ]; then
  save_command memory_slots dmidecode -t memory
fi

save_file /etc/os-release
for folder in /sys/class/power_supply/*; do
  for name in type status capacity energy_full energy_full_design charge_full \
              charge_full_design cycle_count technology model_name manufacturer; do
    save_file "$folder/$name"
  done
done
for name in sys_vendor product_name product_version board_vendor board_name; do
  save_file "/sys/class/dmi/id/$name"
done
# Fallback files, used when lscpu / free / lspci / lsblk are missing.
save_file /proc/cpuinfo
save_file /proc/meminfo
for folder in /sys/bus/pci/devices/*; do
  safe_name="$(basename "$folder" | tr ':' '_')"
  for name in class vendor device; do
    save_file "$folder/$name" "/sys/bus/pci/devices/$safe_name/$name"
  done
done
for folder in /sys/block/*; do
  case "$(basename "$folder")" in
    loop*|ram*|zram*) continue ;;  # virtual devices, skipped by the parser too
  esac
  for name in size queue/rotational device/model; do
    save_file "$folder/$name"
  done
done
echo "saved  files ($(find "$output_folder/files" -type f | wc -l) system files)"

if [ -n "${SUDO_USER:-}" ]; then
  chown -R "$SUDO_USER" "$output_folder"
fi
echo "done: $output_folder"
