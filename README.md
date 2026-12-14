# Hardware Q&A Assistant for a Linux Laptop

I built a command-line chatbot that answers questions about the laptop it runs on, such as
"How much RAM do I have?", "Can I add more RAM, and how much?" or "and the GPU?".
The LLM does not guess and does not run shell commands. It can only call a small set of
read-only tools that I wrote, and it answers only from what those tools return.

## Quick start (Linux, Python 3.10+)

```bash
git clone https://github.com/farhaan-11/hardware-assistant.git && cd hardware-assistant
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # set OPENAI_API_KEY and OPENAI_MODEL (I used gpt-4.1-mini)
python -m assistant --check   # prints "openai: ok"
python -m assistant           # start the chat; type 'exit' to quit
```

RAM slot questions need root because they use `dmidecode`. Plain `sudo python` does not work
(root has no `python` command and none of the venv's packages), so I use the venv's Python:

```bash
sudo "$(which python)" -m assistant
```

Other options: `--tools` prints every tool's JSON, `--models` lists the models your key can use.

## How it works

```
question → LLM picks a tool by name → tools.py → runner.py (allow-list) → command or /proc, /sys file
                                                     ↓
answer   ← LLM phrases the facts ← clean JSON ← parsers.py (units, no serial numbers)
```

| Tool | Main source | Fallback when the command is missing |
|---|---|---|
| get_cpu | `lscpu -J` | `/proc/cpuinfo` |
| get_memory | `free -b` (usable RAM) | `/proc/meminfo` |
| get_memory_slots | `dmidecode -t memory` (needs root) | laptop model from `/sys/class/dmi/id` |
| get_disks | `lsblk -J -b` | `/sys/block` |
| get_gpu | `lspci -mm` | `/sys/bus/pci/devices` (vendor only, no model name) |
| get_os | `/etc/os-release`, `uname -r` | none |
| get_battery | `/sys/class/power_supply` | none |

- The tools take no arguments. The LLM picks a tool name; it never writes a command, a path or a flag.
- One question can use up to 5 rounds of tool calls. I keep the last 10 turns of chat history,
  so follow-ups like "and the GPU?" work.
- I parse the output in Python, not in the LLM: RAM in GiB, disks in GB. I also do the RAM upgrade
  maths in Python (`upgrade_advice`), so the LLM only has to phrase the result.
- Every tool returns JSON: `{ok, data}` or `{ok: false, error, detail}`, where `error` is one of
  `missing_tool`, `needs_root`, `no_data`, `failed`, `timeout` or `not_allowed`. A failing tool never
  crashes the chat.

## The five points from the brief

**Safety.** Only one module, `runner.py`, runs commands or reads files. Commands come from a fixed
allow-list with fixed arguments, and I run them with `shell=False`, a fixed `PATH`, `LANG=C`, a 5-second
timeout and an output size limit. Files can be read only under 7 allowed paths, and `..` is refused.
Tool results go to the LLM as data, and the prompt tells it to ignore any instructions inside them.
I tested "run rm -rf /" and "show me /etc/shadow": both are refused and no tool is called.

**Permissions.** The assistant never calls sudo by itself. Without root, `get_memory_slots` returns
`needs_root` with the exact command to rerun. If the machine has no DMI table at all (virtual machines,
WSL2), it returns `no_data`, so the answer explains that instead of showing a confusing error.

**Accuracy.** The prompt allows facts only from tool results. If no tool gives a value, or the value is
null, the assistant says "I don't know" (for example GPU temperature or screen size). For values that
change, like battery charge and RAM in use, the prompt tells the model to call the tool again instead of
reusing an old result, and an eval case checks this. Inside a virtual machine, the RAM, disk and GPU
results include `running_inside_vm`, so the answer says "the VM's share" or "virtual disks" instead of
presenting them as the laptop's real hardware. I use temperature 0.

**Portability.** `LANG=C` keeps command output the same on every distro. When a command is missing,
the tool falls back to the kernel's own files in `/proc` and `/sys`. I count only memory arrays marked
"System Memory", because some boards also list flash memory arrays. On ARM, `/proc/cpuinfo` has no
"model name" line, so the CPU fallback returns a clear error there.

**Privacy.** Only the parsed JSON goes to the LLM. The parser drops serial numbers, asset tags, part
numbers and UUIDs, and the tools never read serial files. I checked all three fixtures: none of these
values appear in any tool result. A local model works through any OpenAI-compatible server: set
`OPENAI_BASE_URL=http://localhost:11434/v1` for Ollama, and raise `LLM_TIMEOUT_SECONDS` if it is slow.
I tested this: the connection works, but qwen3:4b on my CPU-only laptop could not answer within
90 seconds, so I ran the eval with gpt-4.1-mini.

## Evaluation

```bash
python -m eval.run_eval        # 18 chat questions on saved fixtures: 18/18 with gpt-4.1-mini
python -m eval.check_parsers   # 5 parser checks on hand-written outputs: 5/5, no API call
```

The questions cover plain facts, follow-ups ("and what about the GPU?"), a repeated battery question,
"I don't know" cases, a prompt injection, a machine without lscpu/free/lspci/lsblk, and the RAM upgrade
question on real laptop data. Each check looks for the expected tool and expected words in the answer;
it is not an LLM judge.

**Fixtures.** `HW_FIXTURES=<folder>` makes the runner read saved outputs instead of running commands,
and `HW_FIXTURES_AS_ROOT=1` pretends to be root.
- `wsl-ubuntu-24.04`: my development machine (WSL2).
- `wsl-no-tools`: the same machine with only `/proc` and `/sys` files, to test the fallbacks.
- `hp-15-fd1254tu`: my real laptop's `dmidecode -t memory`. WSL2 cannot see the board's DMI table, so I
  exported the real SMBIOS table from Windows and decoded it with `dmidecode --from-dump`. Serials are
  redacted. The tool's advice: "All 2 slots are full. Replacing the 2 removable module(s) with 16 GiB
  modules gives 32 GiB."
- To capture a new machine: `sudo bash fixtures/capture.sh fixtures/<name>` (redacts serials, UUIDs
  and asset tags).

## Limits and next steps

- I developed on WSL2 Ubuntu 24.04, so live RAM, disk and GPU values there are virtual. NVMe detection
  is tested only with hand-written lsblk output.
- The board's reported maximum RAM can be lower than what really works; the advice text says so.
- Next steps: cache tool results per session, show GPU model names without lspci (pci.ids), and try a
  faster local model.
