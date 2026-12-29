# av1_hardware.py   V0.319   2026-12-27
#
#   python av1_hardware.py                        just report the card
#   python av1_hardware.py --apply DIR            write it to DIR's config
#   python av1_hardware.py --apply DIR --dry-run  show what it would change
#   python av1_hardware.py --apply DIR --profile rtx30   skip detection

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

VERSION = "0.319"

CONFIG_NAME = "av1_pipeline_config.txt"
GUI_SETTINGS_NAME = "gui_settings.json"

# ---- the variables ------------------------------------------------------
# One row per kind of card. These are the only settings that differ from one
# card to the next; everything else in the config is the same everywhere.
#
#   encoder         auto where the card has AV1 NVENC: the GPU encodes, and
#                   the CPU takes over if ffmpeg and the driver disagree.
#                   svtav1 where it has none, so the run does not start with
#                   a GPU test that can only fail.
#   sr_backend      cuda on Ada. torch 2.11.0+cu128 lists sm_86 but not sm_89,
#                   and auto takes CUDA only on an exact match, so auto would
#                   send every RTX 40 upscale to the 2022 ncnn binary. sm_86
#                   kernels run on sm_89. auto everywhere else.
#   gpu_temp_max_c  83 on Ada (the laptop parts run at 75-85 C by design and
#                   throttle near 87). 80 everywhere else, the value set on
#                   an RTX 5060 Ti.
PROFILE_KEYS = ("encoder", "sr_backend", "gpu_temp_max_c")

PROFILES = {
    "rtx50": {
        "label": "RTX 50 (Blackwell): AV1 encoded on the GPU",
        "encoder": "auto", "sr_backend": "auto", "gpu_temp_max_c": "80",
    },
    "rtx40": {
        "label": "RTX 40 (Ada): AV1 encoded on the GPU, upscaler forced to CUDA",
        "encoder": "auto", "sr_backend": "cuda", "gpu_temp_max_c": "83",
    },
    "rtx30": {
        "label": "RTX 30 (Ampere): no AV1 encoder in the card, AV1 encoded "
                 "on the CPU",
        "encoder": "svtav1", "sr_backend": "auto", "gpu_temp_max_c": "80",
    },
    "nvidia_older": {
        "label": "NVIDIA card with no AV1 encoder (Turing or older, or "
                 "Hopper): AV1 encoded on the CPU",
        "encoder": "svtav1", "sr_backend": "auto", "gpu_temp_max_c": "80",
    },
    "nvidia_unknown": {
        "label": "NVIDIA card this table does not know: the pipeline tests "
                 "the GPU encoder at startup",
        "encoder": "auto", "sr_backend": "auto", "gpu_temp_max_c": "80",
    },
    "cpu": {
        "label": "No NVIDIA card: AV1 encoded on the CPU",
        "encoder": "svtav1", "sr_backend": "auto", "gpu_temp_max_c": "80",
    },
    "apple": {
        "label": "Mac: the macOS installer's own settings",
        "encoder": "auto", "sr_backend": "auto", "gpu_temp_max_c": "80",
    },
}


# Card detection. All of it goes through nvidia-smi and comes back blank on a
# box without one.
def _run(cmd, timeout=30):
    flags = 0x08000000 if sys.platform == "win32" else 0
    try:
        p = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=timeout, creationflags=flags)
    except (OSError, subprocess.SubprocessError):
        return None
    if p.returncode != 0:
        return None
    return p.stdout


def find_nvidia_smi():
    p = shutil.which("nvidia-smi")
    if p:
        return p
    for c in (r"C:\Windows\System32\nvidia-smi.exe",
              r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"):
        if os.path.isfile(c):
            return c
    return ""


# Drivers older than about 510 refuse compute_cap, so ask again without it
# and let the card name decide.
def query_nvidia(smi):
    out = _run([smi, "--query-gpu=name,compute_cap,memory.total,"
                "driver_version", "--format=csv,noheader,nounits"])
    with_cc = out is not None
    if out is None:
        out = _run([smi, "--query-gpu=name,memory.total,driver_version",
                    "--format=csv,noheader,nounits"])
    if not out or not out.strip():
        return None
    parts = [x.strip() for x in out.strip().splitlines()[0].split(",")]
    if with_cc:
        if len(parts) < 4:
            return None
        name, cc, mem, drv = parts[:4]
    else:
        if len(parts) < 3:
            return None
        name, mem, drv = parts[:3]
        cc = ""
    return {"gpu_name": name, "compute_cap": parse_cc(cc),
            "vram_mb": _int(mem), "driver": drv}


def parse_cc(text):
    m = re.match(r"^\s*(\d+)\.(\d+)\s*$", text or "")
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def _int(text):
    try:
        return int(float(text))
    except (TypeError, ValueError):
        return 0


def detect():
    hw = {"platform": sys.platform, "gpu_name": "", "compute_cap": None,
          "vram_mb": 0, "driver": "", "cpu_threads": os.cpu_count() or 0}
    if sys.platform == "darwin":
        return hw
    smi = find_nvidia_smi()
    if smi:
        got = query_nvidia(smi)
        if got:
            hw.update(got)
    return hw


# Compute capability from the card name, for those old drivers. Same rules as
# gpu_generation() in the pipeline. RTX A boards get checked first or an A4000
# reads as Ada.
def cc_from_name(name):
    low = (name or "").lower()
    if re.search(r"\brtx\s*a\d{3,4}\b", low):
        return (8, 6)
    if re.search(r"\b(l4|l40|l40s)\b", low) or "ada" in low:
        return (8, 9)
    m = re.search(r"\b(?:rtx|gtx)\s*(\d{4})\b", low)
    if m:
        n = int(m.group(1))
        if 5000 <= n <= 5999:
            return (12, 0)
        if 4000 <= n <= 4999:
            return (8, 9)
        if 3000 <= n <= 3999:
            return (8, 6)
        if 2000 <= n <= 2999 or 1600 <= n <= 1699:
            return (7, 5)
        if 1000 <= n <= 1099:
            return (6, 1)
    return None


# Picks the profile. Compute capability beats the name: 12.x and 10.x are
# Blackwell, 8.9 is Ada, other 8.x is Ampere, 9.0 is Hopper (no NVENC), under 8
# is Turing or older.
def classify(hw):
    if hw.get("platform") == "darwin":
        return "apple", "macOS"
    name = hw.get("gpu_name") or ""
    if not name:
        return "cpu", "no NVIDIA card found"
    cc = hw.get("compute_cap")
    how = "reported by the driver"
    if cc is None:
        cc = cc_from_name(name)
        how = "worked out from the card's name"
    if cc is None:
        return "nvidia_unknown", "%s: generation not recognised" % name
    major, minor = cc
    why = "%s, sm_%d%d (%s)" % (name, major, minor, how)
    if major in (10, 11, 12):
        return "rtx50", why
    if (major, minor) == (8, 9):
        return "rtx40", why
    if major == 8:
        return "rtx30", why
    if major < 8 or major == 9:
        return "nvidia_older", why
    return "nvidia_unknown", why


def describe(hw):
    if hw.get("platform") == "darwin":
        return "Mac"
    if not hw.get("gpu_name"):
        return "no NVIDIA card, %d CPU threads" % hw.get("cpu_threads", 0)
    bits = [hw["gpu_name"]]
    if hw.get("compute_cap"):
        bits.append("sm_%d%d" % hw["compute_cap"])
    if hw.get("vram_mb"):
        bits.append("%d MB" % hw["vram_mb"])
    if hw.get("driver"):
        bits.append("driver " + hw["driver"])
    return ", ".join(bits)


# Config file read and write. Comment lines are never touched.
def read_key(lines, key):
    rx = re.compile(r"^\s*" + re.escape(key) + r"\s*=(.*)$")
    for line in lines:
        m = rx.match(line.split("#", 1)[0])
        if m:
            return m.group(1).strip()
    return None


def set_key(lines, key, value):
    rx = re.compile(r"^\s*" + re.escape(key) + r"\s*=")
    for i, line in enumerate(lines):
        if rx.match(line):
            lines[i] = "%s = %s" % (key, value)
            return
    lines.append("%s = %s" % (key, value))


# Writes the profile into the config with its BOM and line endings as they
# were. Also fixes the encoder in gui_settings.json, since the window passes
# its encoder on the command line and that beats the config. An RTX 30 box
# with the window still on nvenc would fail every run.
def apply(folder, profile, hw, dry_run=False):
    folder = Path(folder)
    cfg = folder / CONFIG_NAME
    raw = cfg.read_bytes()
    bom = raw.startswith(b"\xef\xbb\xbf")
    text = raw[3:].decode("utf-8") if bom else raw.decode("utf-8")
    nl = "\r\n" if "\r\n" in text else "\n"
    lines = text.split(nl)
    want = dict((k, PROFILES[profile][k]) for k in PROFILE_KEYS)
    want["hardware_profile"] = profile
    want["hardware_detected"] = describe(hw)
    changes = []
    for key in PROFILE_KEYS + ("hardware_profile", "hardware_detected"):
        old = read_key(lines, key)
        if old != want[key]:
            changes.append((CONFIG_NAME, key, old, want[key]))
            set_key(lines, key, want[key])
    if changes and not dry_run:
        out = nl.join(lines).encode("utf-8")
        cfg.write_bytes((b"\xef\xbb\xbf" + out) if bom else out)

    gs = folder / GUI_SETTINGS_NAME
    if gs.is_file():
        try:
            s = json.loads(gs.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            s = None
        if isinstance(s, dict) and s.get("encoder") not in (None,
                                                            want["encoder"]):
            changes.append((GUI_SETTINGS_NAME, "encoder", s["encoder"],
                            want["encoder"]))
            if not dry_run:
                s["encoder"] = want["encoder"]
                gs.write_text(json.dumps(s, indent=1), encoding="utf-8")
    return changes


# Command line. Output is plain ASCII so the installer log can show it.
def main(argv):
    folder = None
    forced = None
    dry = False
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--apply" and i + 1 < len(argv):
            folder = argv[i + 1]
            i += 2
        elif a == "--profile" and i + 1 < len(argv):
            forced = argv[i + 1]
            i += 2
        elif a == "--dry-run":
            dry = True
            i += 1
        elif a == "--version":
            print("av1_hardware.py V" + VERSION)
            return 0
        else:
            print("usage: av1_hardware.py [--apply DIR] [--dry-run] "
                  "[--profile %s]" % "|".join(sorted(PROFILES)))
            return 2

    hw = detect()
    if forced:
        if forced not in PROFILES:
            print("unknown profile %s (have %s)"
                  % (forced, ", ".join(sorted(PROFILES))))
            return 2
        profile, why = forced, "chosen with --profile"
    else:
        profile, why = classify(hw)
    print("  hardware : " + describe(hw))
    print("  profile  : %s - %s" % (profile, PROFILES[profile]["label"]))
    print("  because  : " + why)
    for k in PROFILE_KEYS:
        print("  %-15s= %s" % (k, PROFILES[profile][k]))
    if folder is None:
        return 0

    if not (Path(folder) / CONFIG_NAME).is_file():
        print("  ! no %s in %s" % (CONFIG_NAME, folder))
        return 2
    changes = apply(folder, profile, hw, dry_run=dry)
    verb = "would change" if dry else "changed"
    if not changes:
        print("  config already matches this profile; nothing changed")
    for f, k, old, new in changes:
        print("  %s %s %s: %s -> %s"
              % (verb, f, k, "(not set)" if old is None else old or "(blank)",
                 new))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
