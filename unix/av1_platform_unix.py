#!/usr/bin/env python3
# av1_platform_unix.py
# Mac stand-ins for the spots where the pipeline calls Windows directly:
# drive list and type, keep-awake, memory, killing a stuck tool, disk media
# and GPU stats. Linux paths are in where they were free.
#
# None of this has run on a Mac yet. It was written on Windows and only syntax
# checked, so test it on the actual Mac before trusting any of it.

import os
import platform
import plistlib
import re
import shutil
import subprocess
import sys
from pathlib import Path

VERSION = "0.244"

# The pipeline doesn't import this yet, see README_macOS.md.
IS_MAC = platform.system() == "Darwin"
IS_LINUX = platform.system() == "Linux"

# Mac keeps app data under ~/Library/Application Support, no admin needed.
APP_SUPPORT = Path.home() / "Library" / "Application Support" / "av1_pipeline"
DEFAULT_TOOL_DIRS = (
    Path("/opt/homebrew/bin"),
    Path("/usr/local/bin"),
    APP_SUPPORT / "bin",
)


def _run(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=timeout)
        return p.returncode, p.stdout or b""
    except Exception:
        return 1, b""


# Finds a tool on PATH, then in the usual Homebrew spots.
def find_tool(name):
    p = shutil.which(name)
    if p:
        return p
    for d in DEFAULT_TOOL_DIRS:
        c = d / name
        if c.is_file() and os.access(str(c), os.X_OK):
            return str(c)
    return ""


# Scratch disk picker. Local writable drives only, and diskutil says what kind
# of disk each one is so scratch lands on the fastest.
def list_local_volumes():
    out = []
    if not (IS_MAC or IS_LINUX):
        return out
    seen = set()
    for mount in _mount_points():
        try:
            st = os.statvfs(mount)
        except OSError:
            continue
        if st.f_blocks == 0:
            continue
        total = st.f_frsize * st.f_blocks
        free = st.f_frsize * st.f_bavail
        key = (st.f_fsid, total)
        if key in seen:
            continue
        seen.add(key)
        if not os.access(mount, os.W_OK):
            continue
        out.append({"root": mount, "free": free, "total": total,
                    "media": "unknown", "bus": "", "mbps": 0.0})
    return out


def _mount_points():
    mounts = ["/"]
    rc, raw = _run(["/sbin/mount"] if IS_MAC else ["mount"], 30)
    if rc != 0:
        return mounts
    text = raw.decode("utf-8", "replace")
    for line in text.splitlines():
        m = re.match(r"^(\S+)\s+on\s+(.+?)\s+\((.*)\)\s*$", line)
        if not m:
            continue
        dev, point, opts = m.group(1), m.group(2), m.group(3).lower()
        if not dev.startswith("/dev/"):
            continue
        if "read-only" in opts or "nobrowse" in opts:
            continue
        if any(x in opts for x in ("nfs", "smbfs", "afpfs", "webdav",
                                   "ftp", "cifs")):
            continue
        if point.startswith(("/System", "/private/var/vm", "/dev")):
            continue
        mounts.append(point)
    return mounts


def volume_media_types():
    got = {}
    if not IS_MAC:
        return got
    for mount in _mount_points():
        rc, raw = _run(["diskutil", "info", "-plist", mount], 45)
        if rc != 0 or not raw:
            continue
        try:
            d = plistlib.loads(raw)
        except Exception:
            continue
        solid = bool(d.get("SolidState"))
        internal = bool(d.get("Internal"))
        proto = str(d.get("BusProtocol") or "").lower()
        if solid and (internal or "pci" in proto or "nvme" in proto
                      or "fabric" in proto):
            kind = "nvme"
        elif solid:
            kind = "ssd"
        elif d.get("SolidState") is False:
            kind = "hdd"
        else:
            kind = "unknown"
        got[mount] = {"kind": kind, "bus": proto}
    return got


# Keep-awake. Runs caffeinate for the length of the batch.
_CAFFEINE = {"proc": None}


def sleep_block(active):
    if not IS_MAC:
        return
    if active:
        if _CAFFEINE["proc"] is not None:
            return
        exe = shutil.which("caffeinate") or "/usr/bin/caffeinate"
        try:
            _CAFFEINE["proc"] = subprocess.Popen(
                [exe, "-i", "-s"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            _CAFFEINE["proc"] = None
        return
    p = _CAFFEINE.get("proc")
    if p is not None:
        _CAFFEINE["proc"] = None
        try:
            p.terminate()
            p.wait(timeout=10)
        except Exception:
            try:
                p.kill()
            except Exception:
                pass


# Killing a stuck tool and everything it started. The by-name version runs on
# the failure path, so it can't be allowed to throw.
def kill_tree(pid, timeout=10):
    import signal as _sig
    try:
        os.killpg(os.getpgid(pid), _sig.SIGTERM)
        return True
    except Exception:
        pass
    try:
        os.kill(pid, _sig.SIGTERM)
        return True
    except Exception:
        return False


def kill_tree_by_image(image_name):
    if not image_name:
        return
    name = Path(image_name).name
    if name.lower().endswith(".exe"):
        name = name[:-4]
    try:
        subprocess.run(["pkill", "-TERM", "-f", name],
                       capture_output=True, timeout=30)
    except Exception:
        pass


# Memory and GPU stats. Apple Silicon needs root to read GPU use, so that
# comes back empty and the memory checks just let the job through. That's
# fine on unified memory.
def memory_bytes():
    total = 0
    rc, raw = _run(["sysctl", "-n", "hw.memsize"], 20)
    if rc == 0:
        try:
            total = int(raw.decode().strip())
        except ValueError:
            total = 0
    avail = 0
    try:
        import psutil
        vm = psutil.virtual_memory()
        return vm.total, vm.available
    except Exception:
        pass
    return total, avail


def gpu_snapshot():
    return {}


def gpu_description():
    name = ""
    rc, raw = _run(["sysctl", "-n", "machdep.cpu.brand_string"], 20)
    if rc == 0:
        name = raw.decode("utf-8", "replace").strip()
    cores = 0
    rc, raw = _run(["system_profiler", "SPDisplaysDataType"], 90)
    if rc == 0:
        m = re.search(r"Total Number of Cores:\s*(\d+)",
                      raw.decode("utf-8", "replace"))
        if m:
            cores = int(m.group(1))
    return {"name": name, "gpu_cores": cores,
            "unified_memory": True if IS_MAC else False}


# Self test. Prints what the module can see, run it on the Mac.
def self_test():
    print("av1_platform_unix %s on %s" % (VERSION, platform.platform()))
    print("")
    g = gpu_description()
    print("  chip        : %s" % (g["name"] or "unknown"))
    print("  gpu cores   : %s" % (g["gpu_cores"] or "unknown"))
    tot, avail = memory_bytes()
    print("  memory      : %.1f GB total, %.1f GB available"
          % (tot / 1073741824.0, avail / 1073741824.0))
    print("")
    print("  volumes:")
    media = volume_media_types()
    vols = list_local_volumes()
    if not vols:
        print("    none found - the scratch picker would fall back to the "
              "destination")
    for v in vols:
        kind = (media.get(v["root"]) or {}).get("kind", "unknown")
        print("    %-28s %-8s %8.1f GB free of %8.1f GB"
              % (v["root"], kind, v["free"] / 1073741824.0,
                 v["total"] / 1073741824.0))
    print("")
    print("  tools:")
    for t in ("ffmpeg", "ffprobe", "mkvmerge", "mkvpropedit", "dovi_tool",
              "realesrgan-ncnn-vulkan", "caffeinate", "diskutil"):
        print("    %-24s %s" % (t, find_tool(t) or "NOT FOUND"))
    return 0


if __name__ == "__main__":
    sys.exit(self_test())
