#!/usr/bin/env python3
# av1_accel_macos.py
# Checks which pipeline stages can run on an Apple Silicon GPU. Each stage
# gets tested on its own and falls back on its own. An M3 decodes, scales and
# upscales on the GPU but has no AV1 encoder, so it encodes on the CPU.
#
# It asks ffmpeg what it has, then actually runs each candidate on a one
# second test clip. Only the test run counts. A build can list a hardware
# encoder the chip then refuses, and this project already got burned twice by
# that (libplacebo pq and 10-bit NVENC on an old driver).
#
# First thing to run on a new Mac:
#   python3 av1_accel_macos.py          readable table
#   python3 av1_accel_macos.py --json

import argparse
import json
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

VERSION = "0.244"

# AV1 support by chip, for the report only. The trial encode decides.
APPLE_AV1 = (
    (r"\bM[12]\b", "no AV1 decode or encode in hardware"),
    (r"\bM3\b", "AV1 DECODE in hardware; no AV1 encoder"),
    (r"\bM4\b", "AV1 DECODE in hardware; no AV1 encoder"),
    (r"\bM5 (Pro|Max)\b", "AV1 decode AND encode in hardware"),
    (r"\bM5\b", "AV1 DECODE in hardware; encode only on Pro/Max"),
)


def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace",
                           timeout=timeout)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        return 124, "timed out after %s s" % timeout
    except FileNotFoundError as e:
        return 127, str(e)
    except Exception as e:
        return 125, str(e)


def chip_name():
    rc, out = run(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=20)
    if rc == 0 and out.strip():
        return out.strip().splitlines()[0].strip()
    return platform.processor() or platform.machine() or ""


def chip_av1_note(name):
    for pat, note in APPLE_AV1:
        if re.search(pat, name, re.I):
            return note
    return ""


def gpu_cores():
    rc, out = run(["system_profiler", "SPDisplaysDataType"], timeout=90)
    if rc != 0:
        return 0
    m = re.search(r"Total Number of Cores:\s*(\d+)", out)
    return int(m.group(1)) if m else 0


# What this ffmpeg build lists. A list is not proof it runs.
class Inventory:
    def __init__(self, ffmpeg):
        self.ffmpeg = ffmpeg
        rc, self.encoders = run([ffmpeg, "-hide_banner", "-encoders"], 90)
        rc, self.filters = run([ffmpeg, "-hide_banner", "-filters"], 90)
        rc, self.hwaccels = run([ffmpeg, "-hide_banner", "-hwaccels"], 90)

    def has_encoder(self, name):
        return re.search(r"^\s*\S*\s+%s\s" % re.escape(name),
                         self.encoders, re.M) is not None

    def has_filter(self, name):
        return re.search(r"^\s*\S*\s+%s\s" % re.escape(name),
                         self.filters, re.M) is not None

    def has_hwaccel(self, name):
        return name in [x.strip() for x in self.hwaccels.splitlines()]


# One pipeline stage, its GPU candidates and its CPU fallback.
class Probe:
    def __init__(self, key, title, candidates, cpu):
        self.key = key
        self.title = title
        self.candidates = candidates
        self.cpu = cpu


# One second of H.264 and one PNG to test against.
def _mk_sample(ffmpeg, workdir):
    mp4 = Path(workdir) / "sample.mp4"
    png = Path(workdir) / "frame.png"
    rc, out = run([ffmpeg, "-hide_banner", "-y", "-v", "error",
                   "-f", "lavfi", "-i",
                   "testsrc2=size=640x360:rate=24:d=1",
                   "-c:v", "libx264", "-preset", "ultrafast",
                   "-pix_fmt", "yuv420p", str(mp4)], 180)
    if rc != 0:
        return None, None, out
    rc2, out2 = run([ffmpeg, "-hide_banner", "-y", "-v", "error",
                     "-f", "lavfi", "-i", "testsrc2=size=320x180:d=1",
                     "-frames:v", "1", str(png)], 120)
    return (mp4 if rc == 0 else None,
            png if rc2 == 0 else None, out + out2)


# The stage list. Candidates this build doesn't have get dropped up front, so
# the report can tell "not built in" apart from "built in but broken on this
# Mac".
def build_probes(ff, inv, sample, png, realesrgan, whisper_model):
    p = []
    src = ["-f", "lavfi", "-i", "testsrc2=size=640x360:rate=24:d=1"]
    null = ["-f", "null", "-"]

    dec = []
    if inv.has_hwaccel("videotoolbox") and sample:
        dec.append(("videotoolbox", "hwaccel", "videotoolbox",
                    lambda: [ff, "-hide_banner", "-v", "error",
                             "-hwaccel", "videotoolbox",
                             "-i", str(sample), "-frames:v", "12"] + null))
    p.append(Probe(
        "decode", "Video decode",
        dec,
        ("software decode",
         lambda: ([ff, "-hide_banner", "-v", "error", "-i", str(sample),
                   "-frames:v", "12"] + null) if sample else None)))

    enc = []
    for name in ("av1_videotoolbox", "av1_vt"):
        if inv.has_encoder(name):
            enc.append((name, "encoder", name,
                        (lambda n=name: [ff, "-hide_banner", "-v", "error"]
                         + src + ["-c:v", n, "-b:v", "2M"] + null)))
    cpu_enc = None
    for name in ("libsvtav1", "libaom-av1"):
        if inv.has_encoder(name):
            args = (["-c:v", name, "-crf", "35", "-preset", "8"]
                    if name == "libsvtav1"
                    else ["-c:v", name, "-crf", "35", "-cpu-used", "6"])
            cpu_enc = (name + " (CPU)",
                       lambda a=args: [ff, "-hide_banner", "-v", "error"]
                       + src + a + null)
            break
    p.append(Probe("encode_av1", "AV1 encode", enc,
                   cpu_enc or ("none", lambda: None)))

    sc = []
    if inv.has_filter("scale_vt") and inv.has_hwaccel("videotoolbox") \
            and sample:
        sc.append(("scale_vt", "filter", "scale_vt",
                   lambda: [ff, "-hide_banner", "-v", "error",
                            "-hwaccel", "videotoolbox",
                            "-hwaccel_output_format", "videotoolbox",
                            "-i", str(sample), "-frames:v", "12",
                            "-vf", "scale_vt=w=320:h=180"] + null))
    p.append(Probe(
        "scale", "Scaling", sc,
        ("scale (CPU, lanczos)",
         lambda: [ff, "-hide_banner", "-v", "error"] + src
         + ["-vf", "scale=320:180:flags=lanczos"] + null)))

    di = []
    for name in ("bwdif_videotoolbox", "yadif_videotoolbox"):
        if inv.has_filter(name) and inv.has_hwaccel("videotoolbox") \
                and sample:
            di.append((name, "filter", name,
                       lambda n=name: [ff, "-hide_banner", "-v", "error",
                                       "-hwaccel", "videotoolbox",
                                       "-hwaccel_output_format",
                                       "videotoolbox",
                                       "-i", str(sample), "-frames:v", "12",
                                       "-vf", n] + null))
    p.append(Probe(
        "deinterlace", "Deinterlace", di,
        ("bwdif (CPU)",
         lambda: [ff, "-hide_banner", "-v", "error"] + src
         + ["-vf", "bwdif"] + null)))

    tm = []
    if inv.has_filter("tonemap_videotoolbox") \
            and inv.has_hwaccel("videotoolbox") and sample:
        tm.append(("tonemap_videotoolbox", "filter", "tonemap_videotoolbox",
                   lambda: [ff, "-hide_banner", "-v", "error",
                            "-hwaccel", "videotoolbox",
                            "-hwaccel_output_format", "videotoolbox",
                            "-i", str(sample), "-frames:v", "12",
                            "-vf", "tonemap_videotoolbox=format=nv12"]
                   + null))
    if inv.has_filter("libplacebo"):
        tm.append(("libplacebo (Vulkan/MoltenVK)", "filter", "libplacebo",
                   lambda: [ff, "-hide_banner", "-v", "error",
                            "-init_hw_device", "vulkan"] + src
                   + ["-vf", "libplacebo=colorspace=bt2020nc:"
                             "color_primaries=bt2020:color_trc=smpte2084",
                      "-c:v", "ffv1"] + null))
    cpu_tm = None
    if inv.has_filter("zscale"):
        cpu_tm = ("zscale (CPU)",
                  lambda: [ff, "-hide_banner", "-v", "error"] + src
                  + ["-vf", "zscale=t=linear,zscale=t=smpte2084:m=bt2020nc:"
                            "p=bt2020"] + null)
    else:
        cpu_tm = ("format/colorspace (CPU)",
                  lambda: [ff, "-hide_banner", "-v", "error"] + src
                  + ["-vf", "colorspace=bt709:iall=bt601-6-625:fast=1"]
                  + null)
    p.append(Probe("tonemap", "HDR colour conversion", tm, cpu_tm))

    up = []
    if realesrgan and png:
        up.append(("realesrgan on Metal (ncnn/MoltenVK)", "tool", "-g 0",
                   lambda: [realesrgan, "-i", str(png),
                            "-o", str(Path(png).with_name("up.png")),
                            "-n", "realesr-animevideov3", "-s", "2",
                            "-g", "0", "-t", "64"]))
    p.append(Probe(
        "upscale", "AI upscale (Real-ESRGAN)", up,
        ("lanczos (CPU)",
         lambda: [ff, "-hide_banner", "-v", "error"] + src
         + ["-vf", "scale=1280:720:flags=lanczos"] + null)))

    wh = []
    if inv.has_filter("whisper") and whisper_model:
        wh.append(("whisper use_gpu=true (Metal)", "filter", "whisper",
                   lambda: [ff, "-hide_banner", "-v", "error",
                            "-f", "lavfi",
                            "-i", "sine=frequency=440:duration=2",
                            "-af", "whisper=model=%s:use_gpu=true:"
                                   "destination=-:format=srt"
                                   % whisper_model] + null))
    cpu_wh = ("whisper use_gpu=false (CPU)",
              (lambda: [ff, "-hide_banner", "-v", "error", "-f", "lavfi",
                        "-i", "sine=frequency=440:duration=2",
                        "-af", "whisper=model=%s:use_gpu=false:"
                               "destination=-:format=srt" % whisper_model]
               + null) if (whisper_model and inv.has_filter("whisper"))
              else (lambda: None))
    p.append(Probe("whisper", "Speech recognition", wh, cpu_wh))

    return p


def probe_all(ffmpeg, realesrgan="", whisper_model="", log=print):
    inv = Inventory(ffmpeg)
    results = []
    with tempfile.TemporaryDirectory(prefix="av1accel_") as wd:
        sample, png, mkerr = _mk_sample(ffmpeg, wd)
        if sample is None:
            log("  ! could not generate a test clip; is this ffmpeg "
                "working at all?")
            log("    " + (mkerr or "")[-300:])
        for pr in build_probes(ffmpeg, inv, sample, png, realesrgan,
                               whisper_model):
            entry = {"component": pr.key, "title": pr.title,
                     "gpu": False, "chosen": "", "tried": [],
                     "detail": ""}
            for label, kind, name, build in pr.candidates:
                cmd = build()
                if not cmd:
                    continue
                rc, out = run(cmd, 300)
                entry["tried"].append({"what": label, "rc": rc,
                                       "ok": rc == 0})
                if rc == 0:
                    entry["gpu"] = True
                    entry["chosen"] = label
                    break
                entry["detail"] = _first_cause(out)
            if not entry["chosen"]:
                label, build = pr.cpu
                cmd = build()
                if cmd is None:
                    entry["chosen"] = label
                    entry["detail"] = entry["detail"] or "not available"
                    entry["failed"] = True
                else:
                    rc, out = run(cmd, 600)
                    entry["chosen"] = label
                    entry["tried"].append({"what": label, "rc": rc,
                                           "ok": rc == 0})
                    if rc != 0:
                        entry["failed"] = True
                        entry["detail"] = _first_cause(out)
            results.append(entry)
    name = chip_name()
    return {"version": VERSION,
            "chip": name,
            "chip_av1": chip_av1_note(name),
            "gpu_cores": gpu_cores(),
            "macos": platform.mac_ver()[0],
            "arch": platform.machine(),
            "ffmpeg": ffmpeg,
            "components": results}


# Pulls the line most likely to hold the real error out of a failed run.
def _first_cause(text):
    for line in (text or "").splitlines():
        low = line.lower()
        if any(w in low for w in ("no such", "not supported", "unsupported",
                                  "cannot", "unable", "invalid", "unknown",
                                  "failed", "error while", "not found")):
            return line.strip()[:200]
    lines = [x.strip() for x in (text or "").splitlines() if x.strip()]
    return lines[-1][:200] if lines else ""


# Report table: chip, macOS, ffmpeg, then each stage and where it ran.
def format_report(rep):
    out = []
    out.append("AV1 pipeline - Apple Silicon acceleration report %s"
               % rep["version"])
    out.append("=" * 66)
    out.append("  chip       : %s" % (rep["chip"] or "unknown"))
    if rep["chip_av1"]:
        out.append("               %s" % rep["chip_av1"])
    if rep["gpu_cores"]:
        out.append("  gpu cores  : %d" % rep["gpu_cores"])
    out.append("  macOS      : %s  (%s)" % (rep["macos"] or "?",
                                            rep["arch"]))
    out.append("  ffmpeg     : %s" % rep["ffmpeg"])
    out.append("")
    out.append("  %-22s %-5s %s" % ("stage", "where", "using"))
    out.append("  " + "-" * 62)
    for c in rep["components"]:
        where = "GPU" if c["gpu"] else "cpu"
        if c.get("failed"):
            where = "FAIL"
        out.append("  %-22s %-5s %s" % (c["title"], where, c["chosen"]))
        if not c["gpu"] and c.get("detail"):
            out.append("  %-22s       (%s)" % ("", c["detail"][:80]))
    out.append("")
    gpu_n = sum(1 for c in rep["components"] if c["gpu"])
    out.append("  %d of %d stages on the GPU."
               % (gpu_n, len(rep["components"])))
    enc = [c for c in rep["components"] if c["component"] == "encode_av1"]
    if enc and not enc[0]["gpu"]:
        out.append("")
        out.append("  The AV1 ENCODE is on the CPU. On an M3 or M4 that is")
        out.append("  correct and not a fault: those chips decode AV1 in")
        out.append("  hardware but have no AV1 encoder. Everything else")
        out.append("  above that says GPU still runs on the GPU.")
    bad = [c for c in rep["components"] if c.get("failed")]
    if bad:
        out.append("")
        out.append("  BROKEN: %s" % ", ".join(c["title"] for c in bad))
        out.append("  Neither the GPU nor the CPU route works for these.")
        out.append("  That is an ffmpeg build problem, not a hardware one.")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Probe which pipeline stages can run on this Mac's "
                    "GPU. Each stage is tested and falls back on its own.")
    ap.add_argument("--ffmpeg", default="")
    ap.add_argument("--realesrgan", default="")
    ap.add_argument("--whisper-model", default="")
    ap.add_argument("--json", action="store_true",
                    help="machine readable output")
    ap.add_argument("--out", default="",
                    help="also write the JSON report here")
    a = ap.parse_args(argv)

    ff = a.ffmpeg or shutil.which("ffmpeg") or ""
    if not ff:
        print("ffmpeg not found on PATH. Install it first "
              "(brew install ffmpeg).")
        return 2
    sr = a.realesrgan or shutil.which("realesrgan-ncnn-vulkan") or ""
    wm = a.whisper_model
    if not wm:
        for cand in (Path.home() / "Library/Application Support/av1_pipeline"
                     / "whisper" / "ggml-large-v3-turbo.bin",
                     Path("/usr/local/share/whisper/ggml-large-v3-turbo.bin"),
                     Path("/opt/homebrew/share/whisper/"
                          "ggml-large-v3-turbo.bin")):
            if cand.is_file():
                wm = str(cand)
                break

    rep = probe_all(ff, sr, wm, log=print)
    if a.json:
        print(json.dumps(rep, indent=1))
    else:
        print(format_report(rep))
    if a.out:
        try:
            Path(a.out).write_text(json.dumps(rep, indent=1),
                                   encoding="utf-8")
        except OSError as e:
            print("could not write %s: %s" % (a.out, e))
    return 0


if __name__ == "__main__":
    sys.exit(main())
