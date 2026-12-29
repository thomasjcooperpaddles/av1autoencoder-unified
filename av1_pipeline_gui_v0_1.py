#!/usr/bin/env python3
# av1_pipeline_gui_v0_1.py
# Window for av1_pipeline_v0_1.py. The pipeline runs as a child process and
# does all the encoding, this just drives it, shows its log and keeps the
# common flags handy. Closing the window mid run is fine, the journal picks up
# where it left off.
#
# Folder boxes start from av1_pipeline_config.txt. Folders picked here are
# saved in gui_settings.json, delete that file to go back to the config.
#
# --smoke runs a scripted analyze pass for automated checks, folders come from
# AV1GUI_SMOKE_SRC and AV1GUI_SMOKE_DST.

# Standard library only, so it runs on any Python with tkinter.
import json
import os
import queue
import re
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import ttk, filedialog, messagebox

HERE = Path(__file__).resolve().parent
PIPELINE = HERE / "av1_pipeline_v0_1.py"


# Title shows the VERSION read out of the pipeline file Start will run.
def _pipeline_version():
    try:
        m = re.search(r'^VERSION = "([0-9.]+)"',
                      PIPELINE.read_text(encoding="utf-8", errors="replace"),
                      re.M)
        return m.group(1) if m else "?"
    except OSError:
        return "?"


APP_TITLE = "AV1 Pipeline V%s" % _pipeline_version()
SETTINGS = HERE / "gui_settings.json"
CONFIG = HERE / "av1_pipeline_config.txt"
LOG_CAP_LINES = 4000
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
# Upscale models, fastest first. Timed on the 5060 Ti for an hour of 480i:
# animevideov3 1.7 h, general-x4v3 3.0 h, x4plus-anime 14.6 h. Plain x4plus
# is left off on purpose, it's 43 h a film.
SR_MODELS = ["realesr-animevideov3", "realesr-general-x4v3",
             "realesrgan-x4plus-anime"]
LOG_MODES = ["Output folder", "Software folder", "Custom"]
ENCODERS = ["auto", "nvenc", "svtav1"]
AUDIO_MODES = ["auto", "copy", "opus", "aac"]
TARGET_RES = ["1080p", "4K", "720p", "480p"]
TARGET_RES_FLAG = {"1080p": "1080", "4K": "2160", "720p": "720",
                   "480p": "480"}

# Defaults are not the first item in each list. The lists read fastest or
# safest first, the defaults are what this machine actually wants.
DEFAULT_SR_MODEL = "realesr-general-x4v3"
DEFAULT_ENCODER = "nvenc"
# auto copies the original audio untouched and only encodes the boosted a1
# (0.297, it was opus before).
DEFAULT_AUDIO_MODE = "auto"
# 4K since 0.297, taller than 1080 passes through at its own size (0.298).
# This is library-wide so it always comes from the config and never gets
# saved to gui_settings.json.
DEFAULT_TARGET_RES = "4K"

# Regexes that pull progress out of the log for the status bar.
RE_FILE = re.compile(r"\[(\d+)/(\d+)\]\s+(.+?)\s+\(")
RE_PROG = re.compile(r"encode\s+(\S+):\s+([0-9.]+)\s+pct.+speed\s+(\S+)")
# "sr chunk 3/5  60.0 pct  0.45x realtime". Until 0.319 this missed the "pct"
# part, so the status bar stood still through every AI upscale.
RE_SR   = re.compile(
    r"sr chunk\s+(\d+)/(\d+)\s+([0-9.]+)\s+pct\s+([0-9.]+)x")
RE_DONE = re.compile(r"run complete:")


# Reads the same config file the pipeline reads.
def read_config():
    cfg = {}
    try:
        text = CONFIG.read_text(encoding="utf-8")
    except OSError:
        return cfg
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or "=" not in line:
            continue
        key, val = line.split("=", 1)
        cfg[key.strip().lower()] = val.strip()
    return cfg


def as_bool(v, default=False):
    if v is None:
        return default
    return str(v).strip().lower() not in ("0", "", "no", "off", "false")


# Window settings to pipeline flags. The on/off switches, --target-res,
# --limit and --log-dir only go in when set, so the config decides otherwise.
def build_args(py, pipeline, s):
    a = [str(py), "-u", str(pipeline), "--src", s["src"], "--dst", s["dst"]]
    if s.get("analyze"):
        a.append("--analyze-only")
    if s.get("retry"):
        a.append("--retry-failed")
    if s.get("no_sr"):
        a.append("--no-sr")
    tr = TARGET_RES_FLAG.get((s.get("target_res") or "").strip())
    if tr:
        a += ["--target-res", tr]
    if s.get("cap_res"):
        a.append("--cap-res")
    if s.get("no_subs"):
        a.append("--no-subs")
    if s.get("force"):
        a.append("--force")
    if int(s.get("limit", 0) or 0) > 0:
        a += ["--limit", str(int(s["limit"]))]
    a += ["--min-free-gb", str(float(s.get("minfree", 20) or 20))]
    ld = (s.get("log_dir") or "").strip()
    if ld:
        a += ["--log-dir", ld]
    am = (s.get("audio_mode") or "").strip()
    if am:
        a += ["--audio-mode", am]
    st = str(s.get("sr_strength", "")).strip()
    if st:
        a += ["--sr-strength", str(int(float(st)))]
    enc = (s.get("encoder") or "").strip()
    if enc:
        a += ["--encoder", enc]
    model = s.get("sr_model", "").strip()
    if model:
        a += ["--sr-model", model]
    return a


# Hover tooltips, plain tk.
class Tip:
    def __init__(self, widget, text, delay=450, width=460):
        self.widget = widget
        self.text = text
        self.delay = delay
        self.width = width
        self.win = None
        self.after_id = None
        widget.bind("<Enter>", self.schedule, add="+")
        widget.bind("<Leave>", self.hide, add="+")
        widget.bind("<ButtonPress>", self.hide, add="+")

    def schedule(self, _=None):
        self.cancel()
        self.after_id = self.widget.after(self.delay, self.show)

    def cancel(self):
        if self.after_id:
            try:
                self.widget.after_cancel(self.after_id)
            except Exception:
                pass
            self.after_id = None

    def show(self):
        if self.win or not self.text:
            return
        try:
            x = self.widget.winfo_rootx() + 18
            y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
        except Exception:
            return
        self.win = tk.Toplevel(self.widget)
        self.win.wm_overrideredirect(True)
        self.win.wm_geometry("+%d+%d" % (x, y))
        tk.Label(self.win, text=self.text, justify="left",
                 background="#ffffe0", foreground="#000000",
                 relief="solid", borderwidth=1, padx=8, pady=6,
                 wraplength=self.width).pack()

    def hide(self, _=None):
        self.cancel()
        if self.win:
            try:
                self.win.destroy()
            except Exception:
                pass
            self.win = None


def tip(widget, text):
    Tip(widget, text)
    return widget


# Tooltip text. Acronyms spelled out so nobody needs the manual open.
TIPS = {
"src": "Folder the files are read from.\n\n"
       "Subfolders are read too, and the same subfolder layout is "
       "recreated in the destination. Files under 5 MB are ignored.\n\n"
       "Source files are only ever read. Nothing here is moved, "
       "changed, or deleted.",

"dst": "Folder the finished files are written to.\n\n"
       "Also holds _journal.json (what is finished), a failed folder "
       "with one diagnostic file per file that did not make it, and "
       "_analysis_report.txt after an Analyze only pass.\n\n"
       "It cannot be inside the source folder, or the other way round.",

"logdir": "Where pipeline.log and av1_trace.log are written.\n\n"
          "Output folder: a logs folder inside the destination. This is "
          "the default and keeps each batch's logs with its results.\n"
          "Software folder: beside the program, so logs build up in one "
          "place across every batch.\n"
          "Custom: anywhere you like.\n\n"
          "pipeline.log is the readable one. av1_trace.log is the deep "
          "debug trace and is the file to send when something breaks.",

"analyze": "Read every file, work out what would be done to it, write "
           "_analysis_report.txt, and encode nothing.\n\n"
           "Costs a few seconds per file and no GPU time. Worth running "
           "before any large batch so you can check the plan first.",

"retry": "Clear the failed marks from the journal so files that failed "
         "on an earlier run are queued again.\n\n"
         "Use after fixing whatever caused the failure. Without this, "
         "failed files stay skipped.",

"force": "Re-encode files even when the journal already says done.\n\n"
         "Normally a finished file is skipped forever. Tick this when "
         "you have changed settings and want the same files done again. "
         "Existing output files are overwritten.",

"limit": "Stop after this many files. 0 means the whole queue.\n\n"
         "Set it to 1 for a first test on a new setting, so you get one "
         "result to look at instead of a full batch.",

"minfree": "GB stands for gigabytes. The run stops before starting a "
           "file if free space on the destination drive is below this.\n\n"
           "Raise it if the drive is getting tight. An encode that runs "
           "out of space part way through wastes the whole file.",

"encoder": "Which encoder does the work.\n\n"
           "auto: test the GPU at startup and fall back to the CPU if it "
           "cannot encode AV1. Right for almost everyone, and it goes "
           "back to the GPU on its own once the GPU works again.\n"
           "nvenc: force the GPU. The run stops if it will not start.\n"
           "svtav1: force the CPU encoder and skip the GPU test.\n\n"
           "NVENC is the encoder chip on the NVIDIA card. AV1 ENCODE "
           "arrived with Ada:\n"
           "  RTX 50 series (Blackwell)  - yes\n"
           "  RTX 40 series (Ada)        - yes\n"
           "  RTX 30 series (Ampere)     - no, decode only\n"
           "  RTX 20 / GTX 16 and older  - no\n\n"
           "An RTX 30 series card is not a fault and needs no fixing: "
           "the run moves to the CPU encoder by itself and every file "
           "still completes. Even on a card that can encode AV1, the "
           "ffmpeg build and the driver have to agree on the NVENC API "
           "version, and ffmpeg is sometimes ahead of the newest driver. "
           "The CPU encoder is slower but the quality is at least as "
           "good, so a batch can keep running either way.",

"srmodel": "SR stands for super resolution, the AI upscaler used on "
           "files smaller than 1080 lines. The tool is Real-ESRGAN.\n\n"
           "The difference between these is TIME, not quality ceiling "
           "and not video memory - all three peak well under this "
           "card's limit. Measured at 720x480, per hour of 480i:\n\n"
           "realesr-general-x4v3: 3.0 h. DEFAULT. Twice the depth of the "
           "one below; better on live action and mixed material.\n"
           "realesr-animevideov3: 1.7 h. Anime and cartoons, and nearly "
           "twice as fast - the right pick for an animation batch.\n"
           "realesrgan-x4plus-anime: 14.6 h. A heavier network tuned "
           "for anime line art. Nine times slower than the default for "
           "a difference you may not see on a downscale to 1080.\n\n"
           "Only used on sources under 1080 lines. Anything already "
           "1080 or larger ignores this.",

"audio": "What happens to the ORIGINAL audio tracks.\n\n"
         "The layout is fixed: a1 English dialogue-boosted stereo "
         "(always Opus, the default track), a2 English original, a3 "
         "Japanese original. This choice decides what a2 and a3 are.\n\n"
         "auto: the master itself, copied untouched, when it is a codec "
         "every player handles (AC3, E-AC3, AAC, DTS and DTS-HD MA, "
         "TrueHD, FLAC, MP3, Opus, PCM); lossless FLAC for anything more "
         "awkward. Nothing is lost. The default.\n"
         "copy: the same, but copies even an awkward codec.\n"
         "opus: re-encode the originals to Opus. Much smaller, lossy.\n"
         "aac: re-encode the originals to AAC.\n\n"
         "Re-encoding audio that is already lossy loses a little every "
         "time, so copying is the honest answer when the source codec "
         "is fine. Surround is kept as surround; a1 is already the "
         "stereo downmix.",

"srstrength": "How much of the AI upscale to keep, 0 to 100.\n\n"
              "The upscaler looks at one frame at a time with no memory "
              "of the frame before it, so it invents slightly different "
              "detail every frame. On a still background that reads as "
              "crawling or shimmering. Tools like Topaz avoid this by "
              "feeding the model several frames at once, which is a "
              "property of the model and cannot be added here.\n\n"
              "This blends the model output back towards a plain lanczos "
              "upscale instead. 100 is the raw model with all its "
              "shimmer, 0 is no AI at all, 50 keeps half the invented "
              "detail and roughly halves the flicker. Drop it further if "
              "backgrounds still crawl.\n\n"
              "A temporal stabiliser runs after the blend as well. Turn "
              "that off in the config file if you ever need to.",

"capres": "Make the Target a hard ceiling: nothing finishes taller "
          "than it.\n\n"
          "The Target already brings every taller film down to it - "
          "except a film that is already AV1, whose picture is normally "
          "copied untouched at its own size, however tall. With this "
          "ticked, an AV1 film taller than the Target is encoded down "
          "to it like any other. Example: Target 1080p with a 4K AV1 "
          "film gives a 1080p file instead of a 4K one.\n\n"
          "Smaller films are still upconverted exactly as before, and "
          "an AV1 film at or under the Target is still copied. Unticked "
          "changes nothing.\n\n"
          "Re-encoding an AV1 picture costs a little quality, which is "
          "why copying is the default.\n\n"
          "This box starts from cap_to_target in "
          "av1_pipeline_config.txt every time the window opens, and a "
          "change here applies to this run only.",

"nosr": "Skip the AI upscaler and use lanczos instead.\n\n"
        "Lanczos is an ordinary maths based resize. It is far faster, "
        "measured in minutes rather than hours, and noticeably softer. "
        "Useful for a quick pass or when the GPU is needed elsewhere.\n\n"
        "This box starts from no_sr in av1_pipeline_config.txt every "
        "time the window opens, and a change here applies to this run "
        "only. To change it for good, edit the config file.",

"nosubs": "Skip making subtitles with whisper.\n\n"
          "Normally, when a wanted language has no subtitle track, the "
          "speech in the file's own audio is transcribed to make one. "
          "Because the timings come from that audio it is always in "
          "sync, but it is slow: roughly a fifth of the running time of "
          "the file, on top of the encode.\n\n"
          "Ticking this skips that step entirely. Subtitle tracks "
          "already in the source are still carried across untouched.",

"targetres": "How many lines of actual picture to aim for. Bars are "
             "never counted, so a letterboxed film is measured on the "
             "picture inside them.\n\n"
             "4K is the default: any picture taller than 1080 lines "
             "once the bars are off passes through at its own size - "
             "a 4K film stays 4K, a 2.39:1 scope title keeps its 1608 "
             "lines, a 1440p source stays 1440p. Only a picture taller "
             "than 2160 lines comes down to 2160. 1080p brings every "
             "source to 1080, taller ones included.\n\n"
             "720p and 480p finish EVERY file at that height - bigger "
             "ones brought down, smaller ones upscaled to it - as the "
             "same AV1 MKV. For a small screen or a slow link.\n\n"
             "Nothing is scaled up past 1080 lines. A DVD or a 1080p "
             "Blu-ray is still finished at 1080p - the AI upscaler "
             "never aims above 1080 lines, because inventing 4K detail "
             "from a smaller source bakes in artifacts permanently.\n\n"
             "Films from 1080p up aim for 10 GB at the best quality that "
             "fits. A film whose source is 10 GB or less is encoded to its "
             "source's own size instead. If holding the quality floor "
             "means going over 10 GB, the file goes over and the log "
             "says so.\n\n"
             "This box starts from target_res in av1_pipeline_config.txt "
             "every time the window opens, and a change here applies to "
             "this run only. To change it for good, edit the config file.",

"start": "Begin the run.\n\n"
         "Largest file goes first, on purpose: big files take longest "
         "and tell you most about whether the settings are right.",

"stop": "Stop the run NOW. The pipeline and everything it started "
        "(ffmpeg, the upscaler) are ended at once; it does not wait for "
        "the current file.\n\n"
        "Finished files are kept. The journal remembers what completed, "
        "so pressing Start again picks up where this left off - the file "
        "that was in progress starts again from the beginning, and the "
        "next run clears the working files it left behind.",

"selftest": "Run the program's internal checks.\n\n"
            "Touches no files and needs no GPU. Takes about a second. "
            "Good first thing to press after installing or updating.",

"opendst": "Open the destination folder in Explorer.",

"opentrace": "Open av1_trace.log, the deep debug log.\n\n"
             "This is the file to send when something goes wrong. It "
             "holds every command that was run and the errors they "
             "produced.",

"log": "Live output from the run.\n\n"
       "CQ is constant quality, the encoder's quality dial, roughly 16 "
       "to 30 where lower means bigger and better. bpp is bits per "
       "pixel, used to judge how good the source is. NVENC is the "
       "encoding chip on the NVIDIA card. VMAF is a quality score used "
       "to check a re-encode did not lose anything.",
}


# Main window.
class App:
    def __init__(self, root, smoke=False):
        self.root = root
        self.smoke = smoke
        self.smoke_ok = False
        self.p = None
        self.q = queue.Queue()
        self.cur = ""
        root.title(APP_TITLE)
        root.geometry("900x620")
        root.protocol("WM_DELETE_WINDOW", self.on_close)

        frm = ttk.Frame(root, padding=8)
        frm.pack(fill="both", expand=True)

        self.src = tk.StringVar()
        self.dst = tk.StringVar()
        self.analyze = tk.BooleanVar(value=False)
        self.retry = tk.BooleanVar(value=False)
        self.no_sr = tk.BooleanVar(value=False)
        self.cap_res = tk.BooleanVar(value=False)
        self.no_subs = tk.BooleanVar(value=False)
        self.force = tk.BooleanVar(value=False)
        self.limit = tk.StringVar(value="0")
        self.minfree = tk.StringVar(value="20")
        self.sr_model = tk.StringVar(value=DEFAULT_SR_MODEL)
        self.encoder = tk.StringVar(value=DEFAULT_ENCODER)
        self.sr_strength = tk.StringVar(value="50")
        self.audio_mode = tk.StringVar(value=DEFAULT_AUDIO_MODE)
        self.target_res = tk.StringVar(value=DEFAULT_TARGET_RES)
        self.log_mode = tk.StringVar(value=LOG_MODES[0])
        self.log_custom = tk.StringVar()

        ttk.Label(frm, text="Source").grid(row=0, column=0, sticky="w")
        e_src = ttk.Entry(frm, textvariable=self.src)
        e_src.grid(row=0, column=1, sticky="ew", padx=4)
        tip(e_src, TIPS["src"])
        ttk.Button(frm, text="Browse",
                   command=self.pick_src).grid(row=0, column=2)

        ttk.Label(frm, text="Destination").grid(row=1, column=0, sticky="w")
        e_dst = ttk.Entry(frm, textvariable=self.dst)
        e_dst.grid(row=1, column=1, sticky="ew", padx=4)
        tip(e_dst, TIPS["dst"])
        ttk.Button(frm, text="Browse",
                   command=self.pick_dst).grid(row=1, column=2)

        ttk.Label(frm, text="Log folder").grid(row=2, column=0, sticky="w")
        logrow = ttk.Frame(frm)
        logrow.grid(row=2, column=1, columnspan=2, sticky="ew", padx=4)
        c_log = ttk.Combobox(logrow, textvariable=self.log_mode, width=22,
                             values=LOG_MODES, state="readonly")
        c_log.pack(side="left")
        c_log.bind("<<ComboboxSelected>>", self.on_log_mode)
        tip(c_log, TIPS["logdir"])
        self.e_logcustom = ttk.Entry(logrow, textvariable=self.log_custom,
                                     state="disabled")
        self.e_logcustom.pack(side="left", fill="x", expand=True, padx=4)
        tip(self.e_logcustom, TIPS["logdir"])
        self.b_logbrowse = ttk.Button(logrow, text="Browse",
                                      command=self.pick_log,
                                      state="disabled")
        self.b_logbrowse.pack(side="left")

        opts = ttk.Frame(frm)
        opts.grid(row=3, column=0, columnspan=3, sticky="w", pady=4)
        tip(ttk.Checkbutton(opts, text="Analyze only",
                            variable=self.analyze), TIPS["analyze"]
            ).pack(side="left")
        tip(ttk.Checkbutton(opts, text="Retry failed",
                            variable=self.retry), TIPS["retry"]
            ).pack(side="left", padx=8)
        tip(ttk.Checkbutton(opts, text="Force redo",
                            variable=self.force), TIPS["force"]
            ).pack(side="left", padx=8)
        tip(ttk.Label(opts, text="Limit (0 = all)"),
            TIPS["limit"]).pack(side="left")
        tip(ttk.Spinbox(opts, from_=0, to=99999, width=6,
                        textvariable=self.limit), TIPS["limit"]
            ).pack(side="left", padx=4)
        tip(ttk.Label(opts, text="Min free GB"),
            TIPS["minfree"]).pack(side="left")
        tip(ttk.Spinbox(opts, from_=1, to=5000, width=6,
                        textvariable=self.minfree), TIPS["minfree"]
            ).pack(side="left", padx=4)

        sr_row = ttk.Frame(frm)
        sr_row.grid(row=4, column=0, columnspan=3, sticky="w", pady=2)
        tip(ttk.Label(sr_row, text="Target"),
            TIPS["targetres"]).pack(side="left")
        tip(ttk.Combobox(sr_row, textvariable=self.target_res, width=7,
                         values=TARGET_RES, state="readonly"),
            TIPS["targetres"]).pack(side="left", padx=(4, 6))
        tip(ttk.Checkbutton(sr_row, text="Cap at target",
                            variable=self.cap_res),
            TIPS["capres"]).pack(side="left", padx=(0, 12))
        tip(ttk.Label(sr_row, text="Audio"),
            TIPS["audio"]).pack(side="left")
        tip(ttk.Combobox(sr_row, textvariable=self.audio_mode, width=7,
                         values=AUDIO_MODES, state="readonly"),
            TIPS["audio"]).pack(side="left", padx=(4, 12))
        tip(ttk.Label(sr_row, text="Encoder"),
            TIPS["encoder"]).pack(side="left")
        tip(ttk.Combobox(sr_row, textvariable=self.encoder, width=8,
                         values=ENCODERS, state="readonly"),
            TIPS["encoder"]).pack(side="left", padx=4)
        tip(ttk.Label(sr_row, text="SR model"),
            TIPS["srmodel"]).pack(side="left", padx=(12, 0))
        tip(ttk.Combobox(sr_row, textvariable=self.sr_model, width=26,
                         values=SR_MODELS, state="readonly"),
            TIPS["srmodel"]).pack(side="left", padx=4)
        tip(ttk.Label(sr_row, text="AI strength %"),
            TIPS["srstrength"]).pack(side="left", padx=(12, 0))
        tip(ttk.Spinbox(sr_row, from_=0, to=100, increment=5, width=5,
                        textvariable=self.sr_strength),
            TIPS["srstrength"]).pack(side="left", padx=4)

        skips = ttk.Frame(frm)
        skips.grid(row=5, column=0, columnspan=3, sticky="w", pady=2)
        tip(ttk.Checkbutton(skips, text="Skip SR (lanczos fallback)",
                            variable=self.no_sr), TIPS["nosr"]
            ).pack(side="left")
        tip(ttk.Checkbutton(skips, text="Skip generate subtitles",
                            variable=self.no_subs), TIPS["nosubs"]
            ).pack(side="left", padx=12)

        btns = ttk.Frame(frm)
        btns.grid(row=6, column=0, columnspan=3, sticky="w", pady=4)
        self.b_start = ttk.Button(btns, text="Start", command=self.start)
        self.b_start.pack(side="left")
        tip(self.b_start, TIPS["start"])
        self.b_stop = ttk.Button(btns, text="Stop", command=self.stop,
                                 state="disabled")
        self.b_stop.pack(side="left", padx=6)
        tip(self.b_stop, TIPS["stop"])
        tip(ttk.Button(btns, text="Selftest",
                       command=lambda: self.start(extra=["--selftest"])),
            TIPS["selftest"]).pack(side="left", padx=6)
        tip(ttk.Button(btns, text="Open destination",
                       command=self.open_dst),
            TIPS["opendst"]).pack(side="left", padx=6)
        tip(ttk.Button(btns, text="Open trace log",
                       command=self.open_trace),
            TIPS["opentrace"]).pack(side="left", padx=6)

        self.status = tk.StringVar(value="idle")
        ttk.Label(frm, textvariable=self.status,
                  anchor="w").grid(row=7, column=0, columnspan=3, sticky="ew")

        self.log = tk.Text(frm, wrap="none", state="disabled", height=20)
        self.log.grid(row=8, column=0, columnspan=3, sticky="nsew")
        tip(self.log, TIPS["log"])
        sb = ttk.Scrollbar(frm, orient="vertical", command=self.log.yview)
        sb.grid(row=8, column=3, sticky="ns")
        self.log.configure(yscrollcommand=sb.set)

        frm.columnconfigure(1, weight=1)
        frm.rowconfigure(8, weight=1)

        self.load_settings()
        root.after(120, self.poll)
        if smoke:
            self.src.set(os.environ.get("AV1GUI_SMOKE_SRC", ""))
            self.dst.set(os.environ.get("AV1GUI_SMOKE_DST", ""))
            self.analyze.set(True)
            self.minfree.set("1")
            root.after(400, self.start)
            root.after(180000, self.smoke_timeout)

    def running(self):
        return self.p is not None and self.p.poll() is None

    def err(self, msg):
        if self.smoke:
            print("SMOKE-ERR " + msg, file=sys.stderr)
            self.root.destroy()
            return
        messagebox.showerror(APP_TITLE, msg)

    def append(self, line):
        self.log.configure(state="normal")
        self.log.insert("end", line + "\n")
        n = int(self.log.index("end-1c").split(".")[0])
        if n > LOG_CAP_LINES:
            self.log.delete("1.0", "%d.0" % (n - LOG_CAP_LINES))
        self.log.see("end")
        self.log.configure(state="disabled")

    def parse(self, line):
        m = RE_FILE.search(line)
        if m:
            self.cur = "file %s/%s  %s" % (m.group(1), m.group(2), m.group(3))
            self.status.set(self.cur)
        m = RE_PROG.search(line)
        if m:
            self.status.set("%s  |  %s  %s pct  %s"
                            % (self.cur, m.group(1), m.group(2), m.group(3)))
        m = RE_SR.search(line)
        if m:
            self.status.set("%s  |  AI upscale %s/%s  %s pct  %sx"
                            % (self.cur, m.group(1), m.group(2), m.group(3),
                               m.group(4)))
        if RE_DONE.search(line):
            self.smoke_ok = True

    def log_dir_value(self):
        mode = self.log_mode.get()
        if mode == LOG_MODES[1]:
            return str(HERE)
        if mode == LOG_MODES[2]:
            return self.log_custom.get().strip()
        return ""

    def on_log_mode(self, _=None):
        custom = self.log_mode.get() == LOG_MODES[2]
        self.e_logcustom.configure(state="normal" if custom else "disabled")
        self.b_logbrowse.configure(state="normal" if custom else "disabled")

    def pick_log(self):
        d = filedialog.askdirectory(title="Pick the log folder")
        if d:
            self.log_custom.set(d)

    def pick_src(self):
        d = filedialog.askdirectory(title="Pick the SOURCE folder")
        if d:
            self.src.set(d)

    def pick_dst(self):
        d = filedialog.askdirectory(title="Pick the DESTINATION folder")
        if d:
            self.dst.set(d)

    # Start saves the settings first, launches the pipeline and starts a thread
    # reading its output. Stop kills the whole process tree on Windows so ffmpeg
    # dies too.
    def start(self, extra=None):
        if self.running():
            return
        if not PIPELINE.exists():
            self.err("av1_pipeline_v0_1.py is not next to this GUI file")
            return
        if extra is None:
            s = {"src": self.src.get().strip(), "dst": self.dst.get().strip(),
                 "analyze": self.analyze.get(), "retry": self.retry.get(),
                 "no_sr": self.no_sr.get(),
                 "no_subs": self.no_subs.get(),
                 "target_res": self.target_res.get(),
                 "cap_res": self.cap_res.get(),
                 "force": self.force.get(), "sr_model": self.sr_model.get(),
                 "limit": self.limit.get(), "minfree": self.minfree.get(),
                 "log_dir": self.log_dir_value(),
                 "encoder": self.encoder.get(),
                 "sr_strength": self.sr_strength.get(),
                 "audio_mode": self.audio_mode.get()}
            if self.log_mode.get() == LOG_MODES[2] and not s["log_dir"]:
                self.err("pick a log folder, or switch back to Output folder")
                return
            if not s["src"] or not Path(s["src"]).is_dir():
                self.err("pick a source folder that exists")
                return
            if not s["dst"]:
                self.err("pick a destination folder")
                return
            try:
                cmd = build_args(sys.executable, PIPELINE, s)
            except (ValueError, TypeError):
                self.err("limit and min free GB need plain numbers")
                return
            self.save_settings()
        else:
            cmd = [str(sys.executable), "-u", str(PIPELINE)] + extra
        flags = NOWIN
        try:
            self.p = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True,
                                      encoding="utf-8", errors="replace",
                                      creationflags=flags, cwd=str(HERE))
        except Exception as e:
            self.err("could not start the pipeline: %s" % e)
            return
        self.append(">>> " + " ".join(cmd))
        self.status.set("running")
        self.b_start.configure(state="disabled")
        self.b_stop.configure(state="normal")
        threading.Thread(target=self.reader, daemon=True).start()

    def stop(self):
        if not self.running():
            return
        if not self.smoke and not messagebox.askyesno(
                APP_TITLE, "Stop the run? The journal resumes it later."):
            return
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(self.p.pid),
                                "/T", "/F"], capture_output=True,
                               creationflags=NOWIN)
            else:
                self.p.terminate()
        except Exception:
            pass

    def reader(self):
        try:
            for line in self.p.stdout:
                self.q.put(line.rstrip("\n"))
        except Exception:
            pass
        self.p.wait()
        self.q.put(None)

    def poll(self):
        try:
            while True:
                line = self.q.get_nowait()
                if line is None:
                    self.finish()
                else:
                    self.append(line)
                    self.parse(line)
        except queue.Empty:
            pass
        self.root.after(120, self.poll)

    def finish(self):
        rc = self.p.poll() if self.p else None
        self.status.set("finished (exit %s)" % rc)
        self.b_start.configure(state="normal")
        self.b_stop.configure(state="disabled")
        if self.smoke:
            self.root.after(300, self.root.destroy)

    def smoke_timeout(self):
        if self.running():
            self.stop()
        self.root.destroy()

    def open_dst(self):
        d = self.dst.get().strip()
        if d and Path(d).is_dir() and hasattr(os, "startfile"):
            os.startfile(d)

    def open_trace(self):
        picked = self.log_dir_value().strip()
        cands = []
        if picked:
            cands.append(Path(picked) / "av1_trace.log")
        else:
            d = self.dst.get().strip()
            if d:
                cands.append(Path(d) / "logs" / "av1_trace.log")
        cands.append(HERE / "av1_trace.log")
        t = next((c for c in cands if c.exists()), None)
        if t and hasattr(os, "startfile"):
            os.startfile(str(t))
        elif t:
            self.err("trace log at: %s" % t)
        else:
            self.err("no trace log yet; run the pipeline once first")

    # Settings load from the config first, then gui_settings.json on top. no_sr,
    # cap_res and target_res are library policy and only ever come from the
    # config.
    def load_settings(self):
        cfg = read_config()
        self.src.set(cfg.get("src", ""))
        self.dst.set(cfg.get("dst", ""))
        self.minfree.set(cfg.get("min_free_gb", "20"))
        model = cfg.get("sr_model", DEFAULT_SR_MODEL)
        self.sr_model.set(model if model in SR_MODELS else DEFAULT_SR_MODEL)
        enc = (cfg.get("encoder") or DEFAULT_ENCODER).strip().lower()
        self.encoder.set(enc if enc in ENCODERS else DEFAULT_ENCODER)
        self.sr_strength.set(str(cfg.get("sr_strength", "50")))
        am = (cfg.get("audio_mode") or DEFAULT_AUDIO_MODE).strip().lower()
        self.audio_mode.set(am if am in AUDIO_MODES else DEFAULT_AUDIO_MODE)
        self.no_sr.set(as_bool(cfg.get("no_sr")))
        self.cap_res.set(as_bool(cfg.get("cap_to_target")))
        tr = re.sub(r"[^0-9]", "", str(cfg.get("target_res", "")))
        self.target_res.set({"2160": "4K", "1080": "1080p", "720": "720p",
                             "480": "480p"}.get(tr, DEFAULT_TARGET_RES))
        self.no_subs.set(not as_bool(cfg.get("subs_generate"), True))
        cfg_log = (cfg.get("log_dir") or "").strip()
        if cfg_log:
            self.log_mode.set(LOG_MODES[2])
            self.log_custom.set(cfg_log)
        self.on_log_mode()
        try:
            s = json.loads(SETTINGS.read_text(encoding="utf-8"))
        except Exception:
            return
        try:
            if s.get("src"):
                self.src.set(s["src"])
            if s.get("dst"):
                self.dst.set(s["dst"])
            self.limit.set(str(s.get("limit", "0")))
            self.minfree.set(str(s.get("minfree", self.minfree.get())))
            saved = s.get("sr_model", self.sr_model.get())
            self.sr_model.set(saved if saved in SR_MODELS
                              else DEFAULT_SR_MODEL)
            self.no_subs.set(s.get("no_subs", self.no_subs.get()))
            self.sr_strength.set(str(s.get("sr_strength",
                                          self.sr_strength.get())))
            sa = s.get("audio_mode", self.audio_mode.get())
            self.audio_mode.set(sa if sa in AUDIO_MODES
                                else DEFAULT_AUDIO_MODE)
            se = s.get("encoder", self.encoder.get())
            self.encoder.set(se if se in ENCODERS else DEFAULT_ENCODER)
            mode = s.get("log_mode", self.log_mode.get())
            self.log_mode.set(mode if mode in LOG_MODES else LOG_MODES[0])
            self.log_custom.set(s.get("log_custom", self.log_custom.get()))
            self.on_log_mode()
        except Exception:
            pass

    def save_settings(self):
        try:
            SETTINGS.write_text(json.dumps(
                {"src": self.src.get(), "dst": self.dst.get(),
                 "limit": self.limit.get(), "minfree": self.minfree.get(),
                 "sr_model": self.sr_model.get(),
                 "no_subs": self.no_subs.get(),
                 "encoder": self.encoder.get(),
                 "sr_strength": self.sr_strength.get(),
                 "audio_mode": self.audio_mode.get(),
                 "log_mode": self.log_mode.get(),
                 "log_custom": self.log_custom.get()},
                indent=1), encoding="utf-8")
        except Exception:
            pass

    def on_close(self):
        if self.running():
            if self.smoke or messagebox.askyesno(
                    APP_TITLE,
                    "A run is active. Stop it and close? "
                    "The journal resumes it later."):
                self.stop()
            else:
                return
        self.save_settings()
        self.root.destroy()


def main():
    smoke = "--smoke" in sys.argv
    root = tk.Tk()
    app = App(root, smoke=smoke)
    root.mainloop()
    if smoke:
        return 0 if app.smoke_ok else 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
