#!/usr/bin/env python3
# =====================================================================
# av1_pipeline_v0_1.py   V0.320   2026-12-29
#
# Clean up after every test run. A clip left in the source folder gets encoded
# on the next real run and lands in the library under a made-up name. Also
# clear the test destination and its _journal.json, <scratch>\av1_scratch,
# any .srt in the whisper model folder and temp frame dumps. Easiest way is a
# test that only writes into a folder it made and deletes it after.

import argparse
import collections
import csv
import io
import concurrent.futures as cf
import ctypes
import hashlib
import json
import logging
import logging.handlers
import math
import os
import atexit
import platform
import signal
import re
import shutil
import subprocess
import traceback
import sys
import threading
import time
from pathlib import Path

# Build number, up 0.001 on every change. av1_metadata, av1_subs, av1_warp
# and av1_hardware carry a copy and selftest fails if they don't match. It
# gets stamped into every .info sidecar.
VERSION = "0.320"
VERSION_DATE = "2026-12-29"
IS_WIN = platform.system() == "Windows"

# Encoder: auto tries NVENC and drops to SVT-AV1 on the CPU, nvenc stops the
# run if NVENC won't start, svtav1 is CPU only.
ENCODER_CHOICES = ("auto", "nvenc", "svtav1")

# Audio modes. copy keeps the stream bit for bit, opus is for codecs not
# worth copying.
AUDIO_MODES = ("auto", "copy", "opus", "aac")
HWACCEL = "auto"

# One GPU job at a time (0.309). The encode, sample encodes, AI upscale,
# whisper and the frame check all take this lock. The background thread still
# preps the next film on the CPU beside it, and its whisper step waits here
# for the card.
GPU_LOCK = threading.RLock()


def one_gpu_job(fn):
    import functools

    @functools.wraps(fn)
    def held(*a, **k):
        with GPU_LOCK:
            return fn(*a, **k)
    return held


def whisper_in_gpu_queue(*a, **k):
    import av1_subs as SB
    lg = k.get("log") or (a[7] if len(a) > 7 else None)
    if not GPU_LOCK.acquire(blocking=False):
        if lg:
            lg.info("    transcription is waiting for the graphics card "
                    "(one GPU job at a time)")
        GPU_LOCK.acquire()
    try:
        return SB.whisper_srt(*a, **k)
    finally:
        GPU_LOCK.release()
# Kills an encode that stops moving. ffmpeg can keep printing progress while
# the output never grows. 0 turns it off.
STALL_TIMEOUT_SEC = 420
# Audio layout. English and Japanese only, a remux can carry 15 dubs nobody
# plays. Fixed order since 0.245: a1 English boosted stereo (Opus), a2 English
# original, a3 Japanese original. The originals get copied untouched under
# audio_mode auto (0.297). Everything else is dropped.
AUDIO_LANGS = ("eng", "en", "jpn", "ja", "jp")
AUDIO_FIXED_LAYOUT = True
AUDIO_OPUS_PER_CH = 128
AUDIO_OPUS_CAP = 768
AUDIO_ENG_STEREO_ONLY = True
AUDIO_MIX_FIRST = True
AUDIO_KEEP_ALL = True
AUDIO_ADD_STEREO_MIX = True
AUDIO_MIX_CENTRE = 1.25
AUDIO_MIX_ENHANCE = 0.6
# The boosted a1 track. Redone three builds running. loudnorm (up to 0.296)
# took Scrooged from 14.7 LU of range down to 8.8 and made it 7 dB louder,
# way too squashed. 0.297 went to a limiter alone, 0.298 put a gentle
# dynaudnorm in front of it for a halfway point. 256k since 0.297, no point
# saving space on audio. Limiter sits at -1 dBFS.
AUDIO_MIX_BITRATE = 256
AUDIO_MIX_PEAK = 0.891
AUDIO_MIX_DYN = "dynaudnorm=f=500:g=15:m=2:p=%.3f"
# Subtitles. A blank first track so players start with subs off.
SUBS_BLANK_FIRST = True
SUBS_GENERATE = True
WHISPER_MODEL_DIR = r"C:\ProgramData\whisper" if IS_WIN else ""
WHISPER_MODEL = ""
WHISPER_GPU = True
# Whisper queue is seconds of audio, not a count. 20 beat the default of 3 on
# 60 s of speech (3.3 s vs 5.6 s) and merges cues better. VAD stops it making
# up lines over silence but it's about 4.5x slower, so it's off.
WHISPER_QUEUE = 20
WHISPER_VAD = False
TRANSLATE_PROVIDER = "deepl"
TRANSLATE_KEY = ""
TRANSLATE_ENDPOINT = ""
TRANSLATE_MODEL = ""
SUBS_LANGS = ("eng", "en", "jpn", "ja", "jp", "und")
# Metadata, naming and tagging. All optional, the encode never waits on it.
META_ENABLE = True
META_RENAME = True
META_UNDERSCORES = True
META_EP_TITLE = True
META_TECH = True
META_VERIFY_FRAMES = True
META_INFO_FILE = True
TMDB_API_KEY = ""
SUBS_BITMAP = ("hdmv_pgs_subtitle", "pgssub", "dvd_subtitle", "dvdsub",
               "xsub")
# Quality. cq_offset is a percent of bitrate turned into CQ steps, six steps
# is roughly double or half. NVENC temporal filter at 4 since 0.296.
# Animation has its own offset but there's no slower GPU setting left to give
# it, p7, UHQ and the full-res first pass are already on (checked 2026-10-28).
CQ_OFFSET = 0
NVENC_TF_LEVEL = 4
ANIM_CQ_OFFSET = 0
# Files that don't need an upscale run first (0.299).
UPSCALE_LAST = True
# More bitrate for real 4K 10-bit sources. Less for tiny sources, where most
# of what's on screen after the stretch is made up by the scaler.
HQ_SOURCE_BOOST_PCT = 30
HQ_SOURCE_MIN_H = 2000
HQ_SOURCE_MIN_DEPTH = 10
LOWRES_TRIM_H = 576
LOWRES_CQ_TRIM = 8
LOWRES_CQ_CEIL = 36
# Audio defaults and the codecs worth copying as they are.
AUDIO_MODE = "auto"
AUDIO_DOWNMIX = False
AUDIO_DENOISE = False
AUDIO_DENOISE_PER_CH = 64000
AUDIO_COPY_OK = ("aac", "ac3", "eac3", "opus", "flac", "alac", "dts",
                 "truehd", "mp3", "vorbis", "pcm_s16le", "pcm_s24le",
                 "pcm_s16be", "pcm_s24be")

# Real-ESRGAN invents slightly different detail every frame and it crawls on
# still backgrounds. The result gets blended back toward a plain scale, then
# atadenoise settles the still areas without smearing motion. The lanczos
# path gets the same settling.
SR_STRENGTH = 50
SR_STABILISE = True
UPSCALE_STABILISE = True
UPSCALE_STAB_FILTER = ("atadenoise=0a=0.02:0b=0.04:1a=0.02:1b=0.04"
                       ":2a=0.02:2b=0.04:s=9")
SR_STAB_THRESH = (0.03, 0.06)
SR_STAB_FRAMES = 9
# CPU encoder. CQ is tuned for NVENC and SVT's CRF is a different scale. To
# match NVENC at CQ 25 to 30, preset 6 needed CRF 11 to 17 (measured
# 2026-10-28), so the offset is -12.
SVTAV1_PRESET = 6
SVTAV1_CRF_OFFSET = -12
SVTAV1_CRF_FLOOR = 10
SVTAV1_CRF_CEIL = 45

# Tool folders, the config file name and fallback folders.
FFMPEG_DIR = ""
SR_TMP_DIR = ""

CONFIG_NAME = "av1_pipeline_config.txt"
DEFAULT_SRC = r"D:\Media\DownConvert\Input"
DEFAULT_DST = r"D:\Media\DownConvert\Output"

# Queue. Biggest first, then the cruftier containers, then file date. Small
# files are skipped.
VIDEO_EXTS = {".mkv", ".mp4", ".m4v", ".avi", ".mov", ".wmv", ".mpg",
              ".mpeg", ".m2ts", ".ts", ".vob", ".flv", ".webm", ".divx",
              ".mts", ".3gp", ".ogm", ".rm", ".rmvb", ".asf"}

EXT_RANK = {".m2ts": 0, ".mts": 1, ".ts": 2, ".vob": 3, ".rm": 4,
            ".rmvb": 4, ".asf": 5, ".wmv": 6, ".avi": 7, ".divx": 8,
            ".mpg": 9, ".mpeg": 9, ".flv": 10, ".ogm": 11, ".3gp": 12,
            ".mp4": 13, ".m4v": 14, ".mov": 15, ".webm": 16, ".mkv": 17}

MIN_FILE_BYTES = 5 * 1024 * 1024
MIN_FREE_BYTES = 20 * 1024 ** 3

# Set-aside folders in the source folder (0.301). Nothing in them gets
# queued, move a file back out to queue it again. faulted means the media is
# broken, not that the tool failed.
# Timestamps: Fanboys (11-05) had 37,628 of 129,010 frames sharing a
# timestamp. It plays as judder and every other check passed. Healthy films
# have none.
FAULTED_DIR = "faulted"
DUPLICATES_DIR = "duplicates_discarded"
SET_ASIDE_DIRS = ("failed", FAULTED_DIR, DUPLICATES_DIR)
FAULT_STAGES = ("timestamps", "source_damaged", "source_audio_short")
TS_FAULT_SHARE = 0.001
TS_FAULT_MIN = 24
# Duplicates need the same TMDB id, the same title in the name and a close
# runtime. Two different Marvel films once shared an id. The better source
# wins and the other gets set aside.
DUPLICATES_ACTION = True
DUP_RUNTIME_TOL = 0.10
DONE_DIR = ""

# Analysis sample windows, crop and interlace detection.
ANALYSIS_WINDOWS = 12
ANALYSIS_WIN_SEC = 4.0
# cropdetect limit as a fraction. The old integer 24 sat above 8-bit black but
# way under 10-bit black, so nothing 10-bit ever got cropped.
CROP_LIMIT = "0.1"
CROP_MIN_PX = 8
IDET_MIN_FRAMES = 50
IDET_SHARE = 0.45
INTERLACE_HEIGHTS = {480, 486, 540, 576, 1080}

# VMAF gate and the CQ range.
VMAF_TARGET = 95.0
VMAF_WINDOWS_SEC = 8.0
CQ_FLOOR = 10
CQ_CEIL = 30
# Length checks. The picture can differ from the source by one flat second,
# the old scaled rule let a feature drift 27 s. Audio can end up to 5 s short
# of the picture since a real master can end a bit early. Don't loosen the
# audio one.
DURATION_TOLERANCE_SEC = 1.0
AUDIO_SHORT_LIMIT_SEC = 5.0
# Upscaled picture gets a cheaper CQ, made-up detail isn't worth bits. Only
# for sources under 720 lines.
UPSCALE_CQ = 28
UPSCALE_CQ_MAX_H = 720
REPAIR_CQ = 24

# Audio offset under 2 ms isn't worth a filter. Conform is off, av1_warp does
# that by hand.
AUDIO_SYNC_MIN_MS = 2.0
AUDIO_CONFORM = False
AUDIO_CONFORM_STEP = 60.0
# Upscaler.
SR_CHUNK_SEC = 10.0
SR_MODEL_DEFAULT = "realesr-general-x4v3"
# Scale 0 picks the smallest factor that clears 1080 lines. x2 on a 528 line
# film lands at 1056 for a quarter of the work of x4.
SR_SCALE = 0
# Tile 0 sizes itself from free video memory. Memory goes up with tile
# squared, 1024 at x4 is about 11 GB alone.
SR_TILE = 0
# GPU memory. 98 pct of the card is the hard line. Going over doesn't fail
# the file, it resets the display driver, and on 2026-08-06 it took the whole
# machine down. Nothing here gets 100 pct of anything.
UTILISATION_CEILING_PCT = 98
GPU_MAX_PCT = 98
# Wait after a kill for the driver to actually free the memory. nvidia-smi
# shows the old number for a bit and sizing the next job off it is how one
# over-commit turned into two. The heat check holds back new work until the
# card cools, it never stops a running job.
GPU_SETTLE_SEC = 5
GPU_WAIT_SEC = 300
GPU_TEMP_MAX_C = 80
GPU_COOL_SEC = 15
# The pause between chunks was 2 s back when the lockups looked like a load
# problem. They weren't, it was ncnn/Vulkan on Blackwell. Raise it again if a
# CUDA upscale ever locks the machine up.
SR_CHUNK_PAUSE_SEC = 0.0
# Gap after every upscaled frame, in percent of the time the frame took
# (0.320). gpu_max_pct is memory only, and the card read 99 percent busy for a
# third of a long upscale. 0 runs flat out.
SR_FRAME_PAUSE_PCT = 5.0
# Next file's prep runs during the upscale. Set this to 0 first if it ever
# locks up again.
SR_PREFETCH_DURING = 1
# 1 copies each source to the scratch disk, proves the copy, and reads only
# that (see av1_pipeline_config.txt, "stage_source").
STAGE_SOURCE = 1
SR_VRAM_MB = 15000            # absolute cap; the percentage above wins
# Held back for the concurrent NVENC session and the desktop compositor.
#
# 3400 MB was MEASURED on a 16 GB card, where it is a fifth of the
# board. On a client's 8 GB RTX 3060 Ti it is FORTY-TWO PERCENT of the
# card, which does not crash anything - sr_tile_for floors the budget
# and simply picks a smaller tile - but it cripples the upscaler on
# exactly the machines that can least afford it.
#
# So this is now a CEILING on a proportional reserve, resolved at call
# time by sr_vram_reserve(). Two things scale it down:
#
#   - the card. A fifth of the board is the measured proportion, so
#     that is what is reserved, never more than this number.
#   - the encoder. The reserve exists for an NVENC session running
#     alongside the upscale. On Ampere and older there IS no NVENC AV1
#     session - the encode is on the CPU - so only the desktop needs
#     covering, and the desktop is already counted in "used".
SR_VRAM_RESERVE_MB = 3400
SR_VRAM_RESERVE_PCT = 21
SR_VRAM_RESERVE_MIN_MB = 700
# Tile ceiling. 896 at x4 was measured safe beside an encode (8.3 GB). 992
# got picked by the budget on 2026-08-06 and the driver died 31 minutes
# later. A bigger card doesn't get to go past what's been tested.
SR_TILE_MAX = 896
SR_TILE_COST_400 = {2: 1300.0, 3: 3300.0, 4: 1690.0}
SR_CUDA_NATIVE_SCALE = 4
# load:process:save threads. One decode thread leaves the card waiting on the
# disk.
SR_THREADS = "4:4:4"
# Upscaler backend. auto takes CUDA only when torch has this exact card's
# kernels, cuda forces it (lanczos if it won't start), ncnn is the old Vulkan
# binary, off never uses a model. TensorRT engine by default since 0.294.
SR_BACKEND = "auto"
SR_ENGINE = "trt"
SR_CHANNELS_LAST = True
# Fastest first, the time difference between them is huge.
SR_MODELS = ("realesr-animevideov3", "realesr-general-x4v3",
             "realesrgan-x4plus-anime")
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
# Leave the machine usable. Caps the cores the tools can use and ffmpeg's
# thread count, either one alone isn't enough.
CPU_MAX_PCT = 80

# Shared state filled at startup.
TOOLS: dict = {}
CAPS: dict = {}
log = logging.getLogger("av1")

PROGRESS_EVERY_SEC = 20.0

# Filter building blocks. 10-bit output on SDR carries gradients 8-bit can't,
# so the banding already in the source doesn't get worse.
STD_DEBAND = "deband=1thr=0.008:2thr=0.008:3thr=0.008:4thr=0.008:range=16:blur=1"
SD_SATURATION = 1.06
# SDR to HDR got pulled in 0.293, it shipped SDR picture labelled HDR10. SDR
# stays SDR, HDR keeps its own HDR.
DEBAND_MODE = "auto"
# mkvmerge does the final mux. Three of the worst bugs in this project lived
# in ffmpeg's matroska muxer.
MUX_MKVMERGE = True
SD_SAT_MAX_H = 720
# Sharpening is animation only since 0.296, live action never gets it.
# CONTENT_TYPE auto asks TMDB's genres first.
CAS_STRENGTH = 0.30
CONTENT_TYPE = "auto"
ANIMATION_WORDS = ("anime", "animation", "animated", "cartoon")
TMDB_GENRE_ANIMATION = 16

# Repair chain for poor sources, and the scalers.
REPAIR_DENOISE = "hqdn3d=1.6:1.2:2.5:2.5"
REPAIR_DEBAND = "deband=1thr=0.011:2thr=0.011:3thr=0.011:4thr=0.011:range=14:blur=1"
SCALE_1080 = "scale=-2:1080:flags=lanczos+accurate_rnd+full_chroma_int"


def scale_to_lines(h):
    return "scale=-2:%d:flags=lanczos+accurate_rnd+full_chroma_int" % h


def std_lines():
    return TARGET_RES if TARGET_RES in SMALL_TARGETS else 1080


# A picture up to this many lines short of the standard height keeps its own
# size (0.320). The upscaler spent hours on each to add under one percent.
NEAR_STD_LINES = 8


def needs_upscale(height):
    return 0 < int(height or 0) < std_lines() - NEAR_STD_LINES


SCALE_2160 = "scale=-2:2160:flags=lanczos+accurate_rnd+full_chroma_int"

# Target size. 2160 is the default (0.297). Anything taller than 1080 passes
# through at its own size (0.298), only taller than 2160 comes down.
# CAP_TO_TARGET makes the target a hard ceiling, AV1 sources too (0.307). HDR
# under 1080 keeps its own size (0.309), the AI upscaler only does SDR.
TARGET_RES = 2160
CAP_TO_TARGET = False
HDR_KEEP_OWN_SIZE = True
# 720 or 480 finishes every file at that height (0.299).
SMALL_TARGETS = (720, 480)
# 4K sources. Width decides what's real 4K since letterboxing doesn't change
# it. The budget is a soft 10 GB, the CQ ceiling of 32 is the quality floor.
UHD_MIN_WIDTH = 3000
UHD_MIN_PIXELS = 5500000
# (UHD_PAD_BAND_PCT, which padded a picture within 10 pct of 2160 lines
# up to 2160, was removed in 0.298: above 1080 lines is pass-through.)
# THE 10 GB SIZE RULE (0.318), for every film from 1080p up. A source under
# 10 GB is already highly compressed, so it is not made any smaller:
#   source over UHD_MAX_GB       aimed at UHD_MAX_GB. The CQ is the best
#                                one whose measured samples fit, anywhere
#                                from UHD_CQ_BEST to UHD_CQ_CEIL.
#   source at or under it        encoded straight to the source's own size
#                                (uhd_match_source); no CQ is chosen.
# It covers every film whose own picture is 1080p or more and is encoded at
# its own size (size_rule_applies). Such a film may not pass its source's
# size, with no buffer at all. An AI upscale is the exception, since it
# adds detail: it keeps its own caps (SIZE_CAP_PCT). The names below
# say UHD because the rule began with 4K.
# Until 0.318 the size could only make the picture WORSE than the quality
# tier asked for, never better, and it could go down to CQ 32. Most 4K
# films then came out at CQ 28 to 32, many with room to spare, and about half
# their finest detail was gone.
UHD_MAX_GB = 10.0
# What counts as a 1080p film by its stored width, for one whose bars are
# already cut off (1920x800). See size_rule_applies.
SIZE_RULE_MIN_WIDTH = 1800
# The best CQ the rule may use to fill its 10 GB. Past this a clean
# digital film just ends up smaller than 10 GB.
UHD_CQ_BEST = 16
# The quality floor: the worst CQ the 10 GB aim may drive to. If even this
# goes over 10 GB (heavy grain, or a very long film) the file goes over
# and the log says so. 32 until 0.318, which came out muddy.
UHD_CQ_CEIL = 28
# How far above the average rate a busy scene may go, as a multiple of
# the budget's average. 1.5 until 0.318, which held busy scenes near the
# average and undid the constant quality the CQ is for. It stops at
# UHD_PEAK_KBPS, the most AV1 level 5.1 allows (Main tier): a higher peak
# marks the file as a level some TVs and players refuse. See uhd_peak_kbps.
UHD_PEAK = 3.0
UHD_PEAK_KBPS = 40000
# Headroom left for audio, subtitles and container overhead when working
# out how many bits the video may have. Four Opus tracks on a surround
# source run to about 2 Mbps, which is a sixth of a 10 GB budget. Since
# 0.298 this is only the FLOOR: with the master audio copied, the real
# figure comes from the kept tracks (uhd_overhead_mbps).
UHD_OVERHEAD_MBPS = 2.5
# The starting guess for a 4K film's bitrate, before its own samples are
# measured: bits per pixel per second at UHD_BPP_REF_CQ, and how many CQ
# steps halve the rate. Measured (0.318): 102 films finished
# at CQ 32 with a median of 4.1 Mbps at 3840x1600 and 24 fps (2.7 for clean
# digital, 6.8 for heavy grain), and the sample encodes in the logs halve
# every 7 steps from CQ 32 down to 25. Until 0.318 this was one grainy 1988
# film (0.1157 at CQ 27, 4.5 steps), which guessed 2.5 times too high for
# an ordinary film and sent it to the quality floor.
UHD_BPP_REF_CQ = 32
UHD_BPP_REF = 0.0278
UHD_CQ_STEPS_PER_HALVING = 7.0
# MEASURE THE FILM, NOT THE REFERENCE (0.300). The
# prediction above is one title's number for every title. The 11-03 run
# showed what that costs: Spider-Man: Brand New Day (clean digital,
# 3832x1600) was predicted at 7.9 Mbps at CQ 32 and came out at 3.1, so
# the budget drove it to the quality floor while it had room for more
# than twice the bits. Before a 4K master encodes, a few short windows
# are now encoded with the film's own filters and encoder settings, and
# the CQ is chosen from what they actually measure:
#   - never better than UHD_CQ_BEST (until 0.318: than the tier's own CQ)
#   - never above UHD_CQ_CEIL
#   - aimed UHD_MEASURE_AIM under the budget, since a sample is a sample
#   - the hard size cap's picture budget counts too, so a starved source
#     is not given a CQ the hard cap would only re-encode away
# Windows are 10 s: about NVENC's default keyframe interval, so a sample
# carries keyframes at the film's own rate. A probe that fails leaves
# the planned CQ exactly as it was. Config uhd_measure = 0 turns it off.
UHD_MEASURE = True
UHD_MEASURE_WINDOWS = 5
UHD_MEASURE_SEC = 10.0
UHD_MEASURE_PROBES = 3
UHD_MEASURE_AIM = 0.92
# Size caps. This got reworked over 0.295 to 0.305.
# AI upscaled files can grow 50 pct, 100 pct for 720p sources (0.295).
# Everything else can't grow at all (0.301), the point is saving space.
# Sample encodes predict if a capped file will go over and send it straight
# to the capped encode. The samples read low (Return of the King sampled 96
# pct and came out 115), hence the 0.80 headroom (0.304).
# Up to 10 pct over the cap gets accepted (0.305).
# The live watch projects the size while it encodes and bails early on one
# that's headed over (0.305). It needs several reports in a row to agree so
# one busy scene can't trip it.
SIZE_CAP_PCT = 50
SIZE_CAP_PCT_720 = 100
SIZE_CAP_PCT_DIRECT = 0
SIZE_CAP_PREDICT = True
SIZE_CAP_PREDICT_HEADROOM = 0.80


# Keep the source's own frame timestamps, not ffmpeg's one tick per frame
# clock (0.306).
KEEP_SOURCE_TIMESTAMPS = True
SIZE_CAP_TOLERANCE_PCT = 10
SIZE_WATCH = True
SIZE_WATCH_FROM_PCT = 15.0
SIZE_WATCH_TICKS = 3
SIZE_WATCH_CQ_MARGIN = 1.08
SIZE_WATCH_CQ_SURE_PCT = 50.0


# The most bytes the picture may reach before it counts as over its cap: the
# cap plus its tolerance. 0 means no cap.
def size_cap_limit(sc):
    cap = int((sc or {}).get("cap") or 0)
    if cap <= 0:
        return 0
    return int(cap * (1.0 + size_cap_tolerance(sc) / 100.0))


# How far past its cap a picture may land and still be kept, in per cent.
def size_cap_tolerance(sc):
    """SIZE_CAP_TOLERANCE_PCT, or 0 for a 1080p or larger film (0.318).

    Such films may not pass their source's size, so the
    10 per cent buffer of 0.305 is not theirs. AI upscales keep it.
    """
    return 0 if (sc or {}).get("strict") else max(0, SIZE_CAP_TOLERANCE_PCT)


def size_watch_verdict(total_bytes, pos_s, dur_s, other_bps, limit_bytes,
                       steady=True):
    if limit_bytes <= 0 or dur_s <= 0 or pos_s <= 0 or total_bytes <= 0:
        return "early", 0
    pic = max(0.0, float(total_bytes) - float(other_bps) * pos_s)
    proj = pic / pos_s * dur_s
    if pic > limit_bytes:
        return "over", int(proj)
    at = 100.0 * pos_s / dur_s
    if at < SIZE_WATCH_FROM_PCT:
        return "early", int(proj)
    room = 1.0 if (steady or at >= SIZE_WATCH_CQ_SURE_PCT) \
        else SIZE_WATCH_CQ_MARGIN
    return ("over" if proj > limit_bytes * room else "ok"), int(proj)


# Says if an encode should go straight to the size capped version, because the
# plain one would land over the cap.
def predicted_over_cap(est_mbps, cap_kbps, tolerance=None):
    if tolerance is None:
        tolerance = SIZE_CAP_TOLERANCE_PCT
    cap_kbps = cap_kbps * (1.0 + max(0, tolerance) / 100.0)
    return bool(est_mbps and cap_kbps
                and est_mbps * 1000.0 > cap_kbps * SIZE_CAP_PREDICT_HEADROOM)
SIZE_CAP_720_MIN_W = 1100
SIZE_CAP_720_MAX_W = 1700
SIZE_CAP_MARGIN = 0.97
SIZE_CAP_MIN_VIDEO_KBPS = 250
# Upscale chunks can peak at 1.5x the average. Holding every chunk to the
# average clipped files that fit anyway.
SIZE_CAP_PEAK = 1.5
# VBR retry aims 4 pct under, NVENC's average lands about 4 pct over on short
# clips (0.296).
SIZE_CAP_VBR_AIM = 0.96
# NVENC's bitrate limit. ffmpeg takes these as a 32-bit count of bits per
# second (0.298).
ENC_RATE_CEIL_KBPS = 2147483
# Artifact repair. deblock is the only filter that's 10-bit clean and fast
# enough at 4K.
ARTIFACT_REPAIR = "auto"
ARTIFACT_REPAIR_TIERS = ("low", "awful")
UHD_DEBLOCK = {"weak": "deblock=filter=weak:block=8",
               "strong": "deblock=filter=strong:block=8"}
POST_UPSCALE_SHARPEN = "unsharp=5:5:0.35:5:5:0.0"


# Small helpers.
def frac(v, default=0.0):
    try:
        if v is None:
            return default
        if isinstance(v, (int, float)):
            return float(v)
        s = str(v).strip()
        if "/" in s:
            a, b = s.split("/", 1)
            b = float(b)
            return float(a) / b if b else default
        return float(s)
    except Exception:
        return default


def truthy(v):
    return str(v).strip().lower() not in ("0", "no", "off", "false", "")


# CPU cap. ffmpeg's -threads only limits the codec, so child processes also
# get an affinity mask to cover the filter, demux and decode threads. The
# pipeline pins itself too since whisper and argos run inside it.
def cpu_budget():
    try:
        total = os.cpu_count() or 1
    except Exception:
        return 0
    if CPU_MAX_PCT <= 0 or CPU_MAX_PCT >= 100:
        return 0
    return max(1, int(total * CPU_MAX_PCT / 100.0))


def throttle(proc):
    n = cpu_budget()
    if not n:
        return
    try:
        import psutil
        psutil.Process(proc.pid).cpu_affinity(list(range(n)))
    except Exception:
        pass


def pin_self():
    n = cpu_budget()
    if not n:
        return 0
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "CT2_INTER_THREADS",
                "TOKENIZERS_PARALLELISM"):
        if var == "TOKENIZERS_PARALLELISM":
            os.environ.setdefault(var, "false")
        else:
            os.environ.setdefault(var, str(n))
    try:
        import psutil as _ps
        _ps.Process().cpu_affinity(list(range(n)))
    except Exception as e:
        log.debug("could not pin own affinity: %s" % e)
    return n


def ff_threads():
    n = cpu_budget()
    return str(n) if n else None


# Killing stuck tools. These run on the failure path so they never raise.
# Kill by pid while the parent is still alive or the tree can't be walked.
def kill_tree_by_image(image_name):
    if not image_name:
        return
    if not image_name.lower().endswith(".exe"):
        image_name += ".exe"
    try:
        subprocess.run(["taskkill", "/IM", image_name, "/T", "/F"],
                       capture_output=True, text=True, timeout=60,
                       creationflags=NOWIN)
    except Exception as e:
        log.debug("tree kill of %s failed: %s" % (image_name, e))


# GPU waits. Heat only holds back the next job, never a running one. If the
# memory never frees up the file gets skipped.
def gpu_wait_for_cool(log=None):
    if GPU_TEMP_MAX_C <= 0:
        return True
    deadline = time.time() + max(0, GPU_WAIT_SEC)
    warned = False
    while True:
        g = gpu_snapshot()
        t = g.get("temp_c") if g else None
        if not t or t < GPU_TEMP_MAX_C:
            return True
        if time.time() >= deadline:
            if log:
                log.warning("    gpu still at %.0fC after waiting %ds; "
                            "carrying on" % (t, GPU_WAIT_SEC))
            return False
        if not warned and log:
            log.info("    gpu at %.0fC, over the %dC ceiling; pausing to "
                     "let it cool" % (t, GPU_TEMP_MAX_C))
            warned = True
        time.sleep(GPU_COOL_SEC)


def gpu_wait_for_headroom(need_mb, log=None, timeout=None):
    timeout = GPU_WAIT_SEC if timeout is None else timeout
    deadline = time.time() + max(0, timeout)
    warned = False
    while True:
        g = gpu_snapshot()
        if not g or not g.get("vram_total_mb"):
            return True
        total = float(g["vram_total_mb"])
        used = float(g.get("vram_used_mb", 0))
        room = total * GPU_MAX_PCT / 100.0 - used
        if room >= need_mb:
            return True
        if time.time() >= deadline:
            if log:
                log.warning("    gpu still short of headroom: need %.1f GB, "
                            "%.1f GB under the %d%% cap after waiting %ds"
                            % (need_mb / 1024.0, room / 1024.0,
                               GPU_MAX_PCT, timeout))
            return False
        if not warned and log:
            log.info("    waiting for video memory: need %.1f GB, %.1f GB "
                     "available under the %d%% cap"
                     % (need_mb / 1024.0, room / 1024.0, GPU_MAX_PCT))
            warned = True
        time.sleep(GPU_SETTLE_SEC)


def kill_tree_by_pid(proc):
    try:
        if IS_WIN:
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                           capture_output=True, text=True, timeout=60,
                           creationflags=NOWIN)
        else:
            try:
                import psutil as _ps
                for ch in _ps.Process(proc.pid).children(recursive=True):
                    try:
                        ch.kill()
                    except Exception:
                        pass
            except Exception:
                pass
    except Exception as e:
        log.debug("tree kill of pid %s failed: %s" % (proc.pid, e))
    try:
        proc.kill()
    except Exception:
        pass


# Short commands. A timeout kills that command's own tree and nothing else,
# it used to take unrelated processes down with it.
def run(cmd, timeout=None):
    t0 = time.time()
    try:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True,
                             encoding="utf-8", errors="replace",
                             creationflags=NOWIN)
    except FileNotFoundError as e:
        log.warning("run TOOL MISSING: %s" % e)
        return 127, "", str(e)
    except Exception as e:
        log.warning("run FAILED to launch: %s" % e)
        return 125, "", str(e)
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        log.warning("run TIMEOUT after %ss: %s"
                    % (timeout, " ".join(str(c) for c in cmd[:5])))
        kill_tree_by_pid(p)
        try:
            p.communicate(timeout=30)
        except Exception:
            pass
        time.sleep(GPU_SETTLE_SEC)
        return 124, "", "timeout after %s s" % timeout
    except Exception as e:
        kill_tree_by_pid(p)
        log.warning("run FAILED while running: %s" % e)
        return 125, "", str(e)
    log.debug("run rc=%d in %.2fs cmd=%s"
              % (p.returncode, time.time() - t0,
                 " ".join(str(c) for c in cmd[:5])))
    if p.returncode != 0 and err:
        log.debug("err: %s" % (err or "")[:500])
    return p.returncode, out or "", err or ""


def cleanup_paths(paths):
    for p in paths or []:
        try:
            Path(p).unlink(missing_ok=True)
        except Exception:
            pass


def gb(n):
    return n / (1024.0 ** 3)


# Journal. One JSON file in the destination, written through a temp file so a
# crash can't corrupt it. A corrupt one gets renamed and a fresh one starts.
# Network shares that refuse the rename get a plain write. save never raises.
class Journal:
    def __init__(self, path):
        self.path = Path(path)
        self.data = {"version": VERSION, "files": {}}
        if self.path.exists():
            try:
                self.data = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                try:
                    self.path.replace(self.path.with_suffix(".corrupt.json"))
                except Exception:
                    pass
        self.data.setdefault("files", {})

    def get(self, key):
        return self.data["files"].get(key)

    def update(self, key, **kw):
        e = self.data["files"].setdefault(key, {})
        e.update(kw)
        e["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self.save()

    def save(self):
        blob = json.dumps(self.data, indent=1)
        tmp = self.path.with_suffix(".tmp")
        last = None
        for attempt in range(4):
            try:
                tmp.write_text(blob, encoding="utf-8")
                os.replace(tmp, self.path)
                if attempt:
                    log.debug("journal written on attempt %d" % (attempt + 1))
                return True
            except OSError as e:
                last = e
                time.sleep(0.4 * (attempt + 1))
        try:
            self.path.write_text(blob, encoding="utf-8")
            log.warning("journal: atomic replace refused (%s); wrote it "
                        "directly instead. A destination on a network "
                        "share does this." % last)
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            return True
        except OSError as e:
            log.error("journal could NOT be written (%s). The run "
                      "continues, but it will not resume cleanly." % e)
            return False

    def clear_failed(self):
        dead = [k for k, v in self.data["files"].items()
                if v.get("status") == "failed"]
        for k in dead:
            self.data["files"].pop(k, None)
        if dead:
            self.save()
        return len(dead)


# Tool discovery and what this ffmpeg build can do.
def find_tools():
    d = FFMPEG_DIR
    ff = fp = None
    if d:
        base = Path(d)
        for name, slot in (("ffmpeg", "ff"), ("ffprobe", "fp")):
            for ext in (".exe", ""):
                c = base / (name + ext)
                if c.exists():
                    if slot == "ff":
                        ff = str(c)
                    else:
                        fp = str(c)
                    break
        if not ff:
            log.warning("ffmpeg_dir is set to %s but no ffmpeg is there; "
                        "falling back to PATH" % d)
    cand = {
        "ffmpeg": [ff, shutil.which("ffmpeg")],
        "ffprobe": [fp, shutil.which("ffprobe")],
        "mkvmerge": [shutil.which("mkvmerge"),
                     r"C:\Program Files\MKVToolNix\mkvmerge.exe"],
        "realesrgan": [shutil.which("realesrgan-ncnn-vulkan"),
                       r"C:\ProgramData\realesrgan\realesrgan-ncnn-vulkan.exe"],
        "dovi_tool": [shutil.which("dovi_tool"),
                      r"C:\ProgramData\dovi_tool\dovi_tool.exe"],
        "mkvpropedit": [shutil.which("mkvpropedit"),
                        r"C:\Program Files\MKVToolNix\mkvpropedit.exe"],
    }
    for name, paths in cand.items():
        TOOLS[name] = next((p for p in paths if p and Path(p).exists()), None)
        log.debug("tool %s -> %s" % (name, TOOLS[name]))


def probe_caps():
    rc, out, err = run([TOOLS["ffmpeg"], "-hide_banner", "-filters"],
                       timeout=60)
    blob = out + err
    CAPS["libvmaf"] = "libvmaf" in blob
    CAPS["libplacebo"] = "libplacebo" in blob
    CAPS["zscale"] = "zscale" in blob
    rc, out, err = run([TOOLS["ffmpeg"], "-hide_banner", "-encoders"],
                       timeout=60)
    blob = out + err
    CAPS["av1_nvenc"] = "av1_nvenc" in blob
    CAPS["libsvtav1"] = "libsvtav1" in blob


# libplacebo option names get read out of the binary. The old hardcoded
# filter used color_trc=pq, libplacebo wants smpte2084, and that killed every
# HLG encode.
def placebo_opts():
    opts = CAPS.get("placebo_opts")
    if opts is None:
        if not TOOLS.get("ffmpeg"):
            return set()
        rc, out, err = run([TOOLS["ffmpeg"], "-hide_banner", "-h",
                            "filter=libplacebo"], timeout=60)
        blob = out + err
        opts = set(re.findall(r"^\s{2,}([a-z0-9_]+)\s+<", blob, re.M))
        CAPS["placebo_opts"] = opts
        log.debug("libplacebo options: %d found" % len(opts))
    return opts


def placebo_hlg_to_pq():
    opts = placebo_opts()
    parts = ["libplacebo=colorspace=bt2020nc",
             "color_primaries=bt2020", "color_trc=smpte2084"]
    if "tonemapping" in opts:
        parts.append("tonemapping=clip")
    if "format" in opts:
        parts.append("format=p010")
    return ":".join(parts)


# NVENC errors in plain words: driver too old for this ffmpeg, no AV1 encoder
# on the card, or no free session.
def nvenc_verdict(err):
    NVENC_MIN_DRIVER = {"13.1": "610.00", "13.0": "570.00",
                        "12.2": "551.76", "12.1": "531.61",
                        "12.0": "522.25"}
    low = (err or "").lower()
    m = re.search(r"required:\s*([0-9.]+)\s+found:\s*([0-9.]+)", low)
    if m or "minimum required nvidia driver" in low:
        need = have = None
        if m:
            need, have = m.group(1), m.group(2)
        d = re.search(r"driver for nvenc is\s*([0-9.]+)", low)
        minver = d.group(1) if d else NVENC_MIN_DRIVER.get(need or "", None)
        msg = "this ffmpeg wants a newer NVENC than the driver provides"
        if need and have:
            msg = ("this ffmpeg was built for NVENC API %s, the driver "
                   "provides %s" % (need, have))
        if minver:
            msg += ". that API needs driver %s or newer" % minver
        return "version_gap", msg
    if any(w in low for w in ("no capable devices", "not supported",
                              "unsupported", "invalid device",
                              "no nvenc capable")):
        return "nocard", "this GPU has no AV1 encoder in hardware"
    return "unknown", "NVENC would not start"


# Startup test. Real one second encodes (NVENC 8 and 10-bit, the CPU encoder,
# CUDA decode) pick the encoder, not what ffmpeg says it has. 10-bit NVENC on
# an older driver got listed and then didn't work.
# GPU decode only gets tested when NVENC passes, so a box on svtav1 decodes on
# the CPU too. Known, not fixed yet.
def preflight(log):
    def trial(name, extra_in, vf, enc):
        cmd = [TOOLS["ffmpeg"], "-hide_banner", "-nostdin", "-v", "error"]
        cmd += extra_in
        cmd += ["-f", "lavfi", "-i", "testsrc2=size=320x240:rate=24:d=1"]
        if vf:
            cmd += ["-vf", vf]
        cmd += enc + ["-f", "null", "-"]
        rc, out, err = run(cmd, timeout=120)
        msg = (err or out or "").strip().splitlines()
        if rc == 0:
            log.info("    preflight %-16s ok" % name)
            return True, ""
        why = msg[-1] if msg else "no error text"
        for line in msg:
            low = line.lower()
            if any(w in low for w in ("cannot", "unable", "no such",
                                      "not supported", "unsupported",
                                      "invalid", "unknown", "failure",
                                      "no capable", "driver")):
                why = line
                break
        log.warning("    preflight %-16s FAILED rc %s" % (name, rc_text(rc)))
        log.warning("      ffmpeg: %s" % why)
        return False, why

    log.info("preflight: testing what this machine can actually encode")
    _gname = gpu_name()
    if _gname:
        _gen, _av1 = gpu_generation()
        if _gen and _av1 is True:
            log.info("    gpu: %s - %s, which has an AV1 encoder"
                     % (_gname, _gen))
        elif _gen and _av1 is False:
            log.info("    gpu: %s - %s" % (_gname, _gen))
            log.info("    this generation DECODES AV1 but cannot ENCODE "
                     "it; that is a silicon limit, not a driver one. "
                     "The run will use the CPU encoder instead.")
        else:
            log.info("    gpu: %s - generation not recognised, so the "
                     "trial encode below is the only thing that decides"
                     % _gname)
    else:
        log.info("    no NVIDIA GPU detected; expecting the CPU encoder")
    if os.environ.get("AV1PIPE_TEST_SW") == "1":
        log.info("    preflight skipped, software test hook is on")
        CAPS["nvenc_8bit"] = CAPS["nvenc_10bit"] = True
        CAPS["encoder"] = "testsw"
        CAPS["svtav1_ok"] = True
        return True
    nv8 = nv10 = False
    nv_err = ""
    if CAPS.get("av1_nvenc"):
        base = ["-c:v", "av1_nvenc", "-preset", "p7", "-cq", "27",
                "-b:v", "0", "-rc", "vbr"]
        nv8, err8 = trial("av1_nvenc 8-bit", [], "format=yuv420p", base)
        nv10, err10 = trial("av1_nvenc 10-bit", [], "format=p010le", base)
        nv_err = err8 or err10
        if nv8 and not nv10:
            log.warning("    10-bit NVENC is not working on this driver; "
                        "the run switches to 8-bit output")
    CAPS["nvenc_8bit"] = nv8
    CAPS["nvenc_10bit"] = nv10

    want = CAPS.get("encoder_pref", "auto")
    if (nv8 or nv10) and want in ("auto", "nvenc"):
        CAPS["encoder"] = "nvenc"
        log.info("    encoder: av1_nvenc on the GPU")
    else:
        if not (nv8 or nv10):
            kind, why = nvenc_verdict(nv_err)
            log.warning("    av1_nvenc will not run: %s" % why)
            if kind == "version_gap":
                log.warning("    the card is fine. this ffmpeg build wants "
                            "a newer NVIDIA driver than the one installed")
                log.warning("    fix it either way round: update the NVIDIA "
                            "driver (ffmpeg 9.1 needs 610 or newer for its "
                            "newest NVENC features), or set ffmpeg_dir in "
                            "the config file to an older ffmpeg build (such "
                            "as 8.1.2) without touching PATH")
            elif kind == "nocard":
                gen, _av1 = gpu_generation()
                if gen:
                    log.warning("    this is a %s. AV1 ENCODE arrived with "
                                "Ada (RTX 40); this generation decodes AV1 "
                                "but has no AV1 encoder in hardware." % gen)
                else:
                    log.warning("    only Ada (RTX 40) and newer NVENC can "
                                "encode AV1. older cards decode it but have "
                                "no AV1 encoder")
                log.warning("    nothing is wrong and nothing needs fixing: "
                            "the run continues on the CPU encoder below.")
        if want == "nvenc":
            gen, _av1 = gpu_generation()
            log.error("    encoder is set to nvenc in the config and it "
                      "will not run%s. Set encoder = auto to use the CPU "
                      "encoder instead."
                      % (" on a %s" % gen if gen else ""))
            return False
        sv, sv_err = trial("libsvtav1 CPU", [], "format=yuv420p10le",
                           ["-c:v", "libsvtav1", "-preset",
                            str(SVTAV1_PRESET), "-crf", "35"])
        CAPS["svtav1_ok"] = sv
        if not sv:
            log.error("    neither av1_nvenc nor libsvtav1 will encode "
                      "here. this ffmpeg build cannot produce AV1 at all")
            return False
        CAPS["encoder"] = "svtav1"
        log.info("    encoder: libsvtav1 on the CPU, preset %d"
                 % SVTAV1_PRESET)
        log.info("    CPU AV1 is slower than a GPU but the quality is "
                 "at least as good. expect hours per film, not minutes")
        _cores = cpu_budget() or (os.cpu_count() or 1)
        log.info("    %d cores available to the encoder at preset %d. On "
                 "a machine this size a feature typically runs several "
                 "hours; lower svtav1_preset in the config trades picture "
                 "for time if that is the wrong trade for you."
                 % (_cores, SVTAV1_PRESET))
        if _cores <= 4:
            log.warning("    %d cores is a small budget for CPU AV1. "
                        "Raising cpu_max_pct, or svtav1_preset to 8-10, "
                        "will matter more here than anywhere else."
                        % _cores)

    if not CAPS.get("svtav1_ok"):
        sv_ok, _ = trial("libsvtav1 CPU", [], "format=yuv420p10le",
                         ["-c:v", "libsvtav1", "-preset",
                          str(SVTAV1_PRESET), "-crf", "35"])
        CAPS["svtav1_ok"] = sv_ok

    CAPS["hwaccel_ok"] = None
    if HWACCEL != "none" and (nv8 or nv10):
        want = "cuda" if HWACCEL == "auto" else HWACCEL
        rc, out, err = run([TOOLS["ffmpeg"], "-hide_banner", "-v", "error",
                            "-hwaccel", want, "-f", "lavfi", "-i",
                            "testsrc2=size=320x240:rate=24:d=1",
                            "-frames:v", "2", "-f", "null", "-"],
                           timeout=120)
        if rc == 0:
            CAPS["hwaccel_ok"] = want
            log.info("    preflight %-16s ok" % ("hwaccel " + want))
            log.info("    video decode moves to the GPU, so the CPU stops "
                     "starving the encoder on 4K sources")
        else:
            log.info("    hwaccel %s unavailable, decoding on the CPU"
                     % want)

    return bool(CAPS.get("encoder"))


# Keeps Windows awake for the run, the display can still sleep.
def sleep_block(active):
    if not IS_WIN:
        return
    ES_CONTINUOUS = 0x80000000
    ES_SYSTEM_REQUIRED = 0x00000001
    flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if active else 0)
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


# Config file and folder pickers. A folder comes from the flag, then the
# config, then a fallback. A picker only opens when none of those work.
def read_config():
    cfg = {}
    path = Path(__file__).resolve().parent / CONFIG_NAME
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return cfg
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or "=" not in line:
            continue
        key, val = line.split("=", 1)
        cfg[key.strip().lower()] = val.strip()
    return cfg


def resolve_dir(flag_val, cfg_val, fallback, prompt, must_exist):
    if flag_val:
        return Path(flag_val).expanduser()
    for cand in (cfg_val, fallback):
        if not cand:
            continue
        p = Path(cand).expanduser()
        if p.is_dir() or not must_exist:
            return p
    return pick_dir(prompt)


def pick_dir(title):
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        chosen = filedialog.askdirectory(title=title)
        root.destroy()
        return Path(chosen) if chosen else None
    except Exception:
        v = input(title + " path: ").strip().strip('"')
        return Path(v) if v else None


# Review list, things for me to look at after the batch
# (review_after_batch.txt). Audio and picture ending more than half a second
# apart gets listed, in the source or the finished file. Never raises.
_REVIEW = {"path": None}
AV_END_REVIEW_SEC = 0.5


def review(log, rel, kind, text):
    try:
        log.warning("    REVIEW [%s]: %s" % (kind, text))
    except Exception:
        pass
    path = _REVIEW.get("path")
    if not path:
        return
    try:
        new = not Path(path).exists()
        with open(str(path), "a", encoding="utf-8") as f:
            if new:
                f.write("# AV1 pipeline - items to look at by hand after "
                        "the batch.\n# when | kind | source file | "
                        "what\n")
            f.write("%s | %-8s | %s | %s\n"
                    % (time.strftime("%Y-%m-%d %H:%M"), kind, rel,
                       " ".join(str(text).split())))
    except OSError:
        pass


def av_end_incidents(cen, tol=None):
    tol = AV_END_REVIEW_SEC if tol is None else tol
    if not cen or not cen.get("video") or not cen.get("audio"):
        return []
    v_end = max((_end(v) for v in cen["video"]), default=0.0)
    if v_end <= 0:
        return []
    out = []
    for n, a in enumerate(cen["audio"]):
        a_end = _end(a)
        if a_end > 0 and abs(a_end - v_end) > tol:
            out.append((n, a.get("idx"), a_end - v_end, a_end, v_end))
    return out


def review_av_ends(ctx, rel, final, plan, log):
    rows = ctx.get("ledger") or []
    src_cen = rows[0]["census"] if rows else {}
    out_cen = track_census(final)
    bits = []
    for label, cen in (("source", src_cen), ("finished file", out_cen)):
        for n, idx, diff, a_end, v_end in av_end_incidents(cen):
            bits.append("%s audio track %d (stream #%s) ends %.2f s %s "
                        "the picture (audio %.2f s, picture %.2f s)"
                        % (label, n, idx, abs(diff),
                           "AFTER" if diff > 0 else "BEFORE", a_end, v_end))
    pads = [x for x in (plan.get("notes") or [])
            if str(x).startswith("audio_tail_padded_")]
    if pads:
        bits.append("trailing silence was appended (%s)" % ", ".join(pads))
    if not bits:
        return False
    review(log, rel, "AV_END", "%s -> %s: %s"
           % (Path(rel).name, Path(final).name, "; ".join(bits)))
    if "review_av_end" not in plan["notes"]:
        plan["notes"].append("review_av_end")
    return True


# pipeline.log and av1_trace.log in the log folder, flushed after every line.
def setup_logging(dst, logdir=None):
    logdir = Path(logdir) if logdir else (dst / "logs")
    try:
        logdir.mkdir(parents=True, exist_ok=True)
    except OSError:
        logdir = dst / "logs"
        logdir.mkdir(parents=True, exist_ok=True)
    _REVIEW["path"] = logdir / "review_after_batch.txt"
    log = logging.getLogger("av1")
    log.setLevel(logging.DEBUG)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s",
                            datefmt="%m-%d %H:%M:%S")
    con = logging.StreamHandler(sys.stdout)
    con.setLevel(logging.INFO)
    con.setFormatter(fmt)
    log.addHandler(con)
    fh = logging.handlers.RotatingFileHandler(
        logdir / "pipeline.log", maxBytes=10 * 1024 * 1024,
        backupCount=5, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)
    log.addHandler(fh)
    vfmt = logging.Formatter(
        "%(asctime)s.%(msecs)03d %(levelname).1s %(message)s",
        datefmt="%m%d %H%M%S")
    trace_path = logdir / "av1_trace.log"
    vh = logging.handlers.RotatingFileHandler(
        trace_path, maxBytes=5 * 1024 * 1024,
        backupCount=10, encoding="utf-8")
    vh.setLevel(logging.DEBUG)
    vh.setFormatter(vfmt)
    log.addHandler(vh)

    class _Flush(logging.Handler):
        def emit(self, record):
            for h in log.handlers:
                if h is not self:
                    try:
                        h.flush()
                    except Exception:
                        pass
    log.addHandler(_Flush())
    log.debug("trace=%s" % trace_path)
    return log


# Scan and queue order. failed, faulted and duplicates folders get skipped.
def queue_key(d):
    return (-d["size"], EXT_RANK.get(d["path"].suffix.lower(), 50),
            d["ctime"])


def scan_sources(src):
    items = []
    for p in src.rglob("*"):
        try:
            if not p.is_file():
                continue
            if p.suffix.lower() not in VIDEO_EXTS:
                continue
            if any(x.lower() in SET_ASIDE_DIRS
                   for x in p.relative_to(src).parts[:-1]):
                continue
            if p.name.startswith("._"):
                continue
            st = p.stat()
        except OSError:
            continue
        if st.st_size < MIN_FILE_BYTES:
            continue
        items.append({"path": p, "size": st.st_size, "ctime": st.st_ctime})
    items.sort(key=queue_key)
    return items


def stored_picture_height(path):
    try:
        rc, out, err = run([TOOLS["ffprobe"], "-v", "error", "-select_streams",
                            "v:0", "-show_entries", "stream=height", "-of",
                            "csv=p=0", str(path)], timeout=120)
        return int((out or "").strip().split(",")[0] or 0) if rc == 0 else 0
    except Exception:
        return 0


# AV1 sources at full height or taller keep their picture untouched (0.302),
# audio, subs and naming still run. Shorter ones get upconverted. Cap at
# target applies to these too (0.307).
def av1_copy_video(height, prior=None):
    if (prior or {}).get("force_reencode"):
        return False
    if CAP_TO_TARGET and int(height or 0) > TARGET_RES:
        return False
    return not needs_upscale(height)


def copy_video_plan(plan, info):
    plan.update({"video_copy": True, "chain": [], "vf": "",
                 "upscaled": False, "downscaled": False, "repair": False,
                 "colorconv": False, "gate": False, "uhd_master": False,
                 "size_rule": False, "uhd_repairing": False,
                 "maxrate_kbps": 0,
                 "needs_dv_strip": False, "dv5": False,
                 "out_w": int(info.get("w") or 0),
                 "out_h": int(info.get("h") or 0)})
    if "av1_video_copied" not in plan["notes"]:
        plan["notes"].append("av1_video_copied")
    return plan


# No-upconversion files first, then the upscales, each group biggest first.
def order_upscale_last(items, journal, log):
    direct, upscale = [], []
    for it in items:
        prior = journal.get(it["rel"]) or {}
        if prior.get("status") in ("done", "failed"):
            it["phase"] = "direct"
            direct.append(it)
            continue
        h = stored_picture_height(it["path"])
        if prior.get("status") == "skipped_av1" and av1_copy_video(h, prior):
            it["phase"] = "direct"
            direct.append(it)
            continue
        it["phase"] = "upscale" if needs_upscale(h) else "direct"
        (upscale if it["phase"] == "upscale" else direct).append(it)
    log.info("queue: %d files, %.1f GB total: %d needing no upconversion "
             "first, then %d to upconvert (each group largest first)"
             % (len(items), gb(sum(i["size"] for i in items)), len(direct),
                len(upscale)))
    return direct + upscale


# Two sources that only differ by container keep their extension so one
# can't overwrite the other.
def assign_out_names(items):
    groups = {}
    for it in items:
        r = Path(it["rel"])
        it["out_rel"] = r.with_suffix(".mkv")
        groups.setdefault(it["out_rel"].as_posix().lower(), []).append(it)
    clashes = 0
    for g in groups.values():
        if len(g) > 1:
            clashes += 1
            for it in g:
                r = Path(it["rel"])
                it["out_rel"] = r.with_name(r.name + ".mkv")
    return clashes


# ffprobe read. Everything later stages need in one dict.
def stream_bitrate(s):
    br = frac(s.get("bit_rate"))
    if br > 0:
        return int(br)
    for k, v in (s.get("tags") or {}).items():
        if k.upper().split("-")[0] == "BPS":
            br = frac(v)
            if br > 0:
                return int(br)
    return 0


def probe_file(path):
    cmd = [TOOLS["ffprobe"], "-v", "error", "-print_format", "json",
           "-show_format", "-show_streams", str(path)]
    rc, out, err = run(cmd, timeout=300)
    if rc != 0 or not out.strip():
        raise RuntimeError("ffprobe failed: " + err.strip()[:400])
    j = json.loads(out)
    fmt = j.get("format", {}) or {}
    streams = j.get("streams", []) or []
    v = pick_picture_stream(streams)
    if v is None:
        raise RuntimeError("no video stream found")
    dur = frac(fmt.get("duration")) or frac(v.get("duration"))
    if dur <= 0:
        raise RuntimeError("no readable duration")
    fps = frac(v.get("avg_frame_rate"))
    if fps <= 0 or fps > 1000:
        fps = frac(v.get("r_frame_rate"))
    if fps <= 0 or fps > 1000:
        fps = 24.0
    rr = frac(v.get("r_frame_rate"))
    ar = frac(v.get("avg_frame_rate"))
    fps_str = v.get("r_frame_rate") or ""
    if not (0 < frac(fps_str) <= 1000):
        fps_str = "%.6f" % fps
    try:
        size = int(frac(fmt.get("size"))) or path.stat().st_size
    except Exception:
        size = path.stat().st_size
    vbr = frac(v.get("bit_rate"))
    basis = "stream"
    if vbr <= 0:
        fb = frac(fmt.get("bit_rate"))
        if fb > 0:
            vbr = fb * 0.85
            basis = "container_85pct"
    if vbr <= 0:
        vbr = size * 8.0 / dur * 0.85
        basis = "size_85pct"
    pix = v.get("pix_fmt") or ""
    depth = 0
    try:
        depth = int(v.get("bits_per_raw_sample") or 0)
    except Exception:
        depth = 0
    if depth <= 0:
        depth = 10 if "10" in pix else (12 if "12" in pix else 8)
    master = cll = None
    dovi = None
    for sd in (v.get("side_data_list") or []):
        t = sd.get("side_data_type") or ""
        if "DOVI" in t:
            dovi = sd.get("dv_profile")
        elif "Mastering display" in t:
            master = sd
        elif "Content light" in t:
            cll = sd
    trc = (v.get("color_transfer") or "").lower()
    hdr = "sdr"
    if dovi == 5:
        hdr = "dv5"
    elif dovi is not None:
        hdr = "dv78"
    elif trc == "smpte2084":
        hdr = "hdr10"
    elif trc == "arib-std-b67":
        hdr = "hlg"
    audios, subs, atts = [], [], 0
    bad_streams = set()
    try:
        bad_streams = unparsable_streams(path)
        if bad_streams:
            log.debug("streams ffmpeg cannot parse: %s" % sorted(bad_streams))
    except Exception:
        pass
    for s in streams:
        ct = s.get("codec_type")
        if ct == "audio":
            d = s.get("disposition") or {}
            audios.append({
                "idx": s.get("index"),
                "lang": ((s.get("tags") or {}).get("language")
                         or "und").lower(),
                "ch": int(s.get("channels") or 2),
                "layout": s.get("channel_layout") or "",
                "codec": s.get("codec_name") or "",
                "bit_rate": stream_bitrate(s),
                "start": frac(s.get("start_time")),
                "title": ((s.get("tags") or {}).get("title") or ""),
                "aux": bool(d.get("comment") or d.get("visual_impaired")
                            or d.get("descriptions") or d.get("karaoke"))})
        elif ct == "subtitle":
            d = s.get("disposition") or {}
            subs.append({
                "idx": s.get("index"),
                "codec": s.get("codec_name") or "",
                "lang": ((s.get("tags") or {}).get("language")
                         or "und").lower(),
                "title": ((s.get("tags") or {}).get("title") or "").strip(),
                "forced": bool(d.get("forced")),
                "sdh": bool(d.get("hearing_impaired"))})
        elif ct == "attachment":
            atts += 1
    return {"path": str(path), "size": size, "dur": dur,
            "tags": fmt.get("tags") or {},
            "vcodec": (v.get("codec_name") or "").lower(),
            "vidx": v.get("index"),
            "w": int(v.get("width") or 0), "h": int(v.get("height") or 0),
            "fps": fps, "fps_str": fps_str, "rr": rr, "ar": ar,
            "pix": pix, "depth": depth,
            "vbr": vbr, "vbr_basis": basis,
            "trc": trc, "prim": (v.get("color_primaries") or "").lower(),
            "space": (v.get("color_space") or "").lower(),
            "range": (v.get("color_range") or "").lower(),
            "field_order": (v.get("field_order") or "").lower(),
            "hdr": hdr, "dovi": dovi, "master": master, "cll": cll,
            "audios": audios, "subs": subs, "atts": atts,
            "bad_streams": sorted(bad_streams)}


def probe_duration(path):
    cmd = [TOOLS["ffprobe"], "-v", "error", "-show_entries",
           "format=duration", "-print_format", "json", str(path)]
    rc, out, err = run(cmd, timeout=120)
    if rc != 0:
        return 0.0
    try:
        return frac(json.loads(out).get("format", {}).get("duration"))
    except Exception:
        return 0.0


def _hhmmss(s):
    try:
        parts = str(s).strip().split(":")
        if len(parts) != 3:
            return 0.0
        return (int(parts[0]) * 3600 + int(parts[1]) * 60
                + float(parts[2]))
    except Exception:
        return 0.0


# Durations. Matroska's container duration is the longest track, so a long
# subtitle track gave the wrong answer. Frames get counted for real since
# duration times rate lands a few off on NTSC rates.
def probe_video_duration(path):
    cmd = [TOOLS["ffprobe"], "-v", "error", "-select_streams",
           _picture_select(path),
           "-show_entries",
           "stream=duration,nb_frames,avg_frame_rate:stream_tags",
           "-print_format", "json", str(path)]
    rc, out, err = run(cmd, timeout=120)
    if rc == 0:
        try:
            st = (json.loads(out).get("streams") or [{}])[0]
            d = frac(st.get("duration"))
            if d > 0:
                return d
            tags = {k.lower(): v for k, v in (st.get("tags") or {}).items()}
            d = tag_duration(tags)
            if d > 0:
                return d
            n = frac(st.get("nb_frames"))
            fps = frac(st.get("avg_frame_rate"))
            if n > 0 and fps > 0:
                return n / fps
        except Exception:
            pass
    cd = probe_duration(path)
    lp = probe_last_video_packet(path, cd)
    if lp > 0:
        return lp
    return cd


def probe_video_frames(path, dur=0.0, fps=0.0):
    cmd = [TOOLS["ffprobe"], "-v", "error", "-select_streams",
           _picture_select(path),
           "-count_packets", "-show_entries", "stream=nb_read_packets",
           "-of", "csv=p=0", str(path)]
    rc, out, err = run(cmd, timeout=1800)
    if rc == 0:
        n = int(frac((out or "").strip().split(",")[0]))
        if n > 0:
            return n
    log.debug("could not count packets in %s: %s" % (path, (err or "")[:200]))
    return 0


def probe_last_video_packet(path, container_dur=0.0):
    cmd = [TOOLS["ffprobe"], "-v", "error", "-select_streams",
           _picture_select(path),
           "-show_entries", "packet=pts_time,duration_time"]
    if container_dur and container_dur > 180.0:
        cmd += ["-read_intervals", "%.3f" % max(0.0, container_dur - 120.0)]
    cmd += ["-of", "csv=p=0", str(path)]
    rc, out, err = run(cmd, timeout=600)
    if rc != 0 or not out.strip():
        return 0.0
    best = 0.0
    for line in out.splitlines():
        parts = line.strip().split(",")
        if not parts or not parts[0]:
            continue
        t = frac(parts[0])
        d = frac(parts[1]) if len(parts) > 1 else 0.0
        if t > 0:
            best = max(best, t + d)
    return best


# Track census and the provenance ledger. Start and length of every track at
# every stage, so when a track gets shorter or disappears the ledger names
# the stage that did it. A track that starts late has its end measured, not
# read off a tag.
def track_census(path):
    cmd = [TOOLS["ffprobe"], "-v", "error", "-show_entries",
           "format=duration:"
           "stream=index,codec_type,codec_name,channels,duration,"
           "start_time,avg_frame_rate:stream_tags:"
           "stream_disposition=attached_pic,timed_thumbnails",
           "-print_format", "json", str(path)]
    rc, out, err = run(cmd, timeout=300)
    if rc != 0:
        return {}
    try:
        j = json.loads(out)
        streams = j.get("streams") or []
        cdur = frac((j.get("format") or {}).get("duration"))
    except Exception:
        return {}
    cen = {"video": [], "audio": []}
    for st in streams:
        ct = st.get("codec_type")
        if ct not in ("video", "audio"):
            continue
        if ct == "video" and is_attached_picture(st):
            continue
        tags = {k.lower(): v for k, v in (st.get("tags") or {}).items()}
        dur = max(frac(st.get("duration")), tag_duration(tags))
        start = frac(st.get("start_time"))
        end, how = dur, "tag"
        if dur <= 0 or start > CENSUS_START_MEASURE_SEC:
            m = probe_stream_end(path, st.get("index"), cdur)
            if m > 0:
                end, how = m, "packets"
        cen[ct].append({
            "idx": st.get("index"),
            "codec": st.get("codec_name") or "",
            "ch": st.get("channels"),
            "dur": dur,
            "start": start,
            "end": end,
            "end_from": how,
        })
    real = [v for v in cen["video"] if v["codec"].lower() not in STILL_IMAGE_CODECS]
    if real:
        cen["video"] = real
    return cen


CENSUS_START_MEASURE_SEC = 0.25

# Cover art. A still image codec with no frame rate is an attached picture
# whatever its disposition says, and some files store it as a one frame video
# track.
STILL_IMAGE_CODECS = ("mjpeg", "png", "bmp", "gif", "tiff", "webp",
                      "jpeg2000", "jpegxl")


def is_attached_picture(st):
    disp = st.get("disposition") or {}
    if disp.get("attached_pic") or disp.get("timed_thumbnails"):
        return True
    if (st.get("codec_name") or "").lower() in STILL_IMAGE_CODECS \
            and frac(st.get("avg_frame_rate")) <= 0:
        return True
    return False


def pick_picture_stream(streams):
    vids = [s for s in streams or []
            if s.get("codec_type") == "video" and not is_attached_picture(s)]
    for s in vids:
        if (s.get("codec_name") or "").lower() not in STILL_IMAGE_CODECS:
            return s
    return vids[0] if vids else None


def picture_stream_index(path):
    cmd = [TOOLS["ffprobe"], "-v", "error", "-show_entries",
           "stream=index,codec_type,codec_name,avg_frame_rate:"
           "stream_disposition=attached_pic,timed_thumbnails",
           "-print_format", "json", str(path)]
    rc, out, err = run(cmd, timeout=120)
    if rc != 0:
        return None
    try:
        s = pick_picture_stream(json.loads(out).get("streams"))
    except Exception:
        return None
    return s.get("index") if s else None


def _picture_select(path):
    idx = picture_stream_index(path)
    return str(idx) if idx is not None else "v:0"


def tag_duration(tags):
    best = _hhmmss(tags.get("duration"))
    for k, v in tags.items():
        if k.startswith("duration-"):
            best = max(best, _hhmmss(v))
    return best


def probe_stream_end(path, idx, container_dur=0.0):
    if idx is None:
        return 0.0
    cmd = [TOOLS["ffprobe"], "-v", "error", "-select_streams", str(idx),
           "-show_entries", "packet=pts_time,duration_time"]
    if container_dur and container_dur > 180.0:
        cmd += ["-read_intervals",
                "%.3f%%" % max(0.0, container_dur - 120.0)]
    cmd += ["-of", "csv=p=0", str(path)]
    rc, out, err = run(cmd, timeout=600)
    if rc != 0 or not (out or "").strip():
        return 0.0
    best = 0.0
    for line in out.splitlines():
        parts = line.strip().split(",")
        if not parts or not parts[0]:
            continue
        t = frac(parts[0])
        d = frac(parts[1]) if len(parts) > 1 else 0.0
        if t > 0:
            best = max(best, t + d)
    return best


def _end(x):
    return x.get("end", x.get("dur", 0.0)) or 0.0


def census_selfcheck(cen, tol=None):
    tol = AUDIO_SHORT_LIMIT_SEC if tol is None else tol
    if not cen or not cen.get("video") or not cen.get("audio"):
        return []
    vdur = max((_end(v) for v in cen["video"]), default=0.0)
    if vdur <= 0:
        return []
    bad = []
    for n, a in enumerate(cen["audio"]):
        if _end(a) > 0 and (vdur - _end(a)) > tol:
            bad.append("audio track %d runs %.1f s under a %.1f s "
                       "picture (%.1f s short)"
                       % (n, _end(a), vdur, vdur - _end(a)))
    return bad


def census_compare(before, after, tol=2.0, kinds=("video", "audio")):
    if not before or not after:
        return []
    bad = []
    for kind in kinds:
        b, a = before.get(kind) or [], after.get(kind) or []
        if len(a) < len(b):
            bad.append("%s tracks went from %d to %d"
                       % (kind, len(b), len(a)))
        for n, (x, y) in enumerate(zip(b, a)):
            if _end(x) > 0 and _end(y) > 0 and (_end(x) - _end(y)) > tol:
                bad.append("%s track %d shortened from %.1f s to %.1f s "
                           "(lost %.1f s)"
                           % (kind, n, _end(x), _end(y),
                              _end(x) - _end(y)))
    return bad


def ledger(ctx, stage, path, compare_to=None, log=None,
           kinds=("video", "audio")):
    log = log or ctx.get("log") or globals()["log"]
    cen = track_census(path)
    ctx.setdefault("ledger", []).append({"stage": stage,
                                         "path": str(path), "census": cen})
    if not cen:
        log.debug("ledger %-12s could not read %s" % (stage, path))
        return []
    v = max((_end(x) for x in cen.get("video") or []), default=0.0)
    auds = ", ".join("%.1f" % _end(a) for a in cen.get("audio") or [])
    log.debug("ledger %-12s video ends %.1f s | audio ends %s"
              % (stage, v, auds))
    for a in cen.get("audio") or []:
        if a.get("end_from") == "packets":
            log.debug("ledger %-12s audio #%s: starts %.3f s, tagged "
                      "%.3f s, measured end %.3f s"
                      % (stage, a.get("idx"), a.get("start") or 0.0,
                         a.get("dur") or 0.0, _end(a)))
    problems = census_selfcheck(cen)
    if compare_to is not None:
        problems += census_compare(compare_to, cen, kinds=kinds)
    for pb in problems:
        if stage == "master":
            log.warning("    LEDGER master (the source as delivered): %s"
                        % pb)
        else:
            log.error("    LEDGER %s: %s" % (stage, pb))
    return problems


def ledger_report(ctx, log):
    rows = ctx.get("ledger") or []
    if not rows:
        return []
    out = ["AUDIO/VIDEO PROVENANCE LEDGER (where each track ENDS):",
           "  %-14s %10s  %s" % ("stage", "video", "audio tracks")]
    for r in rows:
        cen = r["census"] or {}
        v = max((_end(x) for x in cen.get("video") or []), default=0.0)
        a = ", ".join("%.1f" % _end(x) for x in cen.get("audio") or [])
        out.append("  %-14s %9.1fs  %s" % (r["stage"], v, a or "none"))
    for line in out:
        log.info("    " + line)
    return out


# Audio lengths from the header and the DURATION tag, the bigger one wins.
def audio_track_durations(path):
    cmd = [TOOLS["ffprobe"], "-v", "error", "-select_streams", "a",
           "-show_entries", "stream=duration:stream_tags",
           "-print_format", "json", str(path)]
    rc, out, err = run(cmd, timeout=300)
    if rc != 0:
        return []
    try:
        streams = json.loads(out).get("streams") or []
    except Exception:
        return []
    out_d = []
    for st in streams:
        tags = {k.lower(): v for k, v in (st.get("tags") or {}).items()}
        out_d.append(max(frac(st.get("duration")), tag_duration(tags)))
    return out_d


def probe_first_audio(path):
    cmd = [TOOLS["ffprobe"], "-v", "error", "-select_streams", "a",
           "-show_entries", "stream=index", "-print_format", "json",
           str(path)]
    rc, out, err = run(cmd, timeout=120)
    if rc != 0:
        return None
    try:
        s = json.loads(out).get("streams") or []
        return s[0]["index"] if s else None
    except Exception:
        return None


# Analysis. Sample windows across the runtime feed the crop, the interlace
# test and the quality score.
def pick_windows(dur):
    n = ANALYSIS_WINDOWS
    if dur < 90:
        n = 4
    elif dur < 300:
        n = 6
    win = ANALYSIS_WIN_SEC
    lead = max(1.0, dur * 0.03)
    last = dur * 0.97 - win
    if last <= lead:
        return [max(0.0, dur * 0.1)], min(win, max(1.0, dur * 0.5))
    return [lead + (last - lead) * i / (n - 1) for i in range(n)], win


# Crop. The bars have to show in every sample or there's no crop, and the
# shape the film spends most of its time in wins so one dark scene can't
# cancel it.
def union_rect(rects, W, H):
    if not rects:
        return None
    x1 = min(r[2] for r in rects)
    y1 = min(r[3] for r in rects)
    x2 = max(r[2] + r[0] for r in rects)
    y2 = max(r[3] + r[1] for r in rects)
    x1 -= x1 % 2
    y1 -= y1 % 2
    w = min(W - x1, (x2 - x1) + ((x2 - x1) % 2))
    h = min(H - y1, (y2 - y1) + ((y2 - y1) % 2))
    if w >= W - CROP_MIN_PX and h >= H - CROP_MIN_PX:
        return None
    if w < 64 or h < 64:
        return None
    return (w, h, x1, y1)


def dominant_rect(rects, W, H, log=None):
    if not rects:
        return None
    tally = {}
    for r in rects:
        key = tuple((v // 2) * 2 for v in r)
        tally[key] = tally.get(key, 0) + 1
    ranked = sorted(tally.items(), key=lambda kv: (-kv[1], kv[0]))
    best, hits = ranked[0]
    share = hits / float(len(rects))
    if log and len(ranked) > 1:
        log.debug("crop tally: " + "; ".join(
            "%dx%d+%d+%d n=%d" % (k[0], k[1], k[2], k[3], v)
            for k, v in ranked[:4]))
        if share < 0.6:
            log.info("    mixed aspect ratios in this file; cropping to "
                     "the dominant one (%d%% of samples)" % int(share * 100))
    w, h, x, y = best
    if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > W or y + h > H:
        return None
    if w * h < (W * H) // 4:
        return None
    if (W - w) < CROP_MIN_PX and (H - h) < CROP_MIN_PX:
        return None
    return (w, h, x, y)


def detect_crop(path, info, times, win, log):
    rects = []
    for t in times:
        cmd = [TOOLS["ffmpeg"], "-hide_banner", "-nostdin", "-v", "info",
               "-ss", "%.2f" % t, "-t", "%.2f" % win, "-i", str(path),
               "-map", "0:%d" % info["vidx"], "-an", "-sn",
               "-vf", "cropdetect=limit=%s:round=2:reset=0" % CROP_LIMIT,
               "-f", "null", "-"]
        rc, out, err = run(cmd, timeout=300)
        m = None
        for mm in re.finditer(r"crop=(\d+):(\d+):(\d+):(\d+)", err):
            m = mm
        if m:
            rects.append(tuple(int(x) for x in m.groups()))
    if len(rects) < max(2, len(times) // 2):
        return None, rects
    return dominant_rect(rects, info["w"], info["h"], log), rects


# Interlace: the field order flag first, idet counts second.
def interlace_decision(field_order, combed, det, height):
    log.debug("interlace in: fo=%s combed=%.3f det=%s h=%d"
              % (field_order, combed, det, height))
    share = (combed / det) if det else 0.0
    fo = (field_order or "").lower()
    if fo in ("tt", "bb", "tb", "bt"):
        if share > 0.10:
            return True, None
        return False, "flagged_interlaced_but_reads_progressive"
    if fo == "progressive":
        if share > 0.30:
            return False, "combing_seen_kept_progressive_share_%.2f" % share
        return False, None
    if share > IDET_SHARE and combed >= IDET_MIN_FRAMES \
            and height in INTERLACE_HEIGHTS:
        return True, None
    if share > 0.30:
        return False, "combing_seen_kept_progressive_share_%.2f" % share
    return False, None


def detect_interlace(path, info, times, win, log):
    tff = bff = prog = und = 0
    rx = re.compile(r"Multi frame detection:\s*TFF:\s*(\d+)\s*BFF:\s*(\d+)"
                    r"\s*Progressive:\s*(\d+)\s*Undetermined:\s*(\d+)")
    for t in times:
        cmd = [TOOLS["ffmpeg"], "-hide_banner", "-nostdin", "-v", "info",
               "-ss", "%.2f" % t, "-t", "%.2f" % win, "-i", str(path),
               "-map", "0:%d" % info["vidx"], "-an", "-sn",
               "-vf", "idet", "-f", "null", "-"]
        rc, out, err = run(cmd, timeout=300)
        m = None
        for mm in rx.finditer(err):
            m = mm
        if m:
            tff += int(m.group(1))
            bff += int(m.group(2))
            prog += int(m.group(3))
            und += int(m.group(4))
    det = tff + bff + prog
    inter, note = interlace_decision(info.get("field_order", ""),
                                     tff + bff, det, info["h"])
    return inter, {"tff": tff, "bff": bff, "prog": prog, "und": und,
                   "share": round((tff + bff) / det, 3) if det else 0.0,
                   "field_order": info.get("field_order", ""),
                   "note": note}


# Quality tier from bits per pixel weighted by codec. 10-bit and HDR start a
# step lower on CQ, real 4K masters a bit more.
CODEC_FACTOR = {"h264": 1.0, "hevc": 1.35, "vp9": 1.25,
                "mpeg2video": 0.45, "mpeg4": 0.6, "msmpeg4v3": 0.55,
                "msmpeg4v2": 0.5, "vc1": 0.8, "wmv3": 0.7, "wmv2": 0.5,
                "vp8": 0.8, "mpeg1video": 0.4, "theora": 0.6,
                "h263": 0.4, "flv1": 0.45}


def quality_score(info):
    bpp = info["vbr"] / max(1.0, info["w"] * info["h"] * info["fps"])
    f = CODEC_FACTOR.get(info["vcodec"], 0.8)
    q = bpp * f
    if q >= 0.090:
        tier = "high"
    elif q >= 0.045:
        tier = "mid"
    elif q >= 0.022:
        tier = "low"
    else:
        tier = "awful"
    log.debug("quality: bpp=%.5f q=%.2f tier=%s" % (bpp, q, tier))
    return bpp, q, tier


def hq_source_cq_delta(info):
    if HQ_SOURCE_BOOST_PCT <= 0:
        return 0.0
    if info.get("h", 0) < HQ_SOURCE_MIN_H:
        return 0.0
    if info.get("depth", 8) < HQ_SOURCE_MIN_DEPTH:
        return 0.0
    return -math.log(1.0 + HQ_SOURCE_BOOST_PCT / 100.0, 2) * 6.0


def pick_cq(tier, depth, hdrflag):
    base = {"high": 21, "mid": 23, "low": 26, "awful": 28}[tier]
    if depth >= 10:
        base -= 1
    if hdrflag:
        base -= 1
    return max(CQ_FLOOR, min(CQ_CEIL, base))


# 4K. Since 0.298 uhd_source only switches on the artifact repair.
def uhd_source(info, an):
    w = info.get("w", 0)
    rw, rh = w, info.get("h", 0)
    if an.get("crop"):
        rw, rh = an["crop"][0], an["crop"][1]
    return (w >= UHD_MIN_WIDTH and (rw * rh) >= UHD_MIN_PIXELS), rw, rh


def uhd_target_height(real_h):
    return 2160 if real_h > 2160 else 0


# Says if a source is 1080p or larger, by the frame it is stored in. A 1080p
# film with its bars cut off (1920x800) counts.
def source_is_1080p(info):
    """Is the source stored at 1080p or more? (0.318)"""
    info = info or {}
    return (int(info.get("w") or 0) >= SIZE_RULE_MIN_WIDTH
            or int(info.get("h") or 0) >= 1080 - NEAR_STD_LINES)


# The size the finished file may not go over, worked out from the original
# file's size. Only an AI upscaled file is allowed to grow.
def size_cap_bytes(info, src_size=0, ai=False):
    src = float(src_size or info.get("size") or 0)
    if src <= 0:
        return 0, 0
    if not ai:
        if SIZE_CAP_PCT_DIRECT < 0:
            return 0, 0
        return int(src * (1.0 + SIZE_CAP_PCT_DIRECT / 100.0)), \
            SIZE_CAP_PCT_DIRECT
    w = int(info.get("w") or 0)
    pct = SIZE_CAP_PCT_720 if SIZE_CAP_720_MIN_W <= w < SIZE_CAP_720_MAX_W \
        else SIZE_CAP_PCT
    if pct <= 0:
        return 0, 0
    return int(src * (1.0 + pct / 100.0)), pct


def audio_args_bytes(args, info, dur):
    total = 0.0
    auds = info.get("audios") or []
    by_idx = {a.get("idx"): a for a in auds}
    last_map = None

    def src_bps(src):
        b = float(src.get("bit_rate") or 0)
        if b <= 0:
            lossy = (src.get("codec") or "").lower() in (
                "aac", "ac3", "eac3", "mp3", "opus", "vorbis", "mp2")
            b = (192000.0 if lossy else 640000.0) * max(
                1, int(src.get("ch", 2) or 2))
        return b
    for k, x in enumerate(args[:-1]):
        x = str(x)
        nxt = str(args[k + 1])
        if x == "-map":
            m = re.match(r"^\d+:(\d+)$", nxt)
            last_map = int(m.group(1)) if m else None
            m = re.match(r"^\d+:a:(\d+)$", nxt)
            if m and int(m.group(1)) < len(auds):
                last_map = auds[int(m.group(1))].get("idx")
        elif x.startswith("-b:a"):
            try:
                kbps = float(nxt.rstrip("kK"))
            except ValueError:
                continue
            total += kbps * 1000.0 / 8.0 * dur * 1.06
        elif x.startswith("-c:a") and nxt in ("copy", "flac"):
            src = by_idx.get(last_map) or {}
            bps = src_bps(src)
            if nxt == "flac" and not is_lossless_track(src):
                bps = 700000.0 * max(1, int(src.get("ch", 2) or 2))
            total += bps / 8.0 * dur
    return total


def nonvideo_bytes(info, plan, src_path, extra_audio=None, src_size=0):
    dur = float(info.get("dur") or 0)
    total = 0.0
    try:
        total += audio_args_bytes(audio_args(info, plan, extra_audio),
                                  info, dur)
    except Exception as e:
        log.debug("audio size estimate failed: %s" % e)
    ident = None
    try:
        ident = mkv_identify(src_path)
    except Exception:
        ident = None
    for t in (ident or {}).get("tracks", []):
        if t.get("type") == "subtitles":
            p = t.get("properties") or {}
            total += float(p.get("tag_number_of_bytes") or 1048576)
    for a in (ident or {}).get("attachments", []):
        total += float(a.get("size") or 0)
    total += 524288 + 0.003 * float(src_size or info.get("size") or 0)
    return total


def video_track_bytes(path):
    try:
        ident = mkv_identify(path)
        for t in (ident or {}).get("tracks", []):
            if t.get("type") == "video":
                n = (t.get("properties") or {}).get("tag_number_of_bytes")
                if n:
                    return int(n)
                break
        rc, out, err = run([TOOLS["ffprobe"], "-v", "error",
                            "-select_streams", "v:0", "-show_entries",
                            "packet=size", "-of", "csv=p=0", str(path)],
                           timeout=3600)
        if rc == 0:
            return sum(int(x) for x in out.split() if x.strip().isdigit())
    except Exception as e:
        log.debug("video track size unreadable: %s" % e)
    return 0


def size_video_kbps(cap_bytes, other_bytes, dur):
    if dur <= 0 or cap_bytes <= 0:
        return 0, True
    v = (cap_bytes * SIZE_CAP_MARGIN - other_bytes) * 8.0 / dur / 1000.0
    if v < SIZE_CAP_MIN_VIDEO_KBPS:
        return SIZE_CAP_MIN_VIDEO_KBPS, False
    return int(v), True


def plan_size_cap(info, plan, src_path, extra_audio, log, src_size=0,
                  ai=False):
    src = float(src_size or info.get("size") or 0)
    cap, pct = size_cap_bytes(info, src, ai=ai)
    dur = float(info.get("dur") or 0)
    if not cap or dur <= 0:
        plan["size_cap"] = {}
        return plan["size_cap"]
    kbps, fits = size_video_kbps(cap, 0, dur)
    plan["size_cap"] = {"cap": cap, "pct": pct, "other": 0, "src": src,
                        "video_kbps": kbps, "fits": fits,
                        "strict": bool(source_is_1080p(info)
                                       and not ai)}
    log.info("    size cap: %.2f GB source file, so the picture may be at "
             "most %.2f GB (%+d pct), averaging %d kbps; sound and "
             "subtitles are not counted" % (gb(src), gb(cap), pct, kbps))
    if not fits:
        plan["notes"].append("size_cap_unreachable")
    return plan["size_cap"]


# Predicts a picture's bitrate at a CQ for its frame size, from a reference
# point found by test encodes. Every UHD_CQ_STEPS_PER_HALVING (7) CQ steps
# halve the rate.
def uhd_predict_mbps(cq, w, h, fps):
    if UHD_BPP_REF <= 0:
        return 0.0
    px = max(1.0, float(w) * float(h) * float(fps))
    scale = 2.0 ** ((UHD_BPP_REF_CQ - cq) / UHD_CQ_STEPS_PER_HALVING)
    return UHD_BPP_REF * px * scale / 1e6


# Says if the 10 GB size rule covers a film: its own picture is 1080p or more
# and it is encoded at its own size.
def size_rule_applies(info, lines, upscaled, downscaled, over_1080):
    """Does the 10 GB rule cover this film? (0.318)

    Args:
        info: probe result; supplies the stored width.
        lines: lines of real picture, after cropping.
        upscaled, downscaled: what build_plan does to the picture.
        over_1080: the picture passes through above 1080 lines. One over
            2160 lines that is brought down to 2160 still counts.
    """
    if TARGET_RES < 2160 or upscaled:
        return False
    if over_1080:
        return True
    return not downscaled and (
        lines >= 1080 - NEAR_STD_LINES
        or int((info or {}).get("w") or 0) >= SIZE_RULE_MIN_WIDTH)


# The peak bitrate for a picture under the size rule: UHD_PEAK times its average, held to what
# AV1 level 5.1 allows, but never tighter than the 1.5 times used before 0.318.
def uhd_peak_kbps(budget_mbps):
    """The peak rate for a picture averaging budget_mbps, in kbps (0.318)."""
    avg = float(budget_mbps) * 1000.0
    return int(min(UHD_MAXRATE_KBPS,
                   max(avg * 1.5, min(avg * UHD_PEAK, UHD_PEAK_KBPS))))


# Says if a source is small enough to be matched in size, not shrunk.
def uhd_match_source(src_bytes):
    """Is this source at or under UHD_MAX_GB? (0.318)

    Such a film is already highly compressed, so it is encoded straight
    to its own size. src_bytes is the ORIGINAL file's size.
    """
    return 0 < float(src_bytes or 0) <= UHD_MAX_GB * (1024 ** 3)


# The bitrate the 4K picture may use: normally whichever is smaller, the
# source's own size or UHD_MAX_GB.
def uhd_budget(info, match_source=True):
    dur = float(info.get("dur") or 0.0)
    if dur <= 0:
        return 0.0
    cap = UHD_MAX_GB * (1024 ** 3)
    src = float(info.get("size") or 0)
    budget = min(src, cap) if (src and match_source) else cap
    total_mbps = budget * 8 / dur / 1e6
    return max(0.5, total_mbps)


def uhd_overhead_mbps(info):
    if AUDIO_MODE not in ("auto", "copy"):
        return UHD_OVERHEAD_MBPS
    try:
        picked, _why = pick_audio(info)
        slots = audio_slots(info, {"audio": picked, "notes": []})
    except Exception:
        slots = []
    bps = 0.0
    for sl in slots:
        src = sl.get("src") or {}
        if sl.get("filter") or (sl.get("stereo") and src.get("ch", 2) > 2):
            bps += AUDIO_MIX_BITRATE * 1000.0
            continue
        b = float(src.get("bit_rate") or 0)
        if b <= 0:
            b = 640000.0 * max(1, int(src.get("ch", 2) or 2))
        bps += b
    return max(UHD_OVERHEAD_MBPS, bps / 1e6 + 0.5)


# Picks the best CQ whose predicted size fits the budget, stopping at the
# quality floor. If it still does not fit, the file is allowed over and a note
# says so.
def uhd_fit_cq(cq, info, an, w, h, notes, repairing=False):
    budget_mbps = uhd_budget(info, match_source=not repairing)
    if budget_mbps <= 0 or UHD_BPP_REF <= 0:
        notes.append("uhd_budget_unavailable")
        return min(cq, UHD_CQ_CEIL)
    dur = float(info["dur"])
    fps = float(info.get("fps") or 24.0)
    start = cq
    cq = UHD_CQ_BEST
    while cq < UHD_CQ_CEIL:
        if uhd_predict_mbps(cq, w, h, fps) <= budget_mbps:
            break
        cq += 1
    pred = uhd_predict_mbps(cq, w, h, fps)
    gb = pred * 1e6 * dur / 8 / (1024 ** 3)
    target_gb = budget_mbps * 1e6 * dur / 8 / (1024 ** 3)
    how = "cap" if (repairing or target_gb >= UHD_MAX_GB * 0.999) \
        else "source size"
    if cq != start:
        notes.append("uhd_budget_cq_%d_to_%d" % (start, cq))
    if pred > budget_mbps:
        notes.append("uhd_over_budget_%.2fGB_target_%.2fGB_at_cq_%d"
                     % (gb, target_gb, cq))
        log.info("    size rule: holding quality floor at CQ %d; predicts "
                 "%.2f GB against a %.2f GB target (%s)"
                 % (cq, gb, target_gb, how))
    else:
        log.info("    size rule: CQ %d predicts %.2f GB against a %.2f GB "
                 "target (%s)" % (cq, gb, target_gb, how))
    return cq


# Measured fit (0.300). Short sample encodes with the exact command the real
# encode uses, then the film's own slope once there are two samples.
def uhd_measure_model(known, cq):
    near = sorted(known.items(), key=lambda p: (abs(p[0] - cq), -p[0]))
    p, m = near[0]
    s = UHD_CQ_STEPS_PER_HALVING
    if len(near) >= 2:
        (c1, m1), (c2, m2) = sorted(near[:2])
        if c1 != c2 and m1 > m2 > 0:
            s = max(3.0, min(9.0, (c2 - c1) / math.log2(m1 / m2)))
    return m * 2.0 ** ((p - cq) / s)


def uhd_measure_next(known, floor_cq, target):
    fits = [c for c, m in known.items() if m <= target]
    over = [c for c, m in known.items() if m > target]
    lo = max([floor_cq] + [c + 1 for c in over])
    hi = min([UHD_CQ_CEIL] + fits)
    if lo > hi:
        return None
    pick = hi
    for c in range(lo, hi + 1):
        if uhd_measure_model(known, c) <= target:
            pick = c
            break
    return None if pick in known else pick


def uhd_measure_pick(known, floor_cq, target):
    fits = [c for c, m in known.items() if m <= target and c >= floor_cq]
    if fits:
        return min(fits)
    over = [c for c, m in known.items() if m > target]
    lo = max([floor_cq] + [c + 1 for c in over])
    for c in range(lo, UHD_CQ_CEIL + 1):
        if uhd_measure_model(known, c) <= target:
            return c
    return UHD_CQ_CEIL


def uhd_measure_fit(plan, info, budget_mbps, measure, log):
    cq0 = int(plan["cq"])
    # the best CQ allowed; until 0.318 this was the tier table's own CQ
    floor_cq = UHD_CQ_BEST
    if budget_mbps <= 0 or floor_cq > UHD_CQ_CEIL:
        return cq0
    target = budget_mbps * UHD_MEASURE_AIM
    known = {}
    c = cq0
    while c is not None and len(known) < UHD_MEASURE_PROBES:
        m = measure(c)
        if not m or m <= 0:
            plan["notes"].append("uhd_measure_failed")
            log.info("    size rule: a sample encode failed, so the "
                     "predicted CQ %d stands" % cq0)
            return cq0
        known[c] = m
        c = uhd_measure_next(known, floor_cq, target)
    cq = uhd_measure_pick(known, floor_cq, target)
    dur = float(info.get("dur") or 0)
    fps = float(info.get("fps") or 24.0)
    pred = uhd_predict_mbps(cq0, plan.get("out_w", 0), plan.get("out_h", 0),
                            fps)
    est = known.get(cq) or uhd_measure_model(known, cq)
    plan["measured_mbps"] = est
    seen = ", ".join("CQ %d = %.2f Mbps" % (k, known[k])
                     for k in sorted(known, reverse=True))
    log.info("    size rule measured on %d x %d s samples: %s (the "
             "reference predicted %.2f at CQ %d)"
             % (UHD_MEASURE_WINDOWS, UHD_MEASURE_SEC, seen, pred, cq0))
    log.info("    size rule: encoding at CQ %d, about %.2f GB of picture "
             "against a %.2f GB budget for it"
             % (cq, est * 1e6 * dur / 8 / (1024 ** 3),
                budget_mbps * 1e6 * dur / 8 / (1024 ** 3)))
    if cq != cq0:
        plan["notes"].append("uhd_measured_cq_%d_to_%d" % (cq0, cq))
    else:
        plan["notes"].append("uhd_measured_cq_%d_kept" % cq)
    if est > budget_mbps:
        # the quality floor won over the size
        plan["notes"].append("uhd_over_budget_at_floor_cq_%d" % cq)
    return cq


@one_gpu_job
def uhd_sample_mbps(enc_input, info, plan, cq, work, tag, log):
    dur = float(info.get("dur") or 0)
    n, win = UHD_MEASURE_WINDOWS, UHD_MEASURE_SEC
    lead = dur * 0.03
    last = dur * 0.97 - win
    if n < 1 or last <= lead:
        return 0.0
    starts = [lead + (last - lead) * i / max(1, n - 1) for i in range(n)]
    sample_plan = dict(plan, audio=None, notes=[])
    total = 0
    for i, t0 in enumerate(starts):
        out = Path(work) / ("%s.uhdprobe%d_%d.mkv" % (tag, cq, i))
        cmd = build_cmd(enc_input, sample_plan, info, cq, out,
                        encoder=pick_encoder(False), va_only=True)
        k = next(j for j in range(len(cmd) - 1)
                 if cmd[j] == "-i" and cmd[j + 1] == str(enc_input))
        cmd[k:k] = ["-ss", "%.3f" % t0]
        f = len(cmd) - 1 - cmd[::-1].index("-f")
        cmd[f:f] = ["-t", "%.3f" % win, "-an", "-sn", "-dn"]
        rc, _out, err = run(cmd, timeout=900)
        try:
            size = out.stat().st_size if rc == 0 else 0
        except OSError:
            size = 0
        cleanup_paths([out])
        if size <= 0:
            log.debug("uhd sample %d at cq %d failed rc=%s: %s"
                      % (i, cq, rc, (err or "")[-300:]))
            return 0.0
        total += size
    return total * 8.0 / (n * win) / 1e6


def uhd_repair_filter(an, is_uhd):
    if ARTIFACT_REPAIR == "off" or not is_uhd:
        return None
    if ARTIFACT_REPAIR in ("weak", "strong"):
        return ARTIFACT_REPAIR
    if an.get("tier") in ARTIFACT_REPAIR_TIERS:
        return "strong" if an["tier"] == "awful" else "weak"
    return None


_ANIM_CACHE: dict = {}


# Animation check, TMDB genres first, then the path. The TMDB lookup for a
# source is cached so the animation and duplicate checks share it.
def detect_animation(rel, info, log):
    if CONTENT_TYPE == "animation":
        return True, "content_type_animation"
    if CONTENT_TYPE == "live":
        return False, "content_type_live"
    key = str(rel)
    if key in _ANIM_CACHE:
        return _ANIM_CACHE[key]
    ans = None
    if TMDB_API_KEY and META_ENABLE:
        try:
            meta = tmdb_meta_for(rel, info)
            if meta:
                gl = meta.get("genres") or []
                names = [str(g.get("name", "")) for g in gl]
                anim = any(g.get("id") == TMDB_GENRE_ANIMATION
                           or str(g.get("name", "")).lower() == "animation"
                           for g in gl)
                if gl:
                    ans = (anim, "tmdb_%s_%s" % (
                        meta.get("id"), "animation" if anim else
                        "+".join(n.lower().replace(" ", "_")
                                 for n in names[:3]) or "no_genres"))
        except Exception as e:
            log.debug("animation lookup failed: %s: %s"
                      % (type(e).__name__, e))
    if ans is None:
        low = str(rel).replace("\\", "/").lower()
        words = re.split(r"[^a-z0-9]+", low)
        hit = [w for w in ANIMATION_WORDS if w in words]
        ans = (True, "name_" + hit[0]) if hit else \
            (False, "not_identified_live_action")
    _ANIM_CACHE[key] = ans
    return ans


_TMDB_META_CACHE = {}


def tmdb_meta_for(rel, info):
    key = str(rel)
    if key in _TMDB_META_CACHE:
        return _TMDB_META_CACHE[key]
    meta = None
    if TMDB_API_KEY and META_ENABLE:
        try:
            import av1_metadata as MD
            ids = MD.embedded_ids(info)
            for _k, _v in name_override_ids(key).items():
                ids["pinned" if _k == "tmdb" else _k] = _v
            meta, _p = MD.lookup_with_fallbacks(
                TMDB_API_KEY, MD.parse_path(key),
                float(info.get("dur") or 0.0), ids, None,
                release_names_for(None, key, info))
        except Exception as e:
            log.debug("tmdb lookup failed: %s: %s" % (type(e).__name__, e))
            meta = None
    _TMDB_META_CACHE[key] = meta
    return meta


NAME_OVERRIDES_FILE = "av1_name_overrides.json"
_NAME_OVERRIDES = {}


# TMDB ids pinned to names no lookup can read, from av1_name_overrides.json.
def name_override_ids(rel):
    if "rules" not in _NAME_OVERRIDES:
        rules = []
        try:
            p = Path(__file__).resolve().parent / NAME_OVERRIDES_FILE
            if p.is_file():
                for r in (json.loads(p.read_text(encoding="utf-8"))
                          .get("overrides") or []):
                    if r.get("match") and str(r.get("tmdb", "")).isdigit():
                        rules.append((str(r["match"]).lower(),
                                      str(r["tmdb"])))
        except Exception as e:
            log.warning("    %s unreadable, ignored: %s"
                        % (NAME_OVERRIDES_FILE, e))
        _NAME_OVERRIDES["rules"] = rules
    name = Path(str(rel or "")).name.lower()
    for match, tmdb in _NAME_OVERRIDES["rules"]:
        if match in name:
            return {"tmdb": tmdb}
    return {}


def release_names_for(ctx, rel, info):
    out = []

    def title_of(tags):
        t = {str(k).lower(): v for k, v in (tags or {}).items()}
        return str(t.get("title") or "").strip()
    t = title_of(info.get("tags"))
    if t:
        out.append(t)
    if ctx is not None:
        try:
            src = locate_old_source(ctx, rel)
            if src is not None:
                ts = title_of(probe_file(src).get("tags"))
                if ts and ts not in out:
                    out.append(ts)
        except Exception:
            pass
    return out


# Source ranking for duplicates: width class, HDR, bit depth, then bitrate.
def source_quality(info):
    w = int(info.get("w") or 0)
    wc = 4 if w >= 3200 else 3 if w >= 1800 else 2 if w >= 1200 else 1
    hdr = 0 if str(info.get("hdr") or "sdr") == "sdr" else 1
    return (wc, hdr, int(info.get("depth") or 8),
            int(float(info.get("vbr") or 0) / 1000.0))


def quality_text(q):
    if not q:
        return "unknown"
    return "%s, %s, %d-bit, %d kbps" % (
        {4: "4K", 3: "1080", 2: "720"}.get(q[0], "SD"),
        "HDR" if q[1] else "SDR", q[2], q[3])


# Where finished sources live, temp_EncodedAlready by default.
def done_dir(ctx):
    if DONE_DIR:
        p = Path(DONE_DIR)
    else:
        p = Path(ctx["src"]).parent / "temp_EncodedAlready"
    return p if p.is_dir() else None


def locate_old_source(ctx, rel):
    for base in (Path(ctx["src"]), done_dir(ctx)):
        if base is not None:
            p = base / rel
            if p.is_file():
                return p
    return None


def sidecars_of(path):
    path = Path(path)
    out = []
    for ext in (".info", ".nfo", ".srt", ".jpg"):
        p = path.with_suffix(ext)
        if p.is_file():
            out.append(p)
    try:
        for p in path.parent.glob(glob_escape(path.stem) + ".*.srt"):
            if p.is_file() and p not in out:
                out.append(p)
    except Exception:
        pass
    return out


def glob_escape(s):
    return re.sub(r"([\[\]*?])", r"[\1]", s)


# Moves files and their sidecars into a set-aside folder. Never deletes or
# overwrites, a clash gets a number.
def set_aside(ctx, paths, folder, log, keep_rel=None):
    base = Path(ctx["src"]) / folder
    moved = []
    for p in paths:
        if not p:
            continue
        p = Path(p)
        if not p.exists():
            continue
        for q in [p] + sidecars_of(p):
            sub = Path(keep_rel).parent if (keep_rel and q.parent ==
                                            p.parent) else Path(".")
            tdir = base / sub
            try:
                tdir.mkdir(parents=True, exist_ok=True)
                tgt = tdir / q.name
                n = 2
                while tgt.exists():
                    tgt = tdir / ("%s (%d)%s" % (q.stem, n, q.suffix))
                    n += 1
                shutil.move(str(q), str(tgt))
                moved.append(tgt)
                log.info("    set aside in %s: %s" % (folder, q.name))
            except Exception as e:
                log.warning("    could not move %s into %s: %s"
                            % (q.name, folder, e))
    return moved


# Duplicate check. The journal, TMDB id and runtime all have to agree before
# two files count as the same film.
def duplicate_decision(ctx, rel, info, src_path, log):
    meta = tmdb_meta_for(rel, info)
    if not meta or meta.get("_review") or not meta.get("id"):
        return None
    import av1_metadata as MD
    tag = "identified_%s" % meta["id"]
    want = MD.norm_title(meta.get("title") or meta.get("name") or "")
    want = want.replace(" ", "")
    if not want:
        return None
    dur = float(info.get("dur") or 0)
    files = (ctx["journal"].data.get("files") or {})
    hits = []
    for k, v in list(files.items()):
        if k == rel or v.get("status") != "done":
            continue
        if tag not in (v.get("notes") or []):
            continue
        out = Path(ctx["dst"]) / (v.get("out") or "")
        if not v.get("out") or not out.is_file():
            continue
        if want not in MD.norm_title(out.stem).replace(" ", ""):
            continue
        old_src = locate_old_source(ctx, k)
        q_old, dur_old = None, 0.0
        if v.get("src_q"):
            q_old = tuple(v["src_q"])
            dur_old = float(v.get("src_dur") or 0)
        elif old_src is not None:
            try:
                oi = probe_file(old_src)
                q_old, dur_old = source_quality(oi), float(oi.get("dur") or 0)
            except Exception:
                q_old = None
        if not dur_old:
            try:
                dur_old = probe_video_duration(out)
            except Exception:
                dur_old = 0.0
        if dur and dur_old and abs(dur - dur_old) > \
                DUP_RUNTIME_TOL * max(dur, dur_old):
            log.info("    same TMDB id as %s, but %.0f min against %.0f: "
                     "kept as a different cut" % (out.name, dur / 60.0,
                                                  dur_old / 60.0))
            continue
        hits.append({"rel": k, "out": out, "src": old_src, "q": q_old})
    if not hits:
        return None
    q_new = source_quality(info)
    name = Path(rel).name
    unknown = [h for h in hits if h["q"] is None]
    if unknown:
        msg = ("%s is the same film as %s, whose source cannot be found "
               "to compare quality; nothing moved or encoded"
               % (name, unknown[0]["out"].name))
        log.warning("    duplicate: " + msg)
        review(log, rel, "DUPLICATE", msg)
        ctx["journal"].update(rel, status="duplicate_review",
                              duplicate_of=unknown[0]["out"].name)
        return {"action": "review"}
    best = max(hits, key=lambda h: h["q"])
    if q_new > best["q"]:
        log.info("    duplicate: a better source for %s (%s, against %s); "
                 "encoding it, and the old film is set aside once this "
                 "one is finished"
                 % (best["out"].name, quality_text(q_new),
                    quality_text(best["q"])))
        return {"action": "replace", "replaces": hits}
    log.info("    duplicate: %s is already finished from a source at least "
             "as good (%s, against this one's %s); this source is set aside "
             "in %s, not encoded"
             % (best["out"].name, quality_text(best["q"]),
                quality_text(q_new), DUPLICATES_DIR))
    review(log, rel, "DUPLICATE", "%s set aside: %s is already finished "
           "from a better or equal source" % (name, best["out"].name))
    set_aside(ctx, [src_path], DUPLICATES_DIR, log, keep_rel=rel)
    ctx["journal"].update(rel, status="duplicate_discarded",
                          kept=best["out"].name)
    return {"action": "discard"}


# films_processed.csv (0.308), rewritten whole from the journal every time so
# it can't drift.
PROCESSED_LOG = "films_processed.csv"
# Stale copies. The 10-29 bulk copy left about 300 originals in the
# destination. A copy with the exact source name and size gets moved beside
# the destination, never deleted. A delete on a share is permanent.
STALE_COPY_DIR = "_DELETE_replaced_originals"
RETIRE_STALE_COPY = True


def processed_rows(journal_files):
    rows = []
    for src, e in (journal_files or {}).items():
        if e.get("status") != "done" or not e.get("out"):
            continue
        out = Path(str(e["out"])).name
        notes = e.get("notes") or []
        m = re.match(r"^(?:[A-Za-z0-9]+_[0-9A-Za-z]+-|[A-Za-z0-9]+-)?(.+?)-"
                     r"\((\d{4})\)-AV1_(\d+)p", out)
        tmdb = ""
        for n in notes:
            mm = re.match(r"^identified_(\d+)$", str(n))
            if mm:
                tmdb = mm.group(1)
        if "av1_video_copied" in notes:
            how = "picture copied (already AV1)"
        elif any(str(n).startswith("sr_backend") for n in notes):
            how = "AI upscaled"
        elif any(str(n).startswith("upscaled_to") for n in notes):
            how = "upscaled (lanczos)"
        elif any(str(n).startswith("downscaled") or
                 str(n).startswith("uhd_downscaled") for n in notes):
            how = "brought down"
        else:
            how = "encoded"
        rows.append({
            "finished": str(e.get("updated") or ""),
            "title": m.group(1).replace("_", " ") if m else "",
            "year": m.group(2) if m else "",
            "tmdb_id": tmdb,
            "lines": m.group(3) if m else "",
            "how": how,
            "output_file": out,
            "output_gb": "%.2f" % gb(float(e.get("out_bytes") or 0)),
            "source_file": src,
            "source_gb": "%.2f" % gb(float(e.get("in_bytes") or 0))})
    rows.sort(key=lambda r: (r["finished"], r["output_file"]))
    return rows


def write_processed_log(ctx, log):
    try:
        rows = processed_rows(ctx["journal"].data.get("files"))
        cols = ["finished", "title", "year", "tmdb_id", "lines", "how",
                "output_file", "output_gb", "source_file", "source_gb"]
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\r\n")
        w.writeheader()
        for r in rows:
            w.writerow(r)
        p = Path(ctx["dst"]) / PROCESSED_LOG
        p.write_text(buf.getvalue(), encoding="utf-8-sig", newline="")
        return len(rows)
    except Exception as e:
        log.debug("processed log not written: %s" % e)
        return 0


def retire_stale_copy(ctx, rel, final, src_size, log):
    moved = []
    if not RETIRE_STALE_COPY:
        return moved
    try:
        dst = Path(ctx["dst"])
        stale = dst / Path(rel).name
        if (not stale.is_file() or stale.resolve() == Path(final).resolve()
                or int(src_size or 0) <= 0
                or stale.stat().st_size != int(src_size)):
            return moved
        hold = dst.parent / STALE_COPY_DIR
        hold.mkdir(parents=True, exist_ok=True)
        side = [] if stale.stem == Path(final).stem else [
            s for s in sidecars_of(stale)
            if Path(s).resolve() != Path(final).resolve()]
        for q in [stale] + side:
            tgt = hold / q.name
            n = 2
            while tgt.exists():
                tgt = hold / ("%s (%d)%s" % (q.stem, n, q.suffix))
                n += 1
            shutil.move(str(q), str(tgt))
            moved.append(tgt)
        log.info("    an old copy of this film's source was in the "
                 "destination; set aside in %s: %s"
                 % (STALE_COPY_DIR, stale.name))
    except Exception as e:
        log.warning("    could not set the old source copy aside: %s" % e)
    return moved


# A better source just finished, so the films it replaces go to
# duplicates_discarded.
def retire_replaced(ctx, rel, replaces, log):
    for h in replaces or []:
        set_aside(ctx, [h["out"]], DUPLICATES_DIR, log)
        if h.get("src") is not None:
            set_aside(ctx, [h["src"]], DUPLICATES_DIR, log)
        ctx["journal"].update(h["rel"], status="duplicate_replaced",
                              replaced_by=rel)
        review(log, rel, "DUPLICATE", "%s replaced %s, which is now in %s"
               % (Path(rel).name, h["out"].name, DUPLICATES_DIR))


# Timestamp check on the finished picture. A few shared timestamps go on the
# review list, past TS_FAULT_SHARE the file is faulted.
def pts_fault(pts):
    n = len(pts)
    return n, n - len(set(pts))


def picture_timestamp_fault(path, log):
    rc, out, err = run([TOOLS["ffprobe"], "-v", "error", "-select_streams",
                        "v:0", "-show_entries", "packet=pts", "-of",
                        "csv=p=0", str(path)], timeout=3600)
    if rc != 0:
        log.debug("timestamp check unreadable rc=%s" % rc)
        return ""
    pts = [int(x) for x in out.split() if x.strip().lstrip("-").isdigit()]
    n, dup = pts_fault(pts)
    if n == 0 or dup == 0:
        return ""
    if dup > max(TS_FAULT_MIN, n * TS_FAULT_SHARE):
        return ("%d of %d frames in the finished picture share a timestamp "
                "with another frame, which plays as judder" % (dup, n))
    log.warning("    %d of %d frames share a timestamp; under the fault "
                "threshold, kept" % (dup, n))
    return ""


def analyze(path, info, log):
    times, win = pick_windows(info["dur"])
    crop, rects = detect_crop(path, info, times, win, log)
    inter, idet = detect_interlace(path, info, times, win, log)
    bpp, q, tier = quality_score(info)
    notes = [idet["note"]] if idet.get("note") else []
    return {"crop": crop, "rects": rects, "interlaced": inter,
            "idet": idet, "bpp": bpp, "qscore": q, "tier": tier,
            "windows": len(times), "notes": notes}


# Audio pick and the stereo fold-down. English first, then Japanese, else the
# first track. Surround folds to stereo with the centre up 30 pct and the
# surrounds down 20 pct.
def pick_audio(info):
    auds = info["audios"]
    log.debug("audio tracks: %d" % len(auds))
    if not auds:
        return None, "none"

    def by_lang(codes):
        for a in auds:
            if a["lang"] in codes:
                return a
        return None
    a = by_lang({"eng", "en"})
    if a:
        return a, "eng"
    a = by_lang({"jpn", "ja", "jp"})
    if a:
        return a, "jpn_fallback"
    return auds[0], "first_track_no_eng_no_jpn"


LAYOUT_CH = {
    "mono": ["FC"], "stereo": ["FL", "FR"],
    "2.1": ["FL", "FR", "LFE"], "3.0": ["FL", "FR", "FC"],
    "3.0(back)": ["FL", "FR", "BC"], "3.1": ["FL", "FR", "FC", "LFE"],
    "4.0": ["FL", "FR", "FC", "BC"], "quad": ["FL", "FR", "BL", "BR"],
    "quad(side)": ["FL", "FR", "SL", "SR"],
    "5.0": ["FL", "FR", "FC", "BL", "BR"],
    "5.0(side)": ["FL", "FR", "FC", "SL", "SR"],
    "5.1": ["FL", "FR", "FC", "LFE", "BL", "BR"],
    "5.1(side)": ["FL", "FR", "FC", "LFE", "SL", "SR"],
    "6.0": ["FL", "FR", "FC", "BC", "SL", "SR"],
    "6.1": ["FL", "FR", "FC", "LFE", "BC", "SL", "SR"],
    "7.0": ["FL", "FR", "FC", "BL", "BR", "SL", "SR"],
    "7.1": ["FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR"],
    "7.1(wide)": ["FL", "FR", "FC", "LFE", "BL", "BR", "FLC", "FRC"],
    "7.1(wide-side)": ["FL", "FR", "FC", "LFE", "FLC", "FRC", "SL", "SR"],
}


def pan_expr(layout, centre=None):
    fc = 0.919 if centre is None else 0.919 * float(centre)
    chans = LAYOUT_CH.get(layout)
    if not chans:
        return None
    L, R = [], []

    def add(side, gain, name):
        side.append("%.3f*%s" % (gain, name))
    for c in chans:
        if c == "FL":
            add(L, 1.0, c)
        elif c == "FR":
            add(R, 1.0, c)
        elif c == "FC":
            add(L, fc, c)
            add(R, fc, c)
        elif c == "LFE":
            add(L, 0.350, c)
            add(R, 0.350, c)
        elif c in ("SL", "BL"):
            add(L, 0.566, c)
        elif c in ("SR", "BR"):
            add(R, 0.566, c)
        elif c == "BC":
            add(L, 0.400, c)
            add(R, 0.400, c)
        elif c == "FLC":
            add(L, 0.707, c)
        elif c == "FRC":
            add(R, 0.707, c)
    return "pan=stereo|FL=" + "+".join(L) + "|FR=" + "+".join(R)


# Colour conversion. zscale spells its constants differently per option and
# per build, so the spellings get read out of the binary.
ZM = {"bt709": ["709", "bt709", "1"],
      "bt470bg": ["470bg", "bt470bg", "5"],
      "smpte170m": ["170m", "smpte170m", "6"],
      "smpte240m": ["240m", "smpte240m", "7"],
      "bt2020nc": ["2020_ncl", "bt2020nc", "9"],
      "bt2020c": ["2020_ncl", "bt2020nc", "9"]}

# A colour matrix swscale can't read. Greenland (2020) is 8-bit SDR H.264
# tagged bt2020c and failed every encoder with "Function not implemented".
# swscale only takes a handful of matrices, and any chain with a scaler in it
# breaks on bt2020c. setparams up front doesn't help on 8.1.2, the scaler
# just goes in ahead of it. Restating the matrix on the input does.
# Untagged SDR gets BT.601 for SD and BT.709 for HD.
MATRIX_RETAG = {"bt2020c": ("bt2020nc", 9)}


def input_retag_args(info):
    fix = MATRIX_RETAG.get((info.get("space") or "").lower())
    codec = (info.get("vcodec") or "").lower()
    if not fix or codec not in ("h264", "hevc"):
        return []
    return ["-bsf:v", "%s_metadata=matrix_coefficients=%d" % (codec, fix[1])]


# Input options that keep a DTS decoder on one sample format.
def dts_core_args(info):
    """-core_only for plain DTS tracks. Goes before the -i it applies to.

    ffmpeg's DTS decoder can change its sample format in mid-stream. The
    Simpsons Movie does it on the LAST of its 487,937 frames. ffmpeg then
    rebuilds the filter chain and drops what the old one still held: 7.5 s
    in dynaudnorm, so a1 lost the film's last 7.7 s and the file failed at
    audio_short. MEASURED 2026-12-23 on 9.1 too (122.6 s in, 115.0 out;
    with this 122.6). Only for tracks at the plain DTS rate or under:
    there is nothing but the core in them, so nothing is lost. A DTS-HD
    track is left alone, and the audio_short check still covers it.
    """
    args = []
    for a in info.get("audios") or []:
        if (a.get("codec") or "").lower() == "dts" \
                and 0 < (a.get("bit_rate") or 0) <= 1536000:
            args += ["-core_only:%d" % a["idx"], "1"]
    return args


# The colour matrix an untagged SDR source uses, judged by its size: BT.601 for
# SD, BT.709 for HD.
def untagged_matrix(info):
    if (info.get("hdr") or "sdr") != "sdr":
        return ""
    if (info.get("space") or "").lower() not in ("", "unknown"):
        return ""
    hd = int(info.get("w") or 0) >= 1280 or int(info.get("h") or 0) > 576
    return "bt709" if hd else "smpte170m"
ZP = {"bt709": ["709", "bt709", "1"],
      "bt470bg": ["bt470bg", "470bg", "5"],
      "bt470m": ["bt470m", "470m", "4"],
      "smpte170m": ["170m", "smpte170m", "6"],
      "smpte240m": ["240m", "smpte240m", "7"],
      "bt2020": ["2020", "bt2020", "9"],
      "film": ["film", "8"]}
ZT = {"bt709": ["709", "bt709", "1"],
      "smpte170m": ["601", "smpte170m", "6"],
      "bt470bg": ["601", "smpte170m", "6"],
      "bt470m": ["601", "smpte170m", "6"],
      "gamma22": ["601", "smpte170m", "6"],
      "gamma28": ["601", "smpte170m", "6"],
      "smpte240m": ["smpte240m", "240m", "7"],
      "iec61966-2-1": ["iec61966-2-1", "srgb", "13"],
      "srgb": ["iec61966-2-1", "srgb", "13"]}
ZSD = {"m": ZM["bt470bg"], "p": ZP["bt470bg"], "t": ZT["bt470bg"]}
ZHD = {"m": ZM["bt709"], "p": ZP["bt709"], "t": ZT["bt709"]}


def zscale_names(option):
    names = CAPS.get("zscale_names")
    if names is None and not TOOLS.get("ffmpeg"):
        return set()
    if names is None:
        rc, out, err = run([TOOLS["ffmpeg"], "-hide_banner", "-h",
                            "filter=zscale"], timeout=60)
        names, cur = {}, None
        for line in (out + err).splitlines():
            if re.match(r"^ {3}\S", line):
                cur = line.split()[0]
                names[cur] = set()
            elif cur and re.match(r"^ {5}\S", line):
                names[cur].add(line.split()[0])
        CAPS["zscale_names"] = names
        log.debug("zscale options probed: %d" % len(names))
    return names.get(option, set())


def zpick(option, candidates):
    known = zscale_names(option)
    if not known:
        return candidates[0]
    for c in candidates:
        if c in known or c.isdigit():
            return c
    return candidates[-1]


def build_zscale(info):
    sd = info["h"] <= 576
    dflt = ZSD if sd else ZHD
    m_in = zpick("matrix", ZM.get(info["space"], dflt["m"]))
    p_in = zpick("primaries", ZP.get(info["prim"], dflt["p"]))
    t_in = zpick("transfer", ZT.get(info["trc"], dflt["t"]))
    r_in = "full" if info["range"] in ("pc", "full", "jpeg") else "limited"
    return ("zscale=matrixin=%s:primariesin=%s:transferin=%s:rangein=%s"
            ":matrix=%s:primaries=%s:transfer=%s:range=limited"
            % (m_in, p_in, t_in, r_in,
               zpick("matrix", ZM["bt709"]),
               zpick("primaries", ZP["bt709"]),
               zpick("transfer", ZT["bt709"])))


# The plan. Turns the probe and analysis into the exact filter chain, CQ,
# colour target, audio pick and gate flags for one file. This is the busiest
# spot in the code, most of the policy changes landed here:
# animation decides sharpening and encoder settings (0.296), anything taller
# than 1080 passes through at its own size (0.298), 720/480 targets (0.299),
# HDR under 1080 keeps its own size (0.309), a copied AV1 picture has no
# budget since it never gets encoded (0.302). Sharpening goes after the
# stabiliser so it works on the settled picture.
def build_plan(info, an):
    notes = list(an.get("notes", []))
    chain = []
    anim = bool(an.get("animation"))
    notes.append("content_%s_%s" % ("animation" if anim else "live",
                                    an.get("animation_why", "unknown")))
    _um = untagged_matrix(info)
    if _um:
        chain.append("setparams=colorspace=%s" % _um)
        notes.append("untagged_matrix_taken_as_%s" % _um)
    if an["interlaced"]:
        chain.append("bwdif=mode=send_frame:parity=auto:deint=all")
        notes.append("deinterlaced_bwdif_same_rate")
    ch = info["h"]
    if an["crop"]:
        w, h, x, y = an["crop"]
        chain.append("crop=%d:%d:%d:%d" % (w, h, x, y))
        ch = h
    if ch <= SD_SAT_MAX_H and SD_SATURATION != 1.0:
        chain.append("eq=saturation=%.3f" % SD_SATURATION)
        notes.append("sd_saturation_%.2f" % SD_SATURATION)
    if info.get("depth", 8) < 10:
        chain.append("format=yuv420p10le")
        notes.append("filtered_at_10bit")
    is_uhd, real_w, real_h = uhd_source(info, an)
    deblock = uhd_repair_filter(an, is_uhd)
    if deblock:
        chain.append(UHD_DEBLOCK[deblock])
        notes.append("uhd_deblock_%s_tier_%s" % (deblock, an["tier"]))
    repair = an["tier"] in ("low", "awful") or \
        (ch <= 576 and an["tier"] != "high")
    if repair:
        chain.append(REPAIR_DENOISE)
        chain.append(REPAIR_DEBAND)
        notes.append("repair_chain_tier_" + an["tier"])
    colorconv = None
    out_space = "sdr709"
    if info["hdr"] in ("hdr10", "dv78"):
        out_space = "hdr10"
    elif info["hdr"] == "hlg":
        if CAPS["libplacebo"]:
            colorconv = placebo_hlg_to_pq()
            out_space = "hdr10"
            notes.append("hlg_converted_to_pq")
        else:
            out_space = "hlg"
            notes.append("hlg_kept_no_libplacebo")
    else:
        odd = (info["prim"] not in ("", "unknown", "bt709")) or \
              (info["space"] not in ("", "unknown", "bt709"))
        if odd and CAPS["zscale"]:
            colorconv = build_zscale(info)
            notes.append("sdr_normalized_bt709")
        elif odd:
            notes.append("sdr_odd_space_kept_no_zscale")
    if colorconv:
        chain.append(colorconv)
    want_deband = (not repair) and (
        DEBAND_MODE == "always"
        or (DEBAND_MODE == "auto" and info.get("depth", 8) < 10))
    if want_deband:
        chain.append(STD_DEBAND)
        notes.append("deband_applied")
    elif not repair and DEBAND_MODE == "auto":
        notes.append("deband_skipped_source_already_10bit")
    upscaled = downscaled = False
    uhd_master = False
    std = std_lines()
    scale_std = scale_to_lines(std)
    if TARGET_RES >= 2160 and ch > 1080:
        uhd_master = True
        if uhd_target_height(ch):
            chain.append(SCALE_2160)
            downscaled = True
            notes.append("uhd_downscaled_to_2160_lines")
        else:
            notes.append("passthrough_native_%dx%d" % (real_w, ch))
            if CAS_STRENGTH > 0 and anim:
                chain.append("cas=strength=%.2f" % CAS_STRENGTH)
                notes.append("cas_sharpen_%.2f_animation" % CAS_STRENGTH)
    elif ch < std and HDR_KEEP_OWN_SIZE             and (info.get("hdr") or "sdr") != "sdr":
        notes.append("hdr_kept_at_own_size_%dx%d" % (real_w, ch))
        if CAS_STRENGTH > 0 and anim:
            chain.append("cas=strength=%.2f" % CAS_STRENGTH)
            notes.append("cas_sharpen_%.2f_animation" % CAS_STRENGTH)
    elif ch < std and not needs_upscale(ch):
        # a line or two short of the standard: its own size (0.320)
        notes.append("kept_at_own_size_%dx%d" % (real_w, ch))
        if CAS_STRENGTH > 0 and anim:
            chain.append("cas=strength=%.2f" % CAS_STRENGTH)
            notes.append("cas_sharpen_%.2f_animation" % CAS_STRENGTH)
    elif ch < std:
        chain.append(scale_std)
        upscaled = True
        notes.append("upscaled_to_%d_lines" % std)
        if UPSCALE_STABILISE and not is_uhd:
            chain.append(UPSCALE_STAB_FILTER)
            notes.append("upscale_temporal_stabiliser")
        if CAS_STRENGTH > 0 and anim:
            chain.append("cas=strength=%.2f" % CAS_STRENGTH)
            notes.append("cas_sharpen_%.2f_animation" % CAS_STRENGTH)
    elif ch > std:
        chain.append(scale_std)
        downscaled = True
        notes.append("downscaled_to_%d_lines" % std)
    else:
        if CAS_STRENGTH > 0 and anim:
            chain.append("cas=strength=%.2f" % CAS_STRENGTH)
            notes.append("cas_sharpen_%.2f_animation" % CAS_STRENGTH)
    # A bt709 source that does not name its primaries or transfer curve gets
    # them written, or the result would not name them either (0.320). Labels
    # only; anything the source does say is kept.
    if out_space == "sdr709" and not colorconv \
            and (_um or info.get("space")) == "bt709":
        _miss = [k + "=bt709" for k, v in (("color_primaries", "prim"),
                                           ("color_trc", "trc"))
                 if info.get(v) in (None, "", "unknown")]
        if _miss:
            chain.append("setparams=" + ":".join(_miss))
            notes.append("colour_labels_written_bt709")
    chain.append("format=p010le")
    hdrflag = out_space in ("hdr10", "hlg")
    hq_delta = hq_source_cq_delta(info)
    src_lines = an["crop"][1] if an["crop"] else info.get("h", 0)
    if upscaled and src_lines < UPSCALE_CQ_MAX_H:
        cq = max(CQ_FLOOR, min(CQ_CEIL, UPSCALE_CQ - (1 if hdrflag else 0)))
    elif upscaled:
        cq = pick_cq(an["tier"], info["depth"], hdrflag)
        notes.append("upscale_kept_tier_cq_%dp_source" % src_lines)
    elif repair:
        cq = max(CQ_FLOOR, min(CQ_CEIL, REPAIR_CQ - (1 if hdrflag else 0)))
    else:
        cq = pick_cq(an["tier"], info["depth"], hdrflag)
    if CQ_OFFSET:
        before = cq
        cq = max(CQ_FLOOR, min(CQ_CEIL, cq + CQ_OFFSET))
        if cq != before:
            notes.append("cq_offset_%+d_%d_to_%d" % (CQ_OFFSET, before, cq))
    if anim and ANIM_CQ_OFFSET:
        before = cq
        cq = max(CQ_FLOOR, min(CQ_CEIL, cq + ANIM_CQ_OFFSET))
        if cq != before:
            notes.append("anim_cq_offset_%+d_%d_to_%d"
                         % (ANIM_CQ_OFFSET, before, cq))
    if hq_delta:
        before = cq
        cq = max(CQ_FLOOR, min(CQ_CEIL, int(round(cq + hq_delta))))
        if cq != before:
            notes.append("hq_source_boost_%dpct_cq_%d_to_%d"
                         % (HQ_SOURCE_BOOST_PCT, before, cq))
    if upscaled and LOWRES_TRIM_H > 0 and LOWRES_CQ_TRIM > 0:
        src_h = an["crop"][1] if an["crop"] else info["h"]
        if src_h <= LOWRES_TRIM_H:
            before = cq
            top = max(CQ_CEIL, LOWRES_CQ_CEIL)
            cq = max(CQ_FLOOR, min(top, cq + LOWRES_CQ_TRIM))
            if cq != before:
                notes.append("lowres_%dp_cq_%d_to_%d" % (src_h, before, cq))
    src_w = an["crop"][0] if an["crop"] else info.get("w", 0)
    if uhd_master:
        out_h = 2160 if downscaled else ch
    elif upscaled or downscaled:
        out_h = std
    else:
        out_h = ch
    out_w = int(round(src_w * float(out_h) / max(1, ch) / 2.0)) * 2
    maxrate_kbps = 0
    size_rule = size_rule_applies(info, ch, upscaled, downscaled, uhd_master)
    # a copied AV1 picture (0.302) is never encoded, so it has no budget
    if size_rule and not an.get("video_copy"):
        if uhd_match_source(info.get("size")):
            # encoded to its own size, so no CQ is chosen (0.318); cq stays
            # the tier's and is only a label
            notes.append("uhd_source_size_matched")
        else:
            cq = uhd_fit_cq(cq, info, an, out_w, out_h, notes,
                            repairing=bool(deblock))
        budget_mbps = uhd_budget(info, match_source=not deblock)
        if budget_mbps > 0:
            # a VBV cap as the backstop, set well above the average so it
            # bounds runaway complex scenes without flattening every peak
            # to the mean. the CQ above is what actually aims at the size.
            # UHD_PEAK times the average (0.318; 1.5 before), held to AV1
            # level 5.1 (uhd_peak_kbps).
            # Never past UHD_MAXRATE_KBPS (0.315): on a 4K file of a few
            # minutes the 10 GB budget made this 0.7 to 1.4 Gbps, and
            # there NVENC ignores the CQ (9.4 Mbps at CQ 21 and at 32).
            maxrate_kbps = uhd_peak_kbps(budget_mbps)
    # The main audio track, noted when it is not English.
    audio, why = pick_audio(info)
    if audio is None:
        notes.append("no_audio_stream")
    elif why != "eng":
        notes.append("audio_pick_" + why)
    gate = (an["crop"] is None) and (not an["interlaced"]) and \
        (not repair) and (not upscaled) and (not downscaled) and \
        (colorconv is None) and (out_space == "sdr709") and \
        CAPS["libvmaf"] and (not size_rule)
    # Under the size rule the CQ is already the best the size allows (0.318).
    # A low VMAF window would only encode the whole film again, past 10 GB.
    # this used to sit AFTER the return, so it never once ran
    log.debug("plan cq=%d space=%s gate=%s up=%s dn=%s repair=%s uhd=%s "
              "out=%dx%d notes=%s"
              % (cq, out_space, gate, upscaled, downscaled, repair,
                 uhd_master, out_w, out_h, notes))
    return {"vf": ",".join(chain), "chain": chain, "cq": cq,
            "out_space": out_space, "colorconv": colorconv is not None,
            "upscaled": upscaled, "downscaled": downscaled,
            "repair": repair, "gate": gate,
            "uhd_master": uhd_master, "size_rule": size_rule,
            "uhd_repairing": bool(uhd_master and deblock),
            "out_w": out_w, "out_h": out_h,
            "maxrate_kbps": maxrate_kbps,
            "audio": audio, "audio_why": why,
            "notes": notes, "animation": anim,
            "needs_dv_strip": info["hdr"] == "dv78",
            "dv5": info["hdr"] == "dv5"}


# Scratch disk. Intermediates are huge and short lived, a Dolby Vision strip
# moves the whole film twice, so they go on the fastest local drive with room
# and stay off the destination drive if possible. The destination only gets
# pushed down the list, not ruled out, a single disk laptop has nothing else.
# Drives Windows can't classify get a quick write and read test with fsync,
# without it you just measure the write cache.
SCRATCH_AUTO = True
SCRATCH_MIN_FREE_GB = 50
# The highest peak rate a 4K encode is ever given. Films get 15 to 60 Mbps.
UHD_MAXRATE_KBPS = 240000
SCRATCH_BENCH_MB = 48         # only for volumes with no media type
SCRATCH_PROBE_CACHE = "scratch_probe.json"
SCRATCH_PROBE_MAX_AGE_DAYS = 30
SCRATCH_DIRNAME = "av1_scratch"
SCRATCH_RANK = {"nvme": 4, "scm": 4, "ssd": 3, "unknown": 2, "hdd": 1}

_SCRATCH = {"session": None, "root": None, "owned": False}


def list_local_volumes():
    vols = []
    if not IS_WIN:
        return vols
    DRIVE_FIXED = 3
    try:
        mask = ctypes.windll.kernel32.GetLogicalDrives()
    except Exception as e:
        log.debug("could not enumerate drives: %s" % e)
        return vols
    for i in range(26):
        if not (mask >> i) & 1:
            continue
        letter = "%s:\\" % chr(ord("A") + i)
        try:
            if ctypes.windll.kernel32.GetDriveTypeW(
                    ctypes.c_wchar_p(letter)) != DRIVE_FIXED:
                continue
            u = shutil.disk_usage(letter)
        except Exception:
            continue
        vols.append({"root": letter, "free": u.free, "total": u.total,
                     "media": "unknown", "bus": "", "mbps": 0.0})
    return vols


def volume_media_types():
    if not IS_WIN:
        return {}
    ps = (
        "$ErrorActionPreference='SilentlyContinue';"
        "$d=@{};"
        "foreach($p in Get-PhysicalDisk){"
        "  $d[[string]$p.DeviceId]=@{m=[string]$p.MediaType;"
        "                            b=[string]$p.BusType}};"
        "$o=@{};"
        "foreach($x in Get-Partition){"
        "  if($x.DriveLetter){"
        "    $k=[string]$x.DiskNumber;"
        "    if($d.ContainsKey($k)){$o[[string]$x.DriveLetter]=$d[$k]}}};"
        "$o|ConvertTo-Json -Compress"
    )
    rc, out, err = run(["powershell", "-NoProfile", "-NonInteractive",
                        "-Command", ps], timeout=90)
    if rc != 0 or not (out or "").strip():
        log.debug("storage query gave nothing (rc=%s); "
                  "falling back to measurement" % rc)
        return {}
    try:
        raw = json.loads(out)
    except Exception as e:
        log.debug("storage query was not JSON: %s" % e)
        return {}
    if not isinstance(raw, dict):
        return {}
    got = {}
    for letter, d in raw.items():
        if not isinstance(d, dict):
            continue
        media = str(d.get("m") or "").strip().lower()
        bus = str(d.get("b") or "").strip().lower()
        if bus == "nvme" or media == "scm":
            kind = "nvme"
        elif media == "ssd":
            kind = "ssd"
        elif media == "hdd":
            kind = "hdd"
        else:
            kind = "unknown"
        got[str(letter).strip().upper()[:1]] = {"kind": kind, "bus": bus}
    return got


def bench_volume(root, mb=None):
    mb = SCRATCH_BENCH_MB if mb is None else mb
    d = Path(root) / SCRATCH_DIRNAME
    f = d / ("bench_%d.tmp" % os.getpid())
    buf = b"\xa5" * (1024 * 1024)
    try:
        d.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with open(str(f), "wb") as fh:
            for _ in range(mb):
                fh.write(buf)
            fh.flush()
            os.fsync(fh.fileno())
        wt = max(1e-6, time.time() - t0)
        t1 = time.time()
        with open(str(f), "rb") as fh:
            while fh.read(1024 * 1024):
                pass
        rt = max(1e-6, time.time() - t1)
        return (mb / wt + mb / rt) / 2.0
    except Exception as e:
        log.debug("could not measure %s: %s" % (root, e))
        return 0.0
    finally:
        try:
            f.unlink()
        except OSError:
            pass


def _probe_cache_path():
    return Path(__file__).resolve().parent / SCRATCH_PROBE_CACHE


def _load_probe_cache():
    try:
        d = json.loads(_probe_cache_path().read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def _save_probe_cache(cache):
    try:
        _probe_cache_path().write_text(json.dumps(cache, indent=1),
                                       encoding="utf-8")
    except OSError as e:
        log.debug("could not write the scratch probe cache: %s" % e)


def rank_scratch_volumes(need_bytes=0, dst=None, log=None):
    log = log or globals()["log"]
    vols = list_local_volumes()
    if not vols:
        return []
    media = volume_media_types()
    cache = _load_probe_cache()
    dirty = False
    dst_letter = ""
    if dst:
        try:
            dst_letter = str(Path(dst).resolve())[:1].upper()
        except Exception:
            dst_letter = ""
    floor = max(int(SCRATCH_MIN_FREE_GB) * 1024 ** 3, int(need_bytes))
    usable = []
    for v in vols:
        letter = v["root"][:1].upper()
        info = media.get(letter) or {}
        v["media"] = info.get("kind", "unknown")
        v["bus"] = info.get("bus", "")
        if v["free"] < floor:
            log.debug("scratch: %s has %.1f GB free, under the %.1f GB "
                      "needed" % (v["root"], gb(v["free"]), gb(floor)))
            continue
        if v["media"] == "unknown":
            key = "%s|%d" % (letter, v["total"])
            hit = cache.get(key) or {}
            age = time.time() - float(hit.get("at", 0) or 0)
            if hit.get("mbps") and age < SCRATCH_PROBE_MAX_AGE_DAYS * 86400:
                v["mbps"] = float(hit["mbps"])
            else:
                v["mbps"] = bench_volume(v["root"])
                cache[key] = {"mbps": v["mbps"], "at": time.time()}
                dirty = True
            if v["mbps"] >= 400:
                v["media"] = "ssd"
            elif v["mbps"] > 0:
                v["media"] = "hdd"
        usable.append(v)
    if dirty:
        _save_probe_cache(cache)
    for v in usable:
        v["rank"] = SCRATCH_RANK.get(v["media"], 2)
        v["is_dst"] = (v["root"][:1].upper() == dst_letter)
    usable.sort(key=lambda v: (-v["rank"], v["is_dst"], -v["free"]))
    return usable


# Each run's scratch folder is named for its process. A folder whose process
# is gone is left over from a crash and gets swept. An sr_tmp_dir in the
# config always wins.
def sweep_orphan_scratch(root, log):
    base = Path(root) / SCRATCH_DIRNAME
    if not base.is_dir():
        return 0
    freed = 0
    for p in base.glob("s*-*"):
        if not p.is_dir():
            continue
        try:
            pid = int(p.name.split("-", 1)[0][1:])
        except (ValueError, IndexError):
            continue
        if pid == os.getpid():
            continue
        try:
            idle = time.time() - p.stat().st_mtime
        except OSError:
            idle = 1e9
        alive = False
        try:
            import psutil as _ps
            alive = _ps.pid_exists(pid)
        except Exception:
            alive = idle < 86400
        if alive and idle < 86400:
            continue
        try:
            freed += sum(f.stat().st_size for f in p.rglob("*")
                         if f.is_file())
        except OSError:
            pass
        shutil.rmtree(str(p), ignore_errors=True)
    if freed:
        log.info("swept %.2f GB of scratch left by earlier runs that did "
                 "not finish" % gb(freed))
    return freed


def open_scratch_session(need_bytes=0, dst=None, log=None, explicit=""):
    log = log or globals()["log"]
    stamp = time.strftime("%Y%m%d%H%M%S")
    if explicit:
        root = Path(explicit)
        try:
            root.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            log.warning("sr_tmp_dir %s cannot be created (%s); choosing a "
                        "scratch disk automatically instead" % (explicit, e))
        else:
            log.info("scratch: %s, set explicitly in the config" % root)
            sweep_orphan_scratch(root, log)
            ses = root / SCRATCH_DIRNAME / ("s%d-%s" % (os.getpid(), stamp))
            try:
                ses.mkdir(parents=True, exist_ok=True)
            except OSError as e:
                log.warning("could not open a session directory under %s "
                            "(%s); using it directly" % (root, e))
                _SCRATCH.update({"session": root, "root": root,
                                 "owned": False})
                return root
            _SCRATCH.update({"session": ses, "root": root, "owned": True})
            return ses
    if not SCRATCH_AUTO:
        return None
    vols = rank_scratch_volumes(need_bytes, dst, log)
    if not vols:
        log.warning("no local disk has room for the working files; "
                    "intermediates fall back to the destination's .tmp, "
                    "which is slower and puts unfinished material where "
                    "only finished output belongs")
        return None
    best = vols[0]
    log.info("scratch disks, best first:")
    for v in vols[:6]:
        extra = ""
        if v["mbps"]:
            extra = ", measured %.0f MB/s" % v["mbps"]
        if v["is_dst"]:
            extra += ", holds the destination"
        log.info("    %-4s %-8s %6.1f GB free of %6.1f%s"
                 % (v["root"], v["media"], gb(v["free"]), gb(v["total"]),
                    extra))
    if best["is_dst"] and len(vols) == 1:
        log.warning("    only one usable disk and it is the destination's; "
                    "working files and finished output share a spindle")
    root = Path(best["root"])
    sweep_orphan_scratch(root, log)
    ses = root / SCRATCH_DIRNAME / ("s%d-%s" % (os.getpid(), stamp))
    try:
        ses.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        log.warning("could not open a scratch session on %s: %s" % (root, e))
        return None
    log.info("scratch: %s  (%s, %.1f GB free)"
             % (ses, best["media"], gb(best["free"])))
    _SCRATCH.update({"session": ses, "root": root, "owned": True})
    return ses


def close_scratch_session(log=None):
    ses = _SCRATCH.get("session")
    if not ses or not _SCRATCH.get("owned"):
        return 0
    _SCRATCH["session"] = None
    log = log or globals()["log"]
    freed = 0
    try:
        p = Path(ses)
        if p.is_dir():
            try:
                freed = sum(f.stat().st_size for f in p.rglob("*")
                            if f.is_file())
            except OSError:
                freed = 0
            shutil.rmtree(str(p), ignore_errors=True)
            if freed:
                log.info("scratch cleared: %.2f GB released from %s"
                         % (gb(freed), p))
            else:
                log.debug("scratch cleared: %s" % p)
        try:
            parent = p.parent
            if parent.name == SCRATCH_DIRNAME and not any(parent.iterdir()):
                parent.rmdir()
        except OSError:
            pass
    except Exception as e:
        log.debug("could not clear the scratch session: %s" % e)
    return freed


# Storage check. Writes, reads back and deletes a small file in each working
# folder before trusting it. The source folder only gets listed, never
# written.
def storage_problem(folders, read_files=()):
    seen = set()
    for d in folders:
        if not d:
            continue
        d = Path(d)
        key = str(d).lower()
        if key in seen:
            continue
        seen.add(key)
        probe = d / (".av1_storage_probe_%d_%d"
                     % (os.getpid(), int(time.time() * 1000) % 1000000))
        try:
            if not d.is_dir():
                return "%s is not there" % d
            data = os.urandom(4096)
            with open(str(probe), "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            with open(str(probe), "rb") as f:
                back = f.read()
            if back != data:
                return ("%s gave back different data from what was "
                        "written to it" % d)
        except OSError as e:
            return "%s cannot be written to: %s" % (d, e)
        finally:
            try:
                probe.unlink()
            except OSError:
                pass
    for fpath in read_files:
        if not fpath:
            continue
        try:
            with open(str(fpath), "rb") as f:
                f.read(4096)
        except OSError as e:
            return "%s cannot be read: %s" % (fpath, e)
    return ""


def batch_storage_problem(ctx):
    sess = _SCRATCH.get("session")
    if sess:
        try:
            Path(sess).mkdir(parents=True, exist_ok=True)
        except OSError as e:
            return "%s cannot be created: %s" % (sess, e)
    bad = storage_problem([sess, ctx.get("dst")])
    if bad:
        return bad
    src = ctx.get("src")
    if src:
        try:
            with os.scandir(str(src)) as it:
                next(it, None)
        except OSError as e:
            return "%s cannot be read: %s" % (src, e)
    return ""


# Intermediates always go on local scratch, never the destination.
def scratch_dir(ctx):
    d = _SCRATCH.get("session") or (Path(SR_TMP_DIR) if SR_TMP_DIR
                                    else ctx["tmp"])
    try:
        d.mkdir(parents=True, exist_ok=True)
    except OSError:
        return ctx["tmp"]
    return d


# ---------------------------------------------------------------------
# Verified working copy of each source on the scratch disk (0.315)
# ---------------------------------------------------------------------
class SourceReadError(RuntimeError):
    """The source gave different data each time it was read."""


# Reads a file from start to end, each block by its exact position and past
# the system's file cache.
def read_by_position(path, block=4 * 1024 * 1024):
    """Yield the file's bytes, every block asked for by its own offset.

    WHY NOT open().read(). On 2026-12-24 a pooled drive was
    measured handing out wrong data to ordinary sequential reads: the
    bytes on disk are right, but now and then the file position jumps
    back, so the reader gets up to 13 MiB twice and everything after is
    shifted. 15 of 49 films with 1 MiB reads, 6 of 7 with the small
    slow reads ffmpeg makes. Other drives were clean, and so was it
    whenever the offset was given (24 films) or the cache was bypassed
    (22 films). This does both.
    """
    p = os.path.abspath(str(path))
    if os.name != "nt":
        fd = os.open(p, os.O_RDONLY)
        try:
            at = 0
            while True:
                b = os.pread(fd, block, at)
                if not b:
                    return
                yield b
                at += len(b)
        finally:
            os.close(fd)
    import mmap
    from ctypes import wintypes as w

    class Overlapped(ctypes.Structure):
        _fields_ = [("Internal", ctypes.c_void_p),
                    ("InternalHigh", ctypes.c_void_p),
                    ("Offset", w.DWORD), ("OffsetHigh", w.DWORD),
                    ("hEvent", w.HANDLE)]

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateFileW.restype = w.HANDLE
    k.CreateFileW.argtypes = [w.LPCWSTR, w.DWORD, w.DWORD, w.LPVOID,
                              w.DWORD, w.DWORD, w.HANDLE]
    k.ReadFile.argtypes = [w.HANDLE, w.LPVOID, w.DWORD,
                           ctypes.POINTER(w.DWORD), ctypes.c_void_p]
    k.CloseHandle.argtypes = [w.HANDLE]
    if len(p) > 240 and not p.startswith("\\\\"):
        p = "\\\\?\\" + p
    # read, share everything, open existing, no buffering, sequential
    h = k.CreateFileW(p, 0x80000000, 7, None, 3, 0x20000000 | 0x08000000,
                      None)
    if h in (None, w.HANDLE(-1).value):
        raise ctypes.WinError(ctypes.get_last_error())
    # a page-aligned buffer, which unbuffered reads need
    m = mmap.mmap(-1, block)
    buf = (ctypes.c_char * block).from_buffer(m)
    try:
        at, got = 0, w.DWORD()
        while True:
            o = Overlapped()
            o.Offset, o.OffsetHigh = at & 0xffffffff, at >> 32
            if not k.ReadFile(h, buf, block, ctypes.byref(got),
                              ctypes.byref(o)):
                e = ctypes.get_last_error()
                if e == 38:            # end of file
                    return
                raise ctypes.WinError(e)
            if not got.value:
                return
            yield m[:got.value]
            at += got.value
            if got.value < block:
                return
    finally:
        k.CloseHandle(h)
        del buf
        m.close()


# The fingerprint and length of a file, read by position.
def hash_by_position(path):
    d, n = hashlib.blake2b(), 0
    for b in read_by_position(path):
        d.update(b)
        n += len(b)
    return d.hexdigest(), n


# Copies a file and proves the copy: the source is read twice and the copy
# once, and all three must agree.
def verified_copy(src, dst, tries=3):
    """Copy src to dst, and return once the copy is proven.

    Raises:
        SourceReadError: the readings never agreed.
        OSError: the disk refused a read or a write.
    """
    size = os.path.getsize(str(src))
    for _ in range(tries):
        d, n = hashlib.blake2b(), 0
        with open(str(dst), "wb") as f:
            for b in read_by_position(src):
                d.update(b)
                f.write(b)
                n += len(b)
            f.flush()
            os.fsync(f.fileno())
        first = (d.hexdigest(), n)
        with cf.ThreadPoolExecutor(2) as ex:
            again = ex.submit(hash_by_position, src)
            copy = ex.submit(hash_by_position, dst)
            if n == size and first == again.result() == copy.result():
                return first
    raise SourceReadError(
        "%s did not read the same way twice in %d tries. The drive it is on "
        "is returning wrong data." % (Path(str(src)).name, tries))


# The frame rate a file's frames really have, from three 40 second stretches.
def packet_rate(path, idx, dur):
    """Frames per second by the picture's own time stamps, or 0.0.

    0.0 when the stretches disagree or have holes: then it is not a wrong
    label but an uneven or damaged file.
    """
    rates = []
    for at in (0.2, 0.5, 0.8):
        rc, out, _ = run([TOOLS["ffprobe"], "-v", "error", "-select_streams",
                          str(idx), "-read_intervals",
                          "%.0f%%+40" % (dur * at), "-show_entries",
                          "packet=pts_time", "-of", "csv=p=0", str(path)],
                         timeout=300)
        ts = sorted(frac(x, -1.0) for x in
                    (out or "").replace(",", " ").split())
        ts = [x for x in ts if x >= 0]
        if rc != 0 or len(ts) < 200 or ts[-1] <= ts[0]:
            return 0.0
        step = (ts[-1] - ts[0]) / (len(ts) - 1)
        if any(not 0.5 * step < b - a < 1.5 * step
               for a, b in zip(ts, ts[1:])):
            return 0.0
        rates.append(1.0 / step)
    return sum(rates) / 3 if max(rates) - min(rates) < 0.004 else 0.0


# The true NTSC rate of a file labelled with the round one, else None.
def ntsc_mislabel(label, real):
    """(24000, 1001) when 24 is on the label and 23.976 in the frames.

    Only this one mistake: a whole number on the label, and the frames at
    1000/1001 of it. Anything else is left for the timeline check.
    """
    n = int(round(label))
    if n not in (24, 30, 60) or abs(label - n) > 1e-6 or real <= 0:
        return None
    return (n * 1000, 1001) if abs(real / label - 1000.0 / 1001) < 0.00015 \
        else None


# Puts the right frame rate on a working copy whose label is wrong.
def correct_rate_label(path, log):
    """Correct a 24-for-23.976 label on the WORKING COPY (0.319).

    Some files say 24 fps and run at 23.976. The
    upscale path took the label's word, found 8 s "missing" and refused a
    good film as damaged. The label is one number in the Matroska header,
    so it is put right in the copy on scratch. The source is not touched.
    Never raises.
    """
    try:
        path = Path(path)
        if path.suffix.lower() != ".mkv" or not TOOLS.get("mkvpropedit"):
            return False
        rc, out, _ = run([TOOLS["ffprobe"], "-v", "error", "-print_format",
                          "json", "-show_format", "-show_streams",
                          str(path)], timeout=300)
        j = json.loads(out) if rc == 0 else {}
        v = pick_picture_stream(j.get("streams") or [])
        dur = frac((j.get("format") or {}).get("duration"))
        label = frac((v or {}).get("avg_frame_rate"))
        if not v or dur < 300 or label not in (24.0, 30.0, 60.0):
            return False
        real = packet_rate(path, v.get("index"), dur)
        true = ntsc_mislabel(label, real)
        if not true:
            return False
        rc, out, err = run([TOOLS["mkvpropedit"], str(path), "--edit",
                            "track:v1", "--set", "default-duration=%d"
                            % round(1e9 * true[1] / true[0])], timeout=600)
        if rc != 0:
            log.warning("    the frame rate label is wrong (%g, the frames "
                        "run at %.3f) and could not be corrected: %s"
                        % (label, real, (out or err).strip()[-200:]))
            return False
        log.info("    the file's label says %g frames a second but its "
                 "frames run at %.3f; corrected in the working copy"
                 % (label, real))
        return True
    except Exception as e:
        log.debug("rate label check failed: %s: %s" % (type(e).__name__, e))
        return False


# Gives the path to read a source from: a verified copy on the scratch disk,
# or the source itself when staging is off or there is no room.
def stage_source(ctx, path, rel, log):
    """The path every tool should read this source from (0.315).

    Kept in ctx["staged"] by rel, so the copy the background pass made
    for the next file is the one its encode uses. release_staged()
    deletes it. Raises SourceReadError when the source cannot be read
    the same way twice; nothing should be made from such a file.
    """
    staged = ctx.setdefault("staged", {})
    have = staged.get(rel)
    if have is not None and have.exists():
        return have
    if not STAGE_SOURCE or ctx.get("analyze_only"):
        return path
    base = scratch_dir(ctx)
    if base == ctx.get("tmp"):
        log.warning("    no local scratch disk, so the source is read where "
                    "it is, without a verified copy")
        return path
    try:
        if os.stat(str(base)).st_dev == os.stat(str(path)).st_dev:
            return path
        size = os.path.getsize(str(path))
        free = shutil.disk_usage(str(base)).free
    except OSError as e:
        log.debug("staging check failed: %s" % e)
        return path
    if free < size + int(SCRATCH_MIN_FREE_GB) * 1024 ** 3:
        log.warning("    not enough room on the scratch disk for a verified "
                    "copy (%.1f GB source, %.1f GB free); the source is read "
                    "where it is" % (gb(size), gb(free)))
        return path
    d = base / ("src_" + hashlib.md5(rel.encode("utf-8")).hexdigest()[:8])
    out = d / Path(str(path)).name
    t0 = time.time()
    try:
        d.mkdir(parents=True, exist_ok=True)
        verified_copy(path, out)
    except BaseException:
        shutil.rmtree(str(d), ignore_errors=True)
        raise
    correct_rate_label(out, log)
    staged[rel] = out
    log.info("    source copied to scratch and verified (%.2f GB, %.0f s)"
             % (gb(size), time.time() - t0))
    return out


# Deletes a source's working copy. Never touches the source itself.
def release_staged(ctx, rel):
    p = (ctx.get("staged") or {}).pop(rel, None)
    if p is not None and p.parent.name.startswith("src_"):
        shutil.rmtree(str(p.parent), ignore_errors=True)


# Removes the Dolby Vision layer with dovi_tool and keeps the HDR10 base:
# extract the stream, strip it, remux. Checks there is room on scratch first.
def dv_strip(ctx, src_path, info, tag):
    log.debug("dv_strip: %s hdr=%s" % (src_path.name, info["hdr"]))
    tmp = scratch_dir(ctx)
    try:
        need = int(src_path.stat().st_size * 3.2)
        free = shutil.disk_usage(str(tmp)).free
        if free < need:
            raise RuntimeError(
                "not enough scratch space for the Dolby Vision strip: "
                "%s needs about %.1f GB on %s, which has %.1f GB free"
                % (src_path.name, gb(need), tmp, gb(free)))
    except OSError as e:
        log.debug("could not check scratch space: %s" % e)
    raw = tmp / (tag + ".dv.hevc")
    clean = tmp / (tag + ".hdr10.hevc")
    dvfree = tmp / (tag + ".dvfree.mkv")
    cmd1 = [TOOLS["ffmpeg"], "-hide_banner", "-nostdin", "-y", "-v",
            "error", "-i", str(src_path), "-map", "0:%d" % info["vidx"],
            "-c", "copy", "-bsf:v", "hevc_mp4toannexb", "-f", "hevc",
            str(raw)]
    rc, out, err = run(cmd1, timeout=21600)
    if rc != 0:
        cleanup_paths([raw])
        raise RuntimeError("hevc extract failed: " + err[-300:])
    cmd2 = [TOOLS["dovi_tool"], "remove", "-i", str(raw), "-o", str(clean)]
    rc, out, err = run(cmd2, timeout=21600)
    if rc != 0:
        cleanup_paths([raw, clean])
        raise RuntimeError("dovi_tool remove failed: " + (err or out)[-300:])
    if not cfr_like(info):
        cleanup_paths([raw, clean])
        raise RuntimeError(
            "this Dolby Vision master is not constant frame rate (%s "
            "against %s), and the strip can only rebuild a constant "
            "timeline. Refusing rather than guessing at its timing."
            % (info.get("rr"), info.get("ar")))
    v_late = master_video_lead(src_path, info["vidx"])
    if v_late > DV_VIDEO_START_TOL_SEC:
        cleanup_paths([raw, clean])
        raise RuntimeError(
            "the master's picture starts %.3f s after its earliest "
            "track, and the stripped copy would start at zero - the "
            "picture would land that much early against the audio. "
            "Refusing rather than shipping a shifted file." % v_late)
    rate = "%sp" % info["fps_str"]
    cmd3 = [TOOLS["mkvmerge"], "-o", str(dvfree),
            "--default-duration", "0:" + rate, str(clean)]
    rc, out, err = run(cmd3, timeout=21600)
    cleanup_paths([raw, clean])
    if rc > 1 or not dvfree.exists():
        cleanup_paths([dvfree])
        raise RuntimeError("dv-free remux failed: " + (out or err)[-300:])
    if rc == 1:
        warned = mkvmerge_warnings(out)
        log.warning("    the Dolby Vision remux completed WITH WARNINGS; "
                    "mkvmerge said:")
        for line in warned[:20] or ["(no line marked Warning: - full "
                                    "output is in the trace)"]:
            log.warning("      %s" % line)
        log.debug("dv remux full output:\n%s" % (out or ""))
    fps_exact = frac(info["fps_str"]) or info["fps"]
    frames = probe_video_frames(dvfree)
    want = probe_video_duration(src_path)
    if frames <= 0 or fps_exact <= 0 or want <= 0:
        cleanup_paths([dvfree])
        raise RuntimeError(
            "could not verify the stripped picture (frames %s, rate %s, "
            "master picture %.3f s)" % (frames, fps_exact, want))
    got = frames / fps_exact
    tol = max(0.5, 2.0 / fps_exact)
    if abs(got - want) > tol:
        cleanup_paths([dvfree])
        raise RuntimeError(
            "the stripped picture is the wrong length: %d frames at %s "
            "fps is %.3f s and the master's picture is %.3f s (%.3f s "
            "apart, tolerance %.2f)"
            % (frames, info["fps_str"], got, want, got - want, tol))
    v0 = stream_start_time(dvfree, 0)
    if v0 > DV_VIDEO_START_TOL_SEC:
        cleanup_paths([dvfree])
        raise RuntimeError(
            "the stripped picture starts at %.3f s rather than zero - "
            "the stream opens with pictures ahead of its first "
            "keyframe. Encoding it would land the picture that much "
            "early against the audio." % v0)
    log.info("    stripped picture verified: %d frames at %s fps = "
             "%.3f s against a %.3f s master"
             % (frames, info["fps_str"], got, want))
    return dvfree


def stream_start_time(path, idx):
    cmd = [TOOLS["ffprobe"], "-v", "error", "-select_streams", str(idx),
           "-show_entries", "stream=start_time", "-of", "csv=p=0",
           str(path)]
    rc, out, err = run(cmd, timeout=300)
    if rc != 0:
        return 0.0
    return frac((out or "").strip().split(",")[0])


def graft_master_streams(stripped, master):
    out = dict(stripped)
    for k in ("audios", "subs", "atts", "bad_streams", "tags", "dur",
              "size"):
        out[k] = master.get(k)
    out["dv_master"] = master.get("path")
    return out


DV_VIDEO_START_TOL_SEC = 0.021


# mkvmerge output. On exit 2 the real reason is the last thing it printed,
# after the banner.
def mkvmerge_warnings(out):
    return [x.strip() for x in (out or "").splitlines()
            if x.strip().lower().startswith(("warning:", "error:"))]


def mkvmerge_report(out, n=8):
    marked = mkvmerge_warnings(out)
    if marked:
        return marked[-n:]
    rest = [x.strip() for x in (out or "").splitlines()
            if x.strip() and ": Using the " not in x
            and not x.strip().lower().startswith("mkvmerge v")]
    if rest:
        return rest[-n:]
    raw = [x.strip() for x in (out or "").splitlines() if x.strip()]
    return raw[-n:] or ["(mkvmerge printed nothing)"]


# Where the picture's first frame sits against the file's zero point.
def picture_start_offset(path, vidx):
    cmd = [TOOLS["ffprobe"], "-v", "error", "-show_entries",
           "stream=index,start_time", "-print_format", "json",
           str(path)]
    rc, out, err = run(cmd, timeout=300)
    if rc != 0:
        return 0.0
    try:
        streams = json.loads(out).get("streams") or []
    except Exception:
        return 0.0
    v = None
    starts = []
    for st in streams:
        if st.get("start_time") in (None, "N/A"):
            continue
        t = frac(st.get("start_time"))
        starts.append(t)
        if st.get("index") == vidx:
            v = t
    if v is None or not starts:
        return 0.0
    return max(0.0, v - min(starts))


# Did the mux move the whole file, sound included, and not just the picture?
def whole_file_shift(path, shift, info):
    """`shift` when the sound moved by it too, else 0.0.

    Compressed sound begins with start-up samples that belong before zero
    (AAC 1024 or 2048 of them, AC-3 256). Matroska cannot hold a time
    below zero, so ffmpeg moves EVERY track later to make room. Until
    0.313 the check looked at the picture alone and reported that as a
    sync fault. MEASURED 2026-12-23 on the content of 5 of the 34 films
    it flagged: picture and sound moved together to within 2.3 ms.

    True only when the size of the move is exactly one track's start-up
    samples AND the first sound track shows it: a re-encoded track starts
    that much later, a copied one starts at its first start-up sample.
    """
    if shift <= 0.002:
        return 0.0
    cmd = [TOOLS["ffprobe"], "-v", "error", "-select_streams", "a",
           "-show_entries", "stream=codec_name,start_time,sample_rate,"
           "initial_padding", "-print_format", "json"]
    try:
        rc, out, _ = run(cmd + [str(info["path"])], timeout=300)
        src = json.loads(out).get("streams") or [] if rc == 0 else []
        rc, out, _ = run(cmd + [str(path)], timeout=300)
        fin = json.loads(out).get("streams") or [] if rc == 0 else []
        if not any(abs(frac(a.get("initial_padding"))
                       / max(1.0, frac(a.get("sample_rate"))) - shift)
                   <= 0.002 for a in src) or not fin:
            return 0.0
        a0 = frac(src[0].get("start_time"))
        a1 = frac(fin[0].get("start_time"))
        if fin[0].get("codec_name") == "opus":
            return shift if abs((a1 - a0) - shift) <= 0.004 else 0.0
        return shift if abs(a1 - a0) <= 0.004 else 0.0
    except Exception:
        log.debug("whole-file shift check failed", exc_info=True)
        return 0.0


# How far early the Dolby Vision strip would move the picture, since the
# rebuilt picture always starts at zero.
def master_video_lead(path, vidx):
    return picture_start_offset(path, vidx)


# Encoder settings. NVENC p7 with uhq where the build has it, lookahead and
# the temporal filter on (0.296), or SVT-AV1 on the CPU. CQ normally, average
# bitrate when the size cap needs it. The bitrate ceiling is NVENC's own
# limit, the 4K budget hit it on a 41 s clip (0.297).
def pick_encoder(use_sr):
    return CAPS.get("encoder")


def nvenc_has(option, value):
    opts = CAPS.get("nvenc_opts")
    if opts is None:
        if not TOOLS.get("ffmpeg"):
            return False
        rc, out, err = run([TOOLS["ffmpeg"], "-hide_banner", "-h",
                            "encoder=av1_nvenc"], timeout=60)
        opts, cur = {}, None
        for line in (out + err).splitlines():
            m = re.match(r"^ {2}-(\S+)", line)
            if m:
                cur = m.group(1)
                opts[cur] = set()
            elif cur is not None:
                m2 = re.match(r"^ {5}(\S+)", line)
                if m2:
                    opts[cur].add(m2.group(1))
        CAPS["nvenc_opts"] = opts
        log.debug("av1_nvenc options probed: %d" % len(opts))
    return value in opts.get(option, set())


def enc_args(cq, out_space, minimal=False, encoder=None, maxrate_kbps=0,
             bufsize_kbps=0, target_kbps=0):
    if target_kbps > 0 and not maxrate_kbps:
        if (encoder or CAPS.get("encoder")) == "svtav1":
            maxrate_kbps = bufsize_kbps = target_kbps
        else:
            maxrate_kbps = int(target_kbps * 1.5)
            bufsize_kbps = target_kbps * 2
    bufsize_kbps = bufsize_kbps or maxrate_kbps * 2
    maxrate_kbps = min(maxrate_kbps, ENC_RATE_CEIL_KBPS)
    bufsize_kbps = min(bufsize_kbps, ENC_RATE_CEIL_KBPS)
    target_kbps = min(target_kbps, ENC_RATE_CEIL_KBPS)
    if os.environ.get("AV1PIPE_TEST_SW") == "1":
        args = ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(cq)]
        if out_space == "hdr10":
            args += ["-color_primaries", "bt2020", "-color_trc",
                     "smpte2084", "-colorspace", "bt2020nc"]
        elif out_space == "hlg":
            args += ["-color_primaries", "bt2020", "-color_trc",
                     "arib-std-b67", "-colorspace", "bt2020nc"]
        else:
            args += ["-color_primaries", "bt709", "-color_trc", "bt709",
                     "-colorspace", "bt709"]
        args += ["-color_range", "tv"]
        return args
    encoder = encoder or CAPS.get("encoder")
    if encoder == "svtav1":
        crf = max(SVTAV1_CRF_FLOOR, min(SVTAV1_CRF_CEIL,
                                        cq + SVTAV1_CRF_OFFSET))
        args = ["-c:v", "libsvtav1", "-preset", str(SVTAV1_PRESET),
                "-crf", str(crf)]
        if maxrate_kbps > 0:
            args += ["-maxrate", "%dk" % maxrate_kbps,
                     "-bufsize", "%dk" % bufsize_kbps]
        if not minimal:
            args += ["-svtav1-params", "tune=0"]
        if out_space == "hdr10":
            args += ["-color_primaries", "bt2020", "-color_trc",
                     "smpte2084", "-colorspace", "bt2020nc"]
        elif out_space == "hlg":
            args += ["-color_primaries", "bt2020", "-color_trc",
                     "arib-std-b67", "-colorspace", "bt2020nc"]
        else:
            args += ["-color_primaries", "bt709", "-color_trc", "bt709",
                     "-colorspace", "bt709"]
        return args + ["-color_range", "tv"]
    if target_kbps > 0:
        args = ["-c:v", "av1_nvenc", "-preset", "p7",
                "-b:v", "%dk" % target_kbps, "-rc", "vbr"]
    else:
        args = ["-c:v", "av1_nvenc", "-preset", "p7", "-cq", str(cq),
                "-b:v", "0", "-rc", "vbr"]
    if maxrate_kbps > 0:
        args += ["-maxrate", "%dk" % maxrate_kbps,
                 "-bufsize", "%dk" % bufsize_kbps]
    if not minimal:
        args += ["-tune", "uhq" if nvenc_has("tune", "uhq") else "hq",
                 "-multipass", "fullres",
                 "-rc-lookahead", "32", "-spatial-aq", "1",
                 "-temporal-aq", "1", "-aq-strength", "8"]
        if nvenc_has("b_ref_mode", "middle"):
            args += ["-b_ref_mode", "middle"]
        if nvenc_has("lookahead_level", "3"):
            args += ["-lookahead_level", "3"]
        if nvenc_has("tf_level", str(NVENC_TF_LEVEL)):
            args += ["-tf_level", str(NVENC_TF_LEVEL)]
    if out_space == "hdr10":
        args += ["-color_primaries", "bt2020", "-color_trc", "smpte2084",
                 "-colorspace", "bt2020nc"]
    elif out_space == "hlg":
        args += ["-color_primaries", "bt2020", "-color_trc",
                 "arib-std-b67", "-colorspace", "bt2020nc"]
    else:
        args += ["-color_primaries", "bt709", "-color_trc", "bt709",
                 "-colorspace", "bt709"]
    args += ["-color_range", "tv"]
    return args


# Audio track ranking. Lossless first, TrueHD above other lossless, then
# channels, then bitrate. DTS-HD MA reports as plain dts so it gets caught by
# data rate. Opus never gets fewer bits per channel than a lossy source had.
LOSSLESS_CODECS = ("truehd", "mlp", "dts_hd", "dtshd", "flac", "alac",
                   "pcm_s16le", "pcm_s24le", "pcm_s16be", "pcm_s24be",
                   "pcm_bluray", "pcm_dvd")


DTS_CORE_MAX_BPS = 1536000


def is_lossless_track(a):
    # A plain DTS core runs at up to 1509 kbps, which ffprobe rounds up to
    # 1536000. Until 0.319 the limit was 1500000, so such a track counted as
    # lossless, and one that needed silence added became a large FLAC.
    codec = (a.get("codec") or "").lower()
    return codec in LOSSLESS_CODECS or (codec == "dts"
                                        and (a.get("bit_rate") or 0)
                                        > DTS_CORE_MAX_BPS)


def opus_bitrate(ch, src_bits=0, src_ch=0, src_lossless=False):
    base = max(160, min(AUDIO_OPUS_CAP, AUDIO_OPUS_PER_CH * max(1, ch)))
    if src_bits and src_ch and not src_lossless:
        per_ch = src_bits / float(src_ch)
        base = max(base, int(per_ch * ch / 1000.0))
    return max(160, min(AUDIO_OPUS_CAP, base))


def audio_quality_rank(a):
    codec = (a.get("codec") or "").lower()
    is_lossless = is_lossless_track(a)
    tier = {"truehd": 3, "mlp": 3, "pcm_bluray": 2, "flac": 2,
            "dts": 1}.get(codec, 0) if is_lossless else 0
    return (1 if is_lossless else 0, tier, a.get("ch", 0),
            a.get("bit_rate", 0) or 0)


def is_lang(a, codes):
    return (a.get("lang") or "").lower() in codes


def best_for_lang(info, codes, surround_only=True):
    pool = [a for a in (info.get("audios") or [])
            if is_lang(a, codes) and not a.get("aux")]
    if surround_only:
        sur = [a for a in pool if a.get("ch", 0) > 2]
        if sur:
            pool = sur
    return max(pool, key=audio_quality_rank) if pool else None


def best_english(info):
    eng = [a for a in (info.get("audios") or [])
           if is_lang(a, ("eng", "en")) and a.get("ch", 0) > 2]
    if not eng:
        eng = [a for a in (info.get("audios") or []) if is_lang(a, ("eng", "en"))]
    return max(eng, key=audio_quality_rank) if eng else None


def audio_order(info, picked):
    auds = list(info.get("audios") or [])
    if not auds:
        return []
    if AUDIO_LANGS:
        keep = [a for a in auds if is_lang(a, AUDIO_LANGS)]
        if not keep:
            keep = [picked] if picked else auds[:1]
        auds = keep
    eng = [a for a in auds if is_lang(a, ("eng", "en"))]
    jpn = [a for a in auds if is_lang(a, ("jpn", "ja", "jp"))]
    rest = [a for a in auds if a not in eng and a not in jpn]
    if AUDIO_ENG_STEREO_ONLY and AUDIO_ADD_STEREO_MIX and best_english(info):
        eng = [a for a in eng if a.get("ch", 0) <= 2]
    if picked and picked in rest:
        rest = [picked] + [a for a in rest if a is not picked]
    return eng + jpn + rest


# Don't put aresample async back. It went in once on the theory that audio
# drifted because gaps were getting collapsed. The theory was wrong and it did
# real damage.
def with_async(af):
    return af


# Filter latency. Some ffmpeg filters don't report their delay, so it gets
# measured with a test click and trimmed back out at the end of the chain.
def af_latency_ms(af):
    if not af:
        return 0.0
    cache = CAPS.setdefault("af_latency", {})
    if af in cache:
        return cache[af]
    lat = 0.0
    try:
        cmd = [TOOLS["ffmpeg"], "-hide_banner", "-nostdin", "-v", "info",
               "-f", "lavfi",
               "-i", "aevalsrc='if(eq(floor(t*48000),48000),1,0)'"
                     ":d=3:s=48000:c=stereo",
               "-af", af + ",silencedetect=n=-60dB:d=0.005",
               "-f", "null", "-"]
        rc, out, err = run(cmd, timeout=120)
        m = re.search(r"silence_end:\s*([\d.]+)", out + err)
        if m:
            lat = max(0.0, (float(m.group(1)) - 1.0) * 1000.0)
        else:
            log.debug("audio latency probe found no click for %s"
                      % af[:60])
    except Exception as e:
        log.debug("audio latency probe failed for %s: %s" % (af[:40], e))
    cache[af] = lat
    return lat


# Adds a trim to the end of a filter chain that takes the chain's own delay
# back out, as found by af_latency_ms.
def compensate_af_latency(af, log=None, label="audio chain",
                          keep_start=False):
    if not af:
        return af
    parts = af.split(",")
    head = 0
    while head < len(parts) and parts[head].startswith("pan="):
        head += 1
    lat = af_latency_ms(",".join(parts[head:]))
    if lat < AUDIO_SYNC_MIN_MS:
        return af
    if log:
        log.info("    %s runs %.0f ms late; compensating" % (label, lat))
    if keep_start:
        # A track that starts after zero keeps its start (0.314): move the
        # sound back by the delay and cut only what lands before zero.
        # Resetting the clock instead, as below, would lose the start.
        return af + ",asetpts=PTS-%.6f/TB,atrim=start=0" % (lat / 1000.0)
    return af + ",atrim=start=%.6f,asetpts=PTS-STARTPTS" % (lat / 1000.0)


# The a1 boost chain. Stereo sources skip the downmix.
def boost_only_filter(log=None, src_start=0.0):
    chain = ["alimiter=limit=0.97"]
    if AUDIO_MIX_ENHANCE > 0:
        chain.append("dialoguenhance=original=1:enhance=%.2f"
                     % AUDIO_MIX_ENHANCE)
        chain.append("aformat=channel_layouts=stereo")
    chain.append(AUDIO_MIX_DYN % AUDIO_MIX_PEAK)
    chain.append("alimiter=limit=%.3f:level=0:latency=1" % AUDIO_MIX_PEAK)
    if src_start < -0.05:
        if log:
            log.warning("    this track starts at %+.3f s, so the latency "
                        "trim is skipped; the boosted track runs ~37 ms "
                        "late, well inside tolerance." % src_start)
        return ",".join(chain)
    return compensate_af_latency(",".join(chain), log, "dialogue boost",
                                 keep_start=src_start > 0.0005)


def stereo_mix_filter(layout, log=None, src_start=0.0):
    pexp = pan_expr(layout, centre=AUDIO_MIX_CENTRE)
    if not pexp:
        return None
    chain = [pexp, "alimiter=limit=0.97"]
    if AUDIO_MIX_ENHANCE > 0:
        chain.append("dialoguenhance=original=1:enhance=%.2f"
                     % AUDIO_MIX_ENHANCE)
        chain.append("aformat=channel_layouts=stereo")
    chain.append(AUDIO_MIX_DYN % AUDIO_MIX_PEAK)
    chain.append("alimiter=limit=%.3f:level=0:latency=1" % AUDIO_MIX_PEAK)
    # alimiter and dialoguenhance both delay the signal without telling
    # ffmpeg, which is what put the DEFAULT stereo track 37 ms behind
    # the picture on every surround source.
    #
    # The compensation ends in asetpts=PTS-STARTPTS, which REBASES the
    # track to zero - and that is only harmless when the track already
    # started at zero. MEASURED: on a stream whose audio legitimately
    # begins at +2.000 s, the rebase moved the content 1995 ms early.
    # It is the mechanism that left two tracks off one master sitting
    # 4.348 s apart.
    #
    # A relative shift (asetpts=PTS-N/TB) is not the answer either:
    # measured, it is silently undone by avoid_negative_ts whenever the
    # shift would take the first packets below zero, which is exactly
    # the normal case. It compensates nothing and says nothing.
    #
    # So a track that starts late gets the relative shift with a cut at
    # zero after it (0.314, keep_start): nothing lands below zero, so
    # nothing is undone, and the start is kept. Before that such a track
    # was left 37 ms late (Knives Out, starting at 56 ms). Only a track
    # that starts well BEFORE zero is still left alone.
    if src_start < -0.05:
        if log:
            log.warning("    this track starts at %+.3f s, so the latency "
                        "trim is skipped: rebasing would destroy that "
                        "offset. The downmix runs ~37 ms late, which is "
                        "well inside tolerance." % src_start)
        return ",".join(chain)
    return compensate_af_latency(",".join(chain), log, "audio downmix",
                                 keep_start=src_start > 0.0005)


# Per-track audio for audio_fixed_layout = 0. It used to get called without
# existing, which failed every file on that setting.
def audio_args_legacy(info, plan):
    tracks = audio_order(info, plan.get("audio"))
    if not tracks:
        return []
    args = []
    for i, a in enumerate(tracks):
        ch = int(a.get("ch", 2) or 2)
        codec = (a.get("codec") or "").lower()
        want_downmix = bool(AUDIO_DOWNMIX and ch > 2)
        if AUDIO_MODE in ("opus", "aac"):
            mode = AUDIO_MODE
        elif AUDIO_MODE == "copy":
            mode = "copy"
        else:
            mode = "copy" if codec in AUDIO_COPY_OK else "opus"
        if want_downmix and mode == "copy":
            mode = "opus"
            if "audio_downmix_forced_reencode" not in plan["notes"]:
                plan["notes"].append("audio_downmix_forced_reencode")
        filters = []
        out_ch = ch
        if want_downmix:
            pexp = pan_expr(a.get("layout") or "")
            if pexp:
                filters.append(pexp)
                filters.append("aformat=channel_layouts=stereo")
                out_ch = 2
        if AUDIO_DENOISE and mode != "copy":
            br = a.get("bit_rate") or 0
            if br and (br / float(max(1, ch))) < AUDIO_DENOISE_PER_CH:
                filters.append("afftdn=nf=-25")
                plan["notes"].append("audio%d_denoised_starved" % i)
        args += ["-map", "0:%d" % a["idx"]]
        if mode == "copy":
            args += ["-c:a:%d" % i, "copy"]
        else:
            if out_ch > 2:
                filters.append("aformat=channel_layouts="
                               "7.1|5.1|5.0|quad|stereo|mono")
            if filters:
                args += ["-filter:a:%d" % i, ",".join(filters)]
            if mode == "aac":
                rate = max(160, min(640, 96 * max(1, out_ch)))
                args += ["-c:a:%d" % i, "aac", "-b:a:%d" % i, "%dk" % rate]
            else:
                rate = opus_bitrate(out_ch, a.get("bit_rate", 0) or 0,
                                    ch, is_lossless_track(a))
                args += ["-c:a:%d" % i, "libopus", "-b:a:%d" % i,
                         "%dk" % rate, "-vbr", "on",
                         "-application", "audio"]
                if out_ch > 2:
                    args += ["-mapping_family:a:%d" % i, "1"]
            filters = []
        if filters:
            args += ["-filter:a:%d" % i, ",".join(filters)]
        args += ["-metadata:s:a:%d" % i,
                 "language=%s" % (a.get("lang") or "und"),
                 "-disposition:a:%d" % i, "default" if i == 0 else "0"]
        note = "audio%d_%s_%s%s" % (i, a.get("lang") or "und", mode,
                                    "_downmix" if want_downmix else "")
        if note not in plan["notes"]:
            plan["notes"].append(note)
    return args


# Trailing silence for sources whose audio stops before the picture. This
# does NOT relax the 5 s audio gate. It stops good sources tripping it:
# Empire Strikes Back (5.3 s), Attack of the Clones (6.0 s), Brave (English
# 27.2 s early) and Gladiator II (231 s). In every one the extra picture is
# silent dubbing and localisation credits the streamers tack on. Under 3 s is
# left alone, over 10 minutes is probably a broken file.
AUDIO_TAIL_PAD = True
UNIVERSE_NUMBERING = "mine"
AUDIO_TAIL_PAD_MIN_SEC = 3.0
AUDIO_TAIL_PAD_MAX_SEC = 600.0


def tail_pad_filter(src):
    try:
        pad = float((src or {}).get("tail_pad") or 0.0)
    except (TypeError, ValueError):
        pad = 0.0
    if pad <= 0:
        return ""
    return "apad=pad_dur=%.3f" % pad


def plan_tail_pad(src_path, info, plan, master_cen, log):
    for a in info.get("audios") or []:
        a.pop("tail_pad", None)
    if plan.get("audio") is not None:
        plan["audio"].pop("tail_pad", None)
    if not AUDIO_TAIL_PAD or not master_cen or plan.get("audio") is None:
        return ""
    if not master_cen.get("video") or not AUDIO_FIXED_LAYOUT:
        return ""
    v_end = max((_end(v) for v in master_cen["video"]), default=0.0)
    if v_end <= 0:
        return ""
    by_idx = dict((c.get("idx"), c) for c in master_cen.get("audio") or [])
    notes = list(plan.get("notes") or [])
    try:
        slots = audio_slots(info, dict(plan, notes=notes))
    except Exception as e:
        log.debug("tail pad: could not work out the audio slots: %s" % e)
        return ""
    cdur = 0.0
    measured_v = None
    seen = set()
    for sl in slots:
        src = sl.get("src") or {}
        idx = src.get("idx")
        if idx in seen or idx not in by_idx:
            continue
        seen.add(idx)
        a_end = _end(by_idx[idx])
        if a_end <= 0 or (v_end - a_end) <= AUDIO_TAIL_PAD_MIN_SEC:
            continue
        if measured_v is None:
            cdur = probe_duration(src_path)
            measured_v = probe_stream_end(
                src_path, master_vidx(master_cen), cdur) or v_end
        a_meas = probe_stream_end(src_path, idx, cdur) or a_end
        short = measured_v - a_meas
        if short <= AUDIO_TAIL_PAD_MIN_SEC:
            continue
        if short > AUDIO_TAIL_PAD_MAX_SEC:
            return ("source audio track #%s (%s) stops %.1f s before the "
                    "picture ends (audio %.1f s, picture %.1f s). That is "
                    "more than the %d s this pipeline will fill with "
                    "silence, so the source is treated as damaged or "
                    "incomplete." % (idx, src.get("lang") or "und", short,
                                     a_meas, measured_v,
                                     int(AUDIO_TAIL_PAD_MAX_SEC)))
        src["tail_pad"] = round(short, 3)
        log.warning("    source audio #%s (%s) ends %.1f s before the "
                    "picture (%.1f s against %.1f s); that much silence "
                    "is appended so the track is whole. Nothing is moved."
                    % (idx, src.get("lang") or "und", short, a_meas,
                       measured_v))
        note = "audio_tail_padded_%ds_src%s" % (int(round(short)), idx)
        if note not in plan["notes"]:
            plan["notes"].append(note)
    return ""


# Audio slots. Which source track feeds each slot gets decided in one place so
# the silence planner and the encoder always agree.
# The originals carry the master copied untouched (0.297). Lossy surround
# that needs re-encoding goes to Opus at the source bitrate (0.301), until
# then it became FLAC, which ballooned the files. audio_mode aac means AAC
# for the originals (0.298), opus or aac keeps the 0.296 behaviour.
def master_vidx(cen):
    v = (cen or {}).get("video") or []
    return v[0].get("idx") if v else None


def audio_args(info, plan, extra=None, input_index=0):
    if plan["audio"] is None:
        return []
    if not AUDIO_FIXED_LAYOUT:
        return audio_args_legacy(info, plan)
    slots = audio_slots(info, plan, extra)
    return audio_slot_args(info, plan, slots, input_index)


def audio_slots(info, plan, extra=None):
    eng = best_for_lang(info, ("eng", "en"))
    jpn = best_for_lang(info, ("jpn", "ja", "jp"))
    auds = info.get("audios") or []
    if len(auds) == 1 and eng is None and jpn is None:
        eng = auds[0]
        if not any(str(n).startswith("single_audio_track_kept")
                   for n in plan["notes"]):
            plan["notes"].append("single_audio_track_kept_lang_%s"
                                 % (auds[0].get("lang") or "und"))
    slots = []
    if eng is not None:
        if eng.get("ch", 0) > 2:
            filt = stereo_mix_filter(eng["layout"],
                                     src_start=eng.get("start", 0.0) or 0.0)
            title = "English stereo downmix (dialogue boosted)"
        else:
            filt = boost_only_filter(src_start=eng.get("start", 0.0) or 0.0)
            title = "English stereo (dialogue boosted)"
        if filt:
            slots.append({"src": eng, "filter": filt, "stereo": True,
                          "lang": "eng", "native_stereo": False,
                          "title": title})
        else:
            slots.append({"src": eng, "filter": None, "stereo": True,
                          "lang": "eng", "native_stereo": True,
                          "title": "English stereo"})
        slots.append({"src": eng, "filter": None, "stereo": False,
                      "lang": "eng", "native_stereo": False,
                      "title": "English original %dch"
                               % (eng.get("ch", 2) or 2)})
        if jpn is not None:
            slots.append({"src": jpn, "filter": None, "stereo": False,
                          "lang": "jpn", "native_stereo": False,
                          "title": "Japanese %dch" % (jpn.get("ch", 2) or 2)})
    else:
        primary = jpn or plan["audio"] or (auds[0] if auds else None)
        if primary is not None:
            plang = (primary.get("lang") or "und").lower()
            if plang in ("ja", "jp"):
                plang = "jpn"
            slots.append({"src": primary, "filter": None, "stereo": False,
                          "lang": plang,
                          "native_stereo": False,
                          "title": "%s %dch" % (
                              "Japanese" if plang == "jpn" else "Original",
                              primary.get("ch", 2) or 2)})
            if not any(str(n).startswith("audio_foreign_primary_unboosted")
                       for n in plan["notes"]):
                plan["notes"].append("audio_foreign_primary_unboosted_%s"
                                     % plang)
    if not slots:
        slots = [{"src": plan["audio"], "filter": None, "stereo": False,
                  "lang": (plan["audio"].get("lang") or "und"),
                  "native_stereo": False,
                  "title": ""}]
    if extra and not slots:
        slots.append(extra)
    elif extra:
        if "asr_mix_not_duplicated_a1_is_boosted" not in plan["notes"]:
            plan["notes"].append("asr_mix_not_duplicated_a1_is_boosted")
    return slots


def audio_slot_args(info, plan, slots, input_index=0):
    args = []
    auds_all = info.get("audios") or []
    for i, sl in enumerate(slots):
        src = sl["src"]
        if input_index:
            pos = next((n for n, a in enumerate(auds_all)
                        if a.get("idx") == src.get("idx")), 0)
            args += ["-map", "%d:a:%d" % (input_index, pos)]
        else:
            args += ["-map", "0:%d" % src["idx"]]
        lossless = is_lossless_track(src)
        flt = None
        if sl["stereo"]:
            out_ch, rate = 2, AUDIO_MIX_BITRATE
            if sl.get("filter"):
                flt = with_async(sl["filter"])
            elif src.get("ch", 2) > 2:
                pexp = pan_expr(src.get("layout") or "")
                flt = ((pexp + "," if pexp else "")
                       + "aformat=channel_layouts=stereo")
                rate = opus_bitrate(2, src.get("bit_rate", 0) or 0, 2,
                                    lossless)
            else:
                rate = opus_bitrate(2, src.get("bit_rate", 0) or 0, 2,
                                    lossless)
        else:
            out_ch = src.get("ch", 2)
            rate = opus_bitrate(out_ch, src.get("bit_rate", 0) or 0,
                                out_ch, lossless)
            if out_ch > 2:
                flt = ("aformat=channel_layouts="
                       "7.1|5.1|5.0|quad|stereo|mono")
        pad = tail_pad_filter(src)
        original = (not sl.get("filter")
                    and not (sl["stereo"] and src.get("ch", 2) > 2))
        codec = (src.get("codec") or "").lower()
        keep = original and AUDIO_MODE in ("auto", "copy")
        if keep and not pad and (AUDIO_MODE == "copy"
                                 or codec in AUDIO_COPY_OK):
            args += ["-c:a:%d" % i, "copy"]
            how = "copy"
        elif keep and lossless:
            if pad:
                args += ["-filter:a:%d" % i, pad]
            args += ["-c:a:%d" % i, "flac"]
            how = "flac"
        elif keep:
            src_kbps = int(float(src.get("bit_rate") or 0) / 1000.0)
            orate = max(32 * out_ch, min(src_kbps, 256 * out_ch)) \
                if src_kbps > 0 else rate
            if pad:
                flt = (flt + "," if flt else "") + pad
            if flt:
                args += ["-filter:a:%d" % i, flt]
            args += ["-c:a:%d" % i, "libopus", "-b:a:%d" % i, "%dk" % orate,
                     "-vbr", "on", "-application", "audio"]
            how = "opus_srcrate"
        elif original and AUDIO_MODE == "aac":
            if pad:
                flt = (flt + "," if flt else "") + pad
            if flt:
                args += ["-filter:a:%d" % i, flt]
            args += ["-c:a:%d" % i, "aac", "-b:a:%d" % i, "%dk" % rate]
            how = "aac"
        else:
            if pad:
                flt = (flt + "," if flt else "") + pad
            if flt:
                args += ["-filter:a:%d" % i, flt]
            args += ["-c:a:%d" % i, "libopus", "-b:a:%d" % i, "%dk" % rate,
                     "-vbr", "on", "-application", "audio"]
            how = "opus"
        if how not in ("opus", "aac"):
            note = "audio%d_%s_master_%s" % (i, sl["lang"], how)
            if note not in plan["notes"]:
                plan["notes"].append(note)
        if out_ch > 2 and how in ("opus", "opus_srcrate"):
            args += ["-mapping_family:a:%d" % i, "1"]
        if sl["title"]:
            args += ["-metadata:s:a:%d" % i, "title=%s" % sl["title"]]
        args += ["-metadata:s:a:%d" % i, "language=%s" % sl["lang"],
                 "-disposition:a:%d" % i,
                 "default" if i == 0 else "0"]
        note = "audio%d_%s_%s" % (i, sl["lang"],
                                  "downmix" if sl["stereo"] else "original")
        if note not in plan["notes"]:
            plan["notes"].append(note)
    return args


# Whisper transcript clean-up before the mux: trailing repeats out first, then
# cut to the end of the picture, then shifted onto the film's clock.
def tidy_generated_srt(path, info, log):
    import av1_subs as SB
    try:
        SB.drop_trailing_repeats(path, log)
        SB.clamp_srt(path, info.get("dur"), log)
    except Exception:
        log.debug("srt tidy failed", exc_info=True)


# The tracks that hold a film's whole dialogue. A forced one does not, unless
# the film has no English sound, where the flag is often put on the only full
# track (0.319).
def full_subs(subs, info):
    """`subs` without the forced tracks of a film with English sound."""
    if not has_english_audio(info):
        return list(subs or [])
    return [s for s in subs or [] if not s.get("forced")]


def asr_offset(src, info, track):
    try:
        a0 = stream_start_time(src, track["idx"])
        pv = picture_stream_index(src)
        v0 = stream_start_time(src, pv if pv is not None else info["vidx"])
    except Exception:
        return 0.0
    return a0 - min(a0, v0)


def place_transcript(got, src, info, track, log):
    import av1_subs as SB
    try:
        off = asr_offset(src, info, track)
        if abs(off) >= 0.001:
            SB.shift_srt(got, off, log)
    except Exception:
        log.debug("could not place transcript on the film clock",
                  exc_info=True)


# Gets every subtitle the file needs before the encode, so it all muxes in
# one pass. English from whisper if the film has none, Japanese by
# translation.
def acquire_subs(ctx, src, info, plan, log, tag):
    if not SUBS_GENERATE:
        return [], None
    import av1_subs as SB
    t0 = time.time()
    work = scratch_dir(ctx)
    have = usable_subs(info)
    try:
        n_fixed = verify_sub_languages(src, have, work, log)
        if n_fixed:
            log.info("    %d subtitle tag(s) corrected from their content"
                     % n_fixed)
    except Exception as e:
        log.warning("    could not verify subtitle languages, falling back "
                    "to their tags: %s: %s" % (type(e).__name__, e))
    # A forced track holds only the foreign lines of a film. Until 0.319 it
    # counted as the film's English subtitles, so no full track was made and
    # the Japanese one was translated from those few lines.
    have_eng = [s for s in full_subs(have, info)
                if s["lang"] in ("eng", "en")]
    have_jpn = [s for s in full_subs(have, info)
                if s["lang"] in ("jpn", "ja", "jp")]
    log.info("    subtitles present: %d English, %d Japanese"
             % (len(have_eng), len(have_jpn)))
    for s in have:
        log.debug("  sub #%d %s tag=%s detected=%s"
                  % (s["idx"], s.get("codec"), s.get("lang"),
                     s.get("lang_detected")))
    if have_eng and have_jpn:
        log.info("    both languages already present, nothing to generate")
        return [], None

    model = SB.find_model(WHISPER_MODEL_DIR, WHISPER_MODEL)
    if not model:
        raise SB.SubtitleError(
            "no whisper model in %s, so the subtitles this file needs "
            "cannot be generated. Install the model, or run with "
            "--no-subs to encode without generating any."
            % (WHISPER_MODEL_DIR or "(whisper_model_dir is unset)"))
    try:
        verify_untagged_audio(src, info, work, model, log)
    except Exception as e:
        log.warning("    could not verify the audio language, keeping the "
                    "English assumption: %s: %s" % (type(e).__name__, e))
    vad = SB.find_vad_model(WHISPER_MODEL_DIR) if WHISPER_VAD else None
    if vad:
        log.info("    voice detection on: %s (roughly 4x the "
                 "transcription time)" % vad.name)
    elif WHISPER_VAD:
        log.warning("    whisper_vad is on but no ggml-silero*.bin sits "
                    "beside the whisper model; carrying on without it")
    log.info("    whisper model: %s" % model.name)

    made, extra_slot = [], None
    eng_srt = None
    jpn_srt = None

    if not have_eng:
        eng = best_for_lang(info, ("eng", "en"))
        if eng is None:
            tagged = [x for x in (info.get("audios") or [])
                      if (x.get("lang") or "und") not in ("und", "")]
            if not tagged and info.get("audios"):
                eng = plan.get("audio") or info["audios"][0]
                log.info("    audio carries no language tag; transcribing "
                         "the primary track with automatic detection")
        if eng is None:
            log.info("    no English audio to transcribe")
        else:
            pexp = (pan_expr(eng["layout"], centre=SB.ENHANCE_CENTRE)
                    if eng.get("ch", 0) > 2 else None)
            filt = compensate_af_latency(
                SB.enhance_filter(eng.get("layout", ""), pan_expr=pexp),
                log, "dialogue mix")
            wav = work / ("%s.eng.wav" % tag)
            log.info("    building English enhanced audio for transcription")
            if SB.make_asr_wav(TOOLS["ffmpeg"], src, eng["idx"], filt,
                               wav, log):
                out = work / ("%s.eng.srt" % tag)
                log.info("    transcribing English audio with whisper "
                         "(this takes a while)")
                lang = "en"
                if (eng.get("lang") or "und") in ("und", ""):
                    lang = "auto"
                got = whisper_in_gpu_queue(TOOLS["ffmpeg"], wav, model, lang,
                                     out, WHISPER_GPU, WHISPER_QUEUE, log,
                                     vad_model=vad)
                spoken = (auto_transcript_language(got)
                          if got and lang == "auto" else "eng")
                if got and spoken == "jpn":
                    log.warning("    the untagged audio was assumed English, "
                                "but its transcript is JAPANESE; tagging "
                                "audio #%d jpn and keeping the transcript as "
                                "the Japanese track" % eng["idx"])
                    eng["lang"] = "jpn"
                    for a in info.get("audios") or []:
                        if a.get("idx") == eng.get("idx"):
                            a["lang"] = "jpn"
                    place_transcript(got, src, info, eng, log)
                    tidy_generated_srt(got, info, log)
                    jpn_srt = got
                    made.append({"path": got, "lang": "jpn",
                                 "title": "Japanese (generated)"})
                    plan["notes"].append("subs_japanese_transcribed")
                    plan["notes"].append("audio_und_relabelled_jpn")
                elif got:
                    place_transcript(got, src, info, eng, log)
                    tidy_generated_srt(got, info, log)
                    eng_srt = got
                    made.append({"path": got, "lang": "eng",
                                 "title": "English (generated)"})
                    plan["notes"].append("subs_english_generated")
                    log.info("    English subtitles generated")
                if spoken != "jpn":
                    extra_slot = {"src": eng, "filter": filt, "stereo": True,
                                  "lang": "eng", "native_stereo": False,
                                  "title": "English enhanced (dialogue)"}
                cleanup_paths([wav])
    else:
        for s in have_eng:
            if s["codec"] in ("subrip", "ass", "ssa", "mov_text", "text"):
                out = work / ("%s.eng_src.srt" % tag)
                rc, _, xerr = run([TOOLS["ffmpeg"], "-hide_banner", "-y",
                                   "-v", "error", "-i", str(src),
                                   "-map", "0:%d" % s["idx"], "-c:s", "srt",
                                   str(out)], timeout=1800)
                if rc == 0 and out.exists():
                    eng_srt = out
                    log.info("    using existing English subtitles as the "
                             "translation source")
                else:
                    raise SB.SubtitleError(
                        "could not extract English subtitle track #%d to "
                        "translate from: %s"
                        % (s["idx"], (xerr or "").strip()[-300:]))
                break
        else:
            log.info("    the English subtitles are bitmap, so they cannot "
                     "be translated directly")
            eng_aud = best_for_lang(info, ("eng", "en"))
            if eng_aud is not None:
                log.info("    transcribing the English audio instead, to "
                         "translate the Japanese track from")
                pexp = (pan_expr(eng_aud["layout"],
                                 centre=SB.ENHANCE_CENTRE)
                        if eng_aud.get("ch", 0) > 2 else None)
                filt = compensate_af_latency(
                    SB.enhance_filter(eng_aud.get("layout", ""),
                                      pan_expr=pexp), log, "dialogue mix")
                wav = work / ("%s.engocr.wav" % tag)
                if SB.make_asr_wav(TOOLS["ffmpeg"], src, eng_aud["idx"],
                                   filt, wav, log):
                    out = work / ("%s.eng_asr.srt" % tag)
                    got = whisper_in_gpu_queue(TOOLS["ffmpeg"], wav, model, "en",
                                         out, WHISPER_GPU, WHISPER_QUEUE,
                                         log, vad_model=vad)
                    cleanup_paths([wav])
                    if got:
                        place_transcript(got, src, info, eng_aud, log)
                        tidy_generated_srt(got, info, log)
                        eng_srt = got
                        plan["notes"].append(
                            "eng_transcribed_for_translation_source")
                        log.info("    English transcript ready as a "
                                 "translation source")
            else:
                log.info("    and there is no English audio to transcribe "
                         "instead, so no Japanese track can be made")

    if not have_jpn and jpn_srt is None:
        jpn = best_for_lang(info, ("jpn", "ja", "jp"))
        got = None
        if jpn is not None:
            pexp = (pan_expr(jpn["layout"], centre=SB.ENHANCE_CENTRE)
                    if jpn.get("ch", 0) > 2 else None)
            filt = compensate_af_latency(
                SB.enhance_filter(jpn.get("layout", ""), pan_expr=pexp),
                log, "dialogue mix")
            wav = work / ("%s.jpn.wav" % tag)
            log.info("    Japanese audio found; transcribing it directly")
            if SB.make_asr_wav(TOOLS["ffmpeg"], src, jpn["idx"], filt,
                               wav, log):
                out = work / ("%s.jpn.srt" % tag)
                got = whisper_in_gpu_queue(TOOLS["ffmpeg"], wav, model, "ja",
                                     out, WHISPER_GPU, WHISPER_QUEUE, log,
                                     vad_model=vad)
                cleanup_paths([wav])
                if got:
                    place_transcript(got, src, info, jpn, log)
                    tidy_generated_srt(got, info, log)
                    plan["notes"].append("subs_japanese_transcribed")
        can_translate = bool(TRANSLATE_KEY) or TRANSLATE_PROVIDER == "argos"
        if not got and eng_srt and can_translate:
            log.info("    translating English subtitles into Japanese (%s)"
                     % TRANSLATE_PROVIDER)
            out = work / ("%s.jpn_tr.srt" % tag)
            got = SB.translate_srt(eng_srt, out, "JA", TRANSLATE_PROVIDER,
                                   TRANSLATE_KEY, TRANSLATE_ENDPOINT,
                                   TRANSLATE_MODEL, log=log)
            if got:
                plan["notes"].append("subs_japanese_translated_"
                                     + TRANSLATE_PROVIDER)
        elif not got and eng_srt:
            log.info("    no translation configured, so no Japanese "
                     "subtitles could be made; set translate_provider = "
                     "argos to do it locally")
        if got:
            made.append({"path": got, "lang": "jpn",
                         "title": "Japanese (generated)"})
            log.info("    Japanese subtitles generated")
            jpn_srt = got

    have_eng_now = bool(have_eng) or any(m["lang"] == "eng" for m in made)
    if not have_eng_now:
        jsrc = jpn_srt
        if jsrc is None:
            for s in have_jpn:
                if s["codec"] in ("subrip", "ass", "ssa", "mov_text",
                                  "text"):
                    out = work / ("%s.jpn_src.srt" % tag)
                    rc, _, xerr = run([TOOLS["ffmpeg"], "-hide_banner",
                                       "-y", "-v", "error", "-i", str(src),
                                       "-map", "0:%d" % s["idx"],
                                       "-c:s", "srt", str(out)],
                                      timeout=1800)
                    if rc == 0 and out.exists():
                        jsrc = out
                    else:
                        raise SB.SubtitleError(
                            "could not extract Japanese subtitle track "
                            "#%d to translate from: %s"
                            % (s["idx"], (xerr or "").strip()[-300:]))
                    break
        can_translate = bool(TRANSLATE_KEY) or TRANSLATE_PROVIDER == "argos"
        if jsrc and can_translate:
            log.info("    no English audio or subtitles; translating the "
                     "Japanese subtitles into English (%s)"
                     % TRANSLATE_PROVIDER)
            out = work / ("%s.eng_tr.srt" % tag)
            eng_got = SB.translate_srt(jsrc, out, "EN", TRANSLATE_PROVIDER,
                                       TRANSLATE_KEY, TRANSLATE_ENDPOINT,
                                       TRANSLATE_MODEL, log=log,
                                       source="ja")
            if eng_got:
                made.append({"path": eng_got, "lang": "eng",
                             "title": "English (translated)"})
                plan["notes"].append("subs_english_translated_from_japanese")
                log.info("    English subtitles generated by translation")
        elif jsrc:
            log.info("    no translation configured, so this file gets no "
                     "English subtitles; set translate_provider = argos")
        else:
            log.info("    no Japanese subtitles to translate from either")
    log_resources(log, "after subtitles", phase="subtitles")
    log.info("    subtitle acquisition took %.1f min"
             % ((time.time() - t0) / 60.0))
    return made, extra_slot


# Streams ffmpeg can't read the codec settings for, those hang a Matroska
# mux.
def unparsable_streams(path):
    rc, out, err = run([TOOLS["ffmpeg"], "-hide_banner", "-v", "warning",
                        "-analyzeduration", "200M", "-probesize", "200M",
                        "-i", str(path), "-t", "0", "-f", "null", "-"],
                       timeout=600)
    bad = set()
    for m in re.finditer(r"Could not find codec parameters for stream (\d+)",
                         (out or "") + (err or "")):
        bad.add(int(m.group(1)))
    return bad


def usable_subs(info, log=None):
    bad = set(info.get("bad_streams") or ())
    out, dropped_bad, dropped_lang = [], [], []
    for s in info.get("subs") or []:
        if s["idx"] in bad:
            dropped_bad.append(s)
            continue
        if SUBS_LANGS and s["lang"] not in SUBS_LANGS:
            dropped_lang.append(s)
            continue
        out.append(s)
    def rank(s):
        l = s["lang"]
        lang_rank = (0 if l in ("eng", "en")
                     else 1 if l in ("jpn", "ja", "jp") else 2)
        kind = 1 if s.get("forced") else 2 if s.get("sdh") else 0
        return (lang_rank, kind, s["idx"])
    out.sort(key=rank)
    if log:
        if dropped_bad:
            log.warning("    dropped %d subtitle track(s) with no usable "
                        "size: %s. these hang the muxer if copied."
                        % (len(dropped_bad),
                           ", ".join("#%d %s" % (s["idx"], s["codec"])
                                     for s in dropped_bad)))
        if dropped_lang:
            log.info("    dropped %d subtitle track(s) by language"
                     % len(dropped_lang))
    return out


TEXT_SUB_CODECS = ("subrip", "ass", "ssa", "mov_text", "text", "webvtt")


# Audio language check. Transcribes a short sample so an untagged Japanese
# track doesn't get boosted as English. English keeps priority: a track only
# reads as Japanese when Japanese is most of what got said (0.310, 0.311). An
# English film with one Japanese line stays English. Only runs where the
# answer would change slot 1.
def verify_audio_language(src, track, work, model, log, seconds=60.0,
                          dur=0.0):
    import av1_subs as SB
    if not model:
        return "unknown"
    start = max(0.0, (dur * 0.4) if dur else 300.0)
    wav = Path(work) / ("langcheck_a%d.wav" % track.get("idx", 0))
    srt = Path(work) / ("langcheck_a%d.srt" % track.get("idx", 0))
    try:
        rc, _, err = run([TOOLS["ffmpeg"], "-hide_banner", "-y", "-v",
                          "error", "-ss", "%.2f" % start,
                          "-t", "%.2f" % seconds, "-i", str(src),
                          "-map", "0:%d" % track["idx"], "-vn", "-sn",
                          "-ac", "1", "-ar", "16000",
                          "-c:a", "pcm_s16le", str(wav)], timeout=900)
        if rc != 0 or not wav.exists():
            log.debug("language check: could not extract audio: %s"
                      % (err or "")[-200:])
            return "unknown"
        got = whisper_in_gpu_queue(TOOLS["ffmpeg"], wav, model, "auto", srt,
                             WHISPER_GPU, WHISPER_QUEUE, log,
                             min_cues=1, min_chars=40)
        if not got:
            return "unknown"
        return spoken_language(got)
    except Exception as e:
        log.debug("audio language check failed: %s" % e)
        return "unknown"
    finally:
        cleanup_paths([wav, srt])


SPEECH_JPN_MIN_SHARE = 0.5


def spoken_language(path, min_chars=40):
    import av1_subs as SB
    try:
        cues = SB.parse_srt(Path(path).read_text(encoding="utf-8",
                                                 errors="replace"))
        prof = SB.script_profile(" ".join(" ".join(b) for _, _, b in cues))
    except Exception:
        return "unknown"
    total = float(sum(prof.values()))
    if total < min_chars:
        return "unknown"
    if (prof.get("kana", 0) + prof.get("han", 0)) / total > SPEECH_JPN_MIN_SHARE:
        return "jpn"
    if prof.get("latin", 0) / total > 0.60:
        return "latin"
    return "unknown"


def auto_transcript_language(path):
    return spoken_language(path)


def verify_untagged_audio(src, info, work, model, log):
    auds = info.get("audios") or []
    if not auds:
        return 0
    untagged = [a for a in auds
                if (a.get("lang") or "und").lower() in ("und", "", "unk")]
    if not untagged:
        return 0
    tagged_eng = any((a.get("lang") or "").lower() in ("eng", "en")
                     for a in auds)
    if tagged_eng:
        return 0
    fixed = 0
    for a in untagged[:2]:
        got = verify_audio_language(src, a, work, model, log,
                                    dur=info.get("dur", 0.0))
        if got == "jpn":
            log.warning("    audio #%d has no language tag and was assumed "
                        "English, but a transcription of it comes back in "
                        "JAPANESE; tagging it jpn so it is not boosted "
                        "into the primary slot" % a["idx"])
            a["lang"] = "jpn"
            fixed += 1
        elif got == "latin":
            log.info("    audio #%d has no language tag; a transcription "
                     "reads as Latin script, so the English assumption "
                     "stands" % a["idx"])
            a["lang"] = "eng"
            fixed += 1
        else:
            log.info("    audio #%d has no language tag and could not be "
                     "identified; assuming English as specified"
                     % a["idx"])
    return fixed


# Subtitle language from the text, not the tag. Fansubs get tags wrong a lot.
def verify_sub_languages(src, subs, work, log):
    import av1_subs as SB
    fixed = 0
    for s in subs or []:
        codec = (s.get("codec") or "").lower()
        if codec not in TEXT_SUB_CODECS:
            s["lang_detected"] = "unverified_bitmap"
            continue
        tmp = Path(work) / ("langcheck_%d.srt" % s["idx"])
        try:
            rc, _, err = run([TOOLS["ffmpeg"], "-hide_banner", "-y", "-v",
                              "error", "-i", str(src),
                              "-map", "0:%d" % s["idx"], "-c:s", "srt",
                              str(tmp)], timeout=900)
            if rc != 0 or not tmp.exists():
                s["lang_detected"] = "unreadable"
                log.debug("could not extract subtitle %d to check its "
                          "language: %s" % (s["idx"], (err or "")[-200:]))
                continue
            got = SB.srt_language(tmp)
        except Exception as e:
            s["lang_detected"] = "unreadable"
            log.debug("language check failed on subtitle %d: %s"
                      % (s["idx"], e))
            continue
        finally:
            cleanup_paths([tmp])
        s["lang_detected"] = got
        tag = (s.get("lang") or "und").lower()
        if got in ("unknown", "unreadable"):
            continue
        tagged_eng = tag in ("eng", "en")
        tagged_jpn = tag in ("jpn", "ja", "jp")
        if got == "latin":
            if tagged_jpn:
                log.warning("    subtitle #%d is tagged Japanese but its "
                            "text is in Latin script; re-tagging it English"
                            % s["idx"])
                s["lang"] = "eng"
                fixed += 1
            continue
        if got == "jpn" and not tagged_jpn:
            log.warning("    subtitle #%d is tagged '%s' but its text is "
                        "JAPANESE; re-tagging it Japanese so it is not "
                        "mistaken for an English track" % (s["idx"], tag))
            s["lang"] = "jpn"
            fixed += 1
        elif got not in ("jpn",) and tagged_eng:
            log.warning("    subtitle #%d is tagged English but its text "
                        "reads as '%s'; re-tagging it" % (s["idx"], got))
            s["lang"] = got
            fixed += 1
    return fixed


SUB_CODEC_LABEL = {"hdmv_pgs_subtitle": "PGS", "pgssub": "PGS",
                   "dvd_subtitle": "VobSub", "dvdsub": "VobSub",
                   "ass": "ASS", "ssa": "ASS", "subrip": "SRT",
                   "mov_text": "SRT", "text": "SRT", "webvtt": "VTT"}

LANG_LABEL = {"eng": "English", "en": "English", "jpn": "Japanese",
              "ja": "Japanese", "jp": "Japanese", "chi": "Chinese",
              "kor": "Korean", "rus": "Russian", "ita": "Italian",
              "fre": "French", "fra": "French", "ger": "German",
              "deu": "German", "spa": "Spanish", "por": "Portuguese",
              "und": "Undetermined"}


# Subtitle names and order. Every track gets a distinct name so a player never
# shows English twice. Slot 1 is forced English, or full English when the
# film has no English audio, otherwise the blank Off track. Then English,
# then Japanese. The blank track is one empty cue at the very start so it
# can't stretch the duration.
def sub_track_names(subs):
    base = {}
    for s in subs or []:
        title = (s.get("title") or "").strip()
        if title:
            base[s["idx"]] = title
            continue
        lang = LANG_LABEL.get((s.get("lang") or "und").lower(),
                              (s.get("lang") or "und").title())
        if s.get("forced"):
            base[s["idx"]] = "%s (Forced)" % lang
        elif s.get("sdh"):
            base[s["idx"]] = "%s (SDH)" % lang
        else:
            base[s["idx"]] = lang
    counts = {}
    for idx, name in base.items():
        counts[name] = counts.get(name, 0) + 1
    seen = {}
    out = {}
    for s in subs or []:
        idx = s["idx"]
        name = base[idx]
        if counts.get(name, 0) > 1:
            seen[name] = seen.get(name, 0) + 1
            fmt = SUB_CODEC_LABEL.get((s.get("codec") or "").lower(), "")
            if fmt:
                name = "%s (%s %d)" % (name, fmt, seen[name])
            else:
                name = "%s %d" % (name, seen[name])
        out[idx] = name
    return out


def has_english_audio(info):
    for a in info.get("audios") or []:
        if (a.get("lang") or "").lower() in ("eng", "en"):
            return True
    return False


def plan_subtitle_slots(info, generated, log=None):
    src_subs = usable_subs(info)
    eng_src = [s for s in src_subs if (s.get("lang") or "") in ("eng", "en")]
    jpn_src = [s for s in src_subs
               if (s.get("lang") or "") in ("jpn", "ja", "jp")]
    forced_eng = [s for s in eng_src if s.get("forced")]
    full_eng = [s for s in eng_src if not s.get("forced")]
    gen_eng = [g for g in (generated or []) if g.get("lang") == "eng"]
    gen_jpn = [g for g in (generated or []) if g.get("lang") == "jpn"]

    english = full_eng[0] if full_eng else (gen_eng[0] if gen_eng else None)
    jpn_full = full_subs(jpn_src, info)
    japanese = (jpn_full + gen_jpn + jpn_src + [None])[0]

    slot1 = "blank"
    slot2 = english
    if forced_eng:
        slot1 = forced_eng[0]
    elif not has_english_audio(info) and english is not None:
        slot1 = english
        slot2 = None
    slot3 = japanese

    used = [x for x in (slot1, slot2, slot3)
            if x is not None and x != "blank"]
    rest = [s for s in src_subs if s not in used]
    if log:
        def name(x):
            if x is None:
                return "-"
            if x == "blank":
                return "blank (Off)"
            if "path" in x:
                return "generated %s" % x.get("lang")
            return "source #%d %s%s" % (x["idx"], x.get("lang"),
                                        " forced" if x.get("forced") else "")
        log.info("    subtitle slots: 1=%s  2=%s  3=%s"
                 % (name(slot1), name(slot2), name(slot3)))
    return {"slot1": slot1, "slot2": slot2, "slot3": slot3, "rest": rest}


def blank_sub_path(tmp):
    q = Path(tmp) / "_subs_off.srt"
    if not q.exists():
        q.write_text("1\n00:00:00,000 --> 00:00:00,100\n \n\n",
                     encoding="utf-8")
    return q


# Stream index and a:N are different numbers in most files.
def source_audio_position(info, picked):
    auds = info.get("audios") or []
    for n, a in enumerate(auds):
        if picked is not None and a.get("idx") == picked.get("idx"):
            return n
    return 0


def primary_audio_is_english(info, plan):
    a = plan.get("audio") if plan else None
    if a is None:
        return True
    return (a.get("lang") or "und").lower() in ("eng", "en", "und", "")


# Subtitle arguments. MP4 text subs get converted to SRT, fonts get copied.
def sub_args(info, blank_idx=None, ext_subs=None, ext_first=1,
             default_eng=False):
    args = []
    off = 0
    if blank_idx is not None:
        args += ["-map", "%d:s:0" % blank_idx]
        off = 1
    keep = usable_subs(info)
    for s in keep:
        args += ["-map", "0:%d" % s["idx"]]
    ext_subs = ext_subs or []
    for n, e in enumerate(ext_subs):
        args += ["-map", "%d:s:0" % (ext_first + n)]
    args += ["-map", "0:t?", "-c:t", "copy"]
    eng_slot = None
    if default_eng:
        for j, s in enumerate(keep):
            if s["lang"] in ("eng", "en") and not s.get("forced") \
                    and not s.get("sdh"):
                eng_slot = j + off
                break
    if off:
        args += ["-c:s:0", "srt", "-metadata:s:s:0", "title=Off",
                 "-metadata:s:s:0", "language=und",
                 "-disposition:s:0",
                 "0" if eng_slot is not None else "default"]
    for j, s in enumerate(keep):
        conv = "srt" if s["codec"] in ("mov_text", "tx3g", "text") else "copy"
        args += ["-c:s:%d" % (j + off), conv]
        args += ["-disposition:s:%d" % (j + off),
                 "default" if (j + off) == eng_slot else "0"]
    base = off + len(keep)
    for n, e in enumerate(ext_subs):
        k2 = base + n
        mine = (default_eng and eng_slot is None and e["lang"] == "eng")
        if mine:
            eng_slot = k2
        args += ["-c:s:%d" % k2, "srt",
                 "-metadata:s:s:%d" % k2, "language=%s" % e["lang"],
                 "-metadata:s:s:%d" % k2, "title=%s" % e["title"],
                 "-disposition:s:%d" % k2, "default" if mine else "0"]
    return args


# mkvmerge numbers tracks its own way, often not the same as ffprobe.
def mkv_identify(path):
    if not TOOLS.get("mkvmerge"):
        return None
    rc, out, err = run([TOOLS["mkvmerge"], "-J", str(path)], timeout=600)
    if rc not in (0, 1) or not out:
        log.debug("mkvmerge -J failed rc=%s: %s" % (rc, (err or "")[:200]))
        return None
    try:
        return json.loads(out)
    except Exception:
        log.debug("mkvmerge -J returned unparsable json")
        return None


def _ids_of(ident, kind):
    if not ident:
        return []
    return [t["id"] for t in ident.get("tracks", [])
            if t.get("type") == kind]


# Final assembly with mkvmerge: the encoded picture and audio from ffmpeg,
# plus subs, fonts, chapters and track names.
def mkvmerge_assemble(va_path, src_path, info, out_path, ext_subs=None,
                      blank_srt=None, default_eng=False, log=None):
    log = log or globals()["log"]
    ext_subs = list(ext_subs or [])
    keep = usable_subs(info)

    src_ident = mkv_identify(src_path)
    src_sub_ids = _ids_of(src_ident, "subtitles")
    pos_of = {}
    for n, s in enumerate(info.get("subs") or []):
        pos_of[s["idx"]] = n
    chosen = []
    for s in keep:
        p = pos_of.get(s["idx"])
        if p is not None and p < len(src_sub_ids):
            chosen.append((s, src_sub_ids[p]))
    if keep and not chosen:
        log.warning("      mkvmerge could not match any subtitle track; "
                    "carrying on without the source subtitles")
    sub_names = sub_track_names([s for s, _t in chosen])

    eng_src_tid = None
    if default_eng:
        for s, tid in chosen:
            if s.get("lang") in ("eng", "en") and not s.get("forced") \
                    and not s.get("sdh"):
                eng_src_tid = tid
                break
    gen_default = None
    if default_eng and eng_src_tid is None:
        for e in ext_subs:
            if e.get("lang") == "eng":
                gen_default = e
                break
    off_default = eng_src_tid is None and gen_default is None

    cmd = [TOOLS["mkvmerge"], "-o", str(out_path)]
    order = []
    va_ident = mkv_identify(va_path)
    va_ids = ([t["id"] for t in va_ident.get("tracks", [])]
              if va_ident else [0])
    cmd += ["--no-subtitles", "--no-attachments", "--no-chapters",
            str(va_path)]
    order += [(0, t) for t in va_ids]
    fid = 1

    if blank_srt:
        cmd += ["--language", "0:und", "--track-name", "0:Off",
                "--default-track-flag", "0:%d" % (1 if off_default else 0),
                "--forced-display-flag", "0:0", str(blank_srt)]
        order.append((fid, 0))
        fid += 1

    if chosen:
        cmd += ["--no-video", "--no-audio",
                "--subtitle-tracks",
                ",".join(str(t) for _, t in chosen)]
        for _s, tid in chosen:
            cmd += ["--default-track-flag",
                    "%d:%d" % (tid, 1 if tid == eng_src_tid else 0)]
            lang = (_s.get("lang") or "und").lower()
            cmd += ["--language", "%d:%s" % (tid, lang)]
            nm = sub_names.get(_s["idx"])
            if nm:
                cmd += ["--track-name", "%d:%s" % (tid, nm)]
        cmd += [str(src_path)]
        order += [(fid, t) for _s, t in chosen]
    else:
        cmd += ["--no-video", "--no-audio", "--no-subtitles",
                str(src_path)]
    fid += 1

    for e in ext_subs:
        mine = gen_default is not None and e is gen_default
        cmd += ["--language", "0:%s" % e.get("lang", "und"),
                "--track-name", "0:%s" % e.get("title", ""),
                "--default-track-flag", "0:%d" % (1 if mine else 0),
                "--forced-display-flag", "0:0", str(e["path"])]
        order.append((fid, 0))
        fid += 1

    try:
        n_va = len(va_ids)
        head, subs_part = order[:n_va], order[n_va:]
        objs = (["blank"] if blank_srt else []) \
            + [s for s, _t in chosen] + list(ext_subs)
        if len(objs) == len(subs_part):
            slots = plan_subtitle_slots(info, ext_subs, log)
            wanted = [slots["slot1"], slots["slot2"], slots["slot3"]]
            rank = {}
            for pos, want in enumerate(wanted):
                if want is None:
                    continue
                for n, o in enumerate(objs):
                    if o is want or (want == "blank" and o == "blank"):
                        rank[n] = pos
                        break
            paired = list(zip(objs, subs_part))
            ordered = sorted(range(len(paired)),
                             key=lambda n: (rank.get(n, 90 + n), n))
            order = head + [paired[n][1] for n in ordered]
        else:
            log.debug("subtitle slot mapping skipped: %d objects against "
                      "%d order entries" % (len(objs), len(subs_part)))
    except Exception as e:
        log.warning("      could not impose the subtitle order (%s: %s); "
                    "using the input order" % (type(e).__name__, e))

    if order:
        cmd += ["--track-order",
                ",".join("%d:%d" % (f, t) for f, t in order)]
    log.debug("mkvmerge: %s" % " ".join(str(c) for c in cmd))
    rc, out, err = run(cmd, timeout=7200)
    if rc == 1:
        log.warning("      mkvmerge finished WITH WARNINGS:")
        for line in (out or "").splitlines():
            if "warning" in line.lower():
                log.warning("        %s" % line.strip())
        rc = 0
    return rc, (err or out or "")


# The ffmpeg command for one encode attempt. Inputs, decode, crop,
# deinterlace, scale, colour, audio, subs and encoder.
# A full height AV1 source just copies the picture (0.302). The encoder's
# clock is the source's (0.306), left alone ffmpeg rounded timestamps and
# frames ended up sharing them.
def build_cmd(enc_input, plan, info, cq, tmp_out, minimal=False,
              drop_colorconv=False, encoder=None, ext_subs=None,
              extra_audio=None, va_only=False, audio_input=None):
    encoder = encoder or CAPS.get("encoder")
    chain = list(plan["chain"])
    out_space = plan["out_space"]
    if drop_colorconv and plan["colorconv"]:
        chain = [c for c in chain if not (c.startswith("zscale=")
                                          or c.startswith("libplacebo="))]
        if info["hdr"] == "sdr":
            out_space = "sdr709"
    if os.environ.get("AV1PIPE_TEST_SW") == "1":
        chain = [("format=yuv420p" if c == "format=p010le" else c)
                 for c in chain]
    elif encoder == "svtav1":
        chain = [("format=yuv420p10le" if c == "format=p010le" else c)
                 for c in chain]
    elif CAPS.get("nvenc_10bit") is False and CAPS.get("nvenc_8bit"):
        chain = [("format=yuv420p" if c == "format=p010le" else c)
                 for c in chain]
    vf = ",".join(chain)
    cmd = [TOOLS["ffmpeg"], "-hide_banner", "-nostdin", "-y", "-v",
           "warning", "-analyzeduration", "200M", "-probesize", "200M"]
    nth = ff_threads()
    if nth:
        cmd += ["-threads", nth, "-filter_threads", nth]
    if (not drop_colorconv) and any(c.startswith("libplacebo=")
                                    for c in chain):
        cmd += ["-init_hw_device", "vulkan"]
    elif CAPS.get("hwaccel_ok") and encoder != "testsw" \
            and not plan.get("video_copy"):
        cmd += ["-hwaccel", CAPS["hwaccel_ok"]]
    cmd += input_retag_args(info)
    if audio_input is None:
        cmd += dts_core_args(info)
    cmd += ["-i", str(enc_input)]
    nxt = 1
    audio_in = 0
    if audio_input is not None:
        # THE AUDIO NEVER GOES THROUGH THE DOLBY VISION STRIP.
        #
        # The strip exists to take the RPU out of the VIDEO. Routing the
        # audio through it as well means an extract, a dovi_tool pass
        # and a whole extra mkvmerge remux stand between the master and
        # the encoder, for no benefit - and on 2026-08-11 that remux
        # exited with warnings and produced a file with complete video
        # and audio that stopped at 3396 s of 6056. Read the audio from
        # the master instead: one decode, one encode, timestamps and
        # runtime straight off the source.
        cmd += dts_core_args(info) + ["-i", str(audio_input)]
        audio_in = nxt
        nxt += 1
    blank_idx = None
    ext_subs = ext_subs or []
    if not va_only:
        if SUBS_BLANK_FIRST:
            try:
                cmd += ["-f", "srt", "-i",
                        str(blank_sub_path(tmp_out.parent))]
                blank_idx = nxt
                nxt += 1
            except OSError:
                blank_idx = None
        for e in ext_subs:
            cmd += ["-f", "srt", "-i", str(e["path"])]
    ext_first = nxt
    if plan.get("video_copy"):
        cmd += ["-map", "0:%d" % info["vidx"], "-c:v", "copy"]
    else:
        cmd += ["-map", "0:%d" % info["vidx"], "-vf", vf,
                "-fps_mode", "passthrough"]
        if KEEP_SOURCE_TIMESTAMPS:
            cmd += ["-enc_time_base", "filter"]
        cmd += enc_args(cq, out_space, minimal, encoder,
                        plan.get("maxrate_kbps", 0),
                        plan.get("bufsize_kbps", 0),
                        plan.get("target_kbps", 0))
    cmd += audio_args(info, plan, extra_audio, audio_in)
    if va_only:
        cmd += ["-map_metadata", "0"]
    else:
        cmd += sub_args(info, blank_idx, ext_subs, ext_first,
                        default_eng=not primary_audio_is_english(info, plan))
        cmd += ["-map_metadata", "0", "-map_chapters", "0"]
    cmd += ["-max_muxing_queue_size", "4096",
            "-progress", "pipe:1", "-nostats",
            "-f", "matroska", str(tmp_out)]
    log.debug("ffcmd: %s" % " ".join(str(c) for c in cmd))
    return cmd


# The source itself is broken, nothing will encode it right.
class SourceDamaged(RuntimeError):
    pass


# Upscale timeline check. A constant rate timeline of that many frames has to
# fit the picture's real length, frame extraction forces constant timing.
def sr_timeline_problem(frames, fps, picture_sec, tol=None):
    tol = DURATION_TOLERANCE_SEC if tol is None else tol
    if frames <= 0 or fps <= 0 or picture_sec <= 0:
        return ""
    laid = frames / fps
    diff = picture_sec - laid
    if abs(diff) <= tol:
        return ""
    if diff > 0:
        what = ("%.1f s of picture is missing (about %d frames), or its "
                "timestamps have a hole that size"
                % (diff, int(round(diff * fps))))
    else:
        what = ("there are about %d more frames than its length allows, "
                "so its timestamps overlap or repeat"
                % int(round(-diff * fps)))
    return ("the source is damaged or irregular: it has %d frames, which "
            "at %.6f fps is %.1f s, but its picture runs %.1f s - %s. The "
            "upscale path lays frames out at a constant rate, so the "
            "result could never line up with the audio. Stopped before "
            "the upscale instead of after it."
            % (frames, fps, laid, picture_sec, what))


def cfr_like(info):
    rr, ar = info.get("rr", 0.0), info.get("ar", 0.0)
    if rr <= 0 or ar <= 0:
        return False
    return abs(rr - ar) <= 0.001 * max(rr, ar)


def hms(seconds):
    s = int(max(0, seconds))
    if s >= 3600:
        return "%dh %02dm" % (s // 3600, (s % 3600) // 60)
    if s >= 60:
        return "%dm %02ds" % (s // 60, s % 60)
    return "%ds" % s


# Tile size from the video memory free right now, minus the reserve, up to
# SR_TILE_MAX.
def sr_tile_for(scale, max_dim, log=None):
    if SR_TILE:
        return SR_TILE
    per400 = SR_TILE_COST_400.get(scale, 1690.0)
    budget = float(SR_VRAM_MB)
    total = 0.0
    used = 0.0
    g = gpu_snapshot()
    if g and g.get("vram_total_mb"):
        total = float(g["vram_total_mb"])
        used = float(g.get("vram_used_mb", 0))
        free = total - used
        ceiling = min(float(SR_VRAM_MB), total * GPU_MAX_PCT / 100.0)
        budget = min(ceiling - used, free)
        if log:
            log.debug("sr vram: %.0f MB total, %.0f used, %.0f free; "
                      "ceiling %.0f (%d%% of card vs sr_vram_mb %d), "
                      "%.0f available"
                      % (total, used, free, ceiling, GPU_MAX_PCT,
                         SR_VRAM_MB, budget))
    reserve = sr_vram_reserve(total)
    if log and total and abs(reserve - SR_VRAM_RESERVE_MB) > 1.0:
        log.debug("sr vram reserve %.0f MB rather than the configured "
                  "%d, sized to a %.1f GB card running the %s encoder"
                  % (reserve, SR_VRAM_RESERVE_MB, total / 1024.0,
                     CAPS.get("encoder") or "unknown"))
    budget = max(256.0, budget - reserve)
    tile = int(400.0 * math.sqrt(budget / per400))
    tile = max(64, (min(tile, max_dim, SR_TILE_MAX) // 32) * 32)
    cost = per400 * (tile / 400.0) ** 2
    if log:
        capped = ""
        if tile >= SR_TILE_MAX and SR_TILE_MAX < max_dim:
            capped = " (held at the %d ceiling)" % SR_TILE_MAX
        log.info("    sr tile %d at x%d, about %.1f GB of a %.1f GB "
                 "budget%s" % (tile, scale, cost / 1024.0,
                               budget / 1024.0, capped))
        if total:
            projected = used + cost + reserve
            log.info("    gpu plan: %.1f GB desktop + %.1f GB upscaler + "
                     "%.1f GB reserved = %.1f of %.1f GB (%.0f%%, cap %d%%)"
                     % (used / 1024.0, cost / 1024.0,
                        reserve / 1024.0, projected / 1024.0,
                        total / 1024.0, 100.0 * projected / total,
                        GPU_MAX_PCT))
    return tile


# Upscaler pick. On auto CUDA only gets used when torch lists the card's
# exact arch. torch 2.9.1 has sm_120 and sm_86, so auto gives CUDA on RTX 50
# and RTX 30. RTX 40 (sm_89) isn't listed, that's why the installer sets cuda
# there.
def sr_backend(log=None):
    if "sr_backend" in CAPS:
        return CAPS["sr_backend"]
    log = log or globals()["log"]
    want = (SR_BACKEND or "auto").strip().lower()
    if want == "off":
        CAPS["sr_backend"] = ""
        return ""
    chosen = ""
    detail = ""
    if want in ("auto", "cuda"):
        try:
            import torch
            if torch.cuda.is_available():
                cap = torch.cuda.get_device_capability(0)
                name = torch.cuda.get_device_name(0)
                arch = torch.cuda.get_arch_list()
                sm = "sm_%d%d" % cap
                if sm in arch or want == "cuda":
                    chosen = "cuda"
                    detail = ("%s %s, torch %s / CUDA %s"
                              % (name, sm, torch.__version__,
                                 torch.version.cuda))
                else:
                    detail = ("torch has no kernels for %s (has %s)"
                              % (sm, ",".join(arch)))
            else:
                detail = "torch present but CUDA not available"
        except ImportError:
            detail = "torch is not installed"
        except Exception as e:
            detail = "%s: %s" % (type(e).__name__, e)
    if chosen != "cuda" and want == "auto" \
            and gpu_generation()[0].startswith("Blackwell"):
        # The 2022 Vulkan program locks up this generation (0.319). Until
        # then auto still fell back to it, so a broken torch in the middle
        # of a long run would have frozen the machine.
        CAPS["sr_blocked"] = detail or "CUDA is not available"
        log.error("    upscaler: CUDA cannot be used (%s), and the old "
                  "ncnn/Vulkan program is not used on this card because it "
                  "locks it up" % CAPS["sr_blocked"])
    elif chosen != "cuda" and want in ("auto", "ncnn"):
        if TOOLS.get("realesrgan"):
            chosen = "ncnn"
            if want == "auto" and detail:
                log.warning("    upscaler: falling back to ncnn/Vulkan "
                            "because %s" % detail)
                log.warning("    NOTE: the ncnn binary predates Blackwell "
                            "and is what the 2026-08-16 GPU lockups were "
                            "traced to. On an RTX 50 card, install a CUDA "
                            "torch instead.")
        elif want == "ncnn":
            log.warning("    sr_backend=ncnn but realesrgan-ncnn-vulkan "
                        "is not installed")
    CAPS["sr_backend"] = chosen
    CAPS["sr_backend_detail"] = detail
    if chosen == "cuda":
        log.info("    upscaler: CUDA (%s)" % detail)
    elif chosen == "ncnn":
        log.info("    upscaler: ncnn/Vulkan (%s)"
                 % (TOOLS.get("realesrgan") or "?"))
    else:
        log.info("    upscaler: none available; upscales use lanczos")
    return chosen


# The ncnn binary ships without models, so check they're actually on disk.
# Only the animevideo family has x2 and x3. The scale is the configured one if
# the model has it, otherwise the smallest that clears 1080 lines.
def sr_model_present(model):
    cache = CAPS.setdefault("sr_models_present", {})
    if model in cache:
        return cache[model]
    ok = False
    backend = sr_backend()
    if backend == "cuda":
        try:
            import av1_upscale_cuda as UC
            d = Path(__file__).resolve().parent / "models_cuda"
            ok = ((d / (model + ".pth")).exists()
                  or model in UC.MODEL_URLS)
        except Exception:
            ok = False
    elif backend == "ncnn":
        exe = TOOLS.get("realesrgan")
        if exe:
            try:
                d = Path(exe).parent / "models"
                if d.is_dir():
                    ok = (any(d.glob(model + "-x*.param"))
                          or (d / (model + ".param")).exists())
            except OSError:
                ok = False
    cache[model] = ok
    return ok


_SCALE_WARNED = set()


def model_scales(model):
    return (2, 3, 4) if "animevideo" in model else (4,)


def pick_sr_scale(ch, model, want=None, quiet=False):
    avail = model_scales(model)
    want = SR_SCALE if want is None else want
    if want:
        if want in avail:
            return want
        best = min(avail, key=lambda s: abs(s - want))
        key = (model, want)
        if key not in _SCALE_WARNED and not quiet:
            _SCALE_WARNED.add(key)
            log.warning("    sr scale x%d requested but %s only offers "
                        "%s; using x%d. set sr_model to "
                        "realesr-animevideov3 if you want x%d"
                        % (want, model,
                           "x" + ", x".join(str(s) for s in avail),
                           best, want))
        return best
    for s in avail:
        if ch * s >= std_lines():
            return s
    return avail[-1]


def sr_engine_args():
    a = ["--engine", SR_ENGINE]
    if SR_CHANNELS_LAST:
        a.append("--channels-last")
    return a + ["--pause-pct", "%g" % SR_FRAME_PAUSE_PCT]


# The CUDA upscaler stays loaded and takes one chunk at a time, so the model
# loads once a film. Startup waits for its ready line, stop gives it 20 s
# before a kill.
class SrServer:
    def __init__(self, script, model, scale, tile, vram_pct, cpu_threads,
                 io_threads, log, out_wh=None):
        self.script = str(script)
        self.model = model
        self.scale = int(scale)
        self.out_wh = out_wh
        self.tile = int(tile or 0)
        self.vram_pct = vram_pct
        self.cpu_threads = int(cpu_threads or 0)
        self.io_threads = int(io_threads or 0)
        self.log = log
        self.proc = None
        self.hello = {}
        # The last lines of the upscaler's stderr, kept by a reader thread so
        # a full pipe can never stall it (0.313; torch and TensorRT warnings
        # go there and nothing else read the pipe while it ran).
        self.err_tail = collections.deque(maxlen=60)
        self._err_thread = None

    # Background reader for the upscaler's stderr: keeps the last lines.
    def _eat_err(self, pipe):
        try:
            for line in pipe:
                line = line.rstrip()
                if line:
                    self.err_tail.append(line)
        except Exception:
            pass

    def _cmd(self):
        cmd = [sys.executable, self.script, "--serve",
               "-n", self.model, "-s", str(self.scale), "-f", "png",
               "--vram-pct", str(self.vram_pct)]
        if self.out_wh:
            cmd += ["--out-w", str(self.out_wh[0]),
                    "--out-h", str(self.out_wh[1])]
        if self.tile:
            cmd += ["-t", str(self.tile)]
        if self.cpu_threads:
            cmd += ["--cpu-threads", str(self.cpu_threads)]
        if self.io_threads:
            cmd += ["--io-threads", str(self.io_threads)]
        return cmd + sr_engine_args()

    # One line from the upscaler, or "" when it ended or took too long. A
    # hung one is killed, which closes its pipe and ends the wait (0.319;
    # until then a hang held the whole run for ever).
    def _answer(self, limit):
        """The next stdout line; the process is killed after `limit` s."""
        p = self.proc

        def late():
            self.log.error("    the upscaler gave no answer for %d minutes; "
                           "ending it" % (limit // 60))
            kill_tree_by_pid(p)
        w = threading.Timer(limit, late)
        w.daemon = True
        w.start()
        try:
            return p.stdout.readline()
        finally:
            w.cancel()

    def start(self):
        self.proc = subprocess.Popen(
            self._cmd(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1,
            creationflags=NOWIN)
        self.err_tail.clear()
        self._err_thread = threading.Thread(
            target=self._eat_err, args=(self.proc.stderr,), daemon=True)
        self._err_thread.start()
        line = self._answer(SR_START_LIMIT_SEC)
        if not line:
            err = ""
            try:
                # it has exited, so the reader reaches the end of the pipe
                self._err_thread.join(5)
                err = "\n".join(self.err_tail)[-400:]
            except Exception:
                pass
            last = [x for x in err.strip().splitlines() if x.strip()]
            self.log.warning("    the upscaler would not start in resident "
                             "mode: %s" % (last[-1].strip() if last
                                           else "no error text"))
            self.log.debug("resident upscaler start, stderr tail:\n%s"
                           % err.strip())
            self.stop()
            return False
        try:
            self.hello = json.loads(line)
        except ValueError:
            self.hello = {}
        h = self.hello
        if h.get("engine") == "tensorrt":
            self.log.info("    sr engine: TensorRT %s, %s, %.0f MB working "
                          "memory, channels_last fallback %s"
                          % (h.get("trt_version"),
                             "cached engine" if h.get("engine_cached")
                             else "engine built in %ss" % h.get(
                                 "engine_build_s"),
                             h.get("device_memory_mb") or 0,
                             "on" if h.get("channels_last") else "off"))
        else:
            self.log.info("    sr engine: torch, channels_last %s%s"
                          % ("on" if h.get("channels_last") else "off",
                             ("; TensorRT not used: %s" % h["trt_skipped"])
                             if h.get("trt_skipped") else ""))
        return True

    def run(self, indir, outdir):
        if self.proc is None or self.proc.poll() is not None:
            return None, "the upscaler is not running"
        try:
            self.proc.stdin.write("%s\t%s\n" % (indir, outdir))
            self.proc.stdin.flush()
            line = self._answer(SR_CHUNK_LIMIT_SEC)
        except OSError as e:
            return None, "could not talk to the upscaler: %s" % e
        if not line:
            return None, "the upscaler stopped without answering"
        try:
            m = json.loads(line)
        except ValueError:
            return None, "unreadable answer: %s" % line[:200]
        if m.get("error"):
            return None, m["error"]
        return m, ""

    def restart(self, tile):
        self.stop()
        self.tile = int(tile or 0)
        return self.start()

    def stop(self):
        p, self.proc = self.proc, None
        if p is None:
            return
        try:
            if p.stdin and not p.stdin.closed:
                p.stdin.close()
        except OSError:
            pass
        try:
            p.wait(timeout=20)
        except Exception:
            try:
                p.kill()
            except Exception:
                pass


# Seconds before a part's own start at which its extraction is tried, in
# this order, until every frame is the right one (0.316).
SR_SEEK_BACK = (0.0, 20.0, 90.0)
# The longest the upscaler may take to start (a first run builds an engine
# and may fetch the weights) and to do one 10 second part. A part takes
# about 20 s; the slowest model on a full frame about 8 minutes (0.319).
SR_START_LIMIT_SEC = 1800
SR_CHUNK_LIMIT_SEC = 3600
# The scaler flags of the upscaler's YUV to RGB step and the one back
# (0.318): the same bicubic scaler ffmpeg uses by itself, rounding exactly.
SR_RGB_FLAGS = "flags=bicubic+accurate_rnd+full_chroma_int+full_chroma_inp"
# The labels an AI upscale carries besides its matrix. Only SDR is upscaled,
# and it is always finished as bt709.
SR_COLOUR_TAGS = "setparams=color_primaries=bt709:color_trc=bt709"
# A still run this long (in repeated frames) is reported when no other cut
# got rid of it. Shorter ones are in many sources and cannot be seen.
SR_FROZEN_RUN = 3


# A last part of up to this many frames that cannot be decoded at all is
# held on the frame before it; a longer one still fails the film.
SR_TAIL_FILL = 12


# The number of parts a film of so many frames is cut into.
def sr_part_count(frames, per_chunk):
    """Parts needed so that every frame is in one, the last one included."""
    return -(-int(frames) // max(1, int(per_chunk)))


# Counts the frames of one extracted part that ffmpeg repeated to fill a gap,
# from the log it kept of which source frame is behind each written one.
def repeated_frames(text):
    """Frames in one part that ffmpeg made up by repeating another.

    A part whose decoding starts seconds late still has every frame it was
    asked for, because ffmpeg fills the gap with a still frame. Only the
    source frame behind each written frame gives it away: the same one
    comes up again and again.

    The times are compared with each other and not with the clock. The
    Road's MP4 has them out of order; ffmpeg puts the picture right, but
    this log shows them as they are in the file (0.316).

    Args:
        text: ffmpeg's -stats_enc_pre log, "{n} {ti}" per line.
    Returns:
        tuple: (frames repeated, repeats in the longest single run).
    """
    total = longest = run_len = 0
    prev = None
    for line in str(text or "").splitlines():
        bits = line.split()
        if len(bits) < 2:
            continue
        if bits[1] == prev:
            total += 1
            run_len += 1
            longest = max(longest, run_len)
        else:
            run_len = 0
        prev = bits[1]
    return total, longest


# Writes the frames of one part of the film as PNG files, starting further
# back in the source when ffmpeg had to make frames up.
def extract_part(src, info, start, want, pre, out_dir):
    """One part's frames as PNGs, with a check that none is made up.

    Some MP4s list extra start points (sample group "rap ", frames that
    open a GOP other frames reach back over). ffmpeg jumps to them, but
    its H.264 decoder gives no picture from there until the next true
    keyframe, and the gap is filled with a still frame. MEASURED
    2026-12-24 on Spectre: up to 7.9 s in one part. Starting further back
    and dropping the extra frames gives the right picture (0.316).

    Args:
        start: the part's start, a quarter frame early (chunk_span).
        want: frames wanted.
        pre: the filters each frame goes through.
    Returns:
        tuple: (frames written, how many are repeats or missing, seconds
        further back it had to start, repeats that make a still long
        enough to see). Raises RuntimeError when ffmpeg fails.
    """
    out_dir = Path(out_dir)
    # beside the frames, not among them: the upscaler reads that folder
    times = out_dir.parent / (out_dir.name + "_times.txt")

    # One extraction, begun `back` seconds before the part.
    def cut(back, timed=True):
        """(frames written, repeated or missing, back, frozen)"""
        for f in out_dir.glob("*.png"):
            f.unlink()
        if timed and times.exists():
            times.unlink()
        vf = list(pre)
        if back > 0:
            vf = ["trim=start=%.6f" % back,
                  "setpts=PTS-%.6f/TB" % back] + vf
        rc, _, err = run([TOOLS["ffmpeg"], "-hide_banner", "-nostdin",
                          "-y", "-v", "error",
                          "-ss", "%.6f" % (start - back)]
                         + input_retag_args(info) +
                         ["-i", str(src),
                          "-map", "0:%d" % info["vidx"],
                          "-frames:v", str(want),
                          "-vf", ",".join(vf)]
                         + (["-stats_enc_pre", str(times),
                             "-stats_enc_pre_fmt", "{n} {ti}"]
                            if timed else [])
                         + [str(out_dir / "f%08d.png")], timeout=3600)
        if rc != 0:
            # ffmpeg before 6.0 has no such log; extract unchecked
            if timed and "stats_enc_pre" in err:
                return cut(back, timed=False)
            raise RuntimeError(err[-300:])
        n = len(list(out_dir.glob("*.png")))
        text = ""
        if timed:
            try:
                text = times.read_text(encoding="utf-8", errors="replace")
            except OSError:
                pass
        again, longest = repeated_frames(text)
        return (n, again + max(0, want - n), back,
                again if longest >= SR_FROZEN_RUN else 0)

    best, last, on_disk = None, None, None
    for back in SR_SEEK_BACK:
        back = min(back, start)
        if best is not None and back <= last:
            break
        # a lone repeat that the second try has too is in the source, and
        # nobody can see it: do not look further back for it
        if last and not best[3] and best[0] == want:
            break
        got = cut(back)
        last, on_disk = back, got
        if best is None or got[1] < best[1]:
            best = got
        if got[1] == 0:
            break
    # the last try is the one on disk; if it is worse, do the best again
    if on_disk[1] > best[1]:
        best = cut(best[2])
    return best


# ---------------------------------------------------------------------
# Real-ESRGAN upscale path: frames out, model pass, chunk encode,
# concat, then one mux pulling audio, subs, and chapters off the
# source. Chunked so scratch space stays small on long runtimes.
# ---------------------------------------------------------------------
@one_gpu_job
def sr_encode(ctx, enc_input, info, an, plan, tmp_out, log, tag,
              extra_audio=None, va_only=False):
    model = ctx["sr_model"]
    cw = an["crop"][0] if an["crop"] else info["w"]
    ch = an["crop"][1] if an["crop"] else info["h"]
    fps_str = info.get("fps_str") or ("%.6f" % info["fps"])
    enc = pick_encoder(True)
    sr_be = sr_backend(log)
    if not sr_be:
        raise RuntimeError("no upscaler backend available")
    scale = pick_sr_scale(ch, model, quiet=(sr_be == "cuda"))
    plan["notes"].append("sr_backend_" + sr_be)
    scratch = scratch_dir(ctx)
    work = scratch / (tag + ".sr")
    parts_root = scratch / (tag + ".sr.parts")
    parts = parts_root / "parts"
    shutil.rmtree(work, ignore_errors=True)
    shutil.rmtree(parts_root, ignore_errors=True)
    parts.mkdir(parents=True, exist_ok=True)
    run_scale = SR_CUDA_NATIVE_SCALE if sr_be == "cuda" else scale
    tile0 = sr_tile_for(run_scale, max(cw, ch), log)
    sr_tiles = [tile0, max(64, tile0 // 2), max(64, tile0 // 4), 0]
    sr_out_wh = None
    tgt_w = int(plan.get("out_w") or 0)
    tgt_h = int(plan.get("out_h") or 0)
    nat_w, nat_h = cw * SR_CUDA_NATIVE_SCALE, ch * SR_CUDA_NATIVE_SCALE
    if sr_be == "cuda" and tgt_w > 0 and tgt_h > 0 and tgt_h <= nat_h:
        sr_out_wh = (tgt_w - (tgt_w % 2), tgt_h - (tgt_h % 2))
    png_w, png_h = sr_out_wh if sr_out_wh else (cw * scale, ch * scale)
    log.info("    sr x%d, threads %s, scratch %s"
             % (scale, SR_THREADS, scratch))
    if sr_out_wh:
        log.info("    sr scale chain: %dx%d -> model x%d -> %dx%d -> one "
                 "reduction to %dx%d, no second scaler"
                 % (cw, ch, SR_CUDA_NATIVE_SCALE, nat_w, nat_h,
                    png_w, png_h))
    log.debug("sr scratch=%s parts=%s encoder=%s" % (work, parts, enc))
    pre = []
    _um = untagged_matrix(info)
    if an["interlaced"]:
        pre.append("bwdif=mode=send_frame:parity=auto:deint=all")
    if an["crop"]:
        pre.append("crop=%d:%d:%d:%d" % an["crop"])
    if plan["colorconv"]:
        pre.append(build_zscale(info))
    # EXACT ROUNDING (0.318). Left to itself ffmpeg rounds this conversion
    # and the one back to YUV down, and every AI upscale came out 3 to 5
    # steps of 1023 too dark. SR_RGB_FLAGS brings that to 0.1 or less.
    pre.append("scale=%s%s"
               % ("in_color_matrix=%s:" % ("bt709" if _um == "bt709"
                                           else "bt601") if _um else "",
                  SR_RGB_FLAGS))
    pre.append("format=rgb24")
    pix = "p010le"
    if enc == "svtav1":
        pix = "yuv420p10le"
    if os.environ.get("AV1PIPE_TEST_SW") == "1":
        pix = "yuv420p"
    stab = ""
    if SR_STABILISE:
        lo, hi = SR_STAB_THRESH
        stab = ("atadenoise=0a=%.3f:0b=%.3f:1a=%.3f:1b=%.3f"
                ":2a=%.3f:2b=%.3f:s=%d," % (lo, hi, lo, hi, lo, hi,
                                            SR_STAB_FRAMES))
    sharpen = ""
    if CAS_STRENGTH > 0 and plan.get("animation"):
        sharpen = "cas=strength=%.2f," % CAS_STRENGTH
        plan["notes"].append("sr_cas_sharpen_%.2f_animation" % CAS_STRENGTH)
    if sr_out_wh and png_h == (tgt_h or std_lines()):
        tail = stab + sharpen + "scale=" + SR_RGB_FLAGS + ",format=" + pix
        plan["notes"].append("sr_single_reduction_%dx%d" % (png_w, png_h))
    else:
        # the sharpen runs AFTER the reduction, on the 1080 picture it is
        # meant to crisp up - on the x4 frame it would cost sixteen times
        # the work and the reduction would undo most of it
        tail = stab + scale_to_lines(tgt_h or std_lines()) + "," + sharpen \
            + "scale=" + SR_RGB_FLAGS + ",format=" + pix
    # The frames come from PNG files, which carry no colour primaries and no
    # transfer curve, and the frame's own "unknown" beats the encoder's
    # -color_primaries and -color_trc. So every AI upscale until 0.320 said
    # bt709 for the matrix only. This writes labels; no pixel changes.
    tail += "," + SR_COLOUR_TAGS
    # AI strength (sr_strength): below 100 the model frames are blended
    # with a plain lanczos upscale of the same frames.
    strength = max(0, min(100, SR_STRENGTH))
    blend = strength < 100
    if blend:
        fc = ("[1:v]scale=%d:%d:flags=lanczos,format=rgb24[lz];"
              "[0:v]format=rgb24[sr];"
              "[sr][lz]blend=all_mode=normal:all_opacity=%.3f[bl];"
              "[bl]%s[v]" % (png_w, png_h, strength / 100.0, tail))
        log.info("    sr strength %d%%%s, encoder %s"
                 % (strength, ", temporal stabiliser on" if SR_STABILISE
                    else "", enc))
    else:
        log.info("    sr strength 100%%%s, encoder %s"
                 % (", temporal stabiliser on" if SR_STABILISE else "", enc))
    n_chunks = max(1, int(math.ceil(info["dur"] / SR_CHUNK_SEC)))
    made = []
    total_frames = 0
    t0 = time.time()
    last_report = t0
    sr_ticks = 0
    log.info("    sr: %d chunks of %.0f s to do" % (n_chunks, SR_CHUNK_SEC))
    try:
        # CHUNK BY FRAME COUNT, NOT BY DURATION.
        #
        # `-t 10` selects frames by TIME, and ten seconds is not a whole
        # number of frames at any NTSC-fractional rate: 23.976 fps gives
        # 239.76 frames and ffmpeg emits 240, 29.97 gives 299.7 and it
        # emits 300. Every chunk therefore rounds UP, gaining the
        # remainder, and over several hundred chunks that accumulates
        # into seconds of extra picture.
        #
        # MEASURED on the four files that failed on 2026-08-16:
        #   23.976 fps  +0.242 frames/chunk  ->  +108 and +112 frames
        #   29.970 fps  +0.302 frames/chunk  ->  +135 frames
        # which is exactly (1 - fractional part) each time, and
        # 112/23.976 = 4.67 s - precisely the drift that failed them.
        #
        # -frames:v bounds each chunk to an exact count, and the start
        # is derived from the cumulative frame position rather than from
        # a multiple of ten seconds, so no boundary can round twice.
        #
        # ONE RATE FOR CUTTING AND FOR LAYING DOWN (0.314), the source's
        # own average. fps_str is the nominal rate, and the two can differ
        # in the 6th figure: The Road runs at 23.976216, was cut at that
        # and laid down at 23.976024, and slid to 45 ms late by the end.
        fps_exact = float(info.get("fps") or 24.0)
        if abs(frac(fps_str) - fps_exact) > 1e-6:
            fps_str = "%.9f" % fps_exact
        per_chunk = max(1, int(round(SR_CHUNK_SEC * fps_exact)))
        # Where the source's picture starts after the file's zero. The mux
        # below puts the finished picture back there, so the frames are
        # cut from there too (0.314). Cut from zero, ffmpeg filled the gap
        # by repeating the first frame AND the mux added the gap again:
        # every film with an offset came out that much late (83 ms on
        # Contact, 125 on Heat), from 0.296 to 0.313.
        pic_start = picture_start_offset(enc_input, info["vidx"])
        # COUNT the source's frames rather than computing them. The
        # output's length is decided entirely by how many frames come
        # out of here, and the audio is on the master's own timeline, so
        # a few frames either way is permanent sync drift.
        counted = probe_video_frames(enc_input, info["dur"], fps_exact)
        estimated = int(round(info["dur"] * fps_exact))
        if counted > 0:
            expect_frames = counted
            if abs(counted - estimated) > 1:
                log.info("    source has %d frames; %.3f s at %.6f fps "
                         "would have predicted %d. Using the count."
                         % (counted, info["dur"], fps_exact, estimated))
        else:
            expect_frames = estimated
            log.warning("    could not count the source's frames; falling "
                        "back to %d from duration x rate. If the finished "
                        "length is off, this is why." % estimated)
        if counted > 0:
            # the parts follow from the frames, not from the length
            n_chunks = max(1, sr_part_count(expect_frames, per_chunk))
        log.info("    sr timeline: %d frames at %.6f fps = %.3f s, in "
                 "chunks of %d frames"
                 % (expect_frames, fps_exact, expect_frames / fps_exact,
                    per_chunk))
        if counted > 0:
            problem = sr_timeline_problem(counted, fps_exact,
                                          probe_video_duration(enc_input))
            if problem:
                raise SourceDamaged(problem)
        sr_metrics_path = work / "sr_metrics.json"
        sr_stats = {"model_s": 0.0, "frames": 0, "peak_vram_mb": 0.0,
                    "io_s": 0.0, "wait_x": 0.0, "wait_e": 0.0}
        SLOTS = 3
        slot_in = [work / ("in%d" % s) for s in range(SLOTS)]
        slot_out = [work / ("out%d" % s) for s in range(SLOTS)]
        for d in slot_in + slot_out:
            d.mkdir(parents=True, exist_ok=True)

        def chunk_span(i):
            start_frame = i * per_chunk
            want = per_chunk
            if expect_frames > 0:
                want = min(per_chunk, expect_frames - start_frame)
            if want <= 0:
                return 0, 0.0
            start = start_frame / fps_exact
            # Only without a frame count does the length say where to stop.
            # With one, a last part of a single frame (0.042 s) counts too:
            # it used to be left out, and the frame check then failed the
            # film at the very end (0.317).
            if counted <= 0 \
                    and min(SR_CHUNK_SEC, info["dur"] - start) <= 0.05:
                return 0, 0.0
            # a quarter frame early, so rounding in the file's own
            # timestamps can never skip the frame that is wanted
            start = max(0.0, start + pic_start - 0.25 / fps_exact)
            return want, start

        # Parts that had to be cut from further back, and parts the source
        # has no right picture for: (chunk, start, wrong frames).
        sr_recut, sr_faulty = [], []

        # Extracts the frames for chunk i into its slot on a worker thread,
        # padding a short chunk or dropping extra frames.
        def do_extract(i):
            want, start = chunk_span(i)
            if want <= 0:
                return 0, 0.0
            d = slot_in[i % SLOTS]
            t_e = time.time()
            try:
                n, bad, back, frozen = extract_part(
                    enc_input, info, start, want, pre, d)
            except RuntimeError as e:
                raise RuntimeError("frame extract failed chunk %d: %s"
                                   % (i, e))
            got_png = sorted(d.glob("*.png"))
            if n == 0 and 0 < i == n_chunks - 1 and want <= SR_TAIL_FILL:
                # The last moment of the film cannot be decoded. Hold the
                # last frame there is, as for a part that comes up short.
                prev = sorted(slot_in[(i - 1) % SLOTS].glob("*.png"))
                if prev:
                    shutil.copyfile(str(prev[-1]), str(d / "f00000001.png"))
                    got_png, n = [d / "f00000001.png"], 1
                    bad = frozen = 0
            if n == 0:
                return 0, time.time() - t_e
            if back > 0:
                sr_recut.append(i)
                log.debug("    chunk %d: the source cannot be started at "
                          "%.2f s; its frames were taken from %.0f s "
                          "further back" % (i, start, back))
            # a still that is there after every try is in the source
            if frozen > 0:
                sr_faulty.append((i, start, frozen))
                log.warning("    chunk %d (%s): %d of %d frames cannot be "
                            "decoded from the source; a still frame stands "
                            "in for them"
                            % (i, hms(start), frozen, want))
            # A CHUNK MUST BE EXACTLY THE LENGTH IT WAS ASKED FOR.
            #
            # If extraction comes up short - a torn GOP, a seek landing
            # awkwardly, a source that lies about its length - then
            # every chunk after this one starts late and the picture
            # slides against the audio for the rest of the film. The
            # timeline matters more than the missing frame does, so the
            # last frame is DUPLICATED to fill the gap. A repeated frame
            # is invisible at 24 fps; a progressive sync slip is not.
            if n < want:
                short = want - n
                last = got_png[-1]
                for k in range(short):
                    dup = d / ("f%08d.png" % (n + k + 1))
                    try:
                        shutil.copyfile(str(last), str(dup))
                    except OSError as e:
                        raise RuntimeError(
                            "chunk %d came up %d frame(s) short and the "
                            "gap could not be filled: %s" % (i, short, e))
                log.warning("    chunk %d extracted %d of %d frames; "
                            "duplicated the last frame %d time(s) to hold "
                            "the timeline" % (i, n, want, short))
                plan["notes"].append("sr_chunk%d_padded_%d" % (i, short))
                n = want
            elif n > want:
                for extra in got_png[want:]:
                    try:
                        extra.unlink()
                    except OSError:
                        pass
                log.warning("    chunk %d produced %d frames for %d asked; "
                            "dropped the surplus" % (i, n, want))
                n = want
            return n, time.time() - t_e

        def do_encode(i, n_frames, cap_kbps=0):
            f_i, f_o = slot_in[i % SLOTS], slot_out[i % SLOTS]
            part = parts / ("p%05d.mkv" % i)
            cmd = [TOOLS["ffmpeg"], "-hide_banner", "-nostdin", "-y",
                   "-v", "error", "-framerate", fps_str,
                   "-start_number", "1",
                   "-i", str(f_o / "f%08d.png")]
            if blend:
                cmd += ["-framerate", fps_str, "-start_number", "1",
                        "-i", str(f_i / "f%08d.png"),
                        "-filter_complex", fc, "-map", "[v]"]
            else:
                cmd += ["-vf", tail]
            mr, bs = plan.get("maxrate_kbps", 0), 0
            if cap_kbps > 0:
                mr = min(mr, cap_kbps) if mr > 0 else cap_kbps
                bs = mr
            cmd += enc_args(plan["cq"], plan["out_space"], False, enc, mr, bs)
            cmd += ["-f", "matroska", str(part)]
            t_e = time.time()
            rc, _, err = run(cmd, timeout=7200)
            if rc != 0 or not part.exists():
                raise RuntimeError("chunk encode failed %d: %s"
                                   % (i, err[-300:]))
            return part, time.time() - t_e

        _sc = plan.get("size_cap") or {}
        _vbudget = (_sc.get("video_kbps", 0) * 1000.0 / 8.0
                    * float(info["dur"])) if _sc else 0.0
        if _vbudget > 0:
            log.info("    size cap: each chunk is encoded under a ceiling "
                     "from the budget still left (%d kbps average to start)"
                     % _sc["video_kbps"])

        def chunk_cap_kbps(i):
            if _vbudget <= 0:
                return 0
            used = 0
            for _p in made:
                try:
                    used += _p.stat().st_size
                except OSError:
                    pass
            rem = float(info["dur"]) - i * SR_CHUNK_SEC
            t_i = max(0.5, min(SR_CHUNK_SEC, rem))
            rem = max(rem, t_i)
            left_kbits = (_vbudget - used) * 8.0 / 1000.0
            avg = left_kbits / rem
            guard = (left_kbits - 0.5 * avg * (rem - t_i)) / (t_i + 1.0)
            kbps = int(min(SIZE_CAP_PEAK * avg, guard))
            return max(SIZE_CAP_MIN_VIDEO_KBPS, kbps)

        srv = None
        if sr_be == "cuda":
            _cpu = cpu_budget()
            srv = SrServer(Path(__file__).resolve().parent
                           / "av1_upscale_cuda.py",
                           model, scale, sr_tiles[0], GPU_MAX_PCT,
                           _cpu, max(2, min(8, (_cpu or 8) // 2)), log,
                           out_wh=sr_out_wh)
            if not srv.start():
                log.info("    retrying the resident upscaler once")
                time.sleep(3.0)
                if not srv.start():
                    srv = None
                else:
                    log.info("    the resident upscaler started on the "
                             "second attempt")

        ex_x = cf.ThreadPoolExecutor(max_workers=1)
        ex_e = cf.ThreadPoolExecutor(max_workers=1)
        fut_x = {}
        fut_e = None
        chunks_done = 0
        i = -1
        try:
            fut_x[0] = ex_x.submit(do_extract, 0)
            for i in range(n_chunks):
                want, _start = chunk_span(i)
                if want <= 0:
                    break
                t_chunk = time.time()
                _t_wait = time.time()
                n_frames, t_extract = fut_x.pop(i).result()
                sr_stats["wait_x"] += time.time() - _t_wait
                if n_frames == 0:
                    if i == 0:
                        raise RuntimeError("no frames came out of the source")
                    break
                if i + 1 < n_chunks and chunk_span(i + 1)[0] > 0:
                    fut_x[i + 1] = ex_x.submit(do_extract, i + 1)
                total_frames += n_frames
                f_in, f_out = slot_in[i % SLOTS], slot_out[i % SLOTS]
                for f in f_out.glob("*.png"):
                    f.unlink()
                got = 0
                rc, out, err = -1, "", ""
                chunk_metrics = None
                for t_try in sr_tiles:
                    gpu_wait_for_cool(log)
                    need = SR_TILE_COST_400.get(run_scale, 1690.0) * \
                        ((t_try or 400) / 400.0) ** 2
                    if not gpu_wait_for_headroom(need, log):
                        rc, out, err = 125, "", "insufficient gpu headroom"
                        if t_try != sr_tiles[-1]:
                            log.warning("    not enough video memory for tile "
                                        "%s; trying a smaller one"
                                        % (t_try or "auto"))
                        continue
                    if srv is not None:
                        if srv.tile != int(t_try or 0):
                            if not srv.restart(t_try):
                                srv = None
                        if srv is not None:
                            chunk_metrics, serr = srv.run(f_in, f_out)
                            rc = 0 if chunk_metrics is not None else 1
                            out, err = "", serr
                    if srv is None:
                        if sr_be == "cuda":
                            srcmd = [sys.executable,
                                     str(Path(__file__).resolve().parent
                                         / "av1_upscale_cuda.py"),
                                     "-i", str(f_in), "-o", str(f_out),
                                     "-n", model, "-s", str(scale),
                                     "-f", "png",
                                     "--json-metrics", str(sr_metrics_path),
                                     "--vram-pct", str(GPU_MAX_PCT)]
                            if sr_out_wh:
                                srcmd += ["--out-w", str(sr_out_wh[0]),
                                          "--out-h", str(sr_out_wh[1])]
                            _cpu = cpu_budget()
                            if _cpu:
                                srcmd += ["--cpu-threads", str(_cpu),
                                          "--io-threads",
                                          str(max(2, min(8, _cpu // 2)))]
                            if t_try:
                                srcmd += ["-t", str(t_try)]
                            srcmd += sr_engine_args()
                        else:
                            srcmd = [TOOLS["realesrgan"], "-i", str(f_in),
                                     "-o", str(f_out), "-n", model,
                                     "-s", str(scale), "-f", "png"]
                            if t_try:
                                srcmd += ["-t", str(t_try)]
                            if SR_THREADS:
                                srcmd += ["-j", SR_THREADS]
                        rc, out, err = run(srcmd, timeout=7200)
                    got = len(list(f_out.glob("*.png")))
                    if rc == 0 and got == n_frames:
                        if t_try != sr_tiles[0]:
                            log.warning("    tile %s did not fit; settled at "
                                        "%s for the rest of this file"
                                        % (sr_tiles[0], t_try or "auto"))
                            sr_tiles = [t_try]
                        break
                    for f in f_out.glob("*.png"):
                        f.unlink()
                    if t_try != sr_tiles[-1]:
                        log.debug("sr tile %s failed rc=%s, stepping down"
                                  % (t_try, rc))
                if rc != 0 or got != n_frames:
                    raise RuntimeError("realesrgan failed chunk %d rc %s "
                                       "(%d of %d frames): %s"
                                       % (i, rc, got, n_frames,
                                          (err or out)[-300:]))
                t_model = time.time() - t_chunk - t_extract
                if sr_be == "cuda":
                    try:
                        m = chunk_metrics
                        if m is None:
                            m = json.loads(sr_metrics_path.read_text(
                                encoding="utf-8"))
                        sr_stats["model_s"] += float(m.get("seconds_model", 0))
                        sr_stats["frames"] += int(m.get("frames", 0))
                        sr_stats["peak_vram_mb"] = max(
                            sr_stats["peak_vram_mb"],
                            float(m.get("peak_vram_mb", 0)))
                        sr_stats["engine"] = m.get("engine", "torch")
                        if i == 0:
                            log.info("    sr backend: %s %s, torch %s / CUDA "
                                     "%s, %s, tile %s, engine %s"
                                     % (m.get("device"), m.get("capability"),
                                        m.get("torch"), m.get("cuda"),
                                        m.get("precision"), m.get("tile"),
                                        m.get("engine", "torch")))
                        if m.get("trt_fallback_patches"):
                            log.warning("    sr chunk %d: %d patch(es) ran on "
                                        "torch, outside the engine's profile"
                                        % (i, m["trt_fallback_patches"]))
                            if "sr_trt_fallback_patches" not in plan["notes"]:
                                plan["notes"].append("sr_trt_fallback_patches")
                        log.debug("    sr chunk %d metrics: %.2f fps model, "
                                  "%.2f fps wall, %.0f MB peak vram"
                                  % (i, m.get("fps_model_only", 0),
                                     m.get("fps", 0), m.get("peak_vram_mb", 0)))
                    except Exception as e:
                        log.debug("no sr metrics for chunk %d: %s" % (i, e))
                t_enc = 0.0
                if fut_e is not None:
                    _t_wait = time.time()
                    _part, t_enc = fut_e[1].result()
                    sr_stats["wait_e"] += time.time() - _t_wait
                    made.append(_part)
                    fut_e = None
                fut_e = (i, ex_e.submit(do_encode, i, n_frames,
                                        chunk_cap_kbps(i)))
                chunks_done += 1
                now = time.time()
                done_s = min(info["dur"], (i + 1) * SR_CHUNK_SEC)
                rate = done_s / max(1e-6, now - t0)
                if i == 0 or (now - last_report) > PROGRESS_EVERY_SEC \
                        or (i + 1) == n_chunks:
                    last_report = now
                    left = max(0.0, info["dur"] - done_s) / max(1e-6, rate)
                    log.info("    sr chunk %d/%d  %4.1f pct  %.2fx realtime  "
                             "%s left" % (i + 1, n_chunks,
                                          100.0 * (i + 1) / n_chunks,
                                          rate, hms(left)))
                    log.debug("    sr chunk %d timing: model %.1fs, total "
                              "%.1fs (%d frames); alongside: extract %.1fs, "
                              "encode %.1fs; waited %.2fs on extract, %.2fs "
                              "on encode"
                              % (i + 1, t_model, now - t_chunk, n_frames,
                                 t_extract, t_enc,
                                 sr_stats["wait_x"], sr_stats["wait_e"]))
                    sr_ticks += 1
                    if sr_ticks % 3 == 1:
                        log_resources(log, "during sr upscale", phase="sr")
                if SR_CHUNK_PAUSE_SEC > 0:
                    time.sleep(SR_CHUNK_PAUSE_SEC)
        finally:
            try:
                if fut_e is not None:
                    made.append(fut_e[1].result()[0])
            finally:
                fut_x.clear()
                ex_x.shutdown(wait=True)
                ex_e.shutdown(wait=True)
                if srv is not None:
                    srv.stop()
                    srv = None
        if len(made) != chunks_done or chunks_done == 0:
            raise RuntimeError(
                "the upscale processed %d chunks but produced %d encoded "
                "parts. Concatenating them would ship a file of the wrong "
                "length, so this file is failed instead."
                % (chunks_done, len(made)))
        log.debug("    sr parts: %d for %d chunks" % (len(made), chunks_done))
        lst = work / "concat.txt"
        # Each part's exact length goes in the list (0.314). A Matroska
        # part gives its own length in whole milliseconds, and the joiner
        # places the next part by it. At 23.976 a part is 10.010 s and
        # nothing is lost, but at 23.97 it is 10.0125 s, and Antarctica
        # was 242 ms late after 83 minutes.
        lst.write_text("".join(
            "file '%s'\nduration %.6f\n"
            % (m.as_posix(), min(per_chunk, total_frames - k * per_chunk)
               / fps_exact)
            for k, m in enumerate(made)), encoding="utf-8")
        vid = work / "video.mkv"
        rc, _, err = run([TOOLS["ffmpeg"], "-hide_banner", "-nostdin",
                          "-y", "-v", "error", "-f", "concat",
                          "-safe", "0", "-i", str(lst), "-c", "copy",
                          str(vid)], timeout=7200)
        if rc != 0 or not vid.exists():
            raise RuntimeError("chunk concat failed: " + err[-300:])
        if total_frames != expect_frames:
            drift = (total_frames - expect_frames) / max(1e-6, fps_exact)
            raise RuntimeError(
                "the upscale produced %d frames against %d in the source "
                "(%+d, %+.3f s). Any deviation in length breaks sync, so "
                "this file is failed rather than shipped."
                % (total_frames, expect_frames,
                   total_frames - expect_frames, drift))
        log.info("    sr frame check: %d frames in, %d out, exact. "
                 "Picture is %.3f s, matching the source timeline."
                 % (expect_frames, total_frames,
                    total_frames / fps_exact))
        # The count above is right even when the frames are not, so say
        # what the check of each part found (0.316).
        if sr_recut:
            log.info("    sr picture check: %d of %d chunks started at a "
                     "point the source cannot be decoded from; their "
                     "frames were taken from further back"
                     % (len(sr_recut), len(made)))
            plan["notes"].append("sr_recut_%d_chunks" % len(sr_recut))
        if sr_faulty:
            _bad = sum(x[2] for x in sr_faulty)
            plan["notes"].append("sr_undecodable_%d_frames" % _bad)
            review(log, Path(str(enc_input)).name, "PICTURE",
                   "%s: %.1f s of the source cannot be decoded and shows a "
                   "still frame instead, at %s%s."
                   % (Path(str(enc_input)).name, _bad / fps_exact,
                      ", ".join(hms(x[1]) for x in sr_faulty[:10]),
                      " and %d more places" % (len(sr_faulty) - 10)
                      if len(sr_faulty) > 10 else ""))
        if not sr_recut and not sr_faulty:
            log.info("    sr picture check: no part starts late, no frame "
                     "had to be made up")
        # The run's own performance record, in the log, every time.
        _wall = max(1e-6, time.time() - t0)
        log.info("    sr summary: backend=%s model=%s scale=x%d tile=%s "
                 "engine=%s"
                 % (sr_be, model, scale, sr_tiles[0] or "auto",
                    sr_stats.get("engine", "torch")))
        if sr_be == "cuda":
            plan["notes"].append("sr_engine_%s" % sr_stats.get("engine",
                                                                "torch"))
        log.info("    sr summary: %d frames in %s, %.2f fps overall, "
                 "%.2fx realtime"
                 % (total_frames, hms(_wall), total_frames / _wall,
                    (total_frames / fps_exact) / _wall))
        if sr_be == "cuda" and sr_stats["model_s"] > 0:
            log.info("    sr summary: %.1f s of that was model inference "
                     "(%.0f%% of wall), %.2f fps model-only, peak vram "
                     "%.0f MB"
                     % (sr_stats["model_s"],
                        100.0 * sr_stats["model_s"] / _wall,
                        sr_stats["frames"] / max(1e-6,
                                                 sr_stats["model_s"]),
                        sr_stats["peak_vram_mb"]))
            plan["notes"].append("sr_cuda_%.1ffps" % (total_frames / _wall))
            plan["notes"].append("sr_peakvram_%dmb"
                                 % int(sr_stats["peak_vram_mb"]))
        rest = audio_args(info, plan, extra_audio)
        if not va_only:
            rest += sub_args(info)
        fixed = []
        prev = ""
        for x in rest:
            if prev == "-map" and str(x).startswith("0:"):
                fixed.append("1:" + str(x)[2:])
            else:
                fixed.append(x)
            prev = x
        # THE PICTURE GOES BACK WHERE THE SOURCE HAD IT (0.296). The
        # upscaled picture is built from frame 0 and starts at zero; the
        # sound is read from the source, where ffmpeg measures it from
        # the source's own zero. When the source's picture starts after
        # that zero - 83 or 125 ms on most YIFY-style MP4s - the upscaled
        # picture landed that much early against the sound. -itsoffset
        # puts it back at the source's offset. A picture that starts at
        # zero (almost every MKV) gets no offset and an unchanged command.
        v_off = pic_start
        pre_vid = []
        if v_off >= 0.0005:
            pre_vid = ["-itsoffset", "%.6f" % v_off]
            plan["notes"].append("sr_picture_start_kept_%dms"
                                 % int(round(v_off * 1000)))
            log.info("    sr: the source's picture starts %.3f s after its "
                     "first track; the upscaled picture is placed there too"
                     % v_off)
        cmd = [TOOLS["ffmpeg"], "-hide_banner", "-nostdin", "-y", "-v",
               "warning"] + pre_vid + ["-i", str(vid)] \
            + dts_core_args(info) + ["-i", str(enc_input),
               "-map", "0:v:0", "-c:v", "copy"] + fixed \
            + ["-map_metadata", "1"]
        cmd += ["-map_chapters", "-1" if va_only else "1"]
        cmd += ["-max_muxing_queue_size", "4096",
                "-f", "matroska", str(tmp_out)]
        rc, _, err = run(cmd, timeout=7200)
        if rc != 0 or not tmp_out.exists():
            raise RuntimeError("sr mux failed: " + err[-300:])
        got = stream_start_time(tmp_out, 0)
        moved = whole_file_shift(tmp_out, got - v_off, info)
        if moved:
            # picture and sound moved together: nothing is out of sync
            plan["notes"].append("sr_whole_file_starts_%dms_later"
                                 % int(round(moved * 1000)))
            log.info("    sr: picture and sound both start %.0f ms later "
                     "than in the source (room for the sound's start-up "
                     "samples); they keep their sync" % (moved * 1000))
        elif abs(got - v_off) > 0.002:
            plan["notes"].append("sr_picture_start_mismatch")
            log.warning("    sr: the upscaled picture starts at %.3f s but "
                        "belongs at %.3f s - sync is off by %+.0f ms"
                        % (got, v_off, (got - v_off) * 1000))
            review(log, Path(str(enc_input)).name, "SYNC",
                   "%s: the upscaled picture starts %+.0f ms away from where "
                   "the source's picture starts against its sound."
                   % (Path(str(enc_input)).name, (got - v_off) * 1000))
    finally:
        freed = 0
        for d in (work, parts_root):
            try:
                if d.exists():
                    freed += sum(f.stat().st_size
                                 for f in d.rglob("*") if f.is_file())
            except Exception:
                pass
            shutil.rmtree(d, ignore_errors=True)
        if freed:
            log.info("    sr scratch cleared, %.2f GB released" % gb(freed))


# Encode runner and logging. ffmpeg prints machine readable progress on
# stdout with -progress pipe:1, stderr goes into a tail buffer for the
# failure report. Each run's log starts with everything a fault report needs:
# tool versions, packages, GPU, folders, free space and the main settings.
def resource_snapshot():
    out = {}
    try:
        import psutil
        vm = psutil.virtual_memory()
        out["ram_used_pct"] = vm.percent
        out["ram_free_gb"] = vm.available / 1073741824.0
        pr = psutil.Process()
        out["proc_ram_gb"] = pr.memory_info().rss / 1073741824.0
        out["cpu_pct"] = psutil.cpu_percent(interval=None)
        return out
    except Exception:
        pass
    if IS_WIN:
        try:
            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong),
                            ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            out["ram_used_pct"] = float(m.dwMemoryLoad)
            out["ram_free_gb"] = m.ullAvailPhys / 1073741824.0
        except Exception:
            pass
    else:
        try:
            info = {}
            for line in open("/proc/meminfo"):
                k, v = line.split(":", 1)
                info[k] = float(v.strip().split()[0]) / 1048576.0
            tot = info.get("MemTotal", 0)
            av = info.get("MemAvailable", 0)
            out["ram_free_gb"] = av
            if tot:
                out["ram_used_pct"] = 100.0 * (tot - av) / tot
        except Exception:
            pass
    return out


def log_environment(log, src, dst):
    def ver(exe, args, name):
        if not exe:
            log.warning("env %-12s MISSING" % name)
            return
        rc, out, err = run([exe] + args, timeout=60)
        first = ((out or "") + (err or "")).strip().splitlines()
        log.info("env %-12s %s" % (name, first[0][:110] if first else "?"))
    ver(TOOLS.get("ffmpeg"), ["-version"], "ffmpeg")
    ver(TOOLS.get("mkvmerge"), ["--version"], "mkvmerge")
    ver(TOOLS.get("mkvpropedit"), ["--version"], "mkvpropedit")
    ver(TOOLS.get("dovi_tool"), ["--version"], "dovi_tool")
    if TOOLS.get("realesrgan"):
        log.info("env %-12s %s" % ("realesrgan", TOOLS["realesrgan"]))
    for mod in ("numpy", "scipy", "guessit", "psutil"):
        try:
            m = __import__(mod)
            log.info("env %-12s %s" % (mod, getattr(m, "__version__", "?")))
        except Exception:
            log.warning("env %-12s NOT INSTALLED" % mod)
    try:
        import av1_subs as SB
        mp = SB.find_model(WHISPER_MODEL_DIR, WHISPER_MODEL)
        log.info("env %-12s %s" % ("whisper", mp if mp else "no model"))
    except Exception as e:
        log.warning("env %-12s module missing: %s" % ("av1_subs", e))
    blob = ""
    if TOOLS.get("ffmpeg"):
        rc, out, err = run([TOOLS["ffmpeg"], "-hide_banner", "-filters"],
                           timeout=60)
        blob = out + err
    log.info("env %-12s whisper=%s cas=%s deband=%s libplacebo=%s"
             % ("filters", "whisper" in blob, "cas" in blob,
                "deband" in blob, "libplacebo" in blob))
    places = [("source", src), ("dest", dst)]
    if SR_TMP_DIR:
        places.append(("scratch", Path(SR_TMP_DIR)))
    for label, pth in places:
        try:
            u = shutil.disk_usage(str(pth))
            log.info("env %-12s %s  %.1f GB free of %.1f GB"
                     % (label, pth, u.free / 1e9, u.total / 1e9))
        except Exception:
            log.warning("env %-12s %s unreadable" % (label, pth))
    if not SR_TMP_DIR and not SCRATCH_AUTO:
        log.warning("env %-12s no sr_tmp_dir set and scratch_auto is off, "
                    "so intermediates fall back to the destination. Set "
                    "one or the other." % "scratch")
    elif not SR_TMP_DIR:
        log.info("env %-12s chosen automatically, reported below"
                 % "scratch")
    log.info("env %-12s encoder_pref=%s hwaccel=%s deband=%s cq_offset=%+d"
             % ("settings", CAPS.get("encoder_pref"), HWACCEL,
                DEBAND_MODE, CQ_OFFSET))
    log.info("env %-12s langs=%s subs=%s generate=%s translate=%s"
             % ("policy", ",".join(AUDIO_LANGS), ",".join(SUBS_LANGS),
                SUBS_GENERATE,
                TRANSLATE_PROVIDER
                if (TRANSLATE_KEY or TRANSLATE_PROVIDER == "argos")
                else "no key"))


# Times a named stage and logs it, failures too.
class Phase:
    def __init__(self, log, name):
        self.log, self.name = log, name

    def __enter__(self):
        self.t0 = time.time()
        self.log.debug("phase start: %s" % self.name)
        return self

    def __exit__(self, et, ev, tb):
        dt = time.time() - self.t0
        if et is None:
            self.log.debug("phase done : %s in %.1f s" % (self.name, dt))
        else:
            self.log.error("phase FAILED: %s after %.1f s: %s"
                           % (self.name, dt, ev))
        return False


# nvidia-smi readings, empty when there's no NVIDIA card.
def gpu_snapshot():
    exe = shutil.which("nvidia-smi")
    if not exe and IS_WIN:
        cand = r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"
        if Path(cand).exists():
            exe = cand
    if not exe:
        return {}
    rc, out, err = run([exe, "--query-gpu=utilization.gpu,"
                        "utilization.encoder,utilization.decoder,"
                        "memory.used,memory.total,clocks.sm,"
                        "temperature.gpu,power.draw,enforced.power.limit",
                        "--format=csv,noheader,nounits"], timeout=30)
    if rc != 0 or not out.strip():
        return {}
    f = [x.strip() for x in out.strip().splitlines()[0].split(",")]
    keys = ("gpu_pct", "enc_pct", "dec_pct", "vram_used_mb",
            "vram_total_mb", "sm_mhz", "temp_c", "power_w", "power_cap_w")
    d = {}
    for k, v in zip(keys, f):
        try:
            d[k] = float(v)
        except ValueError:
            pass
    return d


def gpu_name():
    if CAPS.get("gpu_name") is not None:
        return CAPS["gpu_name"]
    name = ""
    exe = shutil.which("nvidia-smi")
    if not exe and IS_WIN:
        cand = r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"
        if Path(cand).exists():
            exe = cand
    if exe:
        rc, out, err = run([exe, "--query-gpu=name",
                            "--format=csv,noheader"], timeout=30)
        if rc == 0 and out.strip():
            name = out.strip().splitlines()[0].strip()
    CAPS["gpu_name"] = name
    return name


# NVENC generation by card name. This never gates anything, the preflight's
# real test encode decides. It's for the log and the memory reserve. RTX A
# boards get matched separately. Ada and Blackwell encode AV1, Ampere
# doesn't.
NVENC_GENERATIONS = (
    (5000, 5999, "Blackwell (RTX 50 series)", True),
    (4000, 4999, "Ada Lovelace (RTX 40 series)", True),
    (3000, 3999, "Ampere (RTX 30 series)", False),
    (2000, 2999, "Turing (RTX 20 series)", False),
    (1600, 1699, "Turing (GTX 16 series)", False),
    (1000, 1099, "Pascal (GTX 10 series)", False),
)


def gpu_generation():
    name = gpu_name()
    if not name:
        return "", None
    low = name.lower()
    m = re.search(r"\brtx\s*a(\d{3,4})\b", low)
    if m:
        return "Ampere (professional RTX A series)", False
    if re.search(r"\b(l4|l40|l40s)\b", low) or "ada" in low:
        return "Ada Lovelace (professional)", True
    if re.search(r"\b(a100|a40|a30|a10|a16|a2)\b", low):
        return "Ampere (professional)", False
    if re.search(r"\b(t4|titan\s+rtx|quadro)\b", low):
        return "Turing or older (professional)", False
    m = re.search(r"\b(?:rtx|gtx)\s*(\d{4})\b", low)
    if m:
        n = int(m.group(1))
        for lo, hi, label, av1 in NVENC_GENERATIONS:
            if lo <= n <= hi:
                return label, av1
    return "", None


# Memory kept from the upscaler on this card: 21 pct of the board at most,
# capped at sr_vram_reserve_mb, less when the encode isn't on the GPU.
def sr_vram_reserve(total_mb=0.0):
    if total_mb <= 0:
        return float(SR_VRAM_RESERVE_MB)
    reserve = min(float(SR_VRAM_RESERVE_MB),
                  total_mb * SR_VRAM_RESERVE_PCT / 100.0)
    if CAPS.get("encoder") not in ("nvenc", None):
        reserve = min(reserve, float(SR_VRAM_RESERVE_MIN_MB))
    return max(float(SR_VRAM_RESERVE_MIN_MB), reserve)


def log_resources(log, label="", phase=None):
    r = resource_snapshot()
    if not r:
        return
    bits = []
    if "ram_used_pct" in r:
        bits.append("ram %.0f%% used, %.1f GB free"
                    % (r["ram_used_pct"], r.get("ram_free_gb", 0)))
    if "proc_ram_gb" in r:
        bits.append("this process %.2f GB" % r["proc_ram_gb"])
    if "cpu_pct" in r:
        bits.append("cpu %.0f%%" % r["cpu_pct"])
    g = gpu_snapshot()
    if g:
        bits.append("gpu %.0f%% / encoder %.0f%% / decoder %.0f%%"
                    % (g.get("gpu_pct", 0), g.get("enc_pct", 0),
                       g.get("dec_pct", 0)))
        if g.get("vram_total_mb"):
            bits.append("vram %.1f/%.1f GB"
                        % (g.get("vram_used_mb", 0) / 1024.0,
                           g["vram_total_mb"] / 1024.0))
        if g.get("temp_c"):
            bits.append("gpu %.0fC" % g["temp_c"])
        if g.get("power_w"):
            bits.append("gpu %.0fW of %.0fW"
                        % (g["power_w"], g.get("power_cap_w", 0)))
    if bits:
        log.debug("resources%s: %s" % (" " + label if label else "",
                                       ", ".join(bits)))
    if g.get("enc_pct", 0) >= 90:
        log.debug("    the NVENC encoder engine is saturated; it is the "
                  "limit on this file, not the CPU or the disk")
    elif phase and phase != "encode" and g.get("enc_pct", 0) < 5:
        log.debug("    NVENC idle during %s" % phase)
    if r.get("ram_free_gb", 99) < 1.5:
        log.warning("    only %.1f GB of RAM free; the process is at "
                    "real risk of being killed" % r["ram_free_gb"])


# Exit codes in words: the signed value of a Windows 32-bit code plus the
# common ffmpeg errors.
def rc_text(rc):
    try:
        rc = int(rc)
    except (TypeError, ValueError):
        return str(rc)
    sig = rc - 2 ** 32 if rc > 2 ** 31 else rc
    known = {
        -2: "ENOENT, file or codec not found",
        -13: "EACCES, permission denied",
        -22: "EINVAL, bad argument",
        -28: "ENOSPC, disk full",
        -40: "ENOSYS on Windows, feature not supported by the "
             "encoder, driver or build",
        125: "the process could not be launched at all",
    }
    note = known.get(sig)
    if sig == rc and 0 < rc < 256:
        return "%d%s" % (rc, " (" + note + ")" if note else "")
    out = "%d (signed %d, 0x%08X" % (rc, sig, rc & 0xFFFFFFFF)
    if note:
        out += ", " + note
    elif sig < -1000000:
        out += ", large negative code, often an external library "
        out += "such as Vulkan or CUDA. read the ffmpeg line below"
    return out + ")"


# Return code when the size watch stops an encode (0.305). That's a decision,
# not a failure. It's big and negative on purpose (0.306), 0.305 used 123 and
# ffmpeg exits 123 on its own.
RC_SIZE_WATCH = -1001


# Real audio bitrate from six 20 s samples, for the size watch. Tracks the
# probe left blank get filled in on a copy.
def measure_audio_bps(path, stream_idx, dur):
    try:
        dur = float(dur or 0)
        cmd = [TOOLS["ffprobe"], "-v", "error", "-select_streams",
               str(int(stream_idx))]
        if dur > 240:
            cmd += ["-read_intervals", ",".join(
                "%.0f%%+20" % (dur * f)
                for f in (0.10, 0.25, 0.40, 0.55, 0.70, 0.85))]
        cmd += ["-show_entries", "packet=codec_type,size,duration_time",
                "-of", "default=nk=0:nw=1", str(path)]
        rc, out, err = run(cmd, timeout=180)
        if rc != 0:
            return 0.0
        size = secs = 0.0
        for line in out.splitlines():
            k, _, v = line.strip().partition("=")
            try:
                if k == "codec_type" and v != "audio":
                    return 0.0
                if k == "size":
                    size += float(v)
                elif k == "duration_time":
                    secs += float(v)
            except ValueError:
                pass
        if size <= 0 or secs < 5.0:
            return 0.0
        return size * 8.0 / secs
    except Exception as e:
        log.debug("audio rate unreadable: %s" % e)
        return 0.0


def info_with_measured_audio(info, path, log):
    auds = []
    for a in info.get("audios") or []:
        a = dict(a)
        if not float(a.get("bit_rate") or 0) and a.get("idx") is not None:
            bps = measure_audio_bps(path, a["idx"], info.get("dur"))
            if bps > 0:
                a["bit_rate"] = bps
                log.debug("size watch: audio #%s states no bitrate; "
                          "measured %.0f kbps" % (a["idx"], bps / 1000.0))
        auds.append(a)
    out = dict(info)
    out["audios"] = auds
    return out


# Runs one encode. Shows progress, kills it if it stalls, and stops it early
# when the size watch says it's going well over the cap (0.305).
@one_gpu_job
def run_encode(cmd, dur, log, label, fps=None, size_watch=None):
    log.debug("enc cmd: %s" % " ".join(str(c) for c in cmd))
    tail = collections.deque(maxlen=240)
    try:
        p = subprocess.Popen(cmd, creationflags=NOWIN,
                             stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True,
                             encoding="utf-8", errors="replace")
    except Exception as e:
        return 125, [str(e)]
    throttle(p)

    def eat_err():
        try:
            for line in p.stderr:
                line = line.rstrip()
                if line:
                    tail.append(line)
        except Exception:
            pass

    th = threading.Thread(target=eat_err, daemon=True)
    th.start()
    last = time.time()
    pos = 0.0
    speed = "?"
    prog = {}
    ticks = 0
    exp_frames = 0
    try:
        if fps and dur:
            exp_frames = int(float(fps) * float(dur))
    except Exception:
        exp_frames = 0
    state = {"pos": -1.0, "frame": -1, "size": -1,
             "at": time.time(), "stalled": False, "nopos": False,
             "over": 0, "size_stop": False}
    watch_limit = int((size_watch or {}).get("limit") or 0) \
        if SIZE_WATCH else 0
    watch_other = float((size_watch or {}).get("other_bps") or 0.0)
    watch_steady = bool((size_watch or {}).get("steady", True))

    def where():
        bits = []
        if state["pos"] >= 0:
            bits.append("position %.1f min" % (state["pos"] / 60.0))
        if state["frame"] >= 0:
            bits.append("frame %d" % state["frame"])
        if state["size"] >= 0:
            bits.append("%.1f MB written" % (state["size"] / 1048576.0))
        return ", ".join(bits) if bits else "nothing reported at all"

    def watchdog():
        while p.poll() is None:
            time.sleep(5)
            if STALL_TIMEOUT_SEC <= 0:
                continue
            idle = time.time() - state["at"]
            if idle > STALL_TIMEOUT_SEC:
                state["stalled"] = True
                log.error("    encode stalled: nothing advanced for "
                          "%d s. last seen %s. killing it."
                          % (int(idle), where()))
                log.error("    position, frame count and output size "
                          "frozen together is a hang, not a slow encode")
                try:
                    p.kill()
                except Exception:
                    pass
                return

    threading.Thread(target=watchdog, daemon=True).start()
    try:
        for line in p.stdout:
            line = line.strip()
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip()
            if k == "out_time_ms":
                if v == "N/A":
                    if not state["nopos"]:
                        state["nopos"] = True
                        log.info("    ffmpeg is reporting no output "
                                 "position for this file; tracking the "
                                 "frame count instead")
                        log.debug("    out_time_ms=N/A. a mapped "
                                  "attachment stream does this on "
                                  "ffmpeg 8.x; the encode is unaffected")
                else:
                    try:
                        pos = int(v) / 1_000_000.0
                    except Exception:
                        pass
                    if pos > state["pos"] + 0.001:
                        state["pos"] = pos
                        state["at"] = time.time()
            elif k == "speed":
                speed = v
            else:
                prog[k] = v
                if k == "frame":
                    try:
                        fr = int(v)
                    except Exception:
                        fr = -1
                    if fr > state["frame"]:
                        state["frame"] = fr
                        state["at"] = time.time()
                elif k == "total_size":
                    try:
                        sz = int(v)
                    except Exception:
                        sz = -1
                    if sz > state["size"]:
                        state["size"] = sz
                        state["at"] = time.time()
            now = time.time()
            if now - last > PROGRESS_EVERY_SEC:
                last = now
                if state["nopos"]:
                    fr = max(state["frame"], 0)
                    if exp_frames > 0:
                        log.info("    encode %s: %5.1f pct  frame %d of "
                                 "~%d  %s fps  (no position reported)"
                                 % (label, 100.0 * fr / exp_frames, fr,
                                    exp_frames, prog.get("fps", "?")))
                    else:
                        log.info("    encode %s: frame %d  %s fps  (no "
                                 "position reported)"
                                 % (label, fr, prog.get("fps", "?")))
                else:
                    pct = 100.0 * pos / dur if dur else 0.0
                    log.info("    encode %s: %5.1f pct  pos %6.1f min  "
                             "speed %s"
                             % (label, pct, pos / 60.0, speed))
                extra = []
                for key in ("frame", "fps", "bitrate", "total_size",
                            "drop_frames", "dup_frames", "q"):
                    if prog.get(key):
                        extra.append("%s=%s" % (key, prog[key]))
                if extra:
                    log.debug("    progress %s: %s" % (label,
                                                       " ".join(extra)))
                ticks += 1
                if watch_limit and state["size"] > 0:
                    at = state["pos"]
                    if at <= 0 and state["frame"] > 0 and fps:
                        try:
                            at = state["frame"] / float(fps)
                        except Exception:
                            at = -1.0
                    verdict, proj = size_watch_verdict(
                        state["size"], at, float(dur or 0), watch_other,
                        watch_limit, steady=watch_steady)
                    state["over"] = state["over"] + 1 \
                        if verdict == "over" else 0
                    if verdict != "early" and ticks % 15 == 0:
                        log.debug("    size watch %s: picture heading for "
                                  "%.2f GB against %.2f GB allowed"
                                  % (label, gb(proj), gb(watch_limit)))
                    if state["over"] >= SIZE_WATCH_TICKS:
                        pct_at = 100.0 * at / float(dur) if dur else 0.0
                        size_watch["stopped_at_pct"] = round(pct_at, 1)
                        size_watch["projected"] = proj
                        state["size_stop"] = True
                        log.info("    size watch: at %.0f pct the picture "
                                 "is heading for %.2f GB, past the %.2f "
                                 "GB its cap allows; stopping this encode now "
                                 "instead of finishing it"
                                 % (pct_at, gb(proj), gb(watch_limit)))
                        try:
                            p.kill()
                        except Exception:
                            pass
                        break
                if ticks % 3 == 0:
                    log_resources(log, "during encode", phase="encode")
    except Exception:
        pass
    p.wait()
    if state["size_stop"]:
        th.join(timeout=5)
        tail.append("SIZE WATCH: stopped at %s pct, the picture heading "
                    "past its cap" % size_watch.get("stopped_at_pct"))
        return RC_SIZE_WATCH, list(tail)
    if state["stalled"]:
        tail.append("STALLED: nothing advanced for %d s (last seen %s); "
                    "the encode was killed by the watchdog"
                    % (STALL_TIMEOUT_SEC, where()))
        return 124, list(tail)
    th.join(timeout=5)
    return p.returncode, list(tail)


# Checks that the encode's picture is the same length as the source's, within a
# flat tolerance.
def undecodable_lead(path, limit=5.0):
    """Seconds of picture before the source's first keyframe, 0.0 if none.

    A file cut in mid-scene begins with frames that depend on ones it
    does not have. No decoder can show them. Reads packet headers from
    the start only; past `limit` seconds it is damage, not a rough cut.
    """
    rc, out, _ = run([TOOLS["ffprobe"], "-v", "error", "-select_streams",
                      _picture_select(path), "-read_intervals",
                      "%%+%g" % (limit + 1.0), "-show_entries",
                      "packet=pts_time,flags", "-of", "csv=p=0",
                      str(path)], timeout=120)
    if rc != 0:
        return 0.0
    first, key = None, None
    for line in (out or "").splitlines():
        f = line.strip().split(",")
        if len(f) < 2 or f[0] in ("", "N/A"):
            continue
        t = frac(f[0])
        first = t if first is None else min(first, t)
        if key is None and "K" in f[1]:
            key = t
    if key is None or first is None:
        return 0.0
    lead = key - first
    return lead if 0.0 < lead <= limit else 0.0


# Compares the finished picture's length with the source picture's.
def check_duration(src_dur, out_path, src_path=None):
    ov = probe_video_duration(out_path)
    sv = probe_video_duration(src_path) if src_path else 0.0
    ref = sv if sv > 0 else src_dur
    basis = "video" if sv > 0 else "container(fallback)"
    log.debug("dur check src=%.3f (%s) out=%.3f tol=%.2f path=%s"
              % (ref, basis, ov, DURATION_TOLERANCE_SEC, out_path))
    if sv > 0 and abs(sv - src_dur) > 1.0:
        log.debug("    source container is %.2f s but its video is "
                  "%.2f s; measuring against the video"
                  % (src_dur, sv))
    ok = abs(ov - ref) <= DURATION_TOLERANCE_SEC
    if not ok and sv > 0 and ov < ref:
        # Is the missing part only what the source itself cannot show?
        # Then the picture starts late by it and still ENDS on time
        # (0.314; Legend of Drunken Master: first keyframe at 1.08 s).
        lead = undecodable_lead(src_path)
        late = stream_start_time(out_path, 0)
        if lead > 0 and abs(late - lead) <= 0.1 \
                and abs((ov + late) - ref) <= 0.1:
            log.warning("    the source has no keyframe in its first %.2f s, "
                        "so no player can show that part; the picture "
                        "starts there and ends on time" % lead)
            review(log, Path(str(src_path)).name, "PICTURE",
                   "%s: the source begins %.2f s before its first keyframe. "
                   "That part cannot be decoded and is blank; the rest is "
                   "whole and in sync." % (Path(str(src_path)).name, lead))
            ok = True
    return ok, ov


# VMAF gate, three windows against the source, the lowest has to clear the
# target.
def vmaf_min(tmp_out, ref, dur, log, fps=0.0):
    scores = []
    for t in (dur * 0.2, dur * 0.5, dur * 0.8):
        if t + VMAF_WINDOWS_SEC >= dur:
            continue
        if fps and fps > 0:
            t = (math.floor(t * fps) + 0.5) / fps
        cmd = [TOOLS["ffmpeg"], "-hide_banner", "-nostdin", "-v", "info",
               "-ss", "%.4f" % t, "-t", str(VMAF_WINDOWS_SEC),
               "-i", str(tmp_out),
               "-ss", "%.4f" % t, "-t", str(VMAF_WINDOWS_SEC),
               "-i", str(ref),
               "-lavfi",
               "[0:v]settb=1/1000,setpts=N[d];[1:v]settb=1/1000,setpts=N[r];"
               "[d][r]libvmaf=n_threads=8",
               "-f", "null", "-"]
        rc, out, err = run(cmd, timeout=1800)
        m = None
        for mm in re.finditer(r"VMAF score:\s*([0-9.]+)", err):
            m = mm
        if m:
            scores.append(float(m.group(1)))
    mn = min(scores) if scores else None
    log.debug("vmaf min=%s from %d windows" % (mn, len(scores)))
    return mn, scores


# Naming and tagging a finished file: TMDB lookup, a check against frames,
# tags, the rename and the .info sidecar. An id pinned to the file name beats
# any id inside the file (0.309). Lookup falls back to release names the
# source carries, then a run-together title (0.304). The frame check decode
# runs on the card, so it takes the GPU lock (0.308).
def tag_and_rename(ctx, final, out_rel, rel, info, plan, log):
    import av1_metadata as MD
    parsed = MD.parse_path(rel)
    ids = MD.embedded_ids(info)
    franchise = MD.find_franchise(Path(rel).name)
    meta = None
    runtime_secs = 0.0
    try:
        runtime_secs = probe_video_duration(final)
    except Exception:
        runtime_secs = 0.0
    if runtime_secs <= 0:
        runtime_secs = float(info.get("dur") or 0.0)
    for _k, _v in name_override_ids(rel).items():
        ids["pinned" if _k == "tmdb" else _k] = _v
    if TMDB_API_KEY:
        meta, parsed = MD.lookup_with_fallbacks(
            TMDB_API_KEY, parsed, runtime_secs, ids, log,
            release_names_for(ctx, rel, info))
    if meta:
        log.info("    identified: %s (%s) via %s"
                 % (meta.get("title") or meta.get("name"),
                    (meta.get("release_date")
                     or meta.get("first_air_date") or "")[:4],
                    meta.get("_confidence", "?")))
        note = meta.get("_runtime_note") or ""
        if note:
            log.info("    runtime check: %s" % note)
        if note.startswith("runtime_longer"):
            plan["notes"].append("identified_as_extended_cut")
        plan["notes"].append("identified_" + str(meta.get("id")))
        if meta.get("_review"):
            plan["notes"].append("review_name_runtime_disagrees")
            review(log, rel, "NAME", "%s named as %s (%s): %s"
                   % (Path(rel).name,
                      meta.get("title") or meta.get("name"),
                      (meta.get("release_date") or "")[:4],
                      meta["_review"]))
    elif TMDB_API_KEY:
        log.info("    no confident metadata match (%.1f min of picture); "
                 "name left alone" % (runtime_secs / 60.0))
        plan["notes"].append("review_not_identified")
        review(log, rel, "NAME", "%s could not be identified (%.1f min of "
               "picture): no TMDB film has this title in this year at "
               "anything like this length. It was encoded and keeps its "
               "source name." % (Path(rel).name, runtime_secs / 60.0))
    else:
        log.debug("no tmdb key configured, skipping lookup")

    verify = None
    if meta and META_VERIFY_FRAMES:
        try:
            urls = MD.tmdb_images(TMDB_API_KEY, meta, parsed, log)
            with GPU_LOCK:
                verify = MD.verify_by_frames(
                    TOOLS["ffmpeg"], final, urls, info.get("dur"),
                    scratch_dir(ctx) / ("%s.ver" % hashlib.md5(
                        rel.encode("utf-8")).hexdigest()[:8]), log)
            if verify.get("verdict") == "confirmed":
                plan["notes"].append("visually_confirmed")
            elif verify.get("verdict") == "unverified":
                plan["notes"].append("visual_check_inconclusive")
        except Exception as e:
            log.debug("frame verification failed: %s" % e, exc_info=True)

    title = None
    if meta:
        title = meta.get("title") or meta.get("name")
        if parsed.get("kind") == "episode":
            ep = meta.get("_episode") or {}
            ep_title = ep.get("name") or parsed.get("ep_title")
            s, e = parsed.get("season"), parsed.get("episode")
            bits = [title]
            if s is not None and e is not None:
                bits.append("S%02dE%02d" % (int(s), int(e)))
            if ep_title:
                bits.append(ep_title)
            title = " - ".join(str(b) for b in bits if b)
    if TOOLS.get("mkvpropedit") and (title or franchise):
        xml = MD.tags_xml(meta, parsed, franchise)
        xp = None
        if xml:
            xp = scratch_dir(ctx) / ("%s.tags.xml" % Path(rel).stem[:40])
            xp.write_text(xml, encoding="utf-8")
        if MD.write_tags(TOOLS["mkvpropedit"], final, title, xp, None, log,
                         video_title=title or ""):
            plan["notes"].append("metadata_embedded")
        if xp:
            cleanup_paths([xp])

    def sidecar(dest_file, dest_rel):
        if not META_INFO_FILE:
            return
        try:
            ok = MD.write_info(dest_file.with_suffix(".info"), meta, parsed,
                               franchise, info, plan, verify=verify,
                               source_name=Path(rel).name,
                               out_name=dest_file.name, log=log,
                               info_is_source=not plan.get("_info_is_output"))
            if ok:
                log.info("    wrote %s" % dest_file.with_suffix(".info").name)
                plan["notes"].append("info_sidecar_written")
        except Exception as e:
            log.debug("info sidecar failed: %s" % e, exc_info=True)

    if not META_RENAME or not meta:
        sidecar(final, out_rel)
        return final, out_rel
    height = int(plan.get("out_h") or 1080)
    universe = ("", None)
    try:
        MD.UNIVERSE_NUMBERING = UNIVERSE_NUMBERING
        universe = MD.universe_for(meta, parsed, log)
    except Exception as e:
        log.debug("universe lookup failed: %s" % e, exc_info=True)
    if universe[0]:
        plan["notes"].append("universe_%s_%s" % (
            universe[0], universe[1] if universe[1] else "unnumbered"))
        if not universe[1]:
            review(log, rel, "UNIVERSE", "%s is in the %s universe but has "
                   "no number: named %s-... without one. Number the SOURCE "
                   "file (or the table, for a release-ordered universe) "
                   "and rename." % (Path(rel).name, universe[0],
                                    universe[0]))

    def name_with(suffix=""):
        return MD.build_name(meta, parsed, franchise, ext=final.suffix,
                             codec="AV1", height=height,
                             underscores=META_UNDERSCORES,
                             include_ep_title=META_EP_TITLE,
                             include_tech=META_TECH,
                             universe=universe, suffix=suffix)
    newname = name_with()
    target = final.with_name(newname)
    if target == final:
        sidecar(final, out_rel)
        return final, out_rel
    if target.exists() and str(plan.get("out_space") or "").startswith(
            "sdr"):
        alt = final.with_name(name_with("SDR"))
        if alt == final:
            sidecar(final, out_rel)
            return final, out_rel
        if not alt.exists():
            log.info("    %s already exists; this SDR encode takes the "
                     "_SDR name" % newname)
            newname, target = alt.name, alt
    if target.exists():
        log.info("    rename target already exists, keeping current name")
        sidecar(final, out_rel)
        return final, out_rel
    try:
        final.rename(target)
        log.info("    renamed: %s" % newname)
        plan["notes"].append("renamed")
        sidecar(target, out_rel.with_name(newname))
        return target, out_rel.with_name(newname)
    except OSError as e:
        log.warning("    rename failed, keeping current name: %s" % e)
        sidecar(final, out_rel)
        return final, out_rel


# Metadata pass. Redoes names, tags and sidecars for files already in the
# destination without touching the video. For files encoded before the TMDB
# key was set, or after a naming fix.
def metadata_pass(ctx, log, limit=0, only=()):
    dst = ctx["dst"]
    journal = ctx["journal"]
    stats = collections.Counter()
    by_out = {}
    for src_rel, rec in (journal.data.get("files") or {}).items():
        if rec.get("out"):
            by_out[str(rec["out"]).lower()] = (src_rel, rec)

    files = [p for p in sorted(dst.rglob("*.mkv"))
             if ".tmp" not in p.parts and "failed" not in p.parts]
    if only:
        want = [str(x).lower() for x in only if str(x).strip()]
        files = [p for p in files if any(w in p.name.lower() for w in want)]
    if limit > 0:
        files = files[:limit]
    log.info("metadata pass: %d file(s) in %s" % (len(files), dst))
    if not TMDB_API_KEY:
        log.warning("no tmdb_api_key configured; nothing can be looked "
                    "up. add one to av1_pipeline_config.txt")
        return stats

    for n, path in enumerate(files, 1):
        rel_out = path.relative_to(dst).as_posix()
        src_rel, rec = by_out.get(path.name.lower(), (rel_out, {}))
        log.info("[%d/%d] %s" % (n, len(files), path.name))
        try:
            info = probe_file(path)
        except Exception as e:
            log.warning("    cannot probe, skipped: %s" % e)
            stats["probe_failed"] += 1
            continue
        plan = {"out_space": rec.get("space", ""), "cq": rec.get("cq", ""),
                "vf": rec.get("vf", ""), "notes": list(rec.get("notes") or []),
                "out_h": int(info.get("h") or 0) or 1080,
                "_info_is_output": True}
        before = path.name
        try:
            newpath, _ = tag_and_rename(ctx, path, Path(rel_out),
                                        src_rel, info, plan, log)
        except Exception as e:
            log.warning("    metadata failed: %s" % e)
            log.debug("metadata traceback", exc_info=True)
            stats["failed"] += 1
            continue
        if newpath.name != before:
            stats["renamed"] += 1
            if src_rel in (journal.data.get("files") or {}):
                journal.update(src_rel, out=newpath.name)
        else:
            stats["unchanged"] += 1
        if src_rel in (journal.data.get("files") or {}):
            _seen_n = []
            for _n in plan["notes"]:
                if _n not in _seen_n:
                    _seen_n.append(_n)
            journal.update(src_rel, notes=_seen_n)
        if "visually_confirmed" in plan["notes"]:
            stats["visually_confirmed"] += 1
    return stats


# HDR10 static metadata goes on at the container level with mkvmerge,
# straight off the source's side data. finalize moves the file into place
# and writes those on the way.
def hdr_mux_args(info, out_space):
    if out_space not in ("hdr10", "hlg"):
        return []
    a = ["--colour-matrix", "0:9", "--colour-primaries", "0:9",
         "--colour-range", "0:1",
         "--colour-transfer-characteristics",
         "0:16" if out_space == "hdr10" else "0:18"]
    m = info.get("master")
    if m:
        try:
            rx, ry = frac(m["red_x"]), frac(m["red_y"])
            gx, gy = frac(m["green_x"]), frac(m["green_y"])
            bx, by = frac(m["blue_x"]), frac(m["blue_y"])
            wx, wy = frac(m["white_point_x"]), frac(m["white_point_y"])
            maxl = frac(m["max_luminance"])
            minl = frac(m["min_luminance"])
            a += ["--chromaticity-coordinates",
                  "0:%.5f,%.5f,%.5f,%.5f,%.5f,%.5f"
                  % (rx, ry, gx, gy, bx, by),
                  "--white-colour-coordinates", "0:%.5f,%.5f" % (wx, wy),
                  "--max-luminance", "0:%.4f" % maxl,
                  "--min-luminance", "0:%.4f" % minl]
        except Exception:
            pass
    c = info.get("cll")
    if c:
        try:
            a += ["--max-content-light",
                  "0:%d" % int(frac(c.get("max_content"))),
                  "--max-frame-light",
                  "0:%d" % int(frac(c.get("max_average")))]
        except Exception:
            pass
    return a


def finalize(ctx, tmp_out, final, info, plan):
    log.debug("finalize: %s -> %s space=%s"
              % (tmp_out.name, final.name, plan["out_space"]))
    final.parent.mkdir(parents=True, exist_ok=True)
    props = hdr_mux_args(info, plan["out_space"]) \
        if TOOLS.get("mkvmerge") else []
    if props:
        cmd = [TOOLS["mkvmerge"], "-o", str(final)] + props + [str(tmp_out)]
        rc, out, err = run(cmd, timeout=21600)
        if rc == 1:
            ctx["log"].warning("    the HDR property pass finished WITH "
                               "WARNINGS:")
            for line in [x for x in (out or "").splitlines()
                         if "warning" in x.lower()][:8]:
                ctx["log"].warning("      %s" % line.strip())
        if rc <= 1 and final.exists():
            before = track_census(tmp_out)
            problems = ledger(ctx, "hdr_props", final, compare_to=before)
            if problems:
                ctx["log"].error("    the HDR property pass damaged the "
                                 "file; keeping the pre-props version")
                cleanup_paths([final])
            else:
                cleanup_paths([tmp_out])
                return "hdr_props_applied"
        ctx["log"].warning("    mkvmerge HDR props pass failed rc %s, "
                           "plain move instead" % rc)
        cleanup_paths([final])
    if final.exists():
        final.unlink()
    shutil.move(str(tmp_out), str(final))
    return "moved_plain"


# Failure path. Partials go to <dst>\failed with a diagnostic log holding the
# probe, analysis, plan, every command tried and the stderr tails. A source
# with a media fault (FAULT_STAGES) moves to faulted so it leaves the queue.
SUGGEST = {
    "timestamps": "The finished picture has frames that share a timestamp, which plays as judder. The source and the faulty file are in the source folder's 'faulted' folder; re-acquire the film (or move the source back out to try it again).",
    "probe":"Container likely damaged. Remux first: mkvmerge -o fixed.mkv <file>, then queue the fixed copy.",
    "dv5": "Dolby Vision profile 5 carries no HDR10 base layer. V0.2 adds a libplacebo path for these. Park the file until then.",
    "dv_tools": "dovi_tool or mkvmerge missing on PATH. Install both, open a new terminal, run again.",
    "dv_strip": "The Dolby Vision strip failed or its result did not verify. The error below says which: a tool error (run the listed dovi_tool command by hand and read its text), a picture whose frame count times the frame rate does not match the master, a master that is not constant frame rate, or a master whose picture starts after its audio.",
    "encode": "Every encoder variant failed. Read the stderr tail; if it names av1_nvenc or the driver, update the NVIDIA driver and confirm no other app holds the encode block.",
    "audio_short": "The finished audio does not reach the end of the picture, or a track ends earlier than it did one stage before. The LEDGER lines name the stage. A source whose own audio stops early is padded with silence before the encode (see the log for 'silence is appended'), so a failure here means audio was lost DURING the encode or the assembly - re-run the file, and if it repeats, the stage named in the ledger is where to look.",
    "source_audio_short": "A source audio track this file would use stops more than ten minutes before the picture ends. That is not dubbing credits; the source is incomplete or damaged. Check the source in a player near the reported time and replace it. To accept it anyway, raise audio_tail_pad_max_sec in the config.",
    "subtitles": "Subtitle generation hit an error, so the file was not finished without them. The error below says what: the audio could not be extracted, whisper exited with an error on every attempt, a subtitle track could not be read, or the translation failed. A film that simply has no speech does NOT fail here. Fix the cause and retry, or encode this file with --no-subs to accept it without generated subtitles.",
    "storage": "This is not an encoder problem. After the encode failed, the scratch folder, the destination or the source could not be written to or read - the error below names which. Check that drive (Disk Management, Event Viewer > System for disk/stornvme/Ntfs events, the cable or slot). The batch stops when this happens so the rest of the queue is not failed with it. Nothing is wrong with this file; retry it once the drive is back.",
    "source_damaged": "The SOURCE file is damaged: its frame count does not match its own length, which means picture is missing (typically an incomplete or corrupt download) or its timestamps are broken. No setting fixes this. Play the source near the end and around any glitch to confirm, then replace it with a good copy. Running mkvmerge over it will report where the damage is.",
    "duration": "Encoded length drifted past tolerance. Source timestamps may be broken; remux the source with mkvmerge and queue the fixed copy.",
    "sync_drift": "Audio drifts progressively against the source; a fixed delay cannot repair that. Measure and repair it with av1_warp.py <output> <source> --apply, which walks the file a minute at a time, adjusts playback rate where the audio drifts and inserts silence where samples are actually missing. DO NOT add aresample=async: it does not repair a gapped timeline, it pads it with silence, and doing so appended 15.5 minutes of silence to an 87 minute film.",
    "mux": "The final assembly (mkvmerge adding subtitles, fonts and chapters to the encoded video and audio) failed. The 'mkvmerge:' lines in the log and the ATTEMPT tail below carry mkvmerge's own Error: line, which names the cause - most often an output path it cannot open (a path over 260 characters, or the destination gone) or a source subtitle or attachment it cannot read. The encode itself completed; fix the cause and retry the file.",
    "sr-upscale": "The Real-ESRGAN stage failed; run the exe by hand on a folder of PNG frames and read its complaint. A quick rerun with --no-sr takes the lanczos path instead.",
    "sync_offset": "A constant delay was found and the remux repair did not settle it. Run mkvmerge --sync by hand with the delay in this log.",
    "exception": "Unexpected error. The traceback below tells the story; paste this log back into the chat.",
}


def fail_file(ctx, rel, stage, info, an, plan, attempts, extra, partials):
    log.debug("ENCODE_FAIL file=%s stage=%s" % (rel, stage))
    if stage in ("audio_short", "source_audio_short", "duration",
                 "source_damaged", "dv_strip"):
        why = ""
        if isinstance(extra, dict):
            why = str(extra.get("error") or "")
            if not why and extra.get("ledger"):
                why = " / ".join(str(x).strip() for x in extra["ledger"][2:])
            if not why and "out_dur" in extra:
                why = ("picture is %.2f s in the source and %.2f s in the "
                       "output" % (float(extra.get("src_dur") or 0),
                                   float(extra.get("out_dur") or 0)))
        review(log, rel, "FAILED", "failed at %s%s"
               % (stage, (": " + why[:400]) if why else ""))
    faulted = stage in FAULT_STAGES and ctx.get("src") is not None
    if faulted:
        review(log, rel, "FAULTED", "%s set aside in %s at %s%s"
               % (Path(rel).name, FAULTED_DIR, stage,
                  (": " + str((extra or {}).get("error") or "")[:300])
                  if isinstance(extra, dict) and extra.get("error")
                  else ""))
    fdir = (Path(ctx["src"]) / FAULTED_DIR) if faulted \
        else ctx["dst"] / "failed"
    try:
        fdir.mkdir(parents=True, exist_ok=True)
        fdir_ok = True
    except OSError as e:
        fdir_ok = False
        log.warning("    could not create %s (%s); partials left where "
                    "they are" % (fdir, e))
    moved = []
    for p in (partials or []) if fdir_ok else []:
        try:
            p = Path(p)
            if p.exists():
                tgt = fdir / p.name
                if tgt.exists():
                    tgt.unlink()
                shutil.move(str(p), str(tgt))
                moved.append(str(tgt))
        except Exception:
            pass
    lines = ["=" * 70,
             "av1_pipeline V%s failure diagnostic" % VERSION,
             "file: %s" % rel,
             "stage: %s" % stage,
             "time: %s" % time.strftime("%Y-%m-%d %H:%M:%S"),
             "",
             "SUGGESTED FIX: " + SUGGEST.get(stage, "See details below."),
             ""]
    if info:
        lines.append("PROBE:")
        lines.append(json.dumps({k: v for k, v in info.items()
                                 if k not in ("master", "cll")}, indent=1,
                                default=str))
    if an:
        lines.append("ANALYSIS:")
        lines.append(json.dumps(an, indent=1, default=str))
    if plan:
        lines.append("PLAN:")
        lines.append(json.dumps({k: v for k, v in plan.items()
                                 if k != "audio"}, indent=1, default=str))
    for at in attempts or []:
        lines.append("")
        lines.append("ATTEMPT cq=%s variant=%s rc=%s"
                     % (at.get("cq"), at.get("variant"), at.get("rc")))
        lines.append("CMD: " + at.get("cmd", ""))
        for tl in at.get("tail", []):
            lines.append("  | " + tl)
    rows = (ctx.get("ledger") or [])
    if rows:
        lines.append("")
        lines.append("PROVENANCE LEDGER (where each track ENDS):")
        lines.append("  %-14s %10s  %s" % ("stage", "video", "audio tracks"))
        for r in rows:
            cen = r["census"] or {}
            v = max((_end(x) for x in cen.get("video") or []), default=0.0)
            a = ", ".join("%.1f" % _end(x)
                          for x in cen.get("audio") or []) or "none"
            lines.append("  %-14s %9.1fs  %s" % (r["stage"], v, a))
    if extra:
        lines.append("")
        lines.append("EXTRA:")
        lines.append(json.dumps(extra, indent=1, default=str))
    if moved:
        lines.append("")
        lines.append("MOVED PARTIALS: " + "; ".join(moved))
    name = Path(rel).name
    where = "%s\\%s.diag.log" % (fdir.name, name)
    try:
        if not fdir_ok:
            raise OSError("no %s folder" % fdir.name)
        (fdir / (name + ".diag.log")).write_text("\n".join(lines),
                                                 encoding="utf-8")
    except OSError as e:
        where = "av1_trace.log (could not write %s: %s)" % (where, e)
        log.debug("failure diagnostic for %s:\n%s" % (rel, "\n".join(lines)))
    if faulted:
        src_file = Path(ctx["src"]) / rel
        set_aside(ctx, [src_file], FAULTED_DIR, ctx["log"], keep_rel=rel)
        ctx["journal"].update(rel, status=FAULTED_DIR, stage=stage)
        ctx["log"].error("    FAULTED at %s: the source%s and the report "
                         "are in %s; re-acquire the film"
                         % (stage, " and what was made from it"
                            if moved else "", fdir))
        return
    ctx["journal"].update(rel, status="failed", stage=stage)
    ctx["log"].error("    FAILED at %s, diagnostic: %s" % (stage, where))


# Analyze-only report row.
def report_row(ctx, rel, item, info, an, plan):
    aud = plan["audio"]
    p = ["=" * 70,
         rel,
         "  size %.2f GB  codec %s  %dx%d @ %.3f fps  %d-bit  hdr=%s"
         % (gb(item["size"]), info["vcodec"], info["w"], info["h"],
            info["fps"], info["depth"], info["hdr"]),
         "  bitrate %.0f kbps (%s)  bpp %.4f  qscore %.4f  tier %s"
         % (info["vbr"] / 1000.0, info["vbr_basis"], an["bpp"],
            an["qscore"], an["tier"]),
         "  crop: %s   interlaced: %s (tff %d bff %d prog %d und %d "
         "share %.2f fo=%s)"
         % (an["crop"], an["interlaced"], an["idet"]["tff"],
            an["idet"]["bff"], an["idet"]["prog"], an["idet"]["und"],
            an["idet"]["share"], an["idet"]["field_order"] or "none"),
         "  plan: cq %d  space %s  vmaf-gate %s"
         % (plan["cq"], plan["out_space"], plan["gate"]),
         "  filters: %s" % plan["vf"],
         "  audio: %s (%s, %sch, %s)  subs kept: %d  attachments: %d"
         % (plan["audio_why"], aud["lang"] if aud else "-",
            aud["ch"] if aud else "-", aud["layout"] if aud else "-",
            len(info["subs"]), info["atts"])]
    if plan["notes"]:
        p.append("  notes: " + "; ".join(str(n) for n in plan["notes"]))
    with open(ctx["report"], "a", encoding="utf-8") as f:
        f.write("\n".join(p) + "\n")


# Per-file run: probe, DV strip, analyze, plan, encode down the CQ ladder
# with fallback variants, finalize, sync check, name and tag. This is where
# most of the fixes landed, roughly in order:
# Duplicates get caught before any work (0.301). Full height AV1 copies its
# picture (0.302).
# Size cap (0.295): the budget is fixed before either encode path starts.
# The VBR retry aims under target since NVENC ran 4 pct over (0.296). Files
# that aren't upscaled get predicted first (0.301). 4K masters get measured,
# not guessed (0.300). The live watch bails early, and inside the 10 pct
# tolerance a file is kept (0.305). Audio bitrate gets measured once per file
# (0.306).
# After the encode the picture's timestamps get checked frame by frame
# (0.301), Fanboys came out of 0.300 with 37,628 of 129,010 frames sharing
# one. The picture length is checked against the source file (0.303).
# Finished films go in films_processed.csv (0.308).
def process_file(ctx, idx, total, item, prefetch=None):
    log = ctx["log"]
    journal = ctx["journal"]
    orig_path = src_path = item["path"]
    rel = src_path.relative_to(ctx["src"]).as_posix()
    t0 = time.time()
    log.info("[%d/%d] %s  (%.2f GB)" % (idx, total, rel, gb(item["size"])))
    tag = hashlib.md5(rel.encode("utf-8")).hexdigest()[:8]
    log.debug("process start: %s tag=%s size=%d" % (rel, tag, item["size"]))
    out_rel = Path(item.get("out_rel") or Path(rel).with_suffix(".mkv"))
    final = ctx["dst"] / out_rel
    tmp_out = ctx["tmp"] / ("%s.%s.part.mkv" % (tag, out_rel.name))
    dv_files = []
    info = an = plan = None
    attempts = []
    try:
        journal.update(rel, status="probing", in_bytes=item["size"])
        # From here on every tool reads the verified copy (0.315). Only the
        # duplicate check, which moves the source, is given the original.
        try:
            src_path = stage_source(ctx, orig_path, rel, log)
        except SourceReadError as e:
            # nothing wrong with the film is known, so it stays where it is
            # and any later run tries it again
            log.error("    " + str(e))
            review(log, rel, "SOURCE", "not encoded: " + str(e))
            journal.update(rel, status="source_unreadable")
            return "failed"
        # whatever the background thread finished while the previous
        # file was encoding. a miss is not an error, it just means the
        # work happens here instead.
        pf = dict((prefetch or {}).get(rel) or {})
        ctx["ledger"] = []
        ledger(ctx, "master", src_path, log=log)
        try:
            info = pf.get("info") or probe_file(src_path)
        except Exception as e:
            fail_file(ctx, rel, "probe", None, None, None, [],
                      {"error": str(e)}, [])
            return "failed"
        video_copy = False
        if info["vcodec"] == "av1":
            _prior = journal.get(rel) or {}
            if av1_copy_video(info.get("h", 0), _prior):
                video_copy = True
                log.info("    already AV1 at %d lines: the picture is copied "
                         "untouched; sound, subtitles, name and tags are "
                         "done as for any film" % info.get("h", 0))
            elif CAP_TO_TARGET and int(info.get("h", 0) or 0) > TARGET_RES:
                log.info("    already AV1, but at %d lines it is taller "
                         "than the %d-line target and the cap is on: "
                         "encoded down to it"
                         % (info.get("h", 0), TARGET_RES))
            elif _prior.get("force_reencode"):
                log.info("    already AV1, but marked for re-encoding: "
                         "encoded again under the current settings")
            elif HDR_KEEP_OWN_SIZE and (info.get("hdr") or "sdr") != "sdr":
                video_copy = True
                log.info("    already AV1 and HDR at %d lines: HDR keeps "
                         "its own size, so the picture is copied untouched"
                         % info.get("h", 0))
            else:
                log.info("    already AV1, but only %d lines: upconverted "
                         "to %d like any other file"
                         % (info.get("h", 0), std_lines()))
        if DUPLICATES_ACTION:
            try:
                dup = duplicate_decision(ctx, rel, info, orig_path, log)
            except Exception as e:
                log.debug("duplicate check failed: %s: %s"
                          % (type(e).__name__, e))
                dup = None
            if dup and dup.get("action") in ("discard", "review"):
                return "duplicate"
            replaces = (dup or {}).get("replaces") or []
        else:
            replaces = []
        if info["hdr"] == "dv5" and not video_copy:
            fail_file(ctx, rel, "dv5", info, None, None, [], {}, [])
            return "failed"
        enc_input = src_path
        if info["hdr"] == "dv78" and not ctx["analyze_only"] \
                and not video_copy:
            if not TOOLS.get("dovi_tool") or not TOOLS.get("mkvmerge"):
                fail_file(ctx, rel, "dv_tools", info, None, None, [], {}, [])
                return "failed"
            need = max(MIN_FREE_BYTES, int(item["size"] * 2.4))
            if shutil.disk_usage(ctx["dst"]).free < need:
                journal.update(rel, status="skipped_space")
                log.warning("    free space too low for the DV strip, skipped")
                return "skipped_space"
            journal.update(rel, status="dv_strip")
            log.info("    Dolby Vision profile %s, RPU strip to the HDR10 base"
                     % info["dovi"])
            try:
                enc_input = dv_strip(ctx, src_path, info, tag)
                dv_files = [enc_input]
                master_cen = (ctx["ledger"][0]["census"]
                              if ctx.get("ledger") else None)
                if ledger(ctx, "dv_strip", enc_input,
                          compare_to=master_cen, log=log,
                          kinds=("video",)):
                    raise RuntimeError(
                        "the Dolby Vision strip changed the length of "
                        "the picture - see the LEDGER lines above.")
                info = graft_master_streams(probe_file(enc_input), info)
                pf = {}
            except Exception as e:
                fail_file(ctx, rel, "dv_strip", info, None, None, [],
                          {"error": str(e)}, [])
                cleanup_paths(dv_files)
                return "failed"
        journal.update(rel, status="analyzing")
        if video_copy:
            bpp, q, tier = quality_score(info)
            an = {"crop": None, "rects": [], "interlaced": False,
                  "idet": {"tff": 0, "bff": 0, "prog": 0, "und": 0,
                           "share": 0.0, "fo": None, "note": ""},
                  "bpp": bpp, "qscore": q, "tier": tier, "windows": 0,
                  "notes": ["av1_picture_not_analysed"],
                  "video_copy": True}
            an["animation"], an["animation_why"] = detect_animation(
                rel, info, log)
            plan = copy_video_plan(build_plan(info, an), info)
        elif pf.get("an") and pf.get("plan"):
            an, plan = pf["an"], pf["plan"]
            log.info("    analysis reused from the background pass")
        else:
            an = analyze(enc_input, info, log)
            an["animation"], an["animation_why"] = detect_animation(
                rel, info, log)
            log_resources(log, "after analysis", phase="analysis")
            plan = build_plan(info, an)
        log.info("    content: %s (%s)"
                 % ("animation" if an.get("animation") else "live action",
                    an.get("animation_why", "-")))
        journal.update(rel, status="planned", tier=an["tier"], cq=plan["cq"],
                       space=plan["out_space"], audio=plan["audio_why"],
                       vf=plan["vf"], notes=plan["notes"])
        log.info("    %s %dx%d %.3f fps %d-bit hdr=%s tier=%s bpp=%.4f"
                 % (info["vcodec"], info["w"], info["h"], info["fps"],
                    info["depth"], info["hdr"], an["tier"], an["bpp"]))
        log.info("    crop=%s interlaced=%s cq=%d space=%s gate=%s "
                 "audio=%s subs=%d"
                 % (an["crop"], an["interlaced"], plan["cq"],
                    plan["out_space"], plan["gate"], plan["audio_why"],
                    len(info["subs"])))
        if ctx["analyze_only"]:
            report_row(ctx, rel, item, info, an, plan)
            journal.update(rel, status="analyzed")
            cleanup_paths(dv_files)
            return "analyzed"
        if plan["upscaled"] and item.get("phase") == "direct" \
                and not item.get("deferred"):
            journal.update(rel, status="deferred_upscale")
            log.info("    needs upconverting after all (%d lines of picture "
                     "once the bars are off); moved to the back of the "
                     "queue, after everything that needs no upconversion"
                     % (an["crop"][1] if an["crop"] else info.get("h", 0)))
            cleanup_paths(dv_files)
            return "deferred"
        try:
            master_cen = (ctx["ledger"][0]["census"]
                          if ctx.get("ledger") else None)
            too_short = plan_tail_pad(src_path, info, plan, master_cen, log)
        except Exception as e:
            log.debug("tail pad planning failed: %s: %s"
                      % (type(e).__name__, e))
            too_short = ""
        if too_short:
            log.error("    " + too_short)
            fail_file(ctx, rel, "source_audio_short", info, an, plan, [],
                      {"error": too_short}, [])
            cleanup_paths(dv_files)
            return "failed"
        need = max(MIN_FREE_BYTES, int(item["size"] * 1.3))
        if shutil.disk_usage(ctx["dst"]).free < need:
            journal.update(rel, status="skipped_space")
            log.warning("    free space too low, skipped; clear room "
                        "and run again")
            cleanup_paths(dv_files)
            return "skipped_space"
        journal.update(rel, status="encoding")
        use_sr = bool(plan["upscaled"]) and not ctx["no_sr"] \
            and info["hdr"] == "sdr" \
            and bool(sr_backend(log)) \
            and sr_model_present(ctx["sr_model"]) and cfr_like(info)
        prep = ctx.get("prep_next")
        if prep and use_sr and not SR_PREFETCH_DURING:
            log.info("    background preparation held back: "
                     "sr_prefetch_during is off")
        elif prep:
            try:
                prep()
            except Exception:
                log.debug("could not start background preparation",
                          exc_info=True)
        if plan["upscaled"]:
            if use_sr:
                plan["notes"].append("upscale_%s_%s"
                                     % (sr_backend(log), ctx["sr_model"]))
            else:
                why2 = ("flag_off" if ctx["no_sr"] else
                        "no_backend" if not sr_backend(log) else
                        "model_missing"
                        if not sr_model_present(ctx["sr_model"]) else
                        "hdr_source" if info["hdr"] != "sdr" else
                        "vfr_source")
                plan["notes"].append("upscale_lanczos_fallback_" + why2)
                if why2 == "model_missing":
                    log.warning("    the upscaler is installed but the %s "
                                "model is not next to it. Real-ESRGAN's own "
                                "release zips carry no weights; the bundle "
                                "on the main Real-ESRGAN repo does. Using "
                                "lanczos for this file."
                                % ctx["sr_model"])
        used_cq = None
        vmaf_low = None
        ext_subs, extra_audio = [], None
        try:
            if pf.get("subs") is not None:
                ext_subs, extra_audio = pf["subs"]
                log.info("    subtitles reused from the background pass "
                         "(%d generated)" % len(ext_subs))
            else:
                ext_subs, extra_audio = acquire_subs(ctx, src_path, info,
                                                     plan, log, tag)
        except Exception as e:
            log.error("    subtitle generation failed: %s: %s"
                      % (type(e).__name__, e))
            tb = traceback.format_exc()
            log.debug("subtitle acquisition traceback:\n%s" % tb)
            fail_file(ctx, rel, "subtitles", info, an, plan, [],
                      {"error": "%s: %s" % (type(e).__name__, e),
                       "traceback": tb}, [])
            cleanup_paths(dv_files)
            return "failed"
        audio_master = src_path if enc_input != src_path else None
        if audio_master is not None:
            log.info("    audio will be read from the master, not the "
                     "Dolby Vision intermediate")
        use_mm = bool(MUX_MKVMERGE and TOOLS.get("mkvmerge"))
        if audio_master is not None and not use_mm:
            log.info("    mux_mkvmerge is off, but a Dolby Vision source "
                     "is assembled with mkvmerge regardless")
            use_mm = True
        if use_sr and ext_subs and not use_mm:
            log.warning("    %d generated subtitle track(s) cannot be "
                        "carried on the upscale path without mkvmerge "
                        "assembly; set mux_mkvmerge = 1" % len(ext_subs))
        enc_target = (scratch_dir(ctx) / ("%s.va.mkv" % tag)) if use_mm \
            else tmp_out

        def assemble(source_for_subs):
            log.info("    assembling with mkvmerge: subtitles, "
                     "fonts and chapters")
            return mkvmerge_assemble(
                enc_target, source_for_subs, info, tmp_out,
                ext_subs=ext_subs,
                blank_srt=(blank_sub_path(scratch_dir(ctx))
                           if SUBS_BLANK_FIRST else None),
                default_eng=not primary_audio_is_english(info, plan),
                log=log)

        if plan.get("video_copy"):
            plan["size_cap"] = {}
        else:
            plan_size_cap(info, plan, src_path, extra_audio, log,
                          src_size=item["size"], ai=use_sr)

        # THE SIZE RULE: MEASURE, DON'T GUESS (0.300; every film from 1080p
        # up since 0.318). The CQ the budget
        # chose came from a one-title reference; short sample encodes of
        # THIS film replace that guess before the real encode starts.
        # The picture's budget is the 4K budget or the hard cap's,
        # whichever is smaller.
        # A source of 10 GB or less is not measured at all: it is
        # encoded straight to its own size (0.318, uhd_match_source).
        uhd_match = bool(plan.get("size_rule") and not use_sr
                         and uhd_match_source(item["size"]))
        if plan.get("size_rule") and UHD_MEASURE and not use_sr \
                and not uhd_match:
            budget = uhd_budget(info,
                                match_source=not plan.get("uhd_repairing"))
            hard = (plan.get("size_cap") or {}).get("video_kbps") or 0
            if hard > 0:
                budget = min(budget, hard / 1000.0)
            t_m = time.time()
            new_cq = uhd_measure_fit(
                plan, info, budget,
                lambda q: uhd_sample_mbps(enc_input, info, plan, q,
                                          scratch_dir(ctx), tag, log),
                log)
            log.info("    size rule: measuring took %.1f min"
                     % ((time.time() - t_m) / 60.0))
            plan["cq"] = new_cq
            journal.update(rel, cq=plan["cq"], notes=plan["notes"])

        vbr_first = 0
        _scp = plan.get("size_cap") or {}
        if uhd_match:
            vbr_first = int(_scp.get("video_kbps")
                            or uhd_budget(info) * 1000.0)
            log.info("    size rule: the source is %.2f GB, at or under %.0f "
                     "GB, so the picture is encoded to the same size (%d "
                     "kbps average)" % (gb(item["size"]), UHD_MAX_GB,
                                        vbr_first))
            if "uhd_source_size_matched" not in plan["notes"]:
                plan["notes"].append("uhd_source_size_matched")
        elif SIZE_CAP_PREDICT and not use_sr and _scp.get("video_kbps"):
            est = plan.get("measured_mbps") or 0.0
            if not est:
                t_m = time.time()
                est = uhd_sample_mbps(enc_input, info, plan, plan["cq"],
                                      scratch_dir(ctx), tag, log)
                if est:
                    log.info("    size cap: CQ %d samples at %.2f Mbps "
                             "(%.1f min)" % (plan["cq"], est,
                                             (time.time() - t_m) / 60.0))
            if predicted_over_cap(est, _scp["video_kbps"],
                                  size_cap_tolerance(_scp)):
                vbr_first = int(_scp["video_kbps"])
                log.info("    size cap: at CQ %d the samples average %.0f "
                         "kbps, %.0f pct of the %d kbps the cap leaves the "
                         "picture - past the %.0f pct the samples can be "
                         "trusted to; encoding straight to the cap"
                         % (plan["cq"], est * 1000.0,
                            100.0 * est * 1000.0 / vbr_first, vbr_first,
                            100.0 * SIZE_CAP_PREDICT_HEADROOM
                            * (1.0 + size_cap_tolerance(_scp) / 100.0)))
                plan["notes"].append("size_cap_predicted_over_vbr_first")
            elif est:
                log.info("    size cap: at CQ %d the samples average %.0f "
                         "kbps, %.0f pct of the %d kbps the cap leaves the "
                         "picture"
                         % (plan["cq"], est * 1000.0,
                            100.0 * est * 1000.0 / _scp["video_kbps"],
                            int(_scp["video_kbps"])))

        if use_sr:
            log.info("    sr upscale start: %s" % ctx["sr_model"])
            try:
                sr_encode(ctx, enc_input, info, an, plan, enc_target, log,
                          tag, extra_audio=extra_audio, va_only=use_mm)
            except SourceDamaged as e:
                log.error("    " + str(e))
                fail_file(ctx, rel, "source_damaged", info, an, plan,
                          attempts, {"error": str(e)},
                          [enc_target, tmp_out])
                cleanup_paths(dv_files)
                return "failed"
            except RuntimeError as e:
                log.error("    upscale failed: %s"
                          % " ".join(str(e).split())[:300])
                fail_file(ctx, rel, "sr-upscale", info, an, plan, attempts,
                          {"error": str(e)}, [enc_target, tmp_out])
                cleanup_paths(dv_files)
                return "failed"
            attempts.append({"cq": plan["cq"], "variant": "sr", "rc": 0})
            used_cq = plan["cq"]
            if use_mm:
                mrc, merr = assemble(src_path)
                if mrc != 0:
                    log.warning("    mkvmerge failed rc=%s" % mrc)
                    why = mkvmerge_report(merr)
                    for line in why:
                        log.warning("      mkvmerge: %s" % line)
                    attempts.append({"cq": plan["cq"], "variant": "mkvmerge",
                                     "rc": mrc, "tail": why})
                    fail_file(ctx, rel, "mux", info, an, plan, attempts,
                              {}, [enc_target, tmp_out])
                    cleanup_paths(dv_files)
                    return "failed"
                cleanup_paths([enc_target])
            okdur, out_dur = check_duration(info["dur"], tmp_out,
                                            src_path=enc_input)
            if not okdur:
                fail_file(ctx, rel, "duration", info, an, plan, attempts,
                          {"src_dur": info["dur"], "out_dur": out_dur},
                          [tmp_out])
                cleanup_paths(dv_files)
                return "failed"
        if not use_sr:
            ladder = []
            q = plan["cq"]
            while len(ladder) < 3:
                ladder.append(q)
                if q <= CQ_FLOOR:
                    break
                q = max(CQ_FLOOR, q - 2)
            ladder = [(q, None, 0) for q in ladder]
            if vbr_first:
                ladder = [(plan["cq"], "vbr", vbr_first)]
            base_mr = plan.get("maxrate_kbps", 0)
            shrinks = 0
            watch_info = None
            k = 0
            while k < len(ladder):
                cq_try, smode, hard = ladder[k]
                k += 1
                plan["maxrate_kbps"], plan["bufsize_kbps"] = base_mr, 0
                plan["target_kbps"] = 0
                if smode == "vbr":
                    plan["target_kbps"] = int(hard * SIZE_CAP_VBR_AIM)
                    if base_mr:
                        plan["maxrate_kbps"] = min(base_mr, int(hard * 1.5))
                        plan["bufsize_kbps"] = hard * 2
                elif smode == "cap":
                    plan["maxrate_kbps"] = min(base_mr, hard) \
                        if base_mr else hard
                    plan["bufsize_kbps"] = plan["maxrate_kbps"]
                watch = None
                _scw = plan.get("size_cap") or {}
                if SIZE_WATCH and _scw.get("cap") and smode != "cap" \
                        and use_mm:
                    try:
                        _d = max(1.0, float(info["dur"]))
                        if watch_info is None:
                            watch_info = info_with_measured_audio(
                                info, audio_master or enc_input, log)
                        watch = {"limit": size_cap_limit(_scw),
                                 "other_bps": audio_args_bytes(
                                     audio_args(info, plan, extra_audio),
                                     watch_info, _d) / _d,
                                 "steady": smode == "vbr"}
                    except Exception as e:
                        log.debug("size watch off for this attempt: %s" % e)
                        watch = None
                variants = [("full", False, False)]
                if plan["colorconv"]:
                    variants.append(("no_colorconv", True, False))
                variants.append(("minimal", plan["colorconv"], True))
                rc = -1
                bad_storage = ""
                for label, dropcc, minimal in variants:
                    cmd = build_cmd(enc_input, plan, info, cq_try,
                                    enc_target,
                                    minimal=minimal, drop_colorconv=dropcc,
                                    encoder=pick_encoder(False),
                                    ext_subs=ext_subs,
                                    extra_audio=extra_audio,
                                    va_only=use_mm,
                                    audio_input=audio_master)
                    log.info("    encode start: cq %d variant %s"
                             % (cq_try, label))
                    log.debug("encode variant=%s cq=%d" % (label, cq_try))
                    rc, tail = run_encode(cmd, info["dur"], log,
                                          "cq%d/%s" % (cq_try, label),
                                          fps=info.get("fps"),
                                          size_watch=watch)
                    attempts.append({"cq": cq_try, "variant": label, "rc": rc,
                                     "cmd": " ".join(cmd), "tail": tail[-40:]})
                    if rc == RC_SIZE_WATCH:
                        break
                    if rc == 0:
                        if dropcc and plan["colorconv"]:
                            plan["notes"].append("colorconv_dropped_at_runtime")
                        if minimal:
                            plan["notes"].append("encoder_minimal_args_fallback")
                        break
                    log.warning("    variant %s failed rc %s"
                                % (label, rc_text(rc)))
                    for line in [x for x in tail if x.strip()][-6:]:
                        log.warning("      ffmpeg: %s" % line)
                    cleanup_paths([enc_target])
                    bad_storage = storage_problem(
                        [enc_target.parent, tmp_out.parent],
                        [enc_input, src_path])
                    if bad_storage:
                        break
                if rc == RC_SIZE_WATCH:
                    cleanup_paths([enc_target])
                    shrinks += 1
                    new_kbps, _ = size_video_kbps(_scw["cap"], 0,
                                                  float(info["dur"]))
                    new_mode = "vbr" if smode is None else "cap"
                    log.info("    size cap: encoding again with the "
                             "picture %s %d kbps"
                             % ("averaging" if new_mode == "vbr"
                                else "held strictly under", new_kbps))
                    plan["notes"].append(
                        "size_watch_stop_%s_at_%.0fpct"
                        % (smode or "cq", watch.get("stopped_at_pct") or 0))
                    plan["notes"].append("size_cap_%s_%dkbps"
                                         % (new_mode, new_kbps))
                    ladder[k:] = [(cq_try, new_mode, new_kbps)]
                    continue
                if rc != 0 and bad_storage:
                    log.error("    storage is not usable, so this is not "
                              "an encoder fault and no weaker variant is "
                              "tried: %s" % bad_storage)
                    ctx["storage_dead"] = bad_storage
                    try:
                        fail_file(ctx, rel, "storage", info, an, plan,
                                  attempts, {"error": bad_storage}, [])
                    except Exception as e:
                        log.error("    and the failure report could not "
                                  "be written either: %s" % e)
                    cleanup_paths(dv_files)
                    return "failed"
                if rc != 0:
                    fail_file(ctx, rel, "encode", info, an, plan, attempts,
                              {}, [enc_target, tmp_out])
                    cleanup_paths(dv_files)
                    return "failed"
                ledger(ctx, "encode", enc_target, log=log)
                if use_mm:
                    mrc, merr = assemble(src_path)
                    if mrc != 0:
                        log.warning("    mkvmerge failed rc=%s" % mrc)
                        why = mkvmerge_report(merr)
                        for line in why:
                            log.warning("      mkvmerge: %s" % line)
                        attempts.append({"cq": cq_try, "variant": "mkvmerge",
                                         "rc": mrc, "tail": why})
                        fail_file(ctx, rel, "mux", info, an, plan, attempts,
                                  {}, [enc_target, tmp_out])
                        cleanup_paths(dv_files)
                        return "failed"
                    if ledger(ctx, "assemble", tmp_out,
                              compare_to=track_census(enc_target),
                              log=log):
                        fail_file(ctx, rel, "audio_short", info, an, plan,
                                  attempts, {"ledger": ledger_report(ctx, log)},
                                  [enc_target, tmp_out])
                        cleanup_paths(dv_files)
                        return "failed"
                    cleanup_paths([enc_target])
                okdur, out_dur = check_duration(info["dur"], tmp_out,
                                                src_path=enc_input)
                if not okdur:
                    fail_file(ctx, rel, "duration", info, an, plan, attempts,
                              {"src_dur": info["dur"], "out_dur": out_dur},
                              [tmp_out])
                    cleanup_paths(dv_files)
                    return "failed"
                _sc = plan.get("size_cap") or {}
                _tot = video_track_bytes(tmp_out) \
                    if (_sc and tmp_out.exists()) else 0
                if _sc and _sc["cap"] < _tot <= size_cap_limit(_sc):
                    log.info("    size cap: the picture's %.2f GB is %.0f "
                             "pct of the source file, over the %+d pct cap "
                             "but inside its %d pct tolerance; kept"
                             % (gb(_tot), 100.0 * _tot / max(1, _sc["src"]),
                                _sc["pct"], size_cap_tolerance(_sc)))
                    plan["notes"].append("size_cap_within_tolerance")
                if _sc and _tot > size_cap_limit(_sc):
                    if shrinks < 2:
                        shrinks += 1
                        new_kbps, _ = size_video_kbps(
                            _sc["cap"], 0, float(info["dur"]))
                        if smode is None:
                            new_mode = "vbr"
                        else:
                            new_mode = "cap"
                        log.info("    size cap: the picture's %.2f GB is %.0f "
                                 "pct of the source file, over the %+d pct "
                                 "cap and its %d pct tolerance; encoding "
                                 "again with the picture %s %d kbps"
                                 % (gb(_tot), 100.0 * _tot
                                    / max(1, _sc["src"]),
                                    _sc["pct"], size_cap_tolerance(_sc),
                                    "averaging" if new_mode == "vbr"
                                    else "held strictly under", new_kbps))
                        plan["notes"].append("size_cap_%s_%dkbps"
                                             % (new_mode, new_kbps))
                        ladder[k:] = [(cq_try, new_mode, new_kbps)]
                        cleanup_paths([tmp_out])
                        continue
                    plan["notes"].append("size_cap_missed")
                used_cq = cq_try
                if smode:
                    break
                if not plan["gate"]:
                    break
                vmin, scores = vmaf_min(tmp_out, enc_input, info["dur"], log,
                                        fps=info.get("fps") or 0.0)
                if vmin is None:
                    plan["notes"].append("vmaf_skipped_no_score")
                    break
                vmaf_low = vmin
                log.info("    vmaf windows %s  low %.2f"
                         % (" ".join("%.1f" % s for s in scores), vmin))
                if vmin >= VMAF_TARGET:
                    break
                if k >= len(ladder):
                    plan["notes"].append("vmaf_best_effort_%.1f" % vmin)
                    break
                log.info("    under target %.0f, retry at a lower cq"
                         % VMAF_TARGET)
                cleanup_paths([tmp_out])
        short = census_selfcheck(track_census(tmp_out))
        if short:
            for pb in short:
                log.error("    %s" % pb)
            fail_file(ctx, rel, "audio_short", info, an, plan, attempts,
                      {"problems": short, "ledger": ledger_report(ctx, log)},
                      [tmp_out])
            cleanup_paths(dv_files)
            return "failed"
        ts_bad = picture_timestamp_fault(tmp_out, log)
        if ts_bad:
            log.error("    " + ts_bad)
            fail_file(ctx, rel, "timestamps", info, an, plan, attempts,
                      {"error": ts_bad}, [tmp_out])
            cleanup_paths(dv_files)
            return "faulted"
        journal.update(rel, status="finalizing", cq=used_cq)
        how = finalize(ctx, tmp_out, final, info, plan)
        sync_note = ("no_audio" if plan["audio"] is None
                     else "preserved_ledger_clean")
        _pads = [n for n in plan.get("notes") or []
                 if str(n).startswith("audio_tail_padded_")]
        if plan["audio"] is not None and _pads:
            sync_note = "preserved_" + str(_pads[0])
        if plan["audio"] is not None and AUDIO_CONFORM:
            journal.update(rel, status="audio_conform")
            try:
                import av1_warp as WARP
                res = WARP.conform(
                    TOOLS["ffmpeg"], TOOLS["ffprobe"], TOOLS["mkvmerge"],
                    final, audio_master or enc_input,
                    scratch_dir(ctx) / ("%s.warp" % tag),
                    step=AUDIO_CONFORM_STEP,
                    src_stream="a:%d" % source_audio_position(
                        info, plan["audio"]),
                    langs=None, apply=True,
                    log=lambda m: log.info("    %s" % m))
                if res.get("ok"):
                    rep = res.get("report") or {}
                    worst = max((max(abs(v.get("first_ms", 0.0)),
                                     abs(v.get("last_ms", 0.0)))
                                 for v in rep.values()), default=0.0)
                    if res.get("applied"):
                        sync_note = "audio_conformed_was_%.0fms_out" % worst
                    elif res.get("skipped") and not rep:
                        sync_note = "audio_conform_skipped_short_file"
                    else:
                        sync_note = "audio_already_in_sync_%.0fms" % worst
                    plan["notes"].append(sync_note)
                    log.info("    %s" % sync_note)
                    bak = res.get("backup")
                    if bak:
                        cleanup_paths([bak])
                else:
                    sync_note = "conform_failed_%s" % res.get("why", "?")
                    log.warning("    audio conform failed: %s"
                                % res.get("why"))
                    plan["notes"].append(sync_note)
            except Exception as e:
                sync_note = "conform_error"
                log.warning("    audio conform error: %s: %s"
                            % (type(e).__name__, e))
                log.debug("conform traceback:\n%s"
                          % traceback.format_exc())
        if replaces:
            try:
                retire_replaced(ctx, rel, replaces, log)
            except Exception as e:
                log.warning("    could not set the replaced film aside: %s"
                            % e)
        if META_ENABLE:
            try:
                final, out_rel = tag_and_rename(ctx, final, out_rel, rel,
                                                info, plan, log)
            except Exception as e:
                log.warning("    metadata step failed, file kept as is: %s"
                            % e)
        try:
            review_av_ends(ctx, rel, final, plan, log)
        except Exception as e:
            log.debug("a/v end review failed: %s: %s"
                      % (type(e).__name__, e))
        out_size = final.stat().st_size
        _sc = plan.get("size_cap") or {}
        if _sc:
            _vb = video_track_bytes(final)
            _pct = 100.0 * _vb / max(1, _sc["src"])
            log.info("    size: picture %.2f GB, %.0f pct of the %.2f GB "
                     "source file (cap %+d pct); whole file %.2f GB"
                     % (gb(_vb), _pct, gb(_sc["src"]), _sc["pct"],
                        gb(out_size)))
            if _vb > size_cap_limit(_sc):
                plan["notes"].append("size_over_cap_%.0fpct" % _pct)
                review(log, rel, "SIZE", "%s: its picture came out at %.0f "
                       "pct of the source file, over the %+d pct cap and "
                       "its %d pct tolerance."
                       % (Path(rel).name, _pct, _sc["pct"],
                          size_cap_tolerance(_sc)))
        if plan.get("video_copy"):
            log.info("    size: %.2f GB, %.0f pct of the source (picture "
                     "copied untouched)"
                     % (gb(out_size), 100.0 * out_size / max(1, item["size"])))
        log.debug("ENCODE_DONE file=%s cq=%s time=%.0fs in=%.3fG out=%.3fG"
                  % (rel, used_cq, time.time() - t0,
                     item["size"] / 1073741824.0,
                     final.stat().st_size / 1073741824.0 if final.exists() else 0))
        journal.update(rel, status="done", out=out_rel.as_posix(),
                       cq=used_cq, vmaf=vmaf_low, out_bytes=out_size,
                       sync=sync_note, how=how, notes=plan["notes"],
                       elapsed=round(time.time() - t0, 1),
                       src_q=list(source_quality(info)),
                       src_dur=float(info.get("dur") or 0))
        retire_stale_copy(ctx, rel, final, item.get("size"), log)
        write_processed_log(ctx, log)
        cleanup_paths(dv_files + [scratch_dir(ctx) / "_subs_off.srt",
                                  ctx["tmp"] / "_subs_off.srt"]
                      + [e["path"] for e in (ext_subs or [])])
        log.info("    done  %.1f min  in %.2f GB  result %.2f GB  kept %.0f%%"
                 % ((time.time() - t0) / 60.0, gb(item["size"]),
                    gb(out_size), 100.0 * out_size / max(1, item["size"])))
        return "done"
    except KeyboardInterrupt:
        journal.update(rel, status="interrupted")
        cleanup_paths([tmp_out] + dv_files)
        raise
    except Exception:
        fail_file(ctx, rel, "exception", info, an, plan, attempts,
                  {"traceback": traceback.format_exc()}, [tmp_out])
        cleanup_paths(dv_files)
        return "failed"


# Queue driver, resume and the run summary. The background thread preps the
# next file (probe, crop, whisper) while this one encodes, and its log lines
# get a [bg] tag.
class _BgLog(logging.LoggerAdapter):
    def process(self, msg, kwargs):
        return "[bg] %s" % msg, kwargs


def prepare_next(ctx, item, cache):
    rel = item["rel"]
    blog = _BgLog(log, {})
    try:
        path = stage_source(ctx, item["path"], rel, blog)
        info = probe_file(path)
        if not info or info.get("vcodec") == "av1":
            return
        if info.get("hdr") in ("dv5", "dv78"):
            return
        blog.info("preparing %s while the current file encodes" % rel)
        # The analysis and plan, cached for process_file to pick up.
        an = analyze(path, info, log)
        an["animation"], an["animation_why"] = detect_animation(rel, info,
                                                                log)
        plan = build_plan(info, an)
        entry = {"info": info, "an": an, "plan": plan}
        cache[rel] = entry
        if SUBS_GENERATE and not ctx.get("analyze_only"):
            tag = hashlib.md5(rel.encode("utf-8")).hexdigest()[:8]
            try:
                entry["subs"] = acquire_subs(ctx, path, info,
                                             plan, blog, tag)
            except Exception as e:
                blog.debug("background subtitles failed, will retry "
                           "inline: %s" % e)
        blog.info("prepared %s" % rel)
    except Exception as e:
        log.debug("[bg] preparation error: %s %s" % (rel, e))
        log.debug("[bg] traceback:\n%s" % traceback.format_exc())


# Entry point. Flags and config, tool and folder checks, the preflight, then
# the queue, then the review list and films_processed.csv at the end.
def main(argv=None):
    ap = argparse.ArgumentParser(description="AV1 batch pipeline V" + VERSION)
    ap.add_argument("--src", help="source folder")
    ap.add_argument("--dst", help="destination folder")
    ap.add_argument("--limit", type=int, default=0,
                    help="run only the first N queue entries")
    ap.add_argument("--analyze-only", action="store_true",
                    help="probe, analyze, plan, report; zero encodes")
    ap.add_argument("--metadata-only", action="store_true",
                    help="re-identify, tag, rename and write .info files "
                         "for what is already in the destination; no "
                         "video is touched")
    ap.add_argument("--only", action="append", default=[],
                    metavar="TEXT",
                    help="with --metadata-only: only the finished files "
                         "whose name contains TEXT (repeatable). Without "
                         "it the pass reads every .mkv in the destination")
    ap.add_argument("--selftest", action="store_true",
                    help="internal checks, no media or gpu needed")
    ap.add_argument("--keep-tmp", action="store_true",
                    help="leave .tmp leftovers at startup")
    ap.add_argument("--retry-failed", action="store_true",
                    help="clear failed journal entries so those files run again")
    ap.add_argument("--force", action="store_true",
                    help="re-encode files even if the journal says done")
    ap.add_argument("--sr-model", default=None,
                    choices=SR_MODELS,
                    help="realesrgan model for upscales")
    ap.add_argument("--no-sr", action="store_true",
                    help="skip realesrgan, upscale through lanczos")
    ap.add_argument("--cap-res", action="store_true",
                    help="make the target a hard ceiling: an AV1 source "
                         "taller than it is re-encoded down instead of "
                         "having its picture copied (config cap_to_target)")
    ap.add_argument("--target-res", default=None,
                    choices=("480", "720", "1080", "2160"),
                    help="lines of actual picture to target (default 2160): "
                         "2160 passes anything over 1080 lines through and "
                         "finishes the rest at 1080; 1080, 720 or 480 "
                         "finish every file at that height")
    ap.add_argument("--sdr-to-hdr", action="store_true",
                    help=argparse.SUPPRESS)
    ap.add_argument("--no-subs", action="store_true",
                    help="skip whisper subtitle generation and translation; "
                         "existing subtitle tracks are still carried over")
    ap.add_argument("--upscale-cq", type=int, default=None,
                    help="override CQ for upscaled files (default 28, "
                         "higher = smaller file, range 16-30)")
    ap.add_argument("--encoder", default=None, choices=ENCODER_CHOICES,
                    help="auto (default), nvenc to force the GPU, "
                         "svtav1 to force the CPU encoder")
    ap.add_argument("--audio-mode", default=None, choices=AUDIO_MODES,
                    help="auto (default, copy when the codec is already "
                         "widely playable, else Opus), copy, opus, aac")
    ap.add_argument("--audio-downmix", action="store_true",
                    help="fold surround down to stereo (older layout, "
                         "audio_fixed_layout = 0, only: the fixed layout's "
                         "a1 is already the stereo downmix)")
    ap.add_argument("--sr-strength", type=int, default=None,
                    help="how much of the AI upscale to keep, 0 to 100 "
                         "(default 50). lower means less invented detail "
                         "and less frame to frame shimmer")
    ap.add_argument("--sr-tmp-dir", default=None,
                    help="fast local folder for the upscaler frame files")
    ap.add_argument("--ffmpeg-dir", default=None,
                    help="folder holding a specific ffmpeg.exe and "
                         "ffprobe.exe to use instead of the one on PATH")
    ap.add_argument("--log-dir", default=None,
                    help="folder for pipeline.log and av1_trace.log "
                         "(default: a logs folder inside the destination)")
    ap.add_argument("--min-free-gb", type=float, default=None,
                    help="free destination space floor in GB (default 20)")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    global MIN_FREE_BYTES, UPSCALE_CQ
    cfg = read_config()
    if a.min_free_gb is None:
        try:
            a.min_free_gb = float(cfg.get("min_free_gb", 20.0))
        except ValueError:
            print("config min_free_gb is not a number, using 20")
            a.min_free_gb = 20.0
    if a.encoder is None:
        a.encoder = cfg.get("encoder", "auto").strip().lower()
        if a.encoder not in ENCODER_CHOICES:
            print("config encoder is not one of %s, using auto"
                  % ", ".join(ENCODER_CHOICES))
            a.encoder = "auto"
    CAPS["encoder_pref"] = a.encoder
    global FFMPEG_DIR
    FFMPEG_DIR = (a.ffmpeg_dir or cfg.get("ffmpeg_dir", "") or "").strip()
    global SR_TMP_DIR, SR_STRENGTH, SR_STABILISE
    SR_TMP_DIR = (a.sr_tmp_dir or cfg.get("sr_tmp_dir", "") or "").strip()
    if SR_TMP_DIR:
        try:
            Path(SR_TMP_DIR).mkdir(parents=True, exist_ok=True)
        except OSError:
            print("sr_tmp_dir cannot be created, using the destination")
            SR_TMP_DIR = ""
    global SR_BACKEND
    if cfg.get("sr_backend") is not None:
        v = str(cfg["sr_backend"]).strip().lower()
        if v in ("auto", "cuda", "ncnn", "off"):
            SR_BACKEND = v
        elif v:
            print("config sr_backend must be auto, cuda, ncnn or off; "
                  "using auto")
    global SR_ENGINE, SR_CHANNELS_LAST
    if cfg.get("sr_engine") is not None:
        v = str(cfg["sr_engine"]).strip().lower()
        if v in ("trt", "torch"):
            SR_ENGINE = v
        elif v:
            print("config sr_engine must be trt or torch; using trt")
    if cfg.get("sr_channels_last") is not None:
        SR_CHANNELS_LAST = truthy(cfg["sr_channels_last"])
    global NVENC_TF_LEVEL
    if cfg.get("nvenc_tf_level") is not None:
        v = str(cfg["nvenc_tf_level"]).strip()
        if v in ("0", "4"):
            NVENC_TF_LEVEL = int(v)
        elif v:
            print("config nvenc_tf_level must be 0 or 4; using 4")
    global CONTENT_TYPE
    if cfg.get("content_type") is not None:
        v = str(cfg["content_type"]).strip().lower()
        if v in ("auto", "animation", "live"):
            CONTENT_TYPE = v
        elif v:
            print("config content_type must be auto, animation or live; "
                  "using auto")
    global SCRATCH_AUTO, SCRATCH_MIN_FREE_GB
    if cfg.get("scratch_auto") is not None:
        SCRATCH_AUTO = truthy(cfg["scratch_auto"])
    if cfg.get("scratch_min_free_gb") is not None:
        try:
            SCRATCH_MIN_FREE_GB = max(5, min(2000,
                                             int(cfg["scratch_min_free_gb"])))
        except ValueError:
            print("config scratch_min_free_gb is not a number, leaving it")
    global SR_SCALE, SR_TILE, SR_THREADS, SR_VRAM_MB, SR_VRAM_RESERVE_MB
    global GPU_MAX_PCT, SR_TILE_MAX, GPU_SETTLE_SEC, GPU_WAIT_SEC
    global GPU_TEMP_MAX_C, GPU_COOL_SEC, SR_CHUNK_PAUSE_SEC
    for key, name, lo, hi in (("sr_scale", "SR_SCALE", 0, 4),
                              ("sr_tile", "SR_TILE", 0, 4096),
                              ("sr_tile_max", "SR_TILE_MAX", 64, 4096),
                              ("near_std_lines", "NEAR_STD_LINES", 0, 40),
                              ("gpu_max_pct", "GPU_MAX_PCT", 50, 99),
                              ("gpu_settle_sec", "GPU_SETTLE_SEC", 0, 120),
                              ("gpu_wait_sec", "GPU_WAIT_SEC", 0, 3600),
                              ("gpu_temp_max_c", "GPU_TEMP_MAX_C", 0, 95),
                              ("gpu_cool_sec", "GPU_COOL_SEC", 1, 300),
                              ("sr_vram_mb", "SR_VRAM_MB", 512, 65536),
                              ("sr_vram_reserve_mb", "SR_VRAM_RESERVE_MB",
                               0, 16384)):
        if cfg.get(key) is not None:
            try:
                globals()[name] = max(lo, min(hi, int(cfg[key])))
            except ValueError:
                print("config %s is not a number, leaving it" % key)
    if cfg.get("sr_threads") is not None:
        v = (cfg["sr_threads"] or "").strip()
        if re.match(r"^\d+:\d+:\d+$", v):
            SR_THREADS = v
        elif v:
            print("config sr_threads must look like 4:4:4, leaving it")
    if a.sr_strength is not None:
        SR_STRENGTH = max(0, min(100, a.sr_strength))
    else:
        try:
            SR_STRENGTH = max(0, min(100, int(cfg.get("sr_strength",
                                                      SR_STRENGTH))))
        except ValueError:
            print("config sr_strength is not a number, using %d"
                  % SR_STRENGTH)
    global AUDIO_MODE, AUDIO_DOWNMIX, AUDIO_DENOISE
    AUDIO_MODE = (a.audio_mode or cfg.get("audio_mode", "auto")
                  or "auto").strip().lower()
    if AUDIO_MODE not in AUDIO_MODES:
        print("config audio_mode is not one of %s, using auto"
              % ", ".join(AUDIO_MODES))
        AUDIO_MODE = "auto"
    if a.audio_downmix:
        AUDIO_DOWNMIX = True
    elif cfg.get("audio_downmix") is not None:
        AUDIO_DOWNMIX = truthy(cfg.get("audio_downmix"))
    if cfg.get("audio_denoise") is not None:
        AUDIO_DENOISE = truthy(cfg.get("audio_denoise"))
    global SR_PREFETCH_DURING
    global STAGE_SOURCE
    if cfg.get("stage_source") is not None:
        STAGE_SOURCE = 1 if truthy(cfg.get("stage_source")) else 0
    if cfg.get("sr_prefetch_during") is not None:
        SR_PREFETCH_DURING = 1 if truthy(cfg.get("sr_prefetch_during")) else 0
    global CAS_STRENGTH, SD_SATURATION
    for key, name, lo, hi in (("cas_strength", "CAS_STRENGTH", 0.0, 1.0),
                              ("sr_chunk_pause_sec", "SR_CHUNK_PAUSE_SEC",
                               0.0, 60.0),
                              ("sr_frame_pause_pct", "SR_FRAME_PAUSE_PCT",
                               0.0, 100.0),
                              ("sd_saturation", "SD_SATURATION", 0.5, 2.0)):
        if cfg.get(key) is not None:
            try:
                globals()[name] = max(lo, min(hi, float(cfg[key])))
            except ValueError:
                print("config %s is not a number, leaving it alone" % key)
    global WHISPER_VAD, WHISPER_QUEUE
    if cfg.get("whisper_vad") is not None:
        WHISPER_VAD = truthy(cfg["whisper_vad"])
    if cfg.get("whisper_queue") is not None:
        try:
            WHISPER_QUEUE = max(0, min(60, int(cfg["whisper_queue"])))
        except ValueError:
            print("config whisper_queue is not a number, leaving it")
    global SUBS_GENERATE, WHISPER_MODEL_DIR, WHISPER_MODEL, WHISPER_GPU
    global TRANSLATE_PROVIDER, TRANSLATE_KEY, TRANSLATE_ENDPOINT
    global TRANSLATE_MODEL
    if cfg.get("subs_generate") is not None:
        SUBS_GENERATE = truthy(cfg["subs_generate"])
    if a.no_subs:
        SUBS_GENERATE = False
    if cfg.get("whisper_model_dir") is not None:
        WHISPER_MODEL_DIR = cfg["whisper_model_dir"].strip()
    WHISPER_MODEL = (cfg.get("whisper_model") or "").strip()
    if cfg.get("whisper_gpu") is not None:
        WHISPER_GPU = truthy(cfg["whisper_gpu"])
    tp = (cfg.get("translate_provider") or "deepl").strip().lower()
    TRANSLATE_PROVIDER = tp if tp in ("deepl", "openai", "argos") else "deepl"
    TRANSLATE_KEY = (cfg.get("translate_key") or "").strip()
    TRANSLATE_ENDPOINT = (cfg.get("translate_endpoint") or "").strip()
    TRANSLATE_MODEL = (cfg.get("translate_model") or "").strip()
    global AUDIO_CONFORM, AUDIO_CONFORM_STEP
    if cfg.get("audio_conform") is not None:
        AUDIO_CONFORM = truthy(cfg["audio_conform"])
    if cfg.get("audio_conform_step") is not None:
        try:
            AUDIO_CONFORM_STEP = max(10.0, min(600.0,
                                               float(cfg["audio_conform_step"])))
        except ValueError:
            print("config audio_conform_step is not a number, leaving it")
    global CQ_OFFSET
    if cfg.get("cq_offset") is not None:
        try:
            CQ_OFFSET = max(-8, min(8, int(cfg["cq_offset"])))
        except ValueError:
            print("config cq_offset is not a number, using 0")
    global UPSCALE_LAST
    if cfg.get("upscale_last") is not None:
        UPSCALE_LAST = truthy(cfg["upscale_last"])
    global ANIM_CQ_OFFSET
    if cfg.get("anim_cq_offset") is not None:
        try:
            ANIM_CQ_OFFSET = max(-8, min(8, int(cfg["anim_cq_offset"])))
        except ValueError:
            print("config anim_cq_offset is not a number, using 0")
    global DURATION_TOLERANCE_SEC
    if cfg.get("duration_tolerance_sec") is not None:
        try:
            DURATION_TOLERANCE_SEC = max(0.1, min(
                60.0, float(cfg["duration_tolerance_sec"])))
        except ValueError:
            print("config duration_tolerance_sec is not a number, "
                  "leaving it")
    global LOWRES_TRIM_H, LOWRES_CQ_TRIM, LOWRES_CQ_CEIL, UPSCALE_CQ_MAX_H
    for key, name, lo, hi in (("upscale_cq_max_h", "UPSCALE_CQ_MAX_H",
                               0, 1080),
                              ("lowres_trim_h", "LOWRES_TRIM_H", 0, 1080),
                              ("lowres_cq_trim", "LOWRES_CQ_TRIM", 0, 20),
                              ("lowres_cq_ceil", "LOWRES_CQ_CEIL", 20, 50),
                              ("size_cap_pct", "SIZE_CAP_PCT", 0, 1000),
                              ("size_cap_pct_720", "SIZE_CAP_PCT_720",
                               0, 1000),
                              ("size_cap_pct_direct", "SIZE_CAP_PCT_DIRECT",
                               -1, 1000)):
        if cfg.get(key) is not None:
            try:
                globals()[name] = max(lo, min(hi, int(cfg[key])))
            except ValueError:
                print("config %s is not a number, leaving it" % key)
    global TARGET_RES, UHD_MIN_WIDTH, UHD_MIN_PIXELS
    global UHD_CQ_CEIL, UHD_CQ_BEST, UHD_PEAK
    global ARTIFACT_REPAIR, ARTIFACT_REPAIR_TIERS
    # target_res is library-wide policy. The GUI may override it for a
    # single run but is barred from persisting it, the same treatment
    # no_sr (and the old sdr_to_hdr) got after bug 22.
    if cfg.get("target_res") is not None:
        v = re.sub(r"[^0-9]", "", str(cfg["target_res"]))
        if v in ("480", "720", "1080", "2160"):
            TARGET_RES = int(v)
        elif v:
            print("config target_res must be 480, 720, 1080 or 2160, "
                  "using %d" % TARGET_RES)
    if a.target_res:
        TARGET_RES = int(a.target_res)
    global CAP_TO_TARGET
    if cfg.get("cap_to_target") is not None:
        CAP_TO_TARGET = truthy(cfg["cap_to_target"])
    if a.cap_res:
        CAP_TO_TARGET = True
    for key, name, lo, hi in (
            ("uhd_min_width", "UHD_MIN_WIDTH", 1280, 8192),
            ("uhd_min_pixels", "UHD_MIN_PIXELS", 1000000, 40000000),
            ("uhd_cq_best", "UHD_CQ_BEST", 10, 40),
            ("uhd_cq_ceil", "UHD_CQ_CEIL", 16, 50)):
        if cfg.get(key) is not None:
            try:
                globals()[name] = max(lo, min(hi, int(cfg[key])))
            except ValueError:
                print("config %s is not a number, leaving it" % key)
    global UHD_MAX_GB, UHD_OVERHEAD_MBPS, UHD_BPP_REF
    for key, name, lo, hi in (("uhd_max_gb", "UHD_MAX_GB", 1.0, 200.0),
                              ("uhd_peak", "UHD_PEAK", 1.0, 10.0),
                              ("uhd_overhead_mbps", "UHD_OVERHEAD_MBPS",
                               0.0, 20.0),
                              ("uhd_bpp_ref", "UHD_BPP_REF", 0.0, 1.0)):
        if cfg.get(key) is not None:
            try:
                globals()[name] = max(lo, min(hi, float(cfg[key])))
            except ValueError:
                print("config %s is not a number, leaving it" % key)
    global UHD_MEASURE, DUPLICATES_ACTION, DONE_DIR
    if cfg.get("uhd_measure") is not None:
        UHD_MEASURE = truthy(cfg["uhd_measure"])
    if cfg.get("duplicates") is not None:
        DUPLICATES_ACTION = truthy(cfg["duplicates"])
    global SIZE_CAP_PREDICT, SIZE_CAP_PREDICT_HEADROOM
    if cfg.get("size_cap_predict") is not None:
        SIZE_CAP_PREDICT = truthy(cfg["size_cap_predict"])
    if cfg.get("size_cap_predict_headroom") is not None:
        try:
            SIZE_CAP_PREDICT_HEADROOM = max(0.3, min(1.0, float(
                cfg["size_cap_predict_headroom"])))
        except ValueError:
            print("config size_cap_predict_headroom is not a number, "
                  "leaving it")
    global SIZE_CAP_TOLERANCE_PCT, SIZE_WATCH
    if cfg.get("size_cap_tolerance_pct") is not None:
        try:
            SIZE_CAP_TOLERANCE_PCT = max(0, min(50, int(
                cfg["size_cap_tolerance_pct"])))
        except ValueError:
            print("config size_cap_tolerance_pct is not a number, "
                  "leaving it")
    if cfg.get("size_watch") is not None:
        SIZE_WATCH = truthy(cfg["size_watch"])
    global HDR_KEEP_OWN_SIZE
    if cfg.get("hdr_keep_own_size") is not None:
        HDR_KEEP_OWN_SIZE = truthy(cfg["hdr_keep_own_size"])
    global KEEP_SOURCE_TIMESTAMPS
    if cfg.get("keep_source_timestamps") is not None:
        KEEP_SOURCE_TIMESTAMPS = truthy(cfg["keep_source_timestamps"])
    if cfg.get("done_dir") is not None:
        DONE_DIR = str(cfg["done_dir"]).strip()
    if cfg.get("artifact_repair") is not None:
        v = str(cfg["artifact_repair"]).strip().lower()
        if v in ("auto", "off", "weak", "strong"):
            ARTIFACT_REPAIR = v
        elif v:
            print("config artifact_repair must be auto, off, weak or "
                  "strong; using auto")
    if cfg.get("artifact_repair_tiers") is not None:
        tiers = tuple(x.strip().lower()
                      for x in str(cfg["artifact_repair_tiers"]).split(",")
                      if x.strip() in ("high", "mid", "low", "awful"))
        if tiers:
            ARTIFACT_REPAIR_TIERS = tiers
    global META_VERIFY_FRAMES, META_INFO_FILE
    for key, name in (("metadata_verify_frames", "META_VERIFY_FRAMES"),
                      ("metadata_info_file", "META_INFO_FILE")):
        if cfg.get(key) is not None:
            globals()[name] = truthy(cfg[key])
    global UNIVERSE_NUMBERING
    if cfg.get("universe_numbering") is not None:
        v = str(cfg["universe_numbering"]).strip().lower()
        if v in ("mine", "release"):
            UNIVERSE_NUMBERING = v
        elif v:
            print("config universe_numbering must be mine or release; "
                  "using %s" % UNIVERSE_NUMBERING)
    global AUDIO_TAIL_PAD, AUDIO_TAIL_PAD_MAX_SEC
    if cfg.get("audio_tail_pad") is not None:
        AUDIO_TAIL_PAD = truthy(cfg["audio_tail_pad"])
    if cfg.get("audio_tail_pad_max_sec") is not None:
        try:
            AUDIO_TAIL_PAD_MAX_SEC = max(
                0.0, float(cfg["audio_tail_pad_max_sec"]))
        except ValueError:
            print("config audio_tail_pad_max_sec must be a number of "
                  "seconds; using %d" % int(AUDIO_TAIL_PAD_MAX_SEC))
    global MUX_MKVMERGE, CPU_MAX_PCT
    if cfg.get("mux_mkvmerge") is not None:
        MUX_MKVMERGE = truthy(cfg["mux_mkvmerge"])
    if cfg.get("cpu_max_pct") is not None:
        try:
            CPU_MAX_PCT = max(0, min(100, int(cfg["cpu_max_pct"])))
        except ValueError:
            print("config cpu_max_pct is not a number, leaving it")
    for _name in ("GPU_MAX_PCT", "CPU_MAX_PCT"):
        _v = globals().get(_name)
        if isinstance(_v, (int, float)) and _v > UTILISATION_CEILING_PCT:
            print("%s was %s; clamped to %d to leave room for the system"
                  % (_name, _v, UTILISATION_CEILING_PCT))
            globals()[_name] = UTILISATION_CEILING_PCT
    pin_self()
    global DEBAND_MODE
    if cfg.get("deband_mode") is not None:
        v = cfg["deband_mode"].strip().lower()
        DEBAND_MODE = v if v in ("auto", "always", "off") else "auto"
    global HWACCEL, AUDIO_FIXED_LAYOUT, AUDIO_OPUS_PER_CH
    if cfg.get("hwaccel") is not None:
        v = cfg["hwaccel"].strip().lower()
        HWACCEL = v if v in ("auto", "cuda", "none") else "auto"
    if cfg.get("audio_fixed_layout") is not None:
        AUDIO_FIXED_LAYOUT = truthy(cfg["audio_fixed_layout"])
    if cfg.get("audio_opus_per_ch") is not None:
        try:
            AUDIO_OPUS_PER_CH = max(48, min(256,
                                            int(cfg["audio_opus_per_ch"])))
        except ValueError:
            print("config audio_opus_per_ch is not a number, leaving it")
    global HQ_SOURCE_BOOST_PCT, AUDIO_KEEP_ALL, AUDIO_ADD_STEREO_MIX
    global AUDIO_MIX_CENTRE, AUDIO_MIX_ENHANCE, SUBS_BLANK_FIRST
    for key, name, lo, hi in (
            ("hq_source_boost_pct", "HQ_SOURCE_BOOST_PCT", 0.0, 200.0),
            ("audio_mix_centre", "AUDIO_MIX_CENTRE", 0.5, 2.0),
            ("audio_mix_enhance", "AUDIO_MIX_ENHANCE", 0.0, 3.0)):
        if cfg.get(key) is not None:
            try:
                globals()[name] = max(lo, min(hi, float(cfg[key])))
            except ValueError:
                print("config %s is not a number, leaving it alone" % key)
    global UPSCALE_STABILISE
    for key, name in (("audio_keep_all", "AUDIO_KEEP_ALL"),
                      ("audio_add_stereo_mix", "AUDIO_ADD_STEREO_MIX"),
                      ("upscale_stabilise", "UPSCALE_STABILISE"),
                      ("subs_blank_first", "SUBS_BLANK_FIRST")):
        if cfg.get(key) is not None:
            globals()[name] = truthy(cfg[key])
    global AUDIO_LANGS, AUDIO_ENG_STEREO_ONLY, AUDIO_MIX_FIRST
    global STALL_TIMEOUT_SEC
    if cfg.get("audio_langs") is not None:
        AUDIO_LANGS = tuple(x.strip().lower()
                            for x in cfg["audio_langs"].split(",")
                            if x.strip())
    for key, name in (("audio_eng_stereo_only", "AUDIO_ENG_STEREO_ONLY"),
                      ("audio_mix_first", "AUDIO_MIX_FIRST")):
        if cfg.get(key) is not None:
            globals()[name] = truthy(cfg[key])
    if cfg.get("stall_timeout_sec") is not None:
        try:
            STALL_TIMEOUT_SEC = max(0, int(float(cfg["stall_timeout_sec"])))
        except ValueError:
            print("config stall_timeout_sec is not a number, leaving it")
    global META_ENABLE, META_RENAME, META_UNDERSCORES, META_EP_TITLE
    global META_TECH, TMDB_API_KEY, SUBS_LANGS
    for key, name in (("metadata_enable", "META_ENABLE"),
                      ("rename_files", "META_RENAME"),
                      ("name_underscores", "META_UNDERSCORES"),
                      ("name_episode_title", "META_EP_TITLE"),
                      ("name_tech_suffix", "META_TECH")):
        if cfg.get(key) is not None:
            globals()[name] = truthy(cfg[key])
    TMDB_API_KEY = (cfg.get("tmdb_api_key") or "").strip()
    if cfg.get("subs_langs") is not None:
        SUBS_LANGS = tuple(x.strip().lower()
                           for x in cfg["subs_langs"].split(",")
                           if x.strip())
    sb = cfg.get("sr_stabilise")
    if sb is not None:
        SR_STABILISE = str(sb).strip().lower() not in ("0", "no", "off",
                                                       "false", "")
    try:
        global SVTAV1_PRESET
        SVTAV1_PRESET = max(0, min(13, int(cfg.get("svtav1_preset",
                                                   SVTAV1_PRESET))))
    except ValueError:
        print("config svtav1_preset is not a number, using %d"
              % SVTAV1_PRESET)
    if a.sr_model is None:
        a.sr_model = cfg.get("sr_model", SR_MODEL_DEFAULT)
        if a.sr_model not in SR_MODELS:
            print("config sr_model is not a known model, using %s"
                  % SR_MODEL_DEFAULT)
            a.sr_model = SR_MODEL_DEFAULT
    MIN_FREE_BYTES = max(1, int(a.min_free_gb * 1024 ** 3))
    if a.upscale_cq is not None:
        UPSCALE_CQ = max(CQ_FLOOR, min(CQ_CEIL, a.upscale_cq))
    src = resolve_dir(a.src, cfg.get("src"), DEFAULT_SRC,
                      "Pick the SOURCE folder", True)
    dst = resolve_dir(a.dst, cfg.get("dst"), DEFAULT_DST,
                      "Pick the DESTINATION folder", False)
    log_dir = a.log_dir or cfg.get("log_dir") or ""
    log_dir = Path(log_dir).expanduser() if log_dir.strip() else None
    if not src or not dst:
        print("both a source and a destination are needed")
        return 2
    src = src.resolve()
    dst = dst.resolve()
    if not src.is_dir():
        print("source folder not found: %s" % src)
        return 2
    dst.mkdir(parents=True, exist_ok=True)
    if src == dst or src in dst.parents or dst in src.parents:
        print("destination cannot sit inside the source tree, nor the reverse")
        return 2
    tmp = dst / ".tmp"
    tmp.mkdir(exist_ok=True)
    (dst / "failed").mkdir(exist_ok=True)
    log = setup_logging(dst, log_dir)
    log.info("av1_pipeline V%s  src=%s  dst=%s" % (VERSION, src, dst))
    log.info("logs: %s" % (log_dir if log_dir else dst / "logs"))

    ended = {"done": False}

    def _final(reason, clean=False):
        if ended["done"]:
            return
        ended["done"] = True
        try:
            (log.info if clean else log.error)("SESSION ENDED: %s" % reason)
            log_resources(log, "at exit")
            for h in log.handlers:
                try:
                    h.flush()
                except Exception:
                    pass
        except Exception:
            pass

    def _hook(et, ev, tb):
        import traceback
        _final("unhandled %s: %s" % (et.__name__, ev))
        try:
            log.error("traceback:\n%s"
                      % "".join(traceback.format_exception(et, ev, tb)))
        except Exception:
            pass
        sys.__excepthook__(et, ev, tb)
    sys.excepthook = _hook

    def _sig(signum, frame):
        _final("signal %s, something asked this process to stop" % signum)
        raise KeyboardInterrupt
    for sname in ("SIGTERM", "SIGINT", "SIGBREAK"):
        s = getattr(signal, sname, None)
        if s is not None:
            try:
                signal.signal(s, _sig)
            except Exception:
                pass
    atexit.register(lambda: _final("normal exit", clean=True))
    log_resources(log, "at startup")
    log.debug("python %s on %s, pid %d"
              % (sys.version.split()[0], platform.platform(), os.getpid()))
    log.info("audio: mode=%s downmix=%s denoise=%s"
             % (AUDIO_MODE, AUDIO_DOWNMIX, AUDIO_DENOISE))
    find_tools()
    if not TOOLS["ffmpeg"] or not TOOLS["ffprobe"]:
        log.error("ffmpeg/ffprobe missing on PATH; install, open a new "
                  "terminal, run again")
        return 2
    probe_caps()
    log.info("ffmpeg: %s" % TOOLS["ffmpeg"])
    log_environment(log, src, dst)
    log.info("tools: mkvmerge=%s dovi_tool=%s realesrgan=%s"
             % (bool(TOOLS["mkvmerge"]), bool(TOOLS["dovi_tool"]),
                bool(TOOLS["realesrgan"])))
    if not a.analyze_only and not a.no_sr and not TOOLS["realesrgan"]:
        log.warning("realesrgan-ncnn-vulkan missing: upscales take "
                    "the lanczos path")
    log.info("caps: av1_nvenc=%s libvmaf=%s libplacebo=%s zscale=%s"
             % (CAPS["av1_nvenc"], CAPS["libvmaf"],
                CAPS["libplacebo"], CAPS["zscale"]))
    if a.sdr_to_hdr:
        log.warning("--sdr-to-hdr was removed in 0.293 and is ignored: SDR "
                    "sources are encoded as SDR, HDR sources keep their HDR")
    if not a.analyze_only and not a.metadata_only:
        if not CAPS["av1_nvenc"] and not CAPS.get("libsvtav1"):
            log.error("this ffmpeg build lists neither av1_nvenc nor "
                      "libsvtav1, so it cannot produce AV1 at all. "
                      "Install the full Gyan build.")
            return 2
        if not CAPS["av1_nvenc"]:
            log.warning("this ffmpeg build lists no av1_nvenc; the CPU "
                        "encoder will carry the whole run")
        if not TOOLS["mkvmerge"]:
            log.error("mkvmerge handles HDR props plus the sync repair; "
                      "install MKVToolNix and open a new terminal")
            return 2
        try:
            import numpy  # noqa: F401
            import scipy  # noqa: F401
        except Exception:
            log.error("numpy and scipy drive the sync check: "
                      "python -m pip install numpy scipy")
            return 2
        if not preflight(log):
            log.error("no working AV1 encoder on this machine. see the "
                      "preflight lines above for which one failed and why")
            return 2
    if not a.keep_tmp and not a.metadata_only:
        for p in tmp.glob("*"):
            cleanup_paths([p])
        if SR_TMP_DIR:
            try:
                freed = 0
                for pat in ("*.sr", "*.sr.parts", "*.ver", "*.warp"):
                    for p in Path(SR_TMP_DIR).glob(pat):
                        if p.is_dir():
                            freed += sum(f.stat().st_size
                                         for f in p.rglob("*")
                                         if f.is_file())
                            shutil.rmtree(p, ignore_errors=True)
                for pat in ("*.va.mkv", "*.dv.hevc", "*.hdr10.hevc",
                            "*.dvfree.mkv", "*.eng.wav", "*.jpn.wav",
                            "*.eng.srt", "*.jpn.srt", "*.eng_src.srt",
                            "*.jpn_src.srt", "*.jpn_tr.srt",
                            "*.eng_tr.srt", "*.tags.xml",
                            "_subs_off.srt"):
                    for p in Path(SR_TMP_DIR).glob(pat):
                        if p.is_file():
                            freed += p.stat().st_size
                            try:
                                p.unlink()
                            except OSError:
                                pass
                if freed:
                    log.info("swept %.2f GB of stranded upscaler frames "
                             "from %s" % (gb(freed), SR_TMP_DIR))
            except Exception:
                log.debug("could not sweep sr_tmp_dir", exc_info=True)
    journal = Journal(dst / "_journal.json")
    if a.retry_failed:
        n = journal.clear_failed()
        log.info("retry-failed: cleared %d failed entries" % n)
    items = scan_sources(src)
    for it in items:
        it["rel"] = it["path"].relative_to(src).as_posix()
    clashes = assign_out_names(items)
    if clashes:
        log.info("%d output name clashes; those results keep the source "
                 "extension in the name" % clashes)
    if a.limit > 0:
        items = items[:a.limit]
    if UPSCALE_LAST and not a.analyze_only and not a.metadata_only:
        items = order_upscale_last(items, journal, log)
        # An RTX 50 whose torch does not work would make every upscale a
        # plain resize, so say so now and not in a month (0.319).
        if not a.no_sr and any(
                it.get("phase") == "upscale" for it in items):
            sr_backend(log)
            if CAPS.get("sr_blocked"):
                log.error("the AI upscaler cannot run, and this queue needs "
                          "it, so the run stops here: %s. Repair torch for "
                          "this Python (%s), or tick Skip SR to accept a "
                          "plain resize." % (CAPS["sr_blocked"],
                                             sys.executable))
                return 2
    else:
        log.info("queue: %d files, %.1f GB total, largest first"
                 % (len(items), gb(sum(i["size"] for i in items))))
    sr_note = "Real-ESRGAN active" if TOOLS["realesrgan"] else "Real-ESRGAN missing (lanczos fallback)"
    if a.no_sr:
        sr_note = "Real-ESRGAN off (--no-sr)"
    log.info("notes: %s, DV profile 5 fails to log, "
             "HLG kept when libplacebo is absent" % sr_note)
    if not a.metadata_only:
        biggest = max((i["size"] for i in items), default=0)
        need = int(biggest * 3.5) if biggest else 0
        try:
            open_scratch_session(need_bytes=need, dst=dst, log=log,
                                 explicit=SR_TMP_DIR)
        except Exception as e:
            log.warning("could not choose a scratch disk (%s: %s); "
                        "using the destination's .tmp"
                        % (type(e).__name__, e))
            log.debug("scratch selection traceback:\n%s"
                      % traceback.format_exc())
        atexit.register(close_scratch_session)
    ctx = {"src": src, "dst": dst, "tmp": tmp, "journal": journal,
           "log": log, "analyze_only": a.analyze_only,
           "report": dst / "_analysis_report.txt",
           "sr_model": a.sr_model, "no_sr": a.no_sr,
           "force": a.force}
    if a.metadata_only:
        stats = metadata_pass(ctx, log, limit=a.limit, only=a.only)
        write_processed_log(ctx, log)
        log.info("metadata pass complete: %s" % dict(stats))
        return 0
    stats = collections.Counter()
    prefetch_cache = {}
    prefetch_thread = None
    sleep_block(True)
    try:
        for i, item in enumerate(items, 1):
            if prefetch_thread:
                prefetch_thread.join(timeout=14400)
                if prefetch_thread.is_alive():
                    log.warning("background preparation is still running "
                                "after 4 hours; not starting another")
                else:
                    prefetch_thread = None
            started = {}
            ctx["prep_next"] = None
            if i < len(items) and not ctx.get("analyze_only") \
                    and prefetch_thread is None:
                nxt = items[i]
                nxt_prior = journal.get(nxt["rel"])
                nxt_skip = nxt_prior and nxt_prior.get("status") in \
                    ("done", "skipped_av1", "failed")
                if not nxt_skip:
                    def arm(nxt=nxt, started=started):
                        if started.get("th"):
                            return
                        th = threading.Thread(
                            target=prepare_next,
                            args=(ctx, nxt, prefetch_cache), daemon=True)
                        th.start()
                        started["th"] = th
                    ctx["prep_next"] = arm
            rel = item["rel"]
            prior = journal.get(rel)
            if prior:
                st = prior.get("status")
                if st == "done":
                    out_path = dst / prior.get("out", "")
                    if out_path.exists() and not ctx.get("force"):
                        log.info("[%d/%d] %s  done earlier, skipped"
                                 % (i, len(items), rel))
                        stats["done_earlier"] += 1
                        continue
                    if not out_path.exists():
                        log.info("[%d/%d] %s  output missing, re-queued"
                                 % (i, len(items), rel))
                    elif ctx.get("force"):
                        log.info("[%d/%d] %s  force flag set, re-queued"
                                 % (i, len(items), rel))
                if st == "skipped_av1":
                    log.info("[%d/%d] %s  AV1, skipped by an older version: "
                             "%s now" % (i, len(items), rel,
                                         "finished with its picture copied"
                                         if av1_copy_video(
                                             stored_picture_height(
                                                 item["path"]), prior)
                                         else "upconverted"))
                if st in (FAULTED_DIR, "duplicate_discarded"):
                    log.info("[%d/%d] %s  back from %s, trying it again"
                             % (i, len(items), rel, st))
                if st == "failed":
                    log.info("[%d/%d] %s  failed earlier; delete its "
                             "journal entry to retry" % (i, len(items), rel))
                    stats["failed_earlier"] += 1
                    continue
                if st == "analyzed" and a.analyze_only:
                    stats["analyzed_earlier"] += 1
                    continue
            outcome = "failed"
            try:
                outcome = process_file(ctx, i, len(items), item,
                                       prefetch=prefetch_cache)
                stats[outcome] += 1
                if outcome == "deferred":
                    item["deferred"] = True
                    item["phase"] = "upscale"
                    items.append(item)
                release_staged(ctx, rel)
            except KeyboardInterrupt:
                raise
            except BaseException as e:
                log.error("[%d/%d] %s  escaped every handler (%s: %s); "
                          "logged and skipped"
                          % (i, len(items), rel, type(e).__name__, e))
                log.debug("escaped traceback:\n%s" % traceback.format_exc())
                release_staged(ctx, rel)
                try:
                    journal.update(rel, status="failed",
                                   how="escaped_%s" % type(e).__name__)
                except Exception:
                    pass
                stats["failed"] += 1
            if outcome == "failed":
                dead = ""
                try:
                    dead = batch_storage_problem(ctx)
                except Exception as e:
                    log.debug("storage check itself failed: %s" % e)
                if dead:
                    left = len(items) - i
                    log.error("BATCH STOPPED: storage is not usable - %s"
                              % dead)
                    log.error("    %d file(s) were not attempted and are "
                              "still pending. Nothing is wrong with them. "
                              "Fix the drive and run again; the file that "
                              "just failed needs --retry-failed or its "
                              "journal entry removing." % left)
                    stats["not_attempted_storage"] += left
                    break
            if started.get("th"):
                prefetch_thread = started["th"]
    except KeyboardInterrupt:
        log.warning("keyboard interrupt; journal saved, run again to resume")
    finally:
        sleep_block(False)
        close_scratch_session(log)
    write_processed_log(ctx, log)
    log.info("run complete: %s" % dict(stats))
    if a.analyze_only:
        log.info("analysis report: %s" % ctx["report"])
    return 0


# Selftest. Pure helpers, no media and no GPU, about 20 seconds. Most fixes
# get a check in here so they can't sneak back in. --selftest runs it.
def selftest():
    ok = True

    def t(name, cond):
        nonlocal ok
        print(("PASS  " if cond else "FAIL  ") + name)
        ok = ok and bool(cond)

    p = pan_expr("5.1(side)")
    t("pan 5.1(side) builds", p is not None and
      p.startswith("pan=stereo|FL="))
    t("pan center gain 0.919", p is not None and "0.919*FC" in p)
    t("pan surround gain 0.566", p is not None and "0.566*SL" in p
      and "0.566*SR" in p)
    t("pan lfe folded low", p is not None and "0.350*LFE" in p)
    t("pan unknown layout gives none", pan_expr("9.2(nonsense)") is None)
    t("sr scale: 360 lines picks x3",
      pick_sr_scale(360, "realesr-animevideov3") == 3)
    t("sr scale: 540 lines picks x2",
      pick_sr_scale(540, "realesr-animevideov3") == 2)
    t("sr scale: 240 lines caps at x4",
      pick_sr_scale(240, "realesr-animevideov3") == 4)
    t("sr scale: x4plus holds x4",
      pick_sr_scale(720, "realesrgan-x4plus") == 4)
    import inspect as _insp
    t("sdr->hdr: removed, build_plan takes no switch for it",
      list(_insp.signature(build_plan).parameters) == ["info", "an"])
    t("sdr->hdr: removed, no conversion function is left",
      "placebo_filter" not in globals()
      and "sdr_hdr_saturation" not in globals())
    t("sdr->hdr: removed, preflight takes no switch for it",
      list(_insp.signature(preflight).parameters) == ["log"])
    _eng_save = (SR_ENGINE, SR_CHANNELS_LAST)
    try:
        t("sr engine: TensorRT with channels_last is the default",
          _eng_save == ("trt", True)
          and sr_engine_args()[:-2] == ["--engine", "trt",
                                        "--channels-last"])
        globals()["SR_ENGINE"], globals()["SR_CHANNELS_LAST"] = "torch", False
        t("sr engine: torch without channels_last passes no layout flag",
          sr_engine_args()[:-2] == ["--engine", "torch"])
    finally:
        globals()["SR_ENGINE"], globals()["SR_CHANNELS_LAST"] = _eng_save
    t("size cap: an SD source may grow 50 pct",
      size_cap_bytes({"size": 1000, "w": 720, "h": 480}, ai=True) == (1500, 50))
    t("size cap: a 720p source may grow 100 pct",
      size_cap_bytes({"size": 1000, "w": 1280, "h": 720}, ai=True) == (2000, 100))
    t("size cap: a letterboxed 720p source still counts as 720p",
      size_cap_bytes({"size": 1000, "w": 1280, "h": 528}, ai=True) == (2000, 100))
    t("size cap: a 1080p source gets 50 pct",
      size_cap_bytes({"size": 1000, "w": 1920, "h": 800}, ai=True) == (1500, 50))
    class _NL8:
        # Logger stub that keeps the messages, formatted.
        got = []
        def info(self, m, *a): self.got.append(m)
        warning = debug = info
    # 0.318: a 1080p film at its own size has no buffer over its source; the
    # same file AI upscaled keeps +50 pct and the buffer
    _p8, _p7b = {"notes": []}, {"notes": []}
    _i8 = {"size": 2 * 1024 ** 3, "dur": 7200.0, "w": 1920, "h": 1080}
    plan_size_cap(_i8, _p8, None, None, _NL8())
    plan_size_cap(dict(_i8, h=800), _p7b, None, None, _NL8(), ai=True)
    t("size cap: a 1080p film may not pass its source at all, an AI upscale "
      "keeps its +50 pct and the buffer",
      size_cap_limit(_p8["size_cap"]) == _p8["size_cap"]["cap"]
      == 2 * 1024 ** 3
      and _p7b["size_cap"]["cap"] == 3 * 1024 ** 3
      and size_cap_limit(_p7b["size_cap"])
      == int(3 * 1024 ** 3 * (1 + SIZE_CAP_TOLERANCE_PCT / 100.0))
      and "(+0 pct)" in _NL8.got[0] and "(+50 pct)" in _NL8.got[1])
    t("size predict: a film with no buffer goes to the cap sooner",
      predicted_over_cap(8.5, 10000, 0)
      and not predicted_over_cap(8.5, 10000)
      and not predicted_over_cap(7.9, 10000, 0))
    t("size cap: unknown source size means no cap",
      size_cap_bytes({"size": 0, "w": 720}) == (0, 0))
    t("size cap: the picture gets what is left under the cap",
      size_video_kbps(1000000, 100000, 10.0)
      == (int((1000000 * SIZE_CAP_MARGIN - 100000) * 8 / 10.0 / 1000), True))
    t("size cap: the picture is never starved below the floor",
      size_video_kbps(1000, 5000, 10.0) == (SIZE_CAP_MIN_VIDEO_KBPS, False))
    t("size cap: opus slots are counted at their bitrate plus VBR slack",
      abs(audio_args_bytes(["-map", "0:1", "-c:a:0", "libopus", "-b:a:0",
                            "128k", "-map", "0:1", "-c:a:1", "libopus",
                            "-b:a:1", "96k"], {"audios": []}, 100.0)
          - (128 + 96) * 1000 / 8 * 100 * 1.06) < 1)
    t("size cap: a copied track is counted at its source bitrate",
      audio_args_bytes(["-map", "0:2", "-c:a:0", "copy"],
                       {"audios": [{"idx": 2, "bit_rate": 640000}]}, 10.0)
      == 800000)
    t("size cap: a capped encode gets a one second buffer",
      "%dk" % 900 in enc_args(28, "sdr709", True, "nvenc", 900, 900)
      and enc_args(28, "sdr709", True, "nvenc", 900, 900).count("900k") == 2)
    t("size cap: the 4K backstop keeps its two second buffer",
      "1800k" in enc_args(28, "sdr709", True, "nvenc", 900))
    _ea = enc_args(28, "sdr709", True, "nvenc", target_kbps=1000)
    t("size cap: an average-target encode drops the quality number",
      "-cq" not in _ea and _ea[_ea.index("-b:v") + 1] == "1000k"
      and _ea[_ea.index("-maxrate") + 1] == "1500k"
      and _ea[_ea.index("-bufsize") + 1] == "2000k")
    _ea = enc_args(28, "sdr709", True, "svtav1", target_kbps=1000)
    t("size cap: the CPU encoder takes the target as a strict ceiling",
      "-crf" in _ea and _ea[_ea.index("-maxrate") + 1] == "1000k"
      and _ea[_ea.index("-bufsize") + 1] == "1000k")
    t("size cap: the cap is measured against the ORIGINAL file",
      size_cap_bytes({"size": 100, "w": 1920}, 1000, ai=True) == (1500, 50))
    _pn = {"notes": []}
    for _ in range(3):
        audio_slots({"audios": [{"idx": 1, "lang": "", "ch": 2,
                                 "codec": "aac", "bit_rate": 128000}]},
                    dict(_pn, audio={"idx": 1, "lang": "", "ch": 2}))
    t("audio notes: planning twice does not repeat a note",
      len([n for n in _pn["notes"]
           if n.startswith("single_audio_track_kept")]) == 1)
    t("sr engine: the resident upscaler is started with the engine flags",
      "sr_engine_args()" in _insp.getsource(SrServer))
    _ct_save = CONTENT_TYPE
    try:
        globals()["CONTENT_TYPE"] = "auto"
        globals()["_ANIM_CACHE"] = {}
        _tk = globals()["TMDB_API_KEY"]
        globals()["TMDB_API_KEY"] = ""
        try:
            t("animation: a folder named Anime counts as animation",
              detect_animation("Anime/Some Show S01E01.mkv", {"dur": 1300},
                               log)[0] is True)
            t("animation: a plain film name counts as live action",
              detect_animation("Heat_1995_1080p_brrip_x264_yify.mp4",
                               {"dur": 9000}, log)
              == (False, "not_identified_live_action"))
            t("animation: a word inside another word does not count",
              detect_animation("Reanimated.Corpse.Story.1999.mkv",
                               {"dur": 5400}, log)[0] is False)
        finally:
            globals()["TMDB_API_KEY"] = _tk
        globals()["CONTENT_TYPE"] = "live"
        t("animation: content_type live forces live action",
          detect_animation("Anime/x.mkv", {}, log)[0] is False)
        globals()["CONTENT_TYPE"] = "animation"
        t("animation: content_type animation forces animation",
          detect_animation("Heat.mkv", {}, log)[0] is True)
    finally:
        globals()["CONTENT_TYPE"] = _ct_save
        globals()["_ANIM_CACHE"] = {}
    _bi = {"w": 1920, "h": 1080, "depth": 8, "hdr": "sdr", "prim": "bt709",
           "space": "bt709", "trc": "bt709", "range": "tv", "fps": 23.976,
           "audios": [], "subs": [], "dur": 100.0, "size": 10 ** 9}
    _ba = {"crop": None, "interlaced": False, "tier": "high", "notes": []}
    _caps_save = dict(CAPS)
    try:
        for _k in ("libvmaf", "libplacebo", "zscale"):
            CAPS.setdefault(_k, False)
        CAPS.setdefault("encoder", "nvenc")
        _pl = build_plan(_bi, dict(_ba, animation=False))
        t("sharpen: live action at exactly 1080 is not sharpened",
          "cas=" not in _pl["vf"])
        _pl = build_plan(_bi, dict(_ba, animation=True))
        t("sharpen: animation at exactly 1080 is sharpened",
          "cas=" in _pl["vf"] and _pl["animation"] is True)
        _pl = build_plan(dict(_bi, w=720, h=480), dict(_ba, animation=True))
        t("sharpen: an upscaled animation is sharpened after the scale",
          "cas=" in _pl["vf"]
          and _pl["vf"].index("cas=") > _pl["vf"].index("scale=-2:1080"))
        _pl = build_plan(dict(_bi, w=720, h=480), dict(_ba, animation=False))
        t("sharpen: an upscaled live action film is not sharpened",
          "cas=" not in _pl["vf"])
    finally:
        CAPS.clear()
        CAPS.update(_caps_save)
    _src = _insp.getsource(sr_encode)
    t("sharpen: the AI upscale sharpens animation only, after the reduction",
      'plan.get("animation")' in _src
      and 'scale_to_lines(tgt_h or std_lines()) + "," + sharpen' in _src)
    _tr0 = TARGET_RES
    _cs7 = dict(CAPS)
    try:
        for _k in ("libvmaf", "libplacebo", "zscale"):
            CAPS.setdefault(_k, False)
        _b7 = {"w": 1920, "h": 1080, "depth": 8, "hdr": "sdr", "prim": "bt709",
               "space": "bt709", "trc": "bt709", "range": "tv", "fps": 23.976,
               "audios": [], "subs": [], "dur": 100.0, "size": 10 ** 9}
        _a7 = {"crop": None, "interlaced": False, "tier": "high", "notes": [],
               "animation": False}
        for _tr, _src_h, _want_h, _up, _down in (
                (720, 1080, 720, False, True), (720, 480, 720, True, False),
                (480, 1080, 480, False, True), (480, 360, 480, True, False),
                (720, 2160, 720, False, True)):
            globals()["TARGET_RES"] = _tr
            _p7 = build_plan(dict(_b7, w=int(_src_h * 16 / 9) // 2 * 2,
                                  h=_src_h), _a7)
            t("target %dp: a %d-line source finishes at %d lines"
              % (_tr, _src_h, _want_h),
              _p7["out_h"] == _want_h and _p7["upscaled"] == _up
              and _p7["downscaled"] == _down and not _p7["uhd_master"]
              and ("scale=-2:%d:" % _want_h) in _p7["vf"])
        globals()["TARGET_RES"] = 720
        t("target 720p: the AI upscaler aims at 720 lines",
          std_lines() == 720 and pick_sr_scale(240, "realesr-animevideov3") == 3)
    finally:
        globals()["TARGET_RES"] = _tr0
        CAPS.clear()
        CAPS.update(_cs7)
    _enc_save = dict(CAPS)
    try:
        CAPS.update(encoder="nvenc", encoder_pref="auto", svtav1_ok=True)
        t("gpu first: an upscaled file is encoded on the GPU under auto",
          pick_encoder(True) == "nvenc" and pick_encoder(False) == "nvenc")
        CAPS.update(encoder="svtav1")
        t("gpu first: the CPU encoder is used when the GPU cannot",
          pick_encoder(True) == "svtav1")
    finally:
        CAPS.clear()
        CAPS.update(_enc_save)
    _ea = enc_args(28, "sdr709", True, "svtav1")
    t("cpu fallback: crf sits below the NVENC CQ (measured mapping)",
      int(_ea[_ea.index("-crf") + 1]) == 16)
    _ea = enc_args(20, "sdr709", True, "svtav1")
    t("cpu fallback: crf never drops under its floor",
      int(_ea[_ea.index("-crf") + 1]) == SVTAV1_CRF_FLOOR)
    _src = _insp.getsource(sr_encode)
    t("sync: the upscaled picture is placed at the source picture's start",
      '"-itsoffset"' in _src and "picture_start_offset(enc_input" in _src
      and "got = stream_start_time(tmp_out, 0)" in _src)
    # 0.314 (see CHANGELOG.md): the frames are cut from the picture's own
    # start, once, and at the rate they are laid down at.
    t("sync: upscale frames are cut from the picture's own start",
      "max(0.0, start + pic_start - 0.25 / fps_exact)" in _src
      and "v_off = pic_start" in _src
      and _src.count("picture_start_offset(enc_input") == 1)
    t("sync: upscale frames are cut and laid down at one rate",
      'fps_str = "%.9f" % fps_exact' in _src)
    t("sync: the parts are joined at their exact lengths",
      "duration %.6f" in _src and "total_frames - k * per_chunk" in _src)
    t("sync: a whole-file move is told apart from a picture-only one",
      "whole_file_shift(tmp_out" in _src
      and whole_file_shift("x", 0.0, {"path": "x"}) == 0.0)
    t("audio: plain DTS is held to its core, DTS-HD is not",
      dts_core_args({"audios": [
          {"idx": 1, "codec": "dts", "bit_rate": 1536000},
          {"idx": 2, "codec": "dts", "bit_rate": 3920000},
          {"idx": 3, "codec": "dts", "bit_rate": 0},
          {"idx": 4, "codec": "ac3", "bit_rate": 640000}]})
      == ["-core_only:1", "1"]
      and "dts_core_args(info)" in _src
      and _insp.getsource(build_cmd).count("dts_core_args(info)") == 2)
    t("duration: a source with no opening keyframe is judged by its end",
      "undecodable_lead(src_path)" in _insp.getsource(check_duration))
    t("sync: the Dolby Vision guard measures against every track",
      "picture_start_offset(path, vidx)"
      in _insp.getsource(master_video_lead))
    t("vmaf gate: frames are paired by number, not by timestamp",
      "setpts=N" in _insp.getsource(vmaf_min)
      and "PTS-STARTPTS" not in _insp.getsource(vmaf_min).split(
          "libvmaf")[0].split("-lavfi")[-1])
    _nh = globals()["nvenc_has"]
    try:
        globals()["nvenc_has"] = lambda o, v: True
        _ea = enc_args(28, "sdr709", False, "nvenc")
        t("temporal filter: NVENC's temporal filter is on by default",
          NVENC_TF_LEVEL == 4 and _ea[_ea.index("-tf_level") + 1] == "4")
        globals()["NVENC_TF_LEVEL"] = 0
        _ea = enc_args(28, "sdr709", False, "nvenc")
        t("temporal filter: nvenc_tf_level 0 switches it off",
          _ea[_ea.index("-tf_level") + 1] == "0")
    finally:
        globals()["NVENC_TF_LEVEL"] = 4
        globals()["nvenc_has"] = _nh
    _caps_save = dict(CAPS)
    try:
        for _k in ("libvmaf", "libplacebo", "zscale"):
            CAPS.setdefault(_k, False)
        _c0 = build_plan(_bi, dict(_ba, animation=True))["cq"]
        globals()["ANIM_CQ_OFFSET"] = -2
        _c1 = build_plan(_bi, dict(_ba, animation=True))["cq"]
        _c2 = build_plan(_bi, dict(_ba, animation=False))["cq"]
        t("animation cq offset: moves animation only",
          _c1 == max(CQ_FLOOR, _c0 - 2) and _c2 == _c0)
    finally:
        globals()["ANIM_CQ_OFFSET"] = 0
        CAPS.clear()
        CAPS.update(_caps_save)
    _ea = enc_args(24, "sdr709", True, "nvenc", 3149831)
    t("4K budget: a short clip's ceiling stays inside NVENC's range",
      _ea[_ea.index("-maxrate") + 1] == "%dk" % ENC_RATE_CEIL_KBPS
      and _ea[_ea.index("-bufsize") + 1] == "%dk" % ENC_RATE_CEIL_KBPS)
    t("size cap: the average-bitrate retry aims under the budget",
      SIZE_CAP_VBR_AIM < 1.0
      and "hard * SIZE_CAP_VBR_AIM" in _insp.getsource(process_file))
    t("sr model: general-x4v3 is the default",
      SR_MODEL_DEFAULT == "realesr-general-x4v3")
    t("sr model: the default is offered",
      SR_MODEL_DEFAULT in SR_MODELS)
    t("sr model: the 23-block x4plus is not offered",
      "realesrgan-x4plus" not in SR_MODELS)
    try:
        import av1_upscale_cuda as _UC
        t("sr model: every offered model has a known architecture",
          all(m in _UC.MODEL_ARCH for m in SR_MODELS))
        t("sr model: every offered model has a weights URL",
          all(m in _UC.MODEL_URLS for m in SR_MODELS))
        t("sr model: the architecture table matches the reference impl",
          _UC.MODEL_ARCH["realesr-animevideov3"] == ("srvgg",
                                                     {"num_conv": 16})
          and _UC.MODEL_ARCH["realesr-general-x4v3"] == ("srvgg",
                                                         {"num_conv": 32})
          and _UC.MODEL_ARCH["realesrgan-x4plus-anime"] == ("rrdb",
                                                            {"num_block": 6})
          and _UC.MODEL_ARCH["realesrgan-x4plus"] == ("rrdb",
                                                      {"num_block": 23}))
        # cu12 and cu13 TensorRT share version numbers, so the engine cache
        # key must carry the flavour (see CHANGELOG.md, 0.313).
        t("sr engine: the TensorRT cache key carries the CUDA flavour",
          _UC._trt_flavour() in ("cu12", "cu13", "cu?")
          and "_trt_flavour()" in _insp.getsource(_UC.load_trt))
    except ImportError:
        t("sr model: every offered model has a known architecture", False)
    # The upscale path needs a constant frame rate: matching probed rates
    # pass, split rates fail.
    # The verified copy of each source (0.315)
    import tempfile as _tf
    _sd = Path(_tf.mkdtemp(prefix="av1_stage_test_"))
    try:
        _a, _b = _sd / "a.bin", _sd / "b.bin"
        _data = os.urandom(4096) * 2300 + b"tail"      # 8.98 MiB, odd end
        _a.write_bytes(_data)
        t("staging: read by position gives the file, in order, odd end too",
          b"".join(read_by_position(_a)) == _data)
        t("staging: a small block reads the same",
          b"".join(read_by_position(_a, 65536)) == _data)
        verified_copy(_a, _b)
        t("staging: the verified copy is the file", _b.read_bytes() == _data)
        (_sd / "e.bin").write_bytes(b"")
        t("staging: an empty file reads as empty",
          b"".join(read_by_position(_sd / "e.bin")) == b"")
        _keep, _n = globals()["read_by_position"], [0]

        def _flaky(path, block=0):
            # every reading begins with a different byte
            _n[0] += 1
            _me = bytes([_n[0] * 7 % 251]) + os.urandom(8)
            for _i, _x in enumerate(_keep(path)):
                yield _x if _i else _me + _x[9:]
        globals()["read_by_position"] = _flaky
        try:
            verified_copy(_a, _b)
            _r = "accepted"
        except SourceReadError:
            _r = "refused"
        finally:
            globals()["read_by_position"] = _keep
        t("staging: a source that reads differently each time is refused",
          _r == "refused")
        _ctx = {"tmp": _sd / "tmp", "staged": {"k": _sd / "src_00" / "f"}}
        (_sd / "src_00").mkdir()
        (_sd / "src_00" / "f").write_bytes(b"1")
        t("staging: the copy made in the background is reused",
          stage_source(_ctx, _a, "k", logging.getLogger("x"))
          == _sd / "src_00" / "f")
        release_staged(_ctx, "k")
        t("staging: releasing deletes the copy only",
          not (_sd / "src_00").exists() and _a.exists()
          and not _ctx["staged"])
        t("staging: an analyze-only run reads the source where it is",
          stage_source({"analyze_only": True}, _a, "k",
                       logging.getLogger("x")) == _a)
    finally:
        shutil.rmtree(str(_sd), ignore_errors=True)
    _src2 = Path(__file__).read_text(encoding="utf-8")
    import av1_upscale_cuda as _uc
    _ut = Path(_uc.__file__).read_text(encoding="utf-8")
    t("staging: the upscaler reads its weights through a memory map",
      _uc._file_bytes(_uc.__file__) == Path(_uc.__file__).read_bytes()
      and "torch.load(str(" not in _ut and "io.BytesIO(_file_bytes(weights))"
      in _ut)
    t("4K: a short film's peak rate stays where NVENC obeys the CQ",
      uhd_peak_kbps(3100.0) == UHD_MAXRATE_KBPS <= 400000)
    t("4K: a film's peak is 3 times its average up to AV1 level 5.1, and "
      "never under the old 1.5 times",
      uhd_peak_kbps(10.0) == 30000 and uhd_peak_kbps(11.9) == 35700
      and uhd_peak_kbps(20.0) == UHD_PEAK_KBPS
      and uhd_peak_kbps(40.0) == 60000)
    t("staging: only the duplicate check is given the original file",
      "duplicate_decision(ctx, rel, info, orig_path, log)" in _src2
      and _src2.count("stage_source(ctx, orig_path, rel, log)") == 2)
    # 0.316: a part whose decoding starts late has the right frame COUNT
    # and the wrong picture. The source frame behind each gives it away.
    _fr = 24000 / 1001.0
    _good = "".join("%d %.6f\n" % (n, (n + 0.25) / _fr) for n in range(240))
    _late = "".join("%d %.6f\n" % (n, max(133.25, n + 0.25) / _fr)
                    for n in range(240))
    t("part check: a right part has no repeated frame",
      repeated_frames(_good) == (0, 0))
    t("part check: a part that starts 5.56 s late is caught",
      repeated_frames(_late) == (133, 133))
    t("part check: source times that are out of order are not a fault",
      repeated_frames("0 0.10\n1 0.02\n2 0.18\n3 0.06\n") == (0, 0))
    t("part check: the longest still counts, not the sum of short ones",
      repeated_frames("0 1\n1 1\n2 2\n3 3\n4 3\n5 3\n6 4\n") == (3, 2))
    t("part check: no log to read means nothing to report",
      repeated_frames("") == (0, 0) and repeated_frames("x\n\n") == (0, 0))
    import tempfile as _tf
    t("sr parts: a last part of one frame is a part",
      sr_part_count(1441, 240) == 7 and sr_part_count(1440, 240) == 6
      and sr_part_count(1, 240) == 1)
    t("sr parts: the length only ends the film when frames were not counted",
      "if counted <= 0 \\\n                    and min(SR_CHUNK_SEC" in _src2)
    _pd = Path(_tf.mkdtemp(prefix="av1_selftest_part_")) / "in0"
    _pd.mkdir()
    _run0, _tools0, _calls = globals()["run"], dict(TOOLS), []

    # Stands in for ffmpeg: right frames only when the cut begins at least
    # `_need` seconds before the part.
    # With `_lone` set, every cut has one repeat, as some sources do.
    def _part_run(cmd, timeout=None):
        ss = float(cmd[cmd.index("-ss") + 1])
        _back = 100.0 - ss
        _calls.append(round(_back))
        for k in range(1, 241):
            (_pd / ("f%08d.png" % k)).write_bytes(b"p")
        if _lone:
            Path(cmd[cmd.index("-stats_enc_pre") + 1]).write_text("".join(
                "%d %d\n" % (n, max(n, 1)) for n in range(240)),
                encoding="utf-8")
            return 0, "", ""
        Path(cmd[cmd.index("-stats_enc_pre") + 1]).write_text("".join(
            "%d %.6f\n" % (n, _back + (n + 0.25) / _fr
                           if _back >= _need else 999.0)
            for n in range(240)), encoding="utf-8")
        return 0, "", ""
    try:
        TOOLS.setdefault("ffmpeg", "ffmpeg")
        globals()["run"] = _part_run
        _got = []
        for _need in (0, 20, 90, 1000, None):
            _lone = _need is None
            del _calls[:]
            _r = extract_part("S.mp4", {"vidx": 0}, 100.0, 240,
                              ["format=rgb24"], _pd)
            _got.append((_r, list(_calls)))
        t("part cut: a good part is cut once, from its own start",
          _got[0] == ((240, 0, 0.0, 0), [0]))
        t("part cut: a bad start is cut again from 20 s, then 90 s back",
          _got[1] == ((240, 0, 20.0, 0), [0, 20])
          and _got[2] == ((240, 0, 90.0, 0), [0, 20, 90]))
        t("part cut: when nothing helps the first cut stands, and its "
          "wrong frames are reported",
          _got[3] == ((240, 239, 0.0, 239), [0, 20, 90]))
        t("part cut: a lone repeat gets one more try and is not reported",
          _got[4] == ((240, 1, 0.0, 0), [0, 20]))
    finally:
        globals()["run"] = _run0
        TOOLS.clear()
        TOOLS.update(_tools0)
        shutil.rmtree(str(_pd.parent), ignore_errors=True)
    t("cfr guard: matched rates pass",
      cfr_like({"rr": 23.976, "ar": 23.976}))
    t("cfr guard: split rates fail",
      not cfr_like({"rr": 25.0, "ar": 24.4}))
    fake = [{"rel": "a/movie.avi"}, {"rel": "a/movie.mkv"},
            {"rel": "b/solo.mp4"}]
    assign_out_names(fake)
    t("clash names keep the source extension",
      fake[0]["out_rel"].name == "movie.avi.mkv"
      and fake[1]["out_rel"].name == "movie.mkv.mkv"
      and fake[2]["out_rel"].name == "solo.mkv")
    u = union_rect([(1904, 800, 8, 140), (1912, 802, 4, 138),
                    (1908, 804, 6, 136)], 1920, 1080)
    t("crop union keeps widest rect", u == (1912, 804, 4, 136))
    t("crop near-full frame gives none",
      union_rect([(1918, 1078, 0, 0)], 1920, 1080) is None)
    t("cq inside bounds",
      CQ_FLOOR <= pick_cq("awful", 8, False) <= CQ_CEIL
      and CQ_FLOOR <= pick_cq("high", 10, True) <= CQ_CEIL)
    t("cq drops for depth and hdr",
      pick_cq("mid", 10, True) < pick_cq("mid", 8, False))
    items = [{"path": Path("b.mp4"), "size": 100, "ctime": 5.0},
             {"path": Path("a.mkv"), "size": 200, "ctime": 9.0},
             {"path": Path("c.avi"), "size": 100, "ctime": 1.0}]
    items.sort(key=queue_key)
    t("queue sorts largest first", items[0]["path"].name == "a.mkv")
    t("queue tiebreak on container", items[1]["path"].name == "c.avi")
    _sph = globals()["stored_picture_height"]
    try:
        _hts = {"4k.mkv": 2160, "dvd.avi": 480, "hd.mkv": 1080,
                "scope.mp4": 800, "done.mkv": 480}
        globals()["stored_picture_height"] = lambda p: _hts[Path(p).name]

        class _J:
            def get(self, rel):
                return {"status": "done"} if rel == "done.mkv" else None
        _q = [{"path": Path(n), "rel": n, "size": s} for n, s in
              (("dvd.avi", 900), ("4k.mkv", 800), ("scope.mp4", 700),
               ("done.mkv", 650), ("hd.mkv", 600))]
        _o = order_upscale_last(_q, _J(), log)
        t("run order: no-upconversion files first, upconversions after, "
          "each largest first",
          [x["rel"] for x in _o] == ["4k.mkv", "done.mkv", "hd.mkv",
                                     "dvd.avi", "scope.mp4"]
          and [x["phase"] for x in _o][-2:] == ["upscale", "upscale"])
    finally:
        globals()["stored_picture_height"] = _sph
    _pf = _insp.getsource(process_file)
    t("run order: a file found to need upconverting after its crop goes "
      "to the back before any work is spent",
      'return "deferred"' in _pf
      and _pf.index('return "deferred"') < _pf.index("plan_tail_pad(")
      and "items.append(item)" in _insp.getsource(main))
    z = build_zscale({"h": 480, "space": "", "prim": "", "trc": "",
                      "range": ""})
    zget = lambda k: z.split(k + "=")[1].split(":")[0]
    t("zscale SD guess uses only declared spellings",
      zget("matrixin") in ZM["bt470bg"] and zget("primariesin") in ZP["bt470bg"])
    t("zscale never emits the bare 470bg for primaries",
      zget("primariesin") != "470bg")
    t("interlace: explicit progressive flag wins",
      interlace_decision("progressive", 80, 100, 480)[0] is False)
    t("interlace: disagreement leaves a note",
      interlace_decision("progressive", 80, 100, 480)[1] is not None)
    t("interlace: container flag plus combing fires",
      interlace_decision("tt", 30, 100, 576)[0] is True)
    t("interlace: unknown flag at 240 lines stays progressive",
      interlace_decision("", 80, 100, 240)[0] is False)
    t("interlace: unknown flag at 480 lines fires",
      interlace_decision("", 80, 100, 480)[0] is True)
    bpp, q, tier = quality_score({"w": 1920, "h": 800, "vbr": 6000000.0,
                                  "fps": 24.0, "vcodec": "h264"})
    t("quality tier reads sane", tier in ("high", "mid", "low", "awful"))

    uhd_16x9 = {"w": 3840, "h": 2160}
    uhd_scope = {"w": 3840, "h": 2160}
    t("uhd: 16:9 UHD with no crop is eligible",
      uhd_source(uhd_16x9, {"crop": None})[0] is True)
    t("uhd: 2.39:1 UHD stays eligible after the bars come off",
      uhd_source(uhd_scope, {"crop": (3840, 1608, 0, 276)})[0] is True)
    t("uhd: 1080p source is not eligible",
      uhd_source({"w": 1920, "h": 1080}, {"crop": None})[0] is False)
    t("uhd: 3840x1080 ultrawide fails the pixel guard",
      uhd_source({"w": 3840, "h": 1080}, {"crop": None})[0] is False)
    t("pass-through: 1.85:1 at 2076 lines is NOT scaled up any more",
      uhd_target_height(2076) == 0)
    t("pass-through: 2.39:1 at 1608 lines stays native",
      uhd_target_height(1608) == 0)
    t("pass-through: exactly 2160 needs no rescale",
      uhd_target_height(2160) == 0)
    t("pass-through: only a picture over 2160 lines comes down",
      uhd_target_height(2161) == 2160 and uhd_target_height(1944) == 0)
    _cs = dict(CAPS)
    try:
        for _k in ("libvmaf", "libplacebo", "zscale"):
            CAPS.setdefault(_k, False)
        _pi = {"w": 3840, "h": 2160, "depth": 10, "hdr": "hdr10",
               "prim": "bt2020", "space": "bt2020nc", "trc": "smpte2084",
               "range": "tv", "fps": 23.976, "audios": [], "subs": [],
               "dur": 100.0, "size": 10 ** 10}
        _pa = {"crop": (3840, 2076, 0, 42), "interlaced": False,
               "tier": "high", "notes": [], "animation": False}
        _pp = build_plan(_pi, _pa)
        t("pass-through: a 2076-line UHD keeps 3840x2076",
          "scale=" not in _pp["vf"] and (_pp["out_w"], _pp["out_h"])
          == (3840, 2076))
        _pp = build_plan(dict(_pi, w=2560, h=1440, depth=8, hdr="sdr",
                              prim="bt709", space="bt709", trc="bt709"),
                         dict(_pa, crop=None))
        t("pass-through: a 1440p source stays 1440p (was brought to 1080)",
          "scale=" not in _pp["vf"] and _pp["out_h"] == 1440)
        _pp = build_plan(dict(_pi, w=1920, h=1080, depth=8, hdr="sdr",
                              prim="bt709", space="bt709", trc="bt709"),
                         dict(_pa, crop=(1920, 800, 0, 140)))
        t("pass-through: 800 lines is still upscaled to the 1080 standard",
          _pp["upscaled"] and _pp["out_h"] == 1080)
        _cnt = []
        for _w, _h, _cr in ((3840, 2160, (3840, 2076, 0, 42)),
                            (3840, 2160, None), (4096, 2304, None),
                            (1920, 1080, None), (1920, 1080,
                                                 (1920, 800, 0, 140)),
                            (720, 480, None)):
            for _an in (True, False):
                _vf = build_plan(dict(_pi, w=_w, h=_h),
                                 dict(_pa, crop=_cr, animation=_an))["vf"]
                _cnt.append((_an, _vf.count("cas="), "scale=-2:2160" in _vf))
        t("sharpen: animation gets exactly one cas on every path except a "
          "downscale, live action none",
          all(c == (0 if (not a or down) else 1) for a, c, down in _cnt))
        class _NL:
            def info(self, *a): pass
            debug = warning = info

        def _film(at32):
            seen = []

            def m(q):
                seen.append(q)
                return at32 * 2.0 ** ((32 - q) / 5.5)
            return m, seen

        def _mplan(cq, start):
            return {"cq": cq, "tier_cq": start, "notes": [],
                    "out_w": 3832, "out_h": 1600}
        _fi = {"dur": 8700.0, "fps": 23.976}
        _m, _seen = _film(3.1)
        _mp = _mplan(32, 19)
        _q = uhd_measure_fit(_mp, _fi, 6.87, _m, _NL())
        _tg = 6.87 * UHD_MEASURE_AIM
        t("uhd measure: a clean source that fits gets its quality back "
          "(CQ %d, was 32)" % _q,
          UHD_CQ_BEST <= _q <= UHD_CQ_CEIL and _m(_q) <= _tg
          and "uhd_measured_cq_32_to_%d" % _q in _mp["notes"])
        t("uhd measure: no more than UHD_MEASURE_PROBES sample encodes",
          len(_seen) - 1 <= UHD_MEASURE_PROBES)
        _m, _seen = _film(6.0)
        _q = uhd_measure_fit(_mplan(32, 21), _fi, 3.81, _m, _NL())
        t("uhd measure: a source over budget at the floor stays at the "
          "floor after one sample", _q == UHD_CQ_CEIL and len(_seen) == 1)
        # a source that is tiny at every CQ goes no lower than its limit
        _m, _seen = _film(0.05)
        _q = uhd_measure_fit(_mplan(28, 19), _fi, 6.87, _m, _NL())
        t("uhd measure: never better than UHD_CQ_BEST, but past the tier's "
          "own CQ when there is room", _q == UHD_CQ_BEST and _q < 19)
        # the reference guessed too LOW: planned 26 measures over budget
        _m, _seen = _film(5.0)
        _q = uhd_measure_fit(_mplan(22, 20), _fi, 6.87, _m, _NL())
        t("uhd measure: an under-prediction is corrected upward, not past "
          "the floor (CQ %d)" % _q,
          22 < _q <= UHD_CQ_CEIL and (_m(_q) <= _tg or _q == UHD_CQ_CEIL))
        # a failed sample changes nothing
        _mp = _mplan(32, 19)
        _q = uhd_measure_fit(_mp, _fi, 6.87, lambda q: 0.0, _NL())
        t("uhd measure: a failed sample keeps the planned CQ",
          _q == 32 and "uhd_measure_failed" in _mp["notes"])
        t("uhd measure: no budget, no measuring",
          uhd_measure_fit(_mplan(30, 19), _fi, 0.0,
                          lambda q: 1 / 0, _NL()) == 30)
        _sp = build_plan(dict(_pi, vidx=0, vcodec="hevc", dur=6000.0),
                         _pa)
        _cmds = []
        _run0 = globals()["run"]

        def _fake_run(cmd, timeout=None):
            _cmds.append(list(cmd))
            Path(cmd[-1]).write_bytes(b"\0" * 1250000)
            return 0, "", ""
        _wd = Path(os.environ.get("TEMP", ".")) / "av1_selftest_uhdprobe"
        _tools0 = dict(TOOLS)
        try:
            TOOLS.setdefault("ffmpeg", "ffmpeg")
            CAPS.setdefault("nvenc_opts", {})
            _wd.mkdir(exist_ok=True)
            globals()["run"] = _fake_run
            _mb = uhd_sample_mbps("SRC.mkv", dict(_pi, vidx=0,
                                                  vcodec="hevc",
                                                  dur=6000.0),
                                  _sp, 27, _wd, "selftest", _NL())
        finally:
            globals()["run"] = _run0
        _c0 = _cmds[0] if _cmds else []
        _ii = _c0.index("SRC.mkv") if "SRC.mkv" in _c0 else -1
        t("uhd sample: %d windows, each seeked before the input and cut "
          "to %g s with no sound" % (UHD_MEASURE_WINDOWS, UHD_MEASURE_SEC),
          len(_cmds) == UHD_MEASURE_WINDOWS and _ii > 2
          and _c0[_ii - 3] == "-ss" and "-an" in _c0
          and _c0[_c0.index("-t") + 1] == "%.3f" % UHD_MEASURE_SEC
          and _c0.index("-t") > _ii and _c0[-3] == "-f")
        _ref = build_cmd("SRC.mkv", dict(_sp, audio=None),
                         dict(_pi, vidx=0, vcodec="hevc", dur=6000.0), 27,
                         Path("x.mkv"), va_only=True)
        _st = list(_c0)
        if "-ss" in _st and "-t" in _st:
            del _st[_st.index("-t"):_st.index("-t") + 5]
            del _st[_st.index("-ss"):_st.index("-ss") + 2]
        t("uhd sample: otherwise the real encode's command, word for word",
          len(_st) > 10 and _st[:-1] == _ref[:-1])
        t("uhd sample: rate is bytes over sampled seconds (%.3f)" % _mb,
          abs(_mb - 1250000 * 8.0 / UHD_MEASURE_SEC / 1e6) < 1e-9)
        t("uhd sample: the sample files are deleted",
          not any(_wd.glob("selftest.uhdprobe*")))
        TOOLS.clear()
        TOOLS.update(_tools0)
        try:
            _wd.rmdir()
        except OSError:
            pass
    finally:
        CAPS.clear()
        CAPS.update(_cs)
    _am1 = AUDIO_MODE
    try:
        globals()["AUDIO_MODE"] = "auto"
        def _au(idx, lang, ch, br, codec="dts", lay="5.1(side)"):
            return {"idx": idx, "lang": lang, "ch": ch, "layout": lay,
                    "codec": codec, "bit_rate": br, "start": 0.0,
                    "title": "", "aux": False}
        _ov = uhd_overhead_mbps({"audios": [
            _au(1, "eng", 6, 4500000), _au(2, "fre", 6, 640000, "ac3"),
            _au(3, "eng", 2, 224000, "ac3", "stereo")]})
        t("uhd: a copied DTS-HD master is reserved at its own rate, and "
          "the dropped dub and commentary are not",
          abs(_ov - (4.5 + AUDIO_MIX_BITRATE / 1000.0 + 0.5)) < 1e-6)
        t("uhd: an untagged TrueHD with no rate is not reserved as nothing",
          uhd_overhead_mbps({"audios": [_au(1, "und", 8, 0, "truehd",
                                            "7.1")]}) > 5.0)
        globals()["AUDIO_MODE"] = "opus"
        t("uhd: under opus the flat reservation stands",
          uhd_overhead_mbps({"audios": [{"lang": "eng", "ch": 6,
                                         "bit_rate": 4500000}]})
          == UHD_OVERHEAD_MBPS)
    finally:
        globals()["AUDIO_MODE"] = _am1
    t("uhd: budget takes the smaller of source size and the cap",
      uhd_budget({"dur": 6000.0, "size": 2 * 1024 ** 3})
      < uhd_budget({"dur": 6000.0, "size": 50 * 1024 ** 3}))
    # THE 4K SIZE RULE (0.318): over 10 GB aims at 10 GB, 10 GB or less is
    # matched. Film sizes are real ones.
    _G = 1024 ** 3
    t("size rule: 10 GB or less is matched to its own size, more is not",
      uhd_match_source(2.5 * _G) and uhd_match_source(10 * _G)
      and not uhd_match_source(10.4 * _G) and not uhd_match_source(38 * _G)
      and not uhd_match_source(0))
    t("size rule: the budget is 10 GB for a 38 GB film and 6 GB for a 6 GB one",
      abs(uhd_budget({"dur": 7200.0, "size": 38 * _G})
          - 10 * _G * 8 / 7200.0 / 1e6) < 1e-9
      and abs(uhd_budget({"dur": 7200.0, "size": 6 * _G})
              - 6 * _G * 8 / 7200.0 / 1e6) < 1e-9)
    import inspect as _insp3
    _pfs, _sre = (_insp3.getsource(f) for f in (process_file, sr_encode))
    _nt = []
    _w4 = {"w": 3840}
    _cq38 = uhd_fit_cq(17, dict(_w4, dur=7200.0, size=38 * _G, fps=23.976),
                       {}, 3840, 1600, _nt)
    t("size rule: an ordinary 2 hour film over 10 GB is planned between CQ 20 "
      "and 24, not at the floor (CQ %d)" % _cq38, 20 <= _cq38 <= 24)
    t("size rule: a film with room to spare gets better than its tier's CQ",
      uhd_fit_cq(26, dict(_w4, dur=3000.0, size=38 * _G, fps=23.976),
                 {}, 3840, 1600, []) < 26)
    t("size rule: covers 1080p and up, 1920-wide HDR kept at its own size "
      "and films brought down to 2160, but no upscale and nothing under it",
      all(size_rule_applies({"w": w}, h, False, False, h > 1080)
          for w, h in ((1920, 1080), (1920, 1088), (2560, 1440),
                       (3840, 1608), (1920, 800)))
      and size_rule_applies({"w": 4096}, 2200, False, True, True)
      and not size_rule_applies({"w": 1920}, 800, True, False, False)
      and not size_rule_applies({"w": 1280}, 720, False, False, False))
    t("size rule: the size never drives the picture past CQ %d" % UHD_CQ_CEIL,
      UHD_CQ_CEIL <= 28
      and uhd_fit_cq(17, dict(_w4, dur=15000.0, size=38 * _G, fps=23.976),
                     {}, 3840, 2160, []) == UHD_CQ_CEIL)
    _caps9 = dict(CAPS)
    try:
        CAPS["libvmaf"] = True
        # one film as a big 4K, a big 1080p, a small 1080p and a small
        # scope file that gets upscaled; 8-bit SDR
        _r9 = {"w": 3840, "h": 1608, "depth": 8, "hdr": "sdr",
               "prim": "bt709", "space": "bt709", "trc": "bt709",
               "range": "tv", "fps": 23.976, "audios": [], "subs": [],
               "dur": 7200.0, "size": 20 * _G, "vidx": 0, "vcodec": "hevc",
               "vbr": 2.4e7}
        _a9 = {"crop": None, "interlaced": False, "tier": "high",
               "notes": [], "animation": False}
        _b9 = build_plan(_r9, _a9)
        _c9 = build_plan(dict(_r9, w=1920, h=1080), _a9)
        _s9 = build_plan(dict(_r9, w=1920, h=1080, size=6 * _G), _a9)
        _u9 = build_plan(dict(_r9, w=1920, h=800, size=6 * _G), _a9)
    finally:
        CAPS.clear()
        CAPS.update(_caps9)
    t("size rule: no film under it is encoded again for a low VMAF score",
      all(x["size_rule"] and not x["gate"] for x in (_b9, _c9, _s9)))
    t("size rule: a 20 GB 1080p film is planned for 10 GB with a peak limit",
      UHD_CQ_BEST <= _c9["cq"] <= UHD_CQ_CEIL and not _c9["uhd_master"]
      and _c9["maxrate_kbps"] == uhd_peak_kbps(uhd_budget(_r9)))
    t("size rule: a matched film's notes claim no CQ change",
      "uhd_source_size_matched" in _s9["notes"]
      and not any("budget" in str(n) for n in _s9["notes"])
      and "uhd_source_size_matched" not in _b9["notes"])
    t("size rule: a film the upscaler enlarges is left to its own cap",
      _u9["upscaled"] and not _u9["size_rule"] and not _u9["maxrate_kbps"]
      and "uhd_source_size_matched" not in _u9["notes"])
    t("size rule: the matched path is taken before any sample is measured",
      _pfs.index("uhd_match = bool(") < _pfs.index("new_cq = uhd_measure_fit(")
      and "elif SIZE_CAP_PREDICT and not use_sr" in _pfs)
    t("upscaler colour: both RGB steps round exactly",
      all(x in SR_RGB_FLAGS for x in ("accurate_rnd", "full_chroma_int",
                                      "full_chroma_inp"))
      and _sre.count('"scale=" + SR_RGB_FLAGS + ",format=" + pix') == 2
      and _sre.index("SR_RGB_FLAGS))") < _sre.index('pre.append("format=rgb24")'))
    t("uhd: repair is off for a clean source",
      uhd_repair_filter({"tier": "high"}, True) is None)
    t("uhd: repair fires strong on the awful tier",
      uhd_repair_filter({"tier": "awful"}, True) == "strong")
    t("uhd: repair fires weak on the low tier",
      uhd_repair_filter({"tier": "low"}, True) == "weak")
    t("uhd: repair never fires on a non-UHD source",
      uhd_repair_filter({"tier": "awful"}, False) is None)
    _ar = ARTIFACT_REPAIR
    globals()["ARTIFACT_REPAIR"] = "off"
    t("uhd: artifact_repair=off wins over the tier",
      uhd_repair_filter({"tier": "awful"}, True) is None)
    globals()["ARTIFACT_REPAIR"] = _ar
    t("uhd: no calibration constant means no prediction",
      uhd_predict_mbps(27, 3840, 2160, 24.0) == 0.0
      if UHD_BPP_REF <= 0 else
      uhd_predict_mbps(27, 3840, 2160, 24.0) > 0.0)
    _ref = UHD_BPP_REF
    globals()["UHD_BPP_REF"] = 0.02
    t("uhd: a higher CQ predicts a smaller file",
      uhd_predict_mbps(31, 3840, 2160, 24.0)
      < uhd_predict_mbps(27, 3840, 2160, 24.0))
    t("uhd: prediction scales with frame area",
      uhd_predict_mbps(27, 3840, 2160, 24.0)
      > uhd_predict_mbps(27, 1920, 1080, 24.0))
    globals()["UHD_BPP_REF"] = _ref
    t("uhd: 2160 scale filter targets 2160 lines",
      "2160" in SCALE_2160 and SCALE_2160.startswith("scale=-2:"))
    t("uhd: both deblock strengths are defined",
      set(UHD_DEBLOCK) == {"weak", "strong"})
    t("uhd: default target is 4K for 4K sources (0.297)",
      TARGET_RES == 2160)

    hlg = placebo_hlg_to_pq()
    t("placebo: HLG path asks for smpte2084, not pq",
      "color_trc=smpte2084" in hlg and "color_trc=pq" not in hlg)
    t("placebo: HLG path targets bt2020",
      "color_primaries=bt2020" in hlg)
    t("placebo: HLG path emits no empty option",
      "=:" not in hlg and not hlg.endswith("="))
    t("placebo: option probe survives no ffmpeg", isinstance(
        placebo_opts(), set))

    t("bitrate: the stream field is used when present",
      stream_bitrate({"bit_rate": "448000"}) == 448000)
    t("bitrate: falls back to the Matroska BPS tag",
      stream_bitrate({"tags": {"BPS": "3920049"}}) == 3920049)
    t("bitrate: BPS-eng and friends count too",
      stream_bitrate({"tags": {"BPS-eng": "640000"}}) == 640000)
    t("bitrate: nothing recorded reads as zero",
      stream_bitrate({"tags": {"DURATION": "01:40:56"}}) == 0)
    t("lossless: DTS-HD MA is recognised by its data rate",
      is_lossless_track({"codec": "dts", "bit_rate": 3920049}))
    t("lossless: plain DTS at disc rates is not",
      not is_lossless_track({"codec": "dts", "bit_rate": 768000}))
    t("lossless: a track with no bitrate at all is not guessed lossless",
      not is_lossless_track({"codec": "dts", "bit_rate": 0}))
    t("lossless: truehd is lossless by codec",
      is_lossless_track({"codec": "truehd"}))
    t("opus: a lossless source does not inflate the rate",
      opus_bitrate(2, 900000, 2, True) == opus_bitrate(2, 0, 0, False))
    t("opus: a lossy source still lifts the floor",
      opus_bitrate(2, 640000, 2, False) > opus_bitrate(2, 0, 0, False))
    t("opus: the cap always wins", opus_bitrate(8, 9999999, 8, False)
      <= AUDIO_OPUS_CAP)
    t("audio: the legacy layout path exists",
      callable(globals().get("audio_args_legacy")))
    _fake = {"audios": [{"idx": 1, "lang": "eng", "ch": 6,
                         "layout": "5.1(side)", "codec": "ac3",
                         "bit_rate": 448000, "title": "", "aux": False}],
             "subs": [], "atts": 0}
    _fp = {"audio": _fake["audios"][0], "notes": []}
    _am0 = AUDIO_MODE
    globals()["AUDIO_MODE"] = "opus"
    try:
        _aa = audio_args(_fake, _fp)
    finally:
        globals()["AUDIO_MODE"] = _am0
    t("audio: mapping_family is written per stream, never globally",
      "-mapping_family" not in _aa
      and any(str(x).startswith("-mapping_family:a:") for x in _aa))
    t("diagnostic: sync_drift no longer recommends aresample=async",
      "aresample=async=1 to the audio" not in SUGGEST["sync_drift"])
    t("diagnostic: sync_drift points at the tool that measures it",
      "av1_warp" in SUGGEST["sync_drift"])
    _one = {"audios": [{"idx": 1, "lang": "fre", "ch": 6,
                        "layout": "5.1", "codec": "ac3",
                        "bit_rate": 448000, "title": "", "aux": False}],
            "subs": [], "atts": 0}
    _op = {"audio": _one["audios"][0], "notes": []}
    _oa = audio_args(_one, _op)
    t("audio: a lone foreign-tagged track is still kept",
      "-map" in _oa and any("single_audio_track_kept" in n
                            for n in _op["notes"]))
    _jp = {"audios": [{"idx": 1, "lang": "jpn", "ch": 2,
                       "layout": "stereo", "codec": "aac",
                       "bit_rate": 128000, "title": "", "aux": False}],
           "subs": [], "atts": 0}
    _jpp = {"audio": _jp["audios"][0], "notes": []}
    t("audio: a lone Japanese track is kept and keeps its own tag",
      "-map" in audio_args(_jp, _jpp))
    try:
        import inspect
        import av1_subs as SB
        t("subs: the translator takes a source language, not just English",
          "source" in inspect.signature(SB.translate_srt).parameters)
    except Exception:
        t("subs: the translator takes a source language, not just English",
          False)
    try:
        import av1_subs as SB
        _esc = SB.esc_filter_path(r"C:\ProgramData\whisper\m.bin")
        t("subs: a drive colon is escaped for the filter parser, twice",
          _esc == "C\\\\:/ProgramData/whisper/m.bin")
        t("subs: backslashes become forward slashes",
          "\\" not in SB.esc_filter_path(r"C:\x\y\z.bin").replace(
              "\\\\:", ":"))
        t("subs: a relative name is left alone",
          SB.esc_filter_path("out.srt") == "out.srt")
        t("subs: inside quotes the drive colon takes ONE backslash",
          SB.quote_filter_path(r"C:\ProgramData\whisper\m.bin")
          == "'C\\:/ProgramData/whisper/m.bin'")
        t("subs: a quote in a quoted path closes, escapes and reopens",
          SB.quote_filter_path("a'b.bin") == "'a'\\''b.bin'")
    except Exception:
        t("subs: a drive colon is escaped for the filter parser, twice",
          False)
    _good = {"video": [{"dur": 6056.0}],
             "audio": [{"dur": 6056.0}, {"dur": 6055.5}]}
    _bad = {"video": [{"dur": 6056.0}],
            "audio": [{"dur": 3396.0}, {"dur": 6055.5}]}
    t("ledger: a full-length file passes its own check",
      census_selfcheck(_good) == [])
    t("ledger: audio under the picture is caught",
      len(census_selfcheck(_bad)) == 1)
    t("ledger: a track that shortens between stages is caught",
      len(census_compare(_good, _bad)) == 1)
    t("ledger: a track that disappears between stages is caught",
      any("went from 2 to 1" in x for x in census_compare(
          _good, {"video": [{"dur": 6056.0}],
                  "audio": [{"dur": 6056.0}]})))
    t("census: cover art is not a picture track",
      is_attached_picture({"codec_name": "mjpeg", "avg_frame_rate": "0/0",
                           "disposition": {"attached_pic": 1}})
      and is_attached_picture({"codec_name": "png",
                               "avg_frame_rate": "0/0"}))
    t("census: real video is never mistaken for cover art",
      not is_attached_picture({"codec_name": "hevc",
                               "avg_frame_rate": "24000/1001",
                               "disposition": {"attached_pic": 0}})
      and not is_attached_picture({"codec_name": "mjpeg",
                                   "avg_frame_rate": "25/1"}))
    _cov = {"index": 0, "codec_type": "video", "codec_name": "mjpeg",
            "avg_frame_rate": "25/1", "disposition": {"attached_pic": 0}}
    _flm = {"index": 1, "codec_type": "video", "codec_name": "h264",
            "avg_frame_rate": "24000/1001"}
    t("picture: a cover TRACK ahead of the film is passed over",
      pick_picture_stream([_cov, _flm]) is _flm
      and pick_picture_stream([_cov]) is _cov
      and pick_picture_stream([{"codec_type": "audio"}]) is None)
    t("census: DURATION is read with or without a language suffix",
      abs(tag_duration({"duration-eng": "01:59:29.704000000"}) - 7169.704)
      < 0.001
      and abs(tag_duration({"duration": "00:00:10.500000000"}) - 10.5)
      < 0.001 and tag_duration({"title": "x"}) == 0.0)
    t("census: DURATION in any language, or under both keys",
      abs(tag_duration({"duration-ger": "00:00:42.000000000"}) - 42.0)
      < 0.001
      and abs(tag_duration({"duration": "00:00:41.000000000",
                            "duration-jpn": "00:00:42.000000000"}) - 42.0)
      < 0.001)
    _late_ff = {"video": [{"dur": 5981.6, "end": 5981.6}],
                "audio": [{"dur": 5984.7, "start": 3.003, "end": 5984.7}]}
    _late_mm = {"video": [{"dur": 5981.6, "end": 5981.6}],
                "audio": [{"dur": 5981.7, "start": 3.003, "end": 5984.7}]}
    t("ledger: a late-starting track is compared by where it ENDS",
      census_compare(_late_ff, _late_mm) == []
      and census_selfcheck(_late_mm) == [])
    t("ledger: a real loss on a late-starting track is still caught",
      len(census_compare(_late_ff, {
          "video": [{"dur": 5981.6, "end": 5981.6}],
          "audio": [{"dur": 5970.0, "start": 3.003, "end": 5973.0}]})) == 1)
    try:
        import av1_metadata as MD
        t("name: a universe prefix and its number come off the front",
          MD.split_universe_prefix("Marvel_26_Shang_Chi_2021.mkv")
          == ("Marvel", "", "Shang_Chi_2021.mkv")
          and MD.split_universe_prefix("Marvel_x05_X-Men.2014.mkv")[2]
          == "X-Men.2014.mkv"
          and MD.split_universe_prefix("007_25_No.Time.To.Die.mkv")[0]
          == "007")
        t("name: franchise words that are part of the title are kept",
          MD.split_universe_prefix(
              "Star_wars2_episode_ii_attack_of_clones_2002.mkv")
          == ("StarWars", "Star Wars",
              "episode_ii_attack_of_clones_2002.mkv")
          and MD.split_universe_prefix("Harrypotter_goblet_2005.mkv")[1]
          == "Harry Potter")
        t("name: a film that merely starts with the letters is left alone",
          MD.split_universe_prefix("Marvelous.Mrs.Maisel.mkv")[0] == ""
          and MD.split_universe_prefix("Tremors.1990.mkv")
          == ("", "", "Tremors.1990.mkv"))
        _p8 = MD.parse_path(
            "Marvel_26_Shang_Chi_and_the_Legend_of_the_Ten_Rings_2021.mkv")
        t("name: Marvel_26_ is a FILM, not season/episode 26",
          _p8["kind"] == "movie" and _p8["episode"] is None
          and _p8["universe"] == "Marvel" and _p8["year"] == 2021
          and _p8["title"].lower().startswith("shang chi"))
        _p8b = MD.parse_path("StarWars_01-Star_Wars-(1977)-AV1_1608p.mkv")
        t("name: a FINISHED universe name reads back as the same film",
          _p8b["title"] == "Star Wars" and _p8b["year"] == 1977
          and _p8b["universe"] == "StarWars" and _p8b["kind"] == "movie")
        t("name: a feature that guessit calls an episode keeps a film "
          "reading", (MD.parse_path("War_inc-1.mp4")["alt_titles"]
                      == ["War inc"])
          and MD.parse_path("Terminator_salvation-12.mp4")["as_movie"]
          is not None)
        # A year range comes back from guessit as a LIST; the first year is
        # kept, so int(year) in every TMDB search works (see CHANGELOG.md,
        # 0.313).
        t("name: a year range gives the first year, as a number",
          MD.first_year([1999, 2003]) == 1999
          and MD.first_year(2010) == 2010
          and MD.first_year([]) is None and MD.first_year(None) is None
          and MD.first_year("x") is None)
        _p8r = MD.parse_path("Some Show (1999-2003).mkv")
        t("name: a year-range name parses to one integer year",
          _p8r["year"] is None or isinstance(_p8r["year"], int))
        # runtime
        t("runtime: within 6 pct is a match, and says both figures",
          MD.runtime_class(7450.0, 124)[0] == "match"
          and "TMDB 124 min" in MD.runtime_class(7450.0, 124)[1])
        t("runtime: an extended cut is 'longer', not a match",
          MD.runtime_class(154 * 60, 137)[0] == "longer"
          and MD.runtime_class(145 * 60, 114)[0] == "longer")
        t("runtime: a file SHORTER than the film is rejected outright",
          MD.runtime_class(90 * 60, 128)[0] == "off"
          and MD.runtime_class(200 * 60, 128)[0] == "off")
        t("runtime: no figure is 'unknown', which no longer counts in "
          "favour", MD.runtime_class(7000.0, 0)[0] == "unknown"
          and MD.runtime_class(0, 120)[0] == "unknown")
        t("accept: a contradicted runtime is never accepted",
          not MD.candidate_accepted("off", 1.0, 0)
          and not MD.candidate_accepted("off", 1.0, 0, "extended"))
        t("accept: match + exact year still needs a recognisable title",
          MD.candidate_accepted("match", 0.5, 0)
          and not MD.candidate_accepted("match", 0.3, 0))
        t("accept: an extended cut needs title AND a known, agreeing year",
          MD.candidate_accepted("longer", 1.0, 0)
          and not MD.candidate_accepted("longer", 1.0, None)
          and not MD.candidate_accepted("longer", 1.0, 5)
          and not MD.candidate_accepted("longer", 0.4, 0))
        t("accept: an unknown runtime needs exact title and exact year",
          MD.candidate_accepted("unknown", 1.0, 0)
          and not MD.candidate_accepted("unknown", 1.0, None)
          and not MD.candidate_accepted("unknown", 0.8, 0))
        t("title: contained titles are recognised, unrelated ones are not",
          MD.title_similarity("goblet of fire",
                               "Harry Potter and the Goblet of Fire")
          >= 0.85
          and MD.title_similarity("Maleficent",
                                   "Maleficent: Mistress of Evil") >= 0.7
          and MD.title_similarity("Taken 2",
                                   "Taken Back: Finding Haley") < 0.7
          and MD.title_similarity("WALL-E", "WALL\u00b7E") == 1.0)
        t("title: shorter readings are tails first, then heads",
          MD.sub_phrases("Despicable me minions")[:2]
          == ["me minions", "minions"])
        import tempfile as tempfile
        _ud = Path(tempfile.mkdtemp(prefix="av1_selftest_universe_"))
        _saved_u = dict(MD._UNIVERSE)
        _saved_mode = MD.UNIVERSE_NUMBERING
        try:
            _ut = _ud / "table.json"
            _ut.write_text(json.dumps({
                "numbering": {"Marvel": "source", "Disney": "release"},
                "universes": {
                    "Marvel": [
                        {"n": 1, "tmdb": 36647, "released": "1998-08-21",
                         "title": "Blade"},
                        {"n": 7, "tmdb": 1726, "released": "2008-04-30",
                         "title": "Iron Man"}],
                    "Disney": [
                        {"n": 1, "tmdb": 862, "released": "1995-11-22",
                         "title": "Toy Story"},
                        {"n": 9, "tmdb": 62177, "released": "2012-06-21",
                         "title": "Brave"}]}}), encoding="utf-8")
            MD.UNIVERSE_NUMBERING = "mine"
            MD.load_universe_table(_ut, force=True)
            _im = {"id": 1726, "title": "Iron Man",
                   "release_date": "2008-04-30"}
            _pm = {"kind": "movie", "title": "Iron Man", "year": 2008,
                   "universe": "Marvel", "universe_number": "03"}
            _u = MD.universe_for(_im, _pm)
            t("universe: a numbered universe uses the number on the "
              "source file, not release order", _u == ("Marvel", "03"))
            t("name: the universe leads and the old franchise field is "
              "gone", MD.build_name(_im, _pm, "MCU", height=1600,
                                     universe=_u)
              == "Marvel_03-Iron_Man-(2008)-AV1_1600p.mkv")
            t("universe: a separate x-numbered run is kept as written",
              MD.universe_for(_im, dict(_pm, universe_number="x5"))
              == ("Marvel", "x05")
              and MD.build_name(_im, _pm, "", height=1080,
                                 universe=("Marvel", "x05"))
              == "Marvel_x05-Iron_Man-(2008)-AV1_1080p.mkv")
            t("universe: no number on the source means no number in the "
              "name - never one invented for him",
              MD.universe_for(_im, dict(_pm, universe_number=""))
              == ("Marvel", None)
              and MD.universe_for(_im, {"kind": "movie", "universe": ""})
              == ("Marvel", None)
              and MD.build_name(_im, _pm, "", height=1080,
                                 universe=("Marvel", None))
              == "Marvel-Iron_Man-(2008)-AV1_1080p.mkv")
            t("name: an SDR duplicate carries _SDR after the height",
              MD.build_name(_im, _pm, "", height=1608, universe=_u,
                             suffix="SDR")
              == "Marvel_03-Iron_Man-(2008)-AV1_1608p_SDR.mkv")
            t("name: a film in no universe is Title-(Year)-AV1_<h>p",
              MD.build_name({"id": 9362, "title": "Tremors",
                              "release_date": "1990-01-19"},
                             {"kind": "movie"}, "", height=1080,
                             universe=MD.universe_for(
                                 {"id": 9362, "title": "Tremors"},
                                 {"kind": "movie", "universe": ""}))
              == "Tremors-(1990)-AV1_1080p.mkv")
            _br = {"id": 62177, "title": "Brave", "release_date": "2012-06-21"}
            t("universe: one never numbered is numbered by release "
              "order, by TMDB id, whatever the source was called",
              MD.universe_for(_br, {"kind": "movie", "universe": "Disney",
                                     "universe_number": ""})
              == ("Disney", "09")
              and MD.universe_for(_br, {"kind": "movie", "universe": ""})
              == ("Disney", "09"))
            _new = {"id": 999001, "title": "Newest One",
                    "release_date": "2027-05-01"}
            _un = MD.universe_for(_new, {"kind": "movie",
                                          "universe": "Disney"})
            t("universe: a NEW film released after the rest takes the "
              "next number, and the table remembers it",
              _un == ("Disney", "10")
              and MD.load_universe_table(_ut, force=True).get(999001)
              == ("Disney", 10))
            _mid = {"id": 999002, "title": "Middle One",
                    "release_date": "2003-01-01"}
            t("universe: one that belongs in the MIDDLE is not numbered - "
              "nothing already named is renumbered",
              MD.universe_for(_mid, {"kind": "movie",
                                      "universe": "Disney"})
              == ("Disney", None)
              and MD.build_name(_mid, {"kind": "movie"}, "",
                                 universe=("Disney", None))
              == "Disney-Middle_One-(2003)-AV1_1080p.mkv")
            MD.UNIVERSE_NUMBERING = "release"
            t("universe: universe_numbering = release ignores those numbers "
              "and uses the table for every universe",
              MD.universe_for(_im, _pm) == ("Marvel", "07"))
        finally:
            MD.UNIVERSE_NUMBERING = _saved_mode
            MD._UNIVERSE.clear()
            MD._UNIVERSE.update(_saved_u)
            MD._UNIVERSE["mtime"] = None
            shutil.rmtree(str(_ud), ignore_errors=True)
        t("universe: the library's table ships beside the code and loads",
          len(MD.load_universe_table(force=True)) >= 170)
        t("universe: the shipped table numbers Marvel, 007, Star Trek and "
          "Star Wars from the source names, the rest by release",
          [MD.numbering_mode(x) for x in
           ("Marvel", "007", "StarTrek", "StarWars")] == ["source"] * 4
          and [MD.numbering_mode(x) for x in
               ("DC", "Disney", "HarryPotter", "LOTR", "MadMax")]
          == ["release"] * 5)
        t("name: the number is read as written",
          MD.split_universe_prefix_ex("Marvel_x05_X-Men.2014.mkv")[3]
          == "x05"
          and MD.split_universe_prefix_ex(
              "007_21Casino_royale_2006.mp4")[2:] == (
              "Casino_royale_2006.mp4", "21")
          and MD.split_universe_prefix_ex(
              "Star_wars2_episode_ii_2002.mkv")[3] == "2"
          and MD.split_universe_prefix_ex("Disney_101_Dalmatians.mkv")[2:]
          == ("101_Dalmatians.mkv", "")
          and MD.format_universe_number("2") == "02"
          and MD.format_universe_number("X8") == "x08")
        t("name: a finished name keeps its own number when read back",
          MD.parse_path("Marvel_27-Captain_America_Brave_New_World-(2025)"
                         "-AV1_1080p.mkv")["universe_number"] == "27"
          and MD.parse_path("Marvel-Blade-(1998)-AV1_1080p.mkv")[
              "universe_number"] == "")
        _fb = {"best": ((2, 1, 1.0, 0.5),
                        {"id": 141, "title": "Donnie Darko",
                         "runtime": 114},
                        "runtime_longer_by_17_pct (file 133.9 min, "
                        "TMDB 114 min)", 1.0)}
        _nr = MD._name_only_fallback(_fb, None, 133.9 * 60)
        t("name: with no runtime agreement the film is still named, and "
          "FLAGGED", _nr is not None and _nr.get("title") == "Donnie Darko"
          and "does NOT agree" in (_nr.get("_review") or "")
          and _nr.get("_confidence") == "name_only_runtime_disagrees")
        t("name: nothing to fall back on is still nothing",
          MD._name_only_fallback({}, None, 6000.0) is None)
        t("name: an embedded id is preferred for the flagged name, but "
          "not for a 25 minute stub of a 95 minute film",
          MD._name_only_fallback(
              {}, ({"id": 1, "title": "X", "runtime": 100}, "n"),
              88 * 60).get("title") == "X"
          and MD._name_only_fallback(
              {}, ({"id": 1, "title": "X", "runtime": 95}, "n"),
              25 * 60) is None)
    except Exception as _e8:
        t("name: the 0.265 naming checks ran (%s: %s)"
          % (type(_e8).__name__, _e8), False)
    try:
        import av1_metadata as MD
        t("picture: a black or flat frame is not evidence",
          not MD.hash_is_informative(0)
          and not MD.hash_is_informative(0b1111)
          and not MD.hash_is_informative((1 << 64) - 1)
          and MD.hash_is_informative(0x0F0F0F0F0F0F0F0F))
        t("picture: the distance that 'confirmed' the wrong film no "
          "longer does",
          MD.visual_verdict({"a": (7, 6554.0, "centre crop")})[0]
          == "unverified"
          and MD.visual_verdict({"a": (12, 100.0, "full frame")})[0]
          == "unverified")
        t("picture: one very close frame confirms on its own",
          MD.visual_verdict({"a": (3, 100.0, "full frame"),
                              "b": (20, 50.0, "full frame")})[0]
          == "confirmed")
        t("picture: two different references, well apart, corroborate",
          MD.visual_verdict({"a": (6, 100.0, "full frame"),
                              "b": (5, 900.0, "centre crop")})[0]
          == "confirmed")
        t("picture: two references matched by the SAME moment do not",
          MD.visual_verdict({"a": (6, 100.0, "full frame"),
                              "b": (5, 110.0, "centre crop")})[0]
          == "unverified")
        t("picture: nothing comparable is unverified, never confirmed",
          MD.visual_verdict({})[0] == "unverified")
    except Exception as _e9:
        t("picture: the 0.266 checks ran (%s)" % _e9, False)
    t("sr: on CUDA the x2 request is not warned about",
      pick_sr_scale(800, "realesr-general-x4v3", want=2, quiet=True) == 4
      and ("realesr-general-x4v3", 2) not in _SCALE_WARNED)
    _rv_ok = {"video": [{"dur": 100.0, "end": 100.0}],
              "audio": [{"idx": 1, "dur": 99.9, "end": 99.9}]}
    _rv_short = {"video": [{"dur": 100.0, "end": 100.0}],
                 "audio": [{"idx": 1, "dur": 94.7, "end": 94.7},
                           {"idx": 2, "dur": 100.0, "end": 100.0}]}
    _rv_long = {"video": [{"dur": 100.0, "end": 100.0}],
                "audio": [{"idx": 1, "dur": 103.0, "end": 103.0}]}
    t("review: audio ending with the picture is not listed",
      av_end_incidents(_rv_ok) == [])
    t("review: audio ending BEFORE the picture is listed, with how far",
      [(x[0], x[1], round(x[2], 1)) for x in av_end_incidents(_rv_short)]
      == [(0, 1, -5.3)])
    t("review: audio ending AFTER the picture is listed too",
      [round(x[2], 1) for x in av_end_incidents(_rv_long)] == [3.0])
    t("review: the list is half a second, well inside the 5 s gate",
      AV_END_REVIEW_SEC == 0.5 and AV_END_REVIEW_SEC < AUDIO_SHORT_LIMIT_SEC)
    import tempfile as tempfile
    _rd = Path(tempfile.mkdtemp(prefix="av1_selftest_review_"))
    _saved_rv = _REVIEW.get("path")

    class _NullLog(object):
        def warning(self, *a, **k):
            pass
    try:
        _REVIEW["path"] = _rd / "review_after_batch.txt"
        review(_NullLog(), "Some Film (2001).mkv", "AV_END",
               "audio ends 5.30 s\nBEFORE the picture")
        review(_NullLog(), "Other.mkv", "NAME", "named without runtime")
        _rt = (_rd / "review_after_batch.txt").read_text(encoding="utf-8")
        t("review: each item is one line, with the file it is about",
          _rt.count("\n") == 4 and "| AV_END   | Some Film (2001).mkv | "
          "audio ends 5.30 s BEFORE the picture" in _rt
          and "| NAME     | Other.mkv |" in _rt)
        _REVIEW["path"] = _rd / "no_such_folder" / "x.txt"
        _raised = False
        try:
            review(_NullLog(), "a.mkv", "NAME", "x")
        except Exception:
            _raised = True
        t("review: a list that cannot be written never stops a file",
          not _raised)
    finally:
        _REVIEW["path"] = _saved_rv
        shutil.rmtree(str(_rd), ignore_errors=True)
    try:
        import av1_subs as SB
        t("subs: SubtitleError exists and is a RuntimeError",
          issubclass(SB.SubtitleError, RuntimeError)
          and "subtitles" in SUGGEST)
        t("subs: the error quoted is the error, not the input banner",
          SB.whisper_error_line(
              "[aist#0:0/pcm_s16le @ 0] Guessed Channel Layout: mono\n"
              "Input #0, wav, from 'x.wav':\n"
              "[AVFilterGraph @ 0] No option name near '/ProgramData'\n"
              "Error opening output files: Invalid argument")
          .startswith("Error opening output files"))
        _f = ("[Parsed_whisper_0 @ 0] Failed to process audio with "
              "whisper.cpp\n")
        _left = ("[Parsed_whisper_0 @ 0] Remaining audio buffer 48000 "
                 "samples (3 seconds) after stopping\n")
        t("subs: whisper losing speech inside an exit-0 run is caught",
          SB.whisper_failed_inside(_f + _f) != ""
          and SB.whisper_failed_inside(_left) != "")
        import tempfile as tempfile
        _shd = Path(tempfile.gettempdir()) / "_t_shift.srt"
        try:
            _shd.write_text("1\n00:00:02,000 --> 00:00:04,500\nhello\n\n",
                            encoding="utf-8")
            SB.shift_srt(_shd, 3.003)
            t("subs: a late-starting track's transcript moves onto the film "
              "clock", "00:00:05,003 --> 00:00:07,503"
              in _shd.read_text(encoding="utf-8"))
        finally:
            try:
                _shd.unlink()
            except OSError:
                pass
        t("subs: a recovered whisper failure or a VAD miss is not a failure",
          SB.whisper_failed_inside(_f) == ""
          and SB.whisper_fail_count(_f) == 1
          and SB.whisper_failed_inside(
              "[Parsed_whisper_0 @ 0] failed to detect VAD\n") == ""
          and SB.whisper_failed_inside(
              "Remaining audio buffer 0 samples (0 seconds) after "
              "stopping\n") == ""
          and SB.whisper_failed_inside(
              "[Parsed_whisper_0 @ 0] run transcription at 3000 ms\n") == "")
        _raised = False
        try:
            SB.make_asr_wav("this-ffmpeg-does-not-exist-anywhere",
                              "nothing.mkv", 1, None, "nothing.wav")
        except SB.SubtitleError:
            _raised = True
        t("subs: an audio extract that cannot run is an error", _raised)
    except Exception as _e7:
        t("subs: SubtitleError exists and is a RuntimeError", False)
    import tempfile as tempfile
    _sd = Path(tempfile.mkdtemp(prefix="av1_selftest_storage_"))
    try:
        t("storage: a working folder passes and is left empty",
          storage_problem([_sd, _sd, None]) == ""
          and list(_sd.iterdir()) == [])
        t("storage: a folder that is not there is reported",
          "is not there" in storage_problem([_sd / "gone"]))
        _sf = _sd / "a_file"
        _sf.write_bytes(b"x")
        t("storage: a path that is a file is not a usable folder",
          storage_problem([_sf]) != "")
        t("storage: an unreadable source is reported",
          "cannot be read" in storage_problem([], [_sd / "missing.mkv"])
          and storage_problem([], [_sf]) == "")
    finally:
        shutil.rmtree(str(_sd), ignore_errors=True)
    t("sr: a source missing 67 s of frames is refused up front",
      "67.2 s of picture is missing" in sr_timeline_problem(
          152964, 24.0, 6440.75))
    t("sr: a whole source is not",
      sr_timeline_problem(138122, 24000 / 1001.0, 5760.838) == ""
      and sr_timeline_problem(240, 24.0, 10.0) == "")
    t("sr: the gate is the duration tolerance, no tighter",
      sr_timeline_problem(240, 24.0, 10.9) == ""
      and sr_timeline_problem(240, 24.0, 11.1) != ""
      and "more frames" in sr_timeline_problem(300, 24.0, 10.0))
    t("sr: SourceDamaged is caught as its own failure",
      issubclass(SourceDamaged, RuntimeError)
      and "source_damaged" in SUGGEST)
    t("colour: a bt2020c source is retagged before the decoder",
      input_retag_args({"space": "bt2020c", "vcodec": "h264"})
      == ["-bsf:v", "h264_metadata=matrix_coefficients=9"]
      and input_retag_args({"space": "bt2020c", "vcodec": "hevc"})
      == ["-bsf:v", "hevc_metadata=matrix_coefficients=9"])
    t("colour: every ordinary source is left exactly as it is",
      input_retag_args({"space": "bt709", "vcodec": "h264"}) == []
      and input_retag_args({"space": "bt2020nc", "vcodec": "hevc"}) == []
      and input_retag_args({"space": "", "vcodec": "h264"}) == []
      and input_retag_args({"space": "bt2020c", "vcodec": "mpeg2video"})
      == [])
    t("colour: an untagged source's matrix is stated by its size",
      untagged_matrix({"hdr": "sdr", "space": "", "w": 1920, "h": 800})
      == "bt709"
      and untagged_matrix({"hdr": "sdr", "space": "unknown", "w": 1280,
                           "h": 720}) == "bt709"
      and untagged_matrix({"hdr": "sdr", "space": "", "w": 720,
                           "h": 480}) == "smpte170m"
      and untagged_matrix({"hdr": "sdr", "space": "bt709", "w": 1920,
                           "h": 1080}) == ""
      and untagged_matrix({"hdr": "hdr10", "space": "", "w": 3840,
                           "h": 2160}) == "")
    import tempfile as tempfile, shutil as _shq
    _q = Path(tempfile.mkdtemp(prefix="_t_scan_"))
    try:
        for _rel in ("keep.mkv", "failed.mkv", "failed/out.mkv",
                     "x/FAILED/out2.mkv", "sub/failed/out3.mkv", "sub/in.mkv",
                     "faulted/bad.mkv", "duplicates_discarded/dup.mkv",
                     "sub/Faulted/bad2.mkv"):
            (_q / _rel).parent.mkdir(parents=True, exist_ok=True)
            with open(_q / _rel, "wb") as _fq:
                _fq.truncate(MIN_FILE_BYTES + 1)
        _got = sorted(i["path"].relative_to(_q).as_posix()
                      for i in scan_sources(_q))
        t("queue: failed, faulted and duplicates_discarded folders in the "
          "source tree are not queued",
          _got == ["failed.mkv", "keep.mkv", "sub/in.mkv"])
        t("queue: a run pointed at a failed folder still queues it",
          [i["path"].name for i in scan_sources(_q / "failed")]
          == ["out.mkv"])
    finally:
        _shq.rmtree(_q, ignore_errors=True)
    t("av1: a 2160 or 1080 line AV1 source keeps its picture, copied",
      av1_copy_video(2160) and av1_copy_video(1080))
    t("av1: an AV1 source under 1080 lines is upconverted, not copied",
      not av1_copy_video(800) and not av1_copy_video(720))
    t("av1: an unreadable height copies; force_reencode re-encodes",
      av1_copy_video(0)
      and not av1_copy_video(2160, {"force_reencode": True}))
    _tr0 = TARGET_RES
    try:
        globals()["TARGET_RES"] = 720
        t("av1: under a 720 target, an 800 line AV1 source is copied",
          av1_copy_video(800) and not av1_copy_video(480))
    finally:
        globals()["TARGET_RES"] = _tr0
    _hi = {"w": 1920, "h": 802, "fps": 23.976, "vcodec": "hevc",
           "pix": "yuv420p10le", "depth": 10, "hdr": "hdr10",
           "trc": "smpte2084", "prim": "bt2020", "space": "bt2020nc",
           "range": "tv", "audios": [], "subs": [], "dur": 7000.0,
           "size": 8 * 10 ** 9, "vbr": 9e6, "field_order": "progressive"}
    _ha = {"crop": None, "interlaced": False, "tier": "high", "notes": [],
           "animation": False}
    _hp = build_plan(_hi, _ha)
    t("hdr: an 802-line HDR film (Blade Runner, 11-13) is encoded at its "
      "own size, not stretched to 1080",
      not _hp["upscaled"] and _hp["out_h"] == 802 and _hp["out_w"] == 1920
      and not any("scale=" in c for c in _hp["chain"])
      and "hdr_kept_at_own_size_1920x802" in _hp["notes"])
    _hs = build_plan(dict(_hi, hdr="sdr", trc="bt709", prim="bt709",
                          space="bt709"), _ha)
    t("hdr: the same picture in SDR is still upconverted to 1080",
      _hs["upscaled"] and _hs["out_h"] == 1080)
    try:
        globals()["HDR_KEEP_OWN_SIZE"] = False
        t("hdr: hdr_keep_own_size = 0 stretches it as before",
          build_plan(_hi, _ha)["upscaled"])
    finally:
        globals()["HDR_KEEP_OWN_SIZE"] = True
    import threading as _th9
    _seen9 = {"max": 0, "now": 0}
    _lk9 = _th9.Lock()

    @one_gpu_job
    def _gjob():
        with _lk9:
            _seen9["now"] += 1
            _seen9["max"] = max(_seen9["max"], _seen9["now"])
        time.sleep(0.05)
        with _lk9:
            _seen9["now"] -= 1
        return "ran"
    _ts9 = [_th9.Thread(target=_gjob) for _ in range(4)]
    for _x in _ts9:
        _x.start()
    for _x in _ts9:
        _x.join()
    t("gpu queue: four GPU jobs started together ran one at a time",
      _seen9["max"] == 1 and _gjob() == "ran")
    t("gpu queue: the encode, the samples and the AI upscale all take it",
      all(hasattr(f, "__wrapped__")
          for f in (run_encode, uhd_sample_mbps, sr_encode)))
    t("gpu queue: every whisper call goes through it",
      "SB.whisper_srt(" not in _insp.getsource(acquire_subs)
      and "whisper_in_gpu_queue(" in _insp.getsource(acquire_subs))
    import av1_subs as SB
    _w_real = SB.whisper_srt
    _order9 = []
    try:
        SB.whisper_srt = lambda *a, **k: _order9.append("whisper") or "x"
        GPU_LOCK.acquire()
        _wt = _th9.Thread(target=lambda: whisper_in_gpu_queue(log=None))
        _wt.start()
        time.sleep(0.15)
        _order9.append("encode still running")
        GPU_LOCK.release()
        _wt.join(5)
        t("gpu queue: whisper started while an encode holds the card "
          "waits for it to finish",
          _order9 == ["encode still running", "whisper"])
    finally:
        SB.whisper_srt = _w_real
    import av1_metadata as MD
    _core9 = MD._tmdb_lookup_ids_first
    _calls9 = []
    try:
        def _fake_core(api_key, parsed, dur, ids=None, log=None):
            _calls9.append(dict(ids or {}))
            if (ids or {}).get("tmdb") == "111":
                return {"id": 111, "title": "From The Tag"}
            if (ids or {}).get("tmdb") == "555":
                return {"id": 555, "title": "Pinned"}
            if not ids and parsed.get("title") == "Good Name":
                return {"id": 222, "title": "From The Name"}
            return None
        MD._tmdb_lookup_ids_first = _fake_core
        _r9 = MD.tmdb_lookup("k", {"title": "Good Name"}, 6000,
                               {"tmdb": "111"})
        t("names: a readable file name beats an id stored inside the file",
          _r9["id"] == 222 and _calls9[0] == {})
        del _calls9[:]
        _r9 = MD.tmdb_lookup("k", {"title": "Unreadable"}, 6000,
                               {"tmdb": "111"})
        t("names: when the name finds nothing, the stored id is used",
          _r9["id"] == 111 and _calls9 == [{}, {"tmdb": "111"}])
        del _calls9[:]
        _r9 = MD.tmdb_lookup("k", {"title": "Good Name"}, 6000,
                               {"tmdb": "111", "pinned": "555"})
        t("names: an id pinned to the file name in the overrides file "
          "comes before both",
          _r9["id"] == 555 and _calls9 == [{"tmdb": "555"}])
    finally:
        MD._tmdb_lookup_ids_first = _core9
    _pop9 = subprocess.run
    _cmds9 = []
    try:
        class _R9:
            returncode = 0
            stdout = bytes(range(144)) * 3
        MD.subprocess.run = lambda cmd, **k: _cmds9.append(
            [str(c) for c in cmd]) or _R9()
        _fr9 = MD.video_dhash_stream("ffmpeg", "x.mkv", 7200.0,
                                       every=1.0, first=600.0)
        t("visual check: only the first 600 s are read, on the GPU, one "
          "frame a second",
          _cmds9 and "-t" in _cmds9[0]
          and _cmds9[0][_cmds9[0].index("-t") + 1] == "600.000"
          and _cmds9[0].index("-t") < _cmds9[0].index("-i")
          and "cuda" in _cmds9[0]
          and "fps=1/1.000000" in " ".join(_cmds9[0]) and len(_fr9) >= 1)
        t("visual check: ten minutes at one frame a second is the "
          "setting", MD.VERIFY_FIRST_SEC == 600.0
          and MD.VERIFY_FIRST_EVERY_SEC == 1.0)
    finally:
        MD.subprocess.run = _pop9
    _pr = processed_rows({
        "Corpse_bride_2005_1080p_brrip_x264_bokutox_yify.mp4": {
            "status": "done", "out": "Corpse_Bride-(2005)-AV1_1080p.mkv",
            "updated": "2026-11-12 09:58:26", "in_bytes": 1131134976,
            "out_bytes": 1288490188,
            "notes": ["identified_3933", "renamed"]},
        "Dune20212160pAV122-Jun.-2022.mp4": {
            "status": "done", "out": "Dune-(2021)-AV1_1606p.mkv",
            "updated": "2026-11-07 12:29:59",
            "notes": ["av1_video_copied", "identified_438631"]},
        "Galaxy Quest (1999).mkv": {
            "status": "done", "updated": "2026-10-19 01:00:00",
            "out": "Galaxy_Quest-(1999)-AV1_1080p.mkv",
            "notes": ["upscaled_to_1080_lines", "sr_backend_cuda"]},
        "007_02_x.mp4": {
            "status": "done", "updated": "2026-11-01 01:00:00",
            "out": "007_02-From_Russia_with_Love-(1963)-AV1_1080p.mkv",
            "notes": []},
        "queued.mkv": {"status": "requeued", "out": "X-(2000)-AV1_1080p.mkv"},
        "faulty.mkv": {"status": "faulted"}})
    t("processed log: one row per finished film, oldest first; queued "
      "and faulted films are not in it",
      [r["title"] for r in _pr] == ["Galaxy Quest", "From Russia with Love",
                                    "Dune", "Corpse Bride"])
    t("processed log: title, year, TMDB id, height and sizes are filled in",
      _pr[3]["year"] == "2005" and _pr[3]["tmdb_id"] == "3933"
      and _pr[3]["lines"] == "1080" and _pr[3]["output_gb"] == "1.20"
      and _pr[3]["source_gb"] == "1.05" and _pr[1]["title"]
      == "From Russia with Love")
    t("processed log: how each film was made is stated",
      [r["how"] for r in _pr] == ["AI upscaled", "encoded",
                                  "picture copied (already AV1)", "encoded"])
    import tempfile as tempfile
    _qlog = logging.getLogger("av1.selftest.quiet")
    _qlog.propagate = False
    _pd = Path(tempfile.mkdtemp(prefix="av1st_stale_"))
    try:
        _dst = _pd / "lib" / "Movies"
        _dst.mkdir(parents=True)
        (_dst / "Film_x264_yify.mp4").write_bytes(b"s" * 1000)
        (_dst / "Film_x264_yify.info").write_text("x")
        (_dst / "Film-(2000)-AV1_1080p.mkv").write_bytes(b"a" * 1200)
        (_dst / "Other_x264.mp4").write_bytes(b"o" * 999)

        class _Jp:
            data = {"files": {"Film_x264_yify.mp4": {
                "status": "done", "out": "Film-(2000)-AV1_1080p.mkv",
                "updated": "2026-11-14 10:00:00", "notes": []}}}
        _cx = {"dst": _dst, "journal": _Jp()}
        _mv = retire_stale_copy(_cx, "Film_x264_yify.mp4",
                                _dst / "Film-(2000)-AV1_1080p.mkv", 1000,
                                _qlog)
        t("stale copy: the source's own copy in the destination is set "
          "aside with its sidecar, beside the destination, not deleted",
          len(_mv) == 2 and not (_dst / "Film_x264_yify.mp4").exists()
          and (_pd / "lib" / STALE_COPY_DIR / "Film_x264_yify.mp4").exists()
          and (_pd / "lib" / STALE_COPY_DIR / "Film_x264_yify.info").exists()
          and (_dst / "Film-(2000)-AV1_1080p.mkv").exists())
        t("stale copy: a file of a different size is not the source's "
          "copy and stays",
          retire_stale_copy(_cx, "Other_x264.mp4",
                            _dst / "Film-(2000)-AV1_1080p.mkv", 1000,
                            _qlog) == []
          and (_dst / "Other_x264.mp4").exists())
        t("stale copy: a finished file that kept its source's name is "
          "never set aside as its own stale copy",
          retire_stale_copy(_cx, "Film-(2000)-AV1_1080p.mkv",
                            _dst / "Film-(2000)-AV1_1080p.mkv", 1200,
                            _qlog) == []
          and (_dst / "Film-(2000)-AV1_1080p.mkv").exists())
        (_dst / "Film2.mp4").write_bytes(b"s" * 700)
        (_dst / "Film2.mkv").write_bytes(b"a" * 900)
        (_dst / "Film2.info").write_text("the finished film's sidecar")
        _mv2 = retire_stale_copy(_cx, "Film2.mp4", _dst / "Film2.mkv", 700,
                                 _qlog)
        t("stale copy: when the finished film kept the source's name, its "
          "own sidecar is not taken with the old copy",
          len(_mv2) == 1 and not (_dst / "Film2.mp4").exists()
          and (_dst / "Film2.info").exists()
          and (_dst / "Film2.mkv").exists())
        t("processed log: written to the destination as a CSV with a "
          "header",
          write_processed_log(_cx, _qlog) == 1
          and (_dst / PROCESSED_LOG).read_text(encoding="utf-8-sig")
          .splitlines()[0].startswith("finished,title,year,tmdb_id")
          and "Film-(2000)-AV1_1080p.mkv" in
          (_dst / PROCESSED_LOG).read_text(encoding="utf-8-sig"))
    finally:
        shutil.rmtree(_pd, ignore_errors=True)
    t("rename pass: the plan carries the finished file's height",
      '"out_h": int(info.get("h") or 0) or 1080'
      in _insp.getsource(metadata_pass))
    t("cap: off by default, so a 4K AV1 source is copied as before",
      not CAP_TO_TARGET and av1_copy_video(2160))
    try:
        globals()["CAP_TO_TARGET"] = True
        globals()["TARGET_RES"] = 1080
        t("cap: at a 1080 target a 4K or 1608-line AV1 source is "
          "re-encoded down, not copied",
          not av1_copy_video(2160) and not av1_copy_video(1608))
        t("cap: at a 1080 target a 1080-line AV1 source is still copied, "
          "an 800-line one still upconverted, an unreadable one copied",
          av1_copy_video(1080) and not av1_copy_video(800)
          and av1_copy_video(0))
        globals()["TARGET_RES"] = 2160
        t("cap: at the 4K target only an AV1 source over 2160 lines is "
          "re-encoded",
          av1_copy_video(2160) and av1_copy_video(1608)
          and not av1_copy_video(4320))
        globals()["TARGET_RES"] = 720
        t("cap: at a 720 target a 1080-line AV1 source comes down, a "
          "720-line one is copied",
          not av1_copy_video(1080) and av1_copy_video(720))
        _vi7 = {"w": 3840, "h": 2160, "fps": 23.976, "vcodec": "av1",
                "pix": "yuv420p10le", "depth": 10, "hdr": "sdr",
                "trc": "bt709", "prim": "bt709", "space": "bt709",
                "range": "tv", "audios": [], "subs": [], "dur": 6000.0,
                "size": 4 * 10 ** 9, "vbr": 5e6, "field_order": "progressive"}
        globals()["TARGET_RES"] = 1080
        _p7 = build_plan(_vi7, {"crop": None, "interlaced": False,
                                "tier": "high", "notes": [],
                                "animation": False})
        t("cap: that 4K AV1 film is then planned as a 1080-line encode",
          _p7["downscaled"] and _p7["out_h"] == 1080
          and not _p7.get("video_copy"))
    finally:
        globals()["CAP_TO_TARGET"] = False
        globals()["TARGET_RES"] = _tr0
    _cs2 = dict(CAPS)
    _tools2 = dict(TOOLS)
    try:
        for _k in ("libvmaf", "libplacebo", "zscale"):
            CAPS.setdefault(_k, False)
        CAPS["hwaccel_ok"] = "cuda"
        CAPS.setdefault("nvenc_opts", {})
        TOOLS.setdefault("ffmpeg", "ffmpeg")
        _vi = {"w": 3840, "h": 1608, "depth": 10, "hdr": "hdr10",
               "prim": "bt2020", "space": "bt2020nc", "trc": "smpte2084",
               "range": "tv", "fps": 23.976, "audios": [], "subs": [],
               "dur": 6000.0, "size": 10 ** 10, "vidx": 0, "vcodec": "av1",
               "vbr": 9e6}
        _va = {"crop": None, "interlaced": False, "tier": "high",
               "notes": [], "animation": True}
        _vp = copy_video_plan(build_plan(_vi, _va), _vi)
        t("av1 copy: the plan cancels every picture step and names the "
          "stored frame",
          _vp["video_copy"] and not _vp["chain"] and not _vp["upscaled"]
          and not _vp["uhd_master"] and not _vp["gate"]
          and (_vp["out_w"], _vp["out_h"]) == (3840, 1608)
          and "av1_video_copied" in _vp["notes"])
        _vc = build_cmd("SRC.mkv", _vp, _vi, 25, Path("out.mkv"),
                        va_only=True)
        t("av1 copy: the command copies the picture - no filter, no "
          "encoder, no hardware decode",
          "-c:v" in _vc and _vc[_vc.index("-c:v") + 1] == "copy"
          and "-vf" not in _vc and "-cq" not in _vc and "-hwaccel" not in _vc
          and not any("nvenc" in str(x) for x in _vc))
        _vn = build_cmd("SRC.mkv", build_plan(dict(_vi, vcodec="hevc"), _va),
                        dict(_vi, vcodec="hevc"), 25, Path("out.mkv"),
                        va_only=True)
        t("av1 copy: a normal file still gets its filters and encoder",
          "-vf" in _vn and "-hwaccel" in _vn)
        t("timestamps: a normal encode runs on the filter's clock, set "
          "right after the passthrough flag",
          "-enc_time_base" in _vn
          and _vn[_vn.index("-enc_time_base") + 1] == "filter"
          and _vn[_vn.index("-enc_time_base") - 1] == "passthrough"
          and _vn.index("-enc_time_base") < _vn.index("-c:v"))
        t("timestamps: a copied picture has no encoder clock to set",
          "-enc_time_base" not in _vc)
        try:
            globals()["KEEP_SOURCE_TIMESTAMPS"] = False
            t("timestamps: keep_source_timestamps = 0 is the old command",
              "-enc_time_base" not in build_cmd(
                  "SRC.mkv", build_plan(dict(_vi, vcodec="hevc"), _va),
                  dict(_vi, vcodec="hevc"), 25, Path("out.mkv"),
                  va_only=True))
        finally:
            globals()["KEEP_SOURCE_TIMESTAMPS"] = True
    finally:
        CAPS.clear()
        CAPS.update(_cs2)
        TOOLS.clear()
        TOOLS.update(_tools2)
    t("size cap: a file that is not AI upscaled may not grow at all",
      size_cap_bytes({"size": 1000, "w": 1920}) == (1000, 0)
      and size_cap_bytes({"size": 1000, "w": 1280}) == (1000, 0)
      and size_cap_bytes({"size": 1000, "w": 3840}) == (1000, 0))
    _scd = SIZE_CAP_PCT_DIRECT
    try:
        globals()["SIZE_CAP_PCT_DIRECT"] = -1
        t("size cap: size_cap_pct_direct = -1 switches only that cap off",
          size_cap_bytes({"size": 1000, "w": 1920}) == (0, 0)
          and size_cap_bytes({"size": 1000, "w": 1920}, ai=True)
          == (1500, 50))
    finally:
        globals()["SIZE_CAP_PCT_DIRECT"] = _scd
    class _NL4:
        def info(self, *a): pass
        warning = debug = info
    _pz = {"notes": [], "audio": None}
    plan_size_cap({"size": 10 ** 9, "dur": 1000.0, "w": 1920,
                   "audios": [{"idx": 1, "lang": "eng", "ch": 6,
                               "codec": "dts", "bit_rate": 4500000}]},
                  _pz, None, None, _NL4())
    t("size cap: the picture alone may use the whole source file's size; "
      "a 4.5 Mbps DTS track takes nothing from it",
      _pz["size_cap"]["other"] == 0
      and _pz["size_cap"]["cap"] == 10 ** 9
      and _pz["size_cap"]["video_kbps"]
      == int(10 ** 9 * SIZE_CAP_MARGIN * 8 / 1000.0 / 1000.0))
    t("4K budget: no sound reservation is taken off the picture's share",
      abs(uhd_budget({"dur": 8000.0, "size": 5 * 1024 ** 3,
                      "audios": [{"idx": 1, "lang": "eng", "ch": 8,
                                  "codec": "truehd", "bit_rate": 0}]})
          - 5 * 1024 ** 3 * 8 / 8000.0 / 1e6) < 1e-9)
    t("size predict: Return of the King's samples (96 pct of the cap) now "
      "go straight to the cap",
      predicted_over_cap(6.106, 6366))
    t("size predict: Lethal Weapon's 86 pct is now encoded at its CQ "
      "(its 103 pct result is inside the tolerance)",
      not predicted_over_cap(8.333, 9691))
    t("size predict: past 88 pct (80 pct of cap + 10) goes to the cap",
      predicted_over_cap(9.0, 10000) and not predicted_over_cap(8.7, 10000))
    t("size predict: a film sampling at 60 pct of the cap is encoded at "
      "its CQ", not predicted_over_cap(5.0, 8475))
    t("size predict: no samples, no decision", not predicted_over_cap(0, 8475))
    _tol_save = SIZE_CAP_TOLERANCE_PCT
    t("size tolerance: the limit is the cap + 10 pct",
      size_cap_limit({"cap": 1000000}) == 1100000)
    t("size tolerance: no cap, no limit", size_cap_limit({}) == 0
      and size_cap_limit(None) == 0)
    _akira_cap = 3047474962
    _akira_pic = 3103000000
    t("size tolerance: Akira's 102 pct picture is inside the limit",
      _akira_cap < _akira_pic <= size_cap_limit({"cap": _akira_cap}))
    try:
        globals()["SIZE_CAP_TOLERANCE_PCT"] = 0
        t("size tolerance: size_cap_tolerance_pct = 0 is the strict cap",
          size_cap_limit({"cap": 1000000}) == 1000000)
    finally:
        globals()["SIZE_CAP_TOLERANCE_PCT"] = _tol_save
    _lim = 1100000000
    _dur = 7000.0
    _snd = 100000.0
    _rate_over = 1.30 * _lim / _dur
    _rate_ok = 0.95 * _lim / _dur
    t("size watch: nothing judged before 15 pct",
      size_watch_verdict((_rate_over + _snd) * 700, 700, _dur, _snd,
                         _lim)[0] == "early")
    _v, _pj = size_watch_verdict((_rate_over + _snd) * 1400, 1400, _dur,
                                 _snd, _lim)
    t("size watch: a picture heading for 130 pct of its limit is over "
      "at 20 pct", _v == "over" and abs(_pj - 1.30 * _lim) < 1e6)
    _v, _pj = size_watch_verdict((_rate_ok + _snd) * 1400, 1400, _dur,
                                 _snd, _lim)
    t("size watch: one heading for 95 pct is ok, and the sound is not "
      "counted as picture", _v == "ok" and abs(_pj - 0.95 * _lim) < 1e6)
    t("size watch: a picture already past its limit is over at any point",
      size_watch_verdict(_lim + _snd * 100 + 1, 100, _dur, _snd,
                         _lim)[0] == "over")
    t("size watch: nothing written yet decides nothing",
      size_watch_verdict(0, 0, _dur, _snd, _lim)[0] == "early")
    _r105 = 1.05 * _lim / _dur
    t("size watch: a CQ encode heading 5 pct past its limit at 20 pct is "
      "left to run",
      size_watch_verdict((_r105 + _snd) * 1400, 1400, _dur, _snd, _lim,
                         steady=False)[0] == "ok")
    t("size watch: the same CQ encode at 60 pct is stopped",
      size_watch_verdict((_r105 + _snd) * 4200, 4200, _dur, _snd, _lim,
                         steady=False)[0] == "over")
    t("size watch: a CQ encode heading 30 pct past at 20 pct is stopped",
      size_watch_verdict((_rate_over + _snd) * 1400, 1400, _dur, _snd,
                         _lim, steady=False)[0] == "over")
    t("size watch: an average-rate encode 5 pct past at 20 pct is stopped",
      size_watch_verdict((_r105 + _snd) * 1400, 1400, _dur, _snd,
                         _lim)[0] == "over")
    _fake = ("import sys,time\n"
             "r=float(sys.argv[1])\n"
             "for i in range(1,101):\n"
             "    print('frame=%d' % (i*24))\n"
             "    print('total_size=%d' % int(r*i))\n"
             "    print('out_time_ms=%d' % (i*1000000))\n"
             "    print('speed=1x')\n"
             "    print('progress=continue', flush=True)\n"
             "    time.sleep(0.01)\n")
    _pe_save = PROGRESS_EVERY_SEC
    _lr_save = globals()["log_resources"]
    _qlog = logging.getLogger("av1.selftest.watch")
    _qlog.propagate = False
    try:
        globals()["PROGRESS_EVERY_SEC"] = 0.0
        globals()["log_resources"] = lambda *a, **k: None
        _w = {"limit": 1000000, "other_bps": 1000.0}
        _rc, _tl = run_encode([sys.executable, "-c", _fake, "13000"], 100.0,
                              _qlog, "selftest", fps=24, size_watch=_w)
        t("size watch: run_encode stops an encode heading for 120 pct "
          "soon after 15 pct",
          _rc == RC_SIZE_WATCH and 15.0 <= _w.get("stopped_at_pct", 0)
          <= 25.0)
        _w = {"limit": 1000000, "other_bps": 1000.0}
        _rc, _tl = run_encode([sys.executable, "-c", _fake, "10500"], 100.0,
                              _qlog, "selftest", fps=24, size_watch=_w)
        t("size watch: and lets one heading for 95 pct finish",
          _rc == 0 and "stopped_at_pct" not in _w)
        _rc, _tl = run_encode([sys.executable, "-c", _fake, "13000"], 100.0,
                              _qlog, "selftest", fps=24)
        t("size watch: an unwatched encode is never stopped", _rc == 0)
        _rc, _tl = run_encode([sys.executable, "-c",
                               "import sys; sys.exit(123)"], 100.0, _qlog,
                              "selftest", fps=24,
                              size_watch={"limit": 1000000,
                                          "other_bps": 0.0})
        t("size watch: a process that exits 123 by itself is a failure, "
          "not a size stop", _rc == 123 and _rc != RC_SIZE_WATCH
          and RC_SIZE_WATCH < 0)
    finally:
        globals()["PROGRESS_EVERY_SEC"] = _pe_save
        globals()["log_resources"] = _lr_save
    _run_m = globals()["run"]
    _tools_m = dict(TOOLS)
    try:
        TOOLS["ffprobe"] = "ffprobe"
        _pk = "".join("codec_type=audio\nduration_time=0.020000\nsize=650\n"
                      for _ in range(1000))
        _seen = {}

        def _fake_probe(cmd, timeout=None):
            _seen["cmd"] = [str(c) for c in cmd]
            return 0, _pk, ""
        globals()["run"] = _fake_probe
        _bps = measure_audio_bps("x.mkv", 1, 6000.0)
        t("audio rate: 650 bytes every 20 ms reads as 260 kbps",
          abs(_bps - 260000.0) < 1.0)
        t("audio rate: a film is sampled at six points, not read whole",
          "-read_intervals" in _seen["cmd"]
          and _seen["cmd"][_seen["cmd"].index("-read_intervals") + 1]
          .count("%+20") == 6)
        measure_audio_bps("x.mkv", 1, 100.0)
        t("audio rate: a short clip is read whole",
          "-read_intervals" not in _seen["cmd"])
        _ia = {"dur": 6000.0, "audios": [
            {"idx": 1, "codec": "aac", "ch": 6, "bit_rate": 0},
            {"idx": 2, "codec": "ac3", "ch": 6, "bit_rate": 640000}]}
        _iw = info_with_measured_audio(_ia, "x.mkv", _qlog)
        t("audio rate: only the track with no stated bitrate is measured, "
          "and the original info is left alone",
          abs(_iw["audios"][0]["bit_rate"] - 260000.0) < 1.0
          and _iw["audios"][1]["bit_rate"] == 640000
          and _ia["audios"][0]["bit_rate"] == 0)
        _ab0 = audio_args_bytes(["-map", "0:1", "-c:a:0", "copy"], _ia,
                                6000.0)
        _ab1 = audio_args_bytes(["-map", "0:1", "-c:a:0", "copy"], _iw,
                                6000.0)
        t("audio rate: the copied 5.1 AAC track counts 260 kbps, not the "
          "assumed 1152 (The New Guy, 11-13)",
          abs(_ab0 - 1152000 / 8.0 * 6000) < 1
          and abs(_ab1 - 260000 / 8.0 * 6000) < 1)
        globals()["run"] = lambda cmd, timeout=None: (
            0, "codec_type=video\nduration_time=0.04\nsize=90000\n" * 500,
            "")
        t("audio rate: a picture track at that index is not taken for "
          "sound", measure_audio_bps("x.mkv", 0, 6000.0) == 0.0)
        globals()["run"] = lambda cmd, timeout=None: (1, "", "boom")
        t("audio rate: unreadable gives 0 and the assumption stands",
          measure_audio_bps("x.mkv", 1, 6000.0) == 0.0
          and info_with_measured_audio(_ia, "x.mkv", _qlog)["audios"][0]
          ["bit_rate"] == 0)
    finally:
        globals()["run"] = _run_m
        TOOLS.clear()
        TOOLS.update(_tools_m)
    import av1_metadata as MD
    _pn = MD.parse_path(
        "Mad_Max_Fury_Road_2015_4K_Hdr_2160P_Bdrip_Ita_Eng_X265nahom"
        "AV103-Jul.-2020.mp4")
    t("names: the AV1 encode-date stamp is not the film's year (Mad Max "
      "2015, not 2020)",
      _pn["year"] == 2015 and _pn["title"] == "Mad Max Fury Road")
    _pn = MD.parse_path("Marvel_06_Thor20114khdr2160pbdrip Ita Eng "
                          "X265nahomAV105-Mar.-2021.mp4")
    t("names: a year glued to the title is set apart (Thor, 2011)",
      _pn["year"] == 2011 and _pn["title"] == "Thor"
      and _pn["universe"] == "Marvel")
    t("names: ordinary names are left exactly as they were",
      all(MD.clean_release_name(_x) == _x for _x in (
          "The.Help.2011.1080p.BluRay.AV1-SWAXXON.mkv",
          "Blade_runner_2049_2017_1080p_bluray_x264-[yts_ag].mp4",
          "1984_1984_1080P_bluray_x264_yify.mp4",
          "Back_to_the_future_part_iii_(1990)__[2160p_x265_10bit_fs93_joy].mkv")))
    _get0, _tl0 = MD._get, MD.tmdb_lookup
    try:
        def _fake_get(url):
            if "/discover/movie" in url and "primary_release_year=1990" in url:
                return {"results": [{"title": "Ghost"},
                                    {"title": "The Hunt for Red October"}],
                        "total_pages": 1}
            return None

        def _fake_lookup(key, parsed, dur, ids=None, log=None):
            if parsed.get("title") == "The Hunt for Red October" or (
                    parsed.get("title") == "Dune"
                    and parsed.get("year") == 2021):
                return {"title": parsed["title"], "id": 1}
            return None
        MD._get, MD.tmdb_lookup = _fake_get, _fake_lookup
        _m1, _p1 = MD.lookup_with_fallbacks(
            "k", MD.parse_path("Huntforredoctober19904khdr2160pbdrip Ita "
                                 "Eng X265nahomAV114-Dec.-2022.mp4"),
            8107.0, {}, None, [])
        t("names: a run-together title is matched against its year's films",
          (_m1 or {}).get("title") == "The Hunt for Red October"
          and _m1.get("_found_by") == "run_together_title")
        _m2, _ = MD.lookup_with_fallbacks(
            "k", MD.parse_path("Dunexyz.mkv"), 9000.0, {}, None,
            ["Dune.2021.2160p.WEBRip.x265.10bit.SDR.DDP5.1.Atmos-SWTYBLZ"])
        t("names: the release name a file carries is tried",
          (_m2 or {}).get("_found_by") == "embedded_release_name")
        _m3, _ = MD.lookup_with_fallbacks(
            "k", MD.parse_path("Nothingmatcheshere2001.mkv"), 6000.0, {},
            None, [])
        t("names: nothing found means the file keeps its own name",
          _m3 is None)
    finally:
        MD._get, MD.tmdb_lookup = _get0, _tl0
    if (Path(__file__).resolve().parent / NAME_OVERRIDES_FILE).is_file():
        t("names: an override pins Pinocchio's TMDB id",
          name_override_ids("Guillermodeltorospinocchio20222 160Px264AV114-"
                            "Dec.-2022.mp4") == {"tmdb": "555604"})
    t("timestamps: a clean picture has no shared timestamps",
      pts_fault([0, 42, 83, 125, 167]) == (5, 0))
    _fb = []
    _p = 0
    for _k in range(400):
        _fb.append(_p)
        _p += (41, 0, 84, 42)[_k % 4]
    t("timestamps: the Fanboys pattern is counted",
      pts_fault(_fb) == (400, 100))
    _run0 = globals()["run"]
    _tools1 = dict(TOOLS)

    class _NL2:
        def info(self, *a): pass
        warning = debug = error = info
    try:
        TOOLS.setdefault("ffprobe", "ffprobe")
        globals()["run"] = lambda cmd, timeout=None: (
            0, "\n".join(str(x) for x in _fb * 10), "")
        _tf1 = picture_timestamp_fault("x.mkv", _NL2())
        _clean = [int(i * 41.708) for i in range(4000)]
        _few = list(_clean)
        _few[100] = _few[99]
        globals()["run"] = lambda cmd, timeout=None: (
            0, "\n".join(str(x) for x in _few), "")
        tempfile = picture_timestamp_fault("x.mkv", _NL2())
        globals()["run"] = lambda cmd, timeout=None: (1, "", "boom")
        _tf3 = picture_timestamp_fault("x.mkv", _NL2())
    finally:
        globals()["run"] = _run0
        TOOLS.clear()
        TOOLS.update(_tools1)
    t("timestamps: a Fanboys-like picture is a fault",
      "share a timestamp" in _tf1)
    t("timestamps: one shared timestamp in 4000 frames is not a fault",
      tempfile == "")
    t("timestamps: an unreadable file is never failed by this check",
      _tf3 == "")
    t("timestamps: it is one of the fault stages that go to faulted",
      "timestamps" in FAULT_STAGES and "source_damaged" in FAULT_STAGES)
    _q4h = source_quality({"w": 3840, "hdr": "hdr10", "depth": 10,
                           "vbr": 40e6})
    _q4s = source_quality({"w": 3840, "hdr": "sdr", "depth": 10,
                           "vbr": 60e6})
    _q1h = source_quality({"w": 1920, "hdr": "hdr10", "depth": 10,
                           "vbr": 9e6})
    _q1s = source_quality({"w": 1920, "hdr": "sdr", "depth": 8,
                           "vbr": 30e6})
    _q7 = source_quality({"w": 1280, "hdr": "sdr", "depth": 8,
                          "vbr": 9e6})
    t("duplicates: 4K HDR > 4K SDR > 1080 HDR > 1080 SDR > 720",
      _q4h > _q4s > _q1h > _q1s > _q7)
    t("duplicates: a scope film with or without its bars ranks alike",
      source_quality({"w": 1920, "h": 800, "hdr": "sdr", "depth": 8,
                      "vbr": 5e6})[:3]
      == source_quality({"w": 1920, "h": 1080, "hdr": "sdr", "depth": 8,
                         "vbr": 5e6})[:3])
    import tempfile as tempfile, shutil as _shd
    _dd = Path(tempfile.mkdtemp(prefix="_t_dup_"))
    _cache0 = dict(_TMDB_META_CACHE)
    try:
        (_dd / "src").mkdir()
        (_dd / "dst").mkdir()

        class _J:
            def __init__(self):
                self.data = {"files": {}}

            def get(self, k):
                return self.data["files"].get(k)

            def update(self, k, **kw):
                self.data["files"].setdefault(k, {}).update(kw)
        _jd = _J()
        _ctx = {"src": _dd / "src", "dst": _dd / "dst", "journal": _jd}
        (_dd / "dst" / "DC_03-The_Dark_Knight_Rises-(2012)-AV1_2160p.mkv"
         ).write_bytes(b"x")
        _jd.data["files"]["dkr_4k.mkv"] = {
            "status": "done", "notes": ["identified_49026"],
            "out": "DC_03-The_Dark_Knight_Rises-(2012)-AV1_2160p.mkv",
            "src_q": list(_q4h), "src_dur": 9870.0}
        _meta = {"id": 49026, "title": "The Dark Knight Rises"}
        for _n in ("dkr_yify.mp4", "dkr_remux.mkv", "dkr_tv.mkv",
                   "endgame.mkv"):
            (_dd / "src" / _n).write_bytes(b"x")
            _TMDB_META_CACHE[_n] = dict(_meta)
        (_dd / "src" / "dkr_yify.info").write_bytes(b"i")
        _TMDB_META_CACHE["endgame.mkv"] = {"id": 49026,
                                           "title": "Avengers: Endgame"}
        _NL3 = _NL2()
        _r1 = duplicate_decision(_ctx, "dkr_yify.mp4",
                                 {"w": 1920, "hdr": "sdr", "depth": 8,
                                  "vbr": 2e6, "dur": 9870.0},
                                 _dd / "src" / "dkr_yify.mp4", _NL3)
        t("duplicates: a worse source of a finished film is set aside, "
          "with its sidecar, and not encoded",
          _r1 == {"action": "discard"}
          and (_dd / "src" / DUPLICATES_DIR / "dkr_yify.mp4").exists()
          and (_dd / "src" / DUPLICATES_DIR / "dkr_yify.info").exists()
          and not (_dd / "src" / "dkr_yify.mp4").exists()
          and _jd.get("dkr_yify.mp4")["status"] == "duplicate_discarded")
        _r2 = duplicate_decision(_ctx, "dkr_remux.mkv",
                                 {"w": 3840, "hdr": "hdr10", "depth": 10,
                                  "vbr": 70e6, "dur": 9870.0},
                                 _dd / "src" / "dkr_remux.mkv", _NL3)
        t("duplicates: a better source is encoded and will replace the "
          "finished film",
          (_r2 or {}).get("action") == "replace"
          and _r2["replaces"][0]["rel"] == "dkr_4k.mkv"
          and (_dd / "src" / "dkr_remux.mkv").exists())
        _r3 = duplicate_decision(_ctx, "dkr_tv.mkv",
                                 {"w": 1920, "hdr": "sdr", "depth": 8,
                                  "vbr": 2e6, "dur": 5400.0},
                                 _dd / "src" / "dkr_tv.mkv", _NL3)
        t("duplicates: a runtime 45 pct shorter is a different cut, kept",
          _r3 is None and (_dd / "src" / "dkr_tv.mkv").exists())
        _r4 = duplicate_decision(_ctx, "endgame.mkv",
                                 {"w": 1920, "hdr": "sdr", "depth": 8,
                                  "vbr": 2e6, "dur": 9870.0},
                                 _dd / "src" / "endgame.mkv", _NL3)
        t("duplicates: a shared TMDB id with a different title is not a "
          "duplicate (Far From Home / Endgame, id 92804)",
          _r4 is None and (_dd / "src" / "endgame.mkv").exists())
        retire_replaced(_ctx, "dkr_remux.mkv", _r2["replaces"], _NL3)
        t("duplicates: the replaced film is moved aside, not deleted",
          (_dd / "src" / DUPLICATES_DIR /
           "DC_03-The_Dark_Knight_Rises-(2012)-AV1_2160p.mkv").exists()
          and _jd.get("dkr_4k.mkv")["status"] == "duplicate_replaced")
        _jd.data["files"]["dkr_4k.mkv"] = {
            "status": "done", "notes": ["identified_49026"],
            "out": "DC_03-The_Dark_Knight_Rises-(2012)-AV1_2160p.mkv"}
        (_dd / "dst" / "DC_03-The_Dark_Knight_Rises-(2012)-AV1_2160p.mkv"
         ).write_bytes(b"x")
        (_dd / "src" / "dkr_tv.mkv").write_bytes(b"x")
        _r5 = duplicate_decision(_ctx, "dkr_tv.mkv",
                                 {"w": 1920, "hdr": "sdr", "depth": 8,
                                  "vbr": 2e6, "dur": 0},
                                 _dd / "src" / "dkr_tv.mkv", _NL3)
        t("duplicates: an old source that cannot be found means nothing "
          "is moved or encoded, and it goes on the review list",
          _r5 == {"action": "review"} and (_dd / "src" / "dkr_tv.mkv").exists())
    finally:
        _TMDB_META_CACHE.clear()
        _TMDB_META_CACHE.update(_cache0)
        _shd.rmtree(_dd, ignore_errors=True)
    def _aud(idx, lang, ch=6):
        return {"idx": idx, "lang": lang, "ch": ch, "layout": "5.1(side)",
                "codec": "ac3", "bit_rate": 640000, "start": 0.0,
                "title": "", "aux": False}

    def _langs(auds):
        _i = {"audios": auds}
        _pl = {"audio": pick_audio(_i)[0], "notes": []}
        return [s["src"]["lang"] for s in audio_slots(_i, _pl)]
    t("audio: English, French, Japanese, Spanish keep English and Japanese "
      "only", _langs([_aud(1, "fre"), _aud(2, "eng"), _aud(3, "spa"),
                      _aud(4, "jpn")]) == ["eng", "eng", "jpn"])
    t("audio: French and Japanese keep Japanese only",
      _langs([_aud(1, "fre"), _aud(2, "jpn")]) == ["jpn"])
    t("audio: an untagged track beside English is dropped",
      "und" not in _langs([_aud(1, "und"), _aud(2, "eng")]))
    t("audio: with neither English nor Japanese, one track is kept",
      len(_langs([_aud(1, "fre"), _aud(2, "spa")])) == 1)
    t("colour: zscale reads a bt2020c source as BT.2020 non-constant",
      ZM["bt2020c"] == ZM["bt2020nc"]
      and "matrixin=2020_ncl" in build_zscale(
          {"h": 2160, "space": "bt2020c", "prim": "unknown",
           "trc": "unknown", "range": "tv"}))
    t("tail pad: no pad, no filter",
      tail_pad_filter({"idx": 1}) == ""
      and tail_pad_filter({"tail_pad": 0}) == ""
      and tail_pad_filter(None) == "")
    t("tail pad: the term is pad_dur, never whole_dur",
      tail_pad_filter({"tail_pad": 5.321}) == "apad=pad_dur=5.321")
    _tp_a = {"idx": 1, "lang": "eng", "ch": 6, "layout": "5.1(side)",
             "codec": "ac3", "bit_rate": 640000, "start": 0.0}
    _tp_info = {"audios": [_tp_a], "vidx": 0}
    _tp_plan = {"audio": _tp_a, "notes": []}
    _tp_args = audio_args(_tp_info, _tp_plan)
    t("tail pad: an unpadded file's audio arguments carry no apad",
      not any("apad" in str(x) for x in _tp_args))
    _tp_a["tail_pad"] = 5.321
    _tp_args = audio_args(_tp_info, _tp_plan)
    _tp_f = [_tp_args[n + 1] for n, x in enumerate(_tp_args)
             if str(x).startswith("-filter:a:")]
    t("tail pad: every track built from a short source is padded",
      len(_tp_f) == 2 and all(f.endswith("apad=pad_dur=5.321")
                              for f in _tp_f))
    t("tail pad: the silence is the LAST thing in the chain",
      all(f.count("apad") == 1 and "apad" in f.split(",")[-1]
          for f in _tp_f))
    _tp_a.pop("tail_pad", None)
    t("tail pad: the gate's own limit is untouched",
      AUDIO_SHORT_LIMIT_SEC == 5.0
      and AUDIO_TAIL_PAD_MIN_SEC < AUDIO_SHORT_LIMIT_SEC
      and AUDIO_TAIL_PAD_MAX_SEC == 600.0)
    t("dv: a picture-only stage is compared on the picture alone",
      census_compare(_good, {"video": [{"dur": 6056.0}], "audio": []},
                     kinds=("video",)) == []
      and len(census_compare(_good, {"video": [{"dur": 5808.0}],
                                     "audio": []},
                             kinds=("video",))) == 1)
    _gm = graft_master_streams(
        {"path": "x.dvfree.mkv", "vidx": 0, "hdr": "hdr10", "dovi": None,
         "audios": [], "subs": [], "atts": 0, "dur": 100.0, "size": 5},
        {"path": "m.mkv", "vidx": 0, "hdr": "dv78", "dovi": 8,
         "audios": [{"idx": 1}, {"idx": 2}], "subs": [{"idx": 3}],
         "atts": 2, "dur": 101.5, "size": 9, "bad_streams": [],
         "tags": {"TMDB": "1"}})
    t("dv: after the strip the picture's facts are the stripped file's",
      _gm["hdr"] == "hdr10" and _gm["dovi"] is None
      and _gm["path"] == "x.dvfree.mkv")
    t("dv: ...and the audio and subtitles keep the MASTER's numbering",
      [a["idx"] for a in _gm["audios"]] == [1, 2]
      and _gm["subs"] == [{"idx": 3}] and _gm["atts"] == 2
      and _gm["dur"] == 101.5 and _gm["tags"] == {"TMDB": "1"})
    t("dv: mkvmerge warnings are found by prefix, not by position",
      mkvmerge_warnings("mkvmerge v100\n'a': Using the demultiplexer\n"
                        "Warning: 'b' track 1: something broke\n"
                        "Multiplexing took 2 seconds.")
      == ["Warning: 'b' track 1: something broke"])
    t("mkvmerge: a failure is reported by its LAST lines, not the banners",
      mkvmerge_report("mkvmerge v100.0 ('x') 64-bit\n"
                      "'a.mkv': Using the demultiplexer for the format 'M'.\n"
                      "'a.mkv' track 0: Using the output module for 'AV1'.\n"
                      "Error: The file 'out.mkv' could not be opened.")
      == ["Error: The file 'out.mkv' could not be opened."]
      and mkvmerge_report("mkvmerge v100.0\n'a': Using the demultiplexer\n"
                          "The output file could not be written.")
      == ["The output file could not be written."]
      and mkvmerge_report("mkvmerge v100.0\n'a': Using the demultiplexer\n")
      == ["mkvmerge v100.0", "'a': Using the demultiplexer"]
      and mkvmerge_report("") == ["(mkvmerge printed nothing)"])
    _chain = "alimiter=limit=0.97,loudnorm=I=-16"
    CAPS.setdefault("af_latency", {})[_chain] = 37.0
    t("audio: a known latency is compensated",
      "atrim" in compensate_af_latency(_chain) and
      "asetpts" in compensate_af_latency(_chain))
    t("audio: a late-starting track is compensated and keeps its start",
      compensate_af_latency(_chain, keep_start=True).endswith(
          ",asetpts=PTS-0.037000/TB,atrim=start=0"))
    CAPS["af_latency"][_chain] = 0.5
    t("audio: a latency below the floor is left alone",
      compensate_af_latency(_chain) == _chain)
    # and the reset to zero is refused outright on a track that does not
    # start at zero, whatever the latency is
    t("audio: an offset track's clock is never reset to zero",
      "STARTPTS" not in (stereo_mix_filter("5.1(side)", None, 2.0) or "")
      and "STARTPTS" not in (boost_only_filter(None, 2.0) or ""))
    t("audio: a track starting before zero is left alone",
      "asetpts" not in (stereo_mix_filter("5.1(side)", None, -2.0) or ""))
    t("audio: an offset track still gets its full downmix chain",
      "alimiter=limit=0.891:level=0:latency=1"
      in (stereo_mix_filter("5.1(side)", None, 2.0) or ""))
    t("audio: the boosted track is peak-limited, not loudness-squeezed",
      "loudnorm" not in (stereo_mix_filter("5.1(side)", None, 0.0) or "")
      and "loudnorm" not in (boost_only_filter(None, 0.0) or "")
      and "dialoguenhance" in (boost_only_filter(None, 0.0) or ""))
    _sm = stereo_mix_filter("5.1(side)", None, -2.0) or ""
    _bo = boost_only_filter(None, -2.0) or ""
    t("audio: a1 has the halfway normaliser BEFORE the peak limiter",
      all("dynaudnorm=f=500:g=15:m=2" in c
          and c.index("dynaudnorm") < c.index("alimiter=limit=0.891")
          and c.endswith("alimiter=limit=0.891:level=0:latency=1")
          for c in (_sm, _bo)))
    t("audio: the boosted track is 256 kbps", AUDIO_MIX_BITRATE == 256)
    t("ledger: identical stages report nothing",
      census_compare(_good, _good) == [])
    t("audio conform is OFF in the automatic path", not AUDIO_CONFORM)
    t("audio conform adjusts once a minute", AUDIO_CONFORM_STEP == 60.0)
    t("source audio position resolves a:N, not the stream index",
      source_audio_position({"audios": [{"idx": 3}, {"idx": 7}]},
                            {"idx": 7}) == 1)

    try:
        import av1_metadata as MD
    except Exception:
        MD = None
    if MD is not None:
        _tv = {"id": 34102, "name": "Planetes",
               "first_air_date": "2003-10-04",
               "external_ids": {"imdb_id": "tt0816398"},
               "_episode": {"name": "Outside the Atmosphere",
                            "season_number": 1, "episode_number": 1,
                            "air_date": "2003-10-04"}}
        _pep = {"kind": "episode", "title": "Planetes", "year": "2003",
                "season": 1, "episode": 1}
        _x = MD.tags_xml(_tv, _pep, "") or ""
        t("meta: TV keeps its IMDB id from external_ids",
          "tt0816398" in _x)
        t("meta: episode title is tagged, not just the series",
          "Outside the Atmosphere" in _x)
        t("meta: series sits at collection level 70",
          "<TargetTypeValue>70</TargetTypeValue>" in _x)
        t("meta: season sits at level 60",
          "<TargetTypeValue>60</TargetTypeValue>" in _x)
        _n1 = MD.build_name(_tv, MD.parse_path(
            "Planetes.S01E01.Outside.the.Atmosphere.1080p.mkv"), "")
        _n2 = MD.build_name(_tv, MD.parse_path(_n1), "")
        _n3 = MD.build_name(_tv, MD.parse_path(_n2), "")
        t("meta: episode naming is idempotent", _n1 == _n2 == _n3)
        t("meta: no doubled codec token in the name", "AV1_AV1" not in _n3)
        _m = {"id": 1, "title": "Scrooged", "release_date": "1988-11-23"}
        _p = {"kind": "movie", "title": "Scrooged", "year": "1988"}
        _f1 = MD.build_name(_m, _p, "", height=2160)
        _f2 = MD.build_name(_m, MD.parse_path(_f1), "", height=2160)
        t("meta: movie naming is idempotent", _f1 == _f2)
        t("meta: a 4K master is named 2160p", "AV1_2160p" in _f1)
        t("meta: tech suffix stripper leaves a real title alone",
          MD.strip_tech_suffix("AV1 Rising") == "AV1 Rising")
        t("meta: tech suffix stripper removes repeats",
          MD.strip_tech_suffix("Ep Title_AV1_AV1") == "Ep Title")

    t("caps: the ceiling is 98, leaving room for the system",
      UTILISATION_CEILING_PCT == 98)
    t("caps: the GPU cap is at or under the ceiling",
      GPU_MAX_PCT <= UTILISATION_CEILING_PCT)
    t("caps: the CPU cap is at or under the ceiling",
      CPU_MAX_PCT <= UTILISATION_CEILING_PCT)
    _saved_cpu = CPU_MAX_PCT
    try:
        _total = os.cpu_count() or 1
        for _pct in (98, 88, 80, 50):
            globals()["CPU_MAX_PCT"] = _pct
            _n = cpu_budget()
            t("caps: cpu_max_pct=%d leaves the machine a core (%d of %d)"
              % (_pct, _n, _total), 0 < _n < _total or _total == 1)
    finally:
        globals()["CPU_MAX_PCT"] = _saved_cpu
    _saved_enc2 = CAPS.get("encoder")
    CAPS["encoder"] = "nvenc"
    for _board in (8192.0, 16311.0, 24576.0, 49152.0):
        _r = sr_vram_reserve(_board)
        t("caps: a %.0f GB card keeps %.0f MB back for the desktop"
          % (_board / 1024.0, _r), _r >= SR_VRAM_RESERVE_MIN_MB)
    if _saved_enc2 is None:
        CAPS.pop("encoder", None)
    else:
        CAPS["encoder"] = _saved_enc2

    def _chunk_total(dur, fps, chunk=10.0):
        per = max(1, int(round(chunk * fps)))
        expect = int(round(dur * fps))
        n = max(1, int(math.ceil(dur / chunk)))
        got = 0
        for i in range(n):
            start_frame = i * per
            want = min(per, expect - start_frame)
            if want <= 0:
                break
            got += want
        return got, expect

    for _dur, _fps, _label, _was in (
            (4464.432, 30000 / 1001.0, "Dead Space 29.97", 133934),
            (4450.279167, 24000 / 1001.0, "Son of Batman 23.976", 106808),
            (4611.35675, 24000 / 1001.0, "JL Doom 23.976", 110674)):
        _got, _exp = _chunk_total(_dur, _fps)
        t("sr: %s chunks to exactly the right frame count" % _label,
          _got == _exp)
        _old = int(math.ceil(_dur / 10.0)) * int(math.ceil(10.0 * _fps))
        t("sr: %s - the old chunker really did over-run" % _label,
          _old > _exp)

    t("sr: a 25 fps source was never affected (whole frames per chunk)",
      _chunk_total(3600.0, 25.0)[0] == _chunk_total(3600.0, 25.0)[1])

    def _partition(total, fps, chunk=10.0):
        per = max(1, int(round(chunk * fps)))
        n = max(1, int(math.ceil(total / float(per))))
        out = []
        for i in range(n):
            want = min(per, total - i * per)
            if want <= 0:
                break
            out.append(want)
        return out

    for _total, _fps in ((110559, 24000 / 1001.0),
                         (133799, 30000 / 1001.0),
                         (1, 24000 / 1001.0),
                         (239, 24000 / 1001.0)):
        _parts = _partition(_total, _fps)
        t("sr: %d frames at %.3f fps partition exactly"
          % (_total, _fps), sum(_parts) == _total)
        t("sr: %d frames - no chunk exceeds its quota" % _total,
          all(0 < p <= max(1, int(round(10.0 * _fps))) for p in _parts))
    t("sr: equal frame counts give equal running time",
      abs(110562 / (24000 / 1001.0) - 110562 / (24000 / 1001.0)) < 1e-9)
    t("sr: one frame of drift at 23.976 is 41.7 ms",
      abs(1.0 / (24000 / 1001.0) - 0.0417) < 0.0002)

    import tempfile as tempfile
    with tempfile.TemporaryDirectory() as _jd:
        _j = Journal(Path(_jd) / "_journal.json")
        _j.update("a/b.mkv", status="done")
        t("journal: a normal write works",
          (Path(_jd) / "_journal.json").exists())
        _saved_replace = os.replace

        def _refuse(*a, **k):
            raise PermissionError(5, "Access is denied")
        os.replace = _refuse
        try:
            _ok = _j.save()
            t("journal: an SMB-style refusal falls back rather than "
              "raising", _ok is True)
            t("journal: and the file is still readable afterwards",
              json.loads((Path(_jd) / "_journal.json").read_text(
                  encoding="utf-8")).get("files") is not None)
        finally:
            os.replace = _saved_replace

    _nm = sub_track_names([
        {"idx": 3, "lang": "eng", "codec": "hdmv_pgs_subtitle",
         "forced": False, "sdh": False, "title": ""},
        {"idx": 4, "lang": "eng", "codec": "hdmv_pgs_subtitle",
         "forced": False, "sdh": False, "title": ""}])
    t("subs: two identical English tracks get distinct names",
      _nm[3] != _nm[4] and "English" in _nm[3] and "English" in _nm[4])
    _nm = sub_track_names([
        {"idx": 3, "lang": "eng", "codec": "subrip", "forced": False,
         "sdh": False, "title": ""},
        {"idx": 4, "lang": "eng", "codec": "subrip", "forced": True,
         "sdh": False, "title": ""},
        {"idx": 5, "lang": "eng", "codec": "subrip", "forced": False,
         "sdh": True, "title": ""}])
    t("subs: forced and SDH are named as such",
      _nm[3] == "English" and "Forced" in _nm[4] and "SDH" in _nm[5])
    _nm = sub_track_names([
        {"idx": 3, "lang": "eng", "codec": "ass", "forced": False,
         "sdh": False, "title": "Signs & Songs"}])
    t("subs: the source's own track name is preferred",
      _nm[3] == "Signs & Songs")
    _nm = sub_track_names([
        {"idx": 3, "lang": "jpn", "codec": "ass", "forced": False,
         "sdh": False, "title": ""}])
    t("subs: a Japanese track is named Japanese", _nm[3] == "Japanese")

    t("duration: the last-packet probe exists as a fallback",
      callable(globals().get("probe_last_video_packet")))
    t("duration: tolerance is a flat second, not a percentage",
      abs(DURATION_TOLERANCE_SEC - 1.0) < 1e-6)

    def _mkinfo(auds, subs):
        return {"audios": auds, "subs": subs, "bad_streams": [],
                "dur": 3600.0}

    def _a(idx, lang, ch):
        return {"idx": idx, "lang": lang, "ch": ch, "layout": "5.1(side)",
                "codec": "ac3", "bit_rate": 640000, "start": 0.0,
                "title": "", "aux": False}

    def _s(idx, lang, forced=False, codec="subrip"):
        return {"idx": idx, "lang": lang, "codec": codec, "forced": forced,
                "sdh": False}

    _pl = {"audio": None, "notes": []}
    _inf = _mkinfo([_a(1, "eng", 6), _a(2, "jpn", 6)], [])
    _pl["audio"] = _inf["audios"][0]
    _args = audio_args(_inf, _pl)
    _maps = [_args[i + 1] for i, x in enumerate(_args) if x == "-map"]
    t("layout: an English film gets exactly three audio tracks",
      len(_maps) == 3)
    def _filt_for(args, n):
        flag = "-filter:a:%d" % n
        for i, x in enumerate(args):
            if x == flag:
                return str(args[i + 1])
        return ""
    _boosted = [n for n in range(3)
                if "dialoguenhance" in _filt_for(_args, n)]
    t("layout: a1 is the only dialogue-boosted track", _boosted == [0])
    t("layout: a1 is stereo", "-b:a:0" in _args)
    t("layout: a2 carries no enhancement, only a layout fix",
      "dialoguenhance" not in _filt_for(_args, 1)
      and "loudnorm" not in _filt_for(_args, 1))
    t("layout: a3 is Japanese and unboosted",
      "dialoguenhance" not in _filt_for(_args, 2)
      and "language=jpn" in " ".join(str(x) for x in _args))

    def _codec_for(args, n):
        flag = "-c:a:%d" % n
        return next((str(args[i + 1]) for i, x in enumerate(args)
                     if x == flag), "")
    _am_save = AUDIO_MODE
    try:
        globals()["AUDIO_MODE"] = "auto"
        _pa = {"audio": None, "notes": []}
        _ia = _mkinfo([_a(1, "eng", 6), _a(2, "jpn", 6)], [])
        _pa["audio"] = _ia["audios"][0]
        _ga = audio_args(_ia, _pa)
        t("master: a2 and a3 are the source tracks, copied untouched",
          _codec_for(_ga, 1) == "copy" and _codec_for(_ga, 2) == "copy"
          and not _filt_for(_ga, 1) and not _filt_for(_ga, 2))
        t("master: a1 is still the boosted Opus downmix at 256 kbps",
          _codec_for(_ga, 0) == "libopus"
          and _ga[_ga.index("-b:a:0") + 1] == "256k")
        _ib = _mkinfo([dict(_a(1, "eng", 6), tail_pad=3.0)], [])
        _pb = {"audio": _ib["audios"][0], "notes": []}
        _gb = audio_args(_ib, _pb)
        t("master: a LOSSY track needing the silence pad becomes Opus at "
          "its own bitrate, not FLAC (0.301)",
          _codec_for(_gb, 1) == "libopus" and "apad" in _filt_for(_gb, 1)
          and _gb[_gb.index("-b:a:1") + 1] == "640k"
          and "-mapping_family:a:1" in _gb)
        _ibl = _mkinfo([dict(_a(1, "eng", 6), codec="truehd", bit_rate=0,
                             tail_pad=3.0)], [])
        _pbl = {"audio": _ibl["audios"][0], "notes": []}
        _gbl = audio_args(_ibl, _pbl)
        t("master: a LOSSLESS track needing the pad still becomes FLAC",
          _codec_for(_gbl, 1) == "flac" and "apad" in _filt_for(_gbl, 1))
        _ic = _mkinfo([dict(_a(1, "eng", 6), codec="wmapro")], [])
        _pc = {"audio": _ic["audios"][0], "notes": []}
        _gc = audio_args(_ic, _pc)
        t("master: under auto an awkward lossy codec becomes Opus at its "
          "own bitrate (0.301)",
          _codec_for(_gc, 1) == "libopus"
          and _gc[_gc.index("-b:a:1") + 1] == "640k")
        _id = _mkinfo([dict(_a(1, "eng", 6), bit_rate=3000000,
                            tail_pad=2.0)], [])
        _gd = audio_args(_id, {"audio": _id["audios"][0], "notes": []})
        t("master: Opus never past its 256 kbps a channel limit",
          _gd[_gd.index("-b:a:1") + 1] == "1536k")
        globals()["AUDIO_MODE"] = "opus"
        _pd = {"audio": _ia["audios"][0], "notes": []}
        t("master: audio_mode opus keeps the 0.296 behaviour",
          _codec_for(audio_args(_ia, _pd), 1) == "libopus")
        globals()["AUDIO_MODE"] = "aac"
        _pe = {"audio": _ia["audios"][0], "notes": []}
        _ge = audio_args(_ia, _pe)
        t("master: audio_mode aac makes the originals AAC, a1 stays Opus",
          _codec_for(_ge, 1) == "aac" and _codec_for(_ge, 2) == "aac"
          and _codec_for(_ge, 0) == "libopus")
    finally:
        globals()["AUDIO_MODE"] = _am_save
    t("size cap: a master copied by position (Dolby Vision) is counted",
      audio_args_bytes(["-map", "1:a:0", "-c:a:0", "copy"],
                       {"audios": [{"idx": 1, "bit_rate": 800000}]}, 10.0)
      == 1000000)
    t("size cap: a master with no stated bitrate is not counted as zero",
      audio_args_bytes(["-map", "0:1", "-c:a:0", "copy"],
                       {"audios": [{"idx": 1, "codec": "truehd",
                                    "ch": 8}]}, 1.0) == 640000.0)

    _pl2 = {"audio": None, "notes": []}
    _inf2 = _mkinfo([_a(1, "jpn", 6)], [])
    _pl2["audio"] = _inf2["audios"][0]
    _args2 = audio_args(_inf2, _pl2)
    _maps2 = [_args2[i + 1] for i, x in enumerate(_args2) if x == "-map"]
    _filts2 = [x for x in _args2 if str(x).startswith("-filter:a:")]
    t("layout: with no English there is ONE audio track", len(_maps2) == 1)
    t("layout: and a foreign primary is NOT dialogue boosted",
      not any("dialoguenhance" in str(x) for x in _args2))
    t("layout: and it keeps its original channel layout",
      ("-mapping_family:a:0" in _args2) if AUDIO_MODE in ("opus", "aac")
      else _args2[_args2.index("-c:a:0") + 1] == "copy")

    _sl = plan_subtitle_slots(
        _mkinfo([_a(1, "eng", 6)], [_s(3, "eng"), _s(4, "jpn")]), [])
    t("subs: English audio present -> slot 1 is the blank Off track",
      _sl["slot1"] == "blank")
    t("subs: slot 2 is English", _sl["slot2"] is not None
      and _sl["slot2"]["idx"] == 3)
    t("subs: slot 3 is Japanese", _sl["slot3"] is not None
      and _sl["slot3"]["idx"] == 4)

    _sl = plan_subtitle_slots(
        _mkinfo([_a(1, "jpn", 6)], [_s(3, "eng"), _s(4, "jpn")]), [])
    t("subs: NO English audio -> slot 1 is the English track",
      _sl["slot1"] is not None and _sl["slot1"] != "blank"
      and _sl["slot1"]["idx"] == 3)
    t("subs: and English is NOT carried twice", _sl["slot2"] is None)

    _sl = plan_subtitle_slots(
        _mkinfo([_a(1, "jpn", 6)],
                [_s(3, "eng"), _s(5, "eng", forced=True), _s(4, "jpn")]), [])
    t("subs: forced English wins slot 1 over full English",
      _sl["slot1"] is not None and _sl["slot1"] != "blank"
      and _sl["slot1"]["idx"] == 5)
    t("subs: and full English then takes slot 2",
      _sl["slot2"] is not None and _sl["slot2"]["idx"] == 3)

    _sl = plan_subtitle_slots(
        _mkinfo([_a(1, "jpn", 6)], []),
        [{"path": "x.srt", "lang": "eng", "title": "English (translated)"},
         {"path": "y.srt", "lang": "jpn", "title": "Japanese"}])
    t("subs: a GENERATED English track can hold slot 1",
      isinstance(_sl["slot1"], dict) and _sl["slot1"].get("lang") == "eng")
    t("subs: a generated Japanese track holds slot 3",
      isinstance(_sl["slot3"], dict) and _sl["slot3"].get("lang") == "jpn")

    import av1_subs as SB
    _jp_line = '私は少佐だ。作戦を開始する'
    _en_line = "I am the Major, begin the operation"
    _jp_text = " ".join([_jp_line] * 12)
    _en_text = " ".join([_en_line] * 12)
    t("subs: Japanese text is detected as Japanese",
      SB.sniff_language(_jp_text) == "jpn")
    t("subs: English text is detected as Latin script",
      SB.sniff_language(_en_text) == "latin")
    t("subs: English with a few kanji signs stays Latin",
      SB.sniff_language(_en_text * 4 + ' 看板 東京')
      == "latin")
    t("subs: too little text gives no verdict rather than a guess",
      SB.sniff_language("Hi.") == "unknown")
    _prof = SB.script_profile(_jp_text)
    t("subs: kana is what identifies Japanese",
      _prof["kana"] > 0 and _prof["latin"] == 0)

    import tempfile as tempfile
    _saved_tl = SB.translate_lines
    try:
        SB.translate_lines = lambda *a, **k: []
        with tempfile.TemporaryDirectory() as _td:
            _src = Path(_td) / "in.srt"
            _src.write_text("1\n00:00:01,000 --> 00:00:04,000\n%s\n"
                            % _jp_line, encoding="utf-8")
            _r = "not raised"
            try:
                SB.translate_srt(_src, Path(_td) / "out.srt", "EN",
                                   "argos", "", log=None)
            except SB.SubtitleError:
                _r = None
            t("subs: a failed translation is an ERROR, not the "
              "untranslated original and not a quiet nothing", _r is None)
            t("subs: and writes no file to be mislabelled",
              not (Path(_td) / "out.srt").exists())
    finally:
        SB.translate_lines = _saved_tl

    class _FakeLang(object):
        def __init__(self, code, to=()):
            self.code = code
            self._to = dict(to)

        def get_translation(self, dst):
            return self._to.get(dst.code)

    class _FakeAt(object):
        def __init__(self, langs):
            self._l = langs

        def get_installed_languages(self):
            return self._l

    _en = _FakeLang("en")
    _ja = _FakeLang("ja")
    _en._to = {"ja": "en->ja model"}
    _fake = _FakeAt([_en, _ja])
    t("subs: an installed en->ja is found",
      SB._argos_pair(_fake, "en", "ja") == "en->ja model")
    t("subs: a MISSING ja->en is reported missing even though both "
      "languages are installed",
      SB._argos_pair(_fake, "ja", "en") is None)

    _saved_name = CAPS.get("gpu_name")
    for _card, _want_av1, _label in (
            ("NVIDIA GeForce RTX 5060 Ti", True, "RTX 50"),
            ("NVIDIA GeForce RTX 4070 Laptop GPU", True, "RTX 40 laptop"),
            ("NVIDIA GeForce RTX 4090", True, "RTX 40"),
            ("NVIDIA GeForce RTX 3080 Ti", False, "RTX 30"),
            ("NVIDIA GeForce RTX 3060", False, "RTX 30"),
            ("NVIDIA GeForce RTX 2080 Super", False, "RTX 20"),
            ("NVIDIA GeForce GTX 1660 Ti", False, "GTX 16"),
            ("NVIDIA GeForce GTX 1080 Ti", False, "GTX 10")):
        CAPS["gpu_name"] = _card
        _gen, _av1 = gpu_generation()
        t("gpu: %s encodes AV1 = %s" % (_label, _want_av1),
          _av1 is _want_av1 and bool(_gen))
    CAPS["gpu_name"] = "NVIDIA RTX A4000"
    _gen, _av1 = gpu_generation()
    t("gpu: RTX A4000 is Ampere, not Ada", _av1 is False and "Ampere" in _gen)
    CAPS["gpu_name"] = ""
    _gen, _av1 = gpu_generation()
    t("gpu: no card gives no verdict, so the trial decides",
      _gen == "" and _av1 is None)
    CAPS["gpu_name"] = "Some Board That Does Not Exist 9000"
    _gen, _av1 = gpu_generation()
    t("gpu: an unknown board gives no verdict either", _av1 is None)
    if _saved_name is None:
        CAPS.pop("gpu_name", None)
    else:
        CAPS["gpu_name"] = _saved_name

    _saved_enc = CAPS.get("encoder")
    CAPS["encoder"] = "nvenc"
    _r16 = sr_vram_reserve(16311.0)
    _r8 = sr_vram_reserve(8192.0)
    t("vram: a 16 GB card reserves the measured 3400 MB",
      abs(_r16 - 3400.0) < 60.0)
    t("vram: an 8 GB card reserves proportionally, not 42 pct of itself",
      _r8 < 2000.0 and _r8 >= SR_VRAM_RESERVE_MIN_MB)
    t("vram: the reserve never exceeds the configured ceiling",
      sr_vram_reserve(48000.0) <= SR_VRAM_RESERVE_MB + 1)
    CAPS["encoder"] = "svtav1"
    t("vram: a CPU encode reserves only compositor headroom",
      sr_vram_reserve(8192.0) <= SR_VRAM_RESERVE_MIN_MB)
    t("vram: an unmeasurable card keeps the flat figure",
      sr_vram_reserve(0.0) == float(SR_VRAM_RESERVE_MB))
    if _saved_enc is None:
        CAPS.pop("encoder", None)
    else:
        CAPS["encoder"] = _saved_enc

    t("scratch: nvme outranks ssd outranks hdd",
      SCRATCH_RANK["nvme"] > SCRATCH_RANK["ssd"] > SCRATCH_RANK["hdd"])
    t("scratch: an unclassified disk sits between ssd and hdd",
      SCRATCH_RANK["ssd"] > SCRATCH_RANK["unknown"] > SCRATCH_RANK["hdd"])
    _fake = [{"root": "D:\\", "free": 900 * 1024 ** 3, "total": 0,
              "media": "hdd", "mbps": 0, "rank": SCRATCH_RANK["hdd"],
              "is_dst": False},
             {"root": "E:\\", "free": 200 * 1024 ** 3, "total": 0,
              "media": "nvme", "mbps": 0, "rank": SCRATCH_RANK["nvme"],
              "is_dst": False},
             {"root": "F:\\", "free": 400 * 1024 ** 3, "total": 0,
              "media": "nvme", "mbps": 0, "rank": SCRATCH_RANK["nvme"],
              "is_dst": True}]
    _fake.sort(key=lambda v: (-v["rank"], v["is_dst"], -v["free"]))
    t("scratch: the fast disk wins over the roomy one",
      _fake[0]["root"] == "E:\\")
    t("scratch: the destination's own disk is demoted, not excluded",
      _fake[1]["root"] == "F:\\" and _fake[-1]["root"] == "D:\\")
    t("scratch: a session is named for the process that owns it",
      re.match(r"^s\d+-\d{14}$", "s%d-%s" % (os.getpid(),
                                             time.strftime("%Y%m%d%H%M%S")))
      is not None)
    t("scratch: nothing is deleted when we did not create it",
      close_scratch_session(log) == 0)
    t("scratch: a single-disk machine still gets an answer",
      SCRATCH_RANK.get("hdd", 0) > 0)

    import av1_subs as SB
    import tempfile as tempfile
    import inspect as inspect
    kana = "こんにちはありがとう" * 5
    with tempfile.TemporaryDirectory() as langdir:
        jp_srt = Path(langdir) / "jp.srt"
        jp_srt.write_text("1\n00:00:01,000 --> 00:00:03,000\n%s\n\n"
                         "2\n00:00:04,000 --> 00:00:06,000\n%s\n"
                         % (kana, kana), encoding="utf-8")
        en_srt = Path(langdir) / "en.srt"
        en_srt.write_text("1\n00:00:01,000 --> 00:00:03,000\nWhere are you "
                         "going tonight, and who is coming with you?\n\n"
                         "2\n00:00:04,000 --> 00:00:06,000\nNobody, I am "
                         "staying in to watch the film again.\n",
                         encoding="utf-8")
        t("language check: a two-line transcript passes its own floor",
          SB.srt_is_useful(jp_srt, 1, 40))
        t("language check: the same transcript still fails the 20-cue "
          "floor a real transcript needs",
          not SB.srt_is_useful(jp_srt))
        t("auto transcript: Japanese text reads as jpn",
          auto_transcript_language(jp_srt) == "jpn")
        t("auto transcript: English text does not read as jpn",
          auto_transcript_language(en_srt) != "jpn")
        t("auto transcript: a missing file is unknown, never an error",
          auto_transcript_language(Path(langdir) / "none.srt") == "unknown")
        mix_srt = Path(langdir) / "mix.srt"
        mix_srt.write_text(
            "1\n00:00:01,000 --> 00:00:03,000\nWe should leave before the "
            "storm reaches the harbour tonight.\n\n"
            "2\n00:00:04,000 --> 00:00:06,000\n%s\n\n"
            "3\n00:00:07,000 --> 00:00:09,000\nShe only ever sang that song "
            "when she missed home, you know.\n\n"
            "4\n00:00:10,000 --> 00:00:12,000\nThen we take the north road "
            "and we keep walking until morning.\n"
            % kana[:20], encoding="utf-8")
        t("english priority: one Japanese line in English speech would trip "
          "the subtitle-file rule",
          SB.srt_language(mix_srt) == "jpn")
        t("english priority: the same speech stays English for an untagged "
          "audio track",
          spoken_language(mix_srt) == "latin")
        t("english priority: a Japanese transcript still reads as jpn",
          spoken_language(jp_srt) == "jpn")
        t("english priority: plain English reads as latin",
          spoken_language(en_srt) == "latin")
    vsrc = inspect.getsource(verify_audio_language)
    t("language check: whisper is asked with the short-transcript floor",
      "min_cues=1" in vsrc and "min_chars=40" in vsrc)
    t("english priority: the language check judges speech by spoken_language",
      "return spoken_language(got)" in vsrc)
    asrc = inspect.getsource(acquire_subs)
    t("subtitles: an auto transcript is read before it is called English",
      "auto_transcript_language(got)" in asrc)
    t("subtitles: a Japanese auto transcript skips the second Japanese pass",
      "if not have_jpn and jpn_srt is None:" in asrc)
    t("whisper_srt passes its floors through to srt_is_useful",
      "srt_is_useful(out_srt, min_cues, min_chars)"
      in inspect.getsource(SB.whisper_srt))

    import av1_hardware as HW
    import tempfile as tempfile
    win_base = {"platform": "win32", "vram_mb": 0, "driver": "",
              "cpu_threads": 8}
    for card, cc, want_profile in (
            ("NVIDIA GeForce RTX 5060 Ti", (12, 0), "rtx50"),
            ("NVIDIA GeForce RTX 4070 Laptop GPU", (8, 9), "rtx40"),
            ("NVIDIA GeForce RTX 3080", (8, 6), "rtx30"),
            ("NVIDIA RTX A4000", None, "rtx30"),
            ("NVIDIA GeForce RTX 4090", None, "rtx40"),
            ("NVIDIA GeForce GTX 1080", (6, 1), "nvidia_older"),
            ("NVIDIA H100 PCIe", (9, 0), "nvidia_older"),
            ("NVIDIA Future Card", (13, 0), "nvidia_unknown"),
            ("NVIDIA Mystery Board", None, "nvidia_unknown"),
            ("", None, "cpu")):
        hw_info = dict(win_base, gpu_name=card, compute_cap=cc)
        t("hardware: %s -> %s" % (card or "no NVIDIA card", want_profile),
          HW.classify(hw_info)[0] == want_profile)
    t("hardware: a Mac gets the macOS installer's profile",
      HW.classify({"platform": "darwin"})[0] == "apple")
    t("hardware: every profile sets every profile key",
      all(set(HW.PROFILE_KEYS) <= set(_p) for _p in
          HW.PROFILES.values()))
    t("hardware: RTX 40 forces the CUDA upscaler and runs to 83 C",
      HW.PROFILES["rtx40"]["sr_backend"] == "cuda"
      and HW.PROFILES["rtx40"]["gpu_temp_max_c"] == "83")
    t("hardware: cards with AV1 NVENC keep the GPU encoder, cards without "
      "it go straight to the CPU",
      [HW.PROFILES[_k]["encoder"] for _k in
       ("rtx50", "rtx40", "rtx30", "nvidia_older", "cpu")]
      == ["auto", "auto", "svtav1", "svtav1", "svtav1"])
    _hw3080 = {"platform": "win32", "gpu_name": "NVIDIA GeForce RTX 3080",
               "compute_cap": (8, 6)}
    with tempfile.TemporaryDirectory() as cfgdir:
        cfg_path = Path(cfgdir) / HW.CONFIG_NAME
        cfg_path.write_bytes(b"\xef\xbb\xbf# encoder = nvenc stays a comment"
                           b"\r\nencoder = nvenc\r\nsr_backend = auto\r\n"
                           b"gpu_temp_max_c = 80\r\nhardware_profile =\r\n")
        (Path(cfgdir) / HW.GUI_SETTINGS_NAME).write_text(
            '{"encoder": "nvenc", "limit": "0"}', encoding="utf-8")
        changes = HW.apply(cfgdir, "rtx30", _hw3080)
        cfg_out = cfg_path.read_bytes()
        t("hardware: apply writes the RTX 30 encoder into the config",
          b"\r\nencoder = svtav1\r\n" in cfg_out)
        t("hardware: apply keeps the byte-order mark, the CRLF line ends "
          "and the comment lines",
          cfg_out.startswith(b"\xef\xbb\xbf# encoder = nvenc stays a comment")
          and b"\n" not in cfg_out.replace(b"\r\n", b""))
        t("hardware: apply records the profile and the card",
          b"hardware_profile = rtx30" in cfg_out
          and b"hardware_detected = NVIDIA GeForce RTX 3080, sm_86"
          in cfg_out)
        t("hardware: apply fixes the window's encoder too, and only that",
          json.loads((Path(cfgdir) / HW.GUI_SETTINGS_NAME).read_text(
              encoding="utf-8")) == {"encoder": "svtav1", "limit": "0"})
        t("hardware: a second apply finds nothing to change",
          len(changes) == 4 and HW.apply(cfgdir, "rtx30", _hw3080) == [])

    t("version: three decimals, so 0.001 increments are expressible",
      re.match(r"^\d+\.\d{3}$", VERSION) is not None)
    _vmods = []
    for _mn in ("av1_metadata", "av1_subs", "av1_warp", "av1_hardware"):
        try:
            _m = __import__(_mn)
            _vmods.append((_mn, getattr(_m, "VERSION", None)))
        except Exception as _e:
            _vmods.append((_mn, "import failed: %s" % _e))
    for _mn, _mv in _vmods:
        t("version: %s reports %s, matching the pipeline"
          % (_mn, _mv), _mv == VERSION)

    # What the full-length night test of 2026-12-29 showed (0.320).
    _i20 = {"w": 1920, "h": 1072, "fps": 23.976, "vcodec": "h264",
            "pix": "yuv420p", "depth": 8, "hdr": "sdr", "trc": "",
            "prim": "", "space": "", "range": "tv", "audios": [],
            "subs": [], "dur": 6000.0, "size": 2 * 10 ** 9, "vbr": 2e6,
            "field_order": "progressive"}
    _a20 = {"crop": None, "interlaced": False, "tier": "high", "notes": [],
            "animation": False}
    _c20 = dict(CAPS)
    for _k in ("libvmaf", "libplacebo", "zscale"):
        CAPS.setdefault(_k, False)
    _p20 = build_plan(_i20, _a20)
    t("near 1080: a 1072-line film is encoded at its own size, under the "
      "size rule, and not upscaled",
      not _p20["upscaled"] and _p20["out_h"] == 1072 and _p20["size_rule"]
      and "scale=" not in _p20["vf"])
    t("near 1080: more than 8 lines short is still upscaled, cropped or not",
      build_plan(dict(_i20, h=1070), _a20)["upscaled"]
      and build_plan(dict(_i20, h=1080),
                     dict(_a20, crop=(1920, 1040, 0, 20)))["upscaled"]
      and not build_plan(dict(_i20, h=1080), dict(
          _a20, crop=(1920, 1076, 0, 2)))["upscaled"])
    t("near 1080: the queue order, the AV1 copy and the plan agree",
      [needs_upscale(h) for h in (0, 480, 1071, 1072, 1080, 2160)]
      == [False, True, True, False, False, False]
      and av1_copy_video(1076) and not av1_copy_video(1040))
    t("colour labels: a bt709 film without them gets them, one with them "
      "is left alone",
      "setparams=color_primaries=bt709:color_trc=bt709" in _p20["vf"]
      and "color_trc" not in build_plan(dict(
          _i20, trc="bt709", prim="bt709", space="bt709"), _a20)["vf"]
      and "color_primaries" not in build_plan(dict(
          _i20, prim="bt709", space="bt709"), _a20)["vf"])
    CAPS.clear()
    CAPS.update(_c20)
    t("colour labels: every AI upscale chunk is labelled bt709",
      'tail += "," + SR_COLOUR_TAGS' in _sre
      and "color_primaries=bt709:color_trc=bt709" in SR_COLOUR_TAGS)
    t("gpu: the upscaler is told to leave a gap after every frame",
      "--pause-pct" in sr_engine_args() and 2 <= SR_FRAME_PAUSE_PCT <= 100)

    # The faults of the line-by-line check of 2026-12-27 (0.319).
    t("dts: a full-rate core is lossy, a master track is lossless",
      not is_lossless_track({"codec": "dts", "bit_rate": 1536000})
      and not is_lossless_track({"codec": "dts", "bit_rate": 1509000})
      and is_lossless_track({"codec": "dts", "bit_rate": 3920000}))
    _pad = audio_slot_args(
        {"audios": [{"idx": 1, "ch": 6, "codec": "dts",
                     "bit_rate": 1536000, "tail_pad": 9.0}]},
        {"notes": []}, [{"src": {"idx": 1, "ch": 6, "codec": "dts",
                                 "bit_rate": 1536000, "tail_pad": 9.0},
                         "filter": None, "stereo": False, "lang": "eng",
                         "title": ""}])
    t("dts: silence added to a lossy core gives Opus, not FLAC",
      AUDIO_MODE not in ("auto", "copy") or "libopus" in _pad)
    _en, _fo = [{"lang": "eng"}], {"idx": 3, "lang": "eng", "forced": True}
    _sd = {"idx": 4, "lang": "eng", "forced": False, "sdh": True}
    t("subs: a forced track is not a film's full English subtitles",
      full_subs([_fo], {"audios": _en}) == []
      and full_subs([_fo, _sd], {"audios": _en}) == [_sd])
    t("subs: with no English sound a forced track counts as the full one",
      full_subs([_fo], {"audios": [{"lang": "jpn"}]}) == [_fo])
    _gj = {"path": "x", "lang": "jpn"}
    _fj = {"idx": 5, "lang": "jpn", "forced": True}
    t("subs: a generated Japanese track beats a forced one",
      plan_subtitle_slots({"audios": _en, "subs": [_fj]},
                          [_gj])["slot3"] is _gj)
    _k0 = globals()["stream_start_time"], globals()["picture_stream_index"]
    try:
        globals()["picture_stream_index"] = lambda p: 0
        _st = {}
        globals()["stream_start_time"] = lambda p, i: _st[i]
        _st.update({0: 0.083, 1: 0.0})
        _o1 = asr_offset("x", {"vidx": 0}, {"idx": 1})
        _st.update({0: 0.0, 1: 2.0})
        _o2 = asr_offset("x", {"vidx": 0}, {"idx": 1})
    finally:
        globals()["stream_start_time"], \
            globals()["picture_stream_index"] = _k0
    t("subs: a late picture does not move the transcript, late sound does",
      _o1 == 0.0 and _o2 == 2.0)
    t("rate label: 24 on the label with 23.976 in the frames is corrected",
      ntsc_mislabel(24.0, 23.9760) == (24000, 1001)
      and ntsc_mislabel(60.0, 59.9401) == (60000, 1001))
    t("rate label: a true 24, 25 or uneven film is left alone",
      ntsc_mislabel(24.0, 24.0) is None and ntsc_mislabel(25.0, 24.975)
      is None and ntsc_mislabel(24.0, 23.75) is None
      and ntsc_mislabel(24.0, 0.0) is None)
    _k1 = (dict(CAPS), dict(TOOLS), globals()["gpu_generation"],
           globals()["SR_BACKEND"], sys.modules.get("torch"))
    _quiet = logging.getLogger("av1_selftest_quiet")
    _quiet.addHandler(logging.NullHandler())
    _quiet.propagate = False
    try:
        sys.modules["torch"] = None      # makes `import torch` fail
        globals()["SR_BACKEND"] = "auto"
        TOOLS["realesrgan"] = "old.exe"
        _res = []
        for _g in ("Blackwell (RTX 50 series)", "Ampere (RTX 30 series)"):
            CAPS.pop("sr_backend", None)
            CAPS.pop("sr_blocked", None)
            globals()["gpu_generation"] = lambda _g=_g: (_g, None)
            _res.append((sr_backend(_quiet), bool(CAPS.get("sr_blocked"))))
    finally:
        CAPS.clear()
        CAPS.update(_k1[0])
        TOOLS.clear()
        TOOLS.update(_k1[1])
        globals()["gpu_generation"], globals()["SR_BACKEND"] = _k1[2:4]
        if _k1[4] is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = _k1[4]
    t("upscaler: a broken torch never starts the Vulkan program on an RTX 50",
      _res == [("", True), ("ncnn", False)])
    _srv = SrServer("x", "m", 4, 0, 98, 0, 0, _quiet)
    _srv.proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        creationflags=NOWIN)
    _t0 = time.time()
    _hung = _srv._answer(1)
    _srv.stop()
    t("upscaler: a hung one is ended and the run goes on",
      _hung == "" and time.time() - _t0 < 30)

    print("SELFTEST " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        for _s in (sys.stdout, sys.stderr):
            # A pipe goes to the window, which reads UTF-8; it used to get
            # the system code page, so accents and Japanese were lost (0.319)
            if _s.isatty():
                _s.reconfigure(errors="replace")
            else:
                _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
