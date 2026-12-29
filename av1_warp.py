# av1_warp.py
# Puts a finished file's audio back on its master's timeline. It's the manual
# fix done by machine: line the two waveforms up, walk the film, and nudge
# the playback rate each minute so the peaks sit on the master's peaks.
#
# It never cuts. Every sample is resampled, and the per-minute changes are
# tiny (0.05 pct is under a cent of pitch). Before the walk it locks the start
# points with one search over the whole track, otherwise the walk can begin
# seconds out and chase that the whole film.
#
# It can't bring back audio that was never written. A short track ends up on
# the right timecode with the gap still in it.
#
# The old mkvmerge --sync fixes are gone. They only work when the error is a
# straight line, and on a real file it was steps (flat for ten minutes, then
# flat at +1.55 s).

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

# No console window per ffmpeg call on Windows.
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# Correlation walk settings.
PROBE_SR = 16000
SEG_SEC = 90.0
FINE_SEARCH = 0.5
WIDE_SEARCH = 6.0
MIN_PEAK_RATIO = 8.0
DEFAULT_STEP = 60.0
ENV_HZ = 100.0
SPIKE_TOL = 0.25
STEP_NOTE_MS = 400.0
# Anything already within 40 ms gets left alone. You can't see lip sync that
# close, and rewriting it costs a lossy pass and a full remux for nothing.
SKIP_MS = 40.0
# A jump this big between two readings is missing audio, not drift. It gets
# filled with silence of the same length. Stretching the minute to cover
# 1.2 s would move the pitch a third of a semitone, easy to hear on music.
STEP_RATE = 0.002
STEP_FLOOR_SEC = 0.100
SHORT_SEG = 12.0

# Hard limits. The tool before this one didn't have them and The Simpsons
# Movie got read as 206 s out, then got 206 s of silence padded onto the
# front. A reading that big is a bad correlation, never a real offset.
SANITY_OFFSET_SEC = 10.0
SANITY_RATE = 0.02
SANITY_HEAD_SEC = 10.0
SANITY_TOTAL_GAP_SEC = 30.0

# Has to match the pipeline's VERSION, selftest checks it.
VERSION = "0.320"


def _run(cmd, timeout=None):
    return subprocess.run(cmd, capture_output=True, timeout=timeout,
                          creationflags=NOWIN)


def _pcm(ffmpeg, path, stream, start, dur, rate=PROBE_SR):
    import numpy as np
    p = _run([ffmpeg, "-hide_banner", "-v", "error", "-nostdin",
              "-ss", "%.3f" % max(0.0, start), "-i", str(path),
              "-t", "%.3f" % dur, "-map", stream, "-vn", "-sn",
              "-af", "aresample=%d,aformat=channel_layouts=mono" % rate,
              "-c:a", "pcm_s16le", "-f", "s16le", "-"], timeout=1800)
    return np.frombuffer(p.stdout, dtype="<i2").astype(np.float32)


# Offset of one clip against another by FFT cross correlation, plus how
# clearly the peak stands out.
def _lag_seconds(a, ref, maxlag_sec, minlag_sec=None, rate=PROBE_SR):
    import numpy as np
    try:
        from scipy import signal
    except ImportError:
        return None, 0.0
    n = min(len(a), len(ref))
    if n < rate:
        return None, 0.0
    a = a[:n] - a[:n].mean()
    b = ref[:n] - ref[:n].mean()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return None, 0.0
    a, b = a / na, b / nb
    k = int(maxlag_sec * rate)
    kmin = int((-maxlag_sec if minlag_sec is None else minlag_sec) * rate)
    c = signal.correlate(b, a, mode="full", method="fft")
    mid = len(c) // 2
    lo, hi = max(0, mid + kmin), min(len(c), mid + k + 1)
    seg = c[lo:hi]
    if not len(seg):
        return None, 0.0
    seg = np.abs(seg)
    i = int(np.argmax(seg))
    med = float(np.median(seg))
    ratio = (float(seg[i]) / med) if med else 0.0
    return (lo + i - mid) / float(rate), ratio


def audio_offset(ffmpeg, out_path, src_path, t, out_stream="a:0",
                 src_stream="a:0", expect=0.0, search=FINE_SEARCH,
                 seg=SEG_SEC):
    a = _pcm(ffmpeg, out_path, "0:" + out_stream, t, seg)
    b = _pcm(ffmpeg, src_path, "0:" + src_stream, t + expect - search,
             seg + 2 * search)
    lag, conf = _lag_seconds(a, b, search * 2, 0.0)
    if lag is None:
        return None, 0.0
    return lag - search + expect, conf


# Straight line fit through the readings with outliers thrown out first
# (Theil-Sen), so one bad reading can't tilt it.
def robust_line(ts, es, min_keep=3):
    import numpy as np
    ts = np.asarray(ts, dtype=float)
    es = np.asarray(es, dtype=float)
    keep = np.ones(len(ts), dtype=bool)
    if len(ts) >= 4 and ts.max() > ts.min():
        sl = [(es[j] - es[i]) / (ts[j] - ts[i])
              for i in range(len(ts)) for j in range(i + 1, len(ts))
              if ts[j] != ts[i]]
        if sl:
            rs = float(np.median(sl))
            rb = float(np.median(es - rs * ts))
            dev = np.abs(es - (rs * ts + rb))
            tol = max(0.050, 4.0 * (float(np.median(dev)) or 0.005))
            k = dev <= tol
            if int(k.sum()) >= min_keep:
                keep = k
    if int(keep.sum()) < 2 or ts[keep].max() == ts[keep].min():
        return 0.0, float(np.median(es[keep])), keep, 0.0
    slope, intercept = np.polyfit(ts[keep], es[keep], 1)
    resid = es[keep] - (slope * ts[keep] + intercept)
    return (float(slope), float(intercept), keep,
            float(np.sqrt((resid ** 2).mean())))


# Step one, lock the start. Whole-track loudness curves correlated with no
# limit on where the match can land. The master's curve is cached so later
# tracks of the same file skip the decode.
def _envelope(ffmpeg, path, stream, rate=8000):
    import numpy as np
    p = _run([ffmpeg, "-hide_banner", "-v", "error", "-nostdin",
              "-i", str(path), "-map", "0:" + stream, "-vn", "-sn",
              "-af", "aresample=%d,aformat=channel_layouts=mono" % rate,
              "-c:a", "pcm_s16le", "-f", "s16le", "-"], timeout=7200)
    x = np.frombuffer(p.stdout, dtype="<i2").astype(np.float32)
    if not len(x):
        return None
    per = int(rate / ENV_HZ)
    n = (len(x) // per) * per
    if n < per:
        return None
    return np.abs(x[:n]).reshape(-1, per).mean(axis=1)


_ENV_CACHE = {}


def global_align(ffmpeg, out_path, src_path, out_stream="a:0",
                 src_stream="a:0", log=print):
    import numpy as np
    try:
        from scipy import signal
    except ImportError:
        return None, 0.0
    eo = _envelope(ffmpeg, out_path, out_stream)
    key = (str(src_path), src_stream)
    es = _ENV_CACHE.get(key)
    if es is None:
        es = _envelope(ffmpeg, src_path, src_stream)
        if es is not None:
            _ENV_CACHE.clear()
            _ENV_CACHE[key] = es
    if eo is None or es is None:
        return None, 0.0
    a = eo - eo.mean()
    b = es - es.mean()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return None, 0.0
    c = signal.correlate(b / nb, a / na, mode="full", method="fft")
    c = np.abs(c)
    i = int(np.argmax(c))
    med = float(np.median(c))
    ratio = (float(c[i]) / med) if med else 0.0
    lag = (i - (len(a) - 1)) / ENV_HZ
    log("  broad start search: %+.2f s over the whole waveform "
        "(sharpness %.1f)" % (lag, ratio))
    if abs(lag) > SANITY_OFFSET_SEC:
        log("  REJECTED: %+.1f s is not a plausible offset; treating the "
            "start as unknown" % lag)
        return None, ratio
    return lag, ratio


# Step two, walk the film one reading a minute. Where two readings jump,
# localise_step halves the gap until it finds where the audio went missing so
# the silence goes into a pause and not mid line.
def measure_anchors(ffmpeg, out_path, src_path, duration, out_stream,
                    src_stream="a:0", step=DEFAULT_STEP, start=0.0,
                    log=print):
    anchors = []
    t = max(0.0, duration * 0.01)
    predicted = start
    while t <= duration * 0.99:
        off, conf = audio_offset(ffmpeg, out_path, src_path, t,
                                 out_stream, src_stream,
                                 expect=predicted, search=FINE_SEARCH)
        good = (off is not None and conf >= MIN_PEAK_RATIO
                and abs(off - predicted) < FINE_SEARCH * 0.95
                and abs(off) <= SANITY_OFFSET_SEC)
        how = "fine"
        if not good:
            off2, conf2 = audio_offset(ffmpeg, out_path, src_path, t,
                                       out_stream, src_stream,
                                       expect=predicted,
                                       search=WIDE_SEARCH)
            if (off2 is not None and conf2 >= MIN_PEAK_RATIO
                    and abs(off2) <= SANITY_OFFSET_SEC):
                off, conf, good, how = off2, conf2, True, "wide"
        anchors.append({"t": t, "offset": off, "conf": conf,
                        "good": good, "how": how})
        if good:
            predicted = off
        t += step

    vals = [a["offset"] if a["good"] else None for a in anchors]
    for i, a in enumerate(anchors):
        if not a["good"]:
            continue
        win = [v for v in vals[max(0, i - 2):i + 3] if v is not None]
        if len(win) >= 3:
            med = sorted(win)[len(win) // 2]
            if abs(a["offset"] - med) > SPIKE_TOL:
                a["good"] = False
                a["how"] = "spike"
    used = [a for a in anchors if a["good"]]
    if used:
        first_t, last_t = used[0]["t"], used[-1]["t"]
        blind_tail = duration - last_t
        blind_head = first_t
        gap = 0.0
        for x, y in zip(used, used[1:]):
            gap = max(gap, y["t"] - x["t"])
        limit = max(120.0, duration * 0.05)
        if blind_tail > limit:
            return None, ("no usable audio after %.0f s of %.0f s - the "
                          "track looks truncated, not merely hard to "
                          "measure" % (last_t, duration))
        if blind_head > limit:
            return None, ("no usable audio before %.0f s - the track "
                          "looks truncated at the head" % first_t)
        if gap > limit:
            return None, ("a %.0f s stretch has no usable audio; refusing "
                          "to guess across it" % gap)
    jumps = sum(1 for x, y in zip(used, used[1:])
                if abs(y["offset"] - x["offset"]) > STEP_NOTE_MS / 1000.0)
    log("  %d of %d anchors usable%s"
        % (len(used), len(anchors),
           "" if not jumps else ", %d step(s) over %.0f ms"
           % (jumps, STEP_NOTE_MS)))
    if len(used) < 3:
        return None, "only %d usable anchors" % len(used)
    return anchors, None


def localise_step(ffmpeg, out_path, src_path, t_a, t_b, o_a, o_b,
                  out_stream, src_stream, log=print):
    lo, hi = t_a, t_b
    for _ in range(4):
        mid = (lo + hi) / 2.0
        off, conf = audio_offset(ffmpeg, out_path, src_path, mid,
                                 out_stream, src_stream, expect=o_a,
                                 search=WIDE_SEARCH, seg=SHORT_SEG)
        if off is None or conf < MIN_PEAK_RATIO:
            break
        if abs(off - o_a) <= abs(off - o_b):
            lo = mid
        else:
            hi = mid
    where = (lo + hi) / 2.0
    log("    step localised to %.0f s (+/- %.0f s)"
        % (where, (hi - lo) / 2.0))
    return where


# Turns the readings into a time map. Drift gets a tiny speed change, lost
# audio gets silence at the spot it went missing.
def build_warp(anchors, duration, start=0.0, log=print, localiser=None):
    import numpy as np
    good = [a for a in anchors if a["good"]]
    pts = [(0.0, good[0]["offset"])]
    pts += [(a["t"], a["offset"]) for a in good]
    pts += [(duration, good[-1]["offset"])]
    clean = [pts[0]]
    for t, o in pts[1:]:
        if t > clean[-1][0] + 1e-6:
            clean.append((t, o))

    old_t, new_t, gaps = [clean[0][0]], [clean[0][0] + clean[0][1]], []
    for (t0, o0), (t1, o1) in zip(clean, clean[1:]):
        span = t1 - t0
        d = o1 - o0
        threshold = max(STEP_FLOOR_SEC, span * STEP_RATE)
        if d > threshold and localiser is not None:
            ts = localiser(t0, t1, o0, o1)
            ts = min(max(ts, t0 + 1e-3), t1 - 1e-3)
            old_t.append(ts)
            new_t.append(ts + o0)
            gaps.append((ts + o0, ts + o1))
            old_t.append(ts + 1e-6)
            new_t.append(ts + o1)
            old_t.append(t1)
            new_t.append(t1 + o1)
        else:
            old_t.append(t1)
            new_t.append(t1 + o1)
    old_t = np.array(old_t, dtype=float)
    new_t = np.array(new_t, dtype=float)
    for i in range(1, len(new_t)):
        if new_t[i] <= new_t[i - 1]:
            new_t[i] = new_t[i - 1] + 1e-6
    d_old, d_new = np.diff(old_t), np.diff(new_t)
    rate = np.where(d_old > 1e-5, d_new / np.maximum(d_old, 1e-9), 1.0)
    worst = float(np.max(np.abs(1.0 - rate[d_old > 1e-5])))
    total_gap = sum(b - a for a, b in gaps)
    head = float(new_t[0])
    log("  warp: %d segments, playback rate within %.4f pct of normal, "
        "%d silence insert(s) totalling %.3f s, net %+.3f s"
        % (len(rate), worst * 100, len(gaps), total_gap,
           new_t[-1] - old_t[-1]))
    problems = []
    if worst > SANITY_RATE:
        problems.append("a segment would play %.2f pct off speed"
                        % (worst * 100))
    if head > SANITY_HEAD_SEC:
        problems.append("%.1f s of silence would be padded at the head"
                        % head)
    if total_gap > SANITY_TOTAL_GAP_SEC:
        problems.append("%.1f s of silence would be inserted mid-film"
                        % total_gap)
    if abs(float(new_t[-1]) - float(old_t[-1])) > SANITY_OFFSET_SEC:
        problems.append("the track would change length by %.1f s"
                        % (float(new_t[-1]) - float(old_t[-1])))
    if problems:
        raise ValueError("refusing to conform: " + "; ".join(problems)
                         + ". That is a bad measurement, not a broken film.")
    return old_t, new_t, gaps


# Resamples the audio onto the new timeline in blocks.
def warp_pcm(raw_in, raw_out, ch, rate, old_t, new_t, gaps=(),
             log=print):
    import numpy as np
    src = np.memmap(raw_in, dtype="<i2", mode="r")
    n_old = len(src) // ch
    src = src.reshape(n_old, ch)
    have = n_old / float(rate)
    if float(old_t[-1]) > have:
        short = float(old_t[-1]) - have
        if short > 30.0:
            raise RuntimeError(
                "the map needs %.1f s of audio but the track only holds "
                "%.1f s; refusing to invent %.1f s"
                % (float(old_t[-1]), have, short))
        new_end = float(np.interp(have, old_t, new_t))
        keep = np.asarray(old_t) <= have
        old_t = np.append(np.asarray(old_t)[keep], have)
        new_t = np.append(np.asarray(new_t)[keep], new_end)
    n_new = int(float(new_t[-1]) * rate)
    head = max(0.0, float(new_t[0]))
    head_n = int(head * rate)
    block = 1 << 21
    with open(raw_out, "wb") as fh:
        if head_n > 0:
            log("  padding %.3f s of silence at the head" % head)
            fh.write(np.zeros((head_n, ch), dtype="<i2").tobytes())
        for start_i in range(head_n, n_new, block):
            stop = min(start_i + block, n_new)
            tau = np.arange(start_i, stop, dtype=np.float64) / rate
            t_old = np.interp(tau, new_t, old_t)
            idx = np.clip(t_old * rate, 0, n_old - 1.000001)
            i0 = idx.astype(np.int64)
            frac = (idx - i0).astype(np.float32)
            lo_i, hi_i = int(i0.min()), min(int(i0.max()) + 2, n_old)
            chunk = np.asarray(src[lo_i:hi_i], dtype=np.float32)
            if len(chunk) < 2:
                break
            rel = np.clip(i0 - lo_i, 0, len(chunk) - 2)
            a = chunk[rel]
            b = chunk[rel + 1]
            out = a + (b - a) * frac[:, None]
            np.clip(out, -32768, 32767, out=out)
            for g0, g1 in gaps:
                if g1 > tau[0] and g0 < tau[-1]:
                    out[(tau >= g0) & (tau < g1)] = 0.0
            fh.write(out.astype("<i2").tobytes())
    if gaps:
        log("  %d silence insert(s), %.3f s total, where audio was missing"
            % (len(gaps), sum(b - a for a, b in gaps)))
    log("  wrote %.1f s of conformed audio" % (n_new / float(rate)))
    return raw_out


# Rebuilding the file: original picture, subs, fonts and chapters, the fixed
# audio tracks re-encoded to Opus, untouched tracks left where they were.
def audio_streams(ffprobe, path):
    p = _run([ffprobe, "-v", "error", "-select_streams", "a",
              "-show_entries",
              "stream=index,codec_name,channels,sample_rate,bit_rate:"
              "stream_tags=language,title,BPS",
              "-print_format", "json", str(path)], timeout=300)
    try:
        streams = json.loads(p.stdout.decode("utf-8", "replace"))["streams"]
    except Exception:
        return []
    out = []
    for n, s in enumerate(streams):
        tags = {k.lower(): v for k, v in (s.get("tags") or {}).items()}
        br = s.get("bit_rate") or tags.get("bps") or 0
        try:
            br = int(br)
        except (TypeError, ValueError):
            br = 0
        out.append({"a_index": n, "codec": s.get("codec_name") or "",
                    "ch": int(s.get("channels") or 2),
                    "rate": int(s.get("sample_rate") or 48000),
                    "bit_rate": br,
                    "lang": (tags.get("language") or "und").lower(),
                    "title": tags.get("title") or ""})
    return out


def rebuild_track(ffmpeg, raw, ch, rate, bitrate, dest, log=print):
    target = int((bitrate or 0) / 1000)
    if not target or target > 256 * ch:
        target = 128 * ch
    kbps = max(96, min(768, 256 * ch, target))
    cmd = [ffmpeg, "-hide_banner", "-v", "error", "-y",
           "-f", "s16le", "-ar", str(rate), "-ac", str(ch), "-i", str(raw),
           "-c:a", "libopus", "-b:a", "%dk" % kbps, "-vbr", "on",
           "-application", "audio"]
    if ch > 2:
        cmd += ["-mapping_family", "1"]
    cmd += [str(dest)]
    p = _run(cmd, timeout=7200)
    if p.returncode != 0 or not Path(dest).exists():
        raise RuntimeError("re-encode failed: "
                           + p.stderr.decode("utf-8", "replace")[-300:])
    log("  re-encoded at %d kbps" % kbps)
    return dest


def remux(mkvmerge, original, new_audio, dest, log=print):
    ident = _run([mkvmerge, "-J", str(original)], timeout=600)
    try:
        d = json.loads(ident.stdout.decode("utf-8-sig", "replace"))
    except Exception:
        return False, "could not identify the original"
    tracks = d.get("tracks", [])
    vids = [t["id"] for t in tracks if t["type"] == "video"]
    subs = [t["id"] for t in tracks if t["type"] == "subtitles"]
    auds = [t["id"] for t in tracks if t["type"] == "audio"]
    slot_of = {a["a_index"]: k for k, a in enumerate(new_audio, start=1)}
    keep_ids = [tid for n, tid in enumerate(auds) if n not in slot_of]

    cmd = [mkvmerge, "-o", str(dest)]
    if keep_ids:
        cmd += ["--audio-tracks", ",".join(str(t) for t in keep_ids)]
    else:
        cmd += ["--no-audio"]
    cmd += [str(original)]
    for a in new_audio:
        cmd += ["--language", "0:%s" % a["lang"]]
        if a.get("title"):
            cmd += ["--track-name", "0:%s" % a["title"]]
        cmd += ["--default-track-flag",
                "0:%d" % (1 if a["a_index"] == 0 else 0), str(a["path"])]
    order = [(0, i) for i in vids]
    for n, tid in enumerate(auds):
        order.append((slot_of[n], 0) if n in slot_of else (0, tid))
    order += [(0, i) for i in subs]
    cmd += ["--track-order", ",".join("%d:%d" % f for f in order)]
    if keep_ids:
        log("  carrying %d untouched audio track(s) through unchanged"
            % len(keep_ids))
    p = _run(cmd, timeout=21600)
    out = p.stdout.decode("utf-8", "replace")
    if p.returncode > 1 or not Path(dest).exists():
        return False, out[-400:]
    if p.returncode == 1:
        log("  mkvmerge finished WITH WARNINGS:")
        for line in [x for x in out.splitlines()
                     if "warning" in x.lower()][:8]:
            log("    " + line.strip())
    return True, "ok"


# The whole repair for one file.
def conform(ffmpeg, ffprobe, mkvmerge, out_path, src_path, workdir,
            step=DEFAULT_STEP, src_stream="a:0", langs=("eng", "en"),
            apply=False, log=print, skip_ms=SKIP_MS):
    out_path = Path(out_path)
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    d = _run([ffprobe, "-v", "error", "-show_entries", "format=duration",
              "-of", "default=nk=1:nw=1", str(out_path)], timeout=120)
    try:
        duration = float(d.stdout.decode().strip())
    except Exception:
        return {"ok": False, "why": "could not read the output duration"}
    streams = audio_streams(ffprobe, out_path)
    if not streams:
        return {"ok": False, "why": "no audio in the output"}
    if duration < SEG_SEC * 2:
        log("  only %.0f s long, too short to conform; left alone"
            % duration)
        return {"ok": True, "report": {}, "applied": False,
                "skipped": True, "why": "too short to measure"}
    if langs:
        wanted = [s for s in streams if s["lang"] in langs]
        if not wanted:
            log("  no track matches %s; conforming all of them instead"
                % ",".join(langs))
            wanted = list(streams)
    else:
        wanted = list(streams)
    dropped = [s for s in streams if s not in wanted]
    log("audio: %d track(s) present, %d to conform"
        % (len(streams), len(wanted)))
    if dropped:
        log("  dropping: %s"
            % ", ".join("a:%d %s %s" % (s["a_index"], s["lang"],
                                        s["title"]) for s in dropped))
    built, report = [], {}
    for s in wanted:
        stream = "a:%d" % s["a_index"]
        log("")
        log("track %s (%s, %dch)" % (stream, s["lang"], s["ch"]))
        start, sconf = global_align(ffmpeg, out_path, src_path, stream,
                                    src_stream, log)
        if start is None:
            start = 0.0
        anchors, why = measure_anchors(ffmpeg, out_path, src_path,
                                       duration, stream, src_stream,
                                       step, start, log)
        if anchors is None:
            return {"ok": False, "why": why}
        good = [a for a in anchors if a["good"]]
        report[stream] = {"start": start, "anchors": anchors,
                          "first_ms": good[0]["offset"] * 1000,
                          "last_ms": good[-1]["offset"] * 1000}
        log("  offset %+.0f ms at %.0f s  ->  %+.0f ms at %.0f s"
            % (good[0]["offset"] * 1000, good[0]["t"],
               good[-1]["offset"] * 1000, good[-1]["t"]))
        worst = max(abs(a["offset"]) for a in good) * 1000.0
        report[stream]["worst_ms"] = worst
        if worst < skip_ms:
            log("  worst error %.0f ms, under the %.0f ms threshold; "
                "leaving this track alone" % (worst, skip_ms))
            continue
        if not apply:
            continue
        try:
            old_t, new_t, gaps = build_warp(
                anchors, duration, start, log,
                localiser=lambda ta, tb, oa, ob: localise_step(
                    ffmpeg, out_path, src_path, ta, tb, oa, ob,
                    stream, src_stream, log))
        except ValueError as e:
            log("  %s" % e)
            return {"ok": False, "why": str(e)}
        raw = workdir / ("t%d.raw" % s["a_index"])
        warped = workdir / ("t%d.warp.raw" % s["a_index"])
        log("  decoding")
        p = _run([ffmpeg, "-hide_banner", "-v", "error", "-y",
                  "-i", str(out_path), "-map", "0:" + stream,
                  "-f", "s16le", "-acodec", "pcm_s16le",
                  "-ar", str(s["rate"]), "-ac", str(s["ch"]), str(raw)],
                 timeout=7200)
        if p.returncode != 0:
            return {"ok": False, "why": "decode failed: "
                    + p.stderr.decode("utf-8", "replace")[-200:]}
        log("  conforming")
        warp_pcm(raw, warped, s["ch"], s["rate"], old_t, new_t,
                 gaps, log)
        enc = workdir / ("t%d.opus.mka" % s["a_index"])
        rebuild_track(ffmpeg, warped, s["ch"], s["rate"], s["bit_rate"],
                      enc, log)
        built.append({"path": enc, "lang": s["lang"],
                      "title": s["title"], "a_index": s["a_index"]})
        for f in (raw, warped):
            try:
                f.unlink()
            except OSError:
                pass
    if not apply:
        return {"ok": True, "report": report, "applied": False}

    if not built:
        log("")
        log("every track is already on the master's timeline; nothing rewritten")
        return {"ok": True, "report": report, "applied": False,
                "skipped": True}
    dest = out_path.with_suffix(".conformed.mkv")
    log("")
    log("remuxing")
    ok, detail = remux(mkvmerge, out_path, built, dest, log)
    if not ok:
        try:
            dest.unlink(missing_ok=True)
        except OSError:
            pass
        return {"ok": False, "why": "remux failed: %s" % detail}
    bak = out_path.with_suffix(".prewarp.bak")
    try:
        bak.unlink(missing_ok=True)
        out_path.rename(bak)
        shutil.move(str(dest), str(out_path))
    except OSError as e:
        try:
            if not out_path.exists():
                bak.rename(out_path)
        except OSError:
            pass
        return {"ok": False, "why": "could not swap the file in: %s" % e}
    for b in built:
        try:
            Path(b["path"]).unlink()
        except OSError:
            pass
    return {"ok": True, "report": report, "applied": True,
            "backup": str(bak)}


# Work folder for a hand run: the config's sr_tmp_dir if it names a folder,
# otherwise system temp.
def default_workdir():
    cfg = Path(__file__).resolve().parent / "av1_pipeline_config.txt"
    try:
        for raw in cfg.read_text(encoding="utf-8").splitlines():
            line = raw.split("#", 1)[0].strip()
            if "=" in line:
                k, v = line.split("=", 1)
                if k.strip().lower() == "sr_tmp_dir" and v.strip():
                    return Path(v.strip()) / "av1_warp"
    except OSError:
        pass
    import tempfile
    return Path(tempfile.gettempdir()) / "av1_warp"


# Measures by default. Only writes the fixed file with --apply.
def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Conform a rendered file's audio to its master's "
                    "timeline, one adjustment a minute")
    ap.add_argument("output")
    ap.add_argument("source")
    ap.add_argument("--step", type=float, default=DEFAULT_STEP)
    ap.add_argument("--src-astream", default="a:0")
    ap.add_argument("--langs", default="eng,en")
    ap.add_argument("--workdir", default="",
                    help="working folder; default: the pipeline config's "
                         "sr_tmp_dir\\av1_warp, else the system temp folder")
    ap.add_argument("--apply", action="store_true",
                    help="write the conformed file; default is measure only")
    a = ap.parse_args(argv)
    ff, fp = shutil.which("ffmpeg"), shutil.which("ffprobe")
    mm = (shutil.which("mkvmerge")
          or r"C:\Program Files\MKVToolNix\mkvmerge.exe")
    if not ff or not fp:
        print("ffmpeg/ffprobe not found on PATH")
        return 2
    work = (Path(a.workdir) / "warp") if a.workdir else default_workdir()
    res = conform(ff, fp, mm, a.output, a.source,
                  work, a.step, a.src_astream,
                  tuple(x.strip().lower()
                        for x in a.langs.split(",") if x.strip()),
                  a.apply, print)
    print()
    if not res.get("ok"):
        print("FAILED: %s" % res.get("why"))
        return 1
    if res.get("skipped"):
        print("nothing to do: %s"
              % res.get("why", "already on the master's timeline"))
    elif not res.get("applied"):
        print("measure only. add --apply to write the conformed file.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
