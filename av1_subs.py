#!/usr/bin/env python3
# av1_subs.py
# Subtitles for the pipeline. Each step only runs if the one before came up
# empty.
# English: a subtitle track already in the source, otherwise whisper on a
# heavily dialogue-boosted mix of the English audio.
# Japanese: a track already in the source, then whisper on the Japanese audio
# if there is one (real speech beats a translation), then a translation of the
# English subs.
# Nothing in here is allowed to fail an encode. Problems return None and log
# why.

import json
import logging
import os
import re
import subprocess
import urllib.parse
from pathlib import Path

# Stops a console window flashing up for every whisper pass and extract.
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
import urllib.request

# Has to match the pipeline's VERSION, selftest checks it.
VERSION = "0.320"

NET_TIMEOUT = 60
# whisper.cpp ggml models, first one found wins.
MODEL_NAMES = ("ggml-large-v3-turbo.bin", "ggml-medium.bin",
               "ggml-small.bin", "ggml-base.bin", "ggml-tiny.bin")
# Dialogue lift for the transcription mix. Way heavier than the listening
# mix since whisper only cares about clarity.
ENHANCE_CENTRE = 2.0
ENHANCE_DIALOGUE = 2.5


# SRT handling. Whisper gives its last cue about 30 s, which would stretch the
# whole MKV, so clamp_srt cuts anything past the end of the picture.
def parse_srt(text):
    out = []
    for block in re.split(r"\r?\n\r?\n", text.strip()):
        lines = [x for x in block.splitlines() if x.strip() != ""]
        if len(lines) < 2:
            continue
        idx = lines[0].strip()
        timing = lines[1].strip()
        if "-->" not in timing:
            if "-->" in idx:
                timing, body = idx, lines[1:]
                out.append((str(len(out) + 1), timing, body))
            continue
        out.append((idx, timing, lines[2:]))
    return out


def write_srt(cues, path):
    parts = []
    for n, (_, timing, body) in enumerate(cues, start=1):
        parts.append("%d\n%s\n%s\n" % (n, timing, "\n".join(body)))
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


SRT_TIME = re.compile(
    r"(\d+):(\d\d):(\d\d)[,.](\d{1,3})\s*-->\s*"
    r"(\d+):(\d\d):(\d\d)[,.](\d{1,3})")


def _t2s(h, m, s, ms):
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000.0


def _s2t(v):
    if v < 0:
        v = 0.0
    ms = int(round(v * 1000))
    return "%02d:%02d:%02d,%03d" % (ms // 3600000, (ms // 60000) % 60,
                                    (ms // 1000) % 60, ms % 1000)


def clamp_srt(path, duration, log=None):
    if not duration or duration <= 0:
        return 0
    try:
        cues = parse_srt(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return 0
    kept = []
    dropped = trimmed = 0
    for idx, timing, body in cues:
        m = SRT_TIME.search(timing)
        if not m:
            kept.append((idx, timing, body))
            continue
        g = m.groups()
        start = _t2s(*g[0:4])
        end = _t2s(*g[4:8])
        if start >= duration:
            dropped += 1
            continue
        if end > duration:
            end = duration
            timing = "%s --> %s" % (_s2t(start), _s2t(end))
            trimmed += 1
        kept.append((idx, timing, body))
    if dropped or trimmed:
        write_srt(kept, path)
        if log:
            log.info("      subtitles clamped to %.1f s: %d cue(s) past "
                     "the end dropped, %d trimmed back"
                     % (duration, dropped, trimmed))
    return dropped + trimmed


# Shifts cues when the audio the transcript came from starts after the
# picture.
def shift_srt(path, seconds, log=None):
    if not seconds or abs(seconds) < 0.001:
        return 0
    try:
        cues = parse_srt(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return 0
    out = []
    n = 0
    for idx, timing, body in cues:
        m = SRT_TIME.search(timing)
        if m:
            g = m.groups()
            timing = "%s --> %s" % (_s2t(_t2s(*g[0:4]) + seconds),
                                    _s2t(_t2s(*g[4:8]) + seconds))
            n += 1
        out.append((idx, timing, body))
    write_srt(out, path)
    if log:
        log.info("      transcript moved %+.3f s onto the film's clock (the "
                 "audio track starts there)" % seconds)
    return n


# Whisper fills silence with stock phrases from its training data, which shows
# up as the same line over and over at the end. This strips that run.
def drop_trailing_repeats(path, log=None, run=3):
    try:
        cues = parse_srt(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return 0
    if len(cues) < run + 1:
        return 0
    def body_of(c):
        return " ".join(c[2]).strip().lower()
    last = body_of(cues[-1])
    if not last:
        return 0
    n = 0
    while n < len(cues) and body_of(cues[-1 - n]) == last:
        n += 1
    if n < run:
        return 0
    write_srt(cues[:len(cues) - n], path)
    if log:
        log.info("      dropped %d repeated trailing cue(s): %r"
                 % (n, last[:40]))
    return n


# A transcript with next to nothing in it counts as a failed run even if
# whisper exited clean. The language check passes lower floors (0.310), it
# only needs enough text to read.
def srt_is_useful(path, min_cues=20, min_chars=200):
    try:
        cues = parse_srt(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return False
    if len(cues) < min_cues:
        return False
    chars = sum(len(" ".join(b)) for _, _, b in cues)
    return chars > min_chars


# Audio prep. The transcription mix filter and the 16 kHz mono WAV extract.
# A failed extract raises so the file fails instead of shipping with no subs
# (0.264).
def enhance_filter(layout, centre=ENHANCE_CENTRE, enhance=ENHANCE_DIALOGUE,
                   pan_expr=None):
    chain = []
    if pan_expr:
        chain.append(pan_expr)
    chain.append("alimiter=limit=0.97")
    if enhance > 0:
        chain.append("dialoguenhance=original=1:enhance=%.2f"
                     % min(3.0, enhance))
        chain.append("aformat=channel_layouts=stereo")
    chain.append("highpass=f=80")
    chain.append("lowpass=f=8000")
    chain.append("loudnorm=I=-16:TP=-1.5:LRA=11")
    chain.append("aformat=channel_layouts=stereo")
    return ",".join(chain)


class SubtitleError(RuntimeError):
    pass


def make_asr_wav(ffmpeg, src, stream_idx, filt, out_wav, log=None):
    cmd = [ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error",
           "-i", str(src), "-map", "0:%d" % stream_idx]
    if filt:
        cmd += ["-af", filt + ",aresample=16000,aformat=channel_layouts=mono"]
    else:
        cmd += ["-af", "aresample=16000,aformat=channel_layouts=mono"]
    cmd += ["-c:a", "pcm_s16le", "-f", "wav", str(out_wav)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=7200,
                           creationflags=NOWIN)
        if r.returncode != 0:
            if log:
                log.warning("    asr audio extract failed: %s"
                            % (r.stderr or "")[-300:])
            raise SubtitleError(
                "could not extract audio stream #%s for transcription: %s"
                % (stream_idx, (r.stderr or "").strip()[-300:]))
        return out_wav
    except SubtitleError:
        raise
    except Exception as e:
        if log:
            log.warning("    asr audio extract failed: %s" % e)
        raise SubtitleError(
            "could not extract audio stream #%s for transcription: %s: %s"
            % (stream_idx, type(e).__name__, e))


# Whisper.
def find_model(model_dir, preferred=""):
    if not model_dir:
        return None
    from pathlib import Path
    d = Path(model_dir)
    if not d.is_dir():
        return None
    if preferred:
        q = d / preferred
        if q.exists():
            return q
    for name in MODEL_NAMES:
        q = d / name
        if q.exists():
            return q
    any_bin = sorted(d.glob("ggml-*.bin"))
    return any_bin[0] if any_bin else None


_WOPTS = {}


# Asks ffmpeg once which options its whisper filter takes. One unknown option
# kills the whole filter chain.
def whisper_options(ffmpeg, log=None):
    if _WOPTS:
        return _WOPTS["set"]
    try:
        r = subprocess.run([ffmpeg, "-hide_banner", "-h", "filter=whisper"],
                           capture_output=True, text=True, timeout=60,
                           creationflags=NOWIN)
        blob = (r.stdout or "") + (r.stderr or "")
    except Exception:
        blob = ""
    names = set(re.findall(r"^\s{2,}([a-z0-9_]+)\s+<", blob, re.M))
    _WOPTS["set"] = names
    if log:
        log.debug("whisper filter options: %s" % (sorted(names) or "none found"))
    return names


# Filter path escaping. An unquoted Windows path needs two backslashes before
# the drive colon since ffmpeg parses it twice. Inside single quotes it only
# needs one.
def esc_filter_path(pth):
    s = str(pth).replace("\\", "/")
    return s.replace("'", "\\'").replace(":", "\\\\:")


def quote_filter_path(pth):
    s = str(pth).replace("\\", "/")
    return "'" + s.replace("'", "'\\''").replace(":", "\\:") + "'"


# Silero voice detection. With it whisper skips silence instead of inventing
# dialogue for it.
def find_vad_model(model_dir):
    from pathlib import Path
    try:
        d = Path(model_dir)
        if not d.is_dir():
            return None
        for p in sorted(d.glob("ggml-silero*.bin")):
            if p.is_file() and p.stat().st_size > 100000:
                return p
    except Exception:
        pass
    return None


# Runs ffmpeg's whisper filter and tries a few ways of passing the paths. This
# one broke a few times. The output is a bare file name found through cwd to
# get around the drive colon (0.257), the srt always ends up at out_srt and
# nothing is left lying around (0.291), and a run that never worked raises
# SubtitleError instead of shipping with no subs (0.264). None just means
# whisper ran and heard no speech.
def whisper_srt(ffmpeg, wav, model, lang, out_srt, use_gpu=True,
                queue=0, log=None, timeout=21600, vad_model=None,
                min_cues=20, min_chars=200):
    from pathlib import Path
    model = Path(model).resolve()
    wav = Path(wav).resolve()
    out_srt = Path(out_srt).resolve()
    known = whisper_options(ffmpeg, log)

    vad = Path(vad_model).resolve() if vad_model else None
    if vad and not vad.is_file():
        vad = None
    if vad and known and "vad_model" not in known:
        if log:
            log.info("      this ffmpeg has no vad_model option, "
                     "transcribing without voice detection")
        vad = None
    q = queue

    def build(model_ref, dest_ref, vad_ref=None):
        parts = ["whisper=model=" + model_ref]
        if lang and lang != "auto" and (not known or "language" in known):
            parts.append("language=" + lang)
        if vad_ref:
            parts.append("vad_model=" + vad_ref)
        if q and (not known or "queue" in known):
            parts.append("queue=%d" % int(q))
        if not use_gpu and (not known or "use_gpu" in known):
            parts.append("use_gpu=false")
        parts.append("destination=" + dest_ref)
        parts.append("format=srt")
        return ":".join(parts)

    attempts = []
    if model.parent.is_dir() and os.access(str(model.parent), os.W_OK):
        vref = vad.name if (vad and vad.parent == model.parent) else (
            esc_filter_path(vad) if vad else None)
        attempts.append(("bare names, cwd at the model folder",
                         build(model.name, out_srt.name, vref),
                         str(model.parent), model.parent / out_srt.name))
    vabs = esc_filter_path(vad) if vad else None
    attempts.append(("escaped absolute model path",
                     build(esc_filter_path(model),
                           esc_filter_path(out_srt), vabs),
                     str(out_srt.parent), out_srt))
    attempts.append(("quoted absolute model path",
                     build(quote_filter_path(model),
                           out_srt.name, vabs),
                     str(out_srt.parent), out_srt))
    if vad:
        attempts.append(("bare names, no voice detection",
                         build(model.name, out_srt.name),
                         str(model.parent), model.parent / out_srt.name))

    last = ""
    ran_clean = False
    for name, af, workdir, produced in attempts:
        if log:
            log.info("      whisper attempt: %s" % name)
            log.debug("      -af %s   (cwd %s)" % (af, workdir))
        cmd = [ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "info",
               "-i", str(wav), "-af", af, "-f", "null", "-"]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True,
                               timeout=timeout, cwd=workdir,
                               creationflags=NOWIN)
        except Exception as e:
            last = str(e)
            if log:
                log.warning("      failed to launch: %s" % e)
            continue
        if r.returncode != 0:
            err = (r.stderr or "").strip()
            last = err
            if log:
                log.warning("      rc=%s" % r.returncode)
                for line in err.splitlines()[:12]:
                    log.warning("      ffmpeg: %s" % line[:200])
            if produced != out_srt:
                try:
                    produced.unlink(missing_ok=True)
                except OSError:
                    pass
            continue
        broke = whisper_failed_inside(r.stderr)
        if not broke and whisper_fail_count(r.stderr) == 1 and log:
            log.warning("      whisper failed once inside the filter and "
                        "the retained audio was transcribed on the next "
                        "call; the transcript is complete")
        if broke:
            last = broke
            try:
                produced.unlink(missing_ok=True)
            except OSError:
                pass
            if log:
                log.warning("      exit 0, but whisper failed inside the "
                            "filter: %s" % broke[:200])
            continue
        ran_clean = True
        if produced != out_srt and produced.exists():
            try:
                produced.replace(out_srt)
            except Exception:
                import shutil as _sh
                try:
                    _sh.copy2(str(produced), str(out_srt))
                finally:
                    produced.unlink(missing_ok=True)
        if out_srt.exists() and srt_is_useful(out_srt, min_cues, min_chars):
            if log:
                log.info("      whisper succeeded via %s" % name)
            return out_srt
        if log:
            log.info("      ran cleanly and produced nothing usable")
        last = "no usable subtitles produced"
    if ran_clean:
        if log:
            log.info("    whisper found no usable speech in this audio")
        return None
    if log:
        log.warning("    whisper could not transcribe: %s" % last[:200])
    raise SubtitleError(
        "whisper failed on every attempt (%d tried): %s"
        % (len(attempts), whisper_error_line(last)))


# ffmpeg exits 0 even when whisper_full fails inside it (af_whisper.c, read
# 2026-10-21). One failure gets retried on the next call and loses nothing.
# Two in a row overruns the buffer and the run can't be trusted. A failure on
# the last flush is never retried and shows up as "Remaining audio buffer N
# samples" at the end, which is speech that never got transcribed. "failed to
# detect VAD" is harmless, the audio just waits for the next pass.
WHISPER_FAILED_LINE = "failed to process audio with whisper.cpp"
_WHISPER_LEFTOVER = re.compile(r"remaining audio buffer\s+(\d+)\s+samples",
                               re.I)


def whisper_fail_count(err):
    return sum(1 for x in (err or "").splitlines()
               if WHISPER_FAILED_LINE in x.lower())


def whisper_failed_inside(err):
    lines = (err or "").splitlines()
    for x in lines:
        m = _WHISPER_LEFTOVER.search(x)
        if m and int(m.group(1)) > 0:
            return x.strip()[:300]
    n = whisper_fail_count(err)
    if n >= 2:
        last = [x for x in lines if WHISPER_FAILED_LINE in x.lower()][-1]
        return "%s (%d times)" % (last.strip()[:250], n)
    return ""


def whisper_error_line(err):
    lines = [x.strip() for x in (err or "").splitlines() if x.strip()]
    for want in ("error", "no option", "failed", "invalid", "cannot",
                 "unable", "not found"):
        for x in lines:
            if want in x.lower():
                return x[:300]
    return (lines[-1] if lines else "no error text")[:300]


# Translation.
def _post(url, data, headers, timeout=NET_TIMEOUT):
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


# Script detection. A language tag is only a claim. Two films in the
# 2026-08-13 batch had a track tagged eng that was actually Japanese, it got
# kept as the English track and the real one was never made. This counts
# writing systems, so it can tell Japanese from English for sure but not
# English from French. Latin gets counted on its own (0.246).
_SCRIPTS = (
    ("kana", ((0x3040, 0x309F), (0x30A0, 0x30FF), (0x31F0, 0x31FF))),
    ("han", ((0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0xF900, 0xFAFF))),
    ("hangul", ((0xAC00, 0xD7AF), (0x1100, 0x11FF), (0x3130, 0x318F))),
    ("cyrillic", ((0x0400, 0x04FF), (0x0500, 0x052F))),
    ("arabic", ((0x0600, 0x06FF), (0x0750, 0x077F))),
    ("hebrew", ((0x0590, 0x05FF),)),
    ("thai", ((0x0E00, 0x0E7F),)),
    ("greek", ((0x0370, 0x03FF),)),
    ("devanagari", ((0x0900, 0x097F),)),
)


def script_profile(text):
    counts = dict((name, 0) for name, _ in _SCRIPTS)
    counts["latin"] = 0
    for ch in text or "":
        o = ord(ch)
        if o < 0x80:
            if ch.isalpha():
                counts["latin"] += 1
            continue
        hit = None
        for name, ranges in _SCRIPTS:
            for lo, hi in ranges:
                if lo <= o <= hi:
                    hit = name
                    break
            if hit:
                break
        if hit:
            counts[hit] += 1
        elif ch.isalpha() and o < 0x250:
            counts["latin"] += 1
    return counts


def sniff_language(text, min_chars=40):
    c = script_profile(text)
    total = sum(c.values())
    if total < min_chars:
        return "unknown"
    frac = dict((k, v / float(total)) for k, v in c.items())
    if frac["kana"] > 0.04:
        return "jpn"
    if frac["han"] > 0.20:
        return "jpn" if c["kana"] else "chi"
    if frac["hangul"] > 0.20:
        return "kor"
    if frac["cyrillic"] > 0.30:
        return "rus"
    if frac["arabic"] > 0.30:
        return "ara"
    if frac["hebrew"] > 0.30:
        return "heb"
    if frac["thai"] > 0.30:
        return "tha"
    if frac["greek"] > 0.30:
        return "ell"
    if frac["devanagari"] > 0.30:
        return "hin"
    if frac["latin"] > 0.60:
        return "latin"
    return "unknown"


# Same thing run over an SRT, cue numbers and timestamps stripped first.
def srt_language(path, max_bytes=400000):
    try:
        raw = Path(path).read_text(encoding="utf-8", errors="replace")
    except (OSError, UnicodeError, ValueError):
        return "unknown"
    if len(raw) > max_bytes:
        raw = raw[:max_bytes]
    body = []
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.isdigit() or "-->" in s:
            continue
        body.append(s)
    return sniff_language(" ".join(body))


# argos translators by direction. False means that direction isn't there this
# run.
_ARGOS = {}


# Looks up the package for one direction. Checking both languages are
# installed wasn't enough, argos lists a language if any package mentions it.
def _argos_pair(at, src_code, tgt):
    langs = at.get_installed_languages()
    src = next((x for x in langs if x.code == src_code), None)
    dst = next((x for x in langs if x.code == tgt), None)
    if not src or not dst:
        return None
    try:
        return src.get_translation(dst) or None
    except Exception:
        return None


# Offline translation with argos, no network or key. Installs the language
# pack if it's missing.
def _translate_argos(lines, target, log=None, source="en"):
    try:
        import argostranslate.package as ap
        import argostranslate.translate as at
    except ImportError:
        if log:
            log.warning("    argos-translate is not installed; no local "
                        "translation available")
        return []
    for _n in ("argostranslate", "stanza", "sentencepiece"):
        _lg = logging.getLogger(_n)
        _lg.setLevel(logging.WARNING)
        _lg.propagate = False
    tgt = (target or "").lower()[:2]
    src_code = (source or "en").lower()[:2]
    key = src_code + "->" + tgt
    if key not in _ARGOS:
        tr = None
        try:
            tr = _argos_pair(at, src_code, tgt)
            if tr is None:
                ap.update_package_index()
                avail = ap.get_available_packages()
                hit = next((p for p in avail
                            if p.from_code == src_code
                            and p.to_code == tgt), None)
                if hit is None:
                    if log:
                        log.warning("    argos publishes no %s->%s model, so "
                                    "this direction cannot be translated"
                                    % (src_code, tgt))
                    _ARGOS[key] = False
                    return []
                if log:
                    log.info("    downloading the argos %s->%s model once "
                             "(it was not installed)" % (src_code, tgt))
                ap.install_from_path(hit.download())
                tr = _argos_pair(at, src_code, tgt)
                if tr is None and log:
                    log.warning("    the argos %s->%s model installed but "
                                "still does not resolve" % (src_code, tgt))
        except Exception as e:
            if log:
                log.warning("    argos setup failed for %s->%s: %s: %s"
                            % (src_code, tgt, type(e).__name__, e))
            tr = False
        _ARGOS[key] = tr or False
        if _ARGOS[key] and log:
            log.info("    argos %s->%s ready" % (src_code, tgt))
    tr = _ARGOS[key]
    if not tr:
        if log and not _ARGOS.get(key + "!said"):
            _ARGOS[key + "!said"] = True
            log.warning("    no usable argos %s->%s translator; nothing "
                        "will be translated in this direction"
                        % (src_code, tgt))
        return []
    out = []
    for ln in lines:
        try:
            out.append(tr.translate(ln))
        except Exception:
            out.append(ln)
    return out


# One output line per input line so the cue times never move. Providers are
# argos, DeepL or an OpenAI style endpoint.
def translate_lines(lines, target, provider, key, endpoint="", model="",
                    log=None, source="en"):
    if not lines:
        return []
    if provider == "argos":
        return _translate_argos(lines, target, log, source)
    if provider == "deepl":
        host = ("https://api-free.deepl.com" if key.endswith(":fx")
                else "https://api.deepl.com")
        body = [("target_lang", target.upper())]
        body += [("text", x) for x in lines]
        data = urllib.parse.urlencode(body).encode("utf-8")
        try:
            d = _post(host + "/v2/translate", data,
                      {"Authorization": "DeepL-Auth-Key " + key,
                       "Content-Type": "application/x-www-form-urlencoded"})
            return [t.get("text", "") for t in d.get("translations", [])]
        except Exception as e:
            if log:
                log.warning("    deepl failed: %s" % e)
            return []
    numbered = "\n".join("%d\t%s" % (i + 1, x) for i, x in enumerate(lines))
    prompt = ("Translate each numbered line into %s. This is film "
              "subtitle dialogue: keep it natural and idiomatic rather "
              "than literal. Reply with exactly the same number of "
              "lines, each as <number><tab><translation>, and nothing "
              "else.\n\n%s" % (target, numbered))
    payload = json.dumps({
        "model": model or "gpt-4o-mini",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2}).encode("utf-8")
    try:
        d = _post((endpoint or "https://api.openai.com/v1")
                  + "/chat/completions", payload,
                  {"Authorization": "Bearer " + key,
                   "Content-Type": "application/json"})
        txt = d["choices"][0]["message"]["content"]
    except Exception as e:
        if log:
            log.warning("    translation endpoint failed: %s" % e)
        return []
    out = {}
    for line in txt.splitlines():
        m = re.match(r"\s*(\d+)[\t\.\)]\s*(.*)", line)
        if m:
            out[int(m.group(1))] = m.group(2).strip()
    return [out.get(i + 1, lines[i]) for i in range(len(lines))]


# Translates the whole file in batches with the original timings. A failed
# batch keeps its source text, too many failures raises.
def translate_srt(in_srt, out_srt, target, provider, key, endpoint="",
                  model="", batch=80, log=None, source="en"):
    try:
        cues = parse_srt(in_srt.read_text(encoding="utf-8", errors="replace"))
    except Exception as e:
        if log:
            log.warning("    could not read source subtitles: %s" % e)
        raise SubtitleError("could not read the subtitles to translate "
                            "(%s): %s: %s"
                            % (in_srt, type(e).__name__, e))
    if not cues:
        return None
    # Position codes such as {\an8} are not speech; the translator turned
    # them into stray characters (0.319)
    flat = [re.sub(r"\{\\[^}]*\}", "", " ".join(b).replace("\n", " "))
            for _, _, b in cues]
    done = []
    ok_lines = 0
    bad_batches = 0
    for i in range(0, len(flat), batch):
        chunk = flat[i:i + batch]
        got = translate_lines(chunk, target, provider, key, endpoint,
                              model, log, source)
        if len(got) != len(chunk):
            bad_batches += 1
            if log:
                log.warning("    translation returned %d lines for %d; "
                            "keeping the original for this batch"
                            % (len(got), len(chunk)))
            got = chunk
        else:
            ok_lines += len(chunk)
        done.extend(got)
        if log:
            log.debug("translated %d/%d cues" % (min(i + batch, len(flat)),
                                                 len(flat)))

    if ok_lines == 0:
        if log:
            log.error("    NOTHING was translated - every batch failed. "
                      "Refusing to write a file that would be tagged %s "
                      "and contain the untranslated original."
                      % (target or "?"))
        raise SubtitleError(
            "translation to %s failed completely: none of %d cue(s) came "
            "back translated (provider %s)"
            % (target or "?", len(flat), provider))
    if bad_batches:
        frac = 100.0 * ok_lines / max(1, len(flat))
        if log:
            log.warning("    only %.0f%% of the cues translated; %d batch(es) "
                        "kept their original text" % (frac, bad_batches))
        if frac < 50.0:
            if log:
                log.error("    less than half translated; refusing to write "
                          "it rather than pass it off as %s"
                          % (target or "?"))
            raise SubtitleError(
                "translation to %s mostly failed: only %.0f%% of the cues "
                "translated (provider %s)" % (target or "?", frac, provider))

    new = [(c[0], c[1], [done[n]]) for n, c in enumerate(cues)]
    written = write_srt(new, out_srt)
    if not written:
        raise SubtitleError("the translated subtitles could not be "
                            "written to %s" % out_srt)

    want = (target or "").lower()[:2]
    got_lang = srt_language(written)
    if want == "en" and got_lang not in ("latin", "unknown"):
        if log:
            log.error("    the translated file reads as '%s', not English. "
                      "Discarding it: a track tagged English has to BE "
                      "English." % got_lang)
        try:
            Path(written).unlink()
        except OSError:
            pass
        raise SubtitleError(
            "the translation to English came back as '%s' script; it was "
            "discarded" % got_lang)
    if want == "ja" and got_lang == "latin":
        if log:
            log.error("    the Japanese translation came back in Latin "
                      "script; discarding it.")
        try:
            Path(written).unlink()
        except OSError:
            pass
        raise SubtitleError("the translation to Japanese came back in "
                            "Latin script; it was discarded")
    return written
