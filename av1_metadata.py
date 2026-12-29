#!/usr/bin/env python3
# av1_metadata.py
# Works out what film or episode a file is, names it and tags it. None of
# this is needed for an encode to work, so every function just gives up.
# A failed lookup can't cost a file that took hours to encode.
# Cheapest first: the file name and folders, tags already in the file, then
# TMDB checked against runtime and year, then rename and write tags.

import json
import os
import re
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path

# Every subprocess here needs this. The frame check alone runs dozens of
# ffmpeg calls a file and each one flashed a console window.
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# Has to match the pipeline's VERSION, selftest checks it. It's written into
# every .info sidecar and the TMDB User-Agent.
VERSION = "0.320"

TMDB_BASE = "https://api.themoviedb.org/3"
TMDB_IMG = "https://image.tmdb.org/t/p/"
NET_TIMEOUT = 20

# Frame check thresholds. This one got burned. The old rule was "12 bits or
# less confirms" and it confirmed Shang-Chi as Loki at 7. The check makes
# around 94,000 comparisons a film and reports the smallest, and on film
# frames that minimum is small no matter what. Across 154 films it ran 0 to 19
# with no gap, so 12 confirmed 102 of them and told us nothing.
# Since 0.266: flat or dark hashes aren't evidence, one pair only confirms at
# VERIFY_TIGHT, otherwise it takes two different reference images matched at
# VERIFY_CORROBORATE from frames at least 30 s apart. Anything else is
# unverified, which means no evidence, not wrong. The check only adds
# confidence, it can never outvote the runtime.
VERIFY_THRESHOLD = 12
VERIFY_TIGHT = 4
VERIFY_CORROBORATE = 6
VERIFY_APART_SEC = 30.0
VERIFY_MIN_BITS = 10
# Dense sampling, one frame every 2 s in a single decode pass. It used to be
# 24 seeks, 0.018 pct of the film, and TMDB images carry no timecode to aim
# at (checked against the API 2026-08-17).
VERIFY_EVERY_SEC = 2.0
VERIFY_MAX_FRAMES = 4000
VERIFY_SAMPLES = 24
VERIFY_HWACCEL = True
# First ten minutes only (0.309). The file name decides the film, so the
# check doesn't earn a pass over the whole thing.
VERIFY_FIRST_SEC = 600.0
VERIFY_FIRST_EVERY_SEC = 1.0
VERIFY_MAX_IMAGES = 12
# Second hash on the centre 76 pct, since backdrops are often the same frame
# cropped or letterboxed differently.
VERIFY_CENTRE = 0.76

# Characters stripped from names. Windows bans the first lot, the rest just
# make shell and path handling painful.
BANNED_CHARS = '<>:"/\\|?*'
# Franchise tags matched against the original file name, before any rename.
FRANCHISE_TAGS = {
    "007": "007", "james_bond": "007", "jamesbond": "007", "bond": "007",
    "mcu": "MCU", "marvel": "MCU",
    "starwars": "Star_Wars", "star_wars": "Star_Wars",
    "startrek": "Star_Trek", "star_trek": "Star_Trek",
    "stargate": "Stargate", "star_gate": "Stargate",
    "dcu": "DCU", "pixar": "Pixar", "ghibli": "Ghibli",
    "lotr": "LOTR", "middleearth": "LOTR",
}

# Runtime bands. PAL speedup is exactly 25/24, not a mismatch.
PAL_RATIO = 25.0 / 24.0
RUNTIME_TOL = 0.06
PAL_TOL = 0.015


# Text helpers.
def safe_name(s, underscores=True):
    if not s:
        return ""
    out = "".join((" " if c in BANNED_CHARS else c) for c in str(s))
    out = out.replace("&", "and")
    out = "".join(c for c in out if c.isprintable())
    out = re.sub(r"\s*[-\u2013\u2014]+\s*", " ", out)
    out = out.replace(",", "")
    out = re.sub(r"\s+", " ", out).strip(" .")
    if underscores:
        out = out.replace(" ", "_")
        out = re.sub(r"_+", "_", out).strip("_")
    return out


def find_franchise(original_name):
    low = re.sub(r"[^a-z0-9]+", "_", (original_name or "").lower())
    for token, label in FRANCHISE_TAGS.items():
        if re.search(r"(^|_)" + re.escape(token) + r"($|_)", low):
            return label
    return ""


# Story universes. The library has a universe in front of the name
# (Marvel_26_Shang_Chi..., 007_25_...). That prefix has to come off before
# guessit sees it, otherwise Marvel_26_ reads as a series called Marvel
# episode 26. That's how Shang-Chi became "Loki-(2021)-S2021E26" and ten of
# 182 films in the 09/10 batch got misnamed. The prefix also leads the
# finished name, numbers come from av1_universe_order.json keyed by TMDB id.
UNIVERSE_TABLE_FILE = "av1_universe_order.json"
_SEP = r"[ _.\-]"
UNIVERSE_PREFIXES = (
    (r"marvel", "Marvel", ""),
    (r"dc", "DC", ""),
    (r"disney", "Disney", ""),
    (r"007", "007", ""),
    (r"star" + _SEP + r"?wars", "StarWars", "Star Wars"),
    (r"star" + _SEP + r"?trek", "StarTrek", "Star Trek"),
    (r"harry" + _SEP + r"?potter", "HarryPotter", "Harry Potter"),
    (r"mad" + _SEP + r"?max", "MadMax", "Mad Max"),
    (r"lotr", "LOTR", "The Lord of the Rings"),
    (r"lord" + _SEP + "of" + _SEP + "the" + _SEP + "rings", "LOTR",
     "The Lord of the Rings"),
)


def split_universe_prefix(name):
    return split_universe_prefix_ex(name)[:3]


def split_universe_prefix_ex(name):
    for pat, label, words in UNIVERSE_PREFIXES:
        m = re.match(r"^(?:%s)(?:%s*(x?\d{1,2})(?:%s+|(?=(?-i:[A-Z][a-z])))"
                     r"|%s+)(\S.*)$" % (pat, _SEP, _SEP, _SEP),
                     name or "", re.I)
        if m:
            return label, words, m.group(2), (m.group(1) or "").lower()
    return "", "", name or "", ""


def format_universe_number(num):
    if num is None or num == "":
        return ""
    if isinstance(num, int):
        return "%02d" % num
    m = re.match(r"^(x?)(\d{1,3})$", str(num).strip().lower())
    if not m:
        return ""
    return "%s%02d" % (m.group(1), int(m.group(2)))


# Whose numbers. The first rename numbered every universe by release date and
# wiped out my own numbering (Marvel_01 turned into Blade, the X-Men x01..x09
# run vanished). "source" keeps the number on the file, and a film with no
# number gets the universe only and goes on the review list. "release" is
# release order, for the universes I never numbered (DC, Disney, HarryPotter,
# LOTR, MadMax). universe_numbering = release in the config forces it for all
# of them (0.269).
UNIVERSE_NUMBERING = "mine"
UNIVERSE_SOURCE_NUMBERED = ("Marvel", "007", "StarTrek", "StarWars")


def numbering_mode(label):
    if UNIVERSE_NUMBERING == "release":
        return "release"
    load_universe_table()
    modes = (_UNIVERSE.get("doc") or {}).get("numbering")
    if isinstance(modes, dict) and label in modes:
        return "source" if modes[label] == "source" else "release"
    return "source" if label in UNIVERSE_SOURCE_NUMBERED else "release"


_UNIVERSE = {"path": None, "mtime": None, "by_id": {}, "table": {}}


def universe_table_path():
    return _UNIVERSE["path"] or (Path(__file__).resolve().parent
                                 / UNIVERSE_TABLE_FILE)


def load_universe_table(path=None, force=False):
    if path is not None:
        _UNIVERSE["path"] = Path(path)
    tp = universe_table_path()
    try:
        mt = tp.stat().st_mtime
    except OSError:
        _UNIVERSE.update(mtime=None, by_id={}, table={})
        return {}
    if not force and _UNIVERSE["mtime"] == mt:
        return _UNIVERSE["by_id"]
    try:
        doc = json.loads(tp.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        _UNIVERSE.update(mtime=None, by_id={}, table={})
        return {}
    by_id = {}
    table = doc.get("universes") or {}
    for label, films in table.items():
        for f in films or []:
            try:
                by_id[int(f["tmdb"])] = (label, int(f["n"]))
            except (KeyError, TypeError, ValueError):
                continue
    _UNIVERSE.update(mtime=mt, by_id=by_id, table=table, doc=doc)
    return by_id


def universe_for(meta, parsed, log=None, allow_append=True):
    if not meta or not meta.get("id") or (parsed or {}).get(
            "kind", "movie") != "movie":
        return "", None
    by_id = load_universe_table()
    try:
        tid = int(meta["id"])
    except (TypeError, ValueError):
        return "", None
    parsed = parsed or {}
    hint = parsed.get("universe") or ""
    tab = by_id.get(tid)
    label = tab[0] if tab else hint
    if not label:
        return "", None
    if numbering_mode(label) == "source":
        num = format_universe_number(parsed.get("universe_number"))
        if num and hint == label:
            return label, num
        if log:
            log.warning("    %s is in the %s universe, which is numbered "
                        "from the source file names, and this source "
                        "carries no number; named without one"
                        % (meta.get("title"), label))
        return label, None
    if tab:
        return label, "%02d" % tab[1]
    films = (_UNIVERSE.get("table") or {}).get(hint)
    released = (meta.get("release_date") or "")[:10]
    if films is None or not released or not allow_append:
        if log:
            log.warning("    %s is in the %s universe by its source name "
                        "but is not in %s, so it is named without a "
                        "number" % (meta.get("title"), hint,
                                    UNIVERSE_TABLE_FILE))
        return hint, None
    last = max((f.get("released") or "" for f in films), default="")
    if films and released <= last:
        if log:
            log.warning("    %s (%s) belongs in the middle of the %s "
                        "sequence, which would renumber films already "
                        "named. It is named without a number; add it to "
                        "%s and renumber when you want it placed."
                        % (meta.get("title"), released, hint,
                           UNIVERSE_TABLE_FILE))
        return hint, None
    n = max((int(f.get("n") or 0) for f in films), default=0) + 1
    films.append({"n": n, "tmdb": tid, "released": released,
                  "title": meta.get("title") or ""})
    try:
        doc = _UNIVERSE.get("doc") or {"universes": _UNIVERSE["table"]}
        tp = universe_table_path()
        tmp = tp.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False),
                       encoding="utf-8")
        os.replace(str(tmp), str(tp))
        _UNIVERSE["by_id"][tid] = (hint, n)
        _UNIVERSE["mtime"] = tp.stat().st_mtime
        if log:
            log.info("    %s is new to the %s universe and the latest "
                     "release in it: numbered %02d and added to %s"
                     % (meta.get("title"), hint, n, UNIVERSE_TABLE_FILE))
    except OSError as e:
        if log:
            log.warning("    could not save %s (%s); naming without a "
                        "number" % (UNIVERSE_TABLE_FILE, e))
        films.pop()
        return hint, None
    return hint, "%02d" % n


# Copy numbers some tools tack on ("War inc-1").
def without_trailing_number(title):
    m = re.match(r"^(.*[^\W\d_].*?)[\s\-_.]+\d{1,2}$", str(title or ""))
    return m.group(1).strip() if m else ""


def _edition(g):
    ed = g.get("edition")
    if isinstance(ed, (list, tuple)):
        ed = " ".join(str(x) for x in ed)
    return str(ed or "").lower()


# Third party AV1 names end in an encode date stamp ("AV122-Jun.-2022") and
# guessit took that year as the film's. Mad Max: Fury Road got looked up as a
# 2020 film. The stamp comes off and a year glued to the title gets split out
# (0.304).
_AV1_STAMP = re.compile(
    r"AV1\d{2}-(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)\.?-"
    r"(?:19|20)\d{2}$", re.I)
_GLUED_YEAR = re.compile(
    r"(?<=[A-Za-z])((?:19|20)\d{2})(?=\d{3,4}p|4k|uhd|hdr|web|blu|bd|br|"
    r"hevc|x26[45]|h26[45]|remux|multi|imax|[\s._\-\[\(]|$)", re.I)


def clean_release_name(name):
    name = name or ""
    stem, ext = os.path.splitext(name)
    if ext and not re.match(r"^\.[A-Za-z0-9]{2,4}$", ext):
        stem, ext = name, ""
    new = _AV1_STAMP.sub("", stem).rstrip(" ._-") or stem
    new = _GLUED_YEAR.sub(r" \1 ", new)
    new = re.sub(r"(?i)(?<=[a-z])(?=(?:480|576|720|1080|2160|4320)p)", " ",
                 new)
    new = re.sub(r"(?<=\d{3}[pP])(?=[A-Za-z])", " ", new)
    new = re.sub(r"(?i)(?<![a-z0-9])(4k)(?=[a-z])", r"\1 ", new)
    return (new.strip() + ext) if new != stem else name


# guessit returns a LIST of years for a range such as "Show (1999-2003)"
# (seen on 4.4.0, 2026-12-23), and every TMDB search does int(year), which
# raised on the list. The first year is the one a film's or a series'
# start date means. Anything that is not a year becomes None.
def first_year(value):
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    if isinstance(value, bool):
        return None
    try:
        y = int(value)
    except (TypeError, ValueError):
        return None
    return y if 1870 <= y <= 2200 else None


# The guessit errors already reported, so a broken guessit shows once in
# the log instead of only as worse names (0.313).
_GUESSIT_ERRORS_SEEN = set()


def _report_guessit_error(e):
    key = "%s: %s" % (type(e).__name__, e)
    if key in _GUESSIT_ERRORS_SEEN:
        return
    _GUESSIT_ERRORS_SEEN.add(key)
    try:
        import sys
        if sys.stderr is not None:
            sys.stderr.write("WARNING: guessit failed (%s); names are read "
                             "with the simple parser instead\n" % key)
            sys.stderr.flush()
    except Exception:
        pass


# Reads title, year, season, episode, edition and universe out of a file's path
# with guessit, with a simple fallback when guessit is not installed.
def parse_path(rel_path):
    if rel_path:
        _b = os.path.basename(rel_path)
        _c = clean_release_name(_b)
        if _c != _b:
            rel_path = os.path.join(os.path.dirname(rel_path), _c)
    base = os.path.basename(rel_path or "")
    folder = os.path.dirname(rel_path or "")
    universe, words, rest, universe_number = split_universe_prefix_ex(base)
    try:
        from guessit import guessit
        alt_titles = []
        if universe:
            cleaned = ((words + " ") if words else "") + rest
            if words and norm_title(rest).startswith(norm_title(words)):
                cleaned = rest
            g = dict(guessit(os.path.join(folder, cleaned) if folder
                             else cleaned, {"type": "movie"}))
            other = rest if words else base
            try:
                t2 = dict(guessit(other, {"type": "movie"})).get("title")
                labels = set(norm_title(x) for x in (universe, words) if x)
                labels.update(norm_title(pat_label) for pat_label in
                              ("marvel", "dc", "disney", "007",
                               "james bond", "mcu", "dcu"))
                if t2 and t2 != g.get("title") \
                        and norm_title(t2) not in labels \
                        and len(norm_title(t2)) >= 3:
                    alt_titles.append(str(t2))
            except Exception:
                pass
        else:
            g = dict(guessit(rel_path))
        kind = "episode" if g.get("type") == "episode" else "movie"
        season, episode = g.get("season"), g.get("episode")
        as_movie = None
        weak_tv = (season is None or episode is None
                   or (isinstance(season, int) and season > 60)
                   or (isinstance(episode, int) and episode > 999))
        if kind == "episode" and weak_tv:
            try:
                gm = dict(guessit(base, {"type": "movie"}))
                if gm.get("title"):
                    as_movie = {"title": str(gm.get("title")),
                                "year": first_year(gm.get("year")),
                                "edition": _edition(gm)}
            except Exception:
                as_movie = None
        if kind == "episode" and episode is not None and season is None:
            season = 1
        if isinstance(episode, list):
            episode = episode[0] if episode else None
        if isinstance(season, list):
            season = season[0] if season else None
        bare = without_trailing_number(g.get("title"))
        if kind == "movie" and bare and bare not in alt_titles:
            alt_titles.append(bare)
        main_title = g.get("title") or ""
        fuller = main_title
        if kind == "movie" and main_title:
            alt = g.get("alternative_title")
            if isinstance(alt, (list, tuple)):
                alt = " ".join(str(x) for x in alt)
            alt = re.sub(r"\bAV1(?:[ _]\d{3,4}p)?(?:[ _]SDR)?\b", " ",
                         str(alt or ""), flags=re.I).strip(" -_.")
            if alt:
                fuller = "%s %s" % (fuller, alt)
            part = g.get("part")
            if isinstance(part, int):
                fuller = "%s Part %d" % (fuller, part)
        if fuller != main_title:
            if main_title not in alt_titles:
                alt_titles.insert(0, main_title)
            g["title"] = fuller
        return {"title": g.get("title") or "",
                "year": first_year(g.get("year")),
                "kind": kind,
                "season": season,
                "episode": episode,
                "ep_title": g.get("episode_title") or "",
                "universe": universe,
                "universe_number": universe_number,
                "alt_titles": alt_titles,
                "edition": _edition(g),
                "as_movie": as_movie}
    except Exception as guessit_error:
        # guessit missing or failed: SxxExx and a 19xx or 20xx year are found
        # by regex, and the title is what comes before them. A universe
        # file is always a film.
        _report_guessit_error(guessit_error)
        if universe:
            base = ((words + " ") if words else "") + rest
            rel_path = base
        base = os.path.basename(rel_path)
        stem = os.path.splitext(base)[0]
        m = re.search(r"[sS](\d{1,2})[eE](\d{1,3})", stem)
        y = re.search(r"(19|20)\d{2}", stem)
        title = re.split(r"[sS]\d{1,2}[eE]\d{1,3}|(19|20)\d{2}", stem)[0]
        title = re.sub(r"[._]+", " ", title).strip(" -")
        return {"title": title, "year": int(y.group(0)) if y else None,
                "kind": "episode" if (m and not universe) else "movie",
                "season": int(m.group(1)) if (m and not universe) else None,
                "episode": int(m.group(2)) if (m and not universe) else None,
                "ep_title": "", "universe": universe,
                "universe_number": universe_number, "alt_titles": [],
                "edition": "", "as_movie": None}


# IMDb or TMDB id from the file's tags.
def embedded_ids(info):
    tags = {k.lower(): v for k, v in (info.get("tags") or {}).items()}
    out = {}
    for k, v in tags.items():
        v = str(v)
        m = re.search(r"tt\d{7,9}", v)
        if m and "imdb" not in out:
            out["imdb"] = m.group(0)
        if "tmdb" in k and v.strip().isdigit():
            out["tmdb"] = v.strip()
    return out


# TMDB.
def _get(url):
    try:
        req = urllib.request.Request(url, headers={
            "User-Agent": "av1_pipeline/%s" % VERSION,
            "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=NET_TIMEOUT) as r:
            return json.loads(r.read().decode("utf-8", "replace"))
    except Exception:
        return None


def runtime_agrees(file_secs, tmdb_minutes):
    if not file_secs or not tmdb_minutes:
        return True, "runtime_unknown"
    ratio = file_secs / (tmdb_minutes * 60.0)
    if abs(ratio - 1.0) <= RUNTIME_TOL:
        return True, "runtime_match"
    if abs(ratio - 1.0 / PAL_RATIO) <= PAL_TOL:
        return True, "runtime_pal_speedup"
    if abs(ratio - PAL_RATIO) <= PAL_TOL:
        return True, "runtime_pal_slowdown"
    return False, "runtime_off_by_%d_pct" % int(abs(ratio - 1.0) * 100)


# Runtime is a required witness. Before 0.265 it only nudged the score, the
# top result won no matter what (one film got named on a score of -82.6) and
# TV was never checked at all. Now every candidate's runtime is classed:
# match: within 6 pct or PAL 25/24, needs the year or the title to agree.
# longer: 6 to 40 pct longer, that's an extended cut. Needs title and year.
# Five in the 09/10 batch, all named right.
# unknown: TMDB has no runtime. Needs a near exact title and the exact year.
# off: shorter, or more than 40 pct longer. Rejected. The one case was
# Aladdin 1992 offered for the 2019 one.
# No usable candidate means the file keeps its own name. A wrong name is
# worse than none, Jellyfin goes by it.
EXTENDED_CUT_MAX = 0.40
SEARCH_DEPTH = 10


def norm_title(s):
    import unicodedata
    # "&" first: the line below turns it into a space, so until 0.319
    # "Fast & Furious" and "Fast and Furious" were two titles
    s = unicodedata.normalize("NFKD", str(s or "").replace("&", " and "))
    s = "".join(c if (c.isalnum() or unicodedata.combining(c)) else " "
                for c in s)
    s = s.encode("ascii", "ignore").decode("ascii").lower()
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    s = re.sub(r"\bpart (%s)\b" % "|".join(PART_WORDS),
               lambda m: "part %d" % PART_WORDS[m.group(1)], s)
    return re.sub(r"^(the|a|an) ", "", s)


# Part Three, Part III and Part 3 are the same thing. Part One and Part Three
# aren't, no matter how alike the rest of the title is.
PART_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
              "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
              "i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6,
              "vii": 7, "viii": 8, "ix": 9, "x": 10}


def _numbering(norm):
    part = re.search(r"\bpart (\d+)\b", norm)
    tail = re.search(r"(?:^|\s)(\d{1,2})$", norm)
    return (int(part.group(1)) if part else None,
            int(tail.group(1)) if tail else None)


# Title score: 1 for the same title, 0.85 when one sits whole inside the
# other.
def title_similarity(query, candidate):
    import difflib
    a, b = norm_title(query), norm_title(candidate)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    (pa, ta), (pb, tb) = _numbering(a), _numbering(b)
    if (pa is not None and pb is not None and pa != pb) or \
            (ta is not None and tb is not None and ta != tb):
        return min(0.4, difflib.SequenceMatcher(None, a, b).ratio())
    r = difflib.SequenceMatcher(None, a, b).ratio()
    aw, bw = a.split(), b.split()
    if set(aw) <= set(bw):
        r = max(r, 0.85 if len(aw) >= 2 else 0.7)
    if set(bw) <= set(aw):
        r = max(r, 0.85 if len(bw) >= 2 else 0.7)
    return r


def runtime_class(file_secs, tmdb_minutes):
    if not file_secs or not tmdb_minutes:
        return "unknown", "runtime_unknown"
    ratio = float(file_secs) / (float(tmdb_minutes) * 60.0)
    both = "file %.1f min, TMDB %d min" % (file_secs / 60.0,
                                            int(tmdb_minutes))
    if abs(ratio - 1.0) <= RUNTIME_TOL:
        return "match", "runtime_match (%s)" % both
    if abs(ratio - 1.0 / PAL_RATIO) <= PAL_TOL:
        return "match", "runtime_pal_speedup (%s)" % both
    if abs(ratio - PAL_RATIO) <= PAL_TOL:
        return "match", "runtime_pal_slowdown (%s)" % both
    pct = int(round(abs(ratio - 1.0) * 100))
    if RUNTIME_TOL < (ratio - 1.0) <= EXTENDED_CUT_MAX:
        return "longer", ("runtime_longer_by_%d_pct (%s) - an extended "
                          "cut, if the title and year agree" % (pct, both))
    return "off", "runtime_off_by_%d_pct (%s)" % (pct, both)


# Whether a search result can be used, from the runtime class above, title
# score, year gap and edition.
def candidate_accepted(rclass, sim, year_gap, edition="", own=None):
    if own is None:
        own = sim >= 0.95
    if rclass == "off":
        return False
    if rclass == "match":
        if year_gap == 0:
            return sim >= 0.5
        if year_gap == 1:
            return sim >= 0.5
        if year_gap is None:
            return sim >= 0.6
        return year_gap == 2 and bool(own)
    if rclass == "longer":
        if year_gap is None or year_gap > 1:
            return False
        return bool(own) or (bool(edition) and year_gap == 0
                             and sim >= 0.95)
    return sim >= 0.9 and year_gap == 0


def _movie_details(api_key, tmdb_id):
    return _get("%s/movie/%s?api_key=%s&append_to_response="
                "alternative_titles" % (TMDB_BASE, tmdb_id, api_key))


def _all_titles(search_hit, details):
    out = [search_hit.get("title"), search_hit.get("original_title")]
    alts = ((details or {}).get("alternative_titles") or {}).get("titles")
    for a in alts or []:
        if a.get("title"):
            out.append(a["title"])
    return [x for x in out if x]


def _stamp(rec, confidence, note, sim=None):
    rec["_confidence"] = confidence
    rec["_runtime_note"] = note
    if sim is not None:
        rec["_title_similarity"] = round(sim, 2)
    return rec


# The file name comes first (0.309). Up to 0.308 an id somebody typed into
# the file got looked up before the name was even read. Now the name and its
# folders get searched first and a stored id is the fallback. An id pinned to
# a name in av1_name_overrides.json still wins.
NAME_FIRST = True


def tmdb_lookup(api_key, parsed, dur_secs, ids=None, log=None):
    ids = dict(ids or {})
    pinned = ids.pop("pinned", None)
    if pinned:
        return _tmdb_lookup_ids_first(api_key, parsed, dur_secs,
                                      {"tmdb": str(pinned)}, log)
    if NAME_FIRST and (ids.get("tmdb") or ids.get("imdb")):
        rec = _tmdb_lookup_ids_first(api_key, parsed, dur_secs, {}, log)
        if rec:
            stored = str(ids.get("tmdb") or "")
            if log and stored and str(rec.get("id")) != stored:
                log.info("    the file carries TMDB id %s inside it, but "
                         "its name reads as %s (%s); the name is used"
                         % (stored, rec.get("title") or rec.get("name"),
                            rec.get("id")))
            return rec
        if log:
            log.info("    the name found nothing; trying the id the file "
                     "carries inside it")
    return _tmdb_lookup_ids_first(api_key, parsed, dur_secs, ids, log)


def _tmdb_lookup_ids_first(api_key, parsed, dur_secs, ids=None, log=None):
    if not api_key:
        return None
    ids = ids or {}
    kind = parsed.get("kind", "movie")
    edition = parsed.get("edition") or ""
    emb_off = None
    fallback = {}

    emb = None
    if ids.get("tmdb"):
        path = "movie" if kind == "movie" else "tv"
        d = _get("%s/%s/%s?api_key=%s" % (TMDB_BASE, path,
                                          ids["tmdb"], api_key))
        if d and d.get("id"):
            emb = (d, "embedded_tmdb_id")
    if emb is None and ids.get("imdb"):
        d = _get("%s/find/%s?api_key=%s&external_source=imdb_id"
                 % (TMDB_BASE, ids["imdb"], api_key))
        if d:
            for key in ("movie_results", "tv_results"):
                if d.get(key):
                    hit = d[key][0]
                    if key == "movie_results":
                        det = _movie_details(api_key, hit.get("id"))
                        if det:
                            hit.update(det)
                    emb = (hit, "embedded_imdb_id")
                    break
    if emb is not None:
        rec, how = emb
        if kind != "movie":
            return _stamp(rec, how, "")
        rclass, note = runtime_class(dur_secs, rec.get("runtime"))
        if rclass != "off":
            return _stamp(rec, how, note)
        emb_off = (rec, note)
        if log:
            log.warning("    the file carries %s for %s, but its length "
                        "disagrees (%s); not trusting the id, searching "
                        "by name instead" % (how, rec.get("title"), note))

    titles = []
    for t in [parsed.get("title")] + list(parsed.get("alt_titles") or []):
        if t and str(t).strip() and str(t) not in titles:
            titles.append(str(t))

    if kind != "movie":
        am = parsed.get("as_movie")
        if am and dur_secs and dur_secs >= FEATURE_MIN_SEC:
            film_titles = []
            for t in (am["title"], parsed.get("title"),
                      without_trailing_number(am["title"])):
                if t and str(t) not in film_titles:
                    film_titles.append(str(t))
            rec = _movie_search(api_key, film_titles, am.get("year"),
                                dur_secs, am.get("edition") or "", log)
            if rec is not None:
                if log:
                    log.info("    the name reads as an episode but the "
                             "file is %d min and matches a film; treating "
                             "it as the film" % int(dur_secs / 60))
                parsed.update(kind="movie", season=None, episode=None,
                              ep_title="", title=film_titles[0],
                              year=am.get("year"),
                              edition=am.get("edition") or "")
                enrich(api_key, rec, parsed, log)
                return rec
        if not titles:
            return None
        return _tv_lookup(api_key, parsed, titles[0], log)

    if not titles:
        return None
    rec = _movie_search(api_key, titles, parsed.get("year"), dur_secs,
                        edition, log, name_only=fallback)
    if rec is None and parsed.get("universe"):
        rec = _universe_table_search(api_key, parsed["universe"], titles,
                                     parsed.get("year"), dur_secs,
                                     edition, log)
    if rec is None:
        rec = _name_only_fallback(fallback, emb_off, dur_secs, log)
    if rec is not None:
        enrich(api_key, rec, parsed, log)
    return rec


# Pages of a year's TMDB films the glued-title fallback reads before giving
# up, 20 a page.
GLUED_TITLE_PAGES = 15


# If tmdb_lookup finds nothing: release names stored inside the file, then
# searches on shorter bits of the title (0.304).
def lookup_with_fallbacks(api_key, parsed, dur_secs, ids=None, log=None,
                          release_names=()):
    meta = tmdb_lookup(api_key, parsed, dur_secs, ids, log)
    if meta or not api_key:
        return meta, parsed
    have = norm_title(parsed.get("title") or "").replace(" ", "")
    tried = set()
    for rn in release_names or ():
        rn = str(rn or "").strip()
        squashed = norm_title(rn).replace(" ", "")
        if len(rn) < 6 or not squashed or squashed in tried:
            continue
        tried.add(squashed)
        p2 = parse_path(rn if os.path.splitext(rn)[1].lower()
                        in (".mkv", ".mp4", ".m4v", ".avi") else rn + ".mkv")
        t2 = p2.get("title") or ""
        if not t2 or norm_title(t2).replace(" ", "") == have:
            continue
        p3 = dict(parsed, title=t2, alt_titles=p2.get("alt_titles") or [],
                  year=p2.get("year") or parsed.get("year"),
                  edition=p2.get("edition") or parsed.get("edition") or "")
        meta = tmdb_lookup(api_key, p3, dur_secs, ids, log)
        if meta:
            if log:
                log.info("    identified from the release name it carries: "
                         "%s" % rn[:90])
            meta["_found_by"] = "embedded_release_name"
            return meta, p3
    year = parsed.get("year")
    if parsed.get("kind") == "movie" and year and have.isalnum() \
            and len(have) >= 9 and " " not in norm_title(
                parsed.get("title") or ""):
        for page in range(1, GLUED_TITLE_PAGES + 1):
            d = _get("%s/discover/movie?api_key=%s&primary_release_year=%d"
                     "&sort_by=popularity.desc&include_adult=false&page=%d"
                     % (TMDB_BASE, api_key, int(year), page))
            if not d:
                break
            for r in d.get("results") or []:
                for t in (r.get("title"), r.get("original_title")):
                    if t and norm_title(t).replace(" ", "") == have:
                        p3 = dict(parsed, title=t, alt_titles=[])
                        meta = tmdb_lookup(api_key, p3, dur_secs, ids, log)
                        if meta:
                            if log:
                                log.info("    identified a run-together "
                                         "title: %s -> %s"
                                         % (parsed.get("title"), t))
                            meta["_found_by"] = "run_together_title"
                            return meta, p3
            if page >= int(d.get("total_pages") or 0):
                break
    return None, parsed


def _name_only_fallback(fallback, emb_off, dur_secs, log=None):
    pick, how = None, ""
    if emb_off is not None:
        rec, note = emb_off
        rt = rec.get("runtime") or 0
        ratio = (float(dur_secs) / (rt * 60.0)) if (dur_secs and rt) else None
        if ratio is None or NAME_ONLY_BAND[0] <= ratio <= NAME_ONLY_BAND[1]:
            pick, how = (rec, note, 1.0), "the id embedded in the file"
    if pick is None and (fallback or {}).get("best") is not None:
        _rank, rec, note, sim = fallback["best"]
        pick, how = (rec, note, sim), "its title and year"
    if pick is None:
        return None
    rec, note, sim = pick
    _stamp(rec, "name_only_runtime_disagrees", note, sim)
    rec["_review"] = ("named from %s only - the runtime does NOT agree "
                      "(%s). Check that this is the right film and the "
                      "right cut." % (how, note))
    if log:
        log.warning("    no candidate agreed on runtime; naming it from "
                    "%s and flagging it for review" % how)
    return rec


# Last try for a universe-prefixed file: match the title against the films
# the universe table lists. Catches misspellings TMDB search misses.
def _universe_table_search(api_key, universe, titles, year, dur_secs,
                           edition="", log=None):
    load_universe_table()
    films = (_UNIVERSE.get("table") or {}).get(universe) or []
    scored = []
    for f in films:
        sim = max([title_similarity(t, f.get("title")) for t in titles]
                  or [0.0])
        if sim >= 0.6:
            scored.append((sim, f))
    best = None
    for sim, f in sorted(scored, key=lambda x: -x[0])[:4]:
        det = _movie_details(api_key, f.get("tmdb")) or {}
        if not det.get("id"):
            continue
        rclass, note = runtime_class(dur_secs, det.get("runtime"))
        rel = (det.get("release_date") or "")[:4]
        gap = (abs(int(rel) - int(year))
               if (year and rel.isdigit()) else None)
        ok = rclass == "match" and (gap is None or gap <= 1)
        if log:
            log.debug("universe table candidate %s (%s): %s, title %.2f, "
                      "year gap %s -> %s" % (det.get("title"), rel, note,
                                             sim, gap,
                                             "ACCEPT" if ok else "reject"))
        if ok and (best is None or sim > best[0]):
            best = (sim, det, note)
    if best is None:
        return None
    if log:
        log.info("    TMDB's search did not find it, but the %s universe "
                 "table has a film of this name and length" % universe)
    return _stamp(best[1], "universe_table_runtime_match", best[2], best[0])


# A TV-looking name only gets tried as a film at feature length.
FEATURE_MIN_SEC = 75 * 60


# Shorter readings of a title with a collection name in front ("Despicable
# me minions" gives "minions").
def sub_phrases(title, limit=6):
    words = str(title or "").split()
    out = []
    for k in range(1, len(words)):
        out.append(" ".join(words[k:]))
    for k in range(len(words) - 1, 0, -1):
        out.append(" ".join(words[:k]))
    seen, uniq = set(), []
    for x in out:
        if x.lower() not in seen and len(norm_title(x)) >= 3:
            seen.add(x.lower())
            uniq.append(x)
    return uniq[:limit]


# Name it anyway and flag it (0.270). When no runtime agrees, the best
# candidate with the same title and a year within one (0.277) gets used, as
# long as the lengths are inside NAME_ONLY_BAND. So a 12 minute short never
# gets a feature's name. It's marked _review, logged as REVIEW and goes in
# review_after_batch.txt for me to check.
NAME_ONLY_BAND = (0.60, 1.60)


# Film search. Ranked by how much the runtime, title and year back it up,
# popularity only breaks a tie.
def _movie_search(api_key, titles, year, dur_secs, edition="", log=None,
                  name_only=None):
    seen = set()

    def strength(rclass, own_title):
        if rclass == "match":
            return 3 if own_title else 1
        if rclass == "longer":
            return 2 if own_title else 0
        return 0

    def year_rank(gap):
        return 2 if gap == 0 else 1 if (gap is None or gap == 1) else 0

    def consider(title_list, url, strict=False):
        best = None
        d = _get(url)
        if d is None and name_only is not None:
            name_only["errors"] = name_only.get("errors", 0) + 1
        for r in ((d or {}).get("results") or [])[:SEARCH_DEPTH]:
            rid = r.get("id")
            if not rid or rid in seen:
                continue
            seen.add(rid)
            det = _movie_details(api_key, rid) or {}
            rclass, note = runtime_class(dur_secs, det.get("runtime"))
            sim = max([title_similarity(t, n)
                       for t in title_list
                       for n in _all_titles(r, det)] or [0.0])
            own = max([title_similarity(t, n)
                       for t in title_list
                       for n in (r.get("title"), r.get("original_title"))
                       if n] or [0.0]) >= 0.95
            rel = (r.get("release_date") or "")[:4]
            gap = (abs(int(rel) - int(year))
                   if (year and rel.isdigit()) else None)
            if strict:
                ok = rclass == "match" and gap == 0 and sim >= 0.9
            else:
                ok = candidate_accepted(rclass, sim, gap, edition, own)
            if log:
                log.debug("tmdb candidate %s (%s) id=%s: %s, title %.2f, "
                          "year gap %s -> %s"
                          % (r.get("title"), rel, rid, note, sim, gap,
                             "ACCEPT" if ok else "reject"))
            if not ok and name_only is not None and not strict:
                rt = det.get("runtime") or 0
                ratio = ((float(dur_secs) / (rt * 60.0))
                         if (dur_secs and rt) else None)
                in_band = (ratio is None or
                           NAME_ONLY_BAND[0] <= ratio <= NAME_ONLY_BAND[1])
                same_year = (gap is not None and gap <= 1) \
                    or (gap is None and not year)
                if (own or sim >= 0.95) and in_band and same_year:
                    cand = ((year_rank(gap), 1 if own else 0,
                             round(sim, 2),
                             min(2.0, (r.get("popularity") or 0) / 50.0)),
                            dict(r, **det), note, sim)
                    if name_only.get("best") is None \
                            or cand[0] > name_only["best"][0]:
                        name_only["best"] = cand
            if not ok:
                continue
            score = (3.0 * sim
                     + (3.0 if gap == 0 else 1.0 if gap == 1
                        else 0.0 if gap is None else -1.0)
                     + min(2.0, (r.get("popularity") or 0) / 50.0))
            rank = (year_rank(gap), strength(rclass, own),
                    round(sim, 2), score)
            if best is None or rank > best[0]:
                rec = dict(r)
                rec.update(det)
                best = (rank, rec, note, sim)
        return best

    def urls_for(title):
        base = "%s/search/movie?api_key=%s&query=%s" % (
            TMDB_BASE, api_key, urllib.parse.quote(title))
        return ([base + "&primary_release_year=%d" % int(year)]
                if year else []) + [base]

    best = None
    for title in titles:
        for url in urls_for(title):
            got = consider(titles, url)
            if got is not None and (best is None or got[0] > best[0]):
                best = got
            if best is not None and best[0][:2] == (2, 3):
                break
        if best is not None and best[0][:2] == (2, 3):
            break
    if best is None and year:
        for title in titles[:1]:
            for sub in sub_phrases(title):
                got = consider([sub], urls_for(sub)[0], strict=True)
                if got is not None:
                    best = got
                    break
            if best is not None:
                break
    if best is None:
        if log:
            log.info("    no TMDB candidate for %s agreed with the file on "
                     "runtime, title and year (%d looked at%s)"
                     % (" / ".join('"%s"' % t for t in titles), len(seen),
                        (", %d lookup(s) FAILED" % name_only["errors"])
                        if (name_only or {}).get("errors") else ""))
        return None
    rank, rec, note, sim = best
    how = ("runtime_match" if note.startswith(("runtime_match",
                                                "runtime_pal"))
           else "extended_cut" if note.startswith("runtime_longer")
           else "runtime_unknown")
    return _stamp(rec, "search_%s_%.1f" % (how, rank[3]), note, sim)


# Series search. A best result with a negative score doesn't get used.
def _tv_lookup(api_key, parsed, title, log=None):
    url = "%s/search/tv?api_key=%s&query=%s" % (TMDB_BASE, api_key,
                                                urllib.parse.quote(title))
    if parsed.get("year"):
        url += "&first_air_date_year=%d" % parsed["year"]
    d = _get(url)
    if not d or not d.get("results"):
        return None
    best, best_score = None, -99
    for r in d["results"][:8]:
        score = 0.0
        rel = (r.get("first_air_date") or r.get("release_date") or "")[:4]
        if parsed.get("year") and rel.isdigit():
            gap = abs(int(rel) - int(parsed["year"]))
            score += 3 if gap == 0 else (1 if gap == 1 else -3 * gap)
        name = (r.get("name") or r.get("title") or "").lower()
        if name == title.lower():
            score += 3
        score += min(2.0, (r.get("popularity") or 0) / 50.0)
        if score > best_score:
            best, best_score = r, score
    if best is None or best_score < 0:
        return None
    _stamp(best, "search_score_%.1f" % best_score, "")
    enrich(api_key, best, parsed, log)
    return best


# Detail the search leaves out: cast, crew, IMDb id, certificate, and the
# episode title and air date for TV.
def enrich(api_key, meta, parsed, log=None):
    if not api_key or not meta or not meta.get("id"):
        return meta
    kind = parsed.get("kind", "movie")
    path = "movie" if kind == "movie" else "tv"
    det = _get("%s/%s/%s?api_key=%s&append_to_response=credits,"
               "external_ids,release_dates,content_ratings"
               % (TMDB_BASE, path, meta["id"], api_key))
    if det:
        meta.update(det)
    if kind != "episode":
        return meta
    season = parsed.get("season")
    episode = parsed.get("episode")
    if season is None or episode is None:
        return meta
    ep = _get("%s/tv/%s/season/%d/episode/%d?api_key=%s"
              % (TMDB_BASE, meta["id"], int(season), int(episode), api_key))
    if ep and ep.get("id"):
        meta["_episode"] = ep
        if ep.get("runtime"):
            meta["runtime"] = ep["runtime"]
        if log:
            log.info("    episode: S%02dE%02d %s"
                     % (int(season), int(episode), ep.get("name") or ""))
    return meta


# Visual check. There's no service that takes a frame and gives back a film,
# so this hashes frames and compares them with TMDB's images. Black frames,
# fades and title cards hash near identical and prove nothing, so they're
# thrown out.
def _dhash_raw(gray_bytes, w=9, h=8):
    if not gray_bytes or len(gray_bytes) < w * h:
        return None
    bits = 0
    for row in range(h):
        base = row * w
        for col in range(w - 1):
            bits <<= 1
            if gray_bytes[base + col] > gray_bytes[base + col + 1]:
                bits |= 1
    return bits


def hamming(a, b):
    if a is None or b is None:
        return 64
    return bin(a ^ b).count("1")


def hash_is_informative(h):
    if h is None:
        return False
    n = bin(h).count("1")
    return VERIFY_MIN_BITS <= n <= 64 - VERIFY_MIN_BITS


def visual_verdict(per_image):
    if not per_image:
        return "unverified", 0, "nothing comparable"
    near = sorted((d, ts) for d, ts, _how in per_image.values()
                  if d <= VERIFY_CORROBORATE)
    best = min(d for d, _ts, _how in per_image.values())
    if best <= VERIFY_TIGHT:
        return ("confirmed", len(near),
                "one frame within %d bits of a reference" % VERIFY_TIGHT)
    for i in range(len(near)):
        for j in range(i + 1, len(near)):
            a, b = near[i][1], near[j][1]
            if a is not None and b is not None \
                    and abs(a - b) >= VERIFY_APART_SEC:
                return ("confirmed", len(near),
                        "two different references each within %d bits, "
                        "%d s apart in the film"
                        % (VERIFY_CORROBORATE, int(abs(a - b))))
    return ("unverified", len(near),
            "no frame within %d bits, and no two references within %d"
            % (VERIFY_TIGHT, VERIFY_CORROBORATE))


def media_dhash(ffmpeg, src, at=None, timeout=60):
    cmd = [ffmpeg, "-hide_banner", "-nostdin", "-v", "error"]
    if at is not None:
        cmd += ["-ss", "%.3f" % at]
    cmd += ["-i", str(src), "-frames:v", "1",
            "-vf", "scale=9:8:flags=area,format=gray",
            "-f", "rawvideo", "-"]
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=timeout,
                           creationflags=NOWIN)
        return _dhash_raw(r.stdout)
    except Exception:
        return None


def media_dhash_pair(ffmpeg, src, at=None, timeout=25):
    c = VERIFY_CENTRE
    vf = ("split=2[a][b];"
          "[a]scale=9:8:flags=area,format=gray[fa];"
          "[b]crop=iw*%.3f:ih*%.3f,scale=9:8:flags=area,format=gray[fb];"
          "[fa][fb]vstack=inputs=2" % (c, c))
    cmd = [ffmpeg, "-hide_banner", "-nostdin", "-v", "error"]
    if at is not None:
        cmd += ["-ss", "%.3f" % at]
    cmd += ["-i", str(src), "-frames:v", "1", "-filter_complex", vf,
            "-f", "rawvideo", "-"]
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=timeout,
                           creationflags=NOWIN)
        buf = r.stdout or b""
        if len(buf) < 144:
            return media_dhash(ffmpeg, src, at=at, timeout=timeout), None
        return _dhash_raw(buf[:72]), _dhash_raw(buf[72:144])
    except Exception:
        return None, None


# One decode pass, a frame every few seconds, on the GPU decoder when
# VERIFY_HWACCEL allows.
# Don't use -skip_frame nokey here. It looked 25x faster on the test clip but
# the decoder just repeats the last keyframe for every frame it skips. 1849
# frames out, 13 real ones.
def video_dhash_stream(ffmpeg, video, dur, every=VERIFY_EVERY_SEC,
                       cap=VERIFY_MAX_FRAMES, log=None, timeout=900,
                       first=0.0):
    if not dur or dur <= 0:
        return []
    head = []
    if first and first > 0:
        dur = min(float(dur), float(first))
        head = ["-t", "%.3f" % dur]
    every = max(0.25, float(every))
    if dur / every > cap:
        every = dur / float(cap)
    c = VERIFY_CENTRE
    hashing = ("split=2[a][b];"
               "[a]scale=9:8:flags=area,format=gray[fa];"
               "[b]crop=iw*%.3f:ih*%.3f,scale=9:8:flags=area,format=gray[fb];"
               "[fa][fb]vstack=inputs=2" % (c, c))
    vf = "fps=1/%.6f,%s" % (every, hashing)
    cmd = [ffmpeg, "-hide_banner", "-nostdin", "-v", "error"] + head + [
           "-i", str(video), "-filter_complex", vf,
           "-f", "rawvideo", "-"]
    buf = b""
    if VERIFY_HWACCEL:
        for pix in ("p010le", "nv12"):
            hw = [ffmpeg, "-hide_banner", "-nostdin", "-v", "error",
                  "-hwaccel", "cuda", "-hwaccel_output_format", "cuda"
                  ] + head + ["-i", str(video), "-filter_complex",
                  "[0:v:0]fps=1/%.6f,hwdownload,format=%s,%s"
                  % (every, pix, hashing), "-f", "rawvideo", "-"]
            try:
                r = subprocess.run(hw, capture_output=True, timeout=timeout,
                                   creationflags=NOWIN)
                if r.returncode == 0 and len(r.stdout or b"") >= 144:
                    buf = r.stdout
                    break
            except subprocess.TimeoutExpired:
                if log:
                    log.debug("dense frame hash: the GPU pass ran past "
                              "%d s; not repeated on the CPU" % timeout)
                return []
            except Exception as e:
                if log:
                    log.debug("dense frame hash on the GPU failed: %s" % e)
                break
        if not buf and log:
            log.debug("dense frame hash: no GPU decode for this file; "
                      "using the CPU")
    if not buf:
        try:
            r = subprocess.run(cmd, capture_output=True, timeout=timeout,
                               creationflags=NOWIN)
        except Exception as e:
            if log:
                log.debug("dense frame hash failed: %s" % e)
            return []
        buf = r.stdout or b""
    out = []
    prev = None
    dupes = 0
    for n in range(len(buf) // 144):
        blk = buf[n * 144:(n + 1) * 144]
        full = _dhash_raw(blk[:72])
        cen = _dhash_raw(blk[72:144])
        if full is None:
            continue
        if full == prev:
            dupes += 1
            continue
        prev = full
        out.append((full, cen, n * every))
    if log:
        log.debug("dense frame hash: %d distinct frames every %.2f s "
                  "(%d repeats dropped)" % (len(out), every, dupes))
    return out


# Reference images. Episode stills first, a film's backdrops are often posed
# promo shots.
def tmdb_images(api_key, meta, parsed, log=None):
    if not api_key or not meta or not meta.get("id"):
        return []
    urls = []
    ep = meta.get("_episode") or {}
    if ep.get("still_path"):
        urls.append(TMDB_IMG + "w780" + ep["still_path"])
    kind = parsed.get("kind", "movie")
    path = "movie" if kind == "movie" else "tv"
    if kind == "episode" and parsed.get("season") is not None \
            and parsed.get("episode") is not None:
        d = _get("%s/tv/%s/season/%d/episode/%d/images?api_key=%s"
                 % (TMDB_BASE, meta["id"], int(parsed["season"]),
                    int(parsed["episode"]), api_key))
        for s in (d or {}).get("stills", [])[:VERIFY_MAX_IMAGES]:
            if s.get("file_path"):
                urls.append(TMDB_IMG + "w780" + s["file_path"])
    d = _get("%s/%s/%s/images?api_key=%s"
             % (TMDB_BASE, path, meta["id"], api_key))
    for b in (d or {}).get("backdrops", [])[:VERIFY_MAX_IMAGES]:
        if b.get("file_path"):
            urls.append(TMDB_IMG + "w780" + b["file_path"])
    if log:
        log.debug("tmdb images: %d candidate(s)" % len(urls))
    return urls[:VERIFY_MAX_IMAGES]


# Checks the match against TMDB images and returns a verdict. First ten
# minutes by default.
def verify_by_frames(ffmpeg, video, urls, dur, tmp_dir, log=None,
                     samples=VERIFY_SAMPLES):
    out = {"verdict": "not_checked", "best_distance": None,
           "matched_image": None, "frames": 0, "images": 0,
           "matched_at": None, "how": None, "every_sec": None}
    if not dur or dur <= 0:
        return out
    if not urls:
        out["verdict"] = "no_reference_images"
        return out
    tmp_dir = Path(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    ref = []
    for n, u in enumerate(urls):
        p = tmp_dir / ("ref%03d.jpg" % n)
        try:
            req = urllib.request.Request(u, headers={
                "User-Agent": "av1_pipeline/%s" % VERSION})
            with urllib.request.urlopen(req, timeout=NET_TIMEOUT) as r:
                p.write_bytes(r.read())
        except Exception:
            continue
        h, hc = media_dhash_pair(ffmpeg, p)
        try:
            p.unlink()
        except OSError:
            pass
        if not hash_is_informative(h):
            h = None
        if not hash_is_informative(hc):
            hc = None
        if h is not None or hc is not None:
            ref.append((h, hc, u))
    out["images"] = len(ref)
    if not ref:
        try:
            tmp_dir.rmdir()
        except OSError:
            pass
        out["verdict"] = "no_reference_images"
        return out

    best = (65, None, None, None)
    per_image = {}
    skipped = 0

    def weigh(fh, ch, ts):
        nonlocal best, skipped
        f_ok, c_ok = hash_is_informative(fh), hash_is_informative(ch)
        if not f_ok and not c_ok:
            skipped += 1
            return
        for rh, rc, ru in ref:
            for mine, theirs, ok, how in ((fh, rh, f_ok, "full frame"),
                                          (ch, rc, c_ok, "centre crop")):
                if not ok or theirs is None:
                    continue
                d = hamming(mine, theirs)
                if d < best[0]:
                    best = (d, ru, ts, how)
                if ru not in per_image or d < per_image[ru][0]:
                    per_image[ru] = (d, ts, how)

    first = float(VERIFY_FIRST_SEC or 0)
    if first > 0:
        dur = min(float(dur), first)
        out["first_sec"] = dur
        frames = video_dhash_stream(ffmpeg, video, dur, log=log,
                                    every=VERIFY_FIRST_EVERY_SEC,
                                    first=dur)
    else:
        frames = video_dhash_stream(ffmpeg, video, dur, log=log)
    if frames:
        out["every_sec"] = round(dur / max(1, len(frames)), 3)
        for full, cen, ts in frames:
            out["frames"] += 1
            weigh(full, cen, ts)
    else:
        lo, hi = dur * 0.10, dur * 0.90
        if first > 0:
            lo, hi = dur * 0.02, dur * 0.98
        step = (hi - lo) / max(1, samples - 1)
        for i in range(samples):
            at = lo + i * step
            h, hc = media_dhash_pair(ffmpeg, video, at=at)
            if h is None:
                continue
            out["frames"] += 1
            weigh(h, hc, at)
    out["flat_frames_ignored"] = skipped
    out["best_distance"] = best[0] if best[1] else None
    out["matched_image"] = best[1]
    out["matched_at"] = round(best[2], 1) if best[2] is not None else None
    out["how"] = best[3]
    try:
        tmp_dir.rmdir()
    except OSError:
        pass
    if best[1] is None:
        return out
    verdict, n_near, rule = visual_verdict(per_image)
    out["verdict"] = verdict
    out["references_near"] = n_near
    out["rule"] = rule
    if log:
        log.info("    visual check: %s - %s (closest %d of 64 bits, %s, "
                 "at %ss; %d frames every %ss against %d images, %d flat "
                 "frames ignored)"
                 % (out["verdict"], rule, best[0], out["how"] or "?",
                    out["matched_at"], out["frames"],
                    out["every_sec"] or "?", len(ref), skipped))
        if verdict != "confirmed" and out.get("first_sec"):
            _fs = float(out["first_sec"])
            log.info("    unverifiable from the first %s; the name found "
                     "from the file name stands"
                     % ("%d minutes" % int(round(_fs / 60.0)) if _fs >= 90
                        else "%d seconds" % int(round(_fs))))
    return out


def _people(credits, job=None, dept=None, limit=8):
    if not credits:
        return []
    out = []
    if job or dept:
        for c in credits.get("crew", []):
            if (job and c.get("job") == job) or \
                    (dept and c.get("department") == dept):
                out.append(c.get("name") or "")
    else:
        for c in credits.get("cast", [])[:limit]:
            nm = c.get("name") or ""
            role = c.get("character") or ""
            out.append("%s as %s" % (nm, role) if role else nm)
    return [x for x in out if x][:limit]


# The .info sidecar that goes with the finished file: what the film is, where
# this copy came from and what the pipeline did to it.
def write_info(path, meta, parsed, franchise, info, plan, verify=None,
               source_name="", out_name="", log=None, info_is_source=True):
    def sec(title):
        return ["", title, "-" * len(title)]

    L = ["=" * 66,
         out_name or path.stem,
         "=" * 66,
         "generated by av1_pipeline %s" % VERSION]

    L += sec("IDENTIFICATION")
    if meta:
        ep = meta.get("_episode") or {}
        L.append("title            : %s" % (meta.get("title")
                                            or meta.get("name") or ""))
        if meta.get("original_title") and \
                meta.get("original_title") != meta.get("title"):
            L.append("original title   : %s" % meta["original_title"])
        yr = (meta.get("release_date") or meta.get("first_air_date")
              or "")[:4]
        L.append("year             : %s" % yr)
        if parsed.get("kind") == "episode":
            L.append("season / episode : S%02dE%02d"
                     % (int(parsed.get("season") or 0),
                        int(parsed.get("episode") or 0)))
            if ep.get("name"):
                L.append("episode title    : %s" % ep["name"])
            if ep.get("air_date"):
                L.append("air date         : %s" % ep["air_date"])
        L.append("tmdb id          : %s" % meta.get("id"))
        ext = meta.get("external_ids") or {}
        if ext.get("imdb_id"):
            L.append("imdb id          : %s" % ext["imdb_id"])
        if meta.get("runtime"):
            L.append("runtime          : %s min" % meta["runtime"])
        gen = ", ".join(g.get("name", "") for g in meta.get("genres", []))
        if gen:
            L.append("genres           : %s" % gen)
        if meta.get("original_language"):
            L.append("language         : %s" % meta["original_language"])
        if franchise:
            L.append("franchise        : %s" % franchise)
        cr = meta.get("credits") or {}
        for label, kw in (("director", {"job": "Director"}),
                          ("writer", {"job": "Writer"}),
                          ("composer", {"job": "Original Music Composer"})):
            who = _people(cr, limit=4, **kw)
            if who:
                L.append("%-17s: %s" % (label, ", ".join(who)))
        cast = _people(cr, limit=8)
        if cast:
            L.append("cast             : %s" % cast[0])
            for c in cast[1:]:
                L.append("                   %s" % c)
        studio = ", ".join(p.get("name", "") for p
                           in meta.get("production_companies", [])[:3])
        if studio:
            L.append("studio           : %s" % studio)
        if meta.get("vote_average"):
            L.append("tmdb rating      : %.1f from %d votes"
                     % (meta["vote_average"], meta.get("vote_count") or 0))
        text = (ep.get("overview") or meta.get("overview") or "").strip()
        if text:
            L += ["", "synopsis:"]
            line = ""
            for word in text.split():
                if len(line) + len(word) + 1 > 64:
                    L.append("  " + line)
                    line = word
                else:
                    line = (line + " " + word).strip()
            if line:
                L.append("  " + line)
    else:
        L.append("no database match; the fields below describe the file "
                 "only")
        L.append("parsed title     : %s" % (parsed.get("title") or ""))

    L += sec("VERIFICATION")
    if meta:
        L.append("match confidence : %s" % meta.get("_confidence", ""))
        if meta.get("_runtime_note"):
            L.append("runtime check    : %s" % meta["_runtime_note"])
    v = verify or {}
    L.append("visual check     : %s" % v.get("verdict", "not_checked"))
    if v.get("best_distance") is not None:
        L.append("  closest frame  : %d of 64 bits differ"
                 % v["best_distance"])
        L.append("  rule           : confirmed by one frame within %d "
                 "bits, or by two"
                 % VERIFY_TIGHT)
        L.append("                   different references each within "
                 "%d, %d s apart"
                 % (VERIFY_CORROBORATE, int(VERIFY_APART_SEC)))
        if v.get("rule"):
            L.append("  decided by     : %s" % v["rule"])
        L.append("  matched on     : %s%s"
                 % (v.get("how") or "?",
                    (" at %ss into the film" % v["matched_at"])
                    if v.get("matched_at") is not None else ""))
        L.append("  compared       : %d frames%s against %d reference "
                 "images" % (v.get("frames", 0),
                             (" (one every %ss)" % v["every_sec"])
                             if v.get("every_sec") else "",
                             v.get("images", 0)))
        if v.get("matched_image"):
            L.append("  reference      : %s" % v["matched_image"])
    if v.get("verdict") == "no_reference_images":
        L.append("  note           : TMDB had no usable image for this "
                 "title, so there was")
        L.append("                   nothing to compare against. This is "
                 "not a failed")
        L.append("                   match - it is an absent reference.")
    if v.get("verdict") == "unverified":
        L.append("  note           : no match close enough to count. "
                 "The closest of many")
        L.append("                   thousand comparisons is small by "
                 "chance alone, so one")
        L.append("                   loose hit is not evidence. TMDB "
                 "backdrops are often promotional")
        L.append("                   art rather than real frames, and "
                 "their records carry")
        L.append("                   no timecode, so the whole film is "
                 "sampled rather than")
        L.append("                   aligned. This does not contradict "
                 "the identification.")

    L += sec("SOURCE" if info_is_source else "THIS FILE AS IT STANDS")
    if info_is_source:
        L.append("file             : %s" % source_name)
    else:
        L.append("file             : %s" % (out_name or source_name))
        if source_name and source_name != out_name:
            L.append("originally       : %s" % source_name)
        L.append("note             : measured from the finished file; the "
                 "original's")
        L.append("                   geometry is not recorded in the "
                 "journal")
    L.append("codec            : %s %dx%d %.3f fps %d-bit"
             % (info.get("vcodec", ""), info.get("w", 0), info.get("h", 0),
                info.get("fps", 0), info.get("depth", 0)))
    L.append("colour           : %s" % (info.get("hdr") or "sdr"))
    if info.get("dur"):
        L.append("duration         : %d min %02d s"
                 % (int(info["dur"]) // 60, int(info["dur"]) % 60))
    L.append("audio tracks     : %d" % len(info.get("audios") or []))
    L.append("subtitle tracks  : %d" % len(info.get("subs") or []))

    L += sec("PROCESSING")
    L.append("video            : AV1 %s, cq %s"
             % (plan.get("out_space", ""), plan.get("cq", "")))
    L.append("filters          : %s" % (plan.get("vf") or "none"))
    notes = plan.get("notes") or []
    if notes:
        L.append("decisions        : %s" % notes[0])
        for n in notes[1:]:
            L.append("                   %s" % n)

    try:
        path.write_text("\n".join(L) + "\n", encoding="utf-8")
        return True
    except OSError as e:
        if log:
            log.warning("    could not write %s: %s" % (path.name, e))
        return False


# Naming. Strips codec tags the pipeline added itself, then builds names like
# Marvel_07-Iron_Man-(2008)-AV1_1600p.mkv or
# Show-(Year)-S05E01-Episode_Title-AV1_1080p.mkv. Empty fields drop out clean.
def strip_tech_suffix(text, codec="AV1"):
    if not text:
        return text
    out = str(text).strip()
    pat = re.compile(r"[\s_\-]+%s$" % re.escape(codec), re.I)
    while True:
        new = pat.sub("", out)
        if new == out:
            return out.strip()
        out = new


def build_name(meta, parsed, franchise, ext=".mkv", codec="AV1",
               height=1080, underscores=True, include_ep_title=True,
               include_tech=True, universe=None, suffix=""):
    kind = parsed.get("kind", "movie")
    if meta:
        title = meta.get("title") or meta.get("name") or parsed.get("title")
        date = (meta.get("release_date") or meta.get("first_air_date") or "")
        year = date[:4] if date[:4].isdigit() else parsed.get("year")
    else:
        title = parsed.get("title")
        year = parsed.get("year")
    parts = []
    if kind != "episode" and universe and universe[0]:
        num = format_universe_number(universe[1])
        parts.append("%s_%s" % (universe[0], num) if num
                     else str(universe[0]))
    parts.append(safe_name(title, underscores))
    if year:
        parts.append("(%s)" % year)
    if kind == "episode":
        s, e = parsed.get("season"), parsed.get("episode")
        if s is not None and e is not None:
            parts.append("S%02dE%02d" % (int(s), int(e)))
        ep_rec = (meta or {}).get("_episode") or {}
        ep_title = ep_rec.get("name") or strip_tech_suffix(
            parsed.get("ep_title"), codec)
        if include_ep_title and ep_title:
            parts.append(safe_name(ep_title, underscores))
    if franchise and kind == "episode":
        parts.append(safe_name(franchise, underscores))
    if include_tech:
        parts.append("%s_%dp" % (safe_name(codec, underscores), int(height))
                     + (("_" + safe_name(suffix, underscores))
                        if suffix else ""))
    stem = "-".join(x for x in parts if x)
    stem = re.sub(r"-+", "-", stem).strip("-")
    return stem[:170] + ext


# Tags go in with mkvpropedit in place: title, track name, tag XML and cover
# art. No remux, takes seconds.
def tags_xml(meta, parsed, franchise):
    def esc(v):
        return (str(v).replace("&", "&amp;").replace("<", "&lt;")
                .replace(">", "&gt;"))

    simple = []

    def add(name, value):
        if value:
            simple.append("    <Simple><Name>%s</Name><String>%s</String>"
                          "</Simple>" % (name, esc(value)))
    meta = meta or {}
    title = meta.get("title") or meta.get("name") or parsed.get("title")
    date = meta.get("release_date") or meta.get("first_air_date") or ""
    is_ep = parsed.get("kind") == "episode"
    ep = meta.get("_episode") or {}
    imdb = meta.get("imdb_id") or (meta.get("external_ids") or {}).get(
        "imdb_id")

    add("TITLE", title)
    add("DATE_RELEASED", date[:4] if date else parsed.get("year"))
    add("SUMMARY", meta.get("overview"))
    add("CONTENT_TYPE", "Movie" if not is_ep else "TV")
    if meta.get("id"):
        add("TMDB", ("tv/%s" if is_ep else "movie/%s") % meta["id"])
    add("IMDB", imdb)
    add("COLLECTION", franchise)
    gl = meta.get("genres") or []
    add("GENRE", ", ".join(g.get("name", "") for g in gl) if gl else None)
    if not simple:
        return None

    head = '<?xml version="1.0" encoding="UTF-8"?>\n<Tags>\n'
    tail = '</Tags>\n'

    def block(ttv, lines):
        return ('  <Tag>\n    <Targets><TargetTypeValue>%d'
                '</TargetTypeValue></Targets>\n' % ttv
                + "\n".join(lines) + "\n  </Tag>\n")

    if not is_ep:
        return head + block(50, simple) + tail

    season = parsed.get("season")
    epno = ep.get("episode_number") or parsed.get("episode")
    ep_title = ep.get("name") or parsed.get("ep_title")
    ep_date = ep.get("air_date")
    ep_overview = ep.get("overview")

    out = [block(70, simple)]
    if season is not None:
        out.append(block(60, ['    <Simple><Name>PART_NUMBER</Name>'
                              '<String>%s</String></Simple>'
                              % esc(int(season))]))
    ep_lines = []
    if ep_title:
        ep_lines.append('    <Simple><Name>TITLE</Name><String>%s</String>'
                        '</Simple>' % esc(ep_title))
    if epno is not None:
        ep_lines.append('    <Simple><Name>PART_NUMBER</Name>'
                        '<String>%s</String></Simple>' % esc(int(epno)))
    if ep_date:
        ep_lines.append('    <Simple><Name>DATE_RELEASED</Name>'
                        '<String>%s</String></Simple>' % esc(ep_date))
    if ep_overview:
        ep_lines.append('    <Simple><Name>SUMMARY</Name><String>%s</String>'
                        '</Simple>' % esc(ep_overview))
    if ep_lines:
        out.append(block(50, ep_lines))
    return head + "".join(out) + tail


def write_tags(mkvpropedit, path, title, xml_path=None, cover=None,
               log=None, video_title=None):
    if not mkvpropedit:
        return False
    cmd = [mkvpropedit, str(path)]
    if title:
        cmd += ["--edit", "info", "--set", "title=%s" % title]
    if video_title is not None:
        if video_title:
            cmd += ["--edit", "track:v1", "--set", "name=%s" % video_title]
        else:
            cmd += ["--edit", "track:v1", "--delete", "name"]
    if xml_path:
        cmd += ["--tags", "global:%s" % xml_path]
    if cover:
        cmd += ["--add-attachment", str(cover)]
    if len(cmd) <= 2:
        return False
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300,
                           creationflags=NOWIN)
        if r.returncode != 0 and log:
            log.warning("    tagging failed: %s"
                        % (r.stderr or r.stdout or "")[:200])
        return r.returncode == 0
    except Exception as e:
        if log:
            log.warning("    tagging failed: %s" % e)
        return False
