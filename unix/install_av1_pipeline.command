#!/bin/bash
# install_av1_pipeline.command, the macOS installer (Apple Silicon).
# A .command and not a .pkg or .app: pkgbuild only exists on a Mac and this
# was written on Windows, Gatekeeper is harder on an unsigned app than on a
# script you opened yourself, and you can read a script before running it.
# Double-click opens Terminal and runs it. A downloaded copy is still
# quarantined on first run, see README_macOS.md.

set -u

# Version for the banner, and the files that have to be in the payload.
VERSION="0.319"
PIPELINE_FILES="av1_pipeline_v0_1.py av1_pipeline_gui_v0_1.py av1_metadata.py av1_subs.py av1_warp.py av1_upscale_cuda.py av1_hardware.py"
UNIX_FILES="av1_platform_unix.py av1_accel_macos.py"
# Seed files only go in on a first install, the pipeline adds to the
# universe table as it goes.
SEED_FILES="av1_universe_order.json"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_ROOT="$(cd "$HERE/.." && pwd)"
DEST="${AV1_DEST:-$HOME/Applications/AV1Pipeline}"
SUPPORT="$HOME/Library/Application Support/av1_pipeline"
WARNINGS=0
STEP=0
TOTAL=12

# Output helpers. Colour only when it's a terminal. run_ returns the
# command's own exit code, not sed's.
if [ -t 1 ]; then
    B=$'\033[1m'; DIM=$'\033[2m'; R=$'\033[0m'
    GRN=$'\033[32m'; YEL=$'\033[33m'; RED=$'\033[31m'
else
    B=""; DIM=""; R=""; GRN=""; YEL=""; RED=""
fi

say()  { printf '    %s\n' "$*"; }
head_() {
    STEP=$((STEP+1))
    printf '\n%s=== [%d/%d] %s %s%s\n' "$B" "$STEP" "$TOTAL" "$*" \
        "$(printf '=%.0s' $(seq 1 $((40 - ${#1} > 0 ? 40 - ${#1} : 3))))" "$R"
}
ok()   { printf '    %s+%s %s\n' "$GRN" "$R" "$*"; }
warn() { WARNINGS=$((WARNINGS+1)); printf '    %s!%s %s\n' "$YEL" "$R" "$*"; }
die()  { printf '\n    %sSTOPPED:%s %s\n\n' "$RED" "$R" "$*"; exit 1; }

run_() {
    printf '    %s> %s%s\n' "$DIM" "$*" "$R"
    "$@" 2>&1 | sed 's/^/      /'
    return "${PIPESTATUS[0]}"
}

printf '%sAV1 Pipeline installer %s%s\n' "$B" "$VERSION" "$R"
printf '%sfor macOS on Apple Silicon%s\n' "$DIM" "$R"

# The Mac itself. Intel gets a warning and carries on. The chip's AV1
# limits get said up front, it's the most surprising thing about running
# this on a Mac.
head_ "Checking this Mac"
OSVER="$(sw_vers -productVersion 2>/dev/null || echo unknown)"
ARCH="$(uname -m)"
CHIP="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo unknown)"
CORES="$(sysctl -n hw.ncpu 2>/dev/null || echo '?')"
MEMB="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
say "macOS      : $OSVER"
say "chip       : $CHIP"
say "arch       : $ARCH"
say "cpu cores  : $CORES"
if [ "$MEMB" -gt 0 ] 2>/dev/null; then
    say "memory     : $((MEMB / 1073741824)) GB unified"
fi

case "$ARCH" in
    arm64) ok "Apple Silicon" ;;
    x86_64)
        warn "This is an Intel Mac. It will work, but every note below"
        warn "about the GPU applies to Apple Silicon only."
        ;;
    *) warn "unrecognised architecture: $ARCH" ;;
esac

case "$CHIP" in
    *"M1"*|*"M2"*)
        say ""
        say "AV1: this chip has neither AV1 decode nor AV1 encode in"
        say "     hardware. The encode will run on the CPU."
        ;;
    *"M3"*|*"M4"*)
        say ""
        say "AV1: this chip DECODES AV1 in hardware but has no AV1"
        say "     ENCODER. That is silicon, not software - Apple did not"
        say "     ship AV1 encode until the M5 Pro/Max. The AV1 encode"
        say "     will run on the CPU, and everything else that can use"
        say "     the GPU still will. See the report at the end."
        ;;
    *"M5"*)
        say ""
        say "AV1: M5 Pro and Max encode AV1 in hardware. The probe at"
        say "     the end will confirm whether this one does."
        ;;
esac

FREE_GB="$(df -g "$HOME" 2>/dev/null | awk 'NR==2 {print $4}')"
[ -n "${FREE_GB:-}" ] && say "free space : ${FREE_GB} GB on the home volume"

# Unpack. The pipeline rides inside this file after the
# __AV1_PAYLOAD_BELOW__ marker as base64 tar.gz, so it's one file you can
# hand to someone. No marker means it's running from the source tree.
# BSD base64 spells decode -D on older macOS and -d on newer, openssl is the
# fallback, so it gets detected once.
head_ "Unpacking the payload"
PAYLOAD_DIR=""
cleanup_payload() {
    [ -n "${PAYLOAD_DIR:-}" ] && [ -d "$PAYLOAD_DIR" ] \
        && rm -rf "$PAYLOAD_DIR"
}
trap cleanup_payload EXIT

B64D=""
if printf '' | base64 -d >/dev/null 2>&1; then
    B64D="base64 -d"
elif printf '' | base64 -D >/dev/null 2>&1; then
    B64D="base64 -D"
elif printf '' | openssl base64 -d >/dev/null 2>&1; then
    B64D="openssl base64 -d"
fi

MARK="$(awk '/^__AV1_PAYLOAD_BELOW__$/ {print NR + 1; exit 0}' "$0" 2>/dev/null)"
if [ -n "$MARK" ]; then
    [ -n "$B64D" ] || die "no working base64 decoder found"
    PAYLOAD_DIR="$(mktemp -d -t av1payload)"
    if tail -n +"$MARK" "$0" | $B64D | tar xzf - -C "$PAYLOAD_DIR"; then
        ok "unpacked $(ls -1 "$PAYLOAD_DIR" | wc -l | tr -d ' ') files carried inside this installer"
    else
        die "the payload inside this installer would not unpack"
    fi
else
    say "no embedded payload; running from the source tree"
    PAYLOAD_DIR="$(mktemp -d -t av1payload)"
    for f in $PIPELINE_FILES av1_pipeline_config.txt $SEED_FILES; do
        [ -f "$SRC_ROOT/$f" ] && cp "$SRC_ROOT/$f" "$PAYLOAD_DIR/"
    done
    for f in $UNIX_FILES; do
        [ -f "$HERE/$f" ] && cp "$HERE/$f" "$PAYLOAD_DIR/"
    done
fi

MISSING=""
for f in $PIPELINE_FILES $UNIX_FILES av1_pipeline_config.txt; do
    [ -f "$PAYLOAD_DIR/$f" ] || MISSING="$MISSING $f"
done
[ -n "$MISSING" ] && die "payload incomplete, missing:$MISSING"
ok "all $(echo $PIPELINE_FILES $UNIX_FILES | wc -w | tr -d ' ') source files present"

# Command Line Tools. If they're missing, start Apple's installer and stop,
# then run this again after.
head_ "Command Line Tools"
if xcode-select -p >/dev/null 2>&1; then
    ok "already installed: $(xcode-select -p)"
else
    say "Homebrew needs Apple's command line tools."
    say "A system dialog will appear. Accept it, wait for it to finish,"
    say "then run this installer again."
    xcode-select --install 2>/dev/null || true
    die "waiting on the Command Line Tools install"
fi

# Homebrew. Asks first and only runs Homebrew's own install script on a yes.
head_ "Homebrew"
BREW=""
for c in /opt/homebrew/bin/brew /usr/local/bin/brew "$(command -v brew 2>/dev/null)"; do
    [ -n "$c" ] && [ -x "$c" ] && BREW="$c" && break
done
if [ -n "$BREW" ]; then
    ok "found: $BREW"
else
    say "Homebrew is not installed. It is the package manager this"
    say "installer uses for ffmpeg, mkvtoolnix and Python."
    say ""
    say "This will run Homebrew's official install script from"
    say "https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh"
    say "It will ask for your password, because it writes to /opt."
    say ""
    printf '    Install Homebrew now? [y/N] '
    read -r reply
    case "$reply" in
        [yY]*)
            /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)" \
                || die "Homebrew install failed"
            for c in /opt/homebrew/bin/brew /usr/local/bin/brew; do
                [ -x "$c" ] && BREW="$c" && break
            done
            ;;
        *) die "Homebrew is required. Install it and run this again." ;;
    esac
fi
[ -n "$BREW" ] || die "brew still not found after install"
eval "$("$BREW" shellenv)"

# ffmpeg, mkvtoolnix and python from Homebrew. Brew's ffmpeg has svtav1,
# vmaf, videotoolbox and whisper, a minimal build fails the probe at the end.
head_ "ffmpeg, mkvtoolnix, python"
for pkg in ffmpeg mkvtoolnix python@3.13; do
    if "$BREW" list --versions "$pkg" >/dev/null 2>&1; then
        ok "$pkg already installed"
    else
        say "installing $pkg (this can take a while)"
        run_ "$BREW" install "$pkg" || warn "$pkg did not install cleanly"
    fi
done

# An installed mkvtoolnix below major version 104 is upgraded.
if "$BREW" list --versions mkvtoolnix >/dev/null 2>&1; then
    MKVMAJ="$(mkvmerge --version 2>/dev/null \
              | sed -n 's/^mkvmerge v\([0-9][0-9]*\).*/\1/p')"
    if [ -n "$MKVMAJ" ] && [ "$MKVMAJ" -lt 104 ]; then
        say "upgrading mkvtoolnix (version $MKVMAJ is below 104)"
        run_ "$BREW" upgrade mkvtoolnix || warn "mkvtoolnix did not upgrade cleanly"
    fi
fi

# Each tool must now be on PATH; print the version of each one found.
FFMPEG="$(command -v ffmpeg || true)"
[ -n "$FFMPEG" ] || die "ffmpeg is not on PATH after install"
ok "ffmpeg: $("$FFMPEG" -hide_banner -version 2>/dev/null | head -1)"

MKV="$(command -v mkvmerge || true)"
[ -n "$MKV" ] || die "mkvmerge is not on PATH after install"
ok "mkvmerge: $("$MKV" --version 2>/dev/null | head -1)"

PY="$(command -v python3.13 || command -v python3 || true)"
[ -n "$PY" ] || die "python3 is not on PATH after install"
ok "python: $("$PY" --version 2>&1)"

# Python packages go in a venv, Homebrew's python refuses pip into the system
# (PEP 668). argostranslate and psutil only warn on failure.
head_ "Python packages"
VENV="$SUPPORT/venv"
mkdir -p "$SUPPORT"
if [ ! -x "$VENV/bin/python" ]; then
    say "creating a virtual environment at $VENV"
    run_ "$PY" -m venv "$VENV" || die "could not create the virtualenv"
fi
VPY="$VENV/bin/python"
run_ "$VPY" -m pip install pip==26.3.1 >/dev/null 2>&1 || true
# Pinned to the tested set. $pkg is left unquoted in the pip line so an
# entry holding several packages splits into separate arguments.
for pkg in "numpy==2.4.6" "scipy==1.18.1" "guessit==4.5.5 rebulk==6.0.4" \
           "psutil==7.2.2" \
           "argostranslate==1.11.0 ctranslate2==4.9.4 sentencepiece==0.2.3 stanza==1.10.1" \
           "pillow==13.0.0"; do
    say "installing $pkg"
    if ! run_ "$VPY" -m pip install --disable-pip-version-check $pkg; then
        case "$pkg" in
            argostranslate*) warn "argostranslate failed; subtitle translation will be unavailable" ;;
            psutil*)         warn "psutil failed; CPU capping and resource logging are reduced" ;;
            *)               die "$pkg is required and would not install" ;;
        esac
    fi
done
"$VPY" -c 'import numpy,scipy,guessit; print("imports ok")' \
    || die "the required packages do not import"
ok "packages installed"

# dovi_tool from the latest GitHub release. Without it Dolby Vision titles get
# skipped. A downloaded binary needs its quarantine flag cleared or
# Gatekeeper refuses it with an error that blames the wrong thing.
head_ "dovi_tool"
DOVI="$SUPPORT/bin/dovi_tool"
mkdir -p "$SUPPORT/bin"
# True only when $1 reports a version below 2.3.4.
dovi_old() {
    "$1" --version 2>/dev/null | awk '{
        split($2, p, ".")
        if ($2 != "") old = (p[1]*1000000 + p[2]*1000 + p[3] < 2003004)
    } END { exit !old }'
}
if [ -x "$DOVI" ] && ! dovi_old "$DOVI"; then
    ok "already present: $("$DOVI" --version 2>/dev/null)"
elif [ ! -x "$DOVI" ] && "$BREW" list --versions dovi_tool >/dev/null 2>&1; then
    DOVI="$(command -v dovi_tool)"
    if dovi_old "$DOVI"; then
        run_ "$BREW" upgrade dovi_tool || warn "dovi_tool did not upgrade cleanly"
    fi
    ok "installed via Homebrew"
else
    # An old copy is set aside first and put back if the update fails.
    DOVIBAK=""
    if [ -x "$DOVI" ]; then
        DOVIBAK="${DOVI}_$("$DOVI" --version 2>/dev/null | awk '{print $2}')"
        cp -p "$DOVI" "$DOVIBAK"
        say "updating dovi_tool; the old copy is kept as $DOVIBAK"
    fi
    say "fetching the universal macOS build from GitHub"
    URL="$(curl -fsSL https://api.github.com/repos/quietvoid/dovi_tool/releases/latest \
           | grep -o '"browser_download_url": *"[^"]*universal-macOS.zip"' \
           | head -1 | sed 's/.*"\(https[^"]*\)"/\1/')"
    if [ -z "$URL" ]; then
        warn "could not find a macOS dovi_tool build; Dolby Vision titles will be skipped"
    else
        TMPZ="$(mktemp -t dovi).zip"
        if curl -fL --progress-bar -o "$TMPZ" "$URL" \
           && unzip -o -q "$TMPZ" -d "$SUPPORT/bin"; then
            chmod +x "$SUPPORT/bin/dovi_tool" 2>/dev/null || true
            xattr -dr com.apple.quarantine "$SUPPORT/bin/dovi_tool" 2>/dev/null || true
            ok "installed: $("$SUPPORT/bin/dovi_tool" --version 2>/dev/null)"
        else
            warn "dovi_tool download failed; Dolby Vision titles will be skipped"
        fi
        rm -f "$TMPZ"
    fi
    if [ -n "$DOVIBAK" ] && { [ ! -x "$DOVI" ] || dovi_old "$DOVI" \
            || ! "$DOVI" --version >/dev/null 2>&1; }; then
        cp -p "$DOVIBAK" "$DOVI"
        warn "keeping the older dovi_tool"
    fi
fi

# Real-ESRGAN. The ncnn-vulkan repo's zips have no models, only the bundle on
# the main Real-ESRGAN repo has models/. Only counts as installed with the exe
# and models both there.
head_ "Real-ESRGAN (AI upscaler)"
SRDIR="$SUPPORT/realesrgan"
SREXE="$SRDIR/realesrgan-ncnn-vulkan"
if [ -x "$SREXE" ] && [ -d "$SRDIR/models" ]; then
    ok "already present with $(ls "$SRDIR/models"/*.param 2>/dev/null | wc -l | tr -d ' ') model files"
else
    say "fetching the macOS bundle (executable AND models)"
    URL="$(curl -fsSL 'https://api.github.com/repos/xinntao/Real-ESRGAN/releases?per_page=100' \
           | grep -o '"browser_download_url": *"[^"]*ncnn-vulkan[^"]*macos\.zip"' \
           | head -1 | sed 's/.*"\(https[^"]*\)"/\1/')"
    if [ -z "$URL" ]; then
        warn "no macOS Real-ESRGAN build found; upscales will use lanczos"
    else
        mkdir -p "$SRDIR"
        TMPZ="$(mktemp -t resr).zip"
        if curl -fL --progress-bar -o "$TMPZ" "$URL" \
           && unzip -o -q "$TMPZ" -d "$SRDIR"; then
            INNER="$(find "$SRDIR" -name 'realesrgan-ncnn-vulkan' -type f | head -1)"
            if [ -n "$INNER" ] && [ "$INNER" != "$SREXE" ]; then
                cp -R "$(dirname "$INNER")/." "$SRDIR/" 2>/dev/null || true
            fi
            chmod +x "$SREXE" 2>/dev/null || true
            xattr -dr com.apple.quarantine "$SRDIR" 2>/dev/null || true
            NMODELS="$(ls "$SRDIR/models"/*.param 2>/dev/null | wc -l | tr -d ' ')"
            if [ "${NMODELS:-0}" -gt 0 ]; then
                ok "installed with $NMODELS model files"
            else
                warn "installed WITHOUT models; upscales will use lanczos instead"
            fi
        else
            warn "Real-ESRGAN download failed; upscales will use lanczos"
        fi
        rm -f "$TMPZ"
    fi
fi

# Whisper model. Under 1 GB is a broken download and gets fetched again. You
# can skip this one.
head_ "Whisper speech model"
WDIR="$SUPPORT/whisper"
WMODEL="$WDIR/ggml-large-v3-turbo.bin"
mkdir -p "$WDIR"
if [ -f "$WMODEL" ] && [ "$(stat -f%z "$WMODEL" 2>/dev/null || echo 0)" -gt 1000000000 ]; then
    ok "already present ($(( $(stat -f%z "$WMODEL") / 1073741824 )) GB)"
else
    say "about 1.5 GB, downloaded once. This is the slow step."
    printf '    Download it now? Subtitles are generated only for files\n'
    printf '    that have none. [Y/n] '
    read -r reply
    case "$reply" in
        [nN]*) say "skipped" ;;
        *)
            DL_OK=1      # a cut-off file can still be over 1 GB (0.319)
            curl -fL --progress-bar -o "$WMODEL" \
              "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin" \
              || { warn "whisper model download failed"; DL_OK=0; }
            SZ="$(stat -f%z "$WMODEL" 2>/dev/null || echo 0)"
            if [ "$DL_OK" = 0 ] || [ "$SZ" -lt 1000000000 ]; then
                warn "the download looks truncated; removing it"
                rm -f "$WMODEL"
            else
                ok "installed ($((SZ / 1073741824)) GB)"
            fi
            ;;
    esac
fi

# Pipeline files always copy over, seed files only if missing. Then the
# input and output folders (AV1_INPUT and AV1_OUTPUT override) and the GUI
# launcher.
head_ "Installing the pipeline"
mkdir -p "$DEST"
for f in $PIPELINE_FILES $UNIX_FILES; do
    cp "$PAYLOAD_DIR/$f" "$DEST/$f" && say "$(printf '%-28s' "$f") copied"
done
for f in $SEED_FILES; do
    if [ -f "$DEST/$f" ]; then
        say "$(printf '%-28s' "$f") kept (already there)"
    elif [ -f "$PAYLOAD_DIR/$f" ]; then
        cp "$PAYLOAD_DIR/$f" "$DEST/$f" && say "$(printf '%-28s' "$f") copied"
    fi
done

INPUT="${AV1_INPUT:-$HOME/Movies/AV1Pipeline/Input}"
OUTPUT="${AV1_OUTPUT:-$HOME/Movies/AV1Pipeline/Output}"
mkdir -p "$INPUT" "$OUTPUT"

cat > "$DEST/av1pipeline" <<LAUNCHER
#!/bin/bash
# AV1 Pipeline launcher
exec "$VENV/bin/python" "$DEST/av1_pipeline_gui_v0_1.py" "\$@"
LAUNCHER
chmod +x "$DEST/av1pipeline"
ok "launcher: $DEST/av1pipeline"

# Config. An upgrade keeps the TMDB key already on this Mac, the template's is
# always blank and writing it over a working config used to stop every batch
# naming anything (0.285). Old config gets a timestamped backup.
head_ "Configuration"
CFG="$DEST/av1_pipeline_config.txt"
OLD_KEY=""
if [ -f "$CFG" ]; then
    OLD_KEY=$(/usr/bin/sed -nE 's/^[[:space:]]*tmdb_api_key[[:space:]]*=[[:space:]]*([^#[:space:]]*).*/\1/p' "$CFG" | head -n 1)
    cp "$CFG" "$CFG.backup-$(date +%Y%m%d-%H%M%S)"
    say "existing settings backed up"
fi
cp "$PAYLOAD_DIR/av1_pipeline_config.txt" "$CFG"

set_key() {
    if grep -qE "^[[:space:]]*$1[[:space:]]*=" "$CFG"; then
        /usr/bin/sed -i '' -E "s|^[[:space:]]*$1[[:space:]]*=.*|$1 = $2|" "$CFG"
    else
        printf '%s = %s\n' "$1" "$2" >> "$CFG"
    fi
}

set_key src "$INPUT"
set_key dst "$OUTPUT"
# encoder has to be auto, a Mac has no NVENC and nvenc would abort the run.
# Profile is fixed to apple (0.312). Blank sr_tmp_dir lets the pipeline pick
# its own scratch disk (0.289).
set_key encoder auto
set_key hardware_profile apple
set_key hardware_detected "Mac $ARCH"
set_key sr_tmp_dir ""
set_key scratch_auto 1
set_key tmdb_api_key "$OLD_KEY"
if [ -n "$OLD_KEY" ]; then
    say "TMDB key    : kept the one already in the config"
else
    warn "No TMDB key: finished files keep their source names (no lookup, no renaming). Add one as tmdb_api_key in $CFG."
fi
set_key whisper_model_dir "$WDIR"
set_key ffmpeg_dir ""
set_key log_dir ""
ok "wrote $CFG"
say "source      : $INPUT"
say "destination : $OUTPUT"
say "encoder     : auto"

# Self test, then the per-stage GPU probe (README_macOS.md).
head_ "Self test"
# pipefail, or the answer is tail's and a failed test reads as passed (0.319)
if ( set -o pipefail
     run_ "$VPY" "$DEST/av1_pipeline_v0_1.py" --selftest | tail -3 ); then
    ok "self test passed"
else
    warn "the self test did not pass; read the lines above"
fi

head_ "GPU capability probe"
say "Testing each stage separately. Every one falls back on its own,"
say "so a stage the GPU cannot do does not stop the others using it."
say ""
PROBE_ARGS="--ffmpeg $FFMPEG"
[ -x "$SREXE" ] && PROBE_ARGS="$PROBE_ARGS --realesrgan $SREXE"
[ -f "$WMODEL" ] && PROBE_ARGS="$PROBE_ARGS --whisper-model $WMODEL"
"$VPY" "$DEST/av1_accel_macos.py" $PROBE_ARGS \
       --out "$SUPPORT/accel_report.json" 2>&1 | sed 's/^/    /'

printf '\n%s=== Done %s%s\n' "$B" "$(printf '=%.0s' $(seq 1 52))" "$R"
say "installed to : $DEST"
say "settings     : $CFG"
say "support data : $SUPPORT"
say ""
say "Start it with:  $DEST/av1pipeline"
if [ "$WARNINGS" -gt 0 ]; then
    printf '\n    %s%d warning(s) above.%s The pipeline will run; some\n' \
        "$YEL" "$WARNINGS" "$R"
    say "optional tool may be missing."
fi
printf '\n'
