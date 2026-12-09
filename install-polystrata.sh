#!/usr/bin/env bash
# EXPERIMENTAL: PolyStrata (github.com/simplexai-labs/PolyStrata, MIT), the engine the kit runs the mixture-of-experts
# models on (Qwen 4 35B-A3B, Qwen 3.6 35B-A3B, Ornith 1.5 35B-A3B, Gemma 4 26B-A4B, Inkling 2 Mini).
#     bash install-polystrata.sh           (setup.sh runs it with --from-setup; safe to run again: what is done is skipped)
#     bash install-polystrata.sh --check   only say whether this PC can run it (exit 0: yes, 3: no)
#     bash install-polystrata.sh --yes     no question (the dashboard's "Update PolyStrata" and a kit update run it so); an
#                                          older install is updated in place: its uv, Python and packages are kept
# Installs into ~/polystrata only (POLYSTRATA_HOME to change it); nothing needs sudo:
#   - PolyStrata's repository at v0.2.20-poly.12 (commit 461eeedf), the parts its server needs, checked out by that commit;
#   - its ready-made Linux engine of that release (strata-poly, CUDA 13), checked against the release's sha256;
#   - uv 0.13.7 (checked against its sha256), Python 3.12, and PolyStrata's packages with NVIDIA's CUDA 13 libraries:
#     every wheel pinned to its sha256 (polystrata/requirements.txt).
# About 0.6 GB to download, about 1 GB on disk. Needs git and NVIDIA driver 580 or newer (CUDA 13). The engine was built on
# Ubuntu 22.04 (glibc 2.35), so Pop!_OS 22.04 runs it.
set -uo pipefail
KIT=$(cd "$(dirname "$0")" && pwd)
P=${POLYSTRATA_HOME:-$HOME/polystrata}
FROM_SETUP=0; [ "${1:-}" = "--from-setup" ] && FROM_SETUP=1
YES=0; [ "${1:-}" = "--yes" ] && YES=1
REPO=https://github.com/simplexai-labs/PolyStrata
COMMIT=461eeedf3863208539302fe731624cfc2dbfd16e
ENGINE=strata-poly-linux-x64-cuda13-7c16e2d38bef8f3b.tar.gz
ENGINE_URL=$REPO/releases/download/v0.2.20-poly.12/$ENGINE
ENGINE_SHA=ab51d2677c1d518257a7ab624649d1370028f5e951fb27f3da0eebd3a3189e74
UV_VER=0.13.7
UV_SHA=c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83
STAMP="polystrata $COMMIT engine 7c16e2d38bef8f3b requirements $(sha256sum "$KIT/polystrata/requirements.txt" | cut -c1-16)"
say() { printf '\n\033[1m%s\033[0m\n' "$*"; }
[ "${1:-}" = "--stamp" ] && { echo "$STAMP"; exit 0; }      # what an up-to-date install's INSTALLED says (llm-launch's check)

# whether this PC can run the engine: prints what is missing, returns 0 (yes) or 3 (no)
check() {
    local ok=0 drv
    drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | grep -oE '^[0-9]+(\.[0-9]+)*' | head -1)
    if [ -z "$drv" ] || [ "${drv%%.*}" -lt 580 ]; then
        echo "   The NVIDIA driver is ${drv:-not found}; PolyStrata's engine needs 580 or newer (CUDA 13). See README.md, step 2."
        ok=3
    fi
    command -v git >/dev/null || { echo "   git is needed:  sudo apt install git"; ok=3; }
    return $ok
}

if [ "${1:-}" = "--check" ]; then
    if check; then echo "   This PC can run PolyStrata's engine."; exit 0; fi
    exit 3
fi
if [ -f "$P/INSTALLED" ] && [ "$(cat "$P/INSTALLED")" = "$STAMP" ] && [ -x "$P/venv/bin/python" ] && [ -x "$P/engine/strata-poly" ]; then
    echo "   PolyStrata is already installed: $P"; exit 0
fi
if [ -f "$P/INSTALLED" ] && [ -x "$P/venv/bin/python" ]; then     # an older version: updated in place (12-08)
    echo "   PolyStrata needs an update (the kit now runs v0.2.20-poly.12): about 0.1 GB to download; its Python and packages in $P are kept."
else
    echo "   PolyStrata runs the mixture-of-experts models (experimental). About 0.6 GB to download, about 1 GB on disk, into $P."
fi
if ! out=$(check); then
    echo "$out"
    echo "   Skipped: those models cannot run here until that is fixed. Everything else works without it."
    [ "$FROM_SETUP" = 1 ] && exit 0
    exit 3
fi
a=""; [ "$YES" = 1 ] || read -r -p "   Install it? [Y/n] " a
[[ -z "$a" || "$a" =~ ^[Yy] ]] || { echo "   skipped (later:  bash $0)"; exit 0; }
free=$(df -Pk "$HOME" | awk 'NR == 2 {print $4}')
[ "${free:-0}" -gt $((3 * 1024 * 1024)) ] || { echo "   about 3 GB of free disk is needed while installing ($((free / 1024 / 1024)) GB free)"; exit 1; }
set -e
mkdir -p "$P"
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT

say "1. uv $UV_VER"
if [ ! -x "$P/uv/uv" ] || ! "$P/uv/uv" --version | grep -q " $UV_VER"; then
    curl -fL --progress-bar --retry 3 -o "$T/uv.tar.gz" "https://github.com/astral-sh/uv/releases/download/$UV_VER/uv-x86_64-unknown-linux-gnu.tar.gz"
    echo "$UV_SHA  $T/uv.tar.gz" | sha256sum -c --quiet || { echo "   checksum mismatch: uv not installed"; exit 1; }
    mkdir -p "$P/uv" && tar xzf "$T/uv.tar.gz" -C "$P/uv" --strip-components=1
fi
UV=$P/uv/uv
export UV_CACHE_DIR=$P/uv-cache UV_PYTHON_INSTALL_DIR=$P/python UV_NO_CONFIG=1

say "2. Python 3.12 and PolyStrata's packages, with NVIDIA's CUDA 13 libraries (each checked against its sha256)"
"$UV" python install 3.12
[ -x "$P/venv/bin/python" ] || "$UV" venv --python 3.12 "$P/venv"
"$UV" pip install --python "$P/venv/bin/python" --require-hashes --no-deps -r "$KIT/polystrata/requirements.txt"

say "3. PolyStrata at commit ${COMMIT:0:9} (v0.2.20-poly.12)"
if [ ! -d "$P/PolyStrata/.git" ]; then
    GIT_TERMINAL_PROMPT=0 git clone --quiet --filter=blob:none --no-checkout "$REPO" "$P/PolyStrata"
fi
git -C "$P/PolyStrata" sparse-checkout set --no-cone /terminal/ /engine/third_party/strata-gguf-py/
GIT_TERMINAL_PROMPT=0 git -C "$P/PolyStrata" fetch --quiet origin "$COMMIT" 2>/dev/null || true
git -C "$P/PolyStrata" -c advice.detachedHead=false checkout --quiet "$COMMIT"
[ "$(git -C "$P/PolyStrata" rev-parse HEAD)" = "$COMMIT" ] || { echo "   PolyStrata is not at $COMMIT"; exit 1; }

say "4. Its engine (strata-poly, CUDA 13)"
curl -fL --progress-bar --retry 3 -o "$T/$ENGINE" "$ENGINE_URL"
echo "$ENGINE_SHA  $T/$ENGINE" | sha256sum -c --quiet || { echo "   checksum mismatch: the engine is not installed"; exit 1; }
rm -rf "$P/engine" && mkdir -p "$P/engine" && tar xzf "$T/$ENGINE" -C "$P/engine"

say "5. Check"
"$P/venv/bin/python" -I -c 'import sys, pathlib
sp = [pathlib.Path(p) for p in sys.path if p.endswith("site-packages")]
print(":".join(sorted({str(h.parent) for s in sp if (s / "nvidia").is_dir() for pat in ("libcublas.so.13*", "libcudart.so.13*") for h in (s / "nvidia").rglob(pat)})))' > "$P/lib_dirs.txt"
LIBS=$(cat "$P/lib_dirs.txt")
[ -n "$LIBS" ] || { echo "   NVIDIA's CUDA 13 libraries were not found in $P/venv"; exit 1; }
# the engine loads (its help text needs no GPU and no model), and the server's code imports with these packages
help=$(LD_LIBRARY_PATH=$LIBS CUDA_VISIBLE_DEVICES="" "$P/engine/strata-poly" --help 2>&1 || true)
case "$help" in *"usage: strata-poly"*) ;; *) echo "   the engine does not start:"; echo "$help" | tail -5; exit 1 ;; esac
(cd "$P/PolyStrata/terminal" && "$P/venv/bin/python" -c "import serve.server") || { echo "   PolyStrata's server does not load"; exit 1; }
"$UV" cache clean --quiet || true
echo "$STAMP" > "$P/INSTALLED"
echo "   installed: $P. The launcher now runs the mixture-of-experts models on it (get one with d at its model menu)."
