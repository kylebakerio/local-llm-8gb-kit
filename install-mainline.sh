#!/usr/bin/env bash
# The mainline llama.cpp engine, for the models PrismML's build cannot run (Inkling 2 Mini), into ~/llama-mainline.
#     bash install-mainline.sh             check this system, ask, install (setup.sh runs it with --from-setup)
#     bash install-mainline.sh --check     only say whether this system can run it (exit 0: yes, 3: no)
# llama.cpp b12774 is the build of release v1.1.0 (2026-11-26; that tag points at b12774's commit). It has Inkling 2
# (inkling2_loop, with the #32704 fix) and DSpark drafting (#32218). Its Linux CUDA build comes in two parts, unpacked into
# one folder (the libraries load from their own folder): the programs, and the CUDA runtime they link against. Both are
# checked against their published sha256. It was built on Ubuntu 24.04, so it needs glibc 2.38 or newer and a libstdc++
# with GLIBCXX_3.4.32 (GCC 13), plus NVIDIA driver 570 or newer (CUDA 12.8). Pop!_OS 22.04 has glibc 2.35: there this
# says so and installs nothing. Nothing here needs sudo.
set -uo pipefail
TAG=b12774
REL=https://github.com/ggml-org/llama.cpp/releases/download/$TAG
ASSETS=(
    "llama-$TAG-bin-ubuntu-cuda-12.8-x64.tar.gz 0b21de91989e04e7cca05a320b1c075046ce427b59256ba51038df61e52bd5fe"
    "cudart-llama-$TAG-bin-ubuntu-cuda-12.8-x64.tar.gz b8fd3ce0bf1a3f437bcd2b2df81e635828d58f3c9f0606faddbe813d56589590"
)
M=${LLAMA_MAINLINE_HOME:-$HOME/llama-mainline}
FROM_SETUP=0; [ "${1:-}" = "--from-setup" ] && FROM_SETUP=1
B=$(tput bold 2>/dev/null || true); N=$(tput sgr0 2>/dev/null || true)

libstdcxx() {   # the system's libstdc++.so.6 (LIBSTDCXX overrides)
    [ -n "${LIBSTDCXX:-}" ] && { echo "$LIBSTDCXX"; return; }
    local p; p=$(ldconfig -p 2>/dev/null | awk '/libstdc\+\+\.so\.6 .*x86-64/ {print $NF; exit}')
    echo "${p:-/usr/lib/x86_64-linux-gnu/libstdc++.so.6}"
}

# whether this system can run the build: prints what is missing, returns 0 (yes) or 3 (no)
check() {
    local ok=0 v drv lib
    v=$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}')
    if [ -z "$v" ] || [ "$(printf '%s\n2.38\n' "$v" | sort -V | head -1)" != "2.38" ]; then
        echo "   This system has glibc ${v:-unknown}; the mainline llama.cpp build needs 2.38 or newer (Ubuntu / Pop!_OS 24.04 or newer)."
        ok=3
    fi
    lib=$(libstdcxx)
    if ! grep -qa "GLIBCXX_3.4.32" "$lib" 2>/dev/null; then
        echo "   Its C++ library ($lib) is older than the build needs (GLIBCXX_3.4.32, from GCC 13)."
        ok=3
    fi
    drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | grep -oE '^[0-9]+(\.[0-9]+)*' | head -1)
    if [ -z "$drv" ] || [ "${drv%%.*}" -lt 570 ]; then
        echo "   The NVIDIA driver is ${drv:-not found}; the build needs 570 or newer (CUDA 12.8)."
        ok=3
    fi
    return $ok
}

installed() { [ "$(cat "$M/INSTALLED" 2>/dev/null)" = "$TAG" ] && [ -x "$M/llama-server" ]; }

if [ "${1:-}" = "--check" ]; then
    if check; then echo "   This system can run the mainline llama.cpp build $TAG."; exit 0; fi
    exit 3
fi

if installed; then echo "   already installed: $M ($TAG)"; exit 0; fi
echo "   Mainline llama.cpp runs Inkling 2 Mini, which PrismML's build cannot. About 0.8 GB to download, 1.3 GB on disk, into $M."
if ! out=$(check); then
    echo "$out"
    echo "   ${B}Skipped:${N} Inkling 2 Mini cannot run on this system yet (README.md, Inkling 2 Mini). Everything else works without it."
    [ "$FROM_SETUP" = 1 ] && exit 0
    exit 3
fi
read -r -p "   Install it? [Y/n] " a
[[ -z "$a" || "$a" =~ ^[Yy] ]] || { echo "   skipped (later:  bash $0)"; exit 0; }

dl="$M.download"; new="$M.new"
mkdir -p "$dl"
for x in "${ASSETS[@]}"; do
    f=${x% *}; sha=${x#* }
    if ! echo "$sha  $dl/$f" | sha256sum -c --quiet 2>/dev/null; then
        echo "   downloading $f"
        curl -fL --progress-bar --retry 3 -C - -o "$dl/$f.part" "$REL/$f" || { echo "   download failed; run this again"; exit 1; }
        if echo "$sha  $dl/$f.part" | sha256sum -c --quiet; then mv "$dl/$f.part" "$dl/$f"
        else echo "   checksum mismatch: $f (deleted; run this again)"; rm -f "$dl/$f.part"; exit 1; fi
    fi
done
rm -rf "$new" && mkdir -p "$new"
for x in "${ASSETS[@]}"; do tar xzf "$dl/${x% *}" -C "$new" --strip-components=1 || { echo "   could not unpack ${x% *}"; exit 1; }; done
# the real test: the server starts and finds the NVIDIA GPU through the CUDA runtime next to it
if ! "$new/llama-server" --list-devices 2>&1 | grep -q "CUDA0"; then
    echo "   The installed llama-server does not start or does not see the NVIDIA GPU:"
    "$new/llama-server" --list-devices 2>&1 | tail -5 | sed 's/^/      /'
    exit 1
fi
rm -rf "$M" && mv "$new" "$M" && echo "$TAG" > "$M/INSTALLED" && rm -rf "$dl"
echo "   installed: $M ($("$M/llama-server" --version 2>&1 | grep -m1 version))"
