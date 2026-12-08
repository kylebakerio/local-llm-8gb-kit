#!/usr/bin/env bash
# Optional: install LM-Dash (a web dashboard for starting and stopping models, plus its terminal client) into ~/llm-lab.
#     bash install-lmdash.sh            (--update: no questions and no closing notes; the dashboard's own update runs it)
#     bash install-lmdash.sh --path-only   (only puts ~/.local/bin on the PATH, and the commands' new names beside the old;
#                                           every kit update runs it)
# 2026-12-08: the dashboard is LM-Dash now (it was LL-Dash). install-lldash.sh is a link to this file (an llm-launch from
# before the rename runs it by that name and reads its BUNDLE= line); lmdash and lmdash-cli are the commands, and the old
# lldash and lldash-cli stay, doing the same; LMDASH_HOME, else the old LLDASH_HOME, names the folder.
# Downloads the dashboard bundle from this repo's GitHub release (checked against its sha256), installs its Node packages,
# writes its config (the dashboard listens on 127.0.0.1:3000 only) and one launch profile per tested model it finds.
# Needs Node.js 18 or newer (Pop 22.04's own is too old; this script says how to get one), python3, and setup.sh done first.
set -euo pipefail
UPDATE=0; [ "${1:-}" = "--update" ] && UPDATE=1
KIT=$(cd "$(dirname "$0")" && pwd)
LAB=${LMDASH_HOME:-${LLDASH_HOME:-$HOME/llm-lab}}
REL=lmdash-20261208e
BUNDLE=lmdash-dashboard-20261208e.tar.gz
SHA=0016729a0b745c474c2b7f37032403556844292855c563746fe9b9f0c98d30f0
say() { printf '\n\033[1m%s\033[0m\n' "$*"; }

# ~/.local/bin on the PATH (Kyle 12-04): lmdash, lmdash-cli and llm-launch live there. One marked block at the end of
# ~/.profile (logins) and ~/.bashrc (each new terminal), written once; $HOME stays for the shell to expand, and the block
# adds the folder only when it is not on the PATH yet, so sourcing a file again changes nothing. Every kit update runs
# this too (llm-launch: --path-only), since an update that keeps the same dashboard does not run the installer.
PATH_MARK='# >>> local-llm-8gb-kit: ~/.local/bin on the PATH (lmdash, lmdash-cli, llm-launch) >>>'
OLD_PATH_MARK='# >>> local-llm-8gb-kit: ~/.local/bin on the PATH (lldash, lldash-cli, llm-launch) >>>'   # before 12-08: the same block
local_bin_on_path() {
    local f
    for f in "$HOME/.profile" "$HOME/.bashrc"; do
        grep -qxF -e "$PATH_MARK" -e "$OLD_PATH_MARK" "$f" 2>/dev/null && continue
        printf '\n%s\n%s\n%s\n' "$PATH_MARK" \
            'case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) PATH="$HOME/.local/bin:$PATH"; export PATH ;; esac' \
            '# <<< local-llm-8gb-kit <<<' >> "$f"
    done
}
path_note() {      # this terminal does not have it yet
    case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) say "To use lmdash, lmdash-cli and llm-launch: open a new terminal or run: source ~/.bashrc" ;; esac
}
# The commands in ~/.local/bin: lmdash and lmdash-cli, and their names before the rename (lldash, lldash-cli), the same.
write_commands() {
    local n
    mkdir -p "$HOME/.local/bin"
    for n in lmdash lldash; do
        cat > "$HOME/.local/bin/$n" <<EOF
#!/usr/bin/env bash
# LM-Dash: the dashboard at http://127.0.0.1:3000 (Ctrl-C stops it, and any model it started)
cd "$LAB/dashboard" && exec node server4.js "\$@"
EOF
    done
    for n in lmdash-cli lldash-cli; do
        cat > "$HOME/.local/bin/$n" <<EOF
#!/usr/bin/env bash
# LM-Dash's terminal UI and commands (lmdash-cli start <profile>, lmdash-cli stop, lmdash-cli profile list)
exec node "$LAB/dashboard/dash-cli/cli.js" "\$@"
EOF
    done
    cat > "$HOME/.local/bin/llm-launch" <<EOF
#!/usr/bin/env bash
exec python3 "$KIT/llm-launch.py" "\$@"
EOF
    chmod +x "$HOME/.local/bin/lmdash" "$HOME/.local/bin/lmdash-cli" "$HOME/.local/bin/lldash" "$HOME/.local/bin/lldash-cli" "$HOME/.local/bin/llm-launch"
}
# --path-only (every kit update): with a dashboard installed, the new names too, so lmdash / lmdash-cli work even when
# this update keeps the same dashboard bundle
if [ "${1:-}" = "--path-only" ]; then
    [ -f "$LAB/dashboard/server4.js" ] && [ -f "$HOME/.local/bin/llm-launch" ] && write_commands
    local_bin_on_path; path_note; exit 0
fi

if ! command -v node >/dev/null || [ "$(node -p 'process.versions.node.split(".")[0]')" -lt 18 ]; then
    say "Node.js 18 or newer is needed (found: $(node --version 2>/dev/null || echo none)). Install Node 20 with nvm, then run this again:"
    echo '  curl -fsSL https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.3/install.sh | bash'
    echo '  source ~/.bashrc && nvm install 20'
    exit 1
fi
command -v python3 >/dev/null || { echo "python3 is needed"; exit 1; }

say "Getting the dashboard ($BUNDLE)"
mkdir -p "$LAB/logs"
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
curl -fL --progress-bar -o "$T/$BUNDLE" "https://github.com/kylebakerio/local-llm-8gb-kit/releases/download/$REL/$BUNDLE"
echo "$SHA  $T/$BUNDLE" | sha256sum -c --quiet || { echo "checksum mismatch: not installed"; exit 1; }
tar xzf "$T/$BUNDLE" -C "$T"

say "Installing it in $LAB/dashboard"
keep=""; [ -f "$LAB/dashboard/dashboard.config.json" ] && keep=$(cat "$LAB/dashboard/dashboard.config.json")
mkdir -p "$LAB/dashboard"
cp -a "$T/dashboard/." "$LAB/dashboard/"
[ -n "$keep" ] && printf '%s\n' "$keep" > "$LAB/dashboard/dashboard.config.json"
(cd "$LAB/dashboard" && npm install --omit=dev --no-audit --no-fund) || { echo "npm failed. If it was building better-sqlite3: sudo apt install build-essential python3, then run this again."; exit 1; }
(cd "$LAB/dashboard/dash-cli" && npm install --omit=dev --no-audit --no-fund)
echo "$BUNDLE" > "$LAB/dashboard/BUNDLE"          # which bundle is installed (llm-launch compares it with the one above)

say "Config and launch profiles"
python3 "$KIT/make-profiles.py" --lab "$LAB"

write_commands
local_bin_on_path

[ "$UPDATE" = 1 ] && { say "Dashboard updated ($BUNDLE): restart it to use it."; path_note; exit 0; }
say "Done."
cat <<EOF
  llm-launch                  start the dashboard and open it in the browser (http://127.0.0.1:3000): the saved configs
                              (Fastest, Strong, Stronger, Strongest, Uncensored), tuning, updates; llm-launch --menu is
                              the old terminal menu
  lmdash                      the dashboard alone, then open http://127.0.0.1:3000
  lmdash-cli launch           the launcher's questions in the terminal: a model, its context, its thinking level, how
                              the agent works; then opencode on it, and "Stop the model server?" after
  lmdash-cli start bonsai2.5-27b-97k   start a profile (name or unique start of it), wait until ready; lmdash-cli stop
  lmdash-cli profile list     the launch profiles
  lmdash-cli setup            a password, use from your phone or another computer (Tailscale or Cloudflare), agent chats
                              (or open http://127.0.0.1:3000/setup on this computer); guide: $LAB/dashboard/docs/REMOTE-ACCESS-AND-AGENTS.md
  llm-launch --attach         open opencode on the model the dashboard is serving (same opencode setup as llm-launch)
  llm-launch --menu           the terminal menu on its own, no dashboard needed
(lldash and lldash-cli, the names before LM-Dash, still work the same.)
After downloading another model: python3 $KIT/make-profiles.py   (adds its profile)
New here? $KIT/WHATSNEW.md says how to start (llm-launch shows it once, too).
EOF
path_note
