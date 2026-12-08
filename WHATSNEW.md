# What's new: how to start

**One command: `llm-launch`.** It starts the dashboard and opens it in your
browser. Keep that terminal open: closing it (or Ctrl-C) stops the dashboard
and any model it started. Command not found? Open a new terminal, or run
`source ~/.bashrc`. The old terminal menu is still there: `llm-launch --menu`.

**Pick a setup** in the dashboard and press Start. New, the first choice:
**Qwen 4 (recommended)** (faster, more context) and **Qwen 4 (lighter)**.
Also: **Fastest** (quick questions), **Strong** (everyday coding),
**Stronger** (harder jobs, much slower), **Strongest** (a 15.7 GB download;
it starts once tuning shows it fits this laptop), and **Uncensored (fast)**
and **Uncensored (strong)** (for what the others refuse). "Tune all setups"
measures their speed here. Updates: llm-launch asks, or "Check for updates".

**Code on a project:** start a setup, then run `llm-launch --attach` in your
project folder, or use an agent chat in the dashboard (turn them on once in
`lldash-cli setup`). Enter sends; Stop or Esc stops it. Several chats can stay
open: switch between them above the chat. `lldash-cli` has the same chats.

**New: how the agent works with you,** in the dashboard too: pick it in the
agent chat's settings ("How the agent works"), as llm-launch asks. Autonomous
works on its own; in interactive it asks its questions right in the chat:
click an answer or type one. In `lldash-cli` it is `/mode`.

**Your phone:** in `lldash-cli setup` choose Tailscale, open the https address
on the phone, then "Install app" (Android) or "Add to Home Screen" (iPhone).

**Hugging Face sign-in:** `llm-launch --hf-login` once; `--hf-logout` undoes it.
**If something breaks:** close the dashboard's terminal and run `llm-launch`
again, or `llm-launch --menu`. Send a screenshot of the terminal to get help.
"Help: how this works" in the dashboard shows its walkthrough again.
