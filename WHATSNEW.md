# What's new: how to start

**One command: `llm-launch`.** It starts the dashboard and opens it in your
browser. Keep that terminal open: closing it (or Ctrl-C) stops the dashboard
and any model it started. Command not found? Open a new terminal, or run
`source ~/.bashrc`. The old terminal menu is still there: `llm-launch --menu`.

**Pick a setup** in the dashboard and press Start. New, the first choice:
**Qwen 4 (recommended)** (faster, 262,144 tokens) and **Qwen 4 (lighter)**.
Open your apps first, then Start (it takes the free RAM), or switch on "Keep
8 GB of RAM free" under the setups (slower, but 8 GB stay free for your apps).
Also: **Fastest** (quick questions), **Strong** (everyday coding),
**Stronger** (harder jobs, much slower), **Strongest** (a 15.7 GB download;
it starts once tuning shows it fits this laptop), and **Uncensored (fast)**
and **Uncensored (strong)** (for what the others refuse).
Updates: llm-launch asks, or "Check for updates" in the dashboard.

**Tuning in the dashboard** ("Tune this laptop"): the Qwen 4 size for this
laptop, each setup's speed, the largest context. "Tune all setups" runs what
is not done yet; Stop stops it (a search goes on next time). No terminal needed.

**Code on a project:** an agent chat in the dashboard (on once in `lmdash-cli
setup`) or `llm-launch --attach` in your folder. "How the agent works": in
interactive it asks in the chat. New: after a change it checks edge cases once.

**Your phone:** in `lmdash-cli setup` choose Tailscale, open the https address
on the phone, then "Install app" (Android) or "Add to Home Screen" (iPhone).

**Hugging Face sign-in:** `llm-launch --hf-login` once; `--hf-logout` undoes it.
**If something breaks:** close the dashboard's terminal and run `llm-launch`
again, or `llm-launch --menu`. Send a screenshot of the terminal to get help.
"Help: how this works" in the dashboard shows its walkthrough again.
