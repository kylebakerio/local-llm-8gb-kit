# What's new: how to start

**One command: `llm-launch`.** It starts the dashboard and opens it in your
browser. Keep that terminal open: closing it (or Ctrl-C) stops the dashboard
and any model it started. Command not found? Open a new terminal, or run
`source ~/.bashrc`. The old terminal menu is still there: `llm-launch --menu`.

**Pick a setup** in the dashboard and press Start. New, the first choice:
**Qwen 4 (recommended)** (faster, more context) and **Qwen 4 (lighter)**.
Open the apps you will use first, then press Start: it takes the RAM free.
Also: **Fastest** (quick questions), **Strong** (everyday coding),
**Stronger** (harder jobs, much slower), **Strongest** (a 15.7 GB download;
it starts once tuning shows it fits this laptop), and **Uncensored (fast)**
and **Uncensored (strong)** (for what the others refuse).
Updates: llm-launch asks, or "Check for updates" in the dashboard.

**New: tuning in the dashboard** ("Tune this laptop"): which Qwen 4 size
suits this laptop, each setup's speed, and the largest context, each with the
most time it can take. "Tune all setups" runs what is not done yet; Stop
stops it, and a stopped search goes on next time. No terminal needed.

**Code on a project:** use an agent chat in the dashboard (turn them on once
in `lldash-cli setup`), or `llm-launch --attach` in your project folder. Pick
"How the agent works": in interactive it asks its questions right in the chat.

**Your phone:** in `lldash-cli setup` choose Tailscale, open the https address
on the phone, then "Install app" (Android) or "Add to Home Screen" (iPhone).

**Hugging Face sign-in:** `llm-launch --hf-login` once; `--hf-logout` undoes it.
**If something breaks:** close the dashboard's terminal and run `llm-launch`
again, or `llm-launch --menu`. Send a screenshot of the terminal to get help.
"Help: how this works" in the dashboard shows its walkthrough again.
