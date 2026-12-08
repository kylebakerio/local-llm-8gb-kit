# What's new: how to start

**One command: `llm-launch`.** It starts the dashboard and opens it in your
browser. Keep that terminal open: closing it (or Ctrl-C) stops the dashboard
and any model it started. Command not found? Open a new terminal, or run
`source ~/.bashrc`. The old terminal menu is still there: `llm-launch --menu`.

**Pick a setup** in the dashboard and press Start: **Fastest** (quick
questions), **Strong** (everyday coding), **Stronger** (harder jobs, much
slower), **Strongest** (a 15.7 GB download; it starts once tuning shows it
fits this laptop), **Uncensored (fast)** and **Uncensored (strong)** (for
what the others refuse). "Tune all setups" measures their speed here.
Updates: llm-launch asks at each start, or press "Check for updates".

**Hugging Face sign-in:** run `llm-launch --hf-login` once (a free "Read"
token from https://huggingface.co/settings/tokens); `--hf-logout` undoes it.

**Code on a project:** start a setup, then in your project folder run
`llm-launch --attach` (it finds the running setup by itself). Or use an
agent chat in the dashboard (turn them on once in `lldash-cli setup`): Enter
sends, a message typed while it works waits its turn (edit or delete it
until then), and Stop or Esc stops it.

**New: your phone.** In `lldash-cli setup` choose Tailscale: the dashboard
gets an https address on your own devices. Open it on the phone, then
"Install app" (Android, Chrome) or Share, "Add to Home Screen" (iPhone).

**If something breaks:** close the dashboard's terminal and run `llm-launch`
again. Still broken? `llm-launch --menu` runs a model without the dashboard.
Send a screenshot of the terminal to get help. "Help: how this works" in the
dashboard shows its walkthrough again.
