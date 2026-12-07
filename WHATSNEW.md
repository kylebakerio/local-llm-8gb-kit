# What's new: how to start

**One command: `llm-launch`.** It starts the dashboard and opens it in your
browser. Keep that terminal open: closing it (or Ctrl-C) stops the dashboard
and any model it started. Command not found? Open a new terminal, or run
`source ~/.bashrc`. The old terminal menu is still there: `llm-launch --menu`.

**Pick a setup** in the dashboard's left panel and press Start:
- **Fastest**: quick questions and small edits. Answers soonest, solves least.
- **Strong**: the everyday choice for coding. A bit slower, solves more.
- **Stronger**: harder jobs. It thinks a lot more, so tasks take much longer.
- **Strongest**: a bigger model (a 15.7 GB download, from its card). It starts
  once tuning shows it fits this laptop: download it, then run tuning.
- **Uncensored (fast)** and **Uncensored (strong)**: for requests the others
  refuse; otherwise like Strong and Stronger.

**Tuning** measures each setup's speed on this laptop: press "Tune all setups"
in the "Tune this laptop" box. A few minutes per setup; the GPU is busy then.

**Updates** come through this kit: llm-launch asks at each start, or press
"Check for updates" in the dashboard's Updates box.

**Hugging Face sign-in (new):** run `llm-launch --hf-login` once and paste a
token from https://huggingface.co/settings/tokens (free account; "Create
token", type "Read"). Model downloads then go with your account instead of
anonymously. To sign out: `llm-launch --hf-logout`.

**Code on a project:** start a setup, then in a second terminal go to your
project folder (for example `cd ~/code/myproject`) and run
`llm-launch --attach`. That opens opencode on the running model.

**If something breaks:** close the dashboard's terminal and run `llm-launch`
again. Still broken? `llm-launch --menu` runs a model without the dashboard.
Send a screenshot of the terminal to get help.

"Help: how this works" in the dashboard shows its walkthrough again.
