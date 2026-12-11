# Local coding models on an 8 GB RTX 3070 Laptop (ThinkPad P1 Gen 4, Pop!_OS 22.04)

This sets up local coding models the way they were tested for this machine:
- **llama.cpp** (PrismML's build, which runs the Ternary Bonsai models) serves the model on the GPU.
- **opencode** is the coding agent.
- **`llm-launch.py`** ties them together:
  1. It asks which model to run.
  2. It asks whether to use MTP, where images go, and how much context.
  3. It starts the model server.
  4. It opens opencode on that model.

Every number below was measured on a GPU of the same generation (Ampere) as the 3070 Laptop. That GPU was held to the memory the laptop's 8 GB card has free. Since 11-27 that limit is calibrated to the laptop itself: its display runs on the Intel GPU, and `llm-tune` on the laptop measured the same fit as the lab's limit.

**New here, or just updated? Start with [What's new: how to start](WHATSNEW.md)** (one screen; `llm-launch` shows it once).

## What changed in this update

- **Dashboard update (2026-12-11 bundle, `lmdash-20261211`):** stacked switcher chips (Chatbot + L/G/C badges and live reading/thinking/working states), answering-button model/cards popup, saved Chatbot sessions, phone PWA safe-area and visualViewport height fixes, page-refresh chat & stream reconnect, and a markdown fix so single tildes in prose (`~10`, `~/path`) no longer turn into strikethroughs (double tildes `~~like this~~` still strike through).
- **Qwen 4 defaults to 131,072 tokens of context again** (it was 262,144), in the launcher and in the dashboard's two Qwen 4 setups. In the lab's 8 GB context-length tests across 7 coding problems, 131,072 ran faster and solved at least as many problems as 262,144 and 327,680 (3/7 vs 2/7 and 2/7; more tests are running). Larger contexts stay a choice: up to 327,680 (or the largest tuning finds here) with *Use up to ... tokens?* in the launcher, or in a setup's Advanced settings in the dashboard.
- **Dashboard chat & mobile/PWA update (2026-12-10 bundle):**
  - **Collapsible composer & cog settings menu:** single-line composer that expands as you type, attached settings drawer with Thinking/Effort levels, web-calls toggle, backend-specific model pickers (for Claude Code and Gemini), and sticky Save.
  - **Sessions survive reloads and PWA restarts:** agent chats owned by this browser automatically come back into the left sidebar after a page refresh, mobile PWA kill, or dashboard restart; remembered devices stay signed in for 30 days (with a one-tap *Forget this device* button).
  - **Drafts kept in localStorage:** unsent text in the message box is saved per conversation and restored if the browser or PWA reloads.
  - **Click-to-rename, + New tab & parallel sessions:** click the active session tab to rename it, tap *+ New* right in the session tab bar to open a new session tab, and run multiple Claude/Gemini chats in parallel across different models (and switch models mid-chat from the cog menu).
  - **Live quota countdown & end time:** when a cloud agent hits a usage/quota limit, the error banner shows a live second-by-second reset countdown and the reset time (transitioning automatically when the window ends).
  - **Inline Run button on shell code blocks:** shell commands shown in agent replies include a two-tap *Run* button (with inline confirmation, live exit status/output, *Send output*, and clean handling for dashboard restarts) plus *Copy* on every code block.
  - **Auto-updating page & phone ergonomics:** 44px touch targets, in-page confirm dialogs (no browser popups), automatic reload when a newer dashboard version is installed (or a Reload banner when holding a draft), and bounded process reads so a busy model server cannot freeze the dashboard.
- **Qwen 4 gets the better n-gram table (Q8_0).** Qwen 4 reads a large n-gram table (its second file) from the SSD as it writes. The sizes come with an IQ4_NL table; the Q8_0 one is as good as the full-precision table in Unsloth's measurements (about 6% closer than IQ4_NL) and takes no more RAM, only disk: 21.8 GB in place of 11.5 GB. New Qwen 4 downloads get it. If Qwen 4 is already here, the dashboard asks above the setups (*Update Qwen 4's n-gram table (Q8_0)*, 21.8 GB) and the terminal has `llm-launch --qwen4-table`; afterwards Qwen 4's measurements here are cleared so tuning measures it again.
- **The dashboard asks, then installs.** When a part of the kit needs an update or an install (PolyStrata, llama.cpp, opencode, the EXL3 engine, or an engine a later update adds), the dashboard asks above the setups, for example *Update PolyStrata* (about 0.1 GB), and one press downloads and installs it, with its progress. No terminal command is needed (in a terminal, `llm-launch` asks the same).
- **One update brings everything up to date.** After a kit update (the dashboard's *Update now*, or `llm-launch --update`), every part the kit pins that is out of date -- the llama.cpp build, opencode, PolyStrata, the EXL3 engine where you installed it -- is updated by `setup.sh --no-launch --yes` (no questions; asked first in a terminal). The task driver and plugins come by their sha256 at each start, and a newer dashboard is installed. A launcher start checks the same and offers it.
- **Ornith 1.5 is obsolete:** it is no longer in the download menu or the setups. A file of it found here is shown as obsolete and not started; the launcher offers to delete it (no by default), or `llm-launch --delete-obsolete`.
- **If a model on PolyStrata says PolyStrata needs an update:** run `bash ~/local-llm-8gb-kit/install-polystrata.sh` in a terminal, or press *Update PolyStrata* in the dashboard's Updates box (about 0.1 GB; its Python and packages are kept). A kit update now does this by itself when the kit moves to a newer PolyStrata (asked first in a terminal; the dashboard's update just does it). Before, an older PolyStrata read as "not installed" after such an update.
- **Big downloads come in 8 streams at once:** about four times as fast in our test (9 MB/s instead of 2.2 for a 0.6 GB file), the same as Hugging Face's own `hf` tool; a stopped download still goes on where it was, and every file is still checked by its sha256. Signing in to Hugging Face does not change the speed: it avoids anonymous rate limits and opens models that need an account.
- **Sign in to Hugging Face from the dashboard.** Under the setups, beside their Download buttons: who is signed in and *Sign out*, or a hidden token field and *Sign in* (huggingface.co/settings/tokens, a *Read* token). It is the same sign-in as `llm-launch --hf-login`: the token is checked with huggingface.co and kept where the hf tool keeps its own (readable by you only); it is never shown again or sent anywhere else. `llm-launch --hf-logout` or *Sign out* forgets it.
- **Images are off by default on this laptop.** A model that can read images (Bonsai 2.5 27B and Bonsai 2 9B, with their image file next to them) now starts without it: more room for context. `llm-launch --images on` loads it again (then asked: on the CPU or the GPU); in the dashboard, the launcher's *Images* switch starts off here and turns it on for one launch.
- **Task driver v4.4c: the model proposes easy improvements, and a summary no longer sends it off on its own.** After the edge-case question (v4.4b, below), a request that changed a file gets one more: *"Did you see any obvious candidates for easy improvements to the code you had your hands in? If so, propose them to the user as optional follow-up tasks."* The model only proposes; say *"Yes, please do so."* to have it do one. The launcher downloads release v0.4.4c of the driver at the next start or update.
  - **After a summary in the middle of a long answer**, opencode used to tell the model "Continue if you have next steps". In the lab's test that made a model carry out its own proposals unasked. Now the model is reminded of the last thing it was asked (quoted) and told to give a short status summary if that is already done.
  - **What it costs here:** a short answer. In the lab's first run (Qwen 4, four problems) it took 1.7 to 3.3 minutes on the desktop card and wrote 4,000 to 6,000 tokens, with no code changed. At this laptop's 33-42 tokens/s that is roughly 2 to 3 minutes of writing, plus a little reading.
  - **Turn it off:** `llm-launch --improve-check off` (and `on` to bring it back), kept for the next starts, or in the dashboard: *Improvements to propose (task driver)* in an agent chat's settings (the 2026-12-09 dashboard). The edge-case question has its own switch (`--edge-check`).
- **The edge-case check can be turned off in the dashboard too:** *Edge-case check (task driver)* in an agent chat's settings (on by default; `llm-launch --edge-check off` in a terminal).
- **Task driver v4.4b: one more look for edge cases.** When the model has finished a request that changed a file, the driver asks it once more: *"Are there any edge cases you might have missed in this implementation? Check them and fix any you find. If you find nothing, leave the code as it is and say so."* Everything else is v4.4 (below). The launcher downloads release v0.4.4b of the driver at the next start or update.
  - **Only after a change.** A question, a review or a request that changed no file never gets it. It comes once per request, after the driver's own closing message, and never in plan first or interactive (you are there).
  - **What it costs here:** one more answer from the model. In the lab's test it wrote about as much again as the whole run before it, on average about 28,000 tokens (from about 3,000 to 85,000). At this laptop's 33-42 tokens/s that is roughly 11-14 minutes on average (from about 1 minute to over half an hour). On the lab's desktop card it averaged about 9 minutes.
  - **Why:** in that small test (Qwen 4, six problems the model had already finished), it turned 1 of 4 failed problems into a pass, made a real fix in 3 of 6 and broke none of the 6 that had passed. The lab now measures it on every run, before and after the question.
  - **Turn it off:** `llm-launch --edge-check off` (and `on` to bring it back), kept for the next starts.
- **Qwen 4 uses 262,144 tokens of context by default** (it was 131,072), in the launcher and in the dashboard's two Qwen 4 setups. The lab saw both sizes hold 327,680 tokens on a laptop like this one, so 262,144 leaves room. If tuning on this laptop finds that 262,144 does not fit, the largest context that does is used instead: `llm-tune` then looks between 65,536 and 262,144 for it. Larger contexts stay a choice: up to 327,680 (or the largest that tuning finds here) with *Use up to ... tokens?* in the launcher, or in a setup's Advanced settings in the dashboard.
- **New, optional: keep 8 GB of RAM free for your other programs** while a model on PolyStrata runs. Off by default: the model still takes the RAM free when it starts (open your programs first). On, it leaves 8 GB free all the time and reads more of the model from the SSD, so it writes more slowly. Turn it on with the *Keep 8 GB of RAM free for other programs* switch under the setups in the dashboard, or `llm-launch --keep-free on` in a terminal (`off` turns it back off). How fast it writes on this laptop: with it on, the dashboard's *Tune this laptop* measures each setup with it (the cards then show those speeds; turned off, the earlier ones again). See *How much RAM it takes*.
- **Task driver v4.4 and the v1.3b prompt for every model.** This is the lab's new released setup. The launcher downloads release v0.4.4 of the driver (with its prompt) at the next start or update, as it did for v4.3-2.
  - **It looks before it changes anything.** After the model chooses between one task and several, it is told to read the code first and, for a bug, find the real cause, not just the symptom. Then it writes a short list of steps for that task. Until that list exists, any change to a file is refused (a command that writes a file counts too); reading and running commands are never held up. After the third refused change, the change goes through anyway.
  - **Less to read on every request.** The task-list tools only appear once the model starts a task list, opencode's long description of its command tool is shortened, and opencode's sub-agent tool is off in these sessions (as in the lab's tests). The todo list is no longer demanded first on a single task: the step list before the first change takes its place.
  - **A shorter ending.** When the last task of a list is done, the model gets one short message: run the tests once, fix anything the changes broke, then write the summary.
  - **The prompt, v1.3b,** is v1.3 without one sentence ("Work out the cause before you change anything..."), because the driver now says it at the right moment.
  - **What the lab saw:** on 111 problems run with both versions on the same model and settings, v4.4 solved 77 on the first try and v4.3-2 solved 82, a difference well within chance, while each request was about 2,700 tokens shorter and runs took about 12% less time. On Qwen 4 35B-A3B (two tries on each of 11 problems) it solved 12 of 22, and did better than plain opencode on 5 of the problems and worse on 1.
  - The interaction modes (autonomous, plan first, interactive) work as before.
- **Tune from the dashboard, without a terminal: the Qwen 4 sizes, each setup's fit and speed, the largest context.** The dashboard's *Tune this laptop* box lists every tuning step this laptop has, each with the most time it can take and what it found: comparing the two Qwen 4 sizes (once both are downloaded; otherwise it says which to download), checking the saved setups (fit and speed), each llama.cpp model's fit and speed, and each PolyStrata model's largest context (a search that goes on where it stopped). *Tune all setups* runs every step not done yet, after saying how long it can take in all; *Measure again* runs a step again; *Stop* stops it. A notice above the setups offers *Tune these now* for models not measured here yet, as `llm-launch` asks at its start. To use up to 262,144 tokens (or more on Qwen 4), pick that context in a setup's Advanced settings, then tune. The terminal commands below still work.
- **Qwen 4 35B-A3B is the kit's first choice now.** On a laptop like this one (an 8 GB card, 16 GB of RAM) the lab found it faster than Inkling 2 Mini, with room for a longer context. It is first in the model list, in the download menu and in the dashboard's saved setups. Inkling 2 Mini and the other models stay available. It runs on PolyStrata (see *Models on PolyStrata*), in two sizes:

  | Size | Download | In the lab, on a laptop like this one |
  |---|---|---|
  | **UD-IQ4_XS (recommended)** | 20.5 GB, plus 11.5 GB for its n-gram table | the higher-quality size; writes about 42 tokens/s, 33 after a 48K prompt; held 327,680 tokens (16 tokens/s after a prompt filling 90% of it) |
  | UD-IQ3_XXS (lighter) | 17.2 GB, plus the same n-gram table | with its own drafting on, about 48-51 tokens/s, 37 after a 48K prompt; held 327,680 tokens (20 tokens/s after a prompt filling 90% of it); reads about half as much from the SSD |

  - Both sizes use the same n-gram table file. If you get the second size later, the launcher links the table you already have instead of downloading 11.5 GB again.
  - **Which size suits this laptop:** `llm-tune --qwen4` measures both here (writing speed short and after a 48K prompt, and the largest context each holds). It recommends UD-IQ4_XS unless UD-IQ3_XXS writes at least 25% faster after the 48K prompt, or holds a larger context. The launcher then says which one it recommends, and why, beside each size.
  - **More context:** Qwen 4 is built for up to 1,048,576 tokens, but on an 8 GB card the GPU memory runs out first: the lab saw both sizes hold 327,680 tokens, and every longer prompt stop there. 262,144 is the default (since 12-08; 131,072 before), or the largest context that fits here if tuning finds 262,144 does not; the launcher offers *Use up to 327,680 tokens?*, and a yes also offers to find the largest context that holds on this laptop (see *Measure your own card: llm-tune*).
  - Part of Qwen 4 is read from the SSD as it runs: the answers are the same, only slower. The more RAM is free when it starts, the more of it stays in RAM, the less it reads from the SSD and the faster it writes. **Open the programs you will use first (the browser, the editor), then start the model: it takes what is free.** (In the lab, 1 GB more RAM for its experts made it write about 10% faster and read about a quarter less from the SSD.)
- **PolyStrata is updated to v0.2.20-poly.12** (it runs Qwen 4 and fixes problems on small cards). After this update the launcher offers to run `setup.sh` once, which updates it (or run `bash install-polystrata.sh`). Until then the models on PolyStrata wait for it.
- **`llm-tune` finds the largest context by itself.** Before, it tried 262,144, 196,608, 131,072 and 65,536 only. Now, when you ask for it, it starts from what this laptop's free GPU memory and RAM suggest, tries the model's own maximum, and narrows down to the largest that holds, within a time limit it states first (at most 2 hours per model). The quick check it runs by default is unchanged.
- **The dashboard is the way in now.** Once LM-Dash is installed (`bash install-lmdash.sh`, once, from a terminal), `llm-launch` starts it and opens it in the browser; the terminal menu is `llm-launch --menu`. Its left panel offers eight **saved setups**, each a whole setup (model, thinking level, task driver on or off, context, K/V cache, drafting, sampling):

  | Setup | Model | Thinking | opencode |
  |---|---|---|---|
  | Qwen 4 (recommended) | Qwen 4 35B-A3B UD-IQ4_XS | its own (high) | task driver |
  | Qwen 4 (lighter) | Qwen 4 35B-A3B UD-IQ3_XXS | its own (high) | task driver |
  | Fastest | Inkling 2 Mini UD-Q3_K_XL | balanced 0.4 | plain (no system prompt, no task driver) |
  | Strong | Inkling 2 Mini UD-Q3_K_XL | balanced 0.4 | task driver v4.4 + v1.3b prompt |
  | Stronger | Inkling 2 Mini UD-Q3_K_XL | high 0.9 | task driver |
  | Strongest | Inkling 2 Mini UD-IQ4_XS (new download, 15.7 GB) | max 0.99 | task driver |
  | Uncensored (fast) | Inkling 2 Mini Uncensored AD-IQ3_S | balanced 0.4 | task driver |
  | Uncensored (strong) | Inkling 2 Mini Uncensored AD-IQ3_S | high 0.9 | task driver |

  Each card shows the lab's strength reading for exactly that setup (with its range and how many problems it rests on; "not measured yet" where there is none) and, once measured here, this laptop's own speed. **Tune** (`llm-tune --configs`) measures it: a short check per engine setting (a few minutes each, at most 30), drafting off against on where a draft model is here, the setup's context filled once. **Advanced** changes any setting of a setup and saves it (kept in `~/.config/llm-launch/my-configs.json`, never in the kit's files), or saves it as a new one; "Reset" brings ours back. A changed setup shows no lab reading: it is no longer the setting that was measured. Strongest runs partly from the SSD on 16 GB of RAM: the same answers, slower. **Updates** checks this kit on GitHub and updates it (new setups, model downloads, plugin releases, the dashboard itself, which then asks to restart); each model download asks first, with its size. To code with a running setup: `llm-launch --attach` in your project folder (it takes the running setup's task driver, or plain opencode for Fastest). A short walkthrough shows the first time; Help shows it again.
- **The task driver comes from its own GitHub release now, not a copy in this kit,** together with the v1.3 system prompt it was tested with and the small plugin that delivers it. The launcher downloads those three files of release v0.4.3-2 of [opencode-task-driver](https://github.com/kylebakerio/opencode-task-driver) once, checks each against its sha256 in `kit.json`, and keeps them in `~/.config/llm-launch/plugins/`. `setup.sh`, `llm-launch --fetch-plugins` and each kit update fetch them; offline, the kept copies are used. Without them (never online since this update), the launcher stops before starting a model and says to connect once.
- **Back to task driver v4.3-2 with the v1.3 prompt.** The 0.4.4-cb2 (B2) build and its prompt from the last update are still being tested.
- **Choose how much Inkling 2 Mini thinks.** For Inkling 2 Mini (and its Uncensored edit) the launcher asks for a thinking level: low 0.2, balanced 0.4 (default, as tested), medium 0.7, high 0.9 (the model's own default) or max 0.99 (slowest, most tokens). Higher levels took several times more tokens for little or no gain in our tests. `llm-launch --thinking high` starts with that level and keeps it as the default. See *Models on PolyStrata*.
- **New models to try.** These models are being tested for this laptop right now. The launcher finds each one when its file is there, and runs it with the tested settings. Each download is optional and asked one at a time, with its size. Results come in a later update; until then, Bonsai 2.5 27B stays the one to use.

  | Model | Download | Notes |
  |---|---|---|
  | Bonsai 2.5 27B Uncensored (with the MTP head) | 6.2 GB | A community edit of Bonsai 2.5 27B with refusals removed. It has the same size and layout, and was measured in the calibrated limit: 96,256 tokens with MTP off, 50,176 with it on. |
  | Qwen3.8-27B (UD-IQ1_S) | 6.2 GB, plus 1.4 GB for its MTP head | Qwen3.8-27B packed into 1 bit, the same size as Bonsai 2.5 27B, to compare the two. Measured: 84,992 tokens with MTP off. Its MTP head is a separate file; the launcher offers MTP only when that file is there, and off by default: with it, 8 GB holds only 16,384 tokens (measured). |
  | Qwen3.8-27B (UD-IQ1_M) | 6.7 GB, plus the same MTP head | The same model in a slightly bigger 1-bit packing. Measured: 57,344 tokens with MTP off. Its MTP head does not fit beside it on 8 GB (measured), so MTP is not offered. Both files use one MTP head file, downloaded once. |
  | Qwen 3.6 35B-A3B, Ornith 1.5 35B-A3B, Gemma 4 26B-A4B and Inkling 2 Mini | 12.6 to 14.4 GB each | Mixture-of-experts models, now on **PolyStrata**, a second engine (experimental). See *Models on PolyStrata*. |

  The four mixture-of-experts files PolyStrata recommends for this laptop need about 54 GB of disk between them, with their draft models. The launcher checks free space before each download.
- **A new system prompt, v1.2.** It replaces opencode's long built-in instructions. It also replaces the short "slim" prompt this kit used before. Your project's `AGENTS.md` is kept.
  - Why: its first version, v1, nearly doubled Bonsai 2.5 27B's score on our multi-bug tests, compared with opencode's own prompt: 11 of 15 bugs fixed against 6 of 15 (7/9 and 4/6, against 4/9 and 2/6). On single bugs the two were about level so far.
  - v1.1 is v1 with some extra work trimmed. The model keeps a todo list only when a request has more than one problem. It updates that list along with its next step. It doesn't re-read code it has just edited. In first small tests on two other models, v1.1 did about as well as v1, or better. On one it fixed 9 of 11 against v1's 10 of 11, at the same cost. On the other it fixed 4 of 4 single bugs against 2 of 4, with about a third fewer tokens, and matched v1 on two multi-bug tests (5 of 6 and 7 of 9). Tests on Bonsai are running.
  - v1.2 is v1.1 with its rules about asking moved into a section of their own, *Questions*: work without asking until the work is done, and where something is unclear, make the most sensible assumption, note it and keep going. Its final message now also lists the assumptions it made and any questions that blocked it, each with what the answer would decide.
  - v1.2's own test results are still to come. Its earlier versions are measured: the numbers above are for v1 and v1.1.
  - **The prompt is now v1.3:** v1.2 without its *Plan and track* section, since the task driver now gives the model its todo-list guidance itself. Its first line now ends "...and bash to run commands."
  - When opencode summarizes a long session, the task driver now handles the next turn itself: the model is told to continue with the task. Before, it was told to continue or to stop and ask.
- **New: the task list in opencode's sidebar.** It shows the task driver's tasks: done, current (with its steps) and later. Click a task, or type `/tasks`, to read all of it: its text, steps, notes, hand-off, report and files. It takes the place of opencode's Todo panel and changes nothing the model sees. `llm-launch --sidebar off` turns it off. See *The task list in the sidebar*.
- **After a summary, the request comes back.** The task driver repeats the current task in the request's own words (a single task word for word), with a checklist of what is done.
- **New, experimental: Inkling 2 Mini Uncensored by AtomicChat**, in the download menu. See *Models on PolyStrata*.
- **The models on PolyStrata start at 131,072 tokens again.** Where the lab saw 262,144 hold (Inkling 2 Mini with drafting off, Ornith, Gemma 4 and Qwen 3.6), the launcher offers it as the larger choice: *Use up to 262,144 tokens?*, no by default, your answer remembered for that model. Which of the two is stronger is still being tested. `llm-tune` checks 131,072 on this laptop, and 262,144 only when you chose it or ask for it.
- **A startup check:** the launcher offers to download the suggested models you do not have yet (in the background), to tune each when it finishes, and to tune the models not measured on this laptop yet. See *Every time*. `llm-launch --downloads` shows the queue.
- **Every model now runs with the task driver v4.3-2 and the v1.3 prompt.** This is how the lab runs them now. It is an early switch: the lab's results for this version are still to come. There is no other setup any more: the launcher no longer asks *Use the lighter setup, without the task driver?*, and the lighter setup's v1.2 prompt and compaction plugin are gone from the kit.
  - **The task driver** has the model work a request with several separate tasks (bugs to fix, features to build, questions to research) as a task list, one task at a time. It is much more reliable on complex tasks, but can take much longer. It is the plugin's GitHub release v0.4.3-2 (see above).
  - **New in v4.3-2: a choice first.** Before anything else, the model calls `start_multi_task` (several separate tasks) or `start_single_task` (one task: several symptoms of one bug, the steps of one change, or investigating and then fixing one problem each count as one). Every other tool waits until it has chosen; after three refused calls it goes on with the request as one task. If it stops with only a reply before choosing, the driver asks it once to choose. This is aimed at what the lab saw with v4.2.1: models other than Inkling 2 Mini often split a single bug into several tasks (for the EXL3 model 3 of 3 single-bug runs, for Bonsai 2.5 27B 4 of 13, two of which ran out of time).
  - **One task:** the model writes a todo list first; other tools wait until it does, and after the third refusal it goes on without one. If items on the list are still open when it wants to finish, the driver names them and asks it to finish them or update the list (at most twice in a session).
  - **Several tasks:** as in v4.2.1, the model files the tasks before any other tool runs (if it cannot, after three refused calls or three filings that fail, the list is dropped and it works the request in one piece), then works them one at a time, each with a short handoff for the tasks after it. Each task now also gets a report for you, and the final summary is written from those reports.
  - **In opencode's window, the driver sends its own follow-ups** (the request to choose, the todo check, the next task). This was tested in a real opencode session with a scripted model, not yet on this laptop.
  - So far the driver's gains were measured on a desktop GPU, on tests that each hold several bugs, with an earlier version (0.3): Qwen3.8-27B fixed 33 of 36 bugs with it against 22 of 36 without, and Qwen3.8 Flash-Next 33 of 36 against 28 of 36.
  - In plan first and interactive (both untested), your typed answers join the request instead of starting a new one. See *How the agent works*.
  - Your earlier answers to that question no longer count, for every model, Inkling 2 Mini included: every session runs the task driver.
- **`llm-tune` runs the fit test and the speed test separately.** For any model you can run either one. The fit test now also checks system RAM. It measures every model with MTP off, and with MTP on when it has an MTP head, including a head that comes as a separate file (the Qwen3.8-27B files). When MTP on does not fit, it measures MTP off right after.
- **A newer llama.cpp build, PrismML prism-b12232** (released 2026-11-26). After this update the launcher offers to run `setup.sh`, which installs it. The contexts measured on 11-27 under *What was measured* come from this build; the older numbers there, and the speed tables, from the build before, prism-b12178. `llm-tune --fit` measures what fits on the laptop itself.
- **A second engine, EXL3 (experimental).** It runs Qwen3.8-27B squeezed to 1.75 bits per weight. It is optional, and our tests of it are still running. See *EXL3 models (experimental)*.
- **Every session now has the task driver.** In a test without it or the compaction plugin, after many summaries a model no longer had the bugs it was asked to fix, and asked for them again. If the task driver is missing, the launcher stops and says what to do.
- **No cap on the length of one answer.** opencode normally cuts an answer off at 32,000 tokens. The launcher lifts that, as in our tests, so an answer ends only when the model stops or the context is full.
- **The mixture-of-experts models now run on PolyStrata.** Qwen 3.6 35B-A3B, Ornith 1.5 35B-A3B, Gemma 4 26B-A4B and Inkling 2 Mini run on PolyStrata, a second engine built for these models (experimental), and no longer on llama.cpp. They use the files PolyStrata's own installer picks for an 8 GB card and 16 GB of RAM. The files the kit offered for llama.cpp before are not run any more: the launcher points to the file to get instead. See *Models on PolyStrata*.
- **You choose how much RAM those models may use.** The first time you pick one, the launcher asks how much of the RAM it may use. More RAM makes it faster, but leaves less for your other programs. It suggests a number that leaves 3.5 GB for the desktop, opencode and a browser: about 11.8 GB on a 16 GB laptop. It remembers your answer; `llm-launch --ram` asks again. *(Since the Qwen 4 update this question is gone: the model takes what is free when it starts. `llm-launch --ram` sets a limit only if you want one.)*
- **The highest quality that fits is the default.** For a model offered in several sizes, the download menu recommends the biggest whose experts fit the RAM you allowed; a smaller size says *smaller and faster, a little less accurate*. PolyStrata's small-card settings, which make writing faster but change the answers a little, are offered as *faster, lower quality, not recommended*, and are off by default.
- **Drafting is on by default where it is not slower.** MTP and the draft models make writing faster. The launcher now turns them on by default, with the context that fits beside them. Off, with room for more context, is the other choice, and your answer is remembered. Each question says what was measured: *measured faster*, *measured slower*, or *not measured yet*.
  - Off by default: Bonsai 2.5 27B (both files), whose MTP leaves half the context (see below); Bonsai 2 9B's `PQ2_0-MTP` file, which read the prompt slower with MTP on (1,403 against 1,729 tokens/s); the EXL3 model, whose 40K prompt took longer with MTP on (105.4 against 103.2 s) and whose head cuts its context to about 25,600 from 43,008; Ornith 1.5 35B-A3B and Gemma 4 26B-A4B, whose drafting measured slower for short prompts and about even after 24K; Inkling 2 Mini, whose draft model measured about 8% slower (and does not fit beside 262,144 tokens, only 131,072); and Qwen3.8-27B UD-IQ1_S, whose separate MTP head leaves 16,384 tokens of context on 8 GB. UD-IQ1_M's head does not fit at all, so MTP is not offered for it.
  - On by default: Qwen 3.6 and Qwen 4 UD-IQ3_XXS (PolyStrata), and Ornith 1.5 9B (not measured yet).
  - Drafting on with a smaller context is a default under test. It goes if it costs answer quality or total time.
- **New contexts, measured in the calibrated limit.** Bonsai 2.5 27B now gets 97,280 tokens with MTP off (the laptop itself held 100,352). With MTP on it gets 50,176, also measured there. The Qwen3.8-27B 1-bit files get 84,992 (UD-IQ1_S) and 57,344 (UD-IQ1_M). The EXL3 model gets 43,008 with MTP off and an estimated 25,600 with it on.
- **The model list says a line about each model:** what it is good at and what to expect, from our tests so far.
- **The K/V cache is q8_0 wherever it holds the model's context.** The K/V cache is where the model keeps the conversation. q8_0 is the higher quality; q4_0 holds about twice the context in the same memory. The launcher now uses q8_0 for every model wherever it holds the context the kit gives that model, and q4_0 only where it does not. It never uses the full-size f16 cache.
  - Bonsai 2.5 27B (97,280 tokens) and Ornith 1.5 9B stay on q4_0: q8_0 holds only about half their context on 8 GB. For Bonsai 2.5 that is measured: q8_0 holds 53,248 tokens with MTP off and 26,624 with it on. If you type a smaller context, they get q8_0 where it holds.
  - The Qwen3.8-27B 1-bit files stay on q4_0 at their measured context too; q8_0 holds about half of it.
  - Bonsai 2 9B is expected to hold its full 262,144 tokens with q8_0, and gets it.
  - The models on PolyStrata use an 8-bit K/V cache too: q8_0, or for Gemma 4 the same rule in PolyStrata's own layout.
  - `llm-tune` checks q8_0 at each model's context: one check per setting. Where q8_0 holds, the launcher uses it from then on.
- **Sampling is written out in full for every model.** Temperature, top-p, top-k, min-p and the presence penalty are always set, at the makers' values. Where a model's file carries its makers' sampling, those values are used: so Bonsai 2.5 27B now gets min-p 0.05. Qwen3.8-27B gets min-p 0 where llama.cpp's own default, 0.05, applied before. A model file the kit does not know gets the values written in the file, or llama.cpp's defaults, set explicitly. See the table under *Coding tests*.
- **Three ways for the agent to work; autonomous stays the default.** At each start the launcher asks *How should the agent work?* (a) as autonomously as possible, the tested mode; (p) plan first: it asks its questions up front, then works on its own; (i) interactive: it asks its questions up front and as they come up. Plan first and interactive are untested. Inside opencode, `/autonomous`, `/plan-first` and `/interactive` switch the current session. See *How the agent works*.

## One-time setup

### 1. Keep the NVIDIA GPU free for the model

Run the desktop on the Intel graphics, so all 8 GB on the NVIDIA card is free for the model.
- **Compute** mode is best: the NVIDIA card then runs only the model. Choose **Graphics: Compute** in the top-bar menu, or run `system76-power graphics compute` in a terminal.
- **Hybrid** mode is fine too. Use it if an external monitor stops working in Compute mode.
- Only **NVIDIA** mode is a problem. In it, the desktop itself takes some of the card's memory. `setup.sh` offers to switch you to Compute.

Then reboot and check:

```bash
nvidia-smi
```

**Memory-Usage** should be close to 0 MiB with no apps open. If the desktop runs on the NVIDIA card ("NVIDIA" graphics mode), it uses a few hundred MB of it, and you will need a smaller context than the table below.

### 2. NVIDIA driver 570 or newer

`nvidia-smi` shows the driver version in its top line. To update it:

```bash
sudo apt update && sudo apt install system76-driver-nvidia
```

The mixture-of-experts models run on PolyStrata, whose engine needs **580 or newer** (see *Models on PolyStrata*). The rest of the kit works from 570.

### 3. Get this kit and run its setup

```bash
git clone https://github.com/kylebakerio/local-llm-8gb-kit ~/local-llm-8gb-kit
cd ~/local-llm-8gb-kit && bash setup.sh
```

No git? Use **Code → Download ZIP** on GitHub and unzip it to `~/local-llm-8gb-kit`.

`setup.sh` checks the GPU, the driver and the graphics mode, then installs the rest. Each step is skipped if it's already done, and every download is checked against its published checksum:

- **llama.cpp, PrismML build prism-b12232,** into `~/llama-prism`. This build runs the Ternary Bonsai models. It uses the CUDA 12.8 build, or 12.4 for an older driver.
- **opencode 1.18.34,** the version everything was tested with. **Don't upgrade opencode yet:** the plugins use opencode hooks that newer versions may change.
- **The opencode plugins** that `kit.json` names: the system-prompt plugin with the v1.3b prompt, the task driver (downloaded from its GitHub release) and its sidebar, and the interaction-mode plugin (see *What the launcher changes*).
- **Your models.** Setup finds the models you already have anywhere in your home folder or on another mounted drive: the Hugging Face cache, `~/models`, `~/Downloads`, LM Studio's folders and so on.
  - It covers Bonsai 2.5 27B (with the Uncensored edit), Bonsai 2 9B, Ornith 1.5 9B, and the new models above.
  - It says which files were tested and adds their folders to the launcher's search.
  - It downloads no models. To get one, use the launcher's model menu: choose `d`.
  - You can re-check any time with `python3 llm-launch.py --inventory`.
  - **For Bonsai 2.5 27B, use the PTQ1_0 file.** That is the 8 GB fit. The PQ2_0 and Q2_0 files hold the same weights in 7.3 and 7.7 GB, and leave far less room for context, or none. If you don't have PTQ1_0, get it from the launcher: choose `d`. It is 6 GB, plus its 0.6 GB image file.
  - Get more models later from the launcher: choose `d` at its model menu, or run `llm-launch --download`.
  - Every download in that menu is pinned to one published version of its files. Each file is checked against its published checksum and kept only if it matches.
  - After this update, the launcher offers each new model once. If you say no, it stays in the `d` menu.

- **Optional, experimental: the EXL3 engine** (TabbyAPI with exllamav3, into `~/exl3`). Setup asks; the answer defaults to no. See *EXL3 models (experimental)*.
- **PolyStrata, for the mixture-of-experts models** (into `~/polystrata`; experimental). Setup first checks the NVIDIA driver: PolyStrata's engine needs 580 or newer. Then it asks. About 0.6 GB to download. See *Models on PolyStrata*.

**Updates:** at each start, `llm-launch` checks GitHub for a newer kit and asks before it updates. A newer kit can bring new plugin versions, or a system prompt that did better in our tests. To update by hand, run `llm-launch --update`. If an update also needs a setup step, such as a new opencode version, it offers to run `setup.sh` for you. Your settings and `llm-tune`'s measurements are kept.

**Use Bonsai 2.5 27B (the PTQ1_0 file) for real coding work.**
- In our coding tests on this 8 GB setup, it fixed 11 of 14 real bugs. The 9B models fixed 2 or 3. The details are under *What was measured*.
- Bonsai 2 27B also fixed 11, but Bonsai 2.5 can read images and has the MTP speed-up, so the kit sticks with 2.5 and no longer offers Bonsai 2 27B.
- The 27B models are slow: in testing, a typical fix took about 40 minutes, and the longest took 2 hours. This laptop measured slower than the test card (see *On this laptop* below), so expect longer.
- The `-mtp` file adds a speed-up head, but on this card that head halves the context (see the table). **Bonsai 2.5 27B (both files) has MTP off by default**, at its full context (97,280 tokens; the Uncensored edit 96,256). MTP on stays a choice, at 50,176. On the same 3 problems with MTP on both ways and only the context differing, the runs at 50K were summarized 6 to 15 times against 0 to 2 at 97K, wrote about twice the tokens, and took 1.7 to 3.4 times as long, for the same result (2 of 3 both ways): MTP writes faster (62 against 34 tokens/s), but the smaller context it leaves made our runs take 2 to 3 times longer overall. This is revisited with the 2-bit K/V cache.

<details><summary>Doing these steps by hand</summary>

```bash
# llama.cpp (PrismML build); for a driver older than 570 use ...-cuda-12.4-x64.tar.gz
mkdir -p ~/llama-prism && cd ~/llama-prism
curl -LO https://github.com/PrismML-Eng/llama.cpp/releases/download/prism-b12232-f702476/llama-prism-b12232-f702476-bin-linux-cuda-12.8-x64.tar.gz
sha256sum llama-prism-b12232-f702476-bin-linux-cuda-12.8-x64.tar.gz   # 5aeef1a6c543765a488920a771c4cde0931b95f4cb52dfa9aa3c7e0e106d329f
tar xzf llama-prism-b12232-f702476-bin-linux-cuda-12.8-x64.tar.gz --strip-components=1

# opencode 1.18.34
curl -fsSL https://opencode.ai/install | bash -s -- --version 1.18.34

# the plugins
python3 ~/local-llm-8gb-kit/llm-launch.py --fetch-plugins

# a model: the Hugging Face CLI puts files in ~/.cache/huggingface/hub, which the launcher searches
pip install -U "huggingface_hub[cli]"
hf download prism-ml/Ternary-Bonsai-2.5-27B-GGUF Ternary-Bonsai-2.5-27B-PTQ1_0.gguf Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf \
    --revision 28a7093cc25bc151cc2b284c5570f12ce343fdcf
```

</details>

## Every time

At the end, `setup.sh` offers to start the launcher. After that, open a terminal in your project folder and run:

```bash
llm-launch
```

Setup puts that command in `~/.local/bin`; in a terminal opened before setup, use `python3 ~/local-llm-8gb-kit/llm-launch.py`.

**At start, before the model menu** (only in a terminal, never for `--attach`), it checks two things and asks at most a few questions; each answer is remembered (*not now* until the set of models changes, *never* for good):
- **Suggested models not downloaded yet:** Bonsai 2.5 27B and, once PolyStrata is installed, the recommended size of Qwen 3.6, Ornith, Gemma 4 and Inkling 2 Mini (never the experimental extras). It lists them with their sizes, checks the free disk first, and asks *Download all N?* They download in the background, one at a time, through the same checked downloads as the menu; you can use a model meanwhile. `llm-launch --downloads` shows how far they are. A failed download is listed with the reason, and a full disk stops the queue with a message.
- **If you said yes:** *Tune each model automatically when its download finishes?* A tune uses the GPU, so it starts only while no launcher is open; if one is running when you start the launcher, it asks whether to stop it (it runs again after you quit). About 9 minutes for a model on PolyStrata (131,072 tokens; about 15 for one where you chose 262,144), 5 to 15 for the others.
- **Models not measured on this laptop yet:** the downloaded models whose default settings have no `llm-tune` result. *Tune these now?* runs them one at a time. Until a model is measured, or when its tune fails, the launcher uses the lab's numbers.
- After *never*, `llm-launch --check-models` asks again.

It asks, in order:
1. **Model:** pick one from the list.
2. **MTP:** a draft head that makes writing faster but leaves less room for context.
   - It is asked only for model files that contain one: Bonsai 2.5's `-mtp` files (the Uncensored edit's too), Bonsai 2 9B's `PQ2_0-MTP` file, Ornith 1.5 9B, and the EXL3 models. The Qwen3.8-27B files keep their head in a separate file, `MTP/mtp-Qwen3.8-27B-Q4_0.gguf`: it is asked when that file is there (the download menu gets it with the model).
   - For any other file it says there is none and runs without it.
   - On 8 GB, MTP halves Bonsai 2.5's context, costs Ornith 1.5 9B about a quarter of its context, and costs Bonsai 2 9B nothing. The Qwen3.8-27B head file takes 1.3 GB: with it, UD-IQ1_S holds 16,384 tokens and UD-IQ1_M none.
   - MTP is on by default only where it was not measured slower, with the context that fits beside it: today Ornith 1.5 9B (not measured yet). MTP off, with more context, is the other choice. The question says whether MTP was measured faster for that model, or not measured yet. It is off by default for Bonsai 2.5 27B and Bonsai 2 9B's `PQ2_0-MTP` file (their questions say why) and Qwen3.8-27B UD-IQ1_S, and when `llm-tune` measured that MTP on does not fit, or it just failed to start with MTP on. For UD-IQ1_M it is not offered, unless `llm-tune` measured that it fits on this laptop.
3. **Images:** asked only if the model has an image file next to it. On the CPU (recommended) they cost no GPU memory. On the GPU, images are read faster, but there is less context.
   - A model on PolyStrata asks its own questions instead of these: see *Models on PolyStrata*.
4. **Context:**
   - It suggests the tested maximum for the model and settings.
   - For a model it has no number for, you type one.
   - It remembers the context that worked for each model.
   - It then picks the K/V cache: q8_0 where it holds that context, q4_0 above that. It says how far q8_0 goes, and whether that number was measured or estimated.

5. **How the agent should work:** *(a) as autonomously as possible*, *(p) plan first* or *(i) interactive*. Type `a`, `p` or `i`. The default is autonomous, or your answer from last time. See *How the agent works*.

If the model server fails to start:
- The launcher shows the error.
- It says what to change: a smaller context, MTP off, images on the CPU, or the smaller K/V cache.
- It offers to try again.

When you quit opencode, it asks whether to stop the server.

### The task list in the sidebar

In a wide terminal (more than 120 columns), opencode shows a sidebar on the right. In the sessions `llm-launch` starts, it has the task driver's list where opencode's Todo panel would be:

```
▼ Tasks 1/3 · more
[✓] Raise the request limit
[•] Make cache entries expire
    [✓] find where entries are written
    [•] add the expiry
[ ] Add the home page title
```

- `[✓]` done, `[•]` current, `[ ]` later, `[x]` given up, `[-]` set aside unfinished. The steps are the current task's todo list.
- A request that is one task shows once it has a todo list, and is ticked off when the whole list is. In autonomous mode, each later message you type is a task of its own.
- `ctrl+x b` hides the sidebar or brings it back, in a narrower terminal too. Clicking *Tasks* folds the list; *more* adds the start of each task's text under it.
- **A task's details:** click the task (or one of its steps). Or type `/tasks` and press Enter, pick a task with the arrow keys, and press Enter again (a session with one task opens it at once). `/tasks` works with the sidebar closed too, at any window size.
  - You see its status, its full text, steps, notes, what it handed on to the later tasks, its report, and the files it changed and read: whatever the driver has recorded so far.
  - Long texts scroll: mouse wheel, arrow keys, PgUp / PgDn, Home / End. The left and right arrows go to the task before and after.
  - Esc, or a click outside, closes it. Nothing of this goes to the model.
- It only reads the driver's own record of the session (on this laptop, in `~/.local/share/opencode/task-driver/`), about once a second. The model never sees it. It was tested in a real opencode window with a scripted model, not yet on this laptop.
- **To turn it off:** `llm-launch --sidebar off`. opencode's own Todo panel is back from the next start, and `/tasks` is gone (opencode would send it to the model as a message). `llm-launch --sidebar on` brings the list back.
- With an opencode older than 1.18.34 it stays off. With a newer one, opencode's Todo panel stays beside it. If you set `OPENCODE_TUI_CONFIG` yourself, the launcher leaves yours alone and the list is off.

### How the agent works: autonomous, plan first, interactive

- **Autonomous** (the default, and the mode the tests use): the model works without asking anything until the work is done. Where something is unclear, it makes the most sensible assumption, notes it and keeps going. Its final message lists the assumptions it made and any questions that blocked it. Good for long or overnight sessions. It gets the prompt exactly as the tests run it, and the same tools: opencode's *question* tool, which shows you a multiple-choice question, is left out.
- **Plan first** (untested): you are there at the start, but will be away while it works. Before changing anything, it takes a quick look at the code and asks all its questions in one round, then waits for your answers. After that it works on its own, as in autonomous mode.
  - The planning ends at whichever comes first: its first change to a file (an edit, or a command that plainly writes a file), its filing a task list, your answer to its questions, or your first message after its first reply.
  - From then on the session runs autonomous, except that the question tool stays in its list; a question then gets the answer "Questions wait until the end", and the model goes on.
- **Interactive** (untested): you are at the keyboard. It takes a quick look first, so that its questions are specific, then asks them all at once, early, before the long work (with a list of tasks, before starting them). Meanwhile it does the parts that don't depend on your answers. If new questions come up while it works, it asks them then, and keeps going with the work that doesn't depend on the answers. It asks before anything destructive or hard to undo. It never asks whether to keep going, or has you paste again what is already in the conversation. Once you have answered, it keeps going until the work is done.

Plan first and interactive each replace the prompt's *Questions* section with their own, so the prompt never says both "don't ask" and "ask". Every other part of the prompt stays as it is, including the final message that lists assumptions and blocking questions.

- **Switching:** answer the launcher's question, or type `/autonomous`, `/plan-first` or `/interactive` in opencode. A switch applies to the current session; a new session (`/new`) starts in the mode you chose in the launcher.
- **The command sends a message.** A notice shows which mode is on. The model gets a one-line note that the mode changed, replies, and carries on with any work in progress. After `/plan-first`, it asks its questions first if it has any.
- **A switch costs one slow reply.** It changes the system prompt, which comes before the whole conversation, so the next reply reads the conversation again. The same happens once when plan first's planning ends. On a model that runs partly from system RAM, that can take minutes in a long session.
- **With the task driver (every model's default),** every mode runs v4.4b, and the driver follows the mode:
  - **The choice comes first in every mode:** the model calls `start_multi_task` or `start_single_task` before it looks at the code or asks anything; until then other tools, the question tool included, wait (after three refused calls it goes on as one task). In plan first and interactive the driver does not ask it to choose when it stops with only a reply: you are there to answer.
  - **Autonomous:** anything you type is a new request, with its own choice.
  - **Plan first and interactive:** before the model has filed a task list, your answer is added to your request. During a task, it is kept as a note on that task. While you are there to answer, the driver sends no prompts of its own to make the model carry on. After plan first's planning, it works as in autonomous mode.
  - **Switching inside opencode** with `/interactive`, `/plan-first` or `/autonomous` works the same way: the driver follows the switch.
  - **Filing comes first:** once the model has started a task list (`start_multi_task`), every other tool waits until the tasks are filed, the question tool included. A model that starts the list and then wants to look at the code or ask a question first is told to file the tasks; after three such refusals the list is dropped and it works the request in one piece. Questions it asks in plain text, before or after, work as usual.

### Models on PolyStrata (mixture of experts; experimental)

Qwen 4 35B-A3B (the kit's first choice), Qwen 3.6 35B-A3B, Ornith 1.5 35B-A3B, Gemma 4 26B-A4B and Inkling 2 Mini are mixture-of-experts models. Each layer holds many small "experts", and only a few of them run for each word. These models are bigger than the card, so the experts the GPU has no room for stay in system RAM and run on the CPU. The kit runs them on **PolyStrata** (github.com/simplexai-labs/PolyStrata), an engine built for this, instead of llama.cpp. **It is experimental:** our tests of these models on it are still running.

**Install it:** `bash install-polystrata.sh`, or say yes when `setup.sh` asks.
- It installs into `~/polystrata` only, with no sudo: PolyStrata v0.2.20-poly.12, its ready-made engine, and Python 3.12 with its packages. Every download is checked against its published checksum.
- **It needs NVIDIA driver 580 or newer** (CUDA 13). `nvidia-smi` shows yours. The installer checks that first and says so if it is older; see step 2 above to update it.
- About 0.6 GB to download, about 1 GB on disk.
- PolyStrata's engine was built on Ubuntu 22.04, the system Pop!_OS 22.04 is based on. We checked that the engine, its CUDA libraries and its Python packages install and start on Pop!_OS 22.04.

**The files.** The download menu has three sizes of each model (two of Qwen 4). It recommends the one PolyStrata's own installer picks for an 8 GB card and 16 GB of RAM (for Qwen 4: UD-IQ4_XS, unless `llm-tune --qwen4` picks the other size on this laptop):

| Model | Recommended file | Download | Context the launcher suggests |
|---|---|---|---|
| Qwen 4 35B-A3B | UD-IQ4_XS (or UD-IQ3_XXS, the lighter size) | 20.5 GB (17.2 GB), plus 11.5 GB for the n-gram table both sizes share | 131,072; up to 327,680 (measured by the lab; the file allows 1,048,576, the 8 GB card's memory does not) |
| Qwen 3.6 35B-A3B | UD-Q2_K_XL | 12.6 GB | 131,072; up to 262,144 (measured by the lab) |
| Ornith 1.5 35B-A3B | APEX-I-MINI | 14.4 GB | 131,072; up to 262,144 (measured by the lab) |
| Gemma 4 26B-A4B | UD-Q3_K_M | 12.7 GB, plus 0.5 GB for its draft model | 131,072; up to 262,144 (measured by the lab) |
| Inkling 2 Mini | UD-Q3_K_XL | 13.6 GB, plus 0.4 GB for its draft model | 131,072; up to 262,144 with drafting off (measured by the lab) |
| Inkling 2 Mini Uncensored (AtomicChat) | Inkling-2-Mini-Uncensored-AD-IQ3_S.gguf | 13.3 GB | 131,072 (expected from stock Inkling 2 Mini; not measured with this file yet) |

- **Experimental: an uncensored edit of Inkling 2 Mini by AtomicChat** (it answers requests the original refuses). Not yet tested in our coding runs; the lab is testing it now. It is in the download menu (`d`) only: never offered at start and never the recommended pick. It runs exactly as stock Inkling 2 Mini: PolyStrata at full quality, the 8-bit K/V cache, drafting off, 131,072 tokens, the same sampling (its file gives only temperature 1.0) and the task driver. Apache-2.0; a rank-1 edit of the original, whose output stays close to it (KLD to the original BF16 0.0235, against 0.0205 for the unedited AD-IQ3_S, per its card).
- **131,072 tokens is the default** for these models (including Qwen 4). For the files in the table the lab also saw **262,144** hold (and **327,680** on Qwen 4), on an 8 GB card with 11 GB of RAM, and the launcher offers it as the larger choice: *Use up to 262,144 tokens?*, no by default, your answer remembered for that model; which of the two is stronger is still being tested. So far the two solve about the same share of problems (9/16 at 131,072, 18/31 at 262,144), and generate at the same speed at the same depth; longer sessions are still being tested. Those numbers are Inkling 2 Mini's, on the same 16 single bugs with drafting off at both (262,144 over about two attempts each). `llm-tune` checks the default on this laptop, and 262,144 when you chose it or ask for it; the launcher then proposes what held here.
- **A bigger size** is higher quality. With the suggested RAM its experts do not all fit in RAM, so PolyStrata reads the rest from the SSD when a word needs them. The answers are the same, but it writes more slowly. The menu says so beside it.
- **A smaller size** says *smaller and faster, a little less accurate*.
- **The files the kit offered for llama.cpp before** (Qwen 3.6 and Ornith IQ3_XXS, Gemma UD-IQ4_XS) are not run any more. The launcher says which file to get instead; you can delete the old ones.

**How much RAM it takes.** **Open the programs you will use first (the browser, the editor), then start the model: it takes what is free.** Each time it starts, PolyStrata looks at the RAM free at that moment, keeps 4 GB of it for everything else, and holds the experts the GPU has no room for in the rest; the experts that do not fit are read from the SSD when a word needs them (the same answers, only slower). Nothing to set.
- If other programs need more RAM while it runs, PolyStrata gives part of its experts' RAM back (when less than about 3 GB is free); those experts are then read from the SSD again as needed. In the lab, left to size itself this way, Qwen 4 held prompts filling 131,072 and 262,144 tokens on 11 GB of RAM.
- The launcher says at the start how much RAM the model's experts get this time, and the free RAM it saw.
- **Keep 8 GB free (optional, off by default):** the dashboard's *Keep 8 GB of RAM free for other programs* switch, or `llm-launch --keep-free on`, keeps 8 GB of RAM free for your other programs while a model on PolyStrata runs (`llm-launch --keep-free off` turns it back off; it applies from the next start). It sets two things in PolyStrata: its RAM guard gives RAM back as soon as less than 8 GB is free (instead of about 3 GB), and at the start its experts get only what is free less 9 GB (8 GB kept free, 1 GB beside them), at least 1 GB. More of the model is then read from the SSD: the same answers, written more slowly. While it is on, the saved setups' check (*Tune this laptop*, `llm-tune --configs`) measures each setup with it, kept apart from the default's speeds; the other tuning (the fit, the largest context, the Qwen 4 sizes) measures the default, since the context that fits depends on the GPU.
- **A limit, only if you want one:** `llm-launch --ram` sets the most RAM these models may use (more RAM makes it faster, but leaves less for your other programs); `auto` there removes the limit again.
- **`llm-tune --arena`** measures, for each model on PolyStrata (or the ones you name: `llm-tune --arena FILE`), the most RAM its experts can have here at the context the launcher gives it: it fills the context with a long prompt, starting from what is free now, and goes up in 512 MB steps while that holds, then 256 MB between the last that held and the first that did not. It holds when the model keeps working, PolyStrata gives none of it back, the laptop does not swap and the desktop keeps 1 GB free. At most an hour per model and context. Open the programs you normally use first. The launcher then never gives that model more than that at that context (a safety limit; it still takes less when less is free).
- `llm-tune` also says how much RAM the desktop itself (the screen, sound, background helpers) and web browsers are using at that moment, so you can see where the RAM goes.

**Settings, at full quality by default:**
- **K/V cache:** 8 bits: q8_0, or for Gemma 4 the same rule in PolyStrata's own layout. Never the full-size fp16 cache. PolyStrata offers no smaller one for these models, and at these contexts none is needed.
- **Drafting:** Qwen 4, Qwen 3.6 and Ornith carry their draft block in the model file; Gemma 4 and Inkling 2 Mini come with a draft model, downloaded with them. Off means no draft model or draft block. For Ornith and Gemma 4, PolyStrata's own guessing from text already in the conversation (prompt lookup), which never changes the answer, still runs with it off.
  - On by default for Qwen 3.6, which wrote 130 tokens/s with it against 90 without on the lab's 8 GB laptop.
  - Qwen 4: on by default for UD-IQ3_XXS, which wrote 48-51 tokens/s with it against 43-48 without (37 against 35 after a 48K prompt); off by default for UD-IQ4_XS, where it was about the same (39 against 42 short, 36 against 33 after 48K). PolyStrata's own guessing from the conversation still runs with it off.
  - Off by default for Ornith and Gemma 4: with it on, both wrote slower for short prompts and about even after 24K. Ornith wrote 67.9 tokens/s with it against 72.9 without for short prompts, and 60.3 against 59.3 after 24K; Gemma 4 wrote 23.8 against 27.0, and 18.3 against 18.4. On is the other choice, and the question gives these numbers. Both held 262,144 tokens with drafting on, so drafting does not limit their context.
  - Off by default for Inkling 2 Mini: its draft model made it about 8% slower there. With it, 131,072 tokens fit but 262,144 does not, so with drafting on its context is 131,072. With drafting on, at 131,072 tokens, it solved 8 of the 16 problems in the lab's tests; with drafting off, 9 of 16 at 131,072 and 18 of 31 at 262,144.
  - If PolyStrata does not start with drafting on, the launcher suggests it off for the next try.
- **Small-card settings:** for an 8 GB card, PolyStrata's own setup turns on settings that make writing faster but change the answers a little. For Qwen 3.6 it leaves out some of a word's experts; for Inkling 2 Mini it also stores some numbers more coarsely. The launcher asks, marks them *faster, lower quality, not recommended*, and the default is no.
- **Sampling:** the makers' values, written into PolyStrata's settings (the table under *Coding tests*). Inkling 2 Mini's top-k of 0 means no limit; PolyStrata's engine applies its own limit of 64.
- **Thinking:** Qwen 4 thinks at its own default level, high, as in the lab's tests; the launcher does not ask. **Inkling 2 Mini:** how much the model thinks before it answers. The launcher asks, after the context: low 0.2, balanced 0.4 (default, as tested), medium 0.7, high 0.9 (the model's own default) or max 0.99 (slowest, most tokens). Your answer is remembered, and Enter keeps it; `llm-launch --thinking LEVEL` starts with that level and keeps it as the default. Higher levels took several times more tokens for little or no gain in our tests. Every level, balanced included, is written into its settings as `reasoning_effort`, so balanced means 0.4 on every file, as in our tests. Other models have no such setting and are not asked.
- PolyStrata's `answer_room` setting is off, as in the lab's runs.
- **A start check:** once the model has loaded, the launcher reads PolyStrata's own line on how many of the model's experts went to the GPU. If none did, or the line is missing, it stops with a message instead of letting the model run very slowly on the CPU.

**Measuring them on this laptop:** `llm-tune` checks each PolyStrata model with the settings the launcher gives it. PolyStrata starts at any context and only fails when a request grows past what fits, so the check fills the context with one long prompt, then sends two shorter requests, and the context holds only if all three are answered. It checks the model's default context, 131,072 tokens (Qwen 4: 262,144), then 65,536 only if that does not hold (Qwen 4: then the largest context between 65,536 and 262,144 that holds). At 131,072 the long prompt takes about 3 to 7 minutes of reading (about 330 to 740 tokens a second in the lab; this laptop may differ), and it shows how long it has run. It asks first whether to find the largest context too (*Also find the largest context?*; see *Measure your own card: llm-tune*), and it does so anyway for a model where you answered yes to *Use up to 262,144 tokens?* in the launcher. It also measures writing speed for a short prompt and after about 24,000 tokens. The launcher then proposes the default (131,072; Qwen 4: 262,144), or less if only less held here (and says so), and offers the larger context where it held.

**In LM-Dash:** its Simple launcher starts these models too, through this kit's `lmdash-serve`, which starts them exactly as the launcher does (the same run config, RAM budget and checks; Inkling's thinking level from the same five, balanced by default). `llm-launch --attach` works with them when the dashboard started one of its saved setups (it reads which one runs); **not covered yet:** attaching to one started from a launch profile, and images.

### EXL3 models (experimental)

EXL3 is a different way of packing a model into fewer bits, run by a different engine: TabbyAPI with exllamav3, instead of llama.cpp. At 1.75 bits per weight it puts the main weights of Qwen3.8-27B, a dense 27B model, on the card: about 5.4 GB. The download is bigger, since it also holds parts that stay off the card, such as the image part. **It is experimental: our tests of it are still running.** Its MTP-off context below was measured in the lab's 8 GB limit calibrated to this laptop; the MTP-on one is estimated.

- **Install the engine** (about 5 GB to download, 9 GB on disk, into `~/exl3`): `bash install-exl3.sh`, or say yes when `setup.sh` asks.
  - It gets Python 3.12 through uv, so nothing on the system changes.
  - Every package is pinned to the version the lab installed and checked against its checksum. TabbyAPI is pinned to one git commit.
  - It needs git and NVIDIA driver 570 or newer.
- **Get a model** from the launcher's download menu (`d`). Each one is a folder of files, every file checked:

  | Model | Download | Context that fits 8 GB |
  |---|---|---|
  | Qwen3.8-27B EXL3, 1.75 bits per weight | 9.0 GB | 43,008 tokens with MTP off (measured); about 25,600 with MTP on (estimated) |

  - The MTP-on number is the measured MTP-off fit, minus the 290 MiB the MTP head took.
  - The 2.00 bits-per-weight version fits 8 GB only at about 6,000 tokens, too little for coding, so the kit doesn't offer it.
  - With MTP on, the model wrote about 32 tokens/s; with it off, 21 to 24.

- **The launcher** finds EXL3 model folders like the other models, and marks them *EXL3, experimental*. `llm-tune` cannot measure EXL3 models yet, so this launch is the test of what fits.
  - It asks about MTP (a draft of 2 tokens) and the context, starts TabbyAPI, and opens opencode on it, with the same plugins as the other models.
  - MTP is off by default, at the full context: it wrote faster (about 32 against 21 to 24 tokens/s), but a 40K prompt took longer with it (105.4 against 103.2 s), and its head cuts the context to about 25,600 from 43,008. MTP on is the other choice, at that smaller context. If the engine does not start with MTP on, the launcher suggests MTP off for the next try.
  - The K/V cache is 8-bit where it holds the context: estimated up to about 22,500 tokens with MTP off and 13,300 with it on, since only the 4-bit cache has been measured. Above that it is 4-bit.
  - Sampling is set in TabbyAPI's model settings: temperature 1.0, top-p 0.95, top-k 20, min-p 0, presence penalty 0.
  - If the context does not fit, the launcher shows TabbyAPI's error. Try a smaller one.
- **In LM-Dash:** the tested EXL3 model gets profiles too (MTP off and on), started through `lmdash-serve` as the launcher starts it.
- **Not covered yet:** `llm-tune` measures llama.cpp models only, and `llm-launch --attach` does not work with it.

## Measure your own card: llm-tune

The easy way is the dashboard: *Tune this laptop* runs the fit, speed, largest-context and Qwen 4 steps below, says the time each can take, shows how far it is, and can stop. In a terminal:

The contexts the launcher suggests were measured on a test GPU of the same generation as the 3070 Laptop. `llm-tune` measures them on this laptop instead: for any model file, including ones not in the table below, such as a different Ornith quant. With the setting you choose (MTP, images), it runs two tests. You can run them together or separately:

- **The fit test** checks whether the model loads and finds the largest context that loads and holds. It fills the context to 97% with real text, then sends requests at a few depths. It checks system RAM first: a model that runs partly from RAM is skipped when there isn't enough, and you can measure it again after closing programs. While the context is full, it also watches whether RAM runs short: the lowest free RAM, any swapping, and how often the model had to be read back from disk.
- **The speed test** measures reading and writing speed at 4k, 32k and near the context the fit test found, and *what heat costs* (see *Heat* below). It needs a fit result, and runs the fit test first if there is none.

At the end it prints a table of this run and of every measurement on this machine. The launcher then:
- suggests the measured context for that model and setting;
- shows the saved numbers beside the model in its list, and in full at the context question;
- shows the whole table on demand: `r` at its model menu, or `llm-launch --results`.

```bash
llm-tune                # every model found: MTP off, and on when the file has it; asks: fit test, speed test, or both
llm-tune --fit          # the fit test only (does it load, the largest context that fits)
llm-tune --speed        # the speed test only, at the context the fit test found
llm-tune --redo         # measure again what was measured before
llm-tune --one          # pick one model and its settings (MTP, images on the CPU or the GPU)
llm-tune --fit --one    # they combine
llm-tune --max-context  # also find the largest context each model on PolyStrata holds here (at most 2 hours per model)
llm-tune --qwen4        # compare the two Qwen 4 sizes here and pick the one the launcher recommends
llm-tune --arena        # the most RAM each model's experts can have here, per context (kept as an upper limit)
```

**The largest context (models on PolyStrata).** A model's file says how much context it was built for: Qwen 4, 1,048,576 tokens. How much of that fits depends on the laptop: the attention cache grows with the context and lives in GPU memory. When you ask for it (`--max-context`, or yes to *Also find the largest context?* or to *Use up to ... tokens?* in the launcher), `llm-tune` searches:
1. It starts at an estimate: what the lab saw hold on a card and RAM like this laptop's, less if this laptop has less GPU memory free, and only the default if little RAM is free.
2. If that holds, it tries the model's maximum.
3. Then it halves the gap between the largest context that held and the smallest that did not, until they are 32,768 tokens apart (65,536 above 262,144).
4. Each try fills the context with one long prompt; at 1,048,576 that is close to an hour. It stops at its time limit (2 hours per model) and says which range it did not try. A search that stopped (at its time limit, with Stop in the dashboard, or with Ctrl-C) goes on from there the next time; `--redo` starts it over.
It tells you each step as it goes. The launcher then offers the largest context that held.

**Which Qwen 4 size.** `llm-tune --qwen4` (also offered when you run `llm-tune` with a Qwen 4 file here) measures each size you have: how fast it writes on short answers and after a 48K prompt, and the largest context it holds. It recommends **UD-IQ4_XS** (the higher-quality size) **unless UD-IQ3_XXS writes at least 25% faster after the 48K prompt, or holds a larger context**, and says why. The launcher shows that recommendation beside each size. About 20 minutes per size, plus the context search.

It lists what it will measure and roughly how long that takes, asks once, then runs on its own. A model that does not fit at all is recorded as such.

**For the new models, run the fit test first:** `llm-tune --fit`. It shows what fits on this laptop, for both MTP settings. The speed test can come later.

**Before you run it:**
- Close other programs that use the GPU. `nvidia-smi` lists them.
- Keep the desktop on the Intel graphics (Compute or Hybrid mode).
- Keep the laptop on its charger. On battery it warns you and asks first.

Most of the time goes into reading long prompts. Rough times per model and setting:
- Bonsai and the 9B models: fit 5 to 15 minutes, speed 10 to 15.
- The models on PolyStrata: about 9 minutes to check 131,072 tokens (and more if it has to try 65,536), plus a few minutes for speed; the search for the largest context takes from 15 minutes to its 2-hour limit per model. They are measured with the launcher's settings for them (see *Models on PolyStrata*).

Measuring everything can take several hours. Keep the laptop plugged in. `Ctrl-C` stops it, and the model server with it; finished measurements stay saved.

Results are saved in `~/.config/llm-launch/tuned.json`, and logs in `~/.cache/llm-launch/`.

### Heat

A laptop GPU slows itself down when it gets hot, and a long coding session keeps it busy for hours. So for each model and setting, `llm-tune` does three things:
- **A cool-card number:** before the speed test, it lets the GPU cool (up to 4 minutes) and measures 4k first.
- **A hot number:** it measures 4k again at the end, after the long run. The table keeps this one, because it is what long sessions get.
- **What happened in between:** every 2 seconds it records the GPU's temperature and clock, and whether the GPU said it was slowing itself for heat or because the charger could not keep up.

It then reports:
- how much slower writing and reading were when hot than when cool;
- the peak temperature;
- how much of the speed test the GPU spent slowed;
- its clock against its clock when not slowed.

It sums that up as **none**, **little** (writing under 10% slower), **moderate** (under 30%) or **heavy**. The launcher shows the same verdict beside the speeds.

If any model came out moderate or heavy, the run ends with what helps:
- **Raise the back of the laptop** 2 to 3 cm (a stand, or a book under the back edge), on a hard, flat surface: not a bed, a couch or a lap. The fans pull air in from underneath.
- **Keep the vents clear.** On an older laptop, blow the dust out of the vents and fans.
- **Add cooling:** a cooling pad (a stand with fans) and a cooler room both help.
- **Use the full-size charger** the laptop came with. A weaker or USB-C charger makes the GPU hold back.
- **Try the Performance power mode** (top-bar menu) while plugged in, then compare. Whether it helps depends on the laptop.

After a change, measure again with `llm-tune --redo --one` and compare.

## Optional: the LM-Dash dashboard

LM-Dash is a web dashboard for starting and stopping models and watching the GPU. It comes with a terminal version, `lmdash-cli`.
It was called LL-Dash until 2026-12-08: `lldash`, `lldash-cli`, `install-lldash.sh`, `lldash-serve` and `LLDASH_HOME` still work
the same (releases from before then are tagged `lldash-YYYYMMDD`, newer ones `lmdash-YYYYMMDD`).

```bash
cd ~/local-llm-8gb-kit && bash install-lmdash.sh
```

It needs Node.js 18 or newer. Pop 22.04's built-in Node is too old; if so, the installer prints the two commands to get Node 20.

The installer:
- downloads the dashboard from this repo's release and checks it;
- installs it in `~/llm-lab`;
- sets it to listen on `127.0.0.1:3000` only, so nothing else on the network can reach it;
- writes one launch profile for each tested model it finds, with the same settings as the launcher (the K/V cache it would use at that context, and the sampling in full), the PolyStrata and EXL3 models included (LM-Dash starts those through `lmdash-serve`, as the launcher would);
- tells the dashboard where this kit is (`launcher.kit`), so its Simple launcher uses the kit's opencode setup;
- adds these commands to `~/.local/bin`, and puts that folder on your PATH (a marked block at the end of `~/.profile` and `~/.bashrc`, written once; each kit update checks it too). Before the first use, open a new terminal or run `source ~/.bashrc`:

| Command | What it does |
|---|---|
| `lmdash` | Start the dashboard, then open http://127.0.0.1:3000 and launch a model from the left panel (Simple: the tested setups, like the launcher; Advanced: every setting) |
| `lmdash-cli launch` | The launcher's questions in LM-Dash: a model, its context, its thinking level, how the agent works; then opencode, and "Stop the model server?" after |
| `lmdash-cli start bonsai2.5-27b-97k` | Start a profile by its name, or the start of it if that is unique, and wait until it is ready |
| `lmdash-cli stop` | Stop it |
| `lmdash-cli profile list` | List the launch profiles: `<model>[-mtp]-<context>k`, for example `bonsai2.5-27b-97k`, `bonsai2.5-27b-mtp-50k`, `ornith1.5-9b-249k` |
| `llm-launch --attach` | Open opencode on the model the dashboard is serving: for a saved setup, its own choice (the task driver, or plain opencode); otherwise the same opencode setup as the launcher (`--plain` / `--driver` choose for this start). The K/V cache and sampling are whatever the setup or profile set. |

After downloading another tested model, run `python3 ~/local-llm-8gb-kit/make-profiles.py` to add its profile.

**Using it from your phone or another computer, and agent chats.** Run `lmdash-cli setup` (or open
http://127.0.0.1:3000/setup on this computer). It asks a few questions: it sets a password for the dashboard, lets you
reach it from your other devices with Tailscale (no domain needed; it then checks the dashboard answers there and asks
for its password), and turns on agent chats (an AI agent working in folders you choose, from the dashboard's chat). The
step-by-step guide: `~/llm-lab/dashboard/docs/REMOTE-ACCESS-AND-AGENTS.md`. A web address on your own domain
(Cloudflare) is optional and advanced: its section 4, by hand. Until you set it up, the dashboard stays on this
computer only.

## What was measured (8 GB, q4_0 K/V cache, PrismML llama.cpp)

The test GPU (an RTX 3060, the same Ampere generation as the 3070 Laptop) was held to what the laptop's 8 GB card has free. Since 11-27 that limit is calibrated to the laptop: 7,790 MiB on the 3060, where `llm-tune` reproduces what the laptop itself measured for Bonsai 2.5 27B (held 100,352, suggested 97,280, MTP off). Bonsai 2.5 27B, its Uncensored edit and the Qwen3.8-27B 1-bit files were measured in that limit, with prism-b12232. Ornith 1.5 9B and Bonsai 2 9B were measured earlier, under a tighter limit (an 8 GB card less a 200 MB safety margin, prism-b12178), so their numbers are on the low side.

**Context** is how much text the model keeps in view, in tokens. "Suggested" leaves a little room for memory that llama.cpp takes later in a session. A model filled to the last megabyte crashed that way in testing.

| Model file | MTP | Max context that held | Suggested by the launcher |
|---|---|---|---|
| Ternary-Bonsai-2.5-27B-PTQ1_0 (or the -mtp file with MTP off) | off | 100,352 | 97,280 |
| Ternary-Bonsai-2.5-27B-PTQ1_0-mtp | on | 52,224 | 50,176 |
| Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0-mtp | off | 96,256 | 96,256 |
| Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0-mtp | on | 53,248 | 50,176 |
| Ternary-Bonsai-2.5-27B-PTQ1_0-mtp, q8_0 K/V cache | off / on | 53,248 / 27,648 | 53,248 / 26,624 |
| Qwen3.8-27B-UD-IQ1_S | off | 87,040 | 84,992 |
| Qwen3.8-27B-UD-IQ1_M | off | 59,392 | 57,344 |
| Qwen3.8-27B-UD-IQ1_S, separate MTP head | on | 18,432 | 16,384 (MTP off by default) |
| Qwen3.8-27B-UD-IQ1_M, separate MTP head | on | none: it does not fit | not offered |
| Ornith-1.5-9B-Q4_K_M | off | 254,976 | 249,856 |
| Ornith-1.5-9B-Q4_K_M | on | 185,344 | 180,224 |
| Ternary-Bonsai-2-9B (PTQ1_0, or PQ2_0-MTP) | off / on | 262,144 (its maximum; only 4.6 / 5.9 GB used) | 262,144 |

**Speed on the test GPU**, in tokens per second, at three conversation lengths. Reading is how fast it takes in the conversation; writing is how fast it answers:

| Model | MTP | Reading 4k / 32k / deep | Writing 4k / 32k / deep |
|---|---|---|---|
| Bonsai 2.5 27B | off | 573 / 487 / 373 (86k) | 43 / 29 / 18 |
| Bonsai 2.5 27B | on | 533 / 465 / 441 (41k) | 86 / 61 / 65* |
| Ornith 1.5 9B | off | 1,726 / 1,511 / 989 (131k) | 56 / 47 / 29 |
| Bonsai 2 9B | off | 1,729 / 1,526 / 995 (131k) | 116 / 83 / 40 |
| Bonsai 2 9B | on | 1,403 / 1,366 / 865 (131k) | 136 / 108 / 78* |

\* **MTP's writing speed here is a best case.** It was measured continuing source code, where the draft head guesses right about 80% of the time. In normal agent work, expect roughly 1.5 to 1.9 times the MTP-off speed (PrismML's figure for Bonsai 2.5).

**Writing speed in the calibrated limit** (11-27, q4_0, tokens per second, writing 3,072 tokens after a 9,000 to 20,000-token prompt):

| Model | MTP on | MTP off |
|---|---|---|
| Bonsai 2.5 27B | 62.3 (at 50,176) | 34.0 (at 97,280) |
| Bonsai 2.5 27B Uncensored | 57.3 (at 50,176) | 34.1 (at 50,176) |
| Qwen3.8-27B UD-IQ1_S | 36.3 (at 16,384) | 26.8 (at 84,992) |
| Qwen3.8-27B UD-IQ1_M | does not fit | 22.7 (at 57,344) |

**On this laptop** (measured with `llm-tune` on 11-24, MTP off, images on the CPU):

| Model file | Max context that held | Suggested | Reading 4k / 32k / deep | Writing 4k / 32k / deep |
|---|---|---|---|---|
| Ternary-Bonsai-2.5-27B-PTQ1_0 | 100,352 | 97,280 | 257 / 198 / 144 (88k) | 13.6 / 7.5 / 4.8 |
| Ornith-1.5-9B-AD-Q5_K-Q4_K | 240,640 | 235,520 | 734 / 447 / 317 (212k) | 13.1 / 10.2 / 4.7 |
| Ternary-Bonsai-2-9B-PQ2_0 | 262,144 | 262,144 | 833 / 574 / 332 (236k) | 28.4 / 20.2 / 6.4 |

- **Context:** this laptop's card holds about 10,000 more tokens than the test card did. The test card was held back with a safety margin, while on this laptop the desktop runs on the Intel graphics, so the model has nearly all of the NVIDIA card's memory. The launcher uses this laptop's own numbers from now on.
- **Speed:** this laptop's card ran at a third to half of the test card's speed. That test card was a desktop RTX 3060 in an external box with its own fans.
- **Why:** a laptop GPU under a long, full load heats up to its limit (87 °C) and then cuts its clocks. Our test laptop's RTX 4090, running the same kind of work, sat at 88 to 89 °C with its clocks at 500 to 630 MHz of a possible 3,105.
- **What that means:** these numbers were measured over two hours of nonstop load, so they are most likely this laptop's heat-limited speed. Expect shorter jobs to run faster, until the GPU heats up.

**To check whether your GPU is slowing itself,** run this in a second terminal while a model is writing (Ctrl-C stops it):

```bash
nvidia-smi --query-gpu=temperature.gpu,clocks.sm,clocks.max.sm,power.draw,clocks_throttle_reasons.sw_thermal_slowdown,clocks_throttle_reasons.hw_power_brake_slowdown --format=csv -l 2
```

- **Thermal slowdown `Active`, with the temperature near 87:** that's the heat. Raise the back of the laptop for airflow, keep the vents clear, or use a cooling pad.
- **Power brake `Active`:** the charger can't supply enough. Use the full-size Lenovo charger the laptop came with, not a USB-C one.

**Images.** With the image file loaded on the CPU, Bonsai 2.5 still held 90,112 tokens with no extra GPU memory. Reading a 320×240 image and answering about it took about 3 seconds on the test machine's CPU. This laptop's CPU is older, so expect a little longer, and longer again for bigger images.

### Coding tests

Each model got the same 14 real bugs from four web apps. Hidden tests decided pass or fail, and each bug was described the way a user would report it.

The test conditions:
- one try per bug, with a 2-hour limit;
- the GPU held to 8 GB, with MTP off;
- the context from the table above, and the launcher's slim system prompt.

| Model | Bugs fixed (of 14) | Typical time per bug | Longest |
|---|---|---|---|
| Bonsai 2.5 27B | 11 | 38 min | 2 h (the limit) |
| Bonsai 2 27B | 11 | 38 min | 2 h (the limit) |
| Ornith 1.5 9B | 3 | 14 min | 1 h 30 min |
| Bonsai 2 9B | 2 | 3 min | 23 min |

- **The limit:** two of Bonsai 2.5's fixes and one of Bonsai 2's were in place just as the 2-hour limit hit. They count as fixed, since there is no limit in real use.
- **27B vs 27B:** with one try per bug, a gap of one or two bugs is noise. The two 27B models are equally strong here.
- **The 9B models:** both are far behind.
  - Bonsai 2 9B usually finished within minutes with a fix that didn't work.
  - Ornith often repeated itself without changing anything until it was stopped.
- **Speed:** each model ran half its bugs on the RTX 3060 and half on an RTX 4090 Laptop, also held to 8 GB. This laptop measured slower than both (see *On this laptop*), so runs on it will take longer.
- **Plugins:** the tests used an earlier version of the compaction plugin in place of the task driver, and ran the 27B models at 90,112 tokens of context; the launcher now suggests 97,280. A later test of the launcher's own setup was stopped partway, in favour of a new system prompt. On the 8 bugs it finished, every setup fixed 7 or 8, so the plugins made no clear difference there.
- **The new system prompt (v1):** on two tests that each hold several bugs, Bonsai 2.5 27B fixed 7 of 9 and 4 of 6 with it, against 4 of 9 and 2 of 6 with opencode's own prompt: 11 of 15 against 6 of 15. On single bugs the two were about level so far. This kit now uses v1.3 (see *What changed*). The new models are being tested with v1 and the checklist-and-request parts of the compaction plugin.

Every model runs with its makers' recommended sampling settings, which the launcher sets itself, all five of them each time:

| Model | temperature | top-p | top-k | min-p | presence penalty |
|---|---|---|---|---|---|
| Bonsai 2.5 27B (and the Uncensored edit), as its files say | 1.0 | 0.95 | 20 | 0.05 | 0 |
| Bonsai 2 9B | 1.0 | 0.95 | 20 | 0 | 1.0 |
| Ornith 1.5 9B, and 35B-A3B on PolyStrata (its "precise coding" setting) | 0.6 | 0.95 | 20 | 0 | 0 |
| Qwen 3.6 35B-A3B on PolyStrata (its generation settings) | 1.0 | 0.95 | 20 | 0 | 0 |
| Gemma 4 26B-A4B on PolyStrata (Google's card) | 1.0 | 0.95 | 64 | 0 | 0 |
| Qwen3.8-27B, and its EXL3 version (its generation settings) | 1.0 | 0.95 | 20 | 0 | 0 |
| Inkling 2 Mini on PolyStrata (its generation settings: temperature only) | 1.0 | 1.0 | 0 (no limit; PolyStrata keeps 64) | 0 | 0 |

Where a model's file carries its makers' sampling, the launcher uses those values. The Bonsai 2.5 27B files say min-p 0.05; the coding tests above ran it with 0. No maker gives a min-p for Qwen 3.6, Gemma 4 or Qwen3.8-27B, so it is set to 0; the earlier llama.cpp tests of Qwen 3.6 and Gemma 4 ran with llama.cpp's own default, 0.05. Ornith keeps its card's 0.6 for now; its 35B-A3B files say 1.0, and a test of both is running.


## What the launcher changes on your machine

- **`~/.config/opencode/opencode.json`:** it adds the model under a `llama-local` provider, with its context limit. The file is backed up once, to `opencode.json.bak-llm-launch`.
- **The opencode sessions it starts also get the following,** which is not saved in your opencode config. Opening opencode yourself gives you stock opencode, with these models available. Stock opencode has no task driver, so a long session there can lose your request when opencode summarizes it: start coding sessions with `llm-launch`. The list comes from `kit.json`, and a kit update can change it. The launcher prints the current setup's name as opencode starts.
  - **The v1.3b system prompt** (`v1-3b.md`, delivered by `system-prompt.js`; both from the task driver's release v0.4.4c, kept in `~/.config/llm-launch/plugins/` and checked by their sha256). It replaces opencode's own general instructions. Opencode's lines about the model and the environment, your project's `AGENTS.md` instructions and the list of skills all stay as opencode writes them, in the one system message.
  - **The task driver** v4.4c (release v0.4.4c of github.com/kylebakerio/opencode-task-driver, kept as `~/.config/llm-launch/plugins/opencode-task-driver-0.4.4c.js` and checked by its sha256; focus mode, every option at its default, in every mode). The model first chooses between several tasks and one, then investigates; a change to a file waits until the task has a short step list. Several separate tasks are filed as tasks and worked one at a time, each on a clean slate with a short handoff from the tasks before, and a report for you. When a request changed a file, the driver asks once more about edge cases it may have missed (`llm-launch --edge-check off` turns that off). After a summary it brings back the current task, and it handles the turn after the summary itself. It sends its follow-ups into the session itself. How it treats what you type depends on the mode (see *How the agent works*).
  - **opencode's sub-agent tool is off** in these sessions (`tools.task` false, `permission.task` deny), as in the lab's tests of v4.4. A plain session (the Fastest setup) keeps it.
  - **No cap on the length of one answer** (`OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX`). The model entry's output limit is the whole context.
  - **The interaction-mode plugin** (`plugins/interaction-mode.js`), started in the mode you chose. In autonomous mode it changes nothing in the prompt and leaves the question tool out. Plan first and interactive (untested) replace the prompt's *Questions* section. It adds the `/autonomous`, `/plan-first` and `/interactive` commands, and records each switch in `~/.local/share/opencode/interaction-mode/`.
  - **The task list in the sidebar** (`plugins/driver-tui-0.2.0.tsx`, a plugin for opencode's window only), in place of opencode's Todo panel. The launcher writes it to `~/.config/llm-launch/tui.json` and names that file in `OPENCODE_TUI_CONFIG` for its own sessions. Your own `~/.config/opencode/tui.json` still applies and is not touched. `llm-launch --sidebar off` turns it off.

- **`~/.profile` and `~/.bashrc`** (`install-lmdash.sh`): one marked block in each that puts `~/.local/bin` on the PATH, for `llm-launch`, `lmdash` and `lmdash-cli`.
- **`~/.config/llm-launch/`:** your choices (the RAM budget, the sidebar and Inkling's thinking level among them), downloaded plugins (the task driver), `tui.json` for the sidebar, and `llm-tune`'s measurements.
- **`~/models/<repo>/`:** the models you download from the launcher's menu.
- **`~/polystrata/`:** PolyStrata, if you installed it, with each model's tokenizer, made once from the model file.
- **`~/.cache/llm-launch/`:** the model server's logs.
