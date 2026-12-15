#!/usr/bin/env python3
"""llm-launch: run a local model on an 8 GB NVIDIA laptop GPU and open opencode on it.

    python3 llm-launch.py            (run it from the project folder you want opencode to work in)
    python3 llm-launch.py --update         get the latest kit from GitHub (new plugins, a new tested setup); the launcher
                                           also checks at each start and asks (--no-update skips that)
    python3 llm-launch.py --fetch-plugins  get the plugins kit.json names (setup.sh does this; so does each launch)
    python3 llm-launch.py --download       the download menu (the models this kit tested, pinned and checked by sha256)
    python3 llm-launch.py --add-dir DIR    also look for models in DIR
    python3 llm-launch.py --results        the measurements llm-tune saved on this machine (context that fits, speed)
    python3 llm-launch.py --ram            how much system RAM a model that runs partly from RAM may use (asked the first
                                           time such a model is chosen; this asks again)
    python3 llm-launch.py --sidebar off    no task list in opencode's sidebar (on brings it back)
    python3 llm-launch.py --edge-check off no last question about missed edge cases after a change (on brings it back)
    python3 llm-launch.py --improve-check off  no closing question about easy improvements to propose (on brings it back)
    python3 llm-launch.py --images on      models that can read images start with their image file (off by default here:
                                           text only, more room on the GPU and in RAM)
    python3 llm-launch.py --hf-status      Hugging Face: signed in or not, and as whom (JSON; the dashboard's sign-in box uses
                                           it with --hf-login --token-stdin and --hf-logout --json)
    python3 llm-launch.py --keep-free on   keep 8 GB of RAM free for other programs while a model on PolyStrata runs (it writes
                                           more slowly; off, the default: it takes the RAM free when it starts)
    python3 llm-launch.py --thinking high  how much Inkling 2 Mini thinks before it answers: low, balanced (the default),
                                           medium, high or max. This start uses it and keeps it as the default (the
                                           question still comes when you choose Inkling, with it pre-selected)
    python3 llm-launch.py --inventory      find the models this kit tested anywhere in your home folder, say what is known
                                           about each, and add their folders to the search path (setup.sh runs this)
    python3 llm-launch.py --attach [--port N]
                                     a model server is already running (e.g. started from LM-Dash): just open opencode on
                                     it, with the same opencode setup (the port: the dashboard's running config, else 8080)

It asks, in order:
  1. which model (the .gguf files in your Hugging Face download folder and in ~/models)
  2. MTP on or off (only for models that have an MTP head)
  3. images on the CPU or the GPU (only when the model has an image projector file next to it)
  4. how much context (it suggests the largest that was tested to fit in 8 GB; for a model it has no number for, you
     enter one, and it remembers what you entered for that model next time)
then it adds the model to your opencode config, starts llama-server, and starts opencode pointed at it. When you leave
opencode, it stops the server.

Server settings that match the tested setup: all layers on the GPU, flash attention, one request at a time, the model's
own recommended sampling written out in full; the K/V cache q8_0 where it holds the model's context, q4_0 where it does
not (never f16).
opencode gets the plugins and settings kit.json names, for these sessions only. Today (kit.json "setups": one, for every
model, with no question offering another; Kyle 11-28; since 12-08 v4.4 + v1.3b, the lab's released default; v4.4b adds the closing edge check):
  - task driver: the v1.3b system prompt in place of opencode's own
    instructions (system-prompt.js + v1-3b.md, both from the driver's release below; your project's AGENTS.md is kept) with task driver v4.4c
    (opencode-task-driver 0.4.4c, the build the lab's v4.4c runs use) in focus mode, every option at its default
    (first a choice, start_multi_task or start_single_task; then the model investigates, and a file change waits for a
    short step list for that task; several separate tasks are filed as a task list and worked one task at a time; it
    handles the turn after a summary and, in the TUI, sends its own follow-ups), with opencode's sub-agent tool off (the
    setup's own opencode settings, as the lab ran it). It reads the interaction mode: in plan-first and interactive a typed answer
    joins the request or becomes a note on the current task. The driver, system-prompt.js and v1-3b.md are no copies in
    this kit: they are the driver's own GitHub release (github.com/kylebakerio/opencode-task-driver, v0.4.4c), downloaded once into
    ~/.config/llm-launch/plugins/, each used only if its sha256 matches kit.json's (setup.sh, --fetch-plugins and an
    update fetch them, and a start fetches what is missing; offline, the kept copies are used).
  - plugins/interaction-mode.js: the launcher asks at each start how the agent should work: autonomous
    (the tested mode and the default: the prompt exactly as tested), plan first (it asks its questions up front, then
    works on its own; untested) or interactive (it asks its questions up front and as they come up; untested).
    /autonomous, /plan-first and /interactive switch it inside opencode.
  - plugins/driver-tui-0.2.0.tsx (kit.json "sidebar"): the driver's task list in the sidebar of opencode's window, in
    place of opencode's Todo panel; a click on a task, or /tasks, opens its details. It only reads the driver's state
    file; the model never sees it.
A newer tested setup arrives as a kit update (--update).
EXL3 models (experimental): a folder whose config.json says quant_method "exl3" runs on TabbyAPI + exllamav3 instead
(install-exl3.sh installs them into ~/exl3); the launcher writes TabbyAPI's config.yml with the lab's settings.
The mixture-of-experts models (Qwen 3.6 / Ornith 1.5 35B-A3B, Gemma 4 26B-A4B, Inkling 2 Mini) run on PolyStrata
(experimental; install-polystrata.sh installs it into ~/polystrata): the launcher writes its run config (POLY).
Files it writes: ~/.config/llm-launch/ (your choices, downloaded plugins, llm-tune's measurements), ~/.cache/llm-launch/
(server logs), and the model entry in ~/.config/opencode/opencode.json (a backup is kept next to it the first time).
Python 3.8+, standard library only.
"""
import glob, json, os, re, shutil, signal, socket, struct, subprocess, sys, time, urllib.request

HOME = os.path.expanduser("~")
STATE_DIR = os.path.join(HOME, ".config", "llm-launch")
STATE_FILE = os.path.join(STATE_DIR, "state.json")
KIT = os.path.dirname(os.path.abspath(__file__))
KIT_JSON = os.path.join(KIT, "kit.json")           # the opencode setup for these sessions: plugins, options, settings
TUI_JSON = os.path.join(STATE_DIR, "tui.json")     # the sidebar in opencode's window, for these sessions only
PLUGIN_DIR = os.path.join(STATE_DIR, "plugins")    # downloaded plugins (checked by sha256)
SETUP_VERSION_FILE = os.path.join(STATE_DIR, "setup_version")   # the kit.json setup_version setup.sh last ran for
LOG_DIR = os.path.join(HOME, ".cache", "llm-launch")
OC_CONFIG = os.path.join(HOME, ".config", "opencode", "opencode.json")
PROVIDER = "llama-local"
KV = "q4_0"                 # K/V cache type used in every tested number below (the keys of those measurements)
# Kyle 11-27: never an f16 K/V cache on the kit's laptop. q8_0 by default; q4_0 only where q8_0 does not hold the context the
# kit gives the model (the tested or measured one; a smaller context typed at the launcher gets q8_0 where it holds). Dense models:
# the cache type follows the context (q8_0 up to what it holds, q4_0 above). (Mixture-of-experts models run on
# PolyStrata, POLY below: q8_0 there, Gemma 4's int8.)
KV_DEFAULT = "q8_0"
VRAM_FIT_MIB = 7800         # GPU memory a model may fill on the 8 GB card, for the q8_0 estimate below (8 GB less the driver's part)
DEFAULT_PORT = 8080

# Tested on an RTX 3060 held to what the 8 GB RTX 3070 Laptop offers, q4_0 K/V: the largest context that loaded AND held
# through a prompt filling it, and the context llm-tune suggests from that (3,072 less: llama.cpp takes a little more
# during a session). Since 11-27 the limit is calibrated to the laptop itself (its display runs on the Intel GPU, so the
# NVIDIA card is free): 7,790 MiB on the 3060, where llm-tune reproduces what it measured on the laptop for Bonsai 2.5 27B
# (held 100,352, suggested 97,280, MTP off), PrismML prism-b12232. Bonsai 2.5 27B (both files), its Uncensored edit and
# the Qwen3.8-27B 1-bit files were measured in that limit; Ornith 1.5 9B and Bonsai 2 9B under the earlier, tighter one
# (8192 MiB less the driver's part and a 200 MiB margin, prism-b12178), which leaves their numbers on the low side (Bonsai
# 2 9B's is its own maximum anyway). Keyed by file name. "estimated": the settings whose number is worked out, not run in
# the calibrated limit. "mtp_on" is None when MTP does not fit usefully; "mib_per_1k" (VRAM per 1,000 tokens of context)
# shrinks the suggestion when images go on the GPU. The largest contexts that held are in the comments.
RECOMMENDED = {
    "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf":      {"mtp_off": 97280, "mib_per_1k": 18.55},                  # held 100352 (on the laptop itself)
    # q8: the contexts the 8-bit (q8_0) K/V cache held there, measured (with MTP off / on)
    # mtp_default False (Kyle 11-28): MTP off at the full context. On the same 3 problems, MTP on both ways and only the
    # context differing, the 50K runs compacted 6-15 times against 0-2 at 97K, wrote about twice the tokens and took 1.7-
    # 3.4x as long, for the same quality (2/3 both). To be revisited with drafting + the 2-bit K/V cache.
    "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf":  {"mtp_off": 97280, "mtp_on": 50176, "mib_per_1k": 18.55, "mtp_default": False,
                                                "q8": {"mtp_off": 53248, "mtp_on": 26624}},              # held 101376 / 52224
    "Ornith-1.5-9B-Q4_K_M.gguf":               {"mtp_off": 249856, "mtp_on": 180224, "mib_per_1k": 9.77}, # max 254976 / 185344 (earlier limit)
    # used_mib: the GPU memory these used at that context (q4_0), where the model's own maximum, not the card, set the
    # context: the q8_0 estimate adds the bigger cache to it
    "Ternary-Bonsai-2-9B-PTQ1_0.gguf":         {"mtp_off": 262144, "mib_per_1k": 9.77, "used_mib": {"mtp_off": 4710}},   # the model's own max; 4.6 GB used
    # mtp_default False (Kyle's rule, 11-28): with MTP on it read the prompt slower (1,403 vs 1,729 tokens/s)
    "Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf": {"mtp_off": 262144, "mtp_on": 262144, "mib_per_1k": 11.8, "mtp_default": False,
                                                "used_mib": {"mtp_off": 5120, "mtp_on": 6042}},                         # 5.0 / 5.9 GB used
    # not measured, inferred: the same Bonsai 2 9B weights, packed between the tested PTQ1_0 (4.6 GB used at 262k) and the
    # PQ2_0-MTP file (5.0 GB used at 262k with MTP off), so 262k leaves ~3 GB spare on an 8 GB card
    "Ternary-Bonsai-2-9B-PQ2_0.gguf":          {"mtp_off": 262144, "mib_per_1k": 9.77, "inferred": True},
    "Ternary-Bonsai-2-9B-Q2_0.gguf":           {"mtp_off": 262144, "mib_per_1k": 9.77, "inferred": True},
    # (Bonsai 2 27B was measured too, and dropped 11-25: Bonsai 2.5 27B does as well and adds images and MTP)
    # the uncensored edit of Bonsai 2.5 27B (kelsey1337's MTP repack), measured with MTP off and on; MTP off: the lower
    # of two fits in the limit (100,352 held in one, 96,256 in the other)
    "Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0-mtp.gguf": {"mtp_off": 96256, "mtp_on": 50176, "mib_per_1k": 18.55, "mtp_default": False},   # held 96256 / 53248
    # Qwen3.8-27B in 1 bit (unsloth). Its MTP head is a separate 1.3 GB file. Measured in the limit with it: IQ1_S holds
    # 16,384 tokens (MTP off by default: "mtp_default", pending Kyle's ruling), IQ1_M none ("mtp_no_fit": not offered,
    # unless llm-tune measures that it fits on this machine)
    "Qwen3.8-27B-UD-IQ1_S.gguf":               {"mtp_off": 84992, "mtp_on": 16384, "mib_per_1k": 18.55, "mtp_default": False, "mtp_pending": True},  # held 87040 / 18432
    "Qwen3.8-27B-UD-IQ1_M.gguf":               {"mtp_off": 57344, "mtp_on": None, "mib_per_1k": 18.55, "mtp_no_fit": True},     # held 60416 / none
}
# What the lab measured for MTP's writing speed (tokens/s written, MTP on vs off; Kyle 11-27: drafting is never on by
# default where it measured slower, and the question says "not measured yet" where it was not measured faster). The
# first matching file name prefix wins. Drafting on with a smaller context is a default under test: it goes if it costs
# answer quality or total time.
MTP_SPEED = [
    ("Ternary-Bonsai-2.5-27B-Uncensored", "it writes faster (57 vs 34 tokens/s), but the smaller context it leaves made our runs take 2 to 3 times longer overall"),
    ("Ternary-Bonsai-2.5-27B", "it writes faster (62 vs 34 tokens/s), but the smaller context it leaves made our runs take 2 to 3 times longer overall"),
    ("Ternary-Bonsai-2-9B", "it writes faster (136 vs 116 tokens/s), but read the prompt slower with it (1,403 vs 1,729 tokens/s)"),
    ("Qwen3.8-27B-UD-IQ1_S", "measured faster: 36 vs 27 tokens/s written"),            # in the limit, at 16,384 / 84,992
]


def mtp_speed(name):
    return next((t for pre, t in MTP_SPEED if name.startswith(pre)), "not measured yet")
# the files the numbers above were measured with, per model (shown when a different file of that model is found)
TESTED_FILES = {"Ternary-Bonsai-2.5-27B": "PTQ1_0 (or PTQ1_0-mtp)", "Ternary-Bonsai-2-9B": "PTQ1_0 or PQ2_0-MTP-Q8_0",
                "Ornith-1.5-9B": "Q4_K_M", "Qwen3.8-27B": "UD-IQ1_S or UD-IQ1_M (unsloth; being tested)"}
# files being tested for 8 GB that have no numbers yet: you choose their context, llm-tune --fit measures them (none
# now: the Qwen3.8-27B 1-bit files were measured 11-27)
BEING_TESTED = set()
# Each model's own recommended sampling (thinking mode; Ornith: its "precise coding" set), from the model cards and the
# GGUF files' general.sampling keys, as llama-server flags: always all five (temperature, top-p, top-k, min-p, presence
# penalty) and never greedy (Kyle 11-27). Each GGUF's own general.sampling values win where the file has them (the
# Bonsai 2.5 27B files, stock and uncensored, say min-p 0.05; the earlier tests ran it with 0); 0 only where no maker
# gives a value (min-p for Qwen3.8-27B). Ornith keeps its card's "precise coding" temperature 0.6 until the lab's
# temperature test. tests/test_kit.py holds the values read from the pinned files' headers. A file not listed gets its
# GGUF's values. (The PolyStrata models' sampling is in POLY.)
SAMPLING = {
    "Ternary-Bonsai-2.5-27B": "--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.05 --presence-penalty 0",           # its GGUF's general.sampling
    "Ternary-Bonsai-2-27B": "--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.05 --presence-penalty 0",
    "Ternary-Bonsai-2-9B": "--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 1.0 --repeat-penalty 1.0 --repeat-last-n 64",
    "Ornith-1.5": "--temp 0.6 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0",
    "Qwen3.8-27B": "--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0",            # its generation_config (also in unsloth's GGUF)
}
# llama.cpp's own sampling defaults, passed explicitly for a file that says nothing about its makers' sampling
ENGINE_SAMPLING = {"temp": 0.8, "top_p": 0.95, "top_k": 40, "min_p": 0.05}
# MTP draft length: PrismML's preset for Bonsai 2.5 27B; 2 for the rest
DRAFT_N = {"Ternary-Bonsai-2.5-27B": 3}
# MTP heads that come as a separate file instead of inside the model file: unsloth's Qwen3.8-27B GGUFs ship one head,
# MTP/mtp-Qwen3.8-27B-Q4_0.gguf, for every packing of the model (its own file holds no MTP layer). llama-server loads it
# as the draft model of draft-mtp (-md FILE --spec-type draft-mtp; PrismML's build reads a file without the trunk layers
# as MTP-only). Model file name prefix -> the head's path relative to the model's folder.
MTP_HEADS = {"Qwen3.8-27B-": "MTP/mtp-Qwen3.8-27B-Q4_0.gguf"}
CACHE_RAM_MIB = 2048      # LLAMA_ARG_CACHE_RAM: llama.cpp's prompt cache in system RAM (every tested run used 2048)
RAM_ANON_MIB = 1024       # the server's own working memory in system RAM, besides the weights it maps (0.6-1.0 GiB measured)
RAM_HEADROOM_MIB = 1024   # system RAM to leave free besides the server: opencode and the desktop
# The RAM budget (the PolyStrata models only; asked once, kept in state.json as ram_budget_mib, changed with --ram): how
# much system RAM the model server may use. The suggestion leaves RAM_LEAVE_MIB (at least; a fifth of the RAM on a bigger
# machine) for the desktop, opencode and a browser.
RAM_LEAVE_MIB = 3584
KV_BITS = {"q8_0": 8.5, "q4_0": 4.5}      # bits per value of each K/V cache type (the dense models' q8_0 estimate)
DISK_MARGIN = 5 * 10**9   # free disk to keep after a download
# models worth having, for the download menu: each pinned to a repository revision, every file checked by its sha256
# (files: name, bytes, sha256; the first is the model, then its image projector if any). new: offered once after a kit
# update brings it.
HF = "https://huggingface.co"
# Qwen 4 35B-A3B (Kyle 12-07: the kit puts Qwen 4 first): unsloth's files at revision 85a51187, the revision PolyStrata
# pins and the lab measured (unsloth's main replaced the first part's bytes later that day). Each size is two files: the
# model, and its n-gram table (the second part), which is the same file in every size: a size downloaded after the other
# links the table already here instead of downloading 11.5 GB again (shared_file).
QWEN4_REPO, QWEN4_REV = "unsloth/Qwen4-35B-A3B-GGUF", "85a51187d937d87d799be9a10fa30732ee31432c"
# Kyle 12-09: "yes download the q8 ngram table and use that ... We should make that the default everywhere. It gets read off
# of ssd, so it's a free upgrade, effectively." The table in the UD sizes' part 2 is IQ4_NL (QWEN4_TABLE_IQ4NL); the kit
# now gets the Q8_0 one in its place (Unsloth: as good as BF16, about 6% better than IQ4_NL): UD-Q6_K's part 2, which is
# byte for byte Unsloth's engram Q8_0 table stamped as part 2 of 2, saved under each size's own part-2 name. PolyStrata
# reads the table from the file as it runs (a map of it, or --ple-direct), not into RAM: 21.8 GB on the SSD, no more RAM.
QWEN4_TABLE_IQ4NL = (11520258240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4")
QWEN4_TABLE = (21760487616, "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e")    # Q8_0 (part 2)
QWEN4_TABLE_REMOTE = (QWEN4_REV, "UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00002-of-00002.gguf")


def _qwen4_download(size, bytes1, sha1, label):
    one, two = (f"Qwen4-35B-A3B-{size}-0000{i}-of-00002.gguf" for i in (1, 2))
    return {"label": label, "repo": QWEN4_REPO, "rev": QWEN4_REV, "new": "2026-12-07", "needs": "polystrata",
            "remote": {one: (QWEN4_REV, f"{size}/{one}"), two: QWEN4_TABLE_REMOTE},
            "files": [(one, bytes1, sha1), (two,) + QWEN4_TABLE]}


DOWNLOADS = [
    _qwen4_download("UD-IQ4_XS", 20516282464, "513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c",
                    "Qwen 4 35B-A3B UD-IQ4_XS (PolyStrata)"),
    _qwen4_download("UD-IQ3_XXS", 17214963808, "5dd9d1b30830d9573649aa1d2d2e5a6533e2f6c8eba27bd6e042c6a2adb50ecb",
                    "Qwen 4 35B-A3B UD-IQ3_XXS (PolyStrata)"),
    {"label": "Bonsai 2.5 27B PTQ1_0 (the 8 GB file) + image file", "repo": "prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
     "rev": "28a7093cc25bc151cc2b284c5570f12ce343fdcf",
     "files": [("Ternary-Bonsai-2.5-27B-PTQ1_0.gguf", 5993834848, "929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe"),
               ("Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf", 629246976, "6807ede61d570bb86ba34b756a0fa109edc33668604de867c6ea6d8f1d631903")]},
    {"label": "Bonsai 2.5 27B PTQ1_0 with the MTP head + image file", "repo": "prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
     "rev": "28a7093cc25bc151cc2b284c5570f12ce343fdcf",
     "files": [("Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf", 6232818944, "e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431"),
               ("Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf", 629246976, "6807ede61d570bb86ba34b756a0fa109edc33668604de867c6ea6d8f1d631903")]},
    {"label": "Bonsai 2.5 27B Uncensored with the MTP head (kelsey1337's repack; being tested)",
     "repo": "kelsey1337/Ternary-Bonsai-2.5-27B-Uncensored-MTP-GGUF", "rev": "ad67f3e0770aefcdac514848ee3595d7edcdf7ad", "new": "2026-11-26",
     "files": [("Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0-mtp.gguf", 6232818944, "29331c5477242fad9f667cc428bcf18ab22f304ba6b02684bf9a37ae935e8e9c")]},
    # Qwen3.8-27B at 1 bit (unsloth's UD-IQ1 packings): the size of Bonsai 2.5 27B, as a comparison for it. Their MTP head
    # is a separate file in the same repo (MTP_HEADS), downloaded into the MTP folder next to the model.
    {"label": "Qwen3.8-27B UD-IQ1_S (1 bit, the size of Bonsai 2.5) + its MTP head file (being tested)", "repo": "unsloth/Qwen3.8-27B-GGUF",
     "rev": "4af51b3542f775b0a8e4b310bfb3f17e01c306c9", "new": "2026-11-27",
     "files": [("Qwen3.8-27B-UD-IQ1_S.gguf", 6192222208, "3895b6eaa91e705c06ad1938d16c22e86f073c6a67df86260a1da79be3d1f887"),
               ("MTP/mtp-Qwen3.8-27B-Q4_0.gguf", 1369590656, "50d9ce5a6da381bbcfb31061cf73df94a90e6faf8efeddee379a9cb8f1501c6e")]},
    {"label": "Qwen3.8-27B UD-IQ1_M (1 bit, a little bigger) + its MTP head file (being tested)", "repo": "unsloth/Qwen3.8-27B-GGUF",
     "rev": "4af51b3542f775b0a8e4b310bfb3f17e01c306c9", "new": "2026-11-27",
     "files": [("Qwen3.8-27B-UD-IQ1_M.gguf", 6729166848, "1b5165a7149ea51e683c8eaf23372188ad9fc9d1a795386f7a1b558acf847dc6"),
               ("MTP/mtp-Qwen3.8-27B-Q4_0.gguf", 1369590656, "50d9ce5a6da381bbcfb31061cf73df94a90e6faf8efeddee379a9cb8f1501c6e")]},
    # The mixture-of-experts models, on PolyStrata: each file pinned to the revision and sha256 PolyStrata's setup pins
    # (Inkling 2 Mini: unsloth's later revision, whose root files are the same bytes as setup's Mainline_Support files;
    # its draft model in the format PolyStrata reads comes from setup's own revision, "remote"). Gemma 4 and Inkling 2
    # come with their draft model; Qwen 3.6 and Ornith carry theirs in the file.
    # The menu recommends, for each model, the biggest size whose experts outside the GPU fit the RAM budget: on 16 GB the
    # sizes PolyStrata's setup picks for an 8 GB card and 16 GB of RAM; only that one is offered when new.
    {"label": "Qwen 3.6 35B-A3B UD-Q2_K_XL (PolyStrata; experimental)", "repo": "unsloth/Qwen3.6-35B-A3B-MTP-GGUF", "rev": "5bc3e238d916f48a861bac2f8a1990a0e9b7e98d", "new": "2026-11-27", "needs": "polystrata",
     "files": [("Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf", 12574128416, "ed7cda7e38985b4fcff76475865135039641d2bfbac3c169df15ca770f37fb0c")]},
    {"label": "Qwen 3.6 35B-A3B UD-Q3_K_M (PolyStrata; experimental)", "repo": "unsloth/Qwen3.6-35B-A3B-MTP-GGUF", "rev": "5bc3e238d916f48a861bac2f8a1990a0e9b7e98d", "new": "2026-11-27", "needs": "polystrata",
     "files": [("Qwen3.6-35B-A3B-UD-Q3_K_M.gguf", 17104402720, "8966dd0cd8c543c4228490a2a8b0e0814fc4f1e6a8e199ceed4de6754ae7b8e1")]},
    {"label": "Qwen 3.6 35B-A3B UD-Q4_K_M (PolyStrata; experimental)", "repo": "unsloth/Qwen3.6-35B-A3B-MTP-GGUF", "rev": "5bc3e238d916f48a861bac2f8a1990a0e9b7e98d", "new": "2026-11-27", "needs": "polystrata",
     "files": [("Qwen3.6-35B-A3B-UD-Q4_K_M.gguf", 22663387424, "0b21525e972670ed59e1812e170b27c26355381f0656ecc4e25617ece7dac58b")]},
    {"label": "Gemma 4 26B-A4B UD-Q2_K_XL (PolyStrata; experimental)", "repo": "unsloth/gemma-4-26B-A4B-it-GGUF", "rev": "c099eb48e663fd284577b04978a94ffccb261841", "new": "2026-11-27", "needs": "polystrata",
     "files": [("gemma-4-26B-A4B-it-UD-Q2_K_XL.gguf", 10546934240, "2a1d26dfe6ea00a467940a5728316af6edb366bbdba950d65b85d232392fb658"), ("MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf", 461766816, "6326fb9f5e487aa8dcdd313a091e3c67724cb2a666ec3b7d2895b5b26d93ed1b")]},
    {"label": "Gemma 4 26B-A4B UD-Q3_K_M (PolyStrata; experimental)", "repo": "unsloth/gemma-4-26B-A4B-it-GGUF", "rev": "c099eb48e663fd284577b04978a94ffccb261841", "new": "2026-11-27", "needs": "polystrata",
     "files": [("gemma-4-26B-A4B-it-UD-Q3_K_M.gguf", 12728497888, "811882f6df81c8ea204a5d382f196d6bd601245091786912d4c70df41cdfa052"), ("MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf", 461766816, "6326fb9f5e487aa8dcdd313a091e3c67724cb2a666ec3b7d2895b5b26d93ed1b")]},
    {"label": "Gemma 4 26B-A4B UD-Q4_K_M (PolyStrata; experimental)", "repo": "unsloth/gemma-4-26B-A4B-it-GGUF", "rev": "c099eb48e663fd284577b04978a94ffccb261841", "new": "2026-11-27", "needs": "polystrata",
     "files": [("gemma-4-26B-A4B-it-UD-Q4_K_M.gguf", 16947541728, "f2c28b3dc4776931ac6f879e11f203dec637ea0f14267a86ec8f6165f63f293f"), ("MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf", 461766816, "6326fb9f5e487aa8dcdd313a091e3c67724cb2a666ec3b7d2895b5b26d93ed1b")]},
    {"label": "Inkling 2 Mini UD-Q2_K_XL (PolyStrata; experimental)", "repo": "unsloth/Inkling-2-Mini-GGUF", "rev": "8078d149286eec7193795413b9e0643da6d11fa1", "new": "2026-11-27", "needs": "polystrata", "remote": {"dspark-Inkling-2-Mini-Q8_0.gguf": ("ea0c79b2ecd73669e774c8519b79bfabfddbc027", "dspark-Inkling-2-Mini-Q8_0.gguf")},
     "files": [("Inkling-2-Mini-UD-Q2_K_XL.gguf", 9138716608, "b42841608ea380ddde5a3f1125081357128a3c71b80d006246de4e31292fc6c1"), ("dspark-Inkling-2-Mini-Q8_0.gguf", 402278560, "2ec78510da837e8fc3be54a14757a0c5fbd2d8d9e85a0d92853fafdf674f3773")]},
    {"label": "Inkling 2 Mini UD-Q3_K_XL (PolyStrata; experimental)", "repo": "unsloth/Inkling-2-Mini-GGUF", "rev": "8078d149286eec7193795413b9e0643da6d11fa1", "new": "2026-11-27", "needs": "polystrata", "remote": {"dspark-Inkling-2-Mini-Q8_0.gguf": ("ea0c79b2ecd73669e774c8519b79bfabfddbc027", "dspark-Inkling-2-Mini-Q8_0.gguf")},
     "files": [("Inkling-2-Mini-UD-Q3_K_XL.gguf", 13631779296, "e2d03e8c92ac21cff0e3309b95f40dfd27d1825184f0d2bc09db249797273639"), ("dspark-Inkling-2-Mini-Q8_0.gguf", 402278560, "2ec78510da837e8fc3be54a14757a0c5fbd2d8d9e85a0d92853fafdf674f3773")]},
    {"label": "Inkling 2 Mini UD-Q4_K_XL (PolyStrata; experimental)", "repo": "unsloth/Inkling-2-Mini-GGUF", "rev": "8078d149286eec7193795413b9e0643da6d11fa1", "new": "2026-11-27", "needs": "polystrata", "remote": {"dspark-Inkling-2-Mini-Q8_0.gguf": ("ea0c79b2ecd73669e774c8519b79bfabfddbc027", "dspark-Inkling-2-Mini-Q8_0.gguf")},
     "files": [("Inkling-2-Mini-UD-Q4_K_XL.gguf", 17629760736, "e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3"), ("dspark-Inkling-2-Mini-Q8_0.gguf", 402278560, "2ec78510da837e8fc3be54a14757a0c5fbd2d8d9e85a0d92853fafdf674f3773")]},
    # Kyle 12-03 (the dashboard's saved configs: "Strongest" is Inkling 2 Mini UD-IQ4_XS at max thinking with the task
    # driver): the size the lab's thinking-level tests ran, from the revision PolyStrata's setup pins (its Mainline_Support
    # file, kept as .gguf; the same bytes on main), with the DSpark draft model. Never offered at start (no "new"): the
    # Strongest config offers it. On 16 GB of RAM part of its experts are read from the SSD as needed: the same answers, slower.
    {"label": "Inkling 2 Mini UD-IQ4_XS (PolyStrata; experimental)", "repo": "unsloth/Inkling-2-Mini-GGUF", "rev": "ea0c79b2ecd73669e774c8519b79bfabfddbc027", "needs": "polystrata",
     "remote": {"Inkling-2-Mini-UD-IQ4_XS.gguf": ("ea0c79b2ecd73669e774c8519b79bfabfddbc027", "Mainline_Support/Inkling-2-Mini-UD-IQ4_XS.gguf_file")},
     "files": [("Inkling-2-Mini-UD-IQ4_XS.gguf", 15733756512, "374970bf6f151fc50da49419751c3e77b82e373a3b9445ded617bd386cd12163"), ("dspark-Inkling-2-Mini-Q8_0.gguf", 402278560, "2ec78510da837e8fc3be54a14757a0c5fbd2d8d9e85a0d92853fafdf674f3773")]},
    # Kyle 11-28: AtomicChat's uncensored edit of Inkling 2 Mini (Apache-2.0; a rank-1 edit of thinkingmachines/Inkling-2-
    # Mini; KLD to the original BF16 0.0235 against 0.0205 for the unedited AD-IQ3_S, per its card), as an experimental
    # option only: no "new" (never offered at start), never a recommended pick. No draft model (drafting is off for it).
    {"label": "Inkling 2 Mini Uncensored AD-IQ3_S (AtomicChat; PolyStrata; experimental)", "repo": "AtomicChat/Inkling-2-Mini-Uncensored-GGUF",
     "rev": "c5667da36fe35da026fbee394d00547a921e98ab", "needs": "polystrata",
     "files": [("Inkling-2-Mini-Uncensored-AD-IQ3_S.gguf", 13340510176, "23a8e6792481b6f1d0ebad51399e9ee2a2c2be8525b09ed1ae6737811159f892")]},
    {"label": "Qwen3.8-27B EXL3 1.75 bits per weight (turboderp; EXL3 engine, experimental)", "kind": "dir",
     "repo": "turboderp/Qwen3.8-27B-exl3", "rev": "2c1a38c2de43eab08cc8fba99656dc488e698cfb", "subdir": "turboderp__Qwen3.8-27B-exl3__SCP_1.75bpw", "needs": "exl3",
     "new": "2026-11-26",
     "files": [
               (".gitattributes", 1570, "34448b82c17d60fec9b65b1f093c115ddbaadc04beb1b0140b6bfed2e012a930"),
               ("LICENSE", 11544, "bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a"),
               ("README.md", 65012, "57e4bdb258ee1a7d2635c5174ebd4e56abe392505cdb5f8bbb356b0dc4293641"),
               ("cal_trace.json", 3410836, "7a3436f016f3f1822bc5de1cdbb23797965c145411b3c5c600fb27812d87dd2d"),
               ("cal_trace.md", 2274406, "1356cd7eaa5eaf5eb4182529d925d5fa579eb28ac749032248a8e08632ccdcbc"),
               ("cal_trace.safetensors", 4096088, "a034bee4c7920b4ac2e62b9d881a9b118488c414a81cf89aa64bd9274c47d685"),
               ("chat_template.jinja", 9004, "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375"),
               ("config.json", 4648, "2563697d3f21f1cea50f72f9c12f1bbeccc3f786d3a9bde4efe3ea0dde8ecd42"),
               ("crc32.txt", 238, "b42dd291f5f98b05807e458f5b47849969a9b3326acbf0c97d28b05826740b83"),
               ("generation_config.json", 202, "e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e"),
               ("kld_table.json", 190470, "aae4c43ba9b95749bd8cd1c0eb92012830d23d95706350538a80319829325720"),
               ("measurement.json", 60916, "0ee08dec3537a438830198570b7dd492ee546b941901247b2d9654ed9deaaf6b"),
               ("merges.txt", 3353259, "a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d"),
               ("model-00001-of-00002.safetensors", 8587658013, "e4c048aed121cc7fe17679498226b04b66ee52aeea0e2ec9baca1787922aebbc"),
               ("model-00002-of-00002.safetensors", 416227710, "78b726c919466ff7c630f582165e6a0bffb9c02105caeccfaaaef309def879c3"),
               ("model.safetensors.index.json", 295619, "a8e8a7658d741139f3bdbd489ad9da5a1acc260c7856e1fc0988059cc816e1ee"),
               ("noise_attrib.json", 257094, "82c41c57a5970de325cdb5bc137a62b67fd0ba3bbe5be94f0d009099dd6182cd"),
               ("preprocessor_config.json", 390, "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516"),
               ("qbench_prompts_div.json", 1920186, "4800f95d62e910fd098703b107e3bb26c376005bb2c53dfc7d3fe2323d1914f2"),
               ("qbench_prompts_div.md", 1314356, "0158b7fe7e790e187e334fbed7abe88740e7c6692c1757583a8c736c639de4b8"),
               ("qbench_prompts_gen.json", 344109, "6070481d810633355e264a618f8a3727af0fc135b3c3671c917928dc6dc215ed"),
               ("qbench_prompts_gen.md", 228736, "a5a75cf17d725e15440afe644f41a090c2b860fe02f5ea1e69bff3bcd750b3a4"),
               ("quantization_config.json", 629299, "f03a5b0e64061f0f6b921726dc2d9818910be6bada50013197d8ad9dbddfb777"),
               ("recipe_1.40bpw.yaml", 21487, "395099be69595d56444d53b8d3f3ae05141cbd02814e07256ca8e487acc28dc7"),
               ("recipe_1.60bpw.yaml", 21487, "3ed1ef00984736488668efe456180ec3d1835a2009712aff2efe357c597f61e2"),
               ("recipe_1.80bpw.yaml", 21487, "5fd281e12bb5fa0107d93ae470ba1c4f5d1f8d495e37f4734656b0c80854aa03"),
               ("recipe_2.00bpw.yaml", 21490, "ef5ea53d7566b52638e6481ed7efedf0be26c868a4d50b5abb8e7ee08222f879"),
               ("recipe_2.20bpw.yaml", 21484, "fc08aed44aa0cc993b53aaff36cc98dba2a1aa81fc5055812568e1c086d0872d"),
               ("recipe_3.00bpw.yaml", 21487, "d977b2198b21721ae0e42667d89e2eb8107c15b8a8a3c3b16fe618d8f7e14353"),
               ("recipe_4.00bpw.yaml", 21487, "0b4a5b64580cbc3abf3d08d0bea1f526c50c6d5738c638f41288595069cec3b4"),
               ("recipe_5.00bpw.yaml", 21486, "1736b92c76728bb865fc38ed8a929dc6c21b077066fcb7815decfe20e5ccaad2"),
               ("recipe_6.00bpw.yaml", 21486, "a95a52fb59b3976ee615c02df6f68efa758af95def6a519c8a4848b4964cd9c4"),
               ("rfn_2.00bpw.json", 85427, "e66a8173c003f2b7e7fe89b7c10d6b0064a6ab1798078eedcf7d9b8555fa31c3"),
               ("tokenizer.json", 12809320, "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"),
               ("tokenizer_config.json", 17928, "b11349aafa7cdc6a320767cf7ceb29ed82f7eda5d65e8e0819e76f0ce947bf27"),
               ("video_preprocessor_config.json", 385, "7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13"),
               ("vocab.json", 6722759, "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003")]},
    {"label": "Bonsai 2 9B PQ2_0 with the MTP head + image file", "repo": "prism-ml/Ternary-Bonsai-2-9B-gguf",
     "rev": "82265ccc78ddaac4700286a35e9badcc32376dd9",
     "files": [("Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf", 2675410720, "c79fcdfaf6b7bf47089b50dadcfd11f9ce7d3e96adf3bbefde7912e5ef69e22b"),
               ("Ternary-Bonsai-2-9B-mmproj-Q8_0.gguf", 624229664, "e0cb6f6988cea323ef798cd77d019bbb819af75582f034eaab0e7232314953db")]},
]
# PolyStrata (github.com/simplexai-labs/PolyStrata, MIT; experimental): the engine the kit runs the mixture-of-experts
# models on (Kyle 11-27: "We will only run MoE models on faster strata-style engines, not llama"), installed by
# install-polystrata.sh into ~/polystrata: its repository at v0.2.20-poly.12, its ready-made Linux engine (strata-poly,
# CUDA 13: NVIDIA driver 580 or newer), Python 3.12 with its pinned packages. Per file (the sizes and numbers are its
# setup.py's, FAMILIES at that commit): arena_gb = the routed experts (GB), beside_gb = the VRAM before any expert (GiB,
# at 32K; for Gemma 4 and Inkling 2 it includes their draft model's, as setup.py says), rank = higher is higher quality. The defaults are full quality (Kyle 11-27): no --tail-skip, --attn-requant or
# --loop-bf16 (setup's lossy "small card" settings, offered as faster and lower quality), "answer_room": false, the K/V
# cache in 8 bits (q8_0; Gemma 4's int8 is the same Q8_0 rule), the maker's sampling in the config's sampling block, and
# drafting (draft_kind "own": the block in the model's file, "file": a draft model beside it, draft_file). Kyle 11-27:
# drafting on by default, off as the option, except where it measured slower (draft_default False); draft_note says
# what was measured. On an 8 GB card with 11 GB of RAM the lab measured Qwen 3.6 at 130 tokens/s written with it
# against 90 without; Inkling 2's DSpark draft model about 8% slower, Ornith's own block and Gemma 4's draft model
# slower for short prompts and about even after 24K (APEX-I-MINI and UD-Q3_K_M): off by default. Off means no draft
# model or draft block; for Ornith and Gemma 4 PolyStrata's own lossless prompt-lookup guessing (an engine default)
# still ran with it off in the lab's measurements ("lookup"); Inkling 2's did not. ctx_max: the lab's held context there
# (Ornith APEX-I-MINI and Gemma 4 UD-Q3_K_M: 262,144, held with drafting on); ctx: POLY_DEFAULT for those, else
# setup's default, 65,536.
POLY_HOME = os.environ.get("POLYSTRATA_HOME") or os.path.join(HOME, "polystrata")
# Kyle 11-28 (latest; it replaces that day's 262K default): "go back to setting [the] default to 131k unless later
# tests show otherwise". ctx (the default) is POLY_DEFAULT for the measured files; ctx_max: the largest context the lab
# saw hold at the laptop's limits (ctx_max_draft: with drafting on, where that is less), offered as the larger choice
# ("Use up to 262,144 tokens?", no by default, the answer remembered per model as more_ctx). Which of the two is
# stronger is still being tested.
POLY_DEFAULT = 131072
POLY_STAMP_PREFIX = "polystrata 461eeedf3863208539302fe731624cfc2dbfd16e engine 7c16e2d38bef8f3b"   # install-polystrata.sh (v0.2.20-poly.12)
POLY_VRAM_GIB = 7.99           # an 8 GB card, as setup counts it
POLY_SERVER_MIB = 3072         # RAM the server and the engine's buffers take beside the experts (estimated, not measured)
# Qwen 4 takes more beside its experts (Kyle 12-07, the lab's checks at the 8 GB card + 16 GB RAM limits): with an 11 GiB
# budget its prompt buffers took ~3.3 GiB at a 48K prompt, so an 8 GiB expert arena (budget less 3 GiB) was stopped for
# want of RAM by long prompts, while a 6 GiB one (budget less 5 GiB) held a 232,891-token prompt. Its entries carry
# server_mib = POLY_SERVER_MIB_QWEN4; every other model keeps POLY_SERVER_MIB.
POLY_SERVER_MIB_QWEN4 = 5120
_Q36 = {"family": "Qwen 3.6 35B-A3B", "kv": "q8_0", "draft_kind": "own", "small_card": ["--tail-skip", "6"],
        "draft_default": True, "draft_note": "measured faster: 130 vs 90 tokens/s written",
        "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0}}
_ORN = {"family": "Ornith 1.5 35B-A3B", "kv": "q8_0", "draft_kind": "own", "small_card": None, "draft_default": False,
        "draft_note": "slower with it on for short prompts (67.9 vs 72.9 tokens/s), about even after 24K (60.3 vs 59.3)", "lookup": True,
        "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0}}   # its card's 0.6 (Kyle: until the lab's test)
_GEM = {"family": "Gemma 4 26B-A4B", "kv": "int8", "draft_kind": "file", "draft_file": ("MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf", 461766816),
        "small_card": None, "draft_default": False,
        "draft_note": "slower with it on for short prompts (23.8 vs 27.0 tokens/s), even after 24K (18.3 vs 18.4)", "lookup": True,
        "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "min_p": 0.0, "presence_penalty": 0.0}}
_INK = {"family": "Inkling 2 Mini", "kv": "q8_0", "draft_kind": "file", "draft_file": ("dspark-Inkling-2-Mini-Q8_0.gguf", 402278560),
        "small_card": ["--attn-requant", "q5_k", "--loop-bf16", "--tail-skip", "4"],
        "draft_default": False, "draft_note": "measured about 8% slower with it on; up to 131,072 tokens fit with it, 262,144 does not fit with it",
        "sampling": {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "presence_penalty": 0.0}, "thinking": True}
# The thinking level (Kyle 12-01), for the models whose chat template takes a reasoning effort ("thinking": True above:
# Inkling 2 Mini, stock and Uncensored; its template's scale is 0 to 0.99, its own default 0.9). PolyStrata applies the
# run config's "reasoning_effort" to every request that brings none (opencode sends none). It is always written, as a
# number, never a name (PolyStrata reads some level names as other numbers): "balanced" writes 0.4 (Kyle 12-01), so it
# means 0.4 on every file, whatever PolyStrata's own default for that file is; 0.4 is what every test of Inkling in this
# kit's setup ran (UD-Q3_K_XL / UD-Q4_K_XL, PolyStrata's default there). A launch config without a level (llm-tune's)
# gets balanced. The highest levels took several times more tokens, for little or no gain, in the lab's tests. The choice
# is saved as "thinking" in state.json (llm-launch --thinking LEVEL: used for that start and kept as the default).
THINKING = [("low", 0.2, ""), ("balanced", 0.4, "default, as tested"), ("medium", 0.7, ""),
            ("high", 0.9, "the model's own default"), ("max", 0.99, "slowest, most tokens")]
THINKING_DEFAULT = "balanced"
POLY = {
    "Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf": dict(_Q36, size="UD-Q2_K_XL", rank=2, arena_gb=10.8, beside_gb=4.2, ctx=POLY_DEFAULT, ctx_src="measured", ctx_max=262144),
    "Qwen3.6-35B-A3B-UD-Q3_K_M.gguf": dict(_Q36, size="UD-Q3_K_M", rank=3, arena_gb=14.6, beside_gb=4.8, ctx=POLY_DEFAULT, ctx_src="measured", ctx_max=262144),
    "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf": dict(_Q36, size="UD-Q4_K_M", rank=4, arena_gb=20.1, beside_gb=4.7, ctx=POLY_DEFAULT, ctx_src="measured", ctx_max=262144),
    "Ornith-1.5-35B-A3B-APEX-MTP-I-Mini.gguf": dict(_ORN, size="APEX-I-MINI", rank=2, arena_gb=12.9, beside_gb=3.9, ctx=POLY_DEFAULT, ctx_src="measured", ctx_max=262144),
    "Ornith-1.5-35B-A3B-APEX-MTP-I-Compact.gguf": dict(_ORN, size="APEX-I-COMPACT", rank=3, arena_gb=15.8, beside_gb=4.2, ctx=65536, ctx_src="default"),
    "Ornith-1.5-35B-A3B-APEX-MTP-I-Quality.gguf": dict(_ORN, size="APEX-I-QUALITY", rank=4, arena_gb=21.6, beside_gb=4.4, ctx=65536, ctx_src="default"),
    "gemma-4-26B-A4B-it-UD-Q2_K_XL.gguf": dict(_GEM, size="UD-Q2_K_XL", rank=2, arena_gb=8.7, beside_gb=4.6, ctx=65536, ctx_src="default"),
    "gemma-4-26B-A4B-it-UD-Q3_K_M.gguf": dict(_GEM, size="UD-Q3_K_M", rank=3, arena_gb=10.3, beside_gb=5.8, ctx=POLY_DEFAULT, ctx_src="measured", ctx_max=262144),
    "gemma-4-26B-A4B-it-UD-Q4_K_M.gguf": dict(_GEM, size="UD-Q4_K_M", rank=4, arena_gb=14.3, beside_gb=5.3, ctx=65536, ctx_src="default"),
    "Inkling-2-Mini-UD-Q2_K_XL.gguf": dict(_INK, size="UD-Q2_K_XL", rank=2, arena_gb=7.888306176, beside_gb=3.5, ctx=65536, ctx_src="default"),
    # Kyle 11-28 (Inkling 2 Mini in the kit): 262,144 tokens held with drafting off (a 250K prompt at full quality, K/V
    # q8_0, on a card and RAM like the laptop's); with its draft model that context missed by 8 MiB, 131,072 held
    # (ctx_max_draft). In the lab's tests on the same 16 single bugs: drafting off, 9/16 at 131K and 18/31 at 262K (about
    # two attempts each; the same share, the same writing speed at the same depth); drafting on, 8/16 at 131K.
    "Inkling-2-Mini-UD-Q3_K_XL.gguf": dict(_INK, size="UD-Q3_K_XL", rank=3, arena_gb=12.198739968, beside_gb=3.6, ctx=POLY_DEFAULT, ctx_src="measured",
                                           ctx_max=262144, ctx_max_draft=131072),
    "Inkling-2-Mini-UD-Q4_K_XL.gguf": dict(_INK, size="UD-Q4_K_XL", rank=4, arena_gb=15.797846016, beside_gb=3.7, ctx=65536, ctx_src="default"),
    # Kyle 12-03 (the Strongest config): arena_gb = its routed-expert tensors from the file's header (14.0355 GB; the same
    # reading gives setup.py's 12.1987 for UD-Q3_K_XL); beside_gb: estimated from its other weights (0.27 GB more than
    # UD-Q3_K_XL's). ctx: the lab's runs with it were at 131,072 on a larger card; on an 8 GB card with 11 GB of RAM it
    # loaded at 131,072 and read 77,859 tokens of a longer prompt before the test machine's GPU stopped answering (cause not
    # found), so 131,072 is not confirmed at 8 GB: llm-tune --configs checks it on this machine.
    "Inkling-2-Mini-UD-IQ4_XS.gguf": dict(_INK, size="UD-IQ4_XS", rank=3.5, arena_gb=14.035472384, beside_gb=3.9, ctx=POLY_DEFAULT, ctx_src="expected",
                                          expected_from="the lab's runs on a larger card (not confirmed at 8 GB yet)", experimental=True,
                                          advice="the Strongest config's file: higher quality, slower here (part of it is read from the SSD as it runs)"),
    # Kyle 11-28, experimental: AtomicChat's uncensored edit, run exactly as stock Inkling 2 Mini (its own family, so it is
    # never compared with stock's sizes or recommended). arena_gb: its routed-expert tensors from the file's header (the
    # same reading gives setup.py's 12.1987 for UD-Q3_K_XL); beside_gb: estimated (its other weights are 0.3 GB more than
    # UD-Q3_K_XL's). ctx: expected from stock UD-Q3_K_XL, which held 131,072 even beside its 0.4 GB draft model; not
    # measured with this file yet (llm-tune measures it).
    "Inkling-2-Mini-Uncensored-AD-IQ3_S.gguf": dict(_INK, family="Inkling 2 Mini Uncensored", size="AD-IQ3_S", rank=3, arena_gb=11.593580544,
                                                    beside_gb=3.9, ctx=POLY_DEFAULT, ctx_src="expected", experimental=True,
                                                    expected_from="stock Inkling 2 Mini UD-Q3_K_XL"),
}
# Qwen 4 35B-A3B (Kyle 12-07: the kit prioritizes Qwen 4, and "likely prefer Q4 unless there's a big speed or
# context penalty"). Measured by the lab on PolyStrata v0.2.20-poly.12 at this laptop's limits (an RTX 3060 held to the 8 GB
# card's 7,790 MiB, 11 GiB of RAM with no swap, K/V q8_0, effort high, the maker's sampling, a 6 GiB expert arena): both
# sizes loaded, called tools and held 262,144 tokens (a 232,891-token prompt read at about 566-569 tokens/s). ctx (Kyle
# 12-11: back to 131K default after the lab's 7-problem context experiment showed 131K faster and not worse than 262K/320K
# on an 8 GB card): 131,072 is Qwen 4's default (QWEN4_CTX), or the largest context that held on this laptop where
# llm-tune found 131,072 does not (poly_here_ctx); larger ones (ctx_max: 327,680, the largest at these limits, or what
# llm-tune's search finds here) stay a choice (the file's own maximum is 1,048,576).
# Writing speed: UD-IQ4_XS 42 tokens/s short, 33 after a 48K prompt, drafting off (its own MTP block measured a
# tie: 39 / 36); UD-IQ3_XXS 48-51 short, 37 after 48K with its MTP block on (43-48 / 35 off). IQ4_XS reads about twice as
# much from the SSD per answer (its experts outside the card are bigger). arena_gb: the routed experts PolyStrata counted
# (IQ4_XS without its MTP layer, IQ3_XXS with it); beside_gb: set so poly_held_gb gives the experts it put on the card at
# load (3.7 / 3.5 GiB). "arch" goes into the run config as the lab's lane writes it (PolyStrata's Qwen 4 handling), and
# "effort" is the reasoning effort written for it (high: the template's default, what the lab ran). The menu recommends
# UD-IQ4_XS (higher quality) unless llm-tune's comparison on this machine picks UD-IQ3_XXS (QWEN4_PICK_RULE).
# reserve_mib: none (12-08). The lab's checks at the 8 GB card + 11 GiB RAM limits with PolyStrata left to size itself (no
# --ram-experts-mib, its RAM guard on as the kit runs it): it took 10.6 GiB free less 4 GiB = 6.7 GiB for the experts and
# held a fill to 90% at 131,072 and at 262,144, its guard giving RAM back when free RAM ran under its 3 GiB floor. (With the
# guard off, a fixed arena held up to 7,168 MiB at 131,072 and 6,912 at 262,144 and 327,680.) So the launcher passes nothing.
# ctx_max / ctx_lab_max: 327,680 held by both sizes at those limits (a 294,441-token prompt); every longer prompt ran out of
# GPU memory for the attention cache at 327,680 tokens, though the file allows 1,048,576.
QWEN4_CTX = 131072
_Q4 = {"family": "Qwen 4 35B-A3B", "kv": "q8_0", "draft_kind": "own", "small_card": None, "arch": "qwen4exp", "effort": "high",
       "server_mib": POLY_SERVER_MIB_QWEN4, "reserve_mib": {},
       "ctx": QWEN4_CTX, "ctx_src": "measured", "ctx_max": 327680, "ctx_lab_max": 327680, "lookup": True,
       "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0}}
POLY.update({
    "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf": dict(_Q4, size="UD-IQ4_XS", rank=4, arena_gb=17.39, beside_gb=4.3, draft_default=False,
                                                        draft_note="about the same speed with it on (39 vs 42 tokens/s short, 36 vs 33 after a 48K prompt)",
                                                        advice="recommended: the higher-quality size"),
    "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf": dict(_Q4, size="UD-IQ3_XXS", rank=3, arena_gb=14.71, beside_gb=4.5, draft_default=True,
                                                         draft_note="measured faster: 48-51 vs 43-48 tokens/s short, 37 vs 35 after a 48K prompt",
                                                         advice="the lighter size: reads about half as much from the SSD; llm-tune picks it only if it is much faster here"),
})
# Which Qwen 4 size to recommend (Kyle 12-07: "likely prefer Q4 unless there's a big speed or context penalty"): llm-tune
# --qwen4 measures both here and saves its pick in QWEN4_PICK_FILE; until then UD-IQ4_XS is recommended.
QWEN4_FAMILY = "Qwen 4 35B-A3B"
QWEN4_FASTER = 1.25                 # UD-IQ3_XXS must write at least this much faster after a 48K prompt to be picked
QWEN4_PICK_RULE = ("UD-IQ4_XS, the higher-quality size, unless UD-IQ3_XXS writes at least 25% faster after a 48K prompt "
                   "or holds a larger context")
QWEN4_PICK_FILE = os.path.join(STATE_DIR, "qwen4-pick.json")


def qwen4_pick():
    """The size llm-tune --qwen4 picked on this machine ({pick, why, short, measured, ...}), or None."""
    try:
        with open(QWEN4_PICK_FILE) as f: p = json.load(f)
        if isinstance(p, dict) and p.get("pick") in POLY: return p
    except (OSError, ValueError): pass
    # Kyle 12-14: the lighter UD-IQ3_XXS is the kit's Qwen 4 default until llm-tune measures a pick on this machine.
    return {"pick": "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", "short": "UD-IQ3_XXS (kit default, Kyle 12-14)",
            "why": "default set by Kyle 12-14; llm-tune --qwen4 can still measure and save another pick", "measured": False}


def save_qwen4_pick(p):
    os.makedirs(STATE_DIR, exist_ok=True)
    with open(QWEN4_PICK_FILE + ".tmp", "w") as f: json.dump(p, f, indent=1)
    os.replace(QWEN4_PICK_FILE + ".tmp", QWEN4_PICK_FILE)


def qwen4_choose(recs):
    """QWEN4_PICK_RULE on llm-tune's records of the Qwen 4 sizes ({file name: record}): {pick, why, short, rule, ...}, or
    None when there is nothing to choose between (one size measured, or none held anything). A size that held no context
    here loses to one that did."""
    by = {POLY[n]["size"]: (n, r) for n, r in recs.items() if n in POLY and r}
    big, small = by.get("UD-IQ4_XS"), by.get("UD-IQ3_XXS")
    ctx = lambda x: (x[1].get("max_ctx") or 0) if x else 0
    deep = lambda x: (((x[1].get("speed") or {}).get("48000") or {}).get("writing")) if x else None
    if not big or not small or not (ctx(big) or ctx(small)): return None
    wb, ws, cb, cs = deep(big), deep(small), ctx(big), ctx(small)
    facts = (f"After a 48K prompt UD-IQ4_XS wrote {wb or '?'} tokens/s and UD-IQ3_XXS {ws or '?'}; the largest context that held "
             f"here: {cb:,} and {cs:,} tokens.")
    if not cb: pick, why, short = small, "UD-IQ4_XS held no context here.", "UD-IQ4_XS did not fit here"
    elif not cs: pick, why, short = big, "UD-IQ3_XXS held no context here.", "the higher-quality size"
    elif wb and ws and ws >= QWEN4_FASTER * wb:
        pick, why, short = small, f"UD-IQ3_XXS writes {ws / wb - 1:.0%} faster here (25% or more picks it).", f"{ws / wb - 1:.0%} faster here"
    elif cs > cb: pick, why, short = small, f"UD-IQ3_XXS holds a larger context here ({cs:,} against {cb:,} tokens).", f"holds {cs:,} tokens here"
    else: pick, why, short = big, "It is the higher-quality size, and the smaller one was not much faster here and held no more.", "the higher-quality size"
    return {"pick": pick[0], "why": f"{why} {facts}", "short": short, "rule": QWEN4_PICK_RULE, "measured": time.strftime("%Y-%m-%d %H:%M"),
            "writing_after_48k": {"UD-IQ4_XS": wb, "UD-IQ3_XXS": ws}, "max_ctx": {"UD-IQ4_XS": cb, "UD-IQ3_XXS": cs}}


def poly_note(name):
    """The menus' note on a PolyStrata file with a fixed note (the Qwen 4 sizes): which one is recommended, from llm-tune's
    pick on this machine when there is one, else its entry's advice ('' for the others)."""
    info = POLY.get(name) or {}
    if info.get("family") == QWEN4_FAMILY:
        p = qwen4_pick()
        if p:
            return (f"recommended here: {p.get('short') or 'measured on this laptop'}" if p["pick"] == name
                    else f"the other size: llm-tune recommends {POLY[p['pick']]['size']} on this laptop")
    return info.get("advice") or ""


# the llama.cpp files the kit offered for these models before 11-27: not run any more; the PolyStrata file to get instead
# OBSOLETE MODELS (Kyle 12-08: "Ornith is obsolete"): no longer in the download menu or the saved setups; a file of
# theirs found here is listed as obsolete, not started, and the launcher offers to delete it (asked, no by default;
# llm-launch --delete-obsolete). Its entries below stay so the file is still recognized.
OBSOLETE_PREFIXES = ("Ornith-1.5-",)
OBSOLETE_WHY = "Ornith 1.5 is no longer part of the kit (obsolete)"


def is_obsolete(name):
    return str(name or "").startswith(OBSOLETE_PREFIXES)


def obsolete_files(st):
    """[(path, bytes)] of the obsolete models found here (scan_models)."""
    out = []
    for m in scan_models(st):
        if is_obsolete(m["name"]):
            try: out.append((m["path"], os.path.getsize(m["path"])))
            except OSError: pass
    return out


def offer_delete_obsolete(st, ask_first=True):
    """Offer to delete the obsolete models' files (no by default; a 'no' is remembered for this set of files)."""
    found = obsolete_files(st)
    if not found: return 0
    names = sorted(os.path.basename(p) for p, _ in found)
    if ask_first and st.get("obsolete_declined") == names: return 0
    print(f"\n{B}{OBSOLETE_WHY}{N}: {len(found)} file(s) here, {gb(sum(b for _, b in found))}:")
    for p, b in found: print(f"   {p.replace(HOME, '~', 1)}  {gb(b)}")
    if not yes("Delete them to free the space?", default=False):
        st["obsolete_declined"] = names; save_state(st); print("   kept (llm-launch --delete-obsolete deletes them later)"); return 0
    for p, _ in found:
        try: os.remove(p); print(f"   deleted {os.path.basename(p)}")
        except OSError as e: print(f"{R}   could not delete {p}: {e}{N}")
    return len(found)


OLD_MOE = {"Qwen_Qwen3.6-35B-A3B-IQ3_XXS.gguf": "Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf", "Ornith-1.5-35B-A3B-IQ3_XXS.gguf": "Ornith-1.5-35B-A3B-APEX-MTP-I-Mini.gguf",
           "gemma-4-26B-A4B-it-UD-IQ4_XS.gguf": "gemma-4-26B-A4B-it-UD-Q3_K_M.gguf"}
# EXL3 (EXPERIMENTAL, still being tested): EXL3 models run on TabbyAPI + exllamav3, installed by install-exl3.sh into
# ~/exl3. A folder is an EXL3 model when its config.json says quant_method "exl3"; the tested ones are told apart by their
# first weights file (name:size). K/V cache 4-bit (cache_mode 4,4), MTP draft 2 tokens, prompt chunks of 2,048 (the lab's
# settings). Measured by the lab 11-27 on the RTX 3060 inside the calibrated 8 GB limit (7,790 MiB, as RECOMMENDED):
# 1.75 bpw held 43,008 tokens with MTP off (44,032 did not load; K/V 4,4 about 17.4 KiB per token), and the MTP head
# (draft 2) took 290 MiB more; MTP on: 43,008 less the head's 290 MiB, 25,600 (estimated: not run in the limit). MTP
# wrote faster there (about 32 vs 21-24 tokens/s), but a 40K prompt took longer with it (105.4 vs 103.2 s) and it leaves
# about 25,600 tokens: off by default (Kyle's rule, 11-28; a smaller context made Bonsai 2.5's runs 2-3x longer). 2.00
# bpw is not offered: it fits 8 GB only at about 6k tokens. The
# 8-bit cache (8,8: the default where it holds the context, as q8_0 for llama.cpp) takes 8.5 / 4.5 as much per token:
# ctx8 is the share of those contexts it leaves (estimated; the lab measured 4,4 only). Sampling: the
# model's generation_config values, written into TabbyAPI's model sampling section with min-p 0 and presence penalty 0.
EXL3_HOME = os.environ.get("EXL3_HOME") or os.path.join(HOME, "exl3")
EXL3_CACHE_HI = "8,8"       # the 8-bit cache, the default where it holds the context (never TabbyAPI's own default, FP16)
# a model the kit has no entry for: its generation_config.json's values, else llama.cpp's defaults; always min-p and presence
EXL3_RECOMMENDED = {
    "model-00001-of-00002.safetensors:8587658013": {"label": "Qwen3.8-27B EXL3 1.75 bpw", "ctx": {"mtp_off": 43008, "mtp_on": 25600},
                                                    "ctx8": {"mtp_off": 22528, "mtp_on": 13312}, "estimated": ["mtp_on"], "mtp_default": False,
                                                    "draft_note": "it writes faster (about 32 vs 21-24 tokens/s), but a 40K prompt took "
                                                                  "longer with it (105.4 vs 103.2 s), and it leaves about 25,600 tokens of "
                                                                  "context instead of 43,008", "draft_n": 2, "cache_mode": "4,4",
                                                    "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0}},
}
# (the system prompt is v1-3b.md, delivered by system-prompt.js, both from the task driver's release; kit.json says which plugins a session gets)

B = "\033[1m" if sys.stdout.isatty() else ""
D = "\033[2m" if sys.stdout.isatty() else ""
R = "\033[31m" if sys.stdout.isatty() else ""
N = "\033[0m" if sys.stdout.isatty() else ""


# ------------------------------------------------------------------ small helpers
def load_state():
    try:
        with open(STATE_FILE) as f: return json.load(f)
    except (OSError, ValueError): return {}


def save_state(st):
    os.makedirs(STATE_DIR, exist_ok=True)
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w") as f: json.dump({k: v for k, v in st.items() if not k.startswith("_")}, f, indent=1)
    os.replace(tmp, STATE_FILE)


# Set by --yes (the dashboard's update and download jobs run this script with no terminal): every question takes its
# default answer instead of waiting, and nothing that needs a person (setup.sh, sudo) is started.
NONINTERACTIVE = [False]


def ask(prompt, default=None):
    if NONINTERACTIVE[0]:
        return default if default is not None else ""
    try:
        v = input(f"{prompt}" + (f" [{default}]" if default not in (None, "") else "") + ": ").strip()
    except EOFError:
        print(); sys.exit(1)
    return v if v else (default if default is not None else "")


def yes(prompt, default=True):
    v = ask(prompt + (" (Y/n)" if default else " (y/N)")).lower()
    return default if not v else v.startswith("y")


def parse_ctx(s):
    s = s.strip().lower().replace(",", "").replace("_", "")
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(k?)", s)
    if not m: return None
    n = float(m.group(1)) * (1024 if m.group(2) else 1)
    return int(n)


def gb(n): return f"{n / 1e9:.1f} GB"


# ------------------------------------------------------------------ GGUF header (MTP head? native context?)
_T = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def _gguf_read(path, want=(), tensors=False):
    """(the header keys ending in one of `want`, {tensor name: bytes in the file} when tensors=True). No tensor data is
    read: a tensor's size is the distance to the next tensor's offset (the last one's: to the end of the file)."""
    out, sizes = {}, {}
    def rd(f, fmt): return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    def rs(f): return f.read(rd(f, "<Q")).decode("utf-8", "replace")
    def val(f, t):
        if t in _T: return rd(f, _T[t])
        if t == 8: return rs(f)
        if t == 9:
            et, n = rd(f, "<I"), rd(f, "<Q")
            if et in _T: f.seek(n * struct.calcsize(_T[et]), 1); return None
            for _ in range(n): val(f, et)
            return None
        raise ValueError(t)
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF": return out, sizes
            rd(f, "<I"); nt = rd(f, "<Q"); nkv = rd(f, "<Q")
            align = 32
            for _ in range(nkv):
                k = rs(f); v = val(f, rd(f, "<I"))
                if k == "general.alignment" and isinstance(v, int) and v > 0: align = v
                if any(k.endswith(w) for w in want): out[k.split(".")[-1] if k != "general.architecture" else "arch"] = v
            if tensors:
                offs = []
                for _ in range(nt):
                    name = rs(f); nd = rd(f, "<I"); f.seek(8 * nd + 4, 1); offs.append((rd(f, "<Q"), name))
                data = (f.tell() + align - 1) // align * align
                end = os.path.getsize(path) - data
                offs.sort()
                for i, (o, name) in enumerate(offs):
                    sizes[name] = (offs[i + 1][0] if i + 1 < len(offs) else end) - o
    except Exception:
        pass
    return out, sizes


def gguf_meta(path, want=("nextn_predict_layers", "context_length", "general.architecture")):
    """The few header keys this script needs (no tensor data is read)."""
    return _gguf_read(path, want)[0]


_TENSORS = {}
def gguf_tensors(path):
    """{tensor name: bytes} of a GGUF file ({} if it cannot be read); cached per file."""
    try: key = (os.path.realpath(path), os.path.getsize(path), os.path.getmtime(path))
    except OSError: return {}
    if key not in _TENSORS: _TENSORS[key] = _gguf_read(path, tensors=True)[1]
    return _TENSORS[key]


# ------------------------------------------------------------------ system RAM
EXPERTS = re.compile(r"blk\.(\d+)\.ffn_.*_exps")          # a mixture-of-experts file's expert tensors


def setting_key(name, mtp, images_gpu, proj=None, kv=None):
    """The key llm-tune saves a measurement under: 'mtp=off,images=cpu', plus ',kv=q8_0' for a K/V cache other than the
    tested q4_0 (the tested measurements' keys stay as they were)."""
    return f"mtp={'on' if mtp else 'off'},images={'gpu' if (proj and images_gpu) else 'cpu'}" + (f",kv={kv}" if kv and kv != KV else "")


def ram_resident_mib(model, mtp, proj=None, proj_gpu=False, kv=None):
    """System RAM the model's weights keep while it runs on llama.cpp: the token embeddings (llama.cpp keeps the input
    layer on the CPU), and the image projector when it runs on the CPU."""
    t = gguf_tensors(model["path"]) if model.get("path") else {}
    b = t.get("token_embd.weight", 0) / 2**20
    if proj and not proj_gpu:
        try: b += os.path.getsize(proj) / 2**20
        except OSError: pass
    return b


def suggested_budget_mib(total=None):
    """The RAM budget suggested for this machine: all of its RAM but RAM_LEAVE_MIB (or a fifth, on a bigger machine),
    in steps of 256 MiB (None when the total is unknown)."""
    total = total if total is not None else meminfo().get("MemTotal")
    if not total: return None
    return max(2048, int(total - max(RAM_LEAVE_MIB, total // 5)) // 256 * 256)


def ram_budget(st):
    """The RAM budget chosen (MiB), or None when it has not been asked yet."""
    b = st.get("ram_budget_mib")
    return b if isinstance(b, int) and b > 0 else None


def ask_ram_budget(st, again=False):
    """llm-launch --ram (12-08: optional; the launcher no longer asks at the start): a limit on the system RAM a model that
    runs partly from RAM (on PolyStrata) may use, kept until changed; "auto" removes it (the model then takes what is free
    when it starts). Without a terminal: the saved answer, else the suggestion (not saved)."""
    have = ram_budget(st)
    if have and not again: return have
    total = meminfo().get("MemTotal")
    sug = have or suggested_budget_mib(total) or 8192
    if not sys.stdin.isatty(): return sug
    print(f"\n{B}System RAM for this model{N}: it runs partly from system RAM. How much of the RAM may it use?")
    print("   More RAM makes it faster, but leaves less for your other programs.")
    print(f"   {D}Without a limit (auto) it takes what is free when it starts: open the programs you will use first.{N}")
    if total:
        print(f"   This laptop has {gib(total)}. Suggested: {gib(sug)} (leaves {gib(total - sug)} for the desktop, opencode and a browser).")
        for line in desktop_ram_lines(save=False): print(f"   {D}{line.strip()}{N}")
    print(f"   {D}You can change it later: llm-launch --ram{N}")
    while True:
        v = ask("RAM for the model, in GB (or auto)", default=f"{sug / 1024:.1f}").lower().replace("gb", "").replace(",", ".").strip()
        if v == "auto": st.pop("ram_budget_mib", None); save_state(st); print("   no limit: it takes what is free when it starts"); return None
        try: mib = int(float(v) * 1024)
        except ValueError: mib = 0
        top = (total - 512) if total else 1 << 20
        if 2048 <= mib <= top: break
        print(f"   Enter a number of GB between 2 and {top / 1024:.1f}, e.g. {sug / 1024:.1f}")
    st["ram_budget_mib"] = mib // 64 * 64; save_state(st)
    return st["ram_budget_mib"]


def meminfo():
    """/proc/meminfo in MiB ({} where there is none)."""
    out = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1); out[k] = int(v.split()[0]) // 1024
    except (OSError, ValueError):
        pass
    return out


# What the desktop session and the web browsers hold in RAM (Kyle 12-08: to decide on a headless mode from this laptop's real
# numbers). Read only: nothing is changed. A process's proportional share (Pss, smaps_rollup: shared pages split between the
# processes that share them, so a browser's many processes are not counted several times) where it can be read, else its
# resident size (VmRSS: other users' processes, such as the login screen's).
DESKTOP_PROCS = re.compile(r"^(gnome-.*|gsd-.*|Xorg|Xwayland|gdm.*|mutter.*|pipewire.*|wireplumber|pulseaudio|nautilus|tracker-.*|evolution-.*|"
                           r"ibus-.*|at-spi.*|xdg-.*|dconf-service|goa-.*|gvfs.*|cosmic-.*|pop-.*|system76-.*|nm-applet|zeitgeist.*|ubuntu-.*|"
                           r"snapd-desktop-.*|update-notifier|gjs|ssh-agent|polkit-.*|colord|geoclue)$")
BROWSER_EXES = re.compile(r"(^|/)(chrome|chromium(-browser)?|google-chrome.*|firefox(-esr|-bin)?|brave(-browser)?|msedge|opera|vivaldi.*)$")


def desktop_ram(proc="/proc"):
    """{"desktop": MiB, "browsers": MiB, "top": [(MiB, name)], "total": MiB, "available": MiB} right now."""
    out = {"desktop": 0, "browsers": 0}
    names = {}
    for d in os.listdir(proc):
        if not d.isdigit(): continue
        base = os.path.join(proc, d)
        try:
            comm = open(os.path.join(base, "comm")).read().strip()
            argv0 = (open(os.path.join(base, "cmdline"), "rb").read().split(b"\0")[0] or b"").decode(errors="replace")
        except OSError: continue
        kind = "browsers" if BROWSER_EXES.search(argv0) or BROWSER_EXES.search(comm) else "desktop" if DESKTOP_PROCS.match(comm) else None
        if not kind: continue
        mib = None
        try:
            for line in open(os.path.join(base, "smaps_rollup")):
                if line.startswith("Pss:"): mib = int(line.split()[1]) / 1024; break
        except OSError: pass
        if mib is None:
            try:
                for line in open(os.path.join(base, "status")):
                    if line.startswith("VmRSS:"): mib = int(line.split()[1]) / 1024; break
            except OSError: pass
        if not mib: continue
        out[kind] += mib
        key = os.path.basename(argv0) if kind == "browsers" else comm
        names[key] = names.get(key, 0) + mib
    mi = meminfo()
    out.update(desktop=round(out["desktop"]), browsers=round(out["browsers"]), total=mi.get("MemTotal"), available=mi.get("MemAvailable"),
               top=sorted(((round(v), k) for k, v in names.items()), reverse=True)[:6])
    return out


def desktop_ram_lines(r=None, save=True):
    """The plain-words lines about it (and, with save, the numbers kept in ~/.config/llm-launch/desktop-ram.json)."""
    r = r or desktop_ram()
    lines = [f"Right now the desktop (the screen, sound and the background helpers) uses about {gib(r['desktop'])} of RAM, and web"
             f" browsers about {gib(r['browsers'])}" + (f"; {gib(r['available'])} of the {gib(r['total'])} is free."
                                                        if r.get("total") and r.get("available") is not None else ".")]
    if r.get("top"): lines.append("   the biggest: " + ", ".join(f"{n} {gib(m)}" for m, n in r["top"]))
    if save:
        try:
            os.makedirs(STATE_DIR, exist_ok=True)
            with open(os.path.join(STATE_DIR, "desktop-ram.json"), "w") as f: json.dump(dict(r, measured=time.strftime("%Y-%m-%d %H:%M")), f, indent=1)
        except OSError: pass
    return lines


def ram_check(model, mtp, proj=None, proj_gpu=False, avail=None, kv=None, cache=None):
    """{need, avail, short} in MiB: what the server needs in system RAM (its weights there, its working memory and the
    prompt cache: `cache` MiB, the tested 2048 when not given), what is available now (MemAvailable), and how much is
    missing to also leave RAM_HEADROOM_MIB for opencode and the desktop (0: enough; avail None: unknown). The cache fills
    only as prompts are kept, so what must be free now counts at most the tested 2048 of it."""
    cache = CACHE_RAM_MIB if cache is None else cache
    base = ram_resident_mib(model, mtp, proj, proj_gpu, kv) + RAM_ANON_MIB
    need, now = round(base + cache), round(base + min(cache, CACHE_RAM_MIB))
    if avail is None: avail = meminfo().get("MemAvailable")
    return {"need": need, "avail": avail, "short": max(0, now + RAM_HEADROOM_MIB - avail) if avail is not None else 0}


def gib(mib): return f"{mib / 1024:.1f} GB"


# ------------------------------------------------------------------ finding models
# where downloaded models usually are, besides the Hugging Face cache (LM Studio's folders included)
DEFAULT_DIRS = [os.path.join(HOME, "models"), os.path.join(HOME, "Downloads"), os.path.join(HOME, ".lmstudio", "models"),
                os.path.join(HOME, ".cache", "lm-studio", "models")]
# packings of the tested models that hold the same weights in more space: on 8 GB they leave little or no room for context
BIGGER_PACKS = {"Ternary-Bonsai-2.5-27B-PQ2_0": "7.3 GB", "Ternary-Bonsai-2.5-27B-Q2_0": "7.7 GB",
                "Ternary-Bonsai-2.5-27B-Uncensored-PQ2_0": "7.3 GB"}


def hf_cache():
    if os.environ.get("HF_HUB_CACHE"): return os.environ["HF_HUB_CACHE"]
    return os.path.join(os.environ.get("HF_HOME") or os.path.join(HOME, ".cache", "huggingface"), "hub")


def scan_models(st):
    found = {}
    def add(path, repo):
        name = os.path.basename(path)
        if "mmproj" in name.lower() or name.lower().startswith(("mtp-", "dspark-")): return   # image files, separate MTP heads, DSpark drafts
        m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", name)
        if m and m.group(1) != "00001": return                     # only the first part of a split model
        real = os.path.realpath(path)
        if real in found or not os.path.isfile(real): return
        found[real] = {"path": path, "name": name, "repo": repo, "size": os.path.getsize(real), "dir": os.path.dirname(path)}
    def add_exl3(cfg, repo, name=None):
        d = os.path.dirname(cfg); real = os.path.realpath(d)
        if real in found: return
        info = exl3_info(d)
        if not info: return
        name = name or os.path.basename(d.rstrip("/"))
        found[real] = {"path": d, "name": name, "repo": repo, "size": info["size"], "dir": d, "engine": "exl3", "exl3": info}
    hub = hf_cache()
    for repo_dir in glob.glob(os.path.join(hub, "models--*")):
        repo = os.path.basename(repo_dir)[len("models--"):].replace("--", "/")
        snaps = sorted(glob.glob(os.path.join(repo_dir, "snapshots", "*")), key=os.path.getmtime, reverse=True)
        for s in snaps:
            for p in glob.glob(os.path.join(s, "**", "*.gguf"), recursive=True): add(p, repo)
            for p in glob.glob(os.path.join(s, "config.json")): add_exl3(p, repo, f"{repo.split('/')[-1]}@{os.path.basename(s)[:8]}")
    for d in list(DEFAULT_DIRS) + [x for x in st.get("model_dirs", []) if x not in DEFAULT_DIRS]:
        d = os.path.expanduser(d)
        if not os.path.isdir(d): continue
        for p in glob.glob(os.path.join(d, "**", "*.gguf"), recursive=True):
            rel = os.path.relpath(os.path.dirname(p), d)
            add(p, (d.replace(HOME, "~", 1) if rel == "." else os.path.join(d.replace(HOME, "~", 1), rel)))
        for p in glob.glob(os.path.join(d, "**", "config.json"), recursive=True): add_exl3(p, d.replace(HOME, "~", 1))
    return sorted(found.values(), key=lambda m: (not m["name"].startswith(MENU_FIRST), m["name"].lower()))


# the models the menus list first (Kyle 12-07: the kit puts Qwen 4 first), then the rest by name
MENU_FIRST = ("Qwen4-35B-A3B",)


def exl3_info(d):
    """For a folder that holds an EXL3 model: {bits, mtp, sig, size, native}; None for anything else."""
    try:
        with open(os.path.join(d, "config.json")) as f: cfg = json.load(f)
    except (OSError, ValueError): return None
    q = cfg.get("quantization_config") or {}
    if not isinstance(q, dict) or q.get("quant_method") != "exl3": return None
    weights = sorted(p for p in glob.glob(os.path.join(d, "*.safetensors")) if re.fullmatch(r"model(-\d{5}-of-\d{5})?\.safetensors", os.path.basename(p)))
    if not weights: return None
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    return {"bits": q.get("bits"), "mtp": bool(tc.get("mtp_num_hidden_layers") or tc.get("num_nextn_predict_layers")),
            "sig": f"{os.path.basename(weights[0])}:{os.path.getsize(weights[0])}", "size": sum(os.path.getsize(w) for w in weights),
            "native": tc.get("max_position_embeddings")}


def projector_for(model):
    """An image projector file next to the model (same download folder), Q8_0 preferred."""
    cands = [p for p in glob.glob(os.path.join(model["dir"], "*.gguf")) if "mmproj" in os.path.basename(p).lower()]
    if not cands: return None
    cands.sort(key=lambda p: (0 if "q8_0" in p.lower() else 1 if "f16" in p.lower() else 2, p))
    return cands[0]


def mtp_head_rel(model):
    """The path, relative to the model's folder, of this model's separate MTP head file (MTP_HEADS), or None."""
    return next((v for k, v in MTP_HEADS.items() if model.get("name", "").startswith(k)), None)


def mtp_head_for(model):
    """This model's separate MTP head file when it is there, else None: in the MTP folder next to the model (or right
    beside it), or where the download menu puts it (~/models/<repo>/MTP/, also for a model in the Hugging Face cache).
    A head the menu offers must have its published size (a cut-off file is not used)."""
    rel = mtp_head_rel(model)
    if not rel: return None
    size = next((f[1] for x in DOWNLOADS for f in x["files"] if f[0] == rel), None)
    d = model.get("dir") or os.path.dirname(model.get("path", ""))
    places = [os.path.join(d, rel), os.path.join(d, os.path.basename(rel))]
    places += [os.path.join(dl_dest(x), rel) for x in DOWNLOADS if any(f[0] == rel for f in x["files"])]
    for p in places:
        if os.path.isfile(p) and (size is None or os.path.getsize(p) == size): return p
    return None


def separate_mtp_head(model):
    """The separate MTP head llama-server should load for this model: its head file when it is there and the model file
    has no MTP layer of its own (a built-in head is used as it is), else None."""
    if not mtp_head_rel(model): return None
    if gguf_meta(model["path"]).get("nextn_predict_layers"): return None
    return mtp_head_for(model)


# ------------------------------------------------------------------ llama-server
def find_server(st):
    cands = [st.get("llama_server"), shutil.which("llama-server"),
             os.path.join(HOME, "llama-prism", "llama-server"), os.path.join(HOME, "llama-prism", "bin", "llama-server")]
    for c in cands:
        if c and os.path.isfile(c) and os.access(c, os.X_OK): return c
    print(f"\n{B}Where is llama-server?{N} (the PrismML llama.cpp build: see README.md)")
    while True:
        p = os.path.expanduser(ask("Path to llama-server"))
        if os.path.isdir(p): p = os.path.join(p, "llama-server")
        if os.path.isfile(p) and os.access(p, os.X_OK):
            st["llama_server"] = p; save_state(st); return p
        print(f"{R}No runnable llama-server at {p}{N}")


def opencode_bin():
    """opencode on PATH, else where its installer puts it (a terminal opened before the install has no PATH entry yet)."""
    p = shutil.which("opencode") or os.path.join(HOME, ".opencode", "bin", "opencode")
    return p if os.path.isfile(p) and os.access(p, os.X_OK) else None


def opencode_version():
    """What `opencode --version` says, or "" (not installed, or it does not run)."""
    oc = opencode_bin()
    if not oc: return ""
    try: return subprocess.run([oc, "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception: return ""


def port_free(port):
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)    # a just-closed server's TIME_WAIT is not "in use"
        try: s.bind(("127.0.0.1", port)); return True
        except OSError: return False


def health(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            return json.loads(r.read()).get("status") in ("ok", "healthy")      # llama-server / TabbyAPI
    except Exception:
        return False


def sampling_args(model):
    """The sampling flags for this model, always explicit: the kit's entry (SAMPLING), else the GGUF's general.sampling
    values (min-p 0 when the file names a temperature but no min-p, presence penalty 0), else llama.cpp's own defaults
    written out (sampling_known() says which)."""
    v = next((v for k, v in SAMPLING.items() if model["name"].startswith(k)), None)
    if v: return v.split()
    meta = gguf_meta(model["path"], want=("sampling.temp", "sampling.top_p", "sampling.top_k", "sampling.min_p")) if model.get("path") else {}
    src = meta if "temp" in meta else ENGINE_SAMPLING
    f = lambda x: f"{round(float(x), 4):g}"
    return ["--temp", f(src.get("temp", ENGINE_SAMPLING["temp"])), "--top-p", f(src.get("top_p", 1.0 if src is meta else ENGINE_SAMPLING["top_p"])),
            "--top-k", str(int(src.get("top_k", 0 if src is meta else ENGINE_SAMPLING["top_k"]))),
            "--min-p", f(src.get("min_p", 0 if src is meta else ENGINE_SAMPLING["min_p"])), "--presence-penalty", "0"]


def sampling_known(model):
    """'kit' (SAMPLING has it), 'file' (its GGUF names a temperature) or None (llama.cpp's defaults, written out)."""
    if any(model["name"].startswith(k) for k in SAMPLING): return "kit"
    return "file" if model.get("path") and "temp" in gguf_meta(model["path"], want=("sampling.temp",)) else None


def server_argv(server, model, ctx, mtp, draft_n, proj, proj_gpu, port, kv=None):
    """llama-server's command line for these settings (kv None: the tested q4_0)."""
    kv = kv or KV
    argv = [server, "-m", model["path"], "-c", str(ctx), "-ngl", "999", "-fa", "on", "-np", "1", "--jinja", "-fit", "off",
            "--cache-type-k", kv, "--cache-type-v", kv, "--host", "127.0.0.1", "--port", str(port)]
    argv += sampling_args(model)
    if mtp:
        head = separate_mtp_head(model)
        argv += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(draft_n), "--spec-draft-p-min", "0", "-ctkd", kv, "-ctvd", kv]
        if head: argv += ["-md", head, "-ngld", "999"]          # a separate head file: the draft model, all on the GPU
    if proj:
        argv += ["--mmproj", proj] + ([] if proj_gpu else ["--no-mmproj-offload"])
    return argv


def start_server(server, model, ctx, mtp, draft_n, proj, proj_gpu, port, log, kv=None):
    argv = server_argv(server, model, ctx, mtp, draft_n, proj, proj_gpu, port, kv)
    env = dict(os.environ, LLAMA_ARG_CACHE_RAM=str(CACHE_RAM_MIB), LLAMA_ARG_CTX_CHECKPOINTS="4",
               LD_LIBRARY_PATH=os.path.dirname(server) + (":" + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else ""))
    os.makedirs(LOG_DIR, exist_ok=True)
    fh = open(log, "w")
    fh.write("$ " + " ".join(argv) + "\n\n"); fh.flush()
    p = subprocess.Popen(argv, stdout=fh, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    return p, argv


def wait_ready(p, port, timeout=600):
    t0 = time.time(); dots = 0
    while time.time() - t0 < timeout:
        if p.poll() is not None: return False
        if health(port):
            print(); return True
        time.sleep(1); dots += 1
        if dots % 5 == 0: print(".", end="", flush=True)
    print(); return False


def warm_up(port, engine=None):
    """One tiny request: some GPU buffers are only allocated at the first request, so a context that loads can still run
    out of memory here."""
    if engine in ("exl3", "polystrata"):
        body = json.dumps({"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 2, "stream": False}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=600) as r: r.read(); return True
        except Exception:
            return False
    body = json.dumps({"prompt": "Hello", "n_predict": 2, "cache_prompt": False}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r: r.read(); return True
    except Exception:
        return False


def wait_loaded(p, port, timeout=1800):
    """PolyStrata answers /health before its engine has loaded the model: wait for its "loaded"."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        if p.poll() is not None: return False
        if poly_loaded(port): return True
        time.sleep(1)
    return False


def server_up(p, port, c, exl=False, poly=False):
    """'ok' when the server answers and has warmed up; 'failed' when it did not start (other settings may help); 'no-gpu'
    when PolyStrata loaded the model without putting any of it on the GPU (checked before the warm-up)."""
    if not wait_ready(p, port, timeout=1800 if (exl or poly) else 600): return "failed"
    if poly:
        if not wait_loaded(p, port): return "failed"
        if not poly_gpu_ok(getattr(p, "engine_log", None)): return "no-gpu"
    return "ok" if warm_up(port, c.get("engine")) and p.poll() is None else "failed"


def stop_server(p):
    if p is None or p.poll() is not None: return
    try:
        os.killpg(p.pid, signal.SIGTERM); p.wait(20)
    except Exception:
        try: os.killpg(p.pid, signal.SIGKILL)
        except Exception: pass


ERR = re.compile(r"error|failed|out of memory|cudaMalloc|unknown (model )?(type|architecture)|invalid|exception|abort", re.I)


def explain_failure(log, mtp, proj, proj_gpu, model=None, kv=None):
    try: lines = open(log, errors="replace").read().splitlines()
    except OSError: lines = []
    errs = [l for l in lines if ERR.search(l)]
    print(f"\n{R}{B}llama-server did not start.{N} Its error output:\n")
    for l in (errs[-15:] or lines[-20:]): print("   " + l[-220:])
    print(f"\n   (full log: {log})\n")
    text = "\n".join(lines).lower()
    oom = "out of memory" in text or "failed to allocate" in text or "cudamalloc" in text
    if "unknown" in text and ("type" in text or "architecture" in text):
        print(f"{B}This model's file type is not known to this llama-server.{N} Ternary Bonsai PTQ1_0 / PQ2_0 files need the PrismML\n"
              f"llama.cpp build (README.md), and a model newer than the build may need a newer one.\n")
    if model and any(EXPERTS.match(k) for k in gguf_tensors(model["path"])) and model["size"] > 7.5e9:
        print(f"{B}This is a mixture-of-experts model bigger than the GPU,{N} so all of it went to the GPU. The kit runs these models\n"
              f"on PolyStrata, which keeps part of the model in system RAM: get one with d at the model menu (README.md).\n")
    print(f"{B}If it did not fit in the GPU's memory{N}" + (" (it says out of memory above)" if oom else "") + ", you can:")
    print("   a) use a smaller context")
    if mtp: print("   b) turn MTP off (it needs its own memory on the GPU)")
    if proj and proj_gpu: print("   c) process images on the CPU instead of the GPU")
    if kv and kv != KV: print(f"   d) the {KV} K/V cache (more context, lower quality): the next try suggests it")
    print("   - and check nothing else is using the GPU:")
    for line in gpu_busy_advice("     "): print(line)


# ------------------------------------------------------------------ the EXL3 engine (experimental): TabbyAPI + exllamav3
# TabbyAPI reads config.yml (JSON is valid YAML) and its templates / sampler_overrides from the folder it starts in; it
# is started through runpy so neither that folder nor the script's own is put on sys.path ahead of its tree.
EXL3_BOOT = ("import runpy, sys\nT = sys.argv[1]\nsys.path.insert(0, T)\nsys.argv = [T + '/main.py']\n"
             "runpy.run_path(T + '/main.py', run_name='__main__')\n")


def exl3_python(): return os.path.join(EXL3_HOME, "venv", "bin", "python")
def exl3_tabby(): return os.path.join(EXL3_HOME, "tabbyAPI")


def exl3_installed():
    """install-exl3.sh finished: its stamp, the venv's python and TabbyAPI's main.py are there."""
    return (os.path.isfile(os.path.join(EXL3_HOME, "INSTALLED")) and os.access(exl3_python(), os.X_OK)
            and os.path.isfile(os.path.join(exl3_tabby(), "main.py")))


def exl3_sampling(model):
    """The EXL3 model's sampling, always explicit: the kit's entry, else its generation_config.json (min-p 0 and presence
    penalty 0 added), else llama.cpp's defaults written out."""
    rec = EXL3_RECOMMENDED.get((model.get("exl3") or {}).get("sig", "")) or {}
    if rec.get("sampling"): return dict(rec["sampling"])
    try:
        with open(os.path.join(model["path"], "generation_config.json")) as f: g = json.load(f)
    except (OSError, ValueError): g = {}
    if "temperature" in g:
        return {"temperature": g["temperature"], "top_p": g.get("top_p", 1.0), "top_k": g.get("top_k", 0), "min_p": g.get("min_p", 0.0), "presence_penalty": 0.0}
    e = ENGINE_SAMPLING
    return {"temperature": e["temp"], "top_p": e["top_p"], "top_k": e["top_k"], "min_p": e["min_p"], "presence_penalty": 0.0}


def exl3_config(model, ctx, mtp, draft_n, cache_mode, port):
    """TabbyAPI's settings for one model: the lab's launch settings (loopback only, so no API key; one request at a time;
    explicit sampling for requests that set none, as opencode's: the model's own values in its sampling section, which
    wins over generation_config.json and the global preset -- temperature 1.0, top-p 0.95, top-k 20, min-p 0, presence
    penalty 0 for Qwen3.8; its chat template's reasoning and tool-call format)."""
    d = model["path"].rstrip("/")
    return {
        "network": {"host": "127.0.0.1", "port": port, "disable_auth": True, "allowed_origins": [], "web_ui": False,
                    "api_servers": ["OAI"], "send_tracebacks": False, "sse_ping_interval": 15, "access_log": False,
                    "disable_fetch_requests": True, "enable_metrics": False},
        "logging": {"log_prompt": False, "log_generation_params": False, "log_requests": False, "log_live_status": False,
                    "log_timestamps": True, "log_auth_keys": False, "log_chat_completion_requests": False},
        "model": {"model_dir": os.path.dirname(d), "model_name": os.path.basename(d), "inline_model_loading": False,
                  "use_dummy_models": False, "backend": "exllamav3", "max_seq_len": ctx, "cache_size": ctx,
                  "cache_mode": cache_mode, "max_batch_size": 1, "chunk_size": 2048, "output_chunking": True,
                  "tensor_parallel": False, "gpu_split_auto": True, "vision": False, "use_generation_config": True,
                  "warmup": True, "reasoning": True, "reasoning_start_token": "auto", "reasoning_end_token": "auto",
                  "start_in_reasoning": "auto", "tool_format": "auto",
                  "sampling": {k: {"override": v, "force": False} for k, v in exl3_sampling(model).items()}},
        "draft_model": ({"draft_mode": "mtp", "draft_cache_mode": cache_mode, "draft_num_tokens": draft_n} if mtp
                        else {"draft_mode": "disabled"}),
        "sampling": {"override_preset": "safe_defaults"},
        "memory": {"sysmem_recurrent_cache": 2048, "sysmem_kv_cache": 0},
        "developer": {"unsafe_launch": False, "disable_request_streaming": False, "realtime_process_priority": False},
    }


def start_exl3(model, c, port, log):
    """TabbyAPI with this model, in its own folder under ~/.cache/llm-launch/ (its config.yml is kept there)."""
    run = os.path.join(LOG_DIR, "exl3-" + time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(run, exist_ok=True)
    cfg = exl3_config(model, c["ctx"], c["mtp"], c["draft_n"], c["cache_mode"], port)
    with open(os.path.join(run, "config.yml"), "w") as f: json.dump(cfg, f, indent=1)
    for sub in ("templates", "sampler_overrides"):
        src, dst = os.path.join(exl3_tabby(), sub), os.path.join(run, sub)
        if os.path.isdir(src) and not os.path.lexists(dst): os.symlink(src, dst)
    argv = [exl3_python(), "-I", "-c", EXL3_BOOT, exl3_tabby()]
    fh = open(log, "w")
    fh.write(f"$ (in {run}) {exl3_python()} -I -c <runpy main.py> {exl3_tabby()}\n{json.dumps(cfg)}\n\n"); fh.flush()
    p = subprocess.Popen(argv, cwd=run, stdout=fh, stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID"),
                         start_new_session=True)
    return p, argv


def choose_exl3(st, model):
    """MTP and context for an EXL3 model (no image or RAM questions: the lab runs it text-only, all of it on the GPU)."""
    info = model["exl3"]; rec = EXL3_RECOMMENDED.get(info["sig"]) or {}
    mem = st.setdefault("models", {}).setdefault(model["name"], {})
    print(f"\n{B}EXL3 engine{N} ({R}experimental{N}: our tests of it are still running). {info['bits']} bits per weight"
          + (f": {rec['label']}." if rec else "; not a file this kit tested."))
    if rec.get("note"): print(f"   {R}{rec['note']}{N}")
    ctxs = rec.get("ctx") or {}
    mtp = False
    if info["mtp"]:
        print(f"\n{B}MTP{N} (a built-in draft head that makes generation faster).")
        on, off = ctxs.get("mtp_on"), ctxs.get("mtp_off")
        if on and off: print(f"   {D}For an 8 GB card, from the lab's measurements: about {on:,} tokens with MTP on"
                             + (" (estimated)" if "mtp_on" in (rec.get("estimated") or []) else "") + f", {off:,} with it off.{N}")
        default = mem.get("draft", rec.get("mtp_default", True))   # off for the 1.75 bpw model (Kyle's rule, 11-28); on, the option
        if st.get("_mtp_failed", {}).get(model["name"]):     # it just failed to start with MTP on: suggest it off
            default = False
            print(f"   {D}It did not start with MTP on just now: MTP off leaves more room.{N}")
        mtp = yes(f"Use MTP? ({rec.get('draft_note', 'not measured yet')}; off: more context)", default=default)
    key = f"engine=exl3,mtp={'on' if mtp else 'off'}"
    suggested = ctxs.get("mtp_on" if mtp else "mtp_off")
    last = st.get("_tried", {}).get(f"{model['name']}|{key}") or mem.get("ctx", {}).get(key)
    native = info.get("native")
    print(f"\n{B}Context{N} (how many tokens the model can keep in view at once).")
    if suggested and ("mtp_on" if mtp else "mtp_off") in (rec.get("estimated") or []):
        print(f"   Estimated from the lab's measurements for an 8 GB card: {suggested:,} (not run yet: if it does not fit, try less)")
    elif suggested: print(f"   Measured by the lab in an 8 GB limit set to match this laptop: {suggested:,}")
    else: print("   No number for this model: enter one (if it does not fit, the server will say so)")
    if last: print(f"   You used {last:,} last time.")
    lim8 = (rec.get("ctx8") or {}).get("mtp_on" if mtp else "mtp_off")
    if lim8: print(f"   K/V cache: {EXL3_CACHE_HI} bits (the higher quality) holds up to about {lim8:,} tokens (estimated); for more, {rec.get('cache_mode', '4,4')}.")
    while True:
        v = ask("Context", default=str(last or suggested or ""))
        ctx = parse_ctx(v) if v else None
        if ctx and ctx >= 2048:
            if native and ctx > native: ctx = native
            ctx = ctx // 256 * 256                     # exllamav3: a multiple of 256
            break
        print("   Enter a number of tokens, e.g. 40960 or 40k.")
    # never FP16: 8,8 where it holds the context (or for a model with no numbers), the entry's 4,4 above that
    cache_mode = EXL3_CACHE_HI if (not rec or (lim8 and ctx <= lim8)) else rec.get("cache_mode", "4,4")
    print(f"   K/V cache: {cache_mode} bits")
    return {"mtp": mtp, "proj": None, "proj_gpu": False, "ctx": ctx, "key": key, "draft_n": rec.get("draft_n", 2),
            "cache_mode": cache_mode, "engine": "exl3"}


def explain_exl3_failure(log, c):
    try: lines = open(log, errors="replace").read().splitlines()
    except OSError: lines = []
    errs = [l for l in lines if ERR.search(l)]
    print(f"\n{R}{B}The EXL3 engine (TabbyAPI) did not start.{N} Its error output:\n")
    for l in (errs[-15:] or lines[-20:]): print("   " + l[-220:])
    print(f"\n   (full log: {log})\n")
    text = "\n".join(lines).lower()
    print(f"{B}If it did not fit in the GPU's memory{N}" + (" (it says out of memory above)" if "out of memory" in text else "") + ", you can:")
    print("   a) use a smaller context")
    if c["mtp"]: print("   b) turn MTP off")
    print("   - and check nothing else is using the GPU:")
    for line in gpu_busy_advice("     "): print(line)
    print(f"   The EXL3 engine is experimental (README.md). To reinstall it:  bash {os.path.join(KIT, 'install-exl3.sh')}")


# ------------------------------------------------------------------ PolyStrata (experimental): the mixture-of-experts models
def engine_of(model):
    """'exl3', 'polystrata' (a mixture-of-experts file the kit runs there), or None (PrismML's llama.cpp)."""
    if model.get("engine"): return model["engine"]
    return "polystrata" if model.get("name") in POLY else None


def poly_python(): return os.path.join(POLY_HOME, "venv", "bin", "python")
def poly_terminal(): return os.path.join(POLY_HOME, "PolyStrata", "terminal")
def poly_engine(): return os.path.join(POLY_HOME, "engine", "strata-poly")


def poly_installed():
    """install-polystrata.sh finished for the pinned version: its stamp, the venv's python, the engine and the server."""
    try:
        with open(os.path.join(POLY_HOME, "INSTALLED")) as f: stamp = f.read().strip()
    except OSError: return False
    return stamp.startswith(POLY_STAMP_PREFIX) and all(os.path.exists(x) for x in (poly_python(), poly_engine(), os.path.join(poly_terminal(), "serve", "server.py")))


def poly_state():
    """"ok" (the pinned version is installed), "old" (an earlier version's stamp: install-polystrata.sh updates it in place,
    about 0.1 GB) or "missing". Kyle 12-08: after the poly.12 update an older install read as "not installed"."""
    if poly_installed(): return "ok"
    return "old" if os.path.isfile(os.path.join(POLY_HOME, "INSTALLED")) else "missing"


def poly_missing_words(state=None, dashboard=None):
    """What to tell when a model on PolyStrata cannot start: an update or an install. Kyle 12-08: the dashboard never tells
    anyone to run a command -- it offers the update itself (kit_parts) -- so text the dashboard shows (llm-configs, lmdash-serve,
    llm-tune run by it: no terminal) points at its button; the terminal's own output names the command."""
    state = state or poly_state()
    if dashboard is None: dashboard = not sys.stdout.isatty()
    if dashboard:
        return ("PolyStrata needs an update: press Update PolyStrata at the top of the setups (about 0.1 GB)" if state == "old" else
                "PolyStrata is not installed: press Install PolyStrata at the top of the setups (about 0.6 GB)")
    cmd = f"bash {os.path.join(KIT, 'install-polystrata.sh')}"
    if state == "old": return f"PolyStrata needs an update (one command: {cmd}, or Update PolyStrata in the dashboard)"
    return f"PolyStrata is not installed: {cmd} (or Install PolyStrata in the dashboard)"


def update_polystrata(ask=True):
    """After a kit update (Kyle 12-08: on the laptop, Inkling and Qwen 4 "said no polystrata" after the poly.12 pin): an older
    PolyStrata is updated in place by install-polystrata.sh --yes; asked first from a terminal (yes by default), run
    without asking by the dashboard's update job. True when it is current afterwards."""
    if poly_state() != "old": return poly_installed()
    print(f"{B}PolyStrata{N} needs an update for this kit (about 0.1 GB; its Python and packages are kept).")
    if ask and not NONINTERACTIVE[0] and not yes("Update it now?", default=True):
        print(f"   Later:  bash {os.path.join(KIT, 'install-polystrata.sh')}"); return False
    ok = subprocess.call(["bash", os.path.join(KIT, "install-polystrata.sh"), "--yes"]) == 0 and poly_installed()
    print("   " + ("PolyStrata is up to date" if ok else f"{R}PolyStrata did not update{N} (see above; or run: bash {os.path.join(KIT, 'install-polystrata.sh')})"))
    return ok


def poly_lib_dirs():
    """The folders of the CUDA 13 libraries the engine loads (install-polystrata.sh found them in the venv)."""
    try:
        with open(os.path.join(POLY_HOME, "lib_dirs.txt")) as f: return [d for d in f.read().strip().split(":") if d]
    except OSError: return []


def poly_server_mib(name=None, ctx=None):
    """The RAM a model's server and engine buffers take beside its experts, before llm-tune --arena measured it here: the
    lab's measured reserve for this context (arena_reserve: the context the lab measured that is the nearest at or above
    it; above every one it measured, its server_mib or the largest reserve, whichever is more), else its entry's server_mib,
    else POLY_SERVER_MIB (3 GiB, estimated)."""
    info = POLY.get(name) or {}
    base = int(info.get("server_mib") or POLY_SERVER_MIB)
    r = poly_reserve_mib(name, ctx)
    return r if r else base


# Kyle 12-08: "manually specifying ram to use isn't really how polystrata is meant to work; you just open apps first and then
# let it automatically size itself." PolyStrata (its BACKENDS.md, "When the experts do not fit in RAM"): with no
# --ram-experts-mib it takes, once its GPU part is loaded, the RAM free then (MemAvailable; under a cgroup no more than its
# room) less 4 GiB for the experts outside the GPU, and keeps them; the rest are read from the SSD as needed. So by default
# the launcher passes nothing and the engine sizes itself at each start. Only where the lab measured that 4 GiB too thin
# (reserve_mib: Qwen 4 at 262,144 and up) it passes the RAM free at this start less the measured reserve, computed fresh each
# time. A lower cap, where there is one, bounds it: what llm-tune --arena measured holding on this laptop for the context,
# and the RAM limit set with llm-launch --ram (optional; never asked).
POLY_ENGINE_RESERVE_MIB = 4096

# KEEP 8 GB FREE (Kyle 12-08: "I think a fixed 'keep 8gb free' would be helpful"): an optional mode, off by default (the
# default stays PolyStrata sizing itself: open the programs first, then start the model). On, the models on PolyStrata
# leave 8 GB of RAM free for other programs while they run. PolyStrata v0.2.20-poly.12 (its source): its RAM guard's floor
# is --conversation-cache-min-free-mib N (default 2,560); with less than N + min(512, N / 4) MiB free it gives RAM back --
# its checkpoint buffers and the RAM pages of the experts outside the GPU, which are then read from the SSD as needed (only
# --lock-experts pins them) -- until N + 768 is free again, and it makes no new checkpoint buffers below it. The RAM it
# takes at a start is not a setting (the RAM free then less 4 GiB, a constant), so the launcher sizes that part itself:
# --ram-experts-mib = the RAM free now less the 8 GB and the 1 GB the default leaves between its start (4 GiB) and its
# guard (3 GiB), at least 1,024 (PolyStrata's own least); nothing when every expert fits beside them. Saved as "keep_free"
# in state.json: llm-launch --keep-free on|off, the dashboard's toggle (llm-configs.py keep-free on|off). Both of the
# launcher's starts (llm-launch, lmdash-serve) use it. Kyle 12-08: "Don't test the 'keep 8gb free' mode outside of making
# sure it loads, just push it as a config, [the laptop's] own tuning can determine the speed it allows": no lab speed; the
# dashboard's setups check (llm-tune --configs) measures each setup with it while it is on (cfg_check, keep_free_apply), kept apart
# from the default's; the other tuning steps (fit, the largest context, the Qwen 4 sizes) measure the default.
KEEP_FREE_MIB = 8192            # kept free: the guard gives RAM back below this
KEEP_FREE_FLOOR_MIB = 7680      # --conversation-cache-min-free-mib: 7,680 + 512 = 8,192
KEEP_FREE_SLACK_MIB = 1024      # beside the experts at the start, as the default leaves (4 GiB start, 3 GiB guard)


def images_on(st):
    """Whether models that can read images start with their image file (Kyle 12-08: off by default on this laptop)."""
    return bool((st or {}).get("images"))


def keep_free_on(st):
    return bool((st or {}).get("keep_free"))


def keep_free_mib(st):
    """The RAM to keep free for other programs (MiB), or None (the default: PolyStrata sizes itself)."""
    return KEEP_FREE_MIB if keep_free_on(st) else None


def keep_free_apply(c, name, st, avail=None):
    """The launch config c with the keep-free mode's flags when it is on (its experts' RAM from what is free now, for c's
    context, and the guard's floor), else c as it is: llm-tune --configs measures a setup this way (keep_free_tune)."""
    keep = keep_free_mib(st)
    if not keep: return c
    return dict(c, experts_mib=poly_auto_arena(name, c.get("mtp"), c.get("ctx") or POLY[name]["ctx"], st, avail, keep)[0],
                min_free_mib=KEEP_FREE_FLOOR_MIB)


def poly_reserve_mib(name, ctx):
    """The RAM to keep beside the experts at this context where the lab measured PolyStrata's own 4 GiB too thin (the entry's
    reserve_mib: the context it measured that is the nearest at or above this one, else the largest), else None."""
    res = (POLY.get(name) or {}).get("reserve_mib") or {}
    if not res or not ctx: return None
    above = sorted(k for k in res if k >= ctx)
    v = res[above[0]] if above else max((x for x in res.values() if x), default=None)
    return v if v and v > POLY_ENGINE_RESERVE_MIB else None


def poly_auto_arena(name, draft, ctx, st=None, avail=None, keep=None):
    """(--ram-experts-mib, or None to let PolyStrata size itself, and how, in plain words), worked out fresh at each start
    from the RAM free now. keep: the RAM to keep free for other programs (keep_free_mib: the 8 GB mode), else None."""
    avail = meminfo().get("MemAvailable") if avail is None else avail
    outside = poly_outside_gb(POLY[name]) * 1e9 / 2**20
    reserve = poly_reserve_mib(name, ctx)
    if keep: reserve = max(reserve or 0, keep + KEEP_FREE_SLACK_MIB)
    if avail is None: return (1024, f"1 GB for its experts, keeping {gib(keep)} free (the free RAM could not be read)") if keep else (None, "PolyStrata takes what is free when it starts")
    fits = outside + (reserve or POLY_ENGINE_RESERVE_MIB) <= avail
    if fits: mib, own, how = None, outside, f"all its experts fit in the {gib(avail)} free now" + (f", with {gib(keep)} kept free" if keep else "")
    elif keep:
        mib = own = max(1024, avail - reserve)
        how = (f"{gib(own)} for its experts, keeping {gib(keep)} free for other programs: the {gib(avail)} free now, less those"
               f" {gib(keep)} and {gib(KEEP_FREE_SLACK_MIB)} beside them (llm-launch --keep-free off: it takes what is free)")
    elif reserve:
        mib = own = max(1024, avail - reserve)
        how = f"{gib(own)} for its experts: the {gib(avail)} free now, less {gib(reserve)} it needs beside them at {ctx:,} tokens"
    else:
        mib, own = None, max(0, avail - POLY_ENGINE_RESERVE_MIB)
        how = f"PolyStrata takes what is free when it starts: {gib(avail)} now, so about {gib(own)} for its experts"
    caps = []
    t = poly_tuned_arena(name, draft, ctx)
    if t: caps.append((t, "as much as held on this laptop when llm-tune --arena measured it"))
    b = ram_budget(st or {})
    if b: caps.append((max(1024, b - poly_server_mib(name, ctx)), f"the RAM limit you set ({gib(b)}; llm-launch --ram)"))
    for cap, why in sorted(caps):
        if cap < own: mib, own, how = cap, cap, f"{gib(cap)} for its experts: {why}"; break
    return mib, how


def poly_experts_mib(budget, name=None, ctx=None):
    """The RAM the engine may hold for the experts outside the GPU (--ram-experts-mib): the budget less what the server
    and the engine's buffers take beside them at this context (poly_server_mib)."""
    return max(1024, int(budget) - poly_server_mib(name, ctx))


# The RAM arena tuned on this machine (Kyle 12-07: "6gb is a huge drop from 8. Can it not tune finer? It's a very limited
# hardware stack", so every bit of it should be used): llm-tune --arena searches, in 256 MiB steps, the
# largest --ram-experts-mib that holds a prompt filling the context here (the server stays up, PolyStrata's own RAM guard
# gives none of it back, no swapping, the desktop keeps its share free) and saves it per context and RAM budget in the
# model's tuned.json record ("arena": {"<context>": {"mib", "budget", "measured"}}). The launcher uses it for that context
# (or for a smaller one: what holds a longer prompt holds a shorter one); before tuning, the budget less the model's server
# share (poly_experts_mib) is the fallback.
ARENA_STEP_MIB = 256


def poly_tuned_arena(name, draft, ctx, budget=None):
    """The arena llm-tune --arena measured holding here for this file and drafting setting, at this context or the nearest
    larger one it measured (a cap: the launcher never gives more); None before tuning. `budget`: only one measured with that
    RAM setting (kept for callers; the launcher no longer asks for one)."""
    rec = (load_tuned().get(f"{name}|{poly_tune_key(draft)}") or {})
    got = sorted((int(k), v["mib"]) for k, v in (rec.get("arena") or {}).items()
                 if str(k).isdigit() and isinstance(v, dict) and v.get("mib") and (budget is None or v.get("budget") == budget) and int(k) >= (ctx or 0))
    return got[0][1] if got else None


def poly_experts_for(name, draft, ctx, budget=None, avail=None):
    """(--ram-experts-mib or None, how, in plain words): poly_auto_arena, with `budget` as the RAM limit when given."""
    return poly_auto_arena(name, draft, ctx, {"ram_budget_mib": budget} if budget else load_state(), avail)


def poly_ram_flag(name, budget, avail, ctx=None):
    """--ram-experts-mib for this size, or None to leave PolyStrata's own choice: it holds all the experts outside the GPU
    when they fit in the RAM free now, else what is free less 4 GiB. The budget (less the server's part at this context)
    is passed only when it is lower, so it is a ceiling, never more than the engine would take by itself."""
    ours = poly_experts_mib(budget, name, ctx)
    outside = poly_outside_gb(POLY[name]) * 1e9 / 2**20
    own = outside if avail is None or outside <= avail else avail - 4096
    return ours if ours < own else None


def poly_held_gb(info):
    """About the GB of a size's experts an 8 GB card holds (PolyStrata setup's poly_held_gb, at 32K)."""
    return min(info["arena_gb"], max(0.0, POLY_VRAM_GIB - info["beside_gb"]) * 1.073741824)


def poly_outside_gb(info):
    return max(0.0, info["arena_gb"] - poly_held_gb(info))


def poly_fits(name, budget):
    """Whether this size's experts outside the GPU fit the RAM the budget gives them (else part of them are read from the
    SSD while it runs: slower, the same answers)."""
    return poly_outside_gb(POLY[name]) <= poly_experts_mib(budget, name) * 2**20 / 1e9


def poly_advice(name, budget, members):
    """For a PolyStrata file: '' for the highest-quality size of its model whose experts fit the RAM budget (the one to
    use), 'smaller and faster, a little less accurate' for a smaller one, or what a bigger one costs (it is read partly from
    the SSD). members: the file names to compare with (the files on disk, or the download menu's)."""
    info = POLY.get(name)
    if not info or not budget: return ""
    if not poly_fits(name, budget):
        over = poly_outside_gb(info) - poly_experts_mib(budget, name) * 2**20 / 1e9
        return (f"higher quality, slower here: about {over:.1f} GB of its experts do not fit the RAM you allowed, so they are read "
                f"from the SSD as needed")
    fam = [n for n in set(members) | {name} if (POLY.get(n) or {}).get("family") == info["family"] and poly_fits(n, budget)]
    best = max(fam, key=lambda n: POLY[n]["rank"])
    return "" if POLY[best]["rank"] <= info["rank"] else "smaller and faster, a little less accurate"


def poly_draft_file(model):
    """A PolyStrata model's draft model file when it is next to the model at its published size (where the download menu
    puts it), else None (its own block, or a file not there)."""
    info = POLY.get(model.get("name")) or {}
    if info.get("draft_kind") != "file": return None
    rel, size = info["draft_file"]
    d = model.get("dir") or os.path.dirname(model.get("path", ""))
    places = [os.path.join(d, rel), os.path.join(d, os.path.basename(rel))]
    places += [os.path.join(dl_dest(x), rel) for x in DOWNLOADS if x["files"][0][0] == model.get("name")]
    return next((p for p in places if os.path.isfile(p) and os.path.getsize(p) == size), None)


def poly_pack(model):
    """The folder PolyStrata keeps a model's tokenizer and expert counts in (made once from the model file, as its setup's
    step 6 does). None when that fails."""
    pack = os.path.join(POLY_HOME, "packs", re.sub(r"[^a-z0-9.]+", "-", re.sub(r"\.gguf$", "", model["name"].lower())).strip("-"))
    if os.path.isfile(os.path.join(pack, "tokenizer", "vocab.json")): return pack
    print(f"   preparing the model for PolyStrata (once: its tokenizer, from the model file) ...")
    r = subprocess.run([poly_python(), os.path.join(poly_terminal(), "tools", "strata_tokenizer.py"), "--gguf", model["path"], "--out", pack],
                       cwd=poly_terminal(), capture_output=True, text=True)
    if r.returncode or not os.path.isfile(os.path.join(pack, "tokenizer", "vocab.json")):
        print(f"{R}   could not prepare it:{N} " + (r.stderr or r.stdout).strip()[-400:]); return None
    return pack


def poly_tune_minutes(ctx):
    """Rough minutes for llm-tune's check of one PolyStrata context: its long prompt at the lab's 330 tokens/s, plus the
    start and the shorter requests (262,144: about 15; 131,072: about 9)."""
    return round(ctx / 330 / 60) + 2


def poly_tune_key(draft, small=False):
    """The key a PolyStrata setting's measurement is saved under in tuned.json (after the file name)."""
    return f"engine=polystrata,draft={'on' if draft else 'off'}" + (",small=on" if small else "")


def poly_larger_ctx(model, c):
    """The larger context the lab saw hold for a PolyStrata model with this config (ctx_max; with drafting on,
    ctx_max_draft where that is less), or None when there is none above its default."""
    info = POLY[model["name"]]
    top = (info.get("ctx_max_draft") if c.get("mtp") else None) or info.get("ctx_max")
    return top if top and top > info["ctx"] else None


def poly_default_ctx(model, c, st=None):
    """The context the launcher proposes for a PolyStrata model with this config (before any llm-tune result), which
    llm-tune fill-tests: its default (Kyle 11-28, latest: 131,072 for the measured files; with drafting on, no more than
    holds with it), or the larger context the lab saw hold when "Use up to ... tokens?" was answered yes for it (st)."""
    info = POLY[model["name"]]
    base = min(info["ctx"], (info.get("ctx_max_draft") if c.get("mtp") else None) or info["ctx"])
    more = poly_larger_ctx(model, c)
    chose = bool((((st or {}).get("models") or {}).get(model["name"]) or {}).get("more_ctx"))
    return more if more and chose else base


def poly_suggest_top(name):
    """The most llm-tune's record proposes for a PolyStrata model (its "suggested"): the model's own default (Qwen 4:
    262,144, Kyle 12-08), never less than POLY_DEFAULT (131,072: what every record proposed at most before)."""
    return max(POLY_DEFAULT, int((POLY.get(name) or {}).get("ctx") or 0))


def poly_here_ctx(rec, want):
    """The context to propose on this laptop for a default of `want`, from llm-tune's record here: `want` when it held
    here (or more did), or when the record never tried it (it held at the top it was given, smaller than `want`: a record
    made when the default was 131,072); else the largest that held here (Kyle 12-08: "262,144 when it fits, else the
    largest that fits"). None without a record that held anything."""
    held = int((rec or {}).get("max_ctx") or 0)
    if not held: return None
    if held >= want or poly_measured_below(rec, want): return want
    return held


def poly_measured_below(rec, want):
    """Whether a PolyStrata record's fit test stopped short of `want`: its top context held, so a larger one was never
    tried (one checked up to 131,072 when 262,144 is wanted now). A record whose top did not hold is not."""
    top = (rec or {}).get("ladder_top")
    return bool(top) and top < want and ((rec or {}).get("max_ctx") or 0) >= top


def poly_default_config(st, model):
    """The launch config llm-launch gives a PolyStrata model by default, without questions (llm-tune measures this):
    full quality (no small-card settings), the model's drafting default (its draft model when that is next to it), the
    RAM budget as choose_poly passes it, the 8-bit K/V cache. ctx is set by the caller."""
    info = POLY[model["name"]]
    draft_path = poly_draft_file(model)
    draft = bool(info["draft_default"]) and (info["draft_kind"] != "file" or bool(draft_path))
    flag = poly_auto_arena(model["name"], draft, info["ctx"], st)[0]          # at its default context, from the RAM free now
    return {"engine": "polystrata", "mtp": draft, "draft_path": draft_path if draft else None, "proj": None, "proj_gpu": False,
            "ctx": None, "key": poly_tune_key(draft), "kv": info["kv"], "small_card": False, "experts_mib": flag, "draft_n": 0}


def thinking_level(v):
    """A thinking level's name from what was typed or saved: its name, its number (0.9) or its place in the menu (1-5);
    None when it is none of them."""
    v = str(v if v is not None else "").strip().lower()
    for i, (name, val, _) in enumerate(THINKING, 1):
        if v in (name, str(i), str(val)): return name
    return None


def thinking_label(name):
    """'high 0.9 (the model's own default)'."""
    _, val, note = next(t for t in THINKING if t[0] == name)
    return f"{name} {val}" + (f" ({note})" if note else "")


def thinking_effort(model_name, c):
    """The reasoning effort to write into PolyStrata's run config for this model and launch config: the level's number
    (balanced when the config has none: 0.4), or None for a model whose template takes none."""
    if not (POLY.get(model_name) or {}).get("thinking"): return None
    name = thinking_level((c or {}).get("thinking")) or THINKING_DEFAULT
    return next(val for n, val, _ in THINKING if n == name)


def choose_thinking(st):
    """How much the model thinks before it answers (Inkling 2 Mini), asked at each start; the saved choice is the default."""
    cur = thinking_level(st.get("thinking")) or THINKING_DEFAULT
    print(f"\n{B}Thinking{N} (how much the model thinks before it answers). Higher levels write several times more tokens,"
          f" so each answer takes longer; in our tests that brought little or no gain.")
    for i, (name, _, _) in enumerate(THINKING, 1): print(f"   {i}) {thinking_label(name)}")
    while True:
        got = thinking_level(ask("Thinking", default=cur))
        if got: break
        print("   Type a name (" + ", ".join(n for n, _, _ in THINKING) + ") or a number from 1 to 5.")
    st["thinking"] = got
    return got


def choose_poly(st, model):
    """The small-card settings (where PolyStrata has them: faster, lower quality, not the default), the context and, for a
    model whose template takes one, the thinking level, for a model that runs on PolyStrata; how much RAM it takes is worked
    out at the start from what is free then (poly_auto_arena; Kyle 12-08: open the apps first, then let it size itself)."""
    info = POLY[model["name"]]
    mem = st.setdefault("models", {}).setdefault(model["name"], {})
    print(f"\n{B}PolyStrata{N} ({R}experimental{N}): {info['family']} {info['size']}. It runs the experts the GPU has no room for from"
          f" system RAM, on the CPU.")
    budget = menu_budget(st)                            # for the size advice only (the RAM limit, or this laptop's suggestion)
    out = poly_outside_gb(info)
    avail = meminfo().get("MemAvailable")
    keep = keep_free_mib(st)
    if keep:
        print(f"\n{B}System RAM{N}: {gib(keep)} kept free for other programs while it runs (llm-launch --keep-free off: it takes what"
              f" is free when it starts). {D}It reads more of the model from the SSD, so it writes more slowly.{N}")
    else:
        print(f"\n{B}System RAM{N}: it takes what is free when it starts, so open the programs you will use first (the browser, the"
              f" editor), then start the model. {D}(to keep 8 GB free for other programs while it runs: llm-launch --keep-free on;"
              f" a fixed limit: llm-launch --ram){N}")
    if not keep and avail is not None and out * 1e9 / 2**20 + POLY_ENGINE_RESERVE_MIB > avail:
        print(f"   About {max(0.1, out - max(0, avail - POLY_ENGINE_RESERVE_MIB) * 2**20 / 1e9):.1f} GB of its experts will not fit in the RAM"
              f" free now: they are read from the SSD when a word needs them. The answers are the same, but it writes more slowly.")
    adv = poly_advice(model["name"], budget, [m["name"] for m in scan_models(st)])
    if adv.startswith("smaller"): print(f"   {D}A bigger size of this model would fit this laptop's RAM: this one is {adv}.{N}")
    small = False
    if info.get("small_card"):
        print(f"\n{B}Small-card settings{N} ({' '.join(info['small_card'])}): PolyStrata's own setup turns these on for an 8 GB card."
              f" They make writing faster, but change the answers a little: they leave out some of a word's experts"
              + (" and store some numbers more coarsely." if len(info["small_card"]) > 2 else "."))
        small = yes("Use them? (faster, lower quality, not recommended)", default=False)
    draft_path, draft = poly_draft_file(model), False
    print(f"\n{B}Drafting{N} (a draft block or model that guesses a few words ahead; it never changes what the model writes).")
    if info["draft_kind"] == "file" and not draft_path:
        print(f"   {D}Its draft model file, {info['draft_file'][0]}, is not next to it, so it runs without one (choose d to get it).{N}")
    else:
        print("   On is meant to write faster, but for some models it measured slower. Off means no draft model or draft block"
              + (" (PolyStrata's own guessing from the conversation stays on)" if info.get("lookup") else "") + " and frees the GPU memory it takes.")
        default = mem.get("draft", info["draft_default"])  # Kyle 11-27: on by default, off where it measured slower
        if st.get("_mtp_failed", {}).get(model["name"]):  # it just failed to start with drafting on: suggest it off
            default = False
            print(f"   {D}It did not start with drafting on just now: drafting off leaves more room.{N}")
        draft = yes(f"Use drafting? ({info['draft_note']})", default=default)
    print(f"\n   {D}K/V cache: {info['kv']} (8 bits" + (", the q8_0 rule" if info["kv"] != "q8_0" else "") + f").{N}")
    draft_max = info.get("ctx_max_draft") if draft else None   # less holds with drafting on (Inkling 2 Mini)
    key = "engine=polystrata" + (",small-card" if small else "") + (",draft" if draft_max else "")
    last = st.get("_tried", {}).get(f"{model['name']}|{key}") or mem.get("ctx", {}).get(key)
    native = gguf_meta(model["path"]).get("context_length")
    suggested = poly_default_ctx(model, {"mtp": draft})
    held = poly_larger_ctx(model, {"mtp": draft})
    held_src = "measured by the lab" + (" with drafting off" if info.get("ctx_max_draft") and not draft else "")
    mem.pop("lighter_ctx", None)                        # the answer to the old "Use 131,072 tokens instead?" (11-28): gone
    print(f"\n{B}Context{N} (how many tokens the model can keep in view at once).")
    mine = tuned_for(f"{model['name']}|{poly_tune_key(draft, small)}")      # llm-tune on this machine, these settings
    if keep and not (mine and mine.get("suggested")):  # the keep-free mode's speeds are the setups check's, measured with it on
        print("\n".join(keep_free_speed_lines(model["name"], draft, indent="   ")))
    if mine and mine.get("suggested"):
        here = poly_here_ctx(mine, suggested) or suggested         # 262,144 for Qwen 4 where it held (or was not tried yet) here
        print(f"   Measured on this machine (llm-tune, {mine.get('measured', '')}): {mine.get('max_ctx') or here:,} tokens held through a full prompt")
        if keep: print("\n".join(keep_free_speed_lines(model["name"], draft, indent="   ")))   # not the default mode's speeds
        elif mine.get("speed"): print("\n".join(speed_lines(mine, indent="   ")))
        if here < suggested:                            # less than the default: what held here, saying so
            print(f"   {R}{suggested:,} did not hold on this laptop{N}: {here:,}, the largest that did, is proposed.")
        suggested = here
        if (mine.get("max_ctx") or 0) > suggested: held, held_src = mine["max_ctx"], "held here"
        elif (mine.get("ladder_top") or 0) > suggested: held = None       # larger ones were measured here and did not hold
    else:
        if mine: print(f"   {R}Measured on this machine (llm-tune, {mine.get('measured', '')}): {mine.get('note') or 'no context held'}{N}")
        print(f"   {suggested:,} tokens: " + ("the default, measured by the lab to hold on a card and RAM like this laptop's"
                                             + (" (with drafting on)" if draft_max else "") if info["ctx_src"] == "measured"
                                             else f"expected from {info.get('expected_from')}, which held it (not measured with this file yet)"
                                             if info["ctx_src"] == "expected"
                                             else "PolyStrata's own default for these models (not measured on a laptop like this one yet)"))
        print(f"   {D}llm-tune measures what holds on this laptop ({suggested:,} tokens: about {poly_tune_minutes(suggested)} minutes).{N}")
    limit = plain = suggested                            # the default here; more_ctx records a larger one chosen over it
    if held and held > suggested:                       # Kyle 11-28 (latest): the larger one only when asked for
        print(f"   More is possible: up to {held:,} tokens ({held_src}). Which of the two is stronger is still being tested"
              + (" (for Inkling 2 Mini, about the same so far)." if info["family"].startswith("Inkling") else "."))
        if yes(f"Use up to {held:,} tokens?", default=bool(mem.get("more_ctx"))):
            suggested = limit = held
            found = offer_search(model, mine, native, held)        # Kyle 12-07: "use more context" runs the search
            if found and found > held: suggested = limit = found
        mem["more_ctx"] = suggested > plain             # (was "> 131,072": Qwen 4's 262,144 default is not "more")
    if last and last > limit:                            # more than holds: it could fail once a request grows that long
        print(f"   {D}You used {last:,} last time; {suggested:,} is proposed now.{N}"); last = None
    if last: print(f"   You used {last:,} last time.")
    while True:
        v = ask("Context", default=str(last or suggested))
        ctx = parse_ctx(v) if v else None
        if ctx and ctx >= 2048:
            if native and ctx > native: ctx = native
            break
        print("   Enter a number of tokens, e.g. 65536 or 64k.")
    flag, how = poly_auto_arena(model["name"], draft, ctx, st, avail, keep)      # worked out from the RAM free now, for this context
    print(f"   {D}RAM: {how}.{N}")
    thinking = choose_thinking(st) if info.get("thinking") else None     # only where the model's template takes one
    return {"engine": "polystrata", "mtp": draft, "draft_path": draft_path if draft else None, "proj": None, "proj_gpu": False, "ctx": ctx,
            "key": key, "kv": info["kv"], "small_card": small, "experts_mib": flag, "draft_n": 0, "thinking": thinking,
            "min_free_mib": KEEP_FREE_FLOOR_MIB if keep else None}


SEARCH_MAX_MIN = 120          # llm-tune's search for the largest context: its time limit per model (llm-tune.py SEARCH_BUDGET_MIN)


def offer_search(model, mine, native, held):
    """When "Use up to N tokens?" was answered yes for a model built for more than N, and llm-tune has not searched this
    laptop for its largest context yet: offers that search now (llm-tune --auto --max-context: larger contexts, each filled
    with a prompt, the largest that holds kept; at most SEARCH_MAX_MIN minutes). Returns the largest context that held
    (None when it did not run or found nothing more)."""
    prev = (mine or {}).get("search") or {}
    if not native or native <= held or prev.get("done") or not sys.stdin.isatty(): return None
    print(f"   This model is built for up to {native:,} tokens. llm-tune can find the largest context that fits on this laptop: it"
          f" tries larger contexts, each with a prompt that fills it, and keeps the largest that holds. It takes 15 to"
          f" {SEARCH_MAX_MIN} minutes, and nothing else should use the GPU meanwhile. No: start with {held:,} now.")
    if prev.get("lo"):
        print(f"   {D}An earlier search ran out of time: {prev['lo']:,} held" + (f", {prev['hi']:,} did not" if prev.get("hi") else "")
              + f". It goes on from there.{N}")
    if not yes("Find the largest context now?", default=True): return None
    run_tunes_now([model["name"]], search=True)
    c = poly_default_config(load_state(), model)
    rec = tuned_for(f"{model['name']}|{c['key']}") or {}
    if (rec.get("max_ctx") or 0) > held:
        print(f"   {B}{rec['max_ctx']:,} tokens hold on this laptop{N}: that is proposed now.")
        return rec["max_ctx"]
    print(f"   Nothing above {held:,} held here: {held:,} it is.")
    return None


# The K/V cache types a saved config may choose for a PolyStrata model (Kyle 11-27: never 16-bit on an 8 GB card): the
# model's own (q8_0; Gemma 4's int8 is the same rule) or 4-bit where a larger context needs the room.
POLY_KV_CHOICES = ("q8_0", "q4_0")
SAMPLING_KEYS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty")


def poly_kv(name, c):
    """The K/V cache for this launch: the config's choice when it names an allowed one, else the model's own."""
    kv = (c or {}).get("kv")
    return kv if kv in POLY_KV_CHOICES and POLY[name]["kv"] in POLY_KV_CHOICES else POLY[name]["kv"]


def poly_sampling(name, c):
    """The sampling block: the maker's (POLY), with any value the launch config sets itself ("sampling": a saved config's
    Advanced settings) in its place."""
    out = dict(POLY[name]["sampling"])
    for k, v in ((c or {}).get("sampling") or {}).items():
        if k in SAMPLING_KEYS and isinstance(v, (int, float)) and not isinstance(v, bool): out[k] = int(v) if k == "top_k" else float(v)
    return out


def poly_config(model, c, port, pack, log):
    """PolyStrata's run config for one model (its server reads it): the engine and its arguments (--ram-experts-mib only
    when the RAM budget caps what PolyStrata would hold: poly_ram_flag, or in the keep-free mode, with its RAM guard's floor
    --conversation-cache-min-free-mib: c["min_free_mib"]), the tokenizer pack, the CUDA libraries, the
    maker's sampling in full, "answer_room": false, full quality unless the small-card settings were chosen, and the
    thinking level as "reasoning_effort" where the model takes one (thinking_effort; 0.4 for balanced or no level), or
    the model's fixed effort (Qwen 4: "high") and its "arch" where its entry has them."""
    info = POLY[model["name"]]
    args = ["--model", model["path"], "--max-context", str(c["ctx"]), "--expert-profile", os.path.join(pack, "expert-profile.txt"),
            "--kv", poly_kv(model["name"], c)] + (["--ram-experts-mib", str(c["experts_mib"])] if c.get("experts_mib") else [])
    if c.get("min_free_mib"): args += ["--conversation-cache-min-free-mib", str(int(c["min_free_mib"]))]   # the keep-free mode
    if c.get("mtp") and c.get("draft_path"): args += ["--draft-model", c["draft_path"]]
    elif not c.get("mtp") and info["draft_kind"] == "own": args.append("--no-draft")       # the block in the model's own file
    if c.get("small_card") and info.get("small_card"): args += info["small_card"]
    cfg = {"exe": poly_engine(), "args": args, "cwd": poly_terminal(), "tokenizer": os.path.join(pack, "tokenizer"),
           "model_name": model_id(model["name"]), "display_name": f"{info['family']} {info['size']}", "log": log,
           "lib_dirs": poly_lib_dirs(), "port": port, "host": "127.0.0.1", "sampling": poly_sampling(model["name"], c), "answer_room": False}
    if not c.get("small_card"): cfg["env"] = {"STRATA_ROUTE_TAIL_SKIP": "0"}      # the tail skip off, whatever else says otherwise
    if not c.get("mtp"): cfg["mtp"] = False
    if info.get("arch"): cfg["arch"] = info["arch"]                                # Qwen 4: PolyStrata's qwen4exp handling
    effort = thinking_effort(model["name"], c)
    if effort is None: effort = info.get("effort")                                # Qwen 4: "high", its template's default
    if effort is not None: cfg["reasoning_effort"] = effort                       # always set: the requests bring none
    return cfg


def start_poly(model, c, port, log):
    """PolyStrata's server with this model, its run config kept in its own folder under ~/.cache/llm-launch/."""
    pack = poly_pack(model)
    if not pack: return None, None
    os.makedirs(LOG_DIR, exist_ok=True)
    import tempfile
    run = tempfile.mkdtemp(prefix="polystrata-" + time.strftime("%Y%m%d-%H%M%S") + "-", dir=LOG_DIR)   # its own: a fresh engine log
    cfg = poly_config(model, c, port, pack, os.path.join(run, "engine.log"))
    cfgp = os.path.join(run, "config.json")
    with open(cfgp, "w") as f: json.dump(cfg, f, indent=1)
    argv = [poly_python(), os.path.join(poly_terminal(), "serve", "server.py"), "--engine", "strata", "--config", cfgp, "--port", str(port)]
    libs = poly_lib_dirs() + ([os.environ["LD_LIBRARY_PATH"]] if os.environ.get("LD_LIBRARY_PATH") else [])
    fh = open(log, "w")
    fh.write(f"$ (in {poly_terminal()}) {' '.join(argv)}\n{json.dumps(cfg)}\n\n"); fh.flush()
    p = subprocess.Popen(argv, cwd=poly_terminal(), stdout=fh, stderr=subprocess.STDOUT, start_new_session=True,
                         env=dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", LD_LIBRARY_PATH=":".join(libs)))
    p.engine_log = cfg["log"]                  # where the engine says how much of the model it put on the GPU
    return p, argv


def poly_loaded(port):
    """PolyStrata's /health says the engine has loaded the model."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r: return json.loads(r.read()).get("loaded") is True
    except Exception: return False


# PolyStrata's engine, once it has loaded the model: "loaded in 10.5 s; 987 of 3072 routed experts in VRAM (3.8 GiB), ..."
POLY_LOADED_RE = re.compile(r"loaded in [0-9.]+ s; (\d+) of (\d+) routed experts in VRAM \(([0-9.]+) GiB\)")
POLY_GPU_WAIT_S = 10           # how long to wait for that line once /health says loaded


def poly_gpu_ok(engine_log, wait_s=None):
    """True when PolyStrata's own load line says some of the model's routed experts are on the GPU. Without the line,
    or with none there, the model loaded without the graphics card and would run very slowly on the CPU: says so, False."""
    wait_s = POLY_GPU_WAIT_S if wait_s is None else wait_s
    t0, found = time.time(), []
    while True:
        try: found = POLY_LOADED_RE.findall(open(engine_log, errors="replace").read()) if engine_log else []
        except OSError: found = []
        if found or time.time() - t0 >= wait_s: break
        time.sleep(0.5)
    if found and int(found[-1][0]) > 0:
        n, m, g = found[-1]
        rest = "" if int(n) >= int(m) else ", the rest in system RAM"
        print(f"   {D}PolyStrata: {int(n):,} of {int(m):,} of the model's experts on the GPU ({g} GiB){rest}.{N}")
        return True
    print(f"\n{R}{B}Stopped: the model loaded without using the graphics card{N} " + ("(PolyStrata put none of its experts on the GPU)"
          if found else "(PolyStrata did not say it put any of the model on the GPU)") + ", so it would run very slowly on the CPU.")
    print("   Check that the NVIDIA driver works (nvidia-smi should list the card, driver 580 or newer), and that nothing else is using the GPU:")
    for line in gpu_busy_advice("     "): print(line)
    print(f"   The engine's log: {engine_log}")
    return False


def explain_poly_failure(log, c):
    try: lines = open(log, errors="replace").read().splitlines()
    except OSError: lines = []
    errs = [l for l in lines if ERR.search(l)]
    print(f"\n{R}{B}PolyStrata did not start.{N} Its error output:\n")
    for l in (errs[-15:] or lines[-20:]): print("   " + l[-220:])
    print(f"\n   (full log: {log}; the engine's own log is next to its config in {LOG_DIR.replace(HOME, '~', 1)}/polystrata-*)\n")
    print(f"{B}You can:{N}")
    print("   a) use a smaller context" + (", or turn drafting off (it takes GPU memory)" if c.get("mtp") else ""))
    print("   b) check the NVIDIA driver: PolyStrata's engine needs 580 or newer (nvidia-smi shows it)")
    print("   - and check nothing else is using the GPU:")
    for line in gpu_busy_advice("     "): print(line)
    print(f"   PolyStrata is experimental (README.md). To reinstall it:  bash {os.path.join(KIT, 'install-polystrata.sh')}")


# ------------------------------------------------------------------ opencode
def model_id(name):
    return re.sub(r"[^a-z0-9.]+", "-", re.sub(r"\.gguf$", "", name.lower())).strip("-")


def jsonc_loads(text):
    """JSON with // and /* */ comments and trailing commas (what opencode accepts) -> object; ValueError if broken."""
    out, i, n, in_str = [], 0, len(text), False
    while i < n:
        c = text[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n: out.append(text[i + 1]); i += 2; continue
            if c == '"': in_str = False
            i += 1; continue
        if c == '"': in_str = True; out.append(c); i += 1; continue
        if text.startswith("//", i):
            j = text.find("\n", i); i = n if j < 0 else j; continue
        if text.startswith("/*", i):
            j = text.find("*/", i + 2); i = n if j < 0 else j + 2; continue
        out.append(c); i += 1
    return json.loads(re.sub(r",(\s*[}\]])", r"\1", "".join(out)))


def check_opencode_config():
    """Before anything is loaded: opencode will not start at all with a broken ~/.config/opencode/opencode.json. Offer to
    set it aside (kept as a backup) so a fresh one is written. Returns False to stop."""
    if not os.path.exists(OC_CONFIG): return True
    text = open(OC_CONFIG, errors="replace").read()
    try:
        json.loads(text); return True
    except ValueError:
        pass
    try:
        jsonc_loads(text); return True        # comments / trailing commas: fine for opencode; this script won't edit it
    except ValueError as e:
        err = e
    line = getattr(err, "lineno", None)
    print(f"\n{R}{B}Your opencode config has an error, and opencode will not start with it:{N} {OC_CONFIG}")
    if line:
        print(f"   line {line}: {text.splitlines()[line - 1].strip() if line <= len(text.splitlines()) else ''}")
    print(f"   ({err.msg if hasattr(err, 'msg') else err})")
    if yes("Set it aside (kept as a backup) and let this script write a fresh one?", default=True):
        bak = OC_CONFIG + time.strftime(".broken-%Y%m%d-%H%M%S")
        os.replace(OC_CONFIG, bak)
        print(f"   moved to {bak}; anything you want from it can be copied back by hand")
        return True
    print("   Fix that line by hand (or remove the file), then run this again.")
    return False


def update_opencode_config(mid, label, ctx, port):
    """Add / update this model's entry under provider llama-local. A config with comments (JSONC) is not edited: the
    entry is printed for you to paste, and this session gets it anyway (OPENCODE_CONFIG_CONTENT)."""
    entry = {"name": label, "limit": {"context": ctx, "input": ctx, "output": ctx}}
    prov = {"npm": "@ai-sdk/openai-compatible", "name": "Local llama.cpp",
            "options": {"baseURL": f"http://127.0.0.1:{port}/v1", "apiKey": "sk-local"}, "models": {mid: entry}}
    try:
        cfg = json.load(open(OC_CONFIG)) if os.path.exists(OC_CONFIG) else {"$schema": "https://opencode.ai/config.json"}
    except ValueError:
        # JSONC (comments): left as it is; this session gets the entry through OPENCODE_CONFIG_CONTENT anyway
        print(f"   {D}{OC_CONFIG} has comments, so it is left unchanged; this session gets the model entry anyway{N}")
        return prov
    p = cfg.setdefault("provider", {}).setdefault(PROVIDER, {})
    before = json.dumps(cfg, sort_keys=True)
    p.setdefault("npm", prov["npm"]); p.setdefault("name", prov["name"])
    opts = p.setdefault("options", {}); opts["baseURL"] = prov["options"]["baseURL"]; opts.setdefault("apiKey", "sk-local")
    p.setdefault("models", {})[mid] = entry
    if json.dumps(cfg, sort_keys=True) != before:
        os.makedirs(os.path.dirname(OC_CONFIG), exist_ok=True)
        bak = OC_CONFIG + ".bak-llm-launch"
        if os.path.exists(OC_CONFIG) and not os.path.exists(bak): shutil.copy2(OC_CONFIG, bak)
        tmp = OC_CONFIG + ".tmp"
        with open(tmp, "w") as f: json.dump(cfg, f, indent=2)
        os.replace(tmp, OC_CONFIG)
        print(f"   opencode config: {PROVIDER}/{mid} set to {ctx:,} tokens of context ({OC_CONFIG})")
    return prov


def load_kit():
    """kit.json: the opencode setup this kit's sessions use (its plugins with their options, and opencode settings)."""
    with open(KIT_JSON) as f: return json.load(f)


def _sha256(path):
    import hashlib
    try:
        with open(path, "rb") as f: return hashlib.sha256(f.read()).hexdigest()
    except OSError: return None


def plugin_path(p, quiet=False):
    """The local file of one kit.json plugin: a file in this kit, or a download (once, into ~/.config/llm-launch/plugins/)
    kept only if it matches its sha256, with the files it needs ("with": the system prompt's text, fetched and checked
    the same way). None if it cannot be had (no network): the session then runs without it."""
    if p.get("file"):
        path = os.path.join(KIT, p["file"])
        if os.path.isfile(path) and (not p.get("sha256") or _sha256(path) == p["sha256"]): return path
        print(f"{R}   the plugin file {path} is missing or changed{N}"); return None
    dest = _fetched(p, p["name"], quiet)
    for w in p.get("with") or []:                  # a plugin without its files is no plugin
        if not _fetched(w, f"{p['name']}: {w.get('save_as') or os.path.basename(w['url'])}", quiet): return None
    return dest


def _fetched(e, label, quiet=False):
    """One download kit.json names ({url, sha256, save_as}): kept in ~/.config/llm-launch/plugins/ once its sha256
    matches, and used from there from then on (offline too). None when it is not there and cannot be had."""
    dest = os.path.join(PLUGIN_DIR, e.get("save_as") or os.path.basename(e["url"]))
    if _sha256(dest) == e["sha256"]: return dest
    os.makedirs(PLUGIN_DIR, exist_ok=True)
    old = os.path.join(STATE_DIR, os.path.basename(dest))          # where versions before kit.json kept it
    if _sha256(old) == e["sha256"]:
        os.replace(old, dest); return dest
    tmp = dest + ".part"
    try:
        if not quiet: print(f"   downloading the plugin: {label} ...")
        with urllib.request.urlopen(e["url"], timeout=60) as r, open(tmp, "wb") as fh: fh.write(r.read())
        if _sha256(tmp) != e["sha256"]:
            os.remove(tmp); print(f"{R}   the downloaded plugin ({label}) does not match its checksum; not used{N}")
            return None
        os.replace(tmp, dest); return dest
    except Exception as ex:
        print(f"{R}   could not download the plugin {label} ({ex}){N}")
        return None


def _subst(v):
    """{kit}, {state} and {plugins} in kit.json option values: this kit's folder, ~/.config/llm-launch, and the folder
    the downloads are kept in (~/.config/llm-launch/plugins)."""
    if isinstance(v, str): return v.replace("{kit}", KIT).replace("{plugins}", PLUGIN_DIR).replace("{state}", STATE_DIR)
    if isinstance(v, list): return [_subst(x) for x in v]
    if isinstance(v, dict): return {k: _subst(x) for k, x in v.items()}
    return v


def opencode_env(cfg_content, tui=None):
    """The environment for the opencode this launcher starts: its session config, and no per-response output cap
    (opencode caps a response at 32,000 tokens unless OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX says more; the model
    entry's output limit is the whole context, as in the tests, so a long answer ends only when the model stops or the
    context is full). tui: the sidebar's config file (sidebar_config), or None."""
    env = dict(os.environ, OPENCODE_CONFIG_CONTENT=cfg_content, OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX="1048576")
    if tui: env["OPENCODE_TUI_CONFIG"] = tui
    return env


def _version(v):
    m = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", v or "")
    return tuple(int(x) for x in m.groups()) if m else None


def sidebar_config(st=None, kit=None):
    """The file that puts the task driver's task list in opencode's sidebar (kit.json "sidebar"), written for opencode's
    OPENCODE_TUI_CONFIG, or None for opencode's window as it comes. opencode reads your own ~/.config/opencode/tui.json
    too; that file is never touched. None when it is turned off (llm-launch --sidebar off), when you already use
    OPENCODE_TUI_CONFIG yourself, when opencode is older than the version the kit tests (an older one may not know these
    settings), or when the file is missing. With a newer opencode, which may not load it, opencode's own Todo panel stays."""
    kit = kit or load_kit()
    sb = kit.get("sidebar")
    if not sb or (st or {}).get("sidebar") is False: return None
    if os.environ.get("OPENCODE_TUI_CONFIG"):
        print(f"{D}(no task list in opencode's sidebar: you set OPENCODE_TUI_CONFIG yourself){N}"); return None
    have, want = _version(opencode_version()), _version(kit.get("opencode"))
    if not have or not want or have < want:
        print(f"{D}(no task list in opencode's sidebar: it needs opencode {kit.get('opencode')}){N}"); return None
    path = plugin_path(sb)
    if not path: return None
    cfg = {"$schema": "https://opencode.ai/tui.json", "plugin": [["file://" + path, _subst(sb.get("options") or {})]]}
    if have == want: cfg["plugin_enabled"] = {i: False for i in sb.get("hides") or []}
    try:
        os.makedirs(STATE_DIR, exist_ok=True)
        with open(TUI_JSON + ".tmp", "w") as f: json.dump(cfg, f, indent=1)
        os.replace(TUI_JSON + ".tmp", TUI_JSON)
    except OSError as e:
        print(f"{D}(no task list in opencode's sidebar: {e}){N}"); return None
    return TUI_JSON


def kit_setups(kit=None):
    """kit.json's setups (each a tested set of plugins), the default first. A kit.json from before setups existed: its
    one plugin list is the only setup."""
    kit = kit or load_kit()
    sets = kit.get("setups") or [{"id": "standard", "name": kit.get("setup", ""), "default": True, "plugins": kit.get("plugins", [])}]
    return sorted(sets, key=lambda s: not s.get("default"))


def setup_of(setup_id=None, kit=None):
    sets = kit_setups(kit)
    return next((s for s in sets if s.get("id") == setup_id), sets[0])


def fetch_plugins(kit=None, quiet=False):
    """[(plugin, local path or None)] for every plugin kit.json names (in any of its setups; each once)."""
    kit = kit or load_kit()
    seen, out = set(), []
    for s in kit_setups(kit):
        for p in s.get("plugins", []):
            k = p.get("file") or p.get("url")
            if k in seen: continue
            seen.add(k); out.append((p, plugin_path(p, quiet)))
    return out


def the_setup(st=None, kit=None):
    """The setup every session uses: kit.json's one setup (Kyle 11-28: "we dont need to offer a lighter mode anymore.
    remove any question that offers it."). Nothing is asked. Answers saved by the old setup question (kit-wide or per
    model, "setup" / "setup_default") no longer count and are dropped from `st` (saved once, when there were any)."""
    dropped = False
    for m in [st or {}] + [v for v in ((st or {}).get("models") or {}).values() if isinstance(v, dict)]:
        for k in ("setup", "setup_default"):
            if k in m: m.pop(k); dropped = True
    if dropped: save_state(st)
    return kit_setups(kit)[0]["id"]


MODES = ("autonomous", "plan-first", "interactive")
MODE_ASK = [
    "How should the agent work?",
    "  (a) as autonomously as possible: good for long or overnight sessions; it makes sensible assumptions, gets all the work",
    "      done, and lists its assumptions and any blocking questions at the end",
    "  (p) plan first: it asks its questions up front, then works on its own (untested)",
    "  (i) interactive: it asks its questions up front and as they come up (untested)",
]


def _mode_plugin(p):
    return os.path.basename(p.get("file") or p.get("url") or "").lower().startswith("interaction-mode")


def kit_mode_default(kit=None):
    """The mode kit.json starts a fresh install in (the interaction-mode plugin's 'default' option), or None when no setup
    has that plugin. autonomous is the tested mode: plan-first and interactive are untested."""
    for s in kit_setups(kit):
        for p in s.get("plugins", []):
            if _mode_plugin(p):
                d = (p.get("options") or {}).get("default")
                return d if d in MODES else "autonomous"
    return None


def choose_mode(st, kit=None):
    """autonomous, plan-first or interactive for this session, asked at each start when the kit has the interaction-mode
    plugin (None when it has not); the answer is remembered as the next default."""
    start = kit_mode_default(kit)
    if start is None: return None
    cur = st.get("mode") if st.get("mode") in MODES else start
    if not sys.stdin.isatty(): return cur
    print(f"\n{B}{MODE_ASK[0]}{N}"); print("\n".join(MODE_ASK[1:]))
    while True:
        v = ask("a, p or i", default=cur[0]).strip().lower()
        m = next((x for x in MODES if v and (x.startswith(v) or x.replace("-", " ") == v)), None)
        if m: break
        print("   type a (autonomous), p (plan first) or i (interactive)")
    st["mode"] = m; save_state(st)
    return m


def mode_label(mode):
    return {"autonomous": ", autonomous", "plan-first": ", plan first (untested)", "interactive": ", interactive (untested)"}.get(mode, "")


def _keeper(p):
    """The plugin that keeps the request through summaries: the task driver."""
    return "task-driver" in os.path.basename(p.get("file") or p.get("url") or "").lower()   # the file's name: the release's URL path names the repo


def setup_plugins(setup, mode=None):
    """The plugins of one kit.json setup for a session in this interaction mode: a task driver entry with "modes" is only
    for those modes (today one v4.4c entry serves every mode).
    No mode (a kit without the mode plugin): autonomous."""
    mode = mode if mode in MODES else "autonomous"
    return [p for p in setup.get("plugins", []) if "modes" not in p or mode in (p.get("modes") or [])]


def _driver_takes_answers(plugins):
    """False when this session's task driver takes a typed answer for a new request (an entry only for autonomous mode,
    as 0.4.1 was until 11-27); True when it handles answers (v4.2.1 and later do, in every mode), or there is no driver."""
    return all(any(m in (p.get("modes") or MODES) for m in ("plan-first", "interactive")) for p in plugins if _keeper(p))


def setup_label(setup_id=None, mode=None, kit=None):
    """'task driver v4.4c + v1.3b prompt, interactive (untested)', or with a mode's own driver ', with <its label>': the
    setup's name, the mode, and the driver entry's label when this mode has a driver of its own."""
    s = setup_of(setup_id, kit)
    extra = [p["label"] for p in setup_plugins(s, mode) if "modes" in p and p.get("label") and mode in MODES and mode != "autonomous"]
    return s.get("name", s["id"]) + mode_label(mode) + "".join(f", with {x}" for x in extra)


def usable_setup(setup_id, kit=None, mode=None):
    """The setup this session can really use. The setup has the task driver; without it a long session can lose your
    request when opencode summarizes it. If its driver (for this mode), or a file of the driver's release the setup takes
    (its system prompt), cannot be loaded, stop here, before a model server starts: there is no other setup to fall back
    to, and the results are for the two together."""
    s = setup_of(setup_id, kit or load_kit())
    keep = [p for p in setup_plugins(s, mode) if _keeper(p)]
    tested = keep + [p for p in setup_plugins(s, mode) if p.get("url") and not _keeper(p)]   # the release's other files: its prompt
    missing = [p for p in tested if not plugin_path(p, quiet=True)]
    if keep and not missing: return s["id"]
    web = [p for p in missing if p.get("url")]          # a release download not kept here yet (e.g. never online since)
    what = ("The task driver cannot be loaded, and a session without it can lose your request when it gets long. "
            if not keep or any(_keeper(p) for p in missing) else
            "The system prompt the task driver was tested with cannot be loaded, and the setup is tested as the two together. ")
    raise SystemExit(f"{R}{what}" + (f"It is downloaded once from the driver's GitHub release ({web[0]['url'].rsplit('/', 1)[0]}/), "
                     f"checked by its sha256 and kept in {PLUGIN_DIR.replace(HOME, '~', 1)}/; connect to the internet once and "
                     f"start again, or run llm-launch --fetch-plugins." if web else
                     f"Run llm-launch --fetch-plugins to see what is missing, or llm-launch --update to restore the "
                     f"kit's files.") + N)


def session_config(prov, setup_id=None, mode=None, plain=False, st=None):
    """What this launcher adds for its own opencode sessions only (your opencode.json keeps none of it): the plugins of
    kit.json's one setup (today: the v1.3b system prompt in place of opencode's own instructions, your project's AGENTS.md
    kept, and task driver v4.4c, which handles typed answers by the interaction mode; the interaction-mode plugin,
    started in `mode` when given, and told when this session's driver takes a typed answer for a new request, so
    /interactive can warn),
    kit.json's opencode settings (the compaction reserve used in the tests) and the setup's own (v4.4: the sub-agent tool
    off), plus the model entry (in case opencode.json could not be edited). A plain session gets only kit.json's."""
    kit = load_kit()
    if plain:
        # plain (a saved config with the task driver off; the lab's plain arm): opencode as it comes -- no system prompt,
        # no task driver, no interaction modes; the same opencode settings (the compaction reserve) and model entry
        cfg = {"provider": {PROVIDER: prov}, "plugin": []}
        cfg.update(_subst(kit.get("opencode_config") or {}))
        return json.dumps(cfg)
    paths = {(p.get("file") or p.get("url")): path for p, path in fetch_plugins(kit)}
    plugins = []
    setup = setup_of(setup_id, kit)
    chosen = setup_plugins(setup, mode)
    for p in chosen:
        path = paths.get(p.get("file") or p.get("url"))
        opts = _subst(p.get("options") or {})
        if _mode_plugin(p) and mode in MODES: opts = dict(opts, default=mode)
        if _mode_plugin(p) and not _driver_takes_answers(chosen): opts = dict(opts, answersAsRequests=True)
        # the driver's closing edge-check turn (v4.4b): on unless llm-launch --edge-check off
        if _keeper(p) and (load_state() if st is None else st).get("edge_check") is False: opts = dict(opts, edgeCheck=False)
        # the closing improvements line after it (v4.4c): on unless llm-launch --improve-check off
        if _keeper(p) and (load_state() if st is None else st).get("improve_check") is False: opts = dict(opts, improveCheck=False)
        if path: plugins.append(["file://" + path, opts])
        else: print(f"{R}   this session runs without: {p['name']}{N}")
    cfg = {"provider": {PROVIDER: prov}, "plugin": plugins}
    cfg.update(_subst(kit.get("opencode_config") or {}))
    # the setup's own opencode settings, for its sessions only (v4.4: the sub-agent tool off, as the lab ran it); a key both
    # have is merged, the setup's entries last (opencode takes the last matching permission rule)
    for k, v in _subst(setup.get("opencode_config") or {}).items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            merged = {x: y for x, y in cfg[k].items() if x not in v}; merged.update(v); cfg[k] = merged
        else: cfg[k] = v
    return json.dumps(cfg)


# ------------------------------------------------------------------ kit updates (git pull from GitHub)
def _git(*args, timeout=30):
    return subprocess.run(["git", "-C", KIT, *args], capture_output=True, text=True, timeout=timeout,
                          env=dict(os.environ, GIT_TERMINAL_PROMPT="0"))


def kit_is_clone():
    return os.path.isdir(os.path.join(KIT, ".git")) and shutil.which("git") is not None


def updates_waiting(timeout=8):
    """The changes on GitHub this copy of the kit does not have yet (their one-line descriptions, newest first): [] when
    it is up to date, None when it could not check (offline, not a git clone)."""
    if not kit_is_clone(): return None
    try:
        if _git("fetch", "--quiet", timeout=timeout).returncode: return None
        r = _git("log", "--format=%s", "HEAD..@{u}")
    except (subprocess.TimeoutExpired, OSError):
        return None
    return [s for s in r.stdout.split("\n") if s] if r.returncode == 0 else None


def update(ask_first=False, changes=None):
    """Bring the kit up to date (git pull --ff-only), then restart this script, so the rest runs on the new code:
    post_update() says what changed and gets the plugins the new kit.json names. False if nothing was updated."""
    if not kit_is_clone():
        print(f"{R}This copy of the kit is not a git clone, so it cannot update itself.{N} Clone it again (README.md)."); return False
    if changes is None:
        changes = updates_waiting(timeout=30)
        if changes is None: print(f"{R}Could not reach GitHub to check for updates.{N}"); return False
    if not changes:
        print("The kit is up to date."); return False
    print(f"{B}A kit update is available{N} ({len(changes)} change{'s' if len(changes) > 1 else ''}):")
    for s in changes[:12]: print(f"   - {s}")
    if len(changes) > 12: print(f"   ... and {len(changes) - 12} more")
    if ask_first and not yes("Update now?", default=True): return False
    head = _git("rev-parse", "--short", "HEAD").stdout.strip()
    setup = (load_kit().get("setup") or "")
    r = _git("pull", "--ff-only", "--quiet", timeout=180)
    if r.returncode:
        print(f"{R}The update did not apply:{N}")
        for line in (r.stderr or r.stdout).strip().splitlines()[-6:]: print(f"   {line}")
        print(f"   Usually that means files in the kit folder were changed on this machine. See which:  git -C {KIT} status\n"
              f"   To set those changes aside and update:  git -C {KIT} stash && llm-launch --update")
        return False
    args = sys.argv[1:]                            # with --update: post_update() runs, then it stops there
    os.environ["LLM_LAUNCH_UPDATED_FROM"] = json.dumps([head, setup])
    sys.stdout.flush()
    os.execv(sys.executable, [sys.executable, os.path.join(KIT, "llm-launch.py")] + args)


def post_update():
    """Right after update() restarted this script: what changed, the new plugins, and whatever else the new kit needs."""
    try: head, setup = json.loads(os.environ.pop("LLM_LAUNCH_UPDATED_FROM"))
    except (KeyError, ValueError): return False
    kit = load_kit()
    print(f"   updated: {head} -> {_git('rev-parse', '--short', 'HEAD').stdout.strip()}")
    if kit.get("setup") != setup: print(f"   opencode setup: {setup} -> {B}{kit.get('setup')}{N}")
    for p, path in fetch_plugins(kit):
        if not path: print(f"{R}   missing: {p['name']} (the launcher tries again at each start){N}")
    check_setup(kit)                                # every pinned part (setup.sh --no-launch --yes), PolyStrata included
    update_polystrata()                              # (a fallback: nothing when setup.sh brought it up to date)
    update_dashboard()
    ensure_local_bin_on_path()
    print()
    whatsnew_once()
    return True


def update_dashboard():
    """After an update: when this kit pins a newer dashboard bundle than the one installed, install it (install-lmdash.sh:
    downloaded from the kit's GitHub release and checked by its sha256; your dashboard settings are kept). Asked first
    from a terminal; the dashboard's own update runs it, then asks to restart. False when nothing was installed."""
    d = dashboard_dir()
    want = dashboard_bundle_wanted()
    if not d or not want or dashboard_bundle_installed(d) == want: return False
    print(f"{B}Dashboard:{N} this kit has a newer version ({want}).")
    if not NONINTERACTIVE[0] and not yes("Install it now?", default=True):
        print(f"   Later:  bash {LMDASH_SCRIPT}"); return False
    ok = subprocess.call(["bash", LMDASH_SCRIPT, "--update"]) == 0
    print("   " + ("installed: restart the dashboard to use it" if ok else f"{R}it did not install{N} (see above)"))
    return ok


# EVERY PINNED PART (Kyle 12-08: "I hope the polystrata version download update isn't only for polystrata, and that we
# won't encounter this bug again on other models"): each thing the kit installs at a pinned version has a state -- ok,
# old (installed, another version) or missing -- and after a kit update (and at a launcher start) anything old is brought
# up to date by setup.sh --no-launch --yes, the one script that installs each at its pin (it skips what is current and
# asks nothing; the optional EXL3 engine is only updated where it is installed). The task driver and the other plugins
# are fetched by their sha256 at each start and update (fetch_plugins); the dashboard bundle by update_dashboard.
def prism_pin():
    """The llama.cpp build setup.sh installs (its PRISM= line's build number), or None."""
    try: m = re.search(r"^PRISM=prism-b(\d+)-", open(os.path.join(KIT, "setup.sh")).read(), re.M)
    except OSError: return None
    return m.group(1) if m else None


def installer_stamp(script):
    """What an up-to-date install's INSTALLED says, from the installer itself (bash <script> --stamp), or None."""
    try: r = subprocess.run(["bash", os.path.join(KIT, script), "--stamp"], capture_output=True, text=True, timeout=30)
    except Exception: return None
    return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else None


def component_states(kit=None):
    """{part: "ok" | "old" | "missing"} for everything the kit pins on this machine."""
    kit = kit or load_kit()
    out = {}
    try: done = int(open(SETUP_VERSION_FILE).read().strip())
    except (OSError, ValueError): done = 1                # setup.sh from before it recorded this: version 1
    out["setup"] = "old" if kit.get("setup_version", 1) > done else "ok"
    have_oc = opencode_version()
    out["opencode"] = "ok" if not kit.get("opencode") or have_oc == kit["opencode"] else "old" if have_oc else "missing"
    srv, pin = os.path.join(HOME, "llama-prism", "llama-server"), prism_pin()
    if not os.access(srv, os.X_OK): out["llama.cpp"] = "missing"
    else:
        try: v = subprocess.run([srv, "--version"], capture_output=True, text=True, timeout=20)
        except Exception: v = None
        out["llama.cpp"] = "ok" if not pin or (v is not None and f"build {pin}" in (v.stdout + v.stderr)) else "old"
    out["polystrata"] = poly_state()
    stamp_f = os.path.join(EXL3_HOME, "INSTALLED")
    if not os.path.isfile(stamp_f): out["exl3"] = "missing"                       # optional: never installed unasked
    else:
        want = installer_stamp("install-exl3.sh")
        out["exl3"] = "ok" if not want or open(stamp_f).read().strip() == want else "old"
    try: out["qwen4-table"] = qwen4_table_state()                                  # 12-09: asked (kit_parts), never auto
    except Exception: pass
    return out


# THE PARTS THE DASHBOARD OFFERS TO UPDATE (Kyle 12-08: "it should just ask if [the user] wants the download and then do it ...
# mostly important going forward for other new engine updates"): each part that is old -- or missing where the kit
# installs it by default, or where a model here needs it -- with its label, its download size and the one command that
# brings it up to date (run by llm-launch --update-part ID: the dashboard's "Update <part>?" button, as a job). A new
# engine needs one entry here (and a state in component_states): the dashboard draws whatever this lists.
PARTS = {
    "polystrata": {"label": "PolyStrata", "what": "runs Qwen 4, Inkling 2 Mini and the other big models", "run": ["install-polystrata.sh", "--yes"],
                   "size": {"old": "about 0.1 GB", "missing": "about 0.6 GB"}},
    "llama.cpp": {"label": "llama.cpp", "what": "runs the Bonsai models", "run": ["setup.sh", "--no-launch", "--yes"],
                  "size": {"old": "about 0.2 GB", "missing": "about 0.2 GB"}},
    "opencode": {"label": "opencode", "what": "the coding agent", "run": ["setup.sh", "--no-launch", "--yes"],
                 "size": {"old": "about 0.1 GB", "missing": "about 0.1 GB"}},
    "setup": {"label": "the kit's setup steps", "what": "new steps of the one-time setup", "run": ["setup.sh", "--no-launch", "--yes"],
              "size": {"old": "a small download"}},
    "exl3": {"label": "the EXL3 engine", "what": "runs the EXL3 models", "run": ["install-exl3.sh"], "size": {"old": "up to 5 GB", "missing": "about 5 GB"}},
    # Kyle 12-09: the Q8_0 n-gram table for Qwen 4 (read from the SSD as it runs): asked, never fetched unasked (21.8 GB)
    "qwen4-table": {"label": "Qwen 4's n-gram table (Q8_0)", "what": "makes Qwen 4 more accurate; it is read from the SSD, it takes no RAM",
                    "run": ["llm-launch.py", "--qwen4-table"], "size": {"old": "21.8 GB"}},
}


def qwen4_tables(st=None):
    """[(model, its part-2 path, that file's bytes or None)] for the Qwen 4 sizes downloaded here."""
    out = []
    for m in scan_models(st if st is not None else load_state()):
        if (POLY.get(m["name"]) or {}).get("family") != QWEN4_FAMILY: continue
        two = m["path"].replace("-00001-of-00002.gguf", "-00002-of-00002.gguf")
        try: n = os.path.getsize(two)
        except OSError: n = None
        out.append((m, two, n))
    return out


def qwen4_table_state(st=None):
    """ok: every Qwen 4 size here has the Q8_0 table; old: one still has another; missing: no Qwen 4 here."""
    t = qwen4_tables(st)
    if not t: return "missing"
    return "ok" if all(n == QWEN4_TABLE[0] for _, _, n in t) else "old"


def upgrade_qwen4_table(st=None):
    """llm-launch --qwen4-table: the Q8_0 table in place of each Qwen 4 size's older one (downloaded once, 8 streams, checked
    by its sha256; a second size links it); then Qwen 4's measurements here are dropped, so tuning measures it again."""
    st = st if st is not None else load_state()
    done = False
    for m, two, n in qwen4_tables(st):
        if n == QWEN4_TABLE[0]: continue
        d = next((x for x in DOWNLOADS if x["files"][0][0] == m["name"]), None)
        if not d: continue
        name, size, sha = d["files"][1]
        free = disk_free(os.path.dirname(two))
        if not shared_file(d, name, size, sha) and free is not None and free < size + DISK_MARGIN:
            print(f"{R}Not enough free disk for Qwen 4's Q8_0 table{N}: {gb(size)} needed beside {gb(DISK_MARGIN)} to keep free, {gb(free)} free.")
            return 1
        print(f"Qwen 4 {POLY[m['name']]['size']}: its n-gram table, Q8_0 ({gb(size)}) ...", flush=True)
        if not fetch_file(d, name, size, sha, os.path.dirname(two)): return 1
        done = True
    if done: forget_qwen4_measurements()
    print("Qwen 4's n-gram table: Q8_0" if qwen4_table_state(st) == "ok" else "Qwen 4's n-gram table: not changed", flush=True)
    return 0 if qwen4_table_state(st) in ("ok", "missing") else 1


def forget_qwen4_measurements():
    """Qwen 4's records in tuned.json and config-checks.json and its size pick: measured with the older table."""
    for fn in ("tuned.json", "config-checks.json"):
        p = os.path.join(STATE_DIR, fn)
        try:
            with open(p) as f: doc = json.load(f)
        except (OSError, ValueError): continue
        keep = {k: v for k, v in doc.items() if not k.startswith("Qwen4-35B-A3B-")}
        if len(keep) != len(doc):
            with open(p + ".tmp", "w") as f: json.dump(keep, f, indent=1)
            os.replace(p + ".tmp", p)
    try: os.remove(QWEN4_PICK_FILE)
    except OSError: pass


def kit_parts(states=None, st=None):
    """[{id, label, what, state, size}]: the parts the dashboard offers to bring up to date, now."""
    states = states if states is not None else component_states()
    need_poly = need_exl3 = False
    try:
        ms = scan_models(st if st is not None else load_state())
        need_poly = any(m["name"] in POLY and not is_obsolete(m["name"]) for m in ms)
        need_exl3 = any(m.get("engine") == "exl3" for m in ms)
    except Exception: pass
    out = []
    for pid, p in PARTS.items():
        s = states.get(pid)
        if s == "old" or (s == "missing" and (pid in ("llama.cpp", "opencode") or (pid == "polystrata" and need_poly) or (pid == "exl3" and need_exl3))):
            out.append({"id": pid, "label": p["label"], "what": p["what"], "state": s, "size": p["size"].get(s) or p["size"].get("old")})
    return out


def update_part(pid):
    """llm-launch --update-part ID: the part's own command (its output as it goes), then its state again. 0: up to date."""
    p = PARTS.get(pid)
    if not p: print(f"no such part: {pid} (one of {', '.join(PARTS)})"); return 2
    print(f"Updating {p['label']} ...", flush=True)
    prog = os.path.join(KIT, p["run"][0])
    rc = subprocess.call([sys.executable if prog.endswith(".py") else "bash", prog, *p["run"][1:]], stdin=subprocess.DEVNULL)
    state = component_states().get(pid)
    print(f"{p['label']}: " + ("up to date" if state == "ok" else f"not up to date yet ({state}; exit {rc})"), flush=True)
    return 0 if state == "ok" else 1


def check_setup(kit=None, states=None):
    """After a kit update (and at a start): bring every pinned part that is old -- or the one-time setup's new steps --
    up to date with setup.sh --no-launch --yes (asked first in a terminal, yes by default; the dashboard's update runs it
    without asking). Missing parts are installed only where setup.sh installs them by default (not the optional EXL3)."""
    kit = kit or load_kit()
    states = states if states is not None else component_states(kit)
    words = {"setup": "the kit's one-time setup has new steps", "opencode": f"opencode {kit.get('opencode')} (the tested version)",
             "llama.cpp": "llama.cpp (PrismML build)", "polystrata": "PolyStrata", "exl3": "the EXL3 engine"}
    todo = [k for k, v in states.items() if k in words and (v == "old" or (v == "missing" and k in ("opencode", "llama.cpp")))]
    if not todo: return True
    print(f"{B}Kit parts to bring up to date:{N} " + "; ".join(words[k] + ("" if k == "setup" else f" ({states[k]})") for k in todo) + ".")
    if not NONINTERACTIVE[0] and not yes("Update them now (setup.sh skips what is already current)?", default=True):
        print(f"   Later:  bash {os.path.join(KIT, 'setup.sh')}"); return False
    ok = subprocess.call(["bash", os.path.join(KIT, "setup.sh"), "--no-launch", "--yes"]) == 0
    print("   " + ("up to date" if ok else f"{R}setup.sh did not finish{N} (see above; or run: bash {os.path.join(KIT, 'setup.sh')})"))
    return ok


# ------------------------------------------------------------------ the graphics mode, and what else uses the GPU
def graphics_mode():
    """Pop!_OS's graphics mode (system76-power): compute / hybrid / nvidia / integrated; None elsewhere."""
    if not shutil.which("system76-power"): return None
    try: return subprocess.run(["system76-power", "graphics"], capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception: return None


def gpu_users():
    """[(pid, name, MiB)]: the programs computing on the NVIDIA GPU now (nvidia-smi's compute apps)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=15).stdout
    except Exception:
        return []
    rows = []
    for line in out.strip().splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) == 3 and f[0].isdigit(): rows.append((int(f[0]), os.path.basename(f[1]), int(f[2]) if f[2].isdigit() else 0))
    return rows


def gpu_busy_advice(indent="   "):
    """Lines that say what else holds GPU memory and what to do about it (for the graphics mode this machine is in)."""
    lines = []
    users = gpu_users()
    if users:
        lines.append(indent + "Using the GPU now: " + ", ".join(f"{n} (pid {p}, {m:,} MiB)" for p, n, m in users)
                     + ". Close those, or stop them (kill <pid>).")
    mode = graphics_mode()
    if mode == "nvidia":
        lines.append(indent + "The desktop runs on the NVIDIA card (graphics mode: nvidia), which takes some of its memory. Switch")
        lines.append(indent + "to Compute: choose Graphics: Compute in the top-bar menu (or: system76-power graphics compute), then reboot.")
    elif not users:
        lines.append(indent + "Run  nvidia-smi  to see what is using it.")
    return lines


# ------------------------------------------------------------------ downloads
MODELS_DIR = os.path.join(HOME, "models")


def dl_dest(d):
    return os.path.join(MODELS_DIR, d["repo"].replace("/", "__"))


def have_file(name, size, st=None):
    """The path of a model file with this name and size anywhere the launcher looks (None if there is none)."""
    for m in scan_models(st if st is not None else load_state()) + [{"path": p} for p in glob.glob(os.path.join(MODELS_DIR, "*", name))]:
        p = m["path"]
        if os.path.basename(p) == name and os.path.isfile(p) and os.path.getsize(p) == size: return p
    return None


def target_dir(d, st=None):
    """Where a menu entry's files go: next to its model file when that is already somewhere writable (an image file
    must sit next to its model), else ~/models/<repo>/. A model that is a folder (EXL3): ~/models/<subdir>/."""
    if d.get("kind") == "dir": return os.path.join(MODELS_DIR, d["subdir"])
    p = have_file(d["files"][0][0], d["files"][0][1], st)
    if p and not os.path.realpath(p).startswith(os.path.realpath(hf_cache())) and os.access(os.path.dirname(p), os.W_OK):
        return os.path.dirname(p)
    return dl_dest(d)


def missing_files(d, st=None):
    """The files of a menu entry not there yet: the model anywhere the launcher looks, the others next to it (a model
    that is a folder: every file in its folder)."""
    if d.get("kind") == "dir":
        t = target_dir(d, st)
        return [f for f in d["files"] if not (os.path.isfile(os.path.join(t, f[0])) and os.path.getsize(os.path.join(t, f[0])) == f[1])]
    first, rest = d["files"][0], d["files"][1:]
    p = have_file(first[0], first[1], st)
    out = [] if p else [first]
    where = [os.path.dirname(p)] if p else []
    where.append(target_dir(d, st))
    for f in rest:
        # a Qwen 4 already here with the old IQ4_NL table is complete and launchable: the Q8_0 table is an asked upgrade (the
        # "qwen4-table" part, llm-launch --qwen4-table), not a missing file
        sizes = {f[1], QWEN4_TABLE_IQ4NL[0]} if f[1] == QWEN4_TABLE[0] else {f[1]}
        if not any(os.path.isfile(os.path.join(w, f[0])) and os.path.getsize(os.path.join(w, f[0])) in sizes for w in where): out.append(f)
    return out


def disk_free(path=MODELS_DIR):
    p = path
    while not os.path.isdir(p): p = os.path.dirname(p)
    return shutil.disk_usage(p).free


def sha256_file(path, label=None):
    import hashlib
    h, done, total, last = hashlib.sha256(), 0, os.path.getsize(path), 0
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 22)
            if not b: break
            h.update(b); done += len(b)
            if label and time.time() - last > 2:
                last = time.time(); print(f"\r   checking {label}: {done * 100 // max(1, total)}%", end="", flush=True)
    if label: print("\r" + " " * 60 + "\r", end="")
    return h.hexdigest()


def hf_token_file():
    """Where `hf auth login` keeps its token (and `llm-launch --hf-login` too): $HF_TOKEN_PATH, else $HF_HOME/token,
    else ~/.cache/huggingface/token."""
    return os.environ.get("HF_TOKEN_PATH") or os.path.join(os.environ.get("HF_HOME") or os.path.join(HOME, ".cache", "huggingface"), "token")


def hf_token():
    """The Hugging Face token downloads use, or None (they then go without one): $HF_TOKEN, else the login file."""
    t = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if t: return t
    try:
        with open(hf_token_file()) as fh: return fh.read().strip() or None
    except OSError: return None


def hf_request(url, headers=None):
    """A download request; with a token, it goes to huggingface.co only (unredirected: never on to the file servers
    huggingface.co redirects to, which refuse a second sign-in)."""
    req = urllib.request.Request(url, headers=headers or {})
    t = hf_token()
    if t and url.startswith(HF + "/"): req.add_unredirected_header("Authorization", f"Bearer {t}")
    return req


def hf_whoami(token):
    """(account name, None) when Hugging Face accepts the token, else (None, why)."""
    req = urllib.request.Request(f"{HF}/api/whoami-v2", headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r: return (json.loads(r.read()).get("name") or "?"), None
    except urllib.error.HTTPError as e:
        return None, ("Hugging Face did not accept this token" if e.code in (401, 403) else f"Hugging Face answered {e.code}")
    except Exception as e:
        return None, f"could not reach Hugging Face ({e})"


HF_ACCOUNT = os.path.join(STATE_DIR, "hf-account.json")   # the signed-in account's name (never the token): {name, for}


def hf_fingerprint(token):
    import hashlib
    return hashlib.sha256(token.encode()).hexdigest()[:16]


def hf_save_token(tok, name):
    """Keep a checked token (mode 600) where the hf tool keeps its own, and the account's name beside the launcher's state."""
    path = hf_token_file()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh: fh.write(tok + "\n")
    os.chmod(path, 0o600)
    os.makedirs(STATE_DIR, exist_ok=True)
    with open(HF_ACCOUNT, "w") as fh: json.dump({"name": name, "for": hf_fingerprint(tok)}, fh)


def hf_status():
    """llm-launch --hf-status (the dashboard's sign-in box, Kyle 12-08): one JSON line -- signed in or not, as whom, and
    where the token comes from (the saved file, or HF_TOKEN). The token itself is never printed. The name is the one
    saved at sign-in; a token saved by another tool is checked with huggingface.co once and its name kept."""
    tok = hf_token()
    if not tok: return {"signed_in": False, "user": None, "source": None, "error": None}
    env = bool((os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip())
    out = {"signed_in": True, "user": None, "source": "env" if env else "file", "error": None}
    try:
        with open(HF_ACCOUNT) as fh: acc = json.load(fh)
        if acc.get("for") == hf_fingerprint(tok): out["user"] = acc.get("name"); return out
    except (OSError, ValueError, AttributeError): pass
    name, why = hf_whoami(tok)
    if name:
        out["user"] = name
        try:
            os.makedirs(STATE_DIR, exist_ok=True)
            with open(HF_ACCOUNT, "w") as fh: json.dump({"name": name, "for": hf_fingerprint(tok)}, fh)
        except OSError: pass
    else: out.update(signed_in=False, error=why)
    return out


def hf_login_stdin():
    """llm-launch --hf-login --token-stdin (the dashboard's Sign in): the token on stdin (never on a command line), checked
    with huggingface.co, then kept as --hf-login keeps it. {ok, user} or {error}: never the token."""
    tok = (sys.stdin.readline() or "").strip()
    if not re.fullmatch(r"hf_[A-Za-z0-9]{20,200}", tok): return {"error": "that is not a Hugging Face token (it starts with hf_)"}
    name, why = hf_whoami(tok)
    if not name: return {"error": f"{why}: not saved"}
    hf_save_token(tok, name)
    return {"ok": True, "user": name}


def hf_login():
    """llm-launch --hf-login: paste a Hugging Face token (hidden); it is checked with Hugging Face, then kept (mode 600)
    where the hf tool keeps its own, so every download -- the launcher's and hf's -- uses it."""
    import getpass
    print(f"{B}Sign in to Hugging Face{N} (downloads then go with your account: no anonymous rate limits, and models that need"
          f" an account open; it does not make a file come faster -- big files already come in {PARALLEL_STREAMS} streams at once).")
    print("   1. Open https://huggingface.co/settings/tokens and sign in (a free account is fine).")
    print("   2. Create token -> type \"Read\" -> any name -> Create token, then copy it (it starts with hf_).")
    tok = getpass.getpass("   3. Paste it here and press Enter (it stays hidden): ").strip()
    if not tok: print("   nothing pasted: not signed in."); return 1
    name, why = hf_whoami(tok)
    if not name: print(f"{R}   {why}: not saved. Check you copied the whole token and try again.{N}"); return 1
    hf_save_token(tok, name)
    print(f"{B}   signed in as {name}{N}: downloads use it from now on (to sign out: llm-launch --hf-logout).")
    return 0


def hf_logout():
    """llm-launch --hf-logout: forget the saved token (a token set in HF_TOKEN stays: unset it yourself)."""
    try: os.remove(HF_ACCOUNT)
    except OSError: pass
    try: os.remove(hf_token_file()); print("   signed out of Hugging Face: the saved token is gone.")
    except FileNotFoundError: print("   not signed in (no saved token).")
    return 0


def shared_file(d, name, size, sha, st=None):
    """Another menu entry's file with the same bytes (the same sha256 and size) already on this machine, or None: the
    Qwen 4 sizes share their n-gram table (QWEN4_TABLE) under each size's own name."""
    for x in DOWNLOADS:
        if x is d or x.get("kind") == "dir": continue
        for f in x["files"]:
            if f[2] != sha or f[1] != size or f[0] == name: continue
            first = have_file(x["files"][0][0], x["files"][0][1], st)
            for w in ([os.path.dirname(first)] if first else []) + [dl_dest(x)]:
                p = os.path.join(w, f[0])
                if os.path.isfile(p) and os.path.getsize(p) == size: return p
    return None


# PARALLEL DOWNLOADS (Kyle 12-08: signed in, "but didn't notice faster downloads"; a token avoids rate limits and opens
# gated repositories, it does not make a file come faster). Without the hf tool a file came as ONE stream; now a file
# larger than PARALLEL_MIN comes as PARALLEL_STREAMS ranged requests at once into its .part (sized up front), each part's
# progress kept in <file>.part.json so a stopped download goes on where each part was; the sha256 check is unchanged.
# The redirect is followed once (the token only ever goes to huggingface.co), and again when the file server's address
# expires. A server that ignores Range: one stream, as before.
PARALLEL_STREAMS = 8
PARALLEL_MIN = 64 * 2**20


def resolve_download(url):
    """The address huggingface.co redirects a file to (a file server's signed address), or url itself."""
    req = hf_request(url, {"Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=60) as r: return r.geturl(), r.status == 206


def fetch_parallel(url, tmp, size, streams=PARALLEL_STREAMS):
    """Download url into tmp (size bytes) as `streams` ranged requests; resumes from tmp + tmp.json. True when complete;
    None when the server does not take ranges (the caller then uses one stream)."""
    import threading
    final, ranged = resolve_download(url)
    if not ranged: return None
    state_f = tmp + ".json"
    step = -(-size // streams)
    parts = [[i * step, min(size, (i + 1) * step) - 1] for i in range(streams)]
    try:
        with open(state_f) as f: st = json.load(f)
        done = [int(x) for x in st["done"]] if st.get("size") == size and len(st.get("done", [])) == streams else None
    except (OSError, ValueError, KeyError, TypeError): done = None
    if done is None or not os.path.exists(tmp) or os.path.getsize(tmp) != size:
        done = [0] * streams
        with open(tmp, "wb") as fh: fh.truncate(size)
    lock, where, errors = threading.Lock(), [final], []
    def save():
        with open(state_f + ".tmp", "w") as f: json.dump({"size": size, "done": done}, f)
        os.replace(state_f + ".tmp", state_f)
    def part(i):
        a, b = parts[i]
        for attempt in range(6):
            pos = a + done[i]
            if pos > b: return
            try:
                req = urllib.request.Request(where[0], headers={"Range": f"bytes={pos}-{b}"})
                with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "r+b") as fh:
                    if r.status != 206: raise OSError(f"no range answer ({r.status})")
                    fh.seek(pos)
                    while True:
                        x = r.read(1 << 20)
                        if not x: break
                        fh.write(x)
                        with lock: done[i] += len(x)
                if a + done[i] > b: return
            except Exception as e:                       # an expired address, a dropped connection: again from where it was
                if attempt == 5:
                    with lock: errors.append(str(e)); return
                time.sleep(2 * (attempt + 1))
                try:
                    with lock: where[0] = resolve_download(url)[0]
                except Exception: pass
    ts = [threading.Thread(target=part, args=(i,), daemon=True) for i in range(streams)]
    for t in ts: t.start()
    last = 0
    try:
        while any(t.is_alive() for t in ts):
            time.sleep(0.5)
            with lock:
                got = sum(done); save()
            if time.time() - last > 2:
                last = time.time(); print(f"\r   {gb(got)} / {gb(size)} ({streams} streams)", end="", flush=True)
    finally:
        with lock: save()
    print()
    if errors or sum(done) < size:
        raise OSError(f"the download stopped part way ({errors[0] if errors else 'incomplete'}): choosing it again goes on from there")
    try: os.remove(state_f)
    except OSError: pass
    return True


def fetch_file(d, name, size, sha, dest):
    """Download one file of a pinned revision into dest; it is kept only if its sha256 matches. True when it is there.
    A file another menu entry already brought (shared_file) is linked (copied where a link cannot be made) and checked
    the same way, not downloaded again."""
    out = os.path.join(dest, name)
    os.makedirs(os.path.dirname(out), exist_ok=True)          # a file in a subfolder of the repo (MTP/...)
    rev, remote = (d.get("remote") or {}).get(name) or (d["rev"], name)    # a file from another revision of the repository
    url = f"{HF}/{d['repo']}/resolve/{rev}/{remote}"
    hf = shutil.which("hf") if d.get("kind") != "dir" and (rev, remote) == (d["rev"], name) and not os.environ.get("LLM_LAUNCH_NO_HF") else None
    src = shared_file(d, name, size, sha)
    try:
        if src:
            tmp = out + ".part"
            if os.path.lexists(tmp): os.remove(tmp)
            print(f"   {name}: the same file as {src.replace(HOME, '~', 1)}, already here: linked, not downloaded again")
            try: os.link(src, tmp)
            except OSError: shutil.copyfile(src, tmp)                      # another disk: a copy
        elif hf:
            rc = subprocess.call([hf, "download", d["repo"], name, "--revision", d["rev"], "--local-dir", dest])
            if rc != 0 or not os.path.isfile(out): print(f"{R}   download failed{N}"); return False
            tmp = out
        elif size >= PARALLEL_MIN and fetch_parallel(url, out + ".part", size):
            tmp = out + ".part"
        else:
            tmp = out + ".part"                       # resumes a .part left by an earlier try
            if os.path.exists(tmp + ".json"):         # a parallel try's .part is not a prefix: start this one over
                os.remove(tmp + ".json"); os.remove(tmp) if os.path.exists(tmp) else None
            got = os.path.getsize(tmp) if os.path.exists(tmp) else 0
            if got > size: os.remove(tmp); got = 0
            if got < size:
                req = hf_request(url, {"Range": f"bytes={got}-"} if got else {})
                with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "ab" if got and r.status == 206 else "wb") as fh:
                    if r.status != 206: got = 0
                    last = 0
                    while True:
                        b = r.read(1 << 22)
                        if not b: break
                        fh.write(b); got += len(b)
                        if size > 10**8 and time.time() - last > 2:
                            last = time.time(); print(f"\r   {gb(got)} / {gb(size)}", end="", flush=True)
                if size > 10**8: print()
        if os.path.getsize(tmp) != size or sha256_file(tmp, name if size > 10**8 else None) != sha:
            os.remove(tmp)
            print(f"{R}   {name} does not match its published checksum: deleted (choose d to try again){N}")
            return False
        if tmp != out: os.replace(tmp, out)
        if size > 10**8 or d.get("kind") != "dir": print(f"   done, checksum ok: {out.replace(HOME, '~', 1)}")
        return True
    except KeyboardInterrupt:
        print(f"\n   stopped; choosing it again resumes the download"); return False
    except Exception as e:
        print(f"\n{R}   download failed: {e}{N} (choosing it again resumes it)")
        return False


def get_download(d, st=None, ask_first=True):
    """Every missing file of one menu entry, each asked first with its size and the free disk space."""
    miss = missing_files(d, st)
    if not miss: print(f"   have it: {d['label']}"); return True
    dest = target_dir(d, st)
    if d.get("needs") == "exl3" and not exl3_installed():
        print(f"   {D}(this model needs the EXL3 engine, which is experimental: bash {os.path.join(KIT, 'install-exl3.sh')}){N}")
    if d.get("needs") == "polystrata" and not poly_installed():
        print(f"   {D}(this model runs on PolyStrata: {poly_missing_words(dashboard=False)}){N}")
    if d.get("kind") == "dir":         # many files: one question for the whole folder
        total = sum(f[1] for f in miss); free = disk_free(dest)
        if free - total < DISK_MARGIN:
            print(f"{R}   Not enough disk space for {d['label']} ({gb(total)}):{N} {gb(free)} free, and {gb(DISK_MARGIN)} should stay free.")
            return False
        if ask_first and not yes(f"   Download it ({len(miss)} files, {gb(total)}; {gb(free)} free, {gb(free - total)} after)?", default=True): return False
        os.makedirs(dest, exist_ok=True)
        print(f"   downloading into {dest.replace(HOME, '~', 1)} from {d['repo']} (revision {d['rev'][:8]}) ...")
        return all([fetch_file(d, name, size, sha, dest) for name, size, sha in miss])
    ok = True
    for name, size, sha in miss:
        if shared_file(d, name, size, sha, st):            # already here under another size's name: linked, nothing to download
            os.makedirs(dest, exist_ok=True); ok = fetch_file(d, name, size, sha, dest) and ok; continue
        free = disk_free(dest)
        part = os.path.join(dest, name + ".part")
        left = size - (os.path.getsize(part) if os.path.exists(part) else 0)
        if free - left < DISK_MARGIN:
            print(f"{R}   Not enough disk space for {name} ({gb(size)}):{N} {gb(free)} free in {MODELS_DIR.replace(HOME, '~', 1)}, "
                  f"and {gb(DISK_MARGIN)} should stay free. Delete models you no longer use, then choose d again.")
            return False
        if ask_first and not yes(f"   Download {name} ({gb(size)}; {gb(free)} free, {gb(free - left)} after)?", default=True):
            if name == d["files"][0][0]: return False     # the model declined: its companion files are of no use alone
            ok = False; continue
        os.makedirs(dest, exist_ok=True)
        print(f"   downloading {name} from {d['repo']} (revision {d['rev'][:8]}) ...")
        ok = fetch_file(d, name, size, sha, dest) and ok
    return ok


def menu_budget(st):
    """The RAM budget for the menus' advice (not asked there): the one chosen, else the suggestion for this machine."""
    return ram_budget(st) or suggested_budget_mib()


def download_advice(d, st):
    """For a PolyStrata download: its poly_advice among the menu's sizes of that model, or 'recommended: ...' for the
    size to get."""
    name = d["files"][0][0]
    if name not in POLY: return ""
    if POLY[name].get("advice"): return poly_note(name)
    if POLY[name].get("experimental"): return "experimental: not tested in our coding runs yet"
    budget = menu_budget(st)
    a = poly_advice(name, budget, [x["files"][0][0] for x in DOWNLOADS])
    return a or (f"recommended: the highest quality whose experts fit {gib(budget)} of RAM" if budget else "")


def download(st):
    """The download menu: every model this kit tested, pinned to a repository revision and checked by sha256."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    print(f"\n{B}Download a model{N} (into ~/models/<repo>/; {gb(disk_free())} free there):")
    if not hf_token(): print(f"   {D}not signed in to Hugging Face: downloads go anonymously (to sign in: llm-launch --hf-login){N}")
    for i, d in enumerate(DOWNLOADS, 1):
        miss = missing_files(d, st)
        size = sum(f[1] for f in miss) if miss else sum(f[1] for f in d["files"])
        adv = download_advice(d, st)
        print(f"  {i}) {d['label']}   {D}{gb(size)}{'  (have it)' if not miss else ''}{N}" + (f"  {D}({adv}){N}" if adv else ""))
    v = ask("Number (Enter to go back)")
    if not v.isdigit() or not 1 <= int(v) <= len(DOWNLOADS): return
    get_download(DOWNLOADS[int(v) - 1], st)


def offer_new_downloads(st):
    """Once per model: the models a kit update added to the download menu, each asked separately (with its size and the
    free disk space). A no is remembered; they stay in the menu (d)."""
    if (st.get("startup_check") or {}).get("never"): return      # "never ask" covers these offers too
    offered = st.setdefault("offered_downloads", [])
    key = lambda d: d.get("subdir") or d["files"][0][0]
    # the suggested models are the startup check's (queued, or "not now" there): not asked again one by one here
    handled = {e["key"] for e in load_queue().get("downloads") or []} | set((st.get("startup_check") or {}).get("downloads_declined") or [])
    offered.extend(k for k in handled if k not in offered)
    new = [d for d in DOWNLOADS if d.get("new") and key(d) not in offered and not (d.get("needs") == "exl3" and not exl3_installed())
           and not (d.get("needs") == "polystrata" and not poly_installed())]
    # a model offered in several sizes: only the recommended size is offered (the others stay in the menu, d)
    skip = [d for d in new if d["files"][0][0] in POLY and not download_advice(d, st).startswith("recommended")]
    for d in skip: offered.append(key(d))
    new = [d for d in new if d not in skip]
    if not new: return
    todo = [d for d in new if missing_files(d, st)]
    for d in new: offered.append(key(d))
    save_state(st)
    if not todo: return
    print(f"\n{B}New in this kit: {len(todo)} model{'s' if len(todo) > 1 else ''} to try{N} (being tested for this laptop; README.md, the model list):")
    for d in todo: print(f"   - {d['label']}  {D}{gb(sum(f[1] for f in missing_files(d, st)))}{N}")
    print(f"   {gb(disk_free())} free in ~/models. Each is asked separately; a no keeps it in the model menu (d) for later.")
    for d in todo:
        print(f"\n   {B}{d['label']}{N}")
        get_download(d, st)


# ------------------------------------------------------------------ the startup check (Kyle 11-28)
# "a startup check that sees if any of the suggested models are not downloaded and offers to queue downloads for all of
# them. if yes, it should ask if tuning runs should automatically start when they download. and then it should see if
# any existing model / recommended configs lack tuning run data and offer to tune those." The downloads run in a
# background worker (llm-launch --queue-worker), one at a time, through get_download (hash-checked); llm-launch
# --downloads shows them. A tune runs only while no launcher session is open (SESSIONS) and the GPU is free.
SUGGESTED = [("Ternary-Bonsai-2.5-27B-PTQ1_0.gguf", ("Ternary-Bonsai-2.5-27B-PTQ1_0",))]   # the dense pick: (download, files that count)
QUEUE = os.path.join(STATE_DIR, "queue.json")
SESSIONS = os.path.join(STATE_DIR, "sessions")
TUNE_PID = os.path.join(STATE_DIR, "tune.pid")          # the worker's running llm-tune (its own process group)
TUNE_MIN = {"polystrata": poly_tune_minutes(POLY_DEFAULT), "llama": 10}   # rough minutes for one fit (PolyStrata: 131,072 at the lab's speed)
ANSWERS = "[y = yes, n = not now, never = never ask]"


class DiskFull(Exception):
    """Not enough free disk for the next download: the queue stops there."""


def suggested_missing(st, models=None):
    """The suggested models not on this machine: the dense pick (Bonsai 2.5 27B) and, when PolyStrata is installed, the
    recommended size of each of its models (never the experimental ones, the ones being tested, or the 9B models). A
    model counts as there when any file of it is."""
    models = scan_models(st) if models is None else models
    names = [m["name"] for m in models]
    out = []
    for first, have in SUGGESTED:
        if not any(n.startswith(have) for n in names): out += [d for d in DOWNLOADS if d["files"][0][0] == first]
    if poly_installed():
        fams = {POLY[n]["family"] for n in names if n in POLY}
        for d in DOWNLOADS:
            n = d["files"][0][0]
            if n in POLY and not POLY[n].get("experimental") and POLY[n]["family"] not in fams and download_advice(d, st).startswith("recommended"):
                out.append(d)
    return out


def load_queue():
    try:
        with open(QUEUE) as f: return json.load(f)
    except (OSError, ValueError): return {}


def save_queue(q):
    os.makedirs(os.path.dirname(QUEUE), exist_ok=True)
    with open(QUEUE + ".tmp", "w") as f: json.dump(q, f, indent=1)
    os.replace(QUEUE + ".tmp", QUEUE)


def new_queue(ds, auto_tune=False):
    return {"downloads": [{"key": d["files"][0][0], "label": d["label"], "bytes": sum(f[1] for f in d["files"]), "status": "queued"} for d in ds],
            "auto_tune": bool(auto_tune), "tunes": [], "stopped": None, "made": time.strftime("%Y-%m-%d %H:%M")}


def _alive(pid, what=None):
    try:
        os.kill(int(pid), 0)
        if what:
            with open(f"/proc/{int(pid)}/cmdline", "rb") as f: return what.encode() in f.read()
        return True
    except (OSError, ValueError, TypeError): return False


def worker_alive(q=None):
    q = load_queue() if q is None else q
    return bool(q.get("worker_pid")) and _alive(q["worker_pid"], "--queue-worker")


def start_worker():
    """The background worker: llm-launch --queue-worker, in its own session (it outlives this launcher), its output in a log."""
    os.makedirs(LOG_DIR, exist_ok=True)
    log = open(os.path.join(LOG_DIR, "queue-" + time.strftime("%Y%m%d-%H%M%S") + ".log"), "w")
    subprocess.Popen([sys.executable, os.path.abspath(__file__), "--queue-worker"], stdin=subprocess.DEVNULL, stdout=log,
                     stderr=subprocess.STDOUT, start_new_session=True, env=dict(os.environ, LLM_LAUNCH_NO_HF="1"))


def _started(pid):
    """A process's start time (field 22 of /proc/<pid>/stat), or None: with the PID, it names one process for good."""
    try:
        with open(f"/proc/{int(pid)}/stat") as f: return f.read().rsplit(")", 1)[1].split()[19]
    except (OSError, ValueError, IndexError): return None


def session_mark():
    """This launcher is open (a model may be running): no tune starts until it closes."""
    os.makedirs(SESSIONS, exist_ok=True)
    with open(os.path.join(SESSIONS, str(os.getpid())), "w") as f: f.write(str(_started(os.getpid())))


def session_unmark():
    try: os.remove(os.path.join(SESSIONS, str(os.getpid())))
    except OSError: pass


def session_active():
    """True while a launcher session is open (its marker's process is alive); markers left by a crash are removed."""
    try: pids = os.listdir(SESSIONS)
    except OSError: return False
    alive = False
    for p in pids:
        try: mark = open(os.path.join(SESSIONS, p)).read().strip()
        except OSError: mark = None
        if p.isdigit() and _alive(p) and mark and mark == str(_started(p)): alive = True
        else:                                           # gone, or its PID now another process's
            try: os.remove(os.path.join(SESSIONS, p))
            except OSError: pass
    return alive


def tune_locked():
    """True while an llm-tune holds STATE_DIR/tune.lock (one tune at a time: they share the GPU and a port)."""
    import fcntl
    try: f = open(os.path.join(STATE_DIR, "tune.lock"), "a")
    except OSError: return False
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); fcntl.flock(f, fcntl.LOCK_UN); return False
    except OSError: return True
    finally: f.close()


def worker_busy():
    """The worker waits while this is true: a launcher session is open, or an llm-tune is already running."""
    return session_active() or tune_locked()


def _fetch_queued(d):
    """One queued download through the kit's hash-checked path; DiskFull when it does not fit."""
    st = load_state()
    miss = missing_files(d, st)
    need = sum(f[1] for f in miss)
    free = disk_free(target_dir(d, st))
    if miss and free - need < DISK_MARGIN:
        raise DiskFull(f"{gb(need)} needed, {gb(free)} free, and {gb(DISK_MARGIN)} should stay free")
    return get_download(d, st, ask_first=False)


def _tune_names(names):
    """llm-tune --auto for these model files (their default configs, one at a time), in its own process group (its PID in
    TUNE_PID, so a launcher can stop it); its exit code (5: not now; 130 or a signal: stopped for a session)."""
    p = subprocess.Popen([sys.executable, os.path.join(KIT, "llm-tune.py"), "--auto", *names], stdin=subprocess.DEVNULL, start_new_session=True)
    with open(TUNE_PID, "w") as f: f.write(str(p.pid))
    try: return p.wait()
    finally:
        try: os.remove(TUNE_PID)
        except OSError: pass


def stop_running_tune():
    """At start, when the worker's llm-tune is measuring on the GPU: say so, and (by default) stop it, by the process
    group it was started in; the worker runs it again after this launcher closes. True when one was stopped."""
    q = load_queue()
    t = next((t for t in q.get("tunes") or [] if t["status"] == "tuning"), None)
    try: pid = int(open(TUNE_PID).read().strip())
    except (OSError, ValueError): pid = None
    if not (t and pid and worker_alive(q) and _alive(pid)): return False
    print(f"\n{B}llm-tune is measuring {t['model']} on the GPU now{N} (started {t.get('started', '?')}).")
    if not yes("Stop it so you can use the GPU? (it runs again after you quit)", default=True): return False
    try: os.killpg(pid, signal.SIGTERM)                # llm-tune stops its own model server, then exits
    except OSError: return False
    print(f"   {D}stopping it (its model server first) ...{N}")
    t0 = time.time()
    while time.time() - t0 < 60:                       # until it is gone and the GPU's memory is back
        if not _alive(pid) and sum(m for _, _, m in gpu_users()) < 300: break
        time.sleep(2)
    return True


def run_queue(q, fetch=None, tune=None, active=None, sleep=time.sleep):
    """The worker's loop: each queued download in turn (failed ones are reported and skipped; a full disk stops the
    queue with what is left queued), then, with auto-tune, each downloaded model's tune -- only while no launcher
    session is open, waiting for it to close. Saved after every change, for llm-launch --downloads."""
    fetch, tune, active = fetch or _fetch_queued, tune or _tune_names, active or worker_busy
    q["worker_pid"] = os.getpid()
    for t in q.get("tunes") or []:
        if t["status"] == "tuning": t["status"] = "queued"     # a worker that died mid-tune (a reboot): again
    save_queue(q)
    for e in q["downloads"]:
        if e["status"] not in ("queued", "downloading"): continue
        d = next((x for x in DOWNLOADS if x["files"][0][0] == e["key"]), None)
        if d is None: e.update(status="failed", error="no longer in the kit's download menu"); save_queue(q); continue
        e["status"] = "downloading"; e["started"] = time.strftime("%H:%M"); save_queue(q)
        try:
            ok = fetch(d)
            e.update(status="done" if ok else "failed", **({} if ok else {"error": "the download failed or its checksum did not match"}))
        except DiskFull as x:
            e["status"] = "stopped"; q["stopped"] = f"the disk is full: {x}"
            for r in q["downloads"]:
                if r["status"] == "queued": r["status"] = "stopped"
            save_queue(q); break
        except Exception as x:
            e.update(status="failed", error=f"{type(x).__name__}: {x}"[:300])
        if e["status"] == "done" and q.get("auto_tune"): q["tunes"].append({"model": e["key"], "status": "queued"})
        save_queue(q)
    for t in q["tunes"]:
        if t["status"] != "queued": continue
        while True:
            while active(): sleep(30)                   # a model is (or may be) running: wait for the launcher to close
            t["status"] = "tuning"; t["started"] = time.strftime("%H:%M"); save_queue(q)
            rc = tune([t["model"]])
            if rc in (5, 130) or rc < 0:                # the GPU was busy, or it was stopped for a session: again later
                t["status"] = "queued"; save_queue(q); sleep(60); continue
            t["status"] = "done" if rc == 0 else "failed"
            if rc: t["error"] = f"llm-tune exited with {rc}: the lab's numbers stay in use (see {LOG_DIR.replace(HOME, '~', 1)}/tune-*)"
            save_queue(q); break
    q["worker_pid"] = None; q["finished"] = time.strftime("%Y-%m-%d %H:%M"); save_queue(q)
    return q


def queue_lines(q=None):
    """What the download queue is doing, one line per item (llm-launch --downloads, and the launcher's start)."""
    q = load_queue() if q is None else q
    if not q.get("downloads"): return ["   no downloads queued"]
    out = []
    for e in q["downloads"]:
        line = f"   {e['status']:<11} {e['label']}  {D}{gb(e.get('bytes') or 0)}{N}"
        if e["status"] == "downloading":
            d = next((x for x in DOWNLOADS if x["files"][0][0] == e["key"]), None)
            if d:
                done = sum(os.path.getsize(p) for f in d["files"] for p in (os.path.join(target_dir(d), f[0]), os.path.join(target_dir(d), f[0] + ".part"))
                           if os.path.isfile(p))
                line += f"  {done * 100 // max(1, e.get('bytes') or 1)}%"
        if e.get("error"): line += f"  {R}{e['error']}{N}"
        out.append(line)
    for t in q.get("tunes") or []:
        out.append(f"   {('tune ' + t['status']):<11} {t['model']}" + (f"  {R}{t['error']}{N}" if t.get("error") else ""))
    if q.get("stopped"): out.append(f"   {R}Stopped: {q['stopped']}.{N} Free some disk, then choose d in the launcher.")
    return out


def queue_unfinished(q):
    return any(e["status"] in ("queued", "downloading") for e in q.get("downloads") or []) or \
           any(t["status"] in ("queued", "tuning") for t in q.get("tunes") or [])


def queue_finished_once():
    """A queue that is over (nothing left to do, no worker): shown once, then kept as queue-done.json."""
    q = load_queue()
    if not q.get("downloads") or queue_unfinished(q) or worker_alive(q): return
    print(f"\n{B}Downloads and tuning, finished{N}:"); print("\n".join(queue_lines(q)))
    try: os.replace(QUEUE, os.path.join(os.path.dirname(QUEUE), "queue-done.json"))
    except OSError: pass


def reset_startup_answers(st):
    """llm-launch --check-models: the startup check asks again (after "not now" or "never")."""
    st["startup_check"] = {}; save_state(st)


def default_mtp(model):
    """The MTP setting the launcher proposes for a dense model by default (before any answer or measurement here)."""
    rec = RECOMMENDED.get(model["name"]) or {}
    has = bool(gguf_meta(model["path"]).get("nextn_predict_layers")) or bool(mtp_head_for(model))
    if not has or rec.get("mtp_no_fit"): return False
    tight = bool(rec) and rec.get("mtp_off") and "mtp_on" in rec and not rec["mtp_on"]
    return bool(rec.get("mtp_default", not tight))


def untuned_configs(st, models=None):
    """[(model, setting key, minutes)]: the downloaded models whose default config (what the launcher proposes) has no
    measurement on this machine. EXL3 models and the old llama.cpp MoE files are not measured by llm-tune."""
    models = scan_models(st) if models is None else models
    tuned = {k: r for k, r in load_tuned().items() if not (r.get("ram") or {}).get("short_mib")}   # short of RAM: not measured
    out = []
    for m in models:
        if m.get("engine") == "exl3" or m["name"] in OLD_MOE or is_obsolete(m["name"]): continue
        if m["name"] in POLY:
            c = poly_default_config(st, m)
            want = poly_default_ctx(m, c, st)               # 262,144 only where it was chosen (Kyle 11-28, latest)
            rec = tuned.get(f"{m['name']}|{c['key']}")
            search = want > POLY[m["name"]]["ctx"]          # the larger context chosen: llm-tune's search (at most SEARCH_MAX_MIN)
            srch = (rec or {}).get("search")                # none yet, or one that ran out of time and goes on (never one that found nothing)
            if not rec or poly_measured_below(rec, want) or (search and (not srch or (srch.get("lo") and not srch.get("done")))):
                out.append((m, c["key"], SEARCH_MAX_MIN if search else poly_tune_minutes(want)))
            continue
        if m["name"] not in RECOMMENDED and m["name"] not in BEING_TESTED and not any(m["name"].startswith(k) for k in TESTED_FILES): continue
        mtp = default_mtp(m); proj = projector_for(m)
        k4, k8 = setting_key(m["name"], mtp, False, proj), setting_key(m["name"], mtp, False, proj, KV_DEFAULT)
        if f"{m['name']}|{k4}" not in tuned and f"{m['name']}|{k8}" not in tuned:
            target = (RECOMMENDED.get(m["name"]) or {}).get("mtp_on" if mtp else "mtp_off")
            out.append((m, k8 if target else k4, TUNE_MIN["llama"]))
    return out


def run_tunes_now(names, search=False):
    """llm-tune --auto for these model files, here and now (one at a time; Ctrl-C stops it and its own server); with
    search, llm-tune's search for the largest context (--max-context). No model runs yet, so this launcher's own session
    marker is off meanwhile (llm-tune --auto waits for open sessions)."""
    session_unmark()
    try: return subprocess.call([sys.executable, os.path.join(KIT, "llm-tune.py"), "--auto", *(["--max-context"] if search else []), *names])
    finally: session_mark()


def _choice(q):
    v = (ask(f"{q} {ANSWERS}", default="y") or "y").strip().lower()
    return "never" if v.startswith("nev") else "y" if v.startswith("y") else "n"


def startup_check(st, models=None):
    """The questions at start (only with a terminal; each answer remembered: 'not now' for this set of models until it
    changes, 'never' for good). Never blocks for more than the questions, unless the answer is to tune now."""
    if not sys.stdin.isatty(): return
    sc = st.setdefault("startup_check", {})
    if sc.get("never"): return
    queue_finished_once()
    q = load_queue()
    if queue_unfinished(q):
        print(f"\n{B}Downloads and tuning{N} (llm-launch --downloads):"); print("\n".join(queue_lines(q)))
        if not worker_alive(q):                          # its worker is gone (a reboot): it goes on, as answered before
            start_worker(); print(f"   {D}picked up again in the background{N}")
    models = scan_models(st) if models is None else models
    busy = bool(q.get("downloads"))                     # a queue is there: its downloads are the answer
    miss = [] if busy else suggested_missing(st, models)
    if miss:
        keys = sorted(d["files"][0][0] for d in miss)
        total = sum(sum(f[1] for f in missing_files(d, st) or d["files"]) for d in miss)
        free = disk_free()
        if sc.get("downloads_declined") == keys: pass
        elif free - total < DISK_MARGIN:
            print(f"\n{B}Suggested models not downloaded{N}: {len(miss)} ({gb(total)}), but only {gb(free)} of disk is free"
                  f" ({gb(DISK_MARGIN)} should stay free). Free some space, or choose d to get them one by one.")
        else:
            print(f"\n{B}Suggested models not downloaded yet{N} ({gb(free)} free in {MODELS_DIR.replace(HOME, '~', 1)}):")
            for d in miss: print(f"   {d['label']}  {D}{gb(sum(f[1] for f in d['files']))}{N}")
            a = _choice(f"Download all {len(miss)} ({gb(total)})? They download in the background, one at a time; you can use a model meanwhile.")
            if a == "never": sc["never"] = True; save_state(st); return     # (offer_new_downloads asks nothing then)
            if a == "n": sc["downloads_declined"] = keys; save_state(st)
            else:
                auto = yes(f"Tune each model automatically when its download finishes? (about {TUNE_MIN['polystrata']} minutes for a PolyStrata"
                           f" model, {TUNE_MIN['llama']} for the others; only while no model is running: otherwise after you quit)", default=True)
                save_queue(new_queue(miss, auto)); start_worker()
                print(f"   {D}Queued. llm-launch --downloads shows how far they are.{N}")
                sc.pop("downloads_declined", None); save_state(st)
    q = load_queue()                                    # still to download, or a tune still to come: not offered twice
    pending = {e["key"] for e in q.get("downloads") or [] if e["status"] in ("queued", "downloading")} | \
              {t["model"] for t in q.get("tunes") or [] if t["status"] in ("queued", "tuning")} | \
              ({e["key"] for e in q.get("downloads") or [] if e["status"] == "done" and not any(t["model"] == e["key"] for t in q.get("tunes") or [])}
               if q.get("auto_tune") and queue_unfinished(q) else set())
    un = [x for x in untuned_configs(st, models) if x[0]["name"] not in pending]
    if un:
        keys = sorted(f"{m['name']}|{k}" for m, k, mins in un)
        if sc.get("tunes_declined") == keys: return
        print(f"\n{B}Not measured on this laptop yet{N} (the launcher uses the lab's numbers for them meanwhile):")
        for m, k, mins in un: print(f"   {m['name']}  {D}({setting_label(k)}; about {mins} min){N}")
        a = _choice(f"Tune these now? (about {sum(x[2] for x in un)} min)")
        if a == "never": sc["never"] = True; save_state(st); return
        if a == "n": sc["tunes_declined"] = keys; save_state(st); return
        rc = run_tunes_now([m["name"] for m, k, mins in un])
        if rc: print(f"{R}   llm-tune stopped ({rc}){N}: what it did not measure keeps the lab's numbers, and is offered again next time.")


# ------------------------------------------------------------------ the session
def add_dir(st, d):
    d = os.path.abspath(os.path.expanduser(d))
    if not os.path.isdir(d): print(f"{R}   no folder {d}{N}"); return False
    dirs = st.setdefault("model_dirs", [])
    if d not in dirs: dirs.append(d); save_state(st)
    return True


def inventory(st):
    """Find the models this kit knows about anywhere in the home folder (and other mounted drives), say what is known about each, and add their
    folders to the launcher's search path. Exit status 0 when a tested Bonsai 2.5 27B file is among them, else 3."""
    skip = {os.path.join(HOME, x) for x in (".local/share/Trash", "snap", ".npm", ".cargo", ".rustup", ".nvm")}
    found, exl3_found = [], []
    user = os.path.basename(HOME)
    tops = [HOME] + [d for d in (f"/media/{user}", f"/run/media/{user}", "/mnt") if os.path.isdir(d)]   # other drives too
    walk = (x for top in tops for x in os.walk(top, followlinks=False))
    for root, dirs, files in walk:
        top = next(t for t in tops if root == t or root.startswith(t + os.sep))
        if root in skip or root[len(top):].count(os.sep) >= 7:
            dirs[:] = []; continue
        dirs[:] = [d for d in dirs if d not in ("node_modules", ".git", "__pycache__")]
        if "config.json" in files and exl3_info(root): exl3_found.append(root)
        for f in files:
            if f.lower().endswith(".gguf") and "mmproj" not in f.lower() and (any(f.startswith(k) for k in TESTED_FILES) or f in BEING_TESTED
                                                                              or f in POLY or f in OLD_MOE):
                if not re.search(r"-(\d{5})-of-\d{5}\.gguf$", f) or "-00001-of-" in f: found.append(os.path.join(root, f))
    have_b25 = False
    if not found: print("   none of the models this kit tested were found")
    for path in sorted(found, key=lambda p: os.path.basename(p).lower()):
        name = os.path.basename(path); rec = RECOMMENDED.get(name)
        try: size = gb(os.path.getsize(path))
        except OSError: size = "?"
        proj = projector_for({"dir": os.path.dirname(path)})
        big = next((v for k, v in BIGGER_PACKS.items() if name.startswith(k)), None)
        if is_obsolete(name):
            what = f"obsolete: no longer part of the kit (llm-launch --delete-obsolete deletes it)"
        elif name in POLY:
            what = (f"runs on PolyStrata (experimental), {POLY[name]['ctx']:,} tokens of context"
                    + ("" if poly_installed() else "; needs a PolyStrata update: bash install-polystrata.sh" if poly_state() == "old" else "; needs PolyStrata: bash install-polystrata.sh"))
        elif name in OLD_MOE:
            what = f"the kit now runs this model on PolyStrata, with another file: {OLD_MOE[name]} (choose d in the launcher)"
        elif rec:
            ctx = max(x for x in (rec.get("mtp_off"), rec.get("mtp_on")) if x)
            what = f"{rec_word(rec)} on 8 GB: up to {ctx:,} tokens"
            if name.startswith("Ternary-Bonsai-2.5-27B"): have_b25 = True
        elif big: what = f"a bigger packing ({big}): on 8 GB use the PTQ1_0 file instead"
        elif name in BEING_TESTED:
            what = "being tested for 8 GB, no numbers yet: you choose its context (llm-tune --fit measures it here)"
        else:
            fam = next(k for k in TESTED_FILES if name.startswith(k))
            what = f"not tested here (the tested file is {TESTED_FILES[fam]}): you choose its context"
        if mtp_head_rel({"name": name}) and (rec or name in BEING_TESTED):
            what += ("; its MTP head file is there" if mtp_head_for({"name": name, "path": path, "dir": os.path.dirname(path)})
                     else f"; for MTP it needs its separate head file, {mtp_head_rel({'name': name})} (choose d in the launcher)")
        print(f"   {name}  {D}{size}{N}\n      {what}{'; image file next to it' if proj else ''}\n      {D}{path.replace(HOME, '~', 1)}{N}")
        d = os.path.dirname(path)
        if not d.startswith(hf_cache()): add_dir(st, d)
    for d in exl3_found:
        info = exl3_info(d); rec = EXL3_RECOMMENDED.get(info["sig"])
        print(f"   {os.path.basename(d)}  {D}{gb(info['size'])}{N}\n      EXL3 ({info['bits']} bits per weight; experimental)"
              + (f": estimated {max((rec.get('ctx') or {}).values() or [0]):,} tokens on 8 GB" if rec and rec.get("ctx") else ": " + (rec or {}).get("note", "not tested here"))
              + ("" if exl3_installed() else "; needs the EXL3 engine (bash install-exl3.sh)") + f"\n      {D}{d.replace(HOME, '~', 1)}{N}")
        if not d.startswith(hf_cache()): add_dir(st, os.path.dirname(d))
    return 0 if have_b25 else 3


# A line or two on each model for the selector (Kyle 11-27): what is known so far, hedged where it is early. The first
# matching file name prefix wins (the Uncensored edit before Bonsai 2.5 itself).
BLURBS = [
    (("Qwen4-35B-A3B",), "The kit's first choice: in our tests on this kind of laptop it was faster than Inkling 2 Mini and held a longer context."),
    (("Inkling-2-Mini-Uncensored",), "Experimental: AtomicChat's uncensored edit of Inkling 2 Mini, which answers requests the original refuses. Not yet tested in our coding runs."),
    (("Inkling-2-Mini",), "Fast, and well tested in this kit: in our tests it solved about the same at 131K as at its full context."),
    (("Ornith-1.5-35B-A3B",), "Qwen 3.6 tuned for coding, good at finding a bug's cause; it solved 4 of 16 test problems at a hotter setting than the kit's."),
    (("Ternary-Bonsai-2.5-27B-Uncensored",), "A community edit of Bonsai 2.5 27B with its refusals removed: the same size, and about the same context, measured on this kind of card."),
    (("Ternary-Bonsai-2.5-27B",), "Fits entirely on the 8 GB card, so it needs no extra RAM. Thorough but slower; it can talk itself out of the right fix."),
    (("Qwen3.6-35B-A3B", "Qwen_Qwen3.6-35B-A3B"), "A general-purpose base model; in our early tests it was weaker at coding than Ornith, which is built on it."),
    (("gemma-4-26B-A4B",), "Google's mixture-of-experts model, with room for its full 262,144-token context here; how well it codes on this laptop is not tested yet."),
    (("Qwen3.8-27B",), "The strongest base model here, squeezed very small (1-bit files) to fit the card. Experimental: how well it codes this small is unknown."),
    (("Ternary-Bonsai-2-9B",), "Small and quick, with room for a very long context; in our tests it often finished fast with a fix that did not work."),
    (("Ornith-1.5-9B",), "A small Ornith with a long context; in our tests it fixed 3 of 14 bugs and often repeated itself without changing anything."),
]
EXL3_BLURB = "Qwen3.8-27B at 1.75 bits on a second engine (EXL3): the strongest base model here, squeezed small. Experimental, still being tested."


def blurb(model):
    """The selector's short description of this model ('' for one the kit does not know)."""
    if model.get("engine") == "exl3":
        return EXL3_BLURB if (model.get("exl3") or {}).get("sig") in EXL3_RECOMMENDED else ""
    return next((b for pre, b in BLURBS if model.get("name", "").startswith(pre)), "")


def rec_word(rec):
    """How the kit's numbers for a file are known: 'expected' (the same weights as a tested file), 'estimated' (worked out,
    not run on 8 GB), or 'tested'."""
    return "expected" if rec.get("inferred") else "estimated" if "mtp_off" in (rec.get("estimated") or []) else "tested"


def pick_model(st):
    while True:
        models = scan_models(st)
        tuned = load_tuned()
        print(f"\n{B}Models{N}  {D}(Hugging Face downloads, ~/models, ~/Downloads, LM Studio's folders, and folders you added){N}")
        if not models: print("   none found yet")
        for i, m in enumerate(models, 1):
            rec = RECOMMENDED.get(m["name"]) or {}
            best = max([x for x in (rec.get("mtp_off"), rec.get("mtp_on")) if x] or [0])
            tag = (f"  {D}{rec_word(rec)} on 8 GB: up to {best:,} tokens"
                   + f"{N}") if best else ""
            here = {k.split("|", 1)[1]: r for k, r in tuned.items() if k.split("|", 1)[0] == m["name"]}
            if here:   # this machine's own numbers win (the MTP-off / images-CPU setting first)
                k0 = next((k for k in sorted(here) if k.startswith("mtp=off,images=cpu")), sorted(here)[0])
                r0 = here[k0]; sp = r0.get("speed") or {}; ds = sorted(sp, key=lambda x: int(x))
                wr = f", writing {sp[ds[0]].get('writing')}-{sp[ds[-1]].get('writing')} t/s" if ds else ""
                if ((r0.get("heat") or {}).get("severity")) in ("moderate", "heavy"): wr += f" (slowed by heat: {r0['heat']['severity']})"
                tag = (f"  {D}measured here: " + (f"up to {r0.get('suggested', 0):,} tokens{wr}" if r0.get("suggested") else "does not fit")
                       + (f" (+{len(here) - 1} more setting{'s' if len(here) > 2 else ''})" if len(here) > 1 else "") + f"{N}")
            if is_obsolete(m["name"]):
                tag = f"  {R}obsolete: no longer part of the kit (llm-launch --delete-obsolete){N}"
            elif m["name"] in POLY:
                info = POLY[m["name"]]
                tag = f"  {D}PolyStrata, experimental: {info['ctx']:,} tokens" + (" (measured)" if info["ctx_src"] == "measured" else "") + f"{N}"
                adv = (poly_note(m["name"]) if info["family"] == QWEN4_FAMILY else "") or poly_advice(m["name"], menu_budget(st), [x["name"] for x in models])
                if adv: tag += f"  {D}{adv}{N}"
                if not poly_installed(): tag += f"  {R}needs {'a PolyStrata update' if poly_state() == 'old' else 'PolyStrata'}: bash install-polystrata.sh{N}"
            elif m["name"] in OLD_MOE:
                tag = f"  {R}not run any more: the kit runs this model on PolyStrata (choose d){N}"
            if m.get("engine") == "exl3":
                r = EXL3_RECOMMENDED.get(m["exl3"]["sig"]) or {}
                best = max((r.get("ctx") or {}).values() or [0])
                tag = f"  {D}EXL3, experimental" + (f": about {best:,} tokens, estimated" if best else (": does not fit 8 GB in the first test" if r else "")) + f"{N}"
                if not exl3_installed(): tag += f"  {R}needs the EXL3 engine: bash install-exl3.sh{N}"
            print(f"  {i:2d}) {m['name']}  {D}{gb(m['size'])}  {m['repo']}{N}{tag}")
            if blurb(m): print(f"       {D}{blurb(m)}{N}")
        print(f"   d) download a model    f) add a folder to search    r) measurements on this machine    q) quit")
        v = ask("Model").lower()
        if v == "q": sys.exit(0)
        if v == "r":
            print(f"\n{B}Measured on this machine{N} (llm-tune):"); print("\n".join(results_table(tuned))); continue
        if v == "d": download(st); continue
        if v == "f":
            add_dir(st, ask("Folder with .gguf files"))
            continue
        if v.isdigit() and 1 <= int(v) <= len(models):
            m = models[int(v) - 1]
            if m.get("engine") == "exl3" and not exl3_installed():
                print(f"{R}This EXL3 model needs the EXL3 engine (experimental).{N} Install it with:  bash {os.path.join(KIT, 'install-exl3.sh')}")
                continue
            if is_obsolete(m["name"]):
                print(f"{R}{OBSOLETE_WHY}{N}: it is not started any more. llm-launch --delete-obsolete deletes its file.")
                continue
            if m["name"] in OLD_MOE:
                print(f"{R}This file was for llama.cpp, which no longer runs these models.{N} The kit runs this model on PolyStrata, with"
                      f" another file: {OLD_MOE[m['name']]} (choose d). This one can be deleted when you no longer need it.")
                continue
            if m["name"] in POLY and not poly_installed():
                print(f"{R}This model runs on PolyStrata (experimental).{N} {poly_missing_words(dashboard=False)}")
                continue
            return m


def load_tuned():
    """This machine's own measurements (llm-tune.py): {"<model file>|mtp=..,images=..": record}."""
    try:
        with open(os.path.join(STATE_DIR, "tuned.json")) as f: return json.load(f)
    except (OSError, ValueError): return {}


def tuned_for(key):
    return load_tuned().get(key)


def setting_label(key):
    """'mtp=off,images=cpu' -> 'MTP off, images CPU'; 'engine=polystrata,draft=off' -> 'PolyStrata, drafting off'"""
    kv = dict(x.split("=") for x in key.split(","))
    if kv.get("engine") == "polystrata":
        return f"PolyStrata, drafting {kv.get('draft', 'off')}" + (", small-card settings" if kv.get("small") == "on" else "")
    return (f"MTP {kv.get('mtp', 'off')}, images {kv.get('images', 'cpu').upper()}" + (f", K/V {kv['kv']}" if kv.get("kv") else "")
            + (f", experts of {kv['ram_layers']} layers in RAM" if kv.get("ram_layers") else ""))


def kshort(n):
    return f"{n // 1000}k" if n >= 1000 else str(n)


def keep_free_checks(name, draft=None):
    """The setups check's records measured with the keep-8-GB-free mode on (llm-tune --configs while it is on: llm-configs.py
    check_key "...|keep_free=on"), for this model file -- and this drafting choice when given -- that held a context,
    the largest context first. tuned.json holds only the default mode's speeds, so these are the mode's own."""
    try:   # llm-tune --configs (the setups check) writes it: llm-configs.py CHECKS
        with open(os.path.join(STATE_DIR, "config-checks.json")) as f: doc = json.load(f)
    except (OSError, ValueError): return []
    out = []
    for k, r in (doc.items() if isinstance(doc, dict) else []):
        parts = str(k).split("|")
        if parts[0] != name or "keep_free=on" not in parts[1:] or not isinstance(r, dict) or not r.get("ok"): continue
        if draft is not None and r.get("draft") is not None and bool(r["draft"]) != bool(draft): continue
        out.append(r)
    return sorted(out, key=lambda r: -(r.get("ctx_held") or r.get("ctx") or 0))


def keep_free_speed_lines(name, draft=None, indent="   "):
    """What the terminal says about speed while the keep-8-GB-free mode is on (Kyle 12-08: the laptop's own tuning
    determines the speed it allows): the setups check's measurements with the mode on, else "run tuning", as the
    dashboard's cards say -- never the default mode's speeds (tuned.json), which are faster than the mode allows."""
    recs = keep_free_checks(name, draft)
    kept = gib(KEEP_FREE_MIB)
    if not recs:
        return [f"{indent}Speed with {kept} of RAM kept free: not measured on this laptop yet -- run tuning (the dashboard's"
                f" \"Tune this laptop\", or llm-tune --configs). It writes more slowly than without the mode."]
    out = [f"{indent}Speed with {kept} of RAM kept free (measured here by the setups check):"]
    for r in recs:
        ctx = r.get("ctx_held") or r.get("ctx") or 0
        bits = [f"writes {r.get('decode')} tokens/s" + (f" (after 24K: {r['decode_deep']})" if r.get("decode_deep") else "")]
        if r.get("prompt"): bits.append(f"reads {r['prompt']:,} tokens/s")
        out.append(f"{indent}   {ctx:,} tokens: {', '.join(bits)}" + (f"  {D}({r['at']}){N}" if r.get("at") else ""))
    return out


def speed_lines(rec, indent="   ", heat_summary=True):
    """The depth / reading / writing table of one measurement (with the cool-card row and what heat cost, when
    llm-tune recorded them)."""
    sp = rec.get("speed") or {}
    heat = rec.get("heat") or {}
    cool = heat.get("cool") or {}
    out = [f"{indent}{'depth':>9}   {'reading':>8}   {'writing':>8}   (tokens per second)"]
    short = int((heat.get("hot") or {}).get("depth", 4096))
    if cool:
        out.append(f"{indent}{short:>9,}   {cool.get('reading', 0):>8,}   {cool.get('writing', 0):>8}   on a cool card"
                   + (f" ({cool['temp_c']:.0f} °C)" if cool.get("temp_c") is not None else ""))
    # a depth the setups check measured only one way (llm-tune --configs: writing at 256 / 24,576, reading at the prompt's
    # depth) holds None for the other: "-", not a crash
    num = lambda v, comma=False: (f"{v:,}" if comma else f"{v}") if isinstance(v, (int, float)) and not isinstance(v, bool) else "-"
    for d in sorted(sp, key=lambda x: int(x)):
        note = ""
        if cool and int(d) == short:
            hot = heat.get("hot") or {}
            note = "   after a long run" + (f" ({hot['temp_c']:.0f} °C)" if hot.get("temp_c") is not None else "")
        out.append(f"{indent}{int(d):>9,}   {num(sp[d].get('reading'), True):>8}   {num(sp[d].get('writing')):>8}{note}")
    if heat_summary and heat_short(heat):
        out.append(f"{indent}heat: {heat_short(heat)}" + (" (what helps: README.md, section Heat)"
                                                         if heat.get("severity") in ("moderate", "heavy") else ""))
    return out


def heat_short(heat, compact=False):
    """'heavy: writing 54% slower when hot (88 °C)' (compact: 'heavy (-54%, 88 °C)') -- what heat cost in one
    measurement, or '' if not recorded."""
    if not heat or not heat.get("severity"): return ""
    s, loss, peak = heat["severity"], heat.get("writing_loss"), heat.get("peak_c")
    if compact:
        bits = ([f"-{loss:.0%}"] if loss is not None and s != "none" else []) + ([f"{peak:.0f} °C"] if peak is not None else [])
        return s + (f" ({', '.join(bits)})" if bits else "")
    if loss is not None and s != "none": s += f": writing {loss:.0%} slower when hot"
    if peak is not None: s += f" ({peak:.0f} °C)"
    return s


def results_table(tuned=None):
    """Every measurement saved on this machine, one line each."""
    tuned = load_tuned() if tuned is None else tuned
    if not tuned: return ["   none yet: run llm-tune to measure a model on this machine"]
    rows = [("model", "setting", "held", "suggested", "reading / writing at each depth (t/s)", "heat", "measured")]
    for k in sorted(tuned):
        name, setting = k.split("|", 1); r = tuned[k]; sp = r.get("speed") or {}
        w = "  ".join(f"{kshort(int(d))}: {sp[d].get('reading')}/{sp[d].get('writing')}" for d in sorted(sp, key=lambda x: int(x)))
        if not r.get("max_ctx"): w = r.get("note") or "does not fit"
        elif not sp: w = "speed not measured yet (llm-tune --speed)"
        if (r.get("ram") or {}).get("tight"): w += "  [RAM ran short]"
        rows.append((name.replace(".gguf", ""), setting_label(setting), f"{r.get('max_ctx', 0):,}", f"{r.get('suggested', 0):,}", w or "-",
                     heat_short(r.get("heat"), compact=True) or "-", r.get("measured", "")))
    wid = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
    line = lambda r: "   " + "  ".join(str(c).ljust(wid[i]) for i, c in enumerate(r))
    return [line(rows[0]), "   " + "  ".join("-" * w for w in wid)] + [line(r) for r in rows[1:]]


def q8_limit(name, mtp, ctx4, rec8=None):
    """For a dense model: (tokens the q8_0 K/V cache holds on this card, 'measured' | 'estimated'), or (None, None) with
    nothing to go on. ctx4: the context the kit gives it (q4_0, tested or measured). rec8: llm-tune's q8_0 record. The
    estimate: the full context when the entry's measured GPU memory plus the bigger cache stays under VRAM_FIT_MIB;
    else the share of the context the bigger cache leaves (as if all of the per-token memory were cache: on the low side)."""
    if rec8 and rec8.get("suggested"): return rec8["suggested"], "measured"
    if not ctx4: return None, None
    rec = RECOMMENDED.get(name) or {}
    q8 = (rec.get("q8") or {}).get("mtp_on" if mtp else "mtp_off")
    if q8 and not (rec8 and rec8.get("checked")): return q8, "measured"          # the lab's q8_0 fit at the kit's limit
    ratio = KV_BITS[KV_DEFAULT] / KV_BITS[KV]
    used, per1k = (rec.get("used_mib") or {}).get("mtp_on" if mtp else "mtp_off"), rec.get("mib_per_1k")
    if used and per1k and used + per1k * ctx4 / 1000 * (ratio - 1) <= VRAM_FIT_MIB and not (rec8 and rec8.get("checked")):
        return ctx4, "estimated"
    est = int(ctx4 / ratio) // 1024 * 1024
    if rec8 and rec8.get("checked"): est = min(est, rec8["checked"] - 1024)       # it did not hold the context it was checked at
    return max(0, est), "estimated"


def kv_for_context(name, mtp, ctx, ctx4=None, rec8=None):
    """The K/V cache type for a dense model at this context: q8_0 where it holds, q4_0 above that (and q8_0 when nothing
    is known about the model)."""
    lim, _ = q8_limit(name, mtp, ctx4, rec8)
    return KV_DEFAULT if (lim is None and not ctx4) or (lim and ctx <= lim) else KV


def choose(st, model, ask_ctx=True):
    """MTP, images, context (in that order), then the K/V cache type that context takes (q8_0 where it holds). Returns a
    dict, or None to pick another model. ask_ctx=False (llm-tune): stop before the context."""
    big = next((v for k, v in BIGGER_PACKS.items() if model["name"].startswith(k)), None)
    if big:
        print(f"\n{R}Note:{N} this packing is {big}. The PTQ1_0 file holds the same weights in 6.0 GB, which on an 8 GB card leaves")
        print("   room for about 88,000 tokens of context. With this one there is far less, or none. (Download PTQ1_0: choose d.)")
    meta = gguf_meta(model["path"])
    rec = RECOMMENDED.get(model["name"], {})
    head = separate_mtp_head(model)                         # a head in a separate file
    has_mtp = bool(meta.get("nextn_predict_layers")) or bool(head)
    mem = st.setdefault("models", {}).setdefault(model["name"], {})
    mtp = False
    if not has_mtp:
        other = model["name"].replace(".gguf", "-mtp.gguf") if model["name"].startswith("Ternary-Bonsai-2.5-27B-PTQ1_0.gguf") else None
        rel = mtp_head_rel(model)
        print(f"\n{B}MTP{N} (a draft head that speeds up writing): " + (f"this model's head is a separate file, {rel}, and it is not "
              f"next to the model, so it runs without it.\n   {D}Choose d at the model menu to get it.{N}" if rel else
              "this file has none, so it runs without it.")
              + (f"\n   {D}{other} has one: choose d at the model menu to get it.{N}" if other else ""))
    # Kyle 12-08: images (a model's projector file) off by default on this laptop, with a switch (llm-launch --images on;
    # the dashboard's Images switch per launch, off by default there too: make-profiles.py writes imagesDefault false)
    proj = projector_for(model) if images_on(st) else None
    if not proj and projector_for(model):
        print(f"\n{D}Images: off (this model can read images: llm-launch --images on loads its image file; text only now).{N}")
    if has_mtp and rec.get("mtp_no_fit"):                 # measured: no context holds with MTP on, unless llm-tune found one here
        fit_here = tuned_for(f"{model['name']}|{setting_key(model['name'], True, mem.get('images_gpu', False), proj)}")
        if not (fit_here and fit_here.get("suggested")):
            has_mtp = False
            print(f"\n{B}MTP{N}: its draft head does not fit beside this model on an 8 GB card (measured), so it runs without it.")
    if has_mtp:
        print(f"\n{B}MTP{N} (a " + ("draft head, in its own file next to the model," if head else "built-in draft head") + " that makes generation faster).")
        if head:
            print(f"   {D}The head file takes about {gib(os.path.getsize(head) / 2**20)} of the GPU's memory besides the model, so with MTP on"
                  f" there is much less room for context. llm-tune --fit measures both settings on this machine.{N}")
        on, off = rec.get("mtp_on"), rec.get("mtp_off")
        print("   MTP on writes faster; MTP off leaves room for more context.")
        if on and off:
            print(f"   {D}Tested on 8 GB: up to {on:,} tokens with MTP on" + (" (estimated)" if "mtp_on" in (rec.get("estimated") or []) else "")
                  + f", {off:,} with it off.{N}")
        elif off and not on:
            print(f"   {D}On an 8 GB card its MTP head leaves too little room for context, so MTP off is suggested.{N}")
        # Kyle 11-27: on by default, with the context that fits beside it; off, with more context, is the option (the answer
        # given is kept: "draft"). Off where MTP leaves too little room for context on 8 GB.
        tight = bool(rec) and rec.get("mtp_off") and "mtp_on" in rec and not rec["mtp_on"]
        if rec.get("mtp_default") is False and on and off and on < off:   # Bonsai 2.5 (Kyle 11-28); the 1-bit files: pending Kyle's ruling
            print(f"   {D}With MTP on, an 8 GB card holds only {on:,} tokens of context ({off:,} with it off), so MTP off is suggested.{N}")
        default = mem.get("draft", rec.get("mtp_default", not tight))
        # llm-tune's fit test on this machine: MTP on did not fit (the GPU, or system RAM) but MTP off did -> off
        t_on, t_off = (tuned_for(f"{model['name']}|{setting_key(model['name'], m, mem.get('images_gpu', False), proj)}") for m in (True, False))
        if (tight or rec.get("mtp_pending")) and t_on and t_on.get("suggested"):   # llm-tune found MTP on fits here: on, as before
            default = mem.get("draft", True)                                         # (the 1-bit files' defaults: pending Kyle)
        if t_on and not t_on.get("suggested") and t_off and t_off.get("suggested"):
            default = False
            print(f"   {R}Measured on this machine (llm-tune): with MTP on it does not fit{N} ({t_on.get('note') or 'not even at 4,096 tokens'});"
                  f" with MTP off it holds {t_off['suggested']:,} tokens. MTP off is suggested.")
        if st.get("_mtp_failed", {}).get(model["name"]):     # it just failed to start with MTP on: suggest it off
            default = False
            print(f"   {D}It did not start with MTP on just now: MTP off leaves more room.{N}")
        mtp = yes(f"Use MTP? ({mtp_speed(model['name'])}; off: more context)", default=default)
    proj_gpu = False
    if proj:
        print(f"\n{B}Images{N} ({os.path.basename(proj)}): processing them on the CPU keeps the GPU's memory for context;")
        print("   on the GPU, images are read faster but there is less room for context.")
        proj_gpu = not yes("Process images on the CPU?", default=not mem.get("images_gpu", False))
    key = setting_key(model["name"], mtp, proj_gpu, proj)             # the q4_0 key (the tested numbers); the type follows the context
    draft_n = next((n for k, n in DRAFT_N.items() if model["name"].startswith(k)), 2)
    if not ask_ctx:                                                   # llm-tune: checked with q8_0 first
        return {"mtp": mtp, "proj": proj, "proj_gpu": proj_gpu, "ctx": None, "key": setting_key(model["name"], mtp, proj_gpu, proj, KV_DEFAULT),
                "draft_n": draft_n, "kv": KV_DEFAULT}
    ctx_key = key
    mine = tuned_for(f"{model['name']}|{key}")
    suggested = rec.get("mtp_on" if mtp else "mtp_off")
    if suggested and proj and proj_gpu and rec.get("mib_per_1k"):
        mib = os.path.getsize(proj) / 2**20 + 300          # the projector + its working memory
        suggested = max(4096, int(suggested - mib / rec["mib_per_1k"] * 1000) // 1024 * 1024)
    last = st.get("_tried", {}).get(f"{model['name']}|{key}") or mem.get("ctx", {}).get(key)
    native = meta.get("context_length")
    print(f"\n{B}Context{N} (how many tokens the model can keep in view at once).")
    if mine and not mine.get("suggested"):
        print(f"   {R}Measured on this machine (llm-tune, {mine.get('measured', '')}): {mine.get('note') or 'it does not fit'}{N}")
        mine = None
    if mine:
        suggested = mine["suggested"]
        print(f"   Measured on this machine (llm-tune, {mine.get('measured', '')}): held {mine.get('max_ctx', 0):,}, suggested {suggested:,}")
        if mine.get("speed"): print("\n".join(speed_lines(mine, indent="   ")))
    elif suggested and rec.get("inferred"): print(f"   Expected to fit on an 8 GB card (same weights as a tested file, about the same size): {suggested:,}")
    elif suggested and ("mtp_on" if mtp else "mtp_off") in (rec.get("estimated") or []):
        print(f"   Estimated to fit on an 8 GB RTX 3070 Laptop with these settings (not measured yet): {suggested:,}")
    elif suggested: print(f"   Tested to fit on an 8 GB RTX 3070 Laptop with these settings: {suggested:,}")
    else: print("   No tested number for this model: enter one (if it does not fit, the server will say so), or measure it: llm-tune")
    # the K/V cache follows the context: q8_0 where it holds, q4_0 above (never f16)
    ctx4 = suggested
    rec8 = tuned_for(f"{model['name']}|{setting_key(model['name'], mtp, proj_gpu, proj, KV_DEFAULT)}")
    lim8, src8 = q8_limit(model["name"], mtp, ctx4, rec8)
    if st.get("_kv_failed", {}).get(model["name"]):
        lim8 = 0
        print(f"   {D}It did not start with the {KV_DEFAULT} K/V cache just now: {KV} this time.{N}")
    elif lim8 and ctx4 and lim8 >= ctx4:
        suggested = max(ctx4, lim8)
        print(f"   K/V cache: {KV_DEFAULT}, the higher quality: it holds this context ({src8}).")
    elif lim8:
        print(f"   K/V cache: {KV_DEFAULT} (the higher quality) holds up to about {lim8:,} tokens here ({src8}"
              + ("" if src8 == "measured" else ": llm-tune measures it") + f"); for more context than that, {KV}.")
    if last: print(f"   You used {last:,} last time.")
    if native: print(f"   {D}The model's own maximum: {native:,}{N}")
    while True:
        v = ask("Context", default=str(last or suggested or ""))
        ctx = parse_ctx(v) if v else None
        if ctx and ctx >= 2048:
            if native and ctx > native: print(f"   (more than the model's maximum {native:,}; using {native:,})"); ctx = native
            break
        print("   Enter a number of tokens, e.g. 65536 or 64k.")
    kv = KV if st.get("_kv_failed", {}).get(model["name"]) else kv_for_context(model["name"], mtp, ctx, ctx4, rec8)
    key = setting_key(model["name"], mtp, proj_gpu, proj, kv)
    print(f"   K/V cache: {kv}" + (f" ({KV_DEFAULT} holds only about {lim8:,} tokens here)" if kv == KV and lim8 else ""))
    return {"mtp": mtp, "proj": proj, "proj_gpu": proj_gpu, "ctx": ctx, "key": key, "draft_n": draft_n, "kv": kv, "ctx_key": ctx_key}


RUNNING = [None]          # the server this run started: stopped if the terminal closes or the script is killed


def _on_signal(signum, _frame):
    stop_server(RUNNING[0])
    sys.exit(128 + signum)


ACTIVE = os.path.join(STATE_DIR, "active.json")    # the saved config the dashboard started (lmdash-serve writes it)


def read_active(port=None):
    """The saved config lmdash-serve is serving now ({config, name, driver, port, pid, model, ctx, ...}), or None: none
    written, its process gone, or another port than the one asked about."""
    try:
        with open(ACTIVE) as f: a = json.load(f)
    except (OSError, ValueError): return None
    if not isinstance(a, dict) or not _alive(a.get("pid")): return None
    if port is not None and a.get("port") not in (None, port): return None
    return a


def write_active(rec):
    os.makedirs(STATE_DIR, exist_ok=True)
    tmp = ACTIVE + f".{os.getpid()}.tmp"
    with open(tmp, "w") as f: json.dump(rec, f, indent=1)
    os.replace(tmp, ACTIVE)


def clear_active(pid=None):
    """Remove the active-config record (only this process's own, when pid is given)."""
    try:
        if pid is not None:
            with open(ACTIVE) as f:
                if json.load(f).get("pid") != pid: return
        os.remove(ACTIVE)
    except (OSError, ValueError): pass


def attach_port():
    """The port --attach opens opencode on when none is given: the saved config the dashboard is serving (LM-Dash puts its
    own model server on 8097, or a free port after it, since 2026-12-07; lmdash-serve records it in active.json), else
    DEFAULT_PORT (a model llm-launch started itself)."""
    a = read_active()
    try: return int(a["port"]) if a and a.get("port") else DEFAULT_PORT
    except (TypeError, ValueError): return DEFAULT_PORT


def attach(port, plain=None):
    """Open opencode on a model server that is already running (LM-Dash started it, or another llm-launch). When the
    dashboard started one of its saved configs, that config says whether opencode gets the task driver (its setup from
    kit.json) or runs plain (no system prompt, no driver: the "Fastest" config); --plain / --driver choose for this start."""
    if not check_opencode_config(): return 1
    if not health(port):
        print(f"{R}No model server answering on port {port}.{N} Start one (LM-Dash, or llm-launch without --attach)."); return 1
    active = read_active(port)
    path, ctx = "", None
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/props", timeout=5) as r: props = json.loads(r.read())
        path = props.get("model_path") or ""
        ctx = (props.get("default_generation_settings") or {}).get("n_ctx") or props.get("n_ctx")
    except Exception as e:
        if not active: print(f"{R}Could not read the server's settings: {e}{N}"); return 1
    if active:                                   # what the dashboard started: its own record of the model and context
        path, ctx = path or active.get("model") or "", ctx or active.get("ctx")
    if not path or not ctx:
        print(f"{R}The server did not say which model it runs or its context.{N}"); return 1
    name = os.path.basename(path.rstrip("/")); mid = model_id(name)
    print(f"Model server on port {port}: {name}, {ctx:,} tokens of context"
          + (f"  {D}(the dashboard's config: {active.get('name') or active.get('config')}){N}" if active else ""))
    if plain is None: plain = bool(active) and active.get("driver") is False
    st = load_state()
    if sys.stdin.isatty():
        import atexit
        session_mark(); atexit.register(session_unmark)
    prov = update_opencode_config(mid, f"{name} ({ctx // 1000}k)", ctx, port)
    if plain:
        env = opencode_env(session_config(prov, plain=True))
        label = "plain opencode (no system prompt, no task driver)"
    else:
        sid = the_setup(st)
        mode = choose_mode(st)
        sid = usable_setup(sid, mode=mode)
        env = opencode_env(session_config(prov, sid, mode), sidebar_config(st))
        label = setup_label(sid, mode)
    print(f"Starting opencode with {PROVIDER}/{mid} in {os.getcwd()}")
    print(f"   opencode setup: {label}  {D}(kit.json){N}\n")
    return subprocess.call([opencode_bin(), "-m", f"{PROVIDER}/{mid}"], env=env)


# ------------------------------------------------------------------ the dashboard (LM-Dash) as the way in (Kyle 12-03)
# The kit becomes the way updates arrive (configs, model downloads, plugin releases, the dashboard itself), and the
# dashboard becomes the interface. llm-launch with no options starts LM-Dash (install-lmdash.sh puts it in
# ~/llm-lab/dashboard) and opens it in the browser; the terminal menu is llm-launch --menu. The dashboard asks for a
# restart after an update that replaced its files: it exits with RESTART_CODE and is started again here.
# LMDASH_HOME, or LLDASH_HOME (its name before the dashboard became LM-Dash, 2026-12-08); the folder stays ~/llm-lab
LMDASH_HOME = os.environ.get("LMDASH_HOME") or os.environ.get("LLDASH_HOME") or os.path.join(HOME, "llm-lab")
RESTART_CODE = 75
LMDASH_SCRIPT = os.path.join(KIT, "install-lmdash.sh")   # install-lldash.sh: a link to it, for an llm-launch from before the rename
PATH_MARK = "# >>> local-llm-8gb-kit: ~/.local/bin on the PATH (lmdash, lmdash-cli, llm-launch) >>>"   # install-lmdash.sh writes it
OLD_PATH_MARK = "# >>> local-llm-8gb-kit: ~/.local/bin on the PATH (lldash, lldash-cli, llm-launch) >>>"   # before 12-08: also counts
WHATSNEW_FILE = os.path.join(KIT, "WHATSNEW.md")
WHATSNEW_SEEN = os.path.join(STATE_DIR, "whatsnew-seen")      # the sha256 of the WHATSNEW.md text shown last


def ensure_local_bin_on_path():
    """Every kit update (Kyle 12-04): ~/.local/bin, where install-lmdash.sh put lmdash, lmdash-cli and llm-launch, on the
    PATH (install-lmdash.sh --path-only: a marked block in ~/.profile and ~/.bashrc, written once). An update that keeps
    the same dashboard bundle does not run the installer, so this runs on its own. Only once the commands are there."""
    if not os.path.isfile(os.path.join(HOME, ".local", "bin", "llm-launch")) or not os.path.isfile(LMDASH_SCRIPT): return False
    return subprocess.call(["bash", LMDASH_SCRIPT, "--path-only"]) == 0


def whatsnew_once():
    """WHATSNEW.md (Kyle 12-04: how to start, what is new), shown once per version of its text on a terminal start or
    right after an update in a terminal, then a pause, so the dashboard's own output does not scroll it away. Never
    without a terminal (the dashboard's update job): the next start in a terminal shows it."""
    if NONINTERACTIVE[0] or not sys.stdin.isatty(): return False
    import hashlib
    try:
        with open(WHATSNEW_FILE, encoding="utf-8") as f: text = f.read()
    except OSError: return False
    h = hashlib.sha256(text.encode()).hexdigest()
    try:
        with open(WHATSNEW_SEEN) as f: seen = f.read().strip()
    except OSError: seen = None
    if seen == h: return False
    print()
    for line in text.rstrip("\n").split("\n"):
        if line.startswith("# "): print(f"{B}{line[2:]}{N}"); continue
        print(re.sub(r"\*\*(.+?)\*\*", lambda m: f"{B}{m.group(1)}{N}", line).replace("`", ""))
    os.makedirs(STATE_DIR, exist_ok=True)
    with open(WHATSNEW_SEEN, "w") as f: f.write(h + "\n")
    try: input(f"\n{D}(shown once; read it again any time: {WHATSNEW_FILE.replace(HOME, '~', 1)}){N}  Press Enter to go on ")
    except EOFError: print()
    return True


def dashboard_dir():
    d = os.path.join(LMDASH_HOME, "dashboard")
    return d if os.path.isfile(os.path.join(d, "server4.js")) else None


def dashboard_port(d):
    try:
        with open(os.path.join(d, "dashboard.config.json")) as f: return int(json.load(f).get("port") or 3000)
    except (OSError, ValueError, TypeError): return 3000


def dashboard_bundle_wanted():
    """The dashboard bundle install-lmdash.sh installs (its BUNDLE= line), or None."""
    try: m = re.search(r'^BUNDLE=(\S+)', open(LMDASH_SCRIPT).read(), re.M)
    except OSError: return None
    return m.group(1).strip('"\'') if m else None


def dashboard_bundle_installed(d=None):
    """The bundle install-lmdash.sh last installed (it writes the name into the dashboard's BUNDLE file), or None."""
    d = d or dashboard_dir()
    try: return open(os.path.join(d, "BUNDLE")).read().strip() or None if d else None
    except OSError: return None


def _answers(url, timeout=2):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r: return r.status < 500
    except urllib.error.HTTPError as e: return e.code < 500        # 401: a dashboard with a password answers too
    except Exception: return False


def open_browser(url):
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")) or not shutil.which("xdg-open"): return False
    subprocess.Popen(["xdg-open", url], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    return True


def run_dashboard(d, node=None):
    """LM-Dash in the foreground (Ctrl-C stops it, and any model it started), opened in the browser once it answers;
    started again when it exits with RESTART_CODE (after an update)."""
    node = node or shutil.which("node")
    port = dashboard_port(d); url = f"http://127.0.0.1:{port}/"
    if _answers(url):
        print(f"The dashboard is already running: {url}")
        if not open_browser(url): print("   open that address in your browser")
        return 0
    if not node:
        print(f"{R}Node.js is not on the PATH{N} (the dashboard needs it): open a new terminal, or see bash {LMDASH_SCRIPT}.\n"
              f"   The terminal menu works without it: llm-launch --menu"); return 1
    print(f"{B}Starting the dashboard:{N} {url}  {D}(Ctrl-C here stops it, and any model it started; the old terminal menu: llm-launch --menu){N}")
    opened = False
    while True:
        # both names: a dashboard bundle from before the LM-Dash rename (one not updated yet) reads the LLDASH_ ones
        p = subprocess.Popen([node, "server4.js"], cwd=d, env=dict(os.environ, LMDASH_SUPERVISED="1", LMDASH_KIT_DIR=KIT,
                                                                    LLDASH_SUPERVISED="1", LLDASH_KIT_DIR=KIT))
        if not opened:
            t0 = time.time()
            while p.poll() is None and time.time() - t0 < 60 and not _answers(url): time.sleep(0.5)
            if p.poll() is None:
                opened = True
                if not open_browser(url): print(f"   open {url} in your browser")
        try: rc = p.wait()
        except KeyboardInterrupt:
            try: p.send_signal(signal.SIGINT); p.wait(timeout=15)
            except Exception: p.kill()
            print(); return 130
        if rc == RESTART_CODE:
            print("   restarting the dashboard (an update replaced its files) ..."); continue
        return rc


def offer_dashboard():
    """The dashboard is the way in now: when it is not installed, say what it is and offer to install it here (asked at
    each start until it is; the installer needs Node.js 18 or newer and prints how to get it). Its folder once
    installed, else None: the terminal menu goes on."""
    print(f"\n{B}This kit now works from a dashboard in your browser{N}: six saved setups (Fastest, Strong, Stronger, Strongest,"
          f" Uncensored), a speed check for this laptop, and updates. It is installed once, from here.")
    if not yes("Install the dashboard now?", default=True):
        print(f"   {D}Later: run llm-launch again (it asks again), or  bash {LMDASH_SCRIPT}. The terminal menu goes on.{N}"); return None
    rc = subprocess.call(["bash", LMDASH_SCRIPT])
    d = dashboard_dir()
    if rc != 0 or not d:
        print(f"\n{R}The dashboard did not install{N} (see above; usually Node.js: do what it says, then run llm-launch again)."
              f" The terminal menu goes on."); return None
    return d


def kit_status(fetch=False):
    """What the dashboard's Updates panel shows (llm-launch --kit-status): this kit's version, the changes waiting on
    GitHub (only with fetch: a network call), the dashboard bundle installed vs the one this kit pins, the plugins'
    downloads (each checked by sha256) and whether setup.sh has steps to run."""
    kit = load_kit()
    head = _git("rev-parse", "--short", "HEAD").stdout.strip() if kit_is_clone() else None
    plugins = []
    for s in kit_setups(kit):
        for p in s.get("plugins", []):
            if p.get("url"): plugins.append({"name": p["name"].split(" (")[0], "ok": _sha256(os.path.join(PLUGIN_DIR, p.get("save_as") or os.path.basename(p["url"]))) == p["sha256"]})
    try: done = int(open(SETUP_VERSION_FILE).read().strip())
    except (OSError, ValueError): done = 1
    d = dashboard_dir()
    return {"kit": {"version": head, "clone": kit_is_clone(), "setup": kit.get("setup")},
            "updates": (updates_waiting(timeout=20) if fetch else None), "checked": bool(fetch),
            "dashboard": {"installed": dashboard_bundle_installed(d) if d else None, "wanted": dashboard_bundle_wanted(),
                          "supervised": "1" in (os.environ.get("LMDASH_SUPERVISED"), os.environ.get("LLDASH_SUPERVISED"))},
            "plugins": plugins, "setup_needed": kit.get("setup_version", 1) > done,
            "polystrata": poly_state(),                       # 12-08: "old" = the dashboard offers Update PolyStrata
            "parts": kit_parts()}                             # 12-08: every part to update, each asked with its size


def download_entry(name):
    """The download menu's entry with this file (its model or a companion file), or None."""
    return next((d for d in DOWNLOADS if any(f[0] == name for f in d["files"])), None)


def queue_one(name):
    """One download from the menu, by its model file's name, queued for the background worker (llm-launch --get):
    asked first by whoever calls this (the dashboard shows its size and the free disk); one at a time. A dict for the
    dashboard: {"queued": label} or {"error": why}."""
    d = download_entry(name)
    if not d: return {"error": f"{name} is not in this kit's download menu"}
    if worker_alive(): return {"error": "a download is already running: wait for it to finish"}
    st = load_state()
    miss = missing_files(d, st)
    if not miss: return {"error": f"already here: {d['label']}"}
    need = sum(f[1] for f in miss); free = disk_free(target_dir(d, st))
    if free - need < DISK_MARGIN:
        return {"error": f"not enough disk space: {gb(need)} needed, {gb(free)} free, and {gb(DISK_MARGIN)} should stay free"}
    q = new_queue([d]); save_queue(q); start_worker()
    return {"queued": d["label"], "bytes": need, "free": free}


def downloads_json():
    """The download queue for the dashboard: each item with its status and, while it downloads, the bytes so far."""
    q = load_queue()
    out = []
    for e in q.get("downloads") or []:
        r = {k: e.get(k) for k in ("key", "label", "bytes", "status", "error", "started")}
        d = next((x for x in DOWNLOADS if x["files"][0][0] == e["key"]), None)
        if e["status"] == "downloading" and d:
            t = target_dir(d)
            r["done_bytes"] = sum(os.path.getsize(p) for f in d["files"] for p in (os.path.join(t, f[0]), os.path.join(t, f[0] + ".part")) if os.path.isfile(p))
        out.append(r)
    return {"downloads": out, "running": worker_alive(q), "stopped": q.get("stopped")}


def main():
    try: sys.stdout.reconfigure(line_buffering=True)
    except Exception: pass
    for sg in (signal.SIGHUP, signal.SIGTERM): signal.signal(sg, _on_signal)
    if "--yes" in sys.argv: NONINTERACTIVE[0] = True
    if "--hf-status" in sys.argv: print(json.dumps(hf_status())); return 0
    if "--hf-login" in sys.argv and "--token-stdin" in sys.argv:
        r = hf_login_stdin(); print(json.dumps(r)); return 0 if r.get("ok") else 1
    if "--hf-logout" in sys.argv and "--json" in sys.argv:
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()): hf_logout()
        print(json.dumps({"ok": True, "signed_in": hf_status()["signed_in"]})); return 0
    if "--hf-login" in sys.argv: return hf_login()
    if "--hf-logout" in sys.argv: return hf_logout()
    if "--images" in sys.argv:
        v = (sys.argv + [""])[sys.argv.index("--images") + 1]
        if v not in ("on", "off"): print("llm-launch --images on | off"); return 1
        st = load_state(); st["images"] = v == "on"; save_state(st)
        print("   images: " + ("on -- a model with an image file next to it loads it (asked: on the CPU or the GPU)" if v == "on" else
                               "off -- models start without their image file (text only)") + ", from the next start"); return 0
    if "--kit-status" in sys.argv:
        print(json.dumps(kit_status(fetch="--fetch" in sys.argv))); return 0
    if "--downloads-json" in sys.argv:
        print(json.dumps(downloads_json())); return 0
    if "--get" in sys.argv:
        r = queue_one((sys.argv + [""])[sys.argv.index("--get") + 1]); print(json.dumps(r)); return 0 if "queued" in r else 1
    if "--results" in sys.argv:
        print(f"{B}Measured on this machine{N} (llm-tune):"); print("\n".join(results_table())); return 0
    if "--inventory" in sys.argv:
        return inventory(load_state())
    if "--ram" in sys.argv:
        st = load_state(); b = ask_ram_budget(st, again=True)
        if b: print(f"   models that run partly from system RAM may use {gib(b)} at most")
        return 0
    if "--keep-free" in sys.argv:
        v = (sys.argv + [""])[sys.argv.index("--keep-free") + 1]
        if v not in ("on", "off"): print("llm-launch --keep-free on | off"); return 1
        st = load_state(); st["keep_free"] = v == "on"; save_state(st)
        print(f"   {gib(KEEP_FREE_MIB)} of RAM kept free for other programs while a model on PolyStrata runs, from the next start (it"
              f" writes more slowly; the dashboard's \"Tune this laptop\" measures each setup's speed with it on)" if v == "on" else
              "   off: a model on PolyStrata takes the RAM free when it starts (open your programs first), from the next start"); return 0
    if "--edge-check" in sys.argv:
        v = (sys.argv + [""])[sys.argv.index("--edge-check") + 1]
        if v not in ("on", "off"): print("llm-launch --edge-check on | off"); return 1
        st = load_state(); st["edge_check"] = v == "on"; save_state(st)
        print("   the last question about missed edge cases after a change is " + ("on" if v == "on" else "off") + " from the next start"); return 0
    if "--qwen4-table" in sys.argv: return upgrade_qwen4_table()
    if "--update-part" in sys.argv:
        return update_part((sys.argv + [""])[sys.argv.index("--update-part") + 1])
    if "--delete-obsolete" in sys.argv:
        st = load_state(); n = offer_delete_obsolete(st, ask_first=False)
        if not obsolete_files(st) and not n: print("   no obsolete model files here")
        return 0
    if "--improve-check" in sys.argv:
        v = (sys.argv + [""])[sys.argv.index("--improve-check") + 1]
        if v not in ("on", "off"): print("llm-launch --improve-check on | off"); return 1
        st = load_state(); st["improve_check"] = v == "on"; save_state(st)
        print("   the closing question about easy improvements to propose is " + ("on" if v == "on" else "off") + " from the next start"); return 0
    if "--sidebar" in sys.argv:
        v = (sys.argv + [""])[sys.argv.index("--sidebar") + 1]
        if v not in ("on", "off"): print("llm-launch --sidebar on | off"); return 1
        st = load_state(); st["sidebar"] = v == "on"; save_state(st)
        print("   the task list in opencode's sidebar is " + ("on" if v == "on" else "off (opencode's own Todo panel is back)") + " from the next start"); return 0
    if "--thinking" in sys.argv:                   # used for this start and kept as the default; the launch goes on
        name = thinking_level((sys.argv + [""])[sys.argv.index("--thinking") + 1])
        if not name: print("llm-launch --thinking " + " | ".join(n for n, _, _ in THINKING)); return 1
        st = load_state(); st["thinking"] = name; save_state(st)
        print(f"   thinking for Inkling 2 Mini: {thinking_label(name)}, from this start on (the question pre-selects it)")
    if "--add-dir" in sys.argv:
        st = load_state()
        return 0 if add_dir(st, sys.argv[sys.argv.index("--add-dir") + 1]) else 1
    if "--fetch-plugins" in sys.argv:
        kit = load_kit(); got = fetch_plugins(kit)
        if kit.get("sidebar"): got.append((kit["sidebar"], plugin_path(kit["sidebar"])))
        for p, path in got: print(f"   {p['name']}: " + (path if path else f"{R}missing{N}"))
        return 0 if all(path for _, path in got) else 1
    if "--downloads" in sys.argv:
        print(f"{B}Downloads and tuning{N}" + (" (running)" if worker_alive() else "") + ":"); print("\n".join(queue_lines())); return 0
    if "--queue-worker" in sys.argv:
        q = load_queue()
        if not q.get("downloads") or worker_alive(q): return 0
        run_queue(q); return 0
    updated = post_update()                        # only right after an update restarted this script
    if "--update" in sys.argv:
        if not updated: update()                   # (restarts this script when it updated)
        return 0
    if sys.stdin.isatty() and "--no-update" not in sys.argv:
        changes = updates_waiting()
        if changes: update(ask_first=True, changes=changes); print()
        elif changes is None and kit_is_clone(): print(f"{D}(could not check GitHub for kit updates){N}")
    if "--download" in sys.argv:
        st = load_state()
        download(st); return 0
    if "--check-models" in sys.argv:
        st = load_state(); reset_startup_answers(st); startup_check(st); return 0
    if "--attach" in sys.argv:
        if not opencode_bin(): print(f"{R}opencode is not installed (bash setup.sh installs it).{N}"); return 1
        port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else attach_port()
        return attach(port, plain=True if "--plain" in sys.argv else False if "--driver" in sys.argv else None)
    whatsnew_once()                                  # how to start, once per version of WHATSNEW.md (a terminal start only)
    if sys.stdin.isatty() and not NONINTERACTIVE[0]:  # 12-08: a part left old (a kit pulled without its update step) is
        check_setup()                                # brought up to date at a start too (asked; nothing when all is current)
    dash = dashboard_dir()
    if not dash and "--menu" not in sys.argv and not NONINTERACTIVE[0] and sys.stdin.isatty() and os.path.isfile(LMDASH_SCRIPT):
        dash = offer_dashboard()                     # the first start after this update: the dashboard is not there yet
    if dash and "--menu" not in sys.argv and not NONINTERACTIVE[0]:
        return run_dashboard(dash)
    st = load_state()
    st.pop("_tried", None)
    server = find_server(st)
    if not opencode_bin():
        print(f"{R}opencode is not installed (bash setup.sh installs it).{N}"); sys.exit(1)
    if not check_opencode_config(): return 1
    if sys.stdin.isatty():
        import atexit
        session_mark(); atexit.register(session_unmark)       # no tune starts while this launcher is open
        stop_running_tune()
        startup_check(st)
        offer_delete_obsolete(st)                    # 12-08: Ornith is obsolete: offered once per set of files, no by default
        offer_new_downloads(st)
    model = pick_model(st)
    exl = model.get("engine") == "exl3"
    poly = engine_of(model) == "polystrata"
    while True:
        c = choose_exl3(st, model) if exl else choose_poly(st, model) if poly else choose(st, model)
        sid = the_setup(st)
        mode = choose_mode(st)
        sid = usable_setup(sid, mode=mode)
        port = DEFAULT_PORT
        while not port_free(port): port += 1
        log = os.path.join(LOG_DIR, f"{'tabbyapi' if exl else 'polystrata' if poly else 'llama-server'}-{time.strftime('%Y%m%d-%H%M%S')}.log")
        mid = model_id(model["name"])
        print(f"\nStarting {'the EXL3 engine (TabbyAPI)' if exl else 'PolyStrata' if poly else 'llama-server'}: {model['name']}, {c['ctx']:,} tokens, "
              + (f"drafting {'on' if c['mtp'] else 'off'}" if poly else f"MTP {'on' if c['mtp'] else 'off'}")
              + (f", images on the {'GPU' if c['proj_gpu'] else 'CPU'}" if c["proj"] else "")
              + (f", thinking {thinking_label(c['thinking'])}" if c.get("thinking") else "") + f" (port {port})")
        if exl: p, argv = start_exl3(model, c, port, log)
        elif poly:
            p, argv = start_poly(model, c, port, log)
            if p is None: sys.exit(1)
        else: p, argv = start_server(server, model, c["ctx"], c["mtp"], c["draft_n"], c["proj"], c["proj_gpu"], port, log, kv=c.get("kv"))
        RUNNING[0] = p
        st.setdefault("_tried", {})[f"{model['name']}|{c.get('ctx_key', c['key'])}"] = c["ctx"]      # proposed again on a retry in this run
        up = server_up(p, port, c, exl, poly)
        if up == "no-gpu":                       # PolyStrata loaded the model without the GPU: stop, never run it on the CPU
            stop_server(p); sys.exit(1)
        ok = up == "ok"
        if not ok:
            stop_server(p)
            if c["mtp"]: st.setdefault("_mtp_failed", {})[model["name"]] = True
            if not exl and not poly and c.get("kv") == KV_DEFAULT: st.setdefault("_kv_failed", {})[model["name"]] = True
            if exl: explain_exl3_failure(log, c)
            elif poly: explain_poly_failure(log, c)
            else: explain_failure(log, c["mtp"], c["proj"], c["proj_gpu"], model, c.get("kv"))
            if yes("\nTry again with different settings?", default=True): continue
            sys.exit(1)
        print("   ready.")
        st.pop("_tried", None); st.pop("_mtp_failed", None); st.pop("_kv_failed", None)      # it worked: remember these settings
        mem = st.setdefault("models", {}).setdefault(model["name"], {})
        mem["mtp"] = mem["draft"] = c["mtp"]; mem["images_gpu"] = c["proj_gpu"]; mem.setdefault("ctx", {})[c.get("ctx_key", c["key"])] = c["ctx"]
        save_state(st)
        prov = update_opencode_config(mid, f"{model['name']} ({c['ctx'] // 1000}k)", c["ctx"], port)
        env = opencode_env(session_config(prov, sid, mode), sidebar_config(st))
        print(f"Starting opencode with {PROVIDER}/{mid} in {os.getcwd()}  {D}(server log: {log}){N}")
        print(f"   opencode setup: {setup_label(sid, mode)}  {D}(kit.json){N}\n")
        time.sleep(1)
        try:
            rc = subprocess.call([opencode_bin(), "-m", f"{PROVIDER}/{mid}"], env=env)
        except KeyboardInterrupt:
            rc = 130
        died = p.poll() is not None
        if died:
            print(f"\n{R}The model server stopped while opencode was running.{N}")
            if exl: explain_exl3_failure(log, c)
            elif poly: explain_poly_failure(log, c)
            else: explain_failure(log, c["mtp"], c["proj"], c["proj_gpu"], model, c.get("kv"))
        else:
            if yes("\nStop the model server?", default=True): stop_server(p)
            else: print(f"   It keeps running on port {port} (pid {p.pid}); stop it with: kill {p.pid}")
        return rc



if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print(); sys.exit(130)
