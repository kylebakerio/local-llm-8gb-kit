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
    python3 llm-launch.py --inventory      find the models this kit tested anywhere in your home folder, say what is known
                                           about each, and add their folders to the search path (setup.sh runs this)
    python3 llm-launch.py --attach [--port 8080]
                                     a model server is already running (e.g. started from LL-Dash): just open opencode on
                                     it, with the same opencode setup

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
not (never f16). A mixture-of-experts model bigger than the card (Gemma 4 26B-A4B, Qwen 3.6 /
Ornith 1.5 35B-A3B) keeps the experts of its first layers in system RAM (-ot ...=CPU), the layout that was tested.
opencode gets the plugins and settings kit.json names, for these sessions only. Today (kit.json "setups"):
  - task driver (the default): the v1.2 system prompt in place of opencode's own instructions (plugins/system-prompt.js +
    prompts/v1-2.md; your project's AGENTS.md is kept) with opencode-task-driver 0.4.1 in focus mode (a request with
    several problems is split into tasks, worked one at a time; it handles the turn after a summary). In plan-first and
    interactive mode the driver is 0.4.2 with only its handling of typed answers on (0.4.1 takes an answer for a new
    request); otherwise it does what 0.4.1 does.
  - standard (the lighter setup, asked at each start): the v1.2 prompt, "Continue with the task." after a summary, and
    two parts of the compaction-anchor plugin: after a summary, the original request word for word and a task checklist.
  - both also get plugins/interaction-mode.js: the launcher asks at each start how the agent should work: autonomous
    (the tested mode and the default: the prompt exactly as tested), plan first (it asks its questions up front, then
    works on its own; untested) or interactive (it asks its questions up front and as they come up; untested).
    /autonomous, /plan-first and /interactive switch it inside opencode.
A newer tested setup arrives as a kit update (--update).
EXL3 models (experimental): a folder whose config.json says quant_method "exl3" runs on TabbyAPI + exllamav3 instead
(install-exl3.sh installs them into ~/exl3); the launcher writes TabbyAPI's config.yml with the lab's settings.
Inkling 2 Mini runs on mainline llama.cpp (install-mainline.sh, into ~/llama-mainline; it needs glibc 2.38, Pop!_OS 24.04
or newer), with its DSpark draft model next to it as the draft (draft-dspark).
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
PLUGIN_DIR = os.path.join(STATE_DIR, "plugins")    # downloaded plugins (checked by sha256)
SETUP_VERSION_FILE = os.path.join(STATE_DIR, "setup_version")   # the kit.json setup_version setup.sh last ran for
LOG_DIR = os.path.join(HOME, ".cache", "llm-launch")
OC_CONFIG = os.path.join(HOME, ".config", "opencode", "opencode.json")
PROVIDER = "llama-local"
KV = "q4_0"                 # K/V cache type used in every tested number below (the keys of those measurements)
# Kyle 11-27: never an f16 K/V cache on the kit's laptop. q8_0 by default; q4_0 only where q8_0 does not hold the context the
# kit gives the model (the tested or measured one; a smaller context typed at the launcher gets q8_0 where it holds). Dense models:
# the cache type follows the context (q8_0 up to what it holds, q4_0 above). Mixture-of-experts models: q8_0 when its
# layout fits the RAM budget (their cache is small: q8_0 costs a few expert layers in RAM, not context).
KV_DEFAULT = "q8_0"
VRAM_FIT_MIB = 7800         # GPU memory a model may fill on the 8 GB card, for the q8_0 estimate below (8 GB less the driver's part)
DEFAULT_PORT = 8080

# Tested on an RTX 3060 held to exactly what an 8 GB RTX 3070 Laptop offers (8192 MiB minus the driver's reservation
# minus a 200 MiB safety margin, with nothing else on the card), PrismML llama.cpp prism-b12178, q4_0 K/V: the largest
# context that loaded AND survived a prompt filling it to 97%. Keyed by file name. "mtp_on" is None when MTP does not fit
# usefully; "mib_per_1k" (VRAM per 1,000 tokens of context) is used to shrink the suggestion when images go on the GPU.
RECOMMENDED = {
    # suggested = the largest context that left >= 64 MiB spare under the cap (llama.cpp allocates a little more during a
    # session -- CUDA graphs for new shapes -- and a model filled to the last MiB crashed that way in testing). The absolute
    # maxima measured are in the comments.
    "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf":      {"mtp_off": 88064, "mib_per_1k": 18.55},                  # max 90112
    "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf":  {"mtp_off": 88064, "mtp_on": 41984, "mib_per_1k": 18.55}, # max 90112 / 44032
    "Ornith-1.5-9B-Q4_K_M.gguf":               {"mtp_off": 249856, "mtp_on": 180224, "mib_per_1k": 9.77}, # max 254976 / 185344
    # used_mib: the GPU memory these used at that context (q4_0), where the model's own maximum, not the card, set the
    # context: the q8_0 estimate adds the bigger cache to it
    "Ternary-Bonsai-2-9B-PTQ1_0.gguf":         {"mtp_off": 262144, "mib_per_1k": 9.77, "used_mib": {"mtp_off": 4710}},   # the model's own max; 4.6 GB used
    "Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf": {"mtp_off": 262144, "mtp_on": 262144, "mib_per_1k": 11.8,
                                                "used_mib": {"mtp_off": 5120, "mtp_on": 6042}},                         # 5.0 / 5.9 GB used
    # not measured, inferred: the same Bonsai 2 9B weights, packed between the tested PTQ1_0 (4.6 GB used at 262k) and the
    # PQ2_0-MTP file (5.0 GB used at 262k with MTP off), so 262k leaves ~3 GB spare on an 8 GB card
    "Ternary-Bonsai-2-9B-PQ2_0.gguf":          {"mtp_off": 262144, "mib_per_1k": 9.77, "inferred": True},
    "Ternary-Bonsai-2-9B-Q2_0.gguf":           {"mtp_off": 262144, "mib_per_1k": 9.77, "inferred": True},
    # (Bonsai 2 27B was measured too, and dropped 11-25: Bonsai 2.5 27B does as well and adds images and MTP)
    # not measured, inferred: the uncensored edit of Bonsai 2.5 27B (kelsey1337's MTP repack), the same size and tensor
    # layout as the stock -mtp file, so the same numbers
    "Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0-mtp.gguf": {"mtp_off": 88064, "mtp_on": 41984, "mib_per_1k": 18.55, "inferred": True},
    # Mixture-of-experts models bigger than the card: the experts (blk.N.ffn_*_exps) of layers 0 .. cpu_layers-1 stay in
    # system RAM (-ot ...=CPU, read through mmap); the rest of the model and the K/V cache are on the GPU. Measured on the
    # test GPU at 88,064 tokens with MTP off: Gemma 4 26B-A4B 7,418 MiB peak (experts of layers 0-19 in RAM), Qwen 3.6 /
    # Ornith 1.5 35B-A3B 7,218 MiB (layers 0-24), all three under the 8 GB cap. Their K/V cache is small (about 5.5 MiB
    # per 1,000 tokens), so a smaller context frees little: the MTP heads' memory (measured: Qwen 1,126 MiB, Ornith
    # 720 MiB) is made room for by moving more layers' experts to RAM instead (Qwen layers 25-26: 634 MiB, Ornith layer
    # 25: 340 MiB). That MTP-on layout is "estimated" (worked out from the measured numbers, not run under the 8 GB cap):
    # llm-tune --fit measures it on this machine.
    # Every number above is with the q4_0 K/V cache. With q8_0 (the higher-quality cache, the default for these models when
    # the RAM budget allows it) the cache takes 8.5 / 4.5 as much: the layout then moves the experts of enough further
    # layers to RAM to make room for the difference at that context (kv_layers_extra), "estimated" until llm-tune measures
    # it. layer_mib: each layer's experts in MiB, in layer order (from the pinned files' headers); kv_mib_per_1k: the q4_0
    # cache per 1,000 tokens; embd_mib: the token embeddings (in RAM too).
    "gemma-4-26B-A4B-it-UD-IQ4_XS.gguf":  {"mtp_off": 88064, "cpu_layers": {"mtp_off": 20}, "kv_mib_per_1k": 5.5,
                                           "layer_mib": [344.1] * 29 + [514.3], "embd_mib": 748.0},
    "Qwen_Qwen3.6-35B-A3B-IQ3_XXS.gguf":  {"mtp_off": 88064, "mtp_on": 88064, "cpu_layers": {"mtp_off": 25, "mtp_on": 27},
                                           "estimated": ["mtp_on"], "kv_mib_per_1k": 5.5, "layer_mib": [340.0] * 5 + [294.0, 294.0, 340.0] * 10 + [340.0] * 5,
                                           "embd_mib": 208.4},
    "Ornith-1.5-35B-A3B-IQ3_XXS.gguf":    {"mtp_off": 88064, "mtp_on": 88064, "cpu_layers": {"mtp_off": 25, "mtp_on": 26},
                                           "estimated": ["mtp_on"], "kv_mib_per_1k": 5.5, "layer_mib": [340.0] * 5 + [294.0, 294.0, 340.0] * 10 + [340.0] * 5,
                                           "embd_mib": 208.4},
    # Inkling 2 Mini (Thinking Machines, Apache-2.0; 26.2B in all, 3.4B active): runs on mainline llama.cpp only (ENGINES),
    # 24 stored layers whose middle twelve (6-17, RECOMMENDED "loop") run three times for each token, so the experts of
    # the layers outside the loop go to RAM first. Not measured on an 8 GB card: each layout is ESTIMATED from the pinned
    # files' headers with a rule that gives back the measured Qwen 3.6 (25 layers) and Gemma 4 (20) layouts: the GPU part
    # (all but the experts in RAM and the token embeddings) + the q4_0 cache at 88,064 tokens (9 MiB per 1,000: 8 of its
    # 48 passes keep the whole context, the rest a 1,024-token window) + 800 MiB of working memory + 800 MiB for the
    # DSpark draft model when it is on, within 7,500 MiB. llm-tune --fit finds the layout itself (fit_layout).
    "Inkling-2-Mini-UD-Q2_K_XL.gguf": {"mtp_off": 88064, "mtp_on": 88064, "cpu_layers": {"mtp_off": 9, "mtp_on": 12}, "estimated": ["mtp_off", "mtp_on"],
                                       "kv_mib_per_1k": 9.0, "loop": [6, 18], "family": "Inkling-2-Mini", "rank": 2, "embd_mib": 234.7,
                                       "layer_mib": [217.7, 217.7, 217.7, 217.7, 217.7, 349.3, 217.7, 349.3, 369.6, 389.8, 369.6, 389.8, 258.2, 258.2, 258.2, 389.8, 389.8, 389.8, 389.8, 389.8, 379.7, 298.7, 298.7, 298.7]},
    "Inkling-2-Mini-UD-Q3_K_XL.gguf": {"mtp_off": 88064, "mtp_on": 88064, "cpu_layers": {"mtp_off": 15, "mtp_on": 17}, "estimated": ["mtp_off", "mtp_on"],
                                       "kv_mib_per_1k": 9.0, "loop": [6, 18], "family": "Inkling-2-Mini", "rank": 3, "embd_mib": 303.7,
                                       "layer_mib": [369.6, 389.8, 389.8, 389.8, 430.3, 546.8, 546.8, 546.8, 546.8, 546.8, 546.8, 546.8, 430.3, 546.8, 546.8, 546.8, 546.8, 546.8, 430.3, 460.7, 460.7, 460.7, 430.3, 430.3]},
    "Inkling-2-Mini-UD-Q4_K_XL.gguf": {"mtp_off": 88064, "mtp_on": 88064, "cpu_layers": {"mtp_off": 16, "mtp_on": 18}, "estimated": ["mtp_off", "mtp_on"],
                                       "kv_mib_per_1k": 9.0, "loop": [6, 18], "family": "Inkling-2-Mini", "rank": 4, "embd_mib": 469.3,
                                       "layer_mib": [546.8] * 20 + [1032.8] * 4},
}
# the files the numbers above were measured with, per model (shown when a different file of that model is found)
TESTED_FILES = {"Ternary-Bonsai-2.5-27B": "PTQ1_0 (or PTQ1_0-mtp)", "Ternary-Bonsai-2-9B": "PTQ1_0 or PQ2_0-MTP-Q8_0",
                "Ornith-1.5-9B": "Q4_K_M", "Ornith-1.5-35B-A3B": "IQ3_XXS (bartowski)", "Qwen_Qwen3.6-35B-A3B": "IQ3_XXS (bartowski)",
                "gemma-4-26B-A4B-it": "UD-IQ4_XS (unsloth)", "Qwen3.8-27B": "UD-IQ1_S or UD-IQ1_M (unsloth; being tested)",
                "Inkling-2-Mini": "UD-Q3_K_XL (unsloth, the mainline layout; being tested)"}
# files being tested for 8 GB that have no numbers yet: you choose their context, llm-tune --fit measures them
BEING_TESTED = {"Qwen3.8-27B-UD-IQ1_S.gguf", "Qwen3.8-27B-UD-IQ1_M.gguf"}
# Each model's own recommended sampling (thinking mode; Ornith: its "precise coding" set), from the model cards and the
# GGUF files' general.sampling keys, as llama-server flags: always all five (temperature, top-p, top-k, min-p, presence
# penalty) and never greedy (Kyle 11-27). Each GGUF's own general.sampling values win where the file has them (the
# Bonsai 2.5 27B files, stock and uncensored, say min-p 0.05; the earlier tests ran it with 0); 0 only where no maker
# gives a value (min-p for Qwen 3.6, Gemma 4, Qwen3.8-27B: their tests ran with llama.cpp's own default, 0.05). Ornith
# keeps its card's "precise coding" temperature 0.6 (its 35B-A3B file says 1.0) until the lab's temperature test.
# tests/test_kit.py holds the values read from the pinned files' headers. A file not listed gets its GGUF's values.
SAMPLING = {
    "Ternary-Bonsai-2.5-27B": "--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.05 --presence-penalty 0",           # its GGUF's general.sampling
    "Ternary-Bonsai-2-27B": "--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.05 --presence-penalty 0",
    "Ternary-Bonsai-2-9B": "--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 1.0 --repeat-penalty 1.0 --repeat-last-n 64",
    "Ornith-1.5": "--temp 0.6 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0",
    "Qwen_Qwen3.6-35B-A3B": "--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0",   # its generation_config
    "gemma-4-26B-A4B-it": "--temp 1.0 --top-p 0.95 --top-k 64 --min-p 0 --presence-penalty 0",     # Google's card
    "Qwen3.8-27B": "--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0",            # its generation_config (also in unsloth's GGUF)
    "Inkling-2-Mini": "--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0 --presence-penalty 0",           # generation_config: temperature 1.0 only; no truncation
}
# llama.cpp's own sampling defaults, passed explicitly for a file that says nothing about its makers' sampling
ENGINE_SAMPLING = {"temp": 0.8, "top_p": 0.95, "top_k": 40, "min_p": 0.05}
# MTP draft length: PrismML's preset for Bonsai 2.5 27B; 1 for the 35B-A3B models (fastest with their experts in RAM:
# Qwen wrote 39 t/s at 1 vs 32 at 2, Ornith 40 vs 29); 2 for the rest
DRAFT_N = {"Ternary-Bonsai-2.5-27B": 3, "Qwen_Qwen3.6-35B-A3B": 1, "Ornith-1.5-35B-A3B": 1,
           "Inkling-2-Mini": 3}          # DSpark: the mainline build's default and its docs' Inkling example
# MTP heads that come as a separate file instead of inside the model file: unsloth's Qwen3.8-27B GGUFs ship one head,
# MTP/mtp-Qwen3.8-27B-Q4_0.gguf, for every packing of the model (its own file holds no MTP layer). llama-server loads it
# as the draft model of draft-mtp (-md FILE --spec-type draft-mtp; PrismML's build reads a file without the trunk layers
# as MTP-only). Model file name prefix -> the head's path relative to the model's folder.
# Inkling 2 Mini's draft model is a DSpark file next to it (the mainline format: unsloth's root file at the pinned
# revision; the older 402 MB file is refused by its size), run as draft-dspark, and on by default like the built-in heads
# (Kyle 11-27: drafting is on wherever there is a draft file; it never changes what the model writes).
MTP_HEADS = {"Qwen3.8-27B-": "MTP/mtp-Qwen3.8-27B-Q4_0.gguf", "Inkling-2-Mini-": "dspark-Inkling-2-Mini-Q8_0.gguf"}
DRAFT_SPEC = {"Inkling-2-Mini-": "draft-dspark"}          # the --spec-type of a separate head (else draft-mtp)
DRAFT_ON = {"Inkling-2-Mini-"}                            # separate heads on by default (the others: off until llm-tune measured)
CACHE_RAM_MIB = 2048      # LLAMA_ARG_CACHE_RAM: llama.cpp's prompt cache in system RAM (every tested run used 2048)
RAM_ANON_MIB = 1024       # the server's own working memory in system RAM, besides the weights it maps (0.6-1.0 GiB measured)
RAM_HEADROOM_MIB = 1024   # system RAM to leave free besides the server: opencode and the desktop
# The RAM budget (mixture-of-experts models only; asked once, kept in state.json as ram_budget_mib, changed with --ram):
# how much system RAM the model server may use in all (its weights in RAM, its working memory, the prompt cache). The
# suggestion leaves RAM_LEAVE_MIB (at least; a fifth of the RAM on a bigger machine) for the desktop, opencode and a
# browser; on 16 GB that admits every tested layout. What the budget leaves after the weights and working memory goes to
# the prompt cache, between CACHE_MIN_MIB and CACHE_MAX_MIB: more RAM, faster reuse of earlier prompts.
RAM_LEAVE_MIB = 3584
CACHE_MIN_MIB, CACHE_MAX_MIB = 512, 4096
# K/V cache types offered for mixture-of-experts models, higher quality first (their cache is small, so q8_0 costs a few
# expert layers in RAM rather than context); dense models keep the tested q4_0
KV_TYPES = ("q8_0", "q4_0")
KV_BITS = {"q8_0": 8.5, "q4_0": 4.5}
DISK_MARGIN = 5 * 10**9   # free disk to keep after a download
# models worth having, for the download menu: each pinned to a repository revision, every file checked by its sha256
# (files: name, bytes, sha256; the first is the model, then its image projector if any). new: offered once after a kit
# update brings it.
HF = "https://huggingface.co"
DOWNLOADS = [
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
    {"label": "Gemma 4 26B-A4B UD-IQ4_XS (experts in RAM; being tested)", "repo": "unsloth/gemma-4-26B-A4B-it-GGUF",
     "rev": "c099eb48e663fd284577b04978a94ffccb261841", "new": "2026-11-26",
     "files": [("gemma-4-26B-A4B-it-UD-IQ4_XS.gguf", 13597177568, "babd1e389d386352f71600765d37390f7dc993fbfad6725caccf996ffe34aecf")]},
    {"label": "Qwen 3.6 35B-A3B IQ3_XXS (experts in RAM, MTP; being tested)", "repo": "bartowski/Qwen_Qwen3.6-35B-A3B-GGUF",
     "rev": "5c2410d71524f4f72b023ce8daf7a80528226d5f", "new": "2026-11-26",
     "files": [("Qwen_Qwen3.6-35B-A3B-IQ3_XXS.gguf", 15761446528, "4eb30af2df0dde76fe8d0a60f0e88f285ee668dcb1b8da892ee5c13dd6b00399")]},
    {"label": "Ornith 1.5 35B-A3B IQ3_XXS (experts in RAM, MTP; being tested)", "repo": "bartowski/Ornith-1.5-35B-A3B-GGUF",
     "rev": "64b0493d34a5ca4c1b4ad67bb99b41d74b4f07d6", "new": "2026-11-26",
     "files": [("Ornith-1.5-35B-A3B-IQ3_XXS.gguf", 15340447392, "8918ccb9ee29abe3875efec0c3e86f0e35ef0b8a03e3f0e1c422869859a518d0")]},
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
    # Inkling 2 Mini (needs the mainline llama.cpp engine): unsloth's files at the revision whose root files are in the
    # mainline layout (inkling2_loop; the same as its Mainline_Support/*.gguf_file) and whose root DSpark draft model is in
    # the format merged mainline reads (has_markov_context). Three sizes: the menu recommends the biggest that fits the
    # RAM budget (UD-Q3_K_XL on 16 GB), and only that one is offered when new.
    {"label": "Inkling 2 Mini UD-Q2_K_XL + its DSpark draft model (experts in RAM; mainline engine; being tested)", "repo": "unsloth/Inkling-2-Mini-GGUF",
     "rev": "8078d149286eec7193795413b9e0643da6d11fa1", "new": "2026-11-27", "needs": "mainline",
     "files": [("Inkling-2-Mini-UD-Q2_K_XL.gguf", 9138716608, "b42841608ea380ddde5a3f1125081357128a3c71b80d006246de4e31292fc6c1"),
               ("dspark-Inkling-2-Mini-Q8_0.gguf", 503889952, "3da00cf7c31bbe5662b3c0d373ecf782d74d32ef43990acc158ce60c2add72e0")]},
    {"label": "Inkling 2 Mini UD-Q3_K_XL + its DSpark draft model (experts in RAM; mainline engine; being tested)", "repo": "unsloth/Inkling-2-Mini-GGUF",
     "rev": "8078d149286eec7193795413b9e0643da6d11fa1", "new": "2026-11-27", "needs": "mainline",
     "files": [("Inkling-2-Mini-UD-Q3_K_XL.gguf", 13631779296, "e2d03e8c92ac21cff0e3309b95f40dfd27d1825184f0d2bc09db249797273639"),
               ("dspark-Inkling-2-Mini-Q8_0.gguf", 503889952, "3da00cf7c31bbe5662b3c0d373ecf782d74d32ef43990acc158ce60c2add72e0")]},
    {"label": "Inkling 2 Mini UD-Q4_K_XL + its DSpark draft model (experts in RAM; mainline engine; being tested)", "repo": "unsloth/Inkling-2-Mini-GGUF",
     "rev": "8078d149286eec7193795413b9e0643da6d11fa1", "new": "2026-11-27", "needs": "mainline",
     "files": [("Inkling-2-Mini-UD-Q4_K_XL.gguf", 17629760736, "e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3"),
               ("dspark-Inkling-2-Mini-Q8_0.gguf", 503889952, "3da00cf7c31bbe5662b3c0d373ecf782d74d32ef43990acc158ce60c2add72e0")]},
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
    {"label": "Ornith 1.5 9B Q4_K_M", "repo": "ornith-ai/Ornith-1.5-9B-GGUF", "rev": "abdd624b12ebf020b767fff532ff44fe552b28c3",
     "files": [("Ornith-1.5-9B-Q4_K_M.gguf", 5780090816, "70c112196e0b7023803c9762752e46d29e612a92c83f995bc3ba1ceb07e8fab6")]},
    {"label": "Bonsai 2 9B PQ2_0 with the MTP head + image file", "repo": "prism-ml/Ternary-Bonsai-2-9B-gguf",
     "rev": "82265ccc78ddaac4700286a35e9badcc32376dd9",
     "files": [("Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf", 2675410720, "c79fcdfaf6b7bf47089b50dadcfd11f9ce7d3e96adf3bbefde7912e5ef69e22b"),
               ("Ternary-Bonsai-2-9B-mmproj-Q8_0.gguf", 624229664, "e0cb6f6988cea323ef798cd77d019bbb819af75582f034eaab0e7232314953db")]},
]
# EXL3 (EXPERIMENTAL, still being tested): EXL3 models run on TabbyAPI + exllamav3, installed by install-exl3.sh into
# ~/exl3. A folder is an EXL3 model when its config.json says quant_method "exl3"; the tested ones are told apart by their
# first weights file (name:size). K/V cache 4-bit (cache_mode 4,4), MTP draft 2 tokens, prompt chunks of 2,048 (the lab's
# settings). Measured by the lab (RTX 4090 Laptop, 11-26, engine VRAM per process): 1.75 bpw at 81,920 tokens peaked at
# 8,470 MiB with MTP off, K/V 4,4 takes 18.06 KiB per token, and the MTP head (draft 2) 390 MiB more; so it fits 8 GB at
# about 57,344 tokens with MTP off (the lab's figure, chunk 2048; ~70k with chunk 512) and 34,816 with MTP on (57,344
# minus the head's 390 MiB). MTP is on by default (writing 21.9 vs 16.8 t/s). 2.00 bpw is not offered: it fits 8 GB only
# at about 6k tokens. The 8-bit cache (8,8: the default where it holds the context, as q8_0 for llama.cpp) takes 8.5 / 4.5
# as much per token: ctx8 is the share of those contexts it leaves (estimated; the lab measured 4,4 only). Sampling: the
# model's generation_config values, written into TabbyAPI's model sampling section with min-p 0 and presence penalty 0.
EXL3_HOME = os.environ.get("EXL3_HOME") or os.path.join(HOME, "exl3")
EXL3_CACHE_HI = "8,8"       # the 8-bit cache, the default where it holds the context (never TabbyAPI's own default, FP16)
# a model the kit has no entry for: its generation_config.json's values, else llama.cpp's defaults; always min-p and presence
EXL3_RECOMMENDED = {
    "model-00001-of-00002.safetensors:8587658013": {"label": "Qwen3.8-27B EXL3 1.75 bpw", "ctx": {"mtp_off": 57344, "mtp_on": 34816},
                                                    "ctx8": {"mtp_off": 30208, "mtp_on": 18432},
                                                    "mtp_default": True, "draft_n": 2, "cache_mode": "4,4",
                                                    "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0}},
}
# (the system prompt is prompts/v1-2.md, delivered by plugins/system-prompt.js; kit.json says which plugins a session gets)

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


def ask(prompt, default=None):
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


# ------------------------------------------------------------------ mixture-of-experts layout and system RAM
EXPERTS = re.compile(r"blk\.(\d+)\.ffn_.*_exps")


LAYOUTS = os.path.join(STATE_DIR, "layouts.json")   # the layouts llm-tune chose on this machine (an estimated one it moved)


def load_layouts():
    try:
        with open(LAYOUTS) as f: return json.load(f)
    except (OSError, ValueError): return {}


def layout_key(name, mtp, kv=None):
    return f"{name}|mtp={'on' if mtp else 'off'}" + (f",kv={kv}" if kv and kv != KV else "")


def save_layout(name, mtp, kv, n):
    """llm-tune keeps the layout it found here, so the launcher and its own next run use the same one."""
    t = load_layouts(); t[layout_key(name, mtp, kv)] = int(n)
    os.makedirs(STATE_DIR, exist_ok=True)
    with open(LAYOUTS + ".tmp", "w") as f: json.dump(t, f, indent=1)
    os.replace(LAYOUTS + ".tmp", LAYOUTS)


def ram_order(name):
    """The order in which layers' experts go to system RAM: layer order (the tested layouts), or for a model whose middle
    layers run several times for each token (RECOMMENDED "loop": [start, end), Inkling 2 Mini's 6-17, three times),
    the layers outside the loop first: an expert layer in RAM then costs one pass on the CPU, not three."""
    rec = RECOMMENDED.get(name) or {}
    n = len(rec.get("layer_mib") or []) or max((rec.get("cpu_layers") or {}).values() or [0])
    loop = rec.get("loop")
    if not loop: return list(range(n))
    inside = list(range(loop[0], min(loop[1], n)))
    return [i for i in range(n) if i not in inside] + inside


def kv_layers_extra(name, mtp, kv, base):
    """How many more layers (after the first `base` in RAM order) keep their experts in RAM to make room on the GPU for
    a K/V cache bigger than the tested q4_0 one, at the setting's suggested context: 0 when it is q4_0 or unknown."""
    rec = RECOMMENDED.get(name) or {}
    sizes, per1k = rec.get("layer_mib"), rec.get("kv_mib_per_1k")
    if not kv or kv == KV or not sizes or not per1k: return 0
    ctx = rec.get("mtp_on" if mtp else "mtp_off") or rec.get("mtp_off") or 0
    extra = per1k * (KV_BITS.get(kv, KV_BITS[KV]) / KV_BITS[KV] - 1) * ctx / 1000
    order, k, freed = ram_order(name), 0, 0.0
    while freed < extra and base + k < len(order):
        freed += sizes[order[base + k]]; k += 1
    return k


def cpu_layers_for(name, mtp, kv=None):
    """How many layers keep their experts in system RAM for this file, MTP setting and K/V cache type (None: everything
    on the GPU): the layout llm-tune chose on this machine, else the tested (or estimated) one, plus the layers a
    bigger K/V cache needs."""
    base = ((RECOMMENDED.get(name) or {}).get("cpu_layers") or {}).get("mtp_on" if mtp else "mtp_off")
    if base is None: return None
    got = load_layouts().get(layout_key(name, mtp, kv))
    if isinstance(got, int) and got >= 0: return got
    return base + kv_layers_extra(name, mtp, kv, base)


def layout_estimated(name, mtp, kv=None):
    """Whether this layout was worked out rather than measured (an estimated table entry, or a K/V cache other than the
    tested q4_0), and llm-tune has not chosen one here yet."""
    rec = RECOMMENDED.get(name) or {}
    if not rec.get("cpu_layers") or layout_key(name, mtp, kv) in load_layouts(): return False
    return ("mtp_on" if mtp else "mtp_off") in (rec.get("estimated") or []) or bool(kv and kv != KV)


def ram_layers(name, n):
    """The layers whose experts stay in RAM for a layout of n layers (in RAM order), sorted."""
    return sorted(ram_order(name)[:n]) if n else []


def experts_override(layers, name=None):
    """The -ot value that keeps these layers' experts in system RAM (a number n: layers 0 .. n-1, the tested runs' exact
    pattern; with `name`, the first n in that model's RAM order)."""
    if isinstance(layers, int): layers = ram_layers(name, layers) if name else list(range(layers))
    return "blk\\.(" + "|".join(str(i) for i in layers) + ")\\.ffn_.*_exps.*=CPU"


def setting_key(name, mtp, images_gpu, proj=None, kv=None):
    """The key llm-tune saves a measurement under: 'mtp=off,images=cpu', plus ',kv=q8_0' for a K/V cache other than the
    tested q4_0 and ',ram_layers=N' for a mixture-of-experts layout (a different layout is a different measurement)."""
    k = f"mtp={'on' if mtp else 'off'},images={'gpu' if (proj and images_gpu) else 'cpu'}" + (f",kv={kv}" if kv and kv != KV else "")
    n = cpu_layers_for(name, mtp, kv)
    return k + (f",ram_layers={n}" if n else "")


def ram_resident_mib(model, mtp, proj=None, proj_gpu=False, kv=None, n=None):
    """System RAM the model's weights keep while it runs: the experts of the layers kept in RAM (n of them in RAM order;
    None: the layout for these settings), the token embeddings (llama.cpp keeps the input layer on the CPU), and the
    image projector when it runs on the CPU. A file not on disk yet (the download menu): from RECOMMENDED's sizes."""
    t = gguf_tensors(model["path"]) if model.get("path") else {}
    n = (cpu_layers_for(model["name"], mtp, kv) or 0) if n is None else n
    keep = set(ram_layers(model["name"], n))
    if t:
        b = t.get("token_embd.weight", 0)
        for k, s in t.items():
            m = EXPERTS.match(k)
            if m and int(m.group(1)) in keep: b += s
        b /= 2**20
    else:
        rec = RECOMMENDED.get(model["name"]) or {}
        sizes = rec.get("layer_mib") or []
        b = (rec.get("embd_mib") or 0) + sum(sizes[i] for i in keep if i < len(sizes))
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
    """How much system RAM a mixture-of-experts model may use: asked once (again with llm-launch --ram), then kept. Without
    a terminal: the saved answer, else the suggestion (not saved)."""
    have = ram_budget(st)
    if have and not again: return have
    total = meminfo().get("MemTotal")
    sug = have or suggested_budget_mib(total) or 8192
    if not sys.stdin.isatty(): return sug
    print(f"\n{B}System RAM for this model{N}: it runs partly from system RAM. How much of the RAM may it use?")
    print("   More RAM makes it faster, but leaves less for your other programs.")
    if total:
        print(f"   This laptop has {gib(total)}. Suggested: {gib(sug)} (leaves {gib(total - sug)} for the desktop, opencode and a browser).")
    print(f"   {D}You can change it later: llm-launch --ram{N}")
    while True:
        v = ask("RAM for the model, in GB", default=f"{sug / 1024:.1f}").lower().replace("gb", "").replace(",", ".").strip()
        try: mib = int(float(v) * 1024)
        except ValueError: mib = 0
        top = (total - 512) if total else 1 << 20
        if 2048 <= mib <= top: break
        print(f"   Enter a number of GB between 2 and {top / 1024:.1f}, e.g. {sug / 1024:.1f}")
    st["ram_budget_mib"] = mib // 64 * 64; save_state(st)
    return st["ram_budget_mib"]


def moe_plan(model, mtp, kv=None, budget=None, proj=None, proj_gpu=False):
    """A mixture-of-experts model's use of system RAM with these settings, within the RAM budget (MiB): {layers (in RAM),
    resident (its weights in RAM), cache (the prompt cache: what the budget leaves, CACHE_MIN_MIB .. CACHE_MAX_MIB; the
    tested 2048 without a budget), need (all of it), fits (the budget holds it with the smallest cache)}."""
    n = cpu_layers_for(model["name"], mtp, kv)
    resident = round(ram_resident_mib(model, mtp, proj, proj_gpu, kv))
    if budget:
        cache = int(max(CACHE_MIN_MIB, min(CACHE_MAX_MIB, budget - resident - RAM_ANON_MIB)))
        fits = resident + RAM_ANON_MIB + CACHE_MIN_MIB <= budget
    else:
        cache, fits = CACHE_RAM_MIB, True
    return {"layers": n, "resident": resident, "cache": cache, "need": resident + RAM_ANON_MIB + cache, "fits": fits}


def best_kv(model, mtp, budget, proj=None, proj_gpu=False):
    """The highest-quality K/V cache type whose layout fits the RAM budget (q4_0, the smallest, when none does)."""
    return next((k for k in KV_TYPES if moe_plan(model, mtp, k, budget, proj, proj_gpu)["fits"]), KV_TYPES[-1])


def quant_fits(name, budget, path=None):
    """Whether this mixture-of-experts file fits the RAM budget at all: MTP off and the smallest K/V cache (the file's
    size is the bigger quality lever, so the choice between files is made at the lightest settings)."""
    return moe_plan({"name": name, "path": path}, False, KV_TYPES[-1], budget)["fits"]


def quant_advice(name, budget, members):
    """For a file of a model offered in several sizes (RECOMMENDED "family" and "rank", higher = higher quality): '' for
    the highest-quality one that fits the RAM budget (recommended), 'faster, lower quality, not recommended' for a
    smaller one, or 'needs ... more than the ... you allowed' for one that does not fit. members: {file name: path or
    None} of that family to compare with (the files on disk, or the download menu's)."""
    rec = RECOMMENDED.get(name) or {}
    if not rec.get("family") or not budget: return ""
    fam = {n: p for n, p in members.items() if (RECOMMENDED.get(n) or {}).get("family") == rec["family"]}
    fam.setdefault(name, None)
    if not quant_fits(name, budget, fam.get(name)):
        need = moe_plan({"name": name, "path": fam.get(name)}, False, KV_TYPES[-1], budget)
        return f"needs about {gib(need['resident'] + RAM_ANON_MIB + CACHE_MIN_MIB)} of RAM, more than the {gib(budget)} you allowed"
    best = max((n for n, p in fam.items() if quant_fits(n, budget, p)), key=lambda n: RECOMMENDED[n].get("rank", 0))
    return "" if RECOMMENDED[best].get("rank", 0) <= rec.get("rank", 0) else "faster, lower quality, not recommended"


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
    return sorted(found.values(), key=lambda m: m["name"].lower())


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
# A second llama.cpp build, mainline llama.cpp (install-mainline.sh, into ~/llama-mainline), for the models PrismML's
# build cannot run: Inkling 2 Mini (GGUF architecture inkling2_loop / inkling2). Its Linux CUDA release needs glibc 2.38
# and GCC 13's libstdc++ (Ubuntu / Pop!_OS 24.04 or newer); install-mainline.sh checks that first.
MAINLINE_HOME = os.environ.get("LLAMA_MAINLINE_HOME") or os.path.join(HOME, "llama-mainline")
MAINLINE_TAG = "b12774"                                   # llama.cpp v1.1.0 (2026-11-26); install-mainline.sh pins it
MAINLINE_ARCHS = {"inkling2", "inkling2_loop"}
MAINLINE_NAMES = ("Inkling-2-",)
MAINLINE_NEEDS = (f"It needs the mainline llama.cpp engine, which needs a newer system than Pop!_OS 22.04 (glibc 2.38 or newer, as in "
                  f"Pop!_OS 24.04). Install it with:  bash {os.path.join(KIT, 'install-mainline.sh')}")


def engine_of(model):
    """'exl3', 'mainline' (a model only mainline llama.cpp runs: by its file name, or its GGUF architecture), or None
    (PrismML's llama.cpp)."""
    if model.get("engine"): return model["engine"]
    if any(model.get("name", "").startswith(p) for p in MAINLINE_NAMES): return "mainline"
    if model.get("path") and os.path.isfile(model["path"]) and gguf_meta(model["path"]).get("arch") in MAINLINE_ARCHS: return "mainline"
    return None


def mainline_server():
    """The mainline llama-server when install-mainline.sh finished for the pinned build (its INSTALLED stamp), else None."""
    p = os.path.join(MAINLINE_HOME, "llama-server")
    try:
        with open(os.path.join(MAINLINE_HOME, "INSTALLED")) as f: tag = f.read().strip()
    except OSError: return None
    return p if tag == MAINLINE_TAG and os.access(p, os.X_OK) else None


def server_for(model, server):
    """The llama-server for this model: the mainline one for a model only it runs (None when it is not installed)."""
    return mainline_server() if engine_of(model) == "mainline" else server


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


def server_argv(server, model, ctx, mtp, draft_n, proj, proj_gpu, port, cpu_layers=None, kv=None):
    """llama-server's command line for these settings. cpu_layers None: the layout for this file, MTP setting and K/V
    cache type (a mixture-of-experts model keeps the experts of some layers in system RAM). kv None: the tested q4_0."""
    kv = kv or KV
    argv = [server, "-m", model["path"], "-c", str(ctx), "-ngl", "999", "-fa", "on", "-np", "1", "--jinja", "-fit", "off",
            "--cache-type-k", kv, "--cache-type-v", kv, "--host", "127.0.0.1", "--port", str(port)]
    argv += sampling_args(model)
    if mtp:
        head = separate_mtp_head(model)
        spec = next((v for k, v in DRAFT_SPEC.items() if model["name"].startswith(k)), "draft-mtp") if head else "draft-mtp"
        argv += ["--spec-type", spec, "--spec-draft-n-max", str(draft_n), "--spec-draft-p-min", "0", "-ctkd", kv, "-ctvd", kv]
        if head: argv += ["-md", head, "-ngld", "999"]          # a separate head file: the draft model, all on the GPU
    if proj:
        argv += ["--mmproj", proj] + ([] if proj_gpu else ["--no-mmproj-offload"])
    n = cpu_layers_for(model["name"], mtp, kv) if cpu_layers is None else cpu_layers
    if n: argv += ["-ot", experts_override(n, model["name"])]
    return argv


def start_server(server, model, ctx, mtp, draft_n, proj, proj_gpu, port, log, cpu_layers=None, kv=None, cache_mib=None):
    argv = server_argv(server, model, ctx, mtp, draft_n, proj, proj_gpu, port, cpu_layers, kv)
    env = dict(os.environ, LLAMA_ARG_CACHE_RAM=str(cache_mib or CACHE_RAM_MIB), LLAMA_ARG_CTX_CHECKPOINTS="4",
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
    if engine == "exl3":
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


def stop_server(p):
    if p is None or p.poll() is not None: return
    try:
        os.killpg(p.pid, signal.SIGTERM); p.wait(20)
    except Exception:
        try: os.killpg(p.pid, signal.SIGKILL)
        except Exception: pass


ERR = re.compile(r"error|failed|out of memory|cudaMalloc|unknown (model )?(type|architecture)|invalid|exception|abort", re.I)


def explain_failure(log, mtp, proj, proj_gpu, model=None, kv=None, cache=None):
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
              f"llama.cpp build (README.md), Inkling 2 needs the mainline one (install-mainline.sh), and a model newer than the build\n"
              f"may need a newer one.\n")
    moe = bool(model and cpu_layers_for(model["name"], mtp, kv))
    if model and not moe and any(EXPERTS.match(k) for k in gguf_tensors(model["path"])) and model["size"] > 7.5e9:
        print(f"{B}This is a mixture-of-experts model bigger than the GPU,{N} and the kit has no tested layout for this file, so all\n"
              f"of it went to the GPU. The tested files of this kind keep part of the model in system RAM: get one with d at the\n"
              f"model menu (README.md, the model list).\n")
    if moe:
        r = ram_check(model, mtp, proj, proj_gpu, kv=kv, cache=cache)
        print(f"{B}This model keeps part of itself in system RAM{N} (about {gib(r['need'])} with the prompt cache; "
              + (f"{gib(r['avail'])} available now)." if r["avail"] is not None else ").")
              + (f"\n   {R}That is not enough:{N} close other programs (a web browser often holds 1-3 GB)." if r["short"] else "")
              + "\n   If the log above just stops without an error, the system most likely ran out of RAM.")
    print(f"{B}If it did not fit in the GPU's memory{N}" + (" (it says out of memory above)" if oom else "") + ", you can:")
    print("   a) use a smaller context")
    if mtp: print("   b) turn MTP off (it needs its own memory on the GPU" + ("; with it off, fewer experts stay in RAM too)" if moe else ")"))
    if proj and proj_gpu: print("   c) process images on the CPU instead of the GPU")
    if moe and kv and kv != KV: print(f"   d) use the {KV} K/V cache (faster, lower quality: fewer experts stay in RAM)")
    elif kv and kv != KV: print(f"   d) the {KV} K/V cache (more context, lower quality): the next try suggests it")
    print("   - and check nothing else is using the GPU:")
    for line in gpu_busy_advice("     "): print(line)
    if moe and layout_estimated(model["name"], mtp, kv):
        print(f"   - with these settings, this model's layout is estimated, not measured: llm-tune --fit measures what fits on this machine")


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
        if on and off: print(f"   {D}For an 8 GB card, from the lab's measurements: about {on:,} tokens with MTP on, {off:,} with it off.{N}")
        default = mem.get("mtp", rec.get("mtp_default", bool(on) and (not off or on >= 0.9 * off)))
        if st.get("_mtp_failed", {}).get(model["name"]):     # it just failed to start with MTP on: suggest it off
            default = False
            print(f"   {D}It did not start with MTP on just now: MTP off leaves more room.{N}")
        mtp = yes("Use MTP?", default=default)
    key = f"engine=exl3,mtp={'on' if mtp else 'off'}"
    suggested = ctxs.get("mtp_on" if mtp else "mtp_off")
    last = st.get("_tried", {}).get(f"{model['name']}|{key}") or mem.get("ctx", {}).get(key)
    native = info.get("native")
    print(f"\n{B}Context{N} (how many tokens the model can keep in view at once).")
    if suggested: print(f"   Worked out from the lab's measurements for an 8 GB card: {suggested:,} (not run on her card yet: if it does not fit, try less)")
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
    kept only if it matches its sha256. None if it cannot be had (no network): the session then runs without it."""
    if p.get("file"):
        path = os.path.join(KIT, p["file"])
        if os.path.isfile(path) and (not p.get("sha256") or _sha256(path) == p["sha256"]): return path
        print(f"{R}   the plugin file {path} is missing or changed{N}"); return None
    dest = os.path.join(PLUGIN_DIR, p.get("save_as") or os.path.basename(p["url"]))
    if _sha256(dest) == p["sha256"]: return dest
    os.makedirs(PLUGIN_DIR, exist_ok=True)
    old = os.path.join(STATE_DIR, os.path.basename(dest))          # where versions before kit.json kept it
    if _sha256(old) == p["sha256"]:
        os.replace(old, dest); return dest
    tmp = dest + ".part"
    try:
        if not quiet: print(f"   downloading the plugin: {p['name']} ...")
        with urllib.request.urlopen(p["url"], timeout=60) as r, open(tmp, "wb") as fh: fh.write(r.read())
        if _sha256(tmp) != p["sha256"]:
            os.remove(tmp); print(f"{R}   the downloaded plugin ({p['name']}) does not match its checksum; not used{N}")
            return None
        os.replace(tmp, dest); return dest
    except Exception as e:
        print(f"{R}   could not download the plugin {p['name']} ({e}){N}")
        return None


def _subst(v):
    """{kit} and {state} in kit.json option values: this kit's folder, ~/.config/llm-launch."""
    if isinstance(v, str): return v.replace("{kit}", KIT).replace("{state}", STATE_DIR)
    if isinstance(v, list): return [_subst(x) for x in v]
    if isinstance(v, dict): return {k: _subst(x) for k, x in v.items()}
    return v


def opencode_env(cfg_content):
    """The environment for the opencode this launcher starts: its session config, and no per-response output cap
    (opencode caps a response at 32,000 tokens unless OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX says more; the model
    entry's output limit is the whole context, as in the tests, so a long answer ends only when the model stops or the
    context is full)."""
    return dict(os.environ, OPENCODE_CONFIG_CONTENT=cfg_content, OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX="1048576")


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


def choose_setup(st, kit=None):
    """Which of kit.json's setups this session uses: the default, or another one the person turns on (each non-default
    setup is a yes / no question with its own description; the answer is remembered as the next default). An answer
    given while another setup was the kit's default no longer counts: a kit update that makes a new setup the default
    reaches everyone, and the question still offers the other one at each start."""
    sets = kit_setups(kit)
    remembered = st.get("setup") if st.get("setup_default") == sets[0]["id"] else None
    cur = setup_of(remembered, kit)
    if len(sets) < 2 or not sys.stdin.isatty(): return cur["id"]
    def keep(sid):
        st["setup"] = sid; st["setup_default"] = sets[0]["id"]; save_state(st); return sid
    print()
    for s in sets[1:]:
        if yes(f"{B}{s.get('ask') or 'Use ' + s.get('name', s['id'])}{N}", default=cur["id"] == s["id"]):
            return keep(s["id"])
    return keep(sets[0]["id"])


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
    src = (p.get("file") or p.get("url") or "").lower()
    return "compaction-anchor" in src or "task-driver" in src


def setup_plugins(setup, mode=None):
    """The plugins of one kit.json setup for a session in this interaction mode: a task driver entry with "modes" is only
    for those modes (today: 0.4.1 for autonomous, 0.4.2 with its typed-answer handling for plan-first and interactive).
    No mode (a kit without the mode plugin): autonomous."""
    mode = mode if mode in MODES else "autonomous"
    return [p for p in setup.get("plugins", []) if "modes" not in p or mode in (p.get("modes") or [])]


def _driver_takes_answers(plugins):
    """False when this session's task driver takes a typed answer for a new request (an entry only for autonomous mode:
    0.4.1); True when it handles answers, or there is no driver."""
    return all(any(m in (p.get("modes") or MODES) for m in ("plan-first", "interactive")) for p in plugins if "task-driver" in (p.get("file") or p.get("url") or ""))


def setup_label(setup_id=None, mode=None, kit=None):
    """'task driver 0.4.1 + v1.2 prompt, interactive (untested), with task driver 0.4.2's handling of typed answers': the
    setup's name, the mode, and the driver entry's label when this mode has a driver of its own."""
    s = setup_of(setup_id, kit)
    extra = [p["label"] for p in setup_plugins(s, mode) if "modes" in p and p.get("label") and mode in MODES and mode != "autonomous"]
    return s.get("name", s["id"]) + mode_label(mode) + "".join(f", with {x}" for x in extra)


def usable_setup(setup_id, kit=None, mode=None):
    """The setup this session can really use. Each setup has the compaction plugin or the task driver; without either a
    long session can lose your request when opencode summarizes it. If the chosen setup's one (for this mode) cannot be
    loaded, use another setup whose one can (and say so); if none can, stop here, before a model server starts."""
    kit = kit or load_kit()
    sets = kit_setups(kit)
    chosen = setup_of(setup_id, kit)
    order = [chosen] + [s for s in sets if s is not chosen]
    for s in order:
        keep = [p for p in setup_plugins(s, mode) if _keeper(p)]
        if keep and all(plugin_path(p, quiet=True) for p in keep):
            if s is not chosen:
                print(f"{R}   {chosen.get('name', chosen['id'])} cannot be used: its plugin is missing. "
                      f"This session uses {s.get('name', s['id'])} instead.{N}")
            return s["id"]
    raise SystemExit(f"{R}Neither the compaction plugin nor the task driver can be loaded, and a session without them can lose "
                     f"your request when it gets long. Run llm-launch --fetch-plugins to see what is missing, or "
                     f"llm-launch --update to restore the kit's files.{N}")


def session_config(prov, setup_id=None, mode=None):
    """What this launcher adds for its own opencode sessions only (your opencode.json keeps none of it): the plugins of
    the chosen kit.json setup (today's default: the v1.2 system prompt in place of opencode's own instructions, your
    project's AGENTS.md kept, and the task driver: 0.4.1, or in plan-first and interactive 0.4.2 with its typed-answer
    handling; the lighter one has "Continue with the task." after a summary and the compaction-anchor plugin's checklist
    and reinsert parts instead of the driver; every setup also has the interaction-mode plugin, started in `mode` when
    given, and told when this session's driver takes a typed answer for a new request, so /interactive can warn),
    kit.json's opencode settings (the compaction reserve used in the tests), plus the model entry (in case opencode.json
    could not be edited)."""
    kit = load_kit()
    paths = {(p.get("file") or p.get("url")): path for p, path in fetch_plugins(kit)}
    plugins = []
    chosen = setup_plugins(setup_of(setup_id, kit), mode)
    for p in chosen:
        path = paths.get(p.get("file") or p.get("url"))
        opts = _subst(p.get("options") or {})
        if _mode_plugin(p) and mode in MODES: opts = dict(opts, default=mode)
        if _mode_plugin(p) and not _driver_takes_answers(chosen): opts = dict(opts, answersAsRequests=True)
        if path: plugins.append(["file://" + path, opts])
        else: print(f"{R}   this session runs without: {p['name']}{N}")
    cfg = {"provider": {PROVIDER: prov}, "plugin": plugins}
    cfg.update(_subst(kit.get("opencode_config") or {}))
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
    check_setup(kit)
    print()
    return True


def check_setup(kit=None):
    """The kit's one-time setup or its opencode version moved on since this machine last ran setup.sh: offer to run it."""
    kit = kit or load_kit()
    try: done = int(open(SETUP_VERSION_FILE).read().strip())
    except (OSError, ValueError): done = 1                # setup.sh from before it recorded this: version 1
    want = kit.get("setup_version", 1)
    oc = opencode_bin()
    have_oc = ""
    if oc:
        try: have_oc = subprocess.run([oc, "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception: pass
    why = []
    if want > done: why.append("the kit's one-time setup has new steps")
    if kit.get("opencode") and have_oc != kit["opencode"]:
        why.append(f"this setup was tested with opencode {kit['opencode']} (you have {have_oc or 'none'})")
    if not why: return True
    print(f"{B}Setup:{N} " + "; ".join(why) + ".")
    if not yes("Run setup.sh now (it skips what is already done)?", default=True):
        print(f"   Later:  bash {os.path.join(KIT, 'setup.sh')}"); return False
    return subprocess.call(["bash", os.path.join(KIT, "setup.sh"), "--no-launch"]) == 0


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
        if not any(os.path.isfile(os.path.join(w, f[0])) and os.path.getsize(os.path.join(w, f[0])) == f[1] for w in where): out.append(f)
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


def fetch_file(d, name, size, sha, dest):
    """Download one file of a pinned revision into dest; it is kept only if its sha256 matches. True when it is there."""
    out = os.path.join(dest, name)
    os.makedirs(os.path.dirname(out), exist_ok=True)          # a file in a subfolder of the repo (MTP/...)
    url = f"{HF}/{d['repo']}/resolve/{d['rev']}/{name}"
    hf = shutil.which("hf") if d.get("kind") != "dir" else None
    try:
        if hf:
            rc = subprocess.call([hf, "download", d["repo"], name, "--revision", d["rev"], "--local-dir", dest])
            if rc != 0 or not os.path.isfile(out): print(f"{R}   download failed{N}"); return False
            tmp = out
        else:
            tmp = out + ".part"                       # resumes a .part left by an earlier try
            got = os.path.getsize(tmp) if os.path.exists(tmp) else 0
            if got > size: os.remove(tmp); got = 0
            if got < size:
                req = urllib.request.Request(url, headers={"Range": f"bytes={got}-"} if got else {})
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
    if d.get("needs") == "mainline" and not mainline_server():
        print(f"   {R}This model cannot run here yet.{N} {MAINLINE_NEEDS}")
        if not yes("   Download it anyway, for later?", default=False): return False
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
        free = disk_free(dest)
        part = os.path.join(dest, name + ".part")
        left = size - (os.path.getsize(part) if os.path.exists(part) else 0)
        if free - left < DISK_MARGIN:
            print(f"{R}   Not enough disk space for {name} ({gb(size)}):{N} {gb(free)} free in {MODELS_DIR.replace(HOME, '~', 1)}, "
                  f"and {gb(DISK_MARGIN)} should stay free. Delete models you no longer use, then choose d again.")
            return False
        if ask_first and not yes(f"   Download {name} ({gb(size)}; {gb(free)} free, {gb(free - left)} after)?", default=True):
            ok = False; continue
        os.makedirs(dest, exist_ok=True)
        print(f"   downloading {name} from {d['repo']} (revision {d['rev'][:8]}) ...")
        ok = fetch_file(d, name, size, sha, dest) and ok
    return ok


def menu_budget(st):
    """The RAM budget for the menus' advice (not asked there): hers, else the suggestion for this machine."""
    return ram_budget(st) or suggested_budget_mib()


def download_advice(d, st):
    """For a download of a model offered in several sizes: its quant_advice among the menu's sizes of that model, with
    'recommended: ...' for the one to get."""
    name = d["files"][0][0]
    if not (RECOMMENDED.get(name) or {}).get("family"): return ""
    budget = menu_budget(st)
    a = quant_advice(name, budget, {x["files"][0][0]: None for x in DOWNLOADS})
    return a or (f"recommended: the highest quality that fits {gib(budget)} of RAM" if budget else "")


def download(st):
    """The download menu: every model this kit tested, pinned to a repository revision and checked by sha256."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    print(f"\n{B}Download a model{N} (into ~/models/<repo>/; {gb(disk_free())} free there):")
    for i, d in enumerate(DOWNLOADS, 1):
        miss = missing_files(d, st)
        size = sum(f[1] for f in miss) if miss else sum(f[1] for f in d["files"])
        adv = download_advice(d, st)
        if d.get("needs") == "mainline" and not mainline_server(): adv = "needs the mainline llama.cpp engine: README.md" + (f"; {adv}" if adv else "")
        print(f"  {i}) {d['label']}   {D}{gb(size)}{'  (have it)' if not miss else ''}{N}" + (f"  {D}({adv}){N}" if adv else ""))
    v = ask("Number (Enter to go back)")
    if not v.isdigit() or not 1 <= int(v) <= len(DOWNLOADS): return
    get_download(DOWNLOADS[int(v) - 1], st)


def offer_new_downloads(st):
    """Once per model: the models a kit update added to the download menu, each asked separately (with its size and the
    free disk space). A no is remembered; they stay in the menu (d)."""
    offered = st.setdefault("offered_downloads", [])
    key = lambda d: d.get("subdir") or d["files"][0][0]
    new = [d for d in DOWNLOADS if d.get("new") and key(d) not in offered and not (d.get("needs") == "exl3" and not exl3_installed())
           and not (d.get("needs") == "mainline" and not mainline_server())]
    # a model offered in several sizes: only the recommended size is offered (the others stay in the menu, d)
    skip = [d for d in new if (RECOMMENDED.get(d["files"][0][0]) or {}).get("family") and not download_advice(d, st).startswith("recommended")]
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
            if f.lower().endswith(".gguf") and "mmproj" not in f.lower() and (any(f.startswith(k) for k in TESTED_FILES) or f in BEING_TESTED):
                if not re.search(r"-(\d{5})-of-\d{5}\.gguf$", f) or "-00001-of-" in f: found.append(os.path.join(root, f))
    have_b25 = False
    if not found: print("   none of the models this kit tested were found")
    for path in sorted(found, key=lambda p: os.path.basename(p).lower()):
        name = os.path.basename(path); rec = RECOMMENDED.get(name)
        try: size = gb(os.path.getsize(path))
        except OSError: size = "?"
        proj = projector_for({"dir": os.path.dirname(path)})
        big = next((v for k, v in BIGGER_PACKS.items() if name.startswith(k)), None)
        if rec:
            ctx = max(x for x in (rec.get("mtp_off"), rec.get("mtp_on")) if x)
            what = f"{rec_word(rec)} on 8 GB: up to {ctx:,} tokens"
            if rec.get("cpu_layers"): what += "; part of it runs from system RAM (mixture of experts)"
            if engine_of({"name": name}) == "mainline" and not mainline_server(): what += "; needs the mainline llama.cpp engine (bash install-mainline.sh)"
            if name.startswith("Ternary-Bonsai-2.5-27B"): have_b25 = True
        elif big: what = f"a bigger packing ({big}): on 8 GB use the PTQ1_0 file instead"
        elif name in BEING_TESTED:
            what = "being tested for 8 GB, no numbers yet: you choose its context (llm-tune --fit measures it here)"
            if mtp_head_rel({"name": name}):
                what += ("; its MTP head file is there" if mtp_head_for({"name": name, "path": path, "dir": os.path.dirname(path)})
                         else f"; for MTP it needs its separate head file, {mtp_head_rel({'name': name})} (choose d in the launcher)")
        else:
            fam = next(k for k in TESTED_FILES if name.startswith(k))
            what = f"not tested here (the tested file is {TESTED_FILES[fam]}): you choose its context"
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
                   + ("; experts in RAM" if rec.get("cpu_layers") else "") + f"{N}") if best else ""
            here = {k.split("|", 1)[1]: r for k, r in tuned.items() if k.split("|", 1)[0] == m["name"]}
            if here:   # this machine's own numbers win (the MTP-off / images-CPU setting first)
                k0 = next((k for k in sorted(here) if k.startswith("mtp=off,images=cpu")), sorted(here)[0])
                r0 = here[k0]; sp = r0.get("speed") or {}; ds = sorted(sp, key=lambda x: int(x))
                wr = f", writing {sp[ds[0]].get('writing')}-{sp[ds[-1]].get('writing')} t/s" if ds else ""
                if ((r0.get("heat") or {}).get("severity")) in ("moderate", "heavy"): wr += f" (slowed by heat: {r0['heat']['severity']})"
                tag = (f"  {D}measured here: " + (f"up to {r0.get('suggested', 0):,} tokens{wr}" if r0.get("suggested") else "does not fit")
                       + (f" (+{len(here) - 1} more setting{'s' if len(here) > 2 else ''})" if len(here) > 1 else "") + f"{N}")
            adv = quant_advice(m["name"], menu_budget(st), {x["name"]: x["path"] for x in models})
            if adv: tag += f"  {R if adv.startswith('needs') else D}{adv}{N}"
            if m.get("engine") == "exl3":
                r = EXL3_RECOMMENDED.get(m["exl3"]["sig"]) or {}
                best = max((r.get("ctx") or {}).values() or [0])
                tag = f"  {D}EXL3, experimental" + (f": about {best:,} tokens, estimated" if best else (": does not fit 8 GB in the first test" if r else "")) + f"{N}"
                if not exl3_installed(): tag += f"  {R}needs the EXL3 engine: bash install-exl3.sh{N}"
            if engine_of(m) == "mainline" and not mainline_server(): tag += f"  {R}needs the mainline llama.cpp engine (README.md){N}"
            print(f"  {i:2d}) {m['name']}  {D}{gb(m['size'])}  {m['repo']}{N}{tag}")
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
            if engine_of(m) == "mainline" and not mainline_server():
                print(f"{R}PrismML's llama.cpp cannot run this model.{N} {MAINLINE_NEEDS}")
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
    """'mtp=off,images=cpu' -> 'MTP off, images CPU'"""
    kv = dict(x.split("=") for x in key.split(","))
    return (f"MTP {kv.get('mtp', 'off')}, images {kv.get('images', 'cpu').upper()}" + (f", K/V {kv['kv']}" if kv.get("kv") else "")
            + (f", experts of {kv['ram_layers']} layers in RAM" if kv.get("ram_layers") else ""))


def kshort(n):
    return f"{n // 1000}k" if n >= 1000 else str(n)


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
    for d in sorted(sp, key=lambda x: int(x)):
        note = ""
        if cool and int(d) == short:
            hot = heat.get("hot") or {}
            note = "   after a long run" + (f" ({hot['temp_c']:.0f} °C)" if hot.get("temp_c") is not None else "")
        out.append(f"{indent}{int(d):>9,}   {sp[d].get('reading', 0):>8,}   {sp[d].get('writing', 0):>8}{note}")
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


def choose_kv(model, mtp, budget, proj=None, proj_gpu=False):
    """The K/V cache type for a mixture-of-experts model: the highest quality whose layout fits the RAM budget is the
    default; a smaller one stays selectable, marked as faster and lower quality."""
    plans = {k: moe_plan(model, mtp, k, budget, proj, proj_gpu) for k in KV_TYPES}
    best = next((k for k in KV_TYPES if plans[k]["fits"]), KV_TYPES[-1])
    print(f"\n{B}K/V cache{N} (where the model keeps the conversation, on the GPU):")
    for k in KV_TYPES:
        if k == best: note = "the highest quality that fits (recommended)"
        elif KV_TYPES.index(k) > KV_TYPES.index(best): note = "faster, lower quality, not recommended"
        else: note = f"needs about {gib(plans[k]['need'])} of RAM, more than the {gib(budget)} you allowed"
        print(f"   {k}: {note}")
    hi, lo = KV_TYPES[0], KV_TYPES[-1]
    return hi if yes(f"Use {hi}?", default=best == hi) else lo


def choose(st, model, ask_ctx=True):
    """MTP, images, context (in that order); for a mixture-of-experts model also the RAM budget (asked once) and the K/V
    cache type. Returns a dict, or None to pick another model. ask_ctx=False (llm-tune): stop before the context."""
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
    proj = projector_for(model)
    moe = bool(rec.get("cpu_layers"))
    est = set(rec.get("estimated") or [])
    budget = ask_ram_budget(st) if moe else None
    # the K/V cache the defaults below assume: the highest quality that fits the budget with MTP off (MTP off costs speed,
    # never quality, so it gives way first)
    kv0 = best_kv(model, False, budget, proj) if moe else None
    if moe:
        print(f"\n{B}System RAM{N}: this is a mixture-of-experts model bigger than the GPU, so the experts of some of its layers "
              f"stay in system RAM. You allowed it {gib(budget)}.  {D}(change it: llm-launch --ram){N}")
    plan = {m: moe_plan(model, m, kv0, budget, proj) for m in ([False, True] if has_mtp else [False])} if moe else {}
    ram = {m: ram_check(model, m, proj, kv=kv0, cache=plan[m]["cache"]) for m in plan} if moe else {}
    dspark = bool(head) and any(model["name"].startswith(k) for k in DRAFT_SPEC)     # a draft model (Inkling's DSpark), not an MTP head
    if has_mtp:
        if dspark:
            print(f"\n{B}Drafting{N} (DSpark: a small draft model, in its own file next to the model, that makes writing faster; it never"
                  f" changes what the model writes).")
        else:
            print(f"\n{B}MTP{N} (a " + ("draft head, in its own file next to the model," if head else "built-in draft head") + " that makes generation faster).")
        if head and not moe:
            print(f"   {D}The head file takes about {gib(os.path.getsize(head) / 2**20)} of the GPU's memory besides the model, so with MTP on"
                  f" there is much less room for context. Not measured on 8 GB yet: llm-tune --fit measures both.{N}")
        on, off = rec.get("mtp_on"), rec.get("mtp_off")
        if moe and on:
            extra = cpu_layers_for(model["name"], True, kv0) - cpu_layers_for(model["name"], False, kv0)
            word = "the draft model" if dspark else "the head"
            print(f"   {word[0].upper() + word[1:]} needs GPU memory, so with it on the experts of {extra} more layer{'s' if extra > 1 else ''} move to system RAM"
                  f" (about {gib(plan[True]['resident'] - plan[False]['resident'])} more).")
            print(f"   {D}{'Estimated' if 'mtp_off' in est else 'Tested'} on 8 GB with it off: {off:,} tokens."
                  + (f" With it on: {on:,}, estimated (not measured yet; llm-tune --fit measures it)." if "mtp_on" in est else f" With it on: {on:,}.") + f"{N}")
        else:
            print("   Turning MTP off leaves more room for context, at the cost of running slower.")
            if on and off:
                print(f"   {D}Tested on 8 GB: up to {on:,} tokens with MTP on, {off:,} with it off.{N}")
            elif off and not on:
                print(f"   {D}On an 8 GB card this model fits much more context with MTP off.{N}")
        # default: on when it costs little context (or nothing is known), off when it costs a lot -- or when it does not
        # leave enough system RAM free
        cheap = bool(on) and (not off or on >= 0.9 * off)
        default = mem.get("mtp", cheap or not rec)
        # llm-tune's fit test on this machine: MTP on did not fit (the GPU, or system RAM) but MTP off did -> off
        t_on, t_off = (tuned_for(f"{model['name']}|{setting_key(model['name'], m, mem.get('images_gpu', False), proj, kv0)}") for m in (True, False))
        if t_on and not t_on.get("suggested") and t_off and t_off.get("suggested"):
            default = False
            print(f"   {R}Measured on this machine (llm-tune): with MTP on it does not fit{N} ({t_on.get('note') or 'not even at 4,096 tokens'});"
                  f" with MTP off it holds {t_off['suggested']:,} tokens. MTP off is suggested.")
        if head and not any(model["name"].startswith(k) for k in DRAFT_ON) and not (t_on and t_on.get("suggested")):
            default = mem.get("mtp", False)                  # a separate MTP head: off until llm-tune found MTP on fits here
        if st.get("_mtp_failed", {}).get(model["name"]):     # it just failed to start with MTP on: suggest it off
            default = False
            print(f"   {D}It did not start with MTP on just now: MTP off leaves more room.{N}")
        if moe and not plan[True]["fits"] and plan[False]["fits"]:
            default = False
            print(f"   With MTP on it needs about {gib(plan[True]['need'])} of RAM, more than the {gib(budget)} you allowed: MTP off is suggested"
                  f" (it is only slower).")
        elif moe and ram[True]["short"] and not ram[False]["short"]:
            default = False
            print(f"   {R}With MTP on there is not enough free RAM now{N} ({gib(ram[True]['avail'])} free, about "
                  f"{gib(ram[True]['need'] + RAM_HEADROOM_MIB)} needed): MTP off is suggested, or close other programs first.")
        mtp = yes("Use the draft model?" if dspark else "Use MTP?", default=default)
    proj_gpu = False
    if proj:
        print(f"\n{B}Images{N} ({os.path.basename(proj)}): processing them on the CPU keeps the GPU's memory for context;")
        print("   on the GPU, images are read faster but there is less room for context.")
        proj_gpu = not yes("Process images on the CPU?", default=not mem.get("images_gpu", False))
    kv, cache = None, None
    if moe:
        kv = choose_kv(model, mtp, budget, proj, proj_gpu)
        p = moe_plan(model, mtp, kv, budget, proj, proj_gpu); cache = p["cache"]
        r = ram_check(model, mtp, proj, proj_gpu, kv=kv, cache=cache)
        print(f"\n   {D}System RAM: the model server needs about {gib(r['need'])} (its weights in RAM, its working memory and "
              f"{gib(cache)} of prompt cache)" + (f"; {gib(r['avail'])} is free now." if r["avail"] is not None else ".") + f"{N}")
        if not p["fits"]:
            print(f"   {R}That is more than the {gib(budget)} you allowed{N}: it will take RAM from your other programs. MTP off or the "
                  f"{KV_TYPES[-1]} K/V cache need less; or allow more: llm-launch --ram")
        if r["short"]:
            print(f"   {R}That leaves too little for opencode and the desktop{N} (keep about {gib(RAM_HEADROOM_MIB)} more free): close other "
                  f"programs first, a web browser often holds 1-3 GB. Running short makes it very slow, or the server stops.")
    key = setting_key(model["name"], mtp, proj_gpu, proj, kv)         # dense: the q4_0 key (the tested numbers); the type follows the context
    draft_n = next((n for k, n in DRAFT_N.items() if model["name"].startswith(k)), 2)
    if not ask_ctx:                                                   # llm-tune: a dense model is checked with q8_0 first
        if not moe: kv = KV_DEFAULT; key = setting_key(model["name"], mtp, proj_gpu, proj, kv)
        return {"mtp": mtp, "proj": proj, "proj_gpu": proj_gpu, "ctx": None, "key": key, "draft_n": draft_n, "kv": kv, "cache_mib": cache}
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
    elif suggested and layout_estimated(model["name"], mtp, kv):
        print(f"   Estimated to fit on an 8 GB card with these settings (worked out from measurements, not tested): {suggested:,}\n"
              f"   {D}To measure it on this laptop: llm-tune --fit --one{N}")
    elif suggested: print(f"   Tested to fit on an 8 GB RTX 3070 Laptop with these settings: {suggested:,}")
    else: print("   No tested number for this model: enter one (if it does not fit, the server will say so), or measure it: llm-tune")
    lim8 = rec8 = ctx4 = None
    if not moe:                     # the K/V cache follows the context: q8_0 where it holds, q4_0 above (never f16)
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
    if not moe:
        kv = KV if st.get("_kv_failed", {}).get(model["name"]) else kv_for_context(model["name"], mtp, ctx, ctx4, rec8)
        key = setting_key(model["name"], mtp, proj_gpu, proj, kv)
        print(f"   K/V cache: {kv}" + (f" ({KV_DEFAULT} holds only about {lim8:,} tokens here)" if kv == KV and lim8 else ""))
    return {"mtp": mtp, "proj": proj, "proj_gpu": proj_gpu, "ctx": ctx, "key": key, "draft_n": draft_n, "kv": kv, "cache_mib": cache,
            "ctx_key": ctx_key, "moe": moe}


RUNNING = [None]          # the server this run started: stopped if the terminal closes or the script is killed


def _on_signal(signum, _frame):
    stop_server(RUNNING[0])
    sys.exit(128 + signum)


def attach(port):
    """Open opencode on a llama-server that is already running (LL-Dash started it, or another llm-launch)."""
    if not check_opencode_config(): return 1
    if not health(port):
        print(f"{R}No model server answering on port {port}.{N} Start one (LL-Dash, or llm-launch without --attach)."); return 1
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/props", timeout=5) as r: props = json.loads(r.read())
    except Exception as e:
        print(f"{R}Could not read the server's settings: {e}{N}"); return 1
    path = props.get("model_path") or ""
    ctx = (props.get("default_generation_settings") or {}).get("n_ctx") or props.get("n_ctx")
    if not path or not ctx:
        print(f"{R}The server did not say which model it runs or its context.{N}"); return 1
    name = os.path.basename(path.rstrip("/")); mid = model_id(name)
    print(f"Model server on port {port}: {name}, {ctx:,} tokens of context")
    st = load_state()
    sid = choose_setup(st)
    mode = choose_mode(st)
    sid = usable_setup(sid, mode=mode)
    prov = update_opencode_config(mid, f"{name} ({ctx // 1000}k)", ctx, port)
    env = opencode_env(session_config(prov, sid, mode))
    print(f"Starting opencode with {PROVIDER}/{mid} in {os.getcwd()}")
    print(f"   opencode setup: {setup_label(sid, mode)}  {D}(kit.json){N}\n")
    return subprocess.call([opencode_bin(), "-m", f"{PROVIDER}/{mid}"], env=env)


def main():
    try: sys.stdout.reconfigure(line_buffering=True)
    except Exception: pass
    for sg in (signal.SIGHUP, signal.SIGTERM): signal.signal(sg, _on_signal)
    if "--results" in sys.argv:
        print(f"{B}Measured on this machine{N} (llm-tune):"); print("\n".join(results_table())); return 0
    if "--inventory" in sys.argv:
        return inventory(load_state())
    if "--ram" in sys.argv:
        st = load_state(); b = ask_ram_budget(st, again=True)
        print(f"   models that run partly from system RAM may use {gib(b)}"); return 0
    if "--add-dir" in sys.argv:
        st = load_state()
        return 0 if add_dir(st, sys.argv[sys.argv.index("--add-dir") + 1]) else 1
    if "--fetch-plugins" in sys.argv:
        kit = load_kit(); got = fetch_plugins(kit)
        for p, path in got: print(f"   {p['name']}: " + (path if path else f"{R}missing{N}"))
        return 0 if all(path for _, path in got) else 1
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
    if "--attach" in sys.argv:
        if not opencode_bin(): print(f"{R}opencode is not installed (bash setup.sh installs it).{N}"); return 1
        port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else DEFAULT_PORT
        return attach(port)
    st = load_state()
    st.pop("_tried", None)
    server = find_server(st)
    if not opencode_bin():
        print(f"{R}opencode is not installed (bash setup.sh installs it).{N}"); sys.exit(1)
    if not check_opencode_config(): return 1
    if sys.stdin.isatty(): offer_new_downloads(st)
    model = pick_model(st)
    exl = model.get("engine") == "exl3"
    server = server_for(model, server)               # Inkling: the mainline build (pick_model checked it is installed)
    while True:
        c = choose_exl3(st, model) if exl else choose(st, model)
        sid = choose_setup(st)
        mode = choose_mode(st)
        sid = usable_setup(sid, mode=mode)
        port = DEFAULT_PORT
        while not port_free(port): port += 1
        log = os.path.join(LOG_DIR, f"{'tabbyapi' if exl else 'llama-server'}-{time.strftime('%Y%m%d-%H%M%S')}.log")
        mid = model_id(model["name"])
        print(f"\nStarting {'the EXL3 engine (TabbyAPI)' if exl else 'llama-server'}: {model['name']}, {c['ctx']:,} tokens, MTP {'on' if c['mtp'] else 'off'}"
              + (f", images on the {'GPU' if c['proj_gpu'] else 'CPU'}" if c["proj"] else "") + f" (port {port})")
        if exl: p, argv = start_exl3(model, c, port, log)
        else: p, argv = start_server(server, model, c["ctx"], c["mtp"], c["draft_n"], c["proj"], c["proj_gpu"], port, log,
                                     kv=c.get("kv"), cache_mib=c.get("cache_mib"))
        RUNNING[0] = p
        st.setdefault("_tried", {})[f"{model['name']}|{c.get('ctx_key', c['key'])}"] = c["ctx"]      # proposed again on a retry in this run
        ok = wait_ready(p, port, timeout=1800 if exl else 600) and warm_up(port, c.get("engine")) and p.poll() is None
        if not ok:
            stop_server(p)
            if c["mtp"]: st.setdefault("_mtp_failed", {})[model["name"]] = True
            if not exl and not c.get("moe") and c.get("kv") == KV_DEFAULT: st.setdefault("_kv_failed", {})[model["name"]] = True
            if exl: explain_exl3_failure(log, c)
            else: explain_failure(log, c["mtp"], c["proj"], c["proj_gpu"], model, c.get("kv"), c.get("cache_mib"))
            if yes("\nTry again with different settings?", default=True): continue
            sys.exit(1)
        print("   ready.")
        st.pop("_tried", None); st.pop("_mtp_failed", None); st.pop("_kv_failed", None)      # it worked: remember these settings
        mem = st.setdefault("models", {}).setdefault(model["name"], {})
        mem["mtp"] = c["mtp"]; mem["images_gpu"] = c["proj_gpu"]; mem.setdefault("ctx", {})[c.get("ctx_key", c["key"])] = c["ctx"]
        save_state(st)
        prov = update_opencode_config(mid, f"{model['name']} ({c['ctx'] // 1000}k)", c["ctx"], port)
        env = opencode_env(session_config(prov, sid, mode))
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
            else: explain_failure(log, c["mtp"], c["proj"], c["proj_gpu"], model, c.get("kv"), c.get("cache_mib"))
        else:
            if yes("\nStop the model server?", default=True): stop_server(p)
            else: print(f"   It keeps running on port {port} (pid {p.pid}); stop it with: kill {p.pid}")
        return rc



if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print(); sys.exit(130)
