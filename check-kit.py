#!/usr/bin/env python3
"""Check kit.json before pushing a change to it (for whoever maintains this kit; the launcher does not need it).

    python3 check-kit.py            the setups, the plugins and files they name, the prompt texts (rules below)
    python3 check-kit.py --fetch    also download each url plugin and compare its sha256

Rules:
  - kit.json has setup, setup_version, opencode and setups; exactly one setup, the default (Kyle 11-28: "we dont need
    to offer a lighter mode anymore. remove any question that offers it."): no 'ask' text, no 'model_setups'.
  - Every plugin has a 'file' in this repo (with a 'sha256' it must match) or a 'url' with a 'sha256'; every {kit}/...
    path in plugin options exists. A url plugin may need files of its own ('with': {url, save_as, sha256} each; the
    launcher keeps them beside it); a {plugins}/... option path names one of them, and a system prompt's text there has
    its prompt_sha256 as its sha256. Its text is checked (the rules below) when --fetch downloads it, or from the copy
    the launcher keeps in ~/.config/llm-launch/plugins/ when that matches its sha256.
  - A prompt text (any .md / .txt file an option names) never mentions how it was tested ("codebench", "benchmark"),
    since the model reads it; nor does any option value. system-prompt.js uses its file exactly as it is, so the text has
    no leading or trailing whitespace (the tested text is stripped), and matches its 'prompt_sha256'.
  - The setup is a combination the test harness runs (it refuses the others):
      * a task driver, in focus mode: without one, a long session can lose the request to a summary (Kyle 11-26; the
        driver keeps it, with its own compaction anchor). Any build counts as the driver (0.4.1, 0.4.2-2, 0.4.3-2, 0.4.4, ...);
      * beside it, system-prompt.js (without continueText: the driver handles the turn after a summary itself);
      * each plugin appears once.
  - A task driver entry may name the interaction modes it is for ("modes": a list of autonomous / plan-first /
    interactive; without it: every mode). Only task-driver entries may have it. The rules above then apply to each
    mode's own plugin list (the entries without "modes" plus those naming that mode), so every mode gets exactly one
    driver (11-27 until v4.2.1: 0.4.1 for autonomous, 0.4.2 with only its typed-answer handling for plan-first and
    interactive; since Kyle's "kit on 4.2.1", one v4.2.1 entry for every mode; since 11-28, one v4.3-2 entry; since 12-08, one v4.4 entry).
  - One plugin the harness never ran is allowed beside a tested set: interaction-mode.js, whose autonomous mode changes
    nothing the model sees (plan-first and interactive, untested, replace the system prompt's "# Questions" section).
    Its kit.json entry says so with "untested": true; its options.default is "autonomous" (the launcher passes the
    person's choice at each start); it appears at most once per setup, after system-prompt.js, whose prompt text must
    have a "# Questions" section; and it does not count as a task driver. Its file holds text the
    model reads, so the whole file is checked for the words above. Any other plugin is refused, "untested" or not.
  - The sidebar ("sidebar": the task list in opencode's window) is no part of a setup: one file in this repo with its
    sha256, a .tsx that imports only what opencode provides, its 'dir' option (if any) the task driver's own, and 'hides'
    naming only opencode's sidebar panels.
A changed prompt text needs a new file name: the setup name then tells the sessions apart.
"""
import hashlib, json, os, re, sys, urllib.request

KIT = os.path.dirname(os.path.abspath(__file__))
KEPT = os.path.join(os.path.expanduser("~"), ".config", "llm-launch", "plugins")   # where the launcher keeps its downloads
FETCHED = {}                       # save_as -> text of a 'with' file that --fetch downloaded and found matching
BANNED = re.compile(r"codebench|benchmark", re.I)
MODES = ("autonomous", "plan-first", "interactive")


def read(path, binary=False):
    with open(path, "rb") if binary else open(path, encoding="utf-8") as f: return f.read()


def kind(p):
    """system-prompt / task-driver / interaction-mode / other, from the plugin's file or url."""
    src = os.path.basename(p.get("file") or p.get("url") or "")
    if "system-prompt" in src: return "system-prompt"
    if "task-driver" in src: return "task-driver"
    if src.startswith("interaction-mode"): return "interaction-mode"
    return "other"


def check_plugin(p, fetch, bad, sha_cache):
    name = p.get("name", "?")
    if p.get("file"):
        path = os.path.join(KIT, p["file"])
        if not os.path.isfile(path): bad.append(f"{name}: no file {p['file']}")
        elif not p.get("sha256"): bad.append(f"{name}: a file plugin needs its sha256 (the tested build)")
        elif hashlib.sha256(read(path, True)).hexdigest() != p["sha256"]:
            bad.append(f"{name}: {p['file']} does not match its sha256")
        if os.path.isfile(path) and kind(p) == "interaction-mode" and BANNED.search(read(path)):
            bad.append(f"{name}: {p['file']} mentions the benchmark (the model reads the text it adds)")
    elif p.get("url") and p.get("sha256"):
        for e in [p] + list(p.get("with") or []):
            if not (isinstance(e, dict) and e.get("url") and e.get("sha256")):
                bad.append(f"{name}: each 'with' file needs a url and a sha256"); continue
            if not fetch: continue
            label = os.path.basename(e["url"])
            if e["url"] not in sha_cache:
                try: body = urllib.request.urlopen(e["url"], timeout=60).read()
                except Exception as ex: sha_cache[e["url"]] = (None, False, str(ex))
                else:
                    sha_cache[e["url"]] = (hashlib.sha256(body).hexdigest(), bool(BANNED.search(body.decode("utf-8", "replace"))), None)
                    if e is not p and sha_cache[e["url"]][0] == e["sha256"]: FETCHED[_save_as(e)] = body.decode("utf-8")
            got, banned, err = sha_cache[e["url"]]
            if err: bad.append(f"{name}: could not download {label} ({err})"); continue
            if got != e["sha256"]: bad.append(f"{name}: the download {label} does not match its sha256")
            if (kind(p) == "interaction-mode" or e is not p) and banned:
                bad.append(f"{name}: the download {label} mentions the benchmark (the model reads the text it adds)")
    else:
        bad.append(f"{name}: needs 'file' (+ 'sha256'), or 'url' and 'sha256'")
    for v in re.findall(r'"(\{(?:kit|plugins)\}/[^"]+)"', json.dumps(p.get("options") or {})):
        if v.startswith("{plugins}/"):
            w = next((e for e in p.get("with") or [] if isinstance(e, dict) and _save_as(e) == v[len("{plugins}/"):]), None)
            if not w: bad.append(f"{name}: option path {v} is not one of this plugin's 'with' files"); continue
            if kind(p) == "system-prompt" and v == (p.get("options") or {}).get("file") and w.get("sha256") != p.get("prompt_sha256"):
                bad.append(f"{name}: {v} is not pinned by its prompt_sha256")
            text = _with_text(w)
            if text is None: continue      # neither fetched (--fetch) nor kept by the launcher here: checked at the next --fetch
        else:
            path = v.replace("{kit}", KIT)
            if not os.path.exists(path): bad.append(f"{name}: option path {v} does not exist"); continue
            if not path.endswith((".md", ".txt")): continue
            text = read(path)
        if BANNED.search(text): bad.append(f"{name}: {v} mentions the benchmark (the model reads this text)")
        if kind(p) == "system-prompt" and v == (p.get("options") or {}).get("file"):
            if text != text.lstrip("﻿").strip():
                bad.append(f"{name}: {v} has leading or trailing whitespace (system-prompt.js sends it as it is; the tested text is stripped)")
            if p.get("prompt_sha256") and hashlib.sha256(text.encode("utf-8")).hexdigest() != p["prompt_sha256"]:
                bad.append(f"{name}: {v} does not match its prompt_sha256 (a changed text needs a new file name)")
    for v in re.findall(r'"([^"]*)"', json.dumps(p.get("options") or {})):
        if BANNED.search(v): bad.append(f"{name}: an option mentions the benchmark: {v[:60]}")


def _save_as(e):
    return e.get("save_as") or os.path.basename(e.get("url") or "")


def _with_text(w):
    """A 'with' file's text: as --fetch downloaded it, else the launcher's kept copy when it matches its sha256; or None."""
    if _save_as(w) in FETCHED: return FETCHED[_save_as(w)]
    try: body = read(os.path.join(KEPT, _save_as(w)), True)
    except OSError: return None
    return body.decode("utf-8") if hashlib.sha256(body).hexdigest() == w.get("sha256") else None


def _prompt_text(p):
    """The text of a system-prompt.js plugin's prompt file, or None when it cannot be read."""
    f = str((p.get("options") or {}).get("file") or "")
    if f.startswith("{plugins}/"):
        w = next((e for e in p.get("with") or [] if isinstance(e, dict) and _save_as(e) == f[len("{plugins}/"):]), None)
        return _with_text(w) if w else None
    f = f.replace("{kit}", KIT)
    try: return read(f) if f else None
    except OSError: return None


def mode_plugins(ps, mode):
    """The plugins a session in this interaction mode gets: the entries without "modes", and those naming the mode."""
    return [p for p in ps if "modes" not in p or mode in (p.get("modes") or [])]


def check_setup(s, bad):
    """The combination rules (see the module doc) for one setup: for each interaction mode's own plugin list when an
    entry names its modes."""
    sid = s.get("id", "?")
    ps = s.get("plugins") or []
    moded = [p for p in ps if "modes" in p]
    for p in moded:
        m, name = p.get("modes"), p.get("name", p.get("file", "?"))
        if kind(p) != "task-driver": bad.append(f"setup {sid}: {name}: only a task driver entry may name its modes")
        if not isinstance(m, list) or not m: bad.append(f"setup {sid}: {name}: 'modes' needs a list of modes")
        else:
            for x in m:
                if x not in MODES: bad.append(f"setup {sid}: {name}: no mode {x!r} (modes: {', '.join(MODES)})")
    if not moded: return _check_list(sid, ps, bad)
    for mode in MODES: _check_list(f"{sid} ({mode})", mode_plugins(ps, mode), bad)


def _check_list(sid, ps, bad):
    kinds = [kind(p) for p in ps]
    for k in set(kinds):
        if kinds.count(k) > 1: bad.append(f"setup {sid}: {k} appears {kinds.count(k)} times")
    sp = [p for p in ps if kind(p) == "system-prompt"]
    td = [p for p in ps if kind(p) == "task-driver"]
    cont = bool(sp and (sp[0].get("options") or {}).get("continueText"))
    if sp and not (sp[0].get("options") or {}).get("file"): bad.append(f"setup {sid}: system-prompt.js needs its file option")
    if sp and cont and not str(sp[0]["options"]["continueText"]).strip(): bad.append(f"setup {sid}: an empty continueText")
    if td and cont: bad.append(f"setup {sid}: system-prompt.js continueText and a task driver would both replace the turn after a summary: keep one")
    if td and (td[0].get("options") or {}).get("mode", "focus") != "focus": bad.append(f"setup {sid}: the task driver runs in focus mode only")
    if not td: bad.append(f"setup {sid}: needs a task driver (without one, a long session can lose the request to a summary)")
    other = [p.get("name", "?") for p in ps if kind(p) == "other"]
    if other: bad.append(f"setup {sid}: plugins no tested setup used: {', '.join(other)}")
    for p in ps:
        if kind(p) != "interaction-mode": continue
        if p.get("untested") is not True:
            bad.append(f"setup {sid}: {p.get('name', '?')} was never tested: its entry needs \"untested\": true")
        if (p.get("options") or {}).get("default") != "autonomous":
            bad.append(f"setup {sid}: {p.get('name', '?')} needs options.default \"autonomous\" (the tested mode; the launcher passes the person's choice)")
        if sp and ps.index(p) < ps.index(sp[0]):
            bad.append(f"setup {sid}: {p.get('name', '?')} must come after system-prompt.js (it edits that prompt's Questions section)")
        text = _prompt_text(sp[0]) if sp else None
        if text is not None and not re.search(r"(?m)^# Questions$", text):
            bad.append(f"setup {sid}: the system prompt has no '# Questions' section for {p.get('name', '?')} to replace")


def check_sidebar(sb, sets, bad):
    """The sidebar's rules (see the module doc)."""
    if not isinstance(sb, dict): bad.append("kit.json 'sidebar' is not an object"); return
    name, f = sb.get("name") or "sidebar", str(sb.get("file") or "")
    path = os.path.join(KIT, f)
    for k in sorted(set(sb) - {"name", "file", "sha256", "options", "hides"}): bad.append(f"sidebar: unknown key {k!r}")
    if not sb.get("name"): bad.append("sidebar: needs a name")
    if not f.endswith(".tsx") or not os.path.isfile(path): bad.append(f"sidebar: no .tsx file {f or '(none)'}")
    else:
        body = read(path, True)
        if hashlib.sha256(body).hexdigest() != sb.get("sha256"): bad.append(f"{name}: {f} does not match its sha256")
        text = body.decode("utf-8", "replace")
        other = [m for m in re.findall(r"""^import\b[^"']*["']([^"']+)["']""", text, re.M) if m != "solid-js" and not m.startswith(("node:", "@opentui/"))]
        if other: bad.append(f"{name}: imports {', '.join(other)} (opencode provides only solid-js, @opentui/* and node's modules)")
        if not re.search(r"^export default \{ id: .*\btui\b", text, re.M): bad.append(f"{name}: {f} does not export the id and tui of a TUI plugin")
    for h in sb.get("hides") or []:
        if not re.fullmatch(r"internal:sidebar-[a-z-]+", str(h)): bad.append(f"{name}: hides {h!r}, which is not one of opencode's sidebar panels")
    for s in sets:
        for p in s.get("plugins") or []:
            if os.path.basename(p.get("file") or p.get("url") or "") == os.path.basename(f): bad.append(f"setup {s.get('id')}: the sidebar is not a session plugin: it goes in 'sidebar'")
            if kind(p) == "task-driver" and (p.get("options") or {}).get("dir") != (sb.get("options") or {}).get("dir"):
                bad.append(f"setup {s.get('id')}: the task driver and the sidebar need the same 'dir' option (it reads the driver's state files)")


def check(kit, fetch=False):
    """The list of problems with a kit.json object ([] = ok)."""
    bad = []
    for key in ("setup", "setup_version", "opencode", "setups"):
        if key not in kit: bad.append(f"kit.json has no '{key}'")
    if "plugins" in kit: bad.append("kit.json has a top-level 'plugins' list: plugins go inside a setup")
    sets = kit.get("setups") or []
    defaults = [s for s in sets if s.get("default")]
    if len(sets) != 1: bad.append(f"kit.json needs exactly one setup, with no question offering another (has {len(sets)})")
    if len(defaults) != 1: bad.append(f"kit.json needs exactly one default setup (has {len(defaults)})")
    elif kit.get("setup") != defaults[0].get("name"): bad.append("kit.json 'setup' is not the default setup's name")
    if "model_setups" in kit: bad.append("kit.json has 'model_setups': every model runs the one setup")
    ids = [s.get("id") for s in sets]
    if len(set(ids)) != len(ids) or not all(ids): bad.append("every setup needs its own id")
    sha_cache = {}
    for s in sets:
        if "ask" in s: bad.append(f"setup {s.get('id')}: has an 'ask' text: the launcher asks no setup question")
        if not s.get("name"): bad.append(f"setup {s.get('id')}: needs a name")
        for p in s.get("plugins") or []: check_plugin(p, fetch, bad, sha_cache)
        check_setup(s, bad)
    if "sidebar" in kit: check_sidebar(kit["sidebar"], sets, bad)
    return bad


CONFIG_IDS = ("qwen4", "qwen4-light",                     # Kyle 12-07: Qwen 4 first, the recommended choice
              "fastest", "strong", "stronger", "strongest", "uncensored-fast", "uncensored-strong")   # Kyle 12-03


def check_configs(doc, bad):
    """configs.json (the dashboard's saved configs): the eight Kyle named, Qwen 4's two first, each valid for llm-configs.py (a kit model, a
    thinking level, never 16-bit K/V, ...), a lab reading only as numbers with its problem count, and no speed of any
    kind (Kyle 12-03: the lab's speeds do not apply to another machine; only this machine's own tuning is shown)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("llm_configs", os.path.join(KIT, "llm-configs.py"))
    C = importlib.util.module_from_spec(spec); spec.loader.exec_module(C)
    ids = [c.get("id") for c in doc.get("configs") or []]
    if tuple(ids) != CONFIG_IDS: bad.append(f"configs.json: the configs must be {', '.join(CONFIG_IDS)} in that order (has {ids})")
    for c in doc.get("configs") or []:
        v, why = C.validate(c, c)
        for w in why: bad.append(f"configs.json {c.get('id')}: {w}")
        if not why and C.settings(v) != C.settings(c): bad.append(f"configs.json {c.get('id')}: not in its checked form ({C.settings(v)})")
        if not c.get("about"): bad.append(f"configs.json {c.get('id')}: needs an 'about' line")
        if "tune_first" in c and c["tune_first"] is not True: bad.append(f"configs.json {c.get('id')}: tune_first is true or left out")
        lab = c.get("lab")
        if lab is not None:
            if set(lab) != {"strength", "lo", "hi", "problems", "passed", "what", "note"}: bad.append(f"configs.json {c.get('id')}: lab has {sorted(lab)}")
            elif not (lab["lo"] <= lab["strength"] <= lab["hi"] and 0 <= lab["passed"] <= lab["problems"] and lab["problems"] > 0):
                bad.append(f"configs.json {c.get('id')}: lab reading out of order: {lab}")
        if any(re.search(r"speed|tok(en)?s?/s|tps|decode|prompt_per", k, re.I) for k in json.dumps(c).split('"')[1::2]):
            bad.append(f"configs.json {c.get('id')}: has a speed field (only this machine's own tuning shows speeds)")
    if not any(c.get("id") == "strongest" and c.get("tune_first") is True for c in doc.get("configs") or []):
        bad.append("configs.json strongest: tune_first (Kyle 12-04: it starts only after tuning shows it fits here)")
    if (doc.get("configs") or [{}])[0].get("model", "").startswith("Qwen4-35B-A3B-UD-IQ4_XS") is not True:
        bad.append("configs.json: the first config is Qwen 4 UD-IQ4_XS, the recommended choice (Kyle 12-07)")
    if any(c.get("id") == "uncensored-strong" and c.get("lab") for c in doc.get("configs") or []):
        bad.append("configs.json uncensored-strong: the lab has no reading for it (never another config's number)")


def main():
    kit = json.loads(read(os.path.join(KIT, "kit.json")))
    bad = check(kit, "--fetch" in sys.argv)
    check_configs(json.loads(read(os.path.join(KIT, "configs.json"))), bad)
    for line in bad: print("FAIL", line)
    if not bad: print("ok: " + "; ".join(f"{s['id']}: {s['name']} ({len(s.get('plugins', []))} plugins)" for s in kit["setups"]))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
