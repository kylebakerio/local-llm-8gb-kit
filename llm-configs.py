#!/usr/bin/env python3
"""llm-configs: the saved configs the dashboard offers (Kyle 12-03), read and changed for LM-Dash.

    llm-configs.py list            everything the dashboard shows, as JSON: each config (the kit's own eight from
                                   configs.json, with your changes, and the ones you saved yourself), whether its model is
                                   here (else the download it needs, with its size), its lab reading, the speeds
                                   llm-tune --configs measured here, and the launch it makes
    llm-configs.py save            a config from stdin (JSON): a kit config's id changes that config (kept apart, in
                                   ~/.config/llm-launch/my-configs.json; "reset" brings the kit's back); no id, or a new
                                   one, saves a config of your own
    llm-configs.py reset ID        a kit config back to the kit's settings
    llm-configs.py delete ID       one of your own configs
    llm-configs.py launch ID       the launch one config makes (what LM-Dash and llm-tune start), as JSON
    llm-configs.py keep-free on|off  keep 8 GB of RAM free for other programs while a model runs (llm-launch --keep-free; the
                                   dashboard's toggle), as JSON; list says whether it is on (the setups' speeds are
                                   then the ones llm-tune --configs measured with it on: check_key)

A config: name, model (one of the kit's PolyStrata model files, llm-launch.py POLY), thinking (a level of llm-launch.py
THINKING, for a model that takes one), driver (true: opencode with kit.json's setup, the task driver and its system
prompt; false: plain opencode), ctx, kv (q8_0 or q4_0: never 16-bit), draft (auto / true / false: auto is the faster one
llm-tune --configs measured here, off until it has), sampling (values that replace the maker's; {} = the maker's own).
The lab's reading is shown only while a config has exactly the settings the lab measured (drafting aside: it does not
change the answers). No speed is ever shown that was not measured on this machine. A config marked tune_first
(Strongest) starts only once llm-tune --configs has measured it fitting here at its own context (tune_gate).
Python 3.8+, standard library only."""
import importlib.util, json, os, re, sys, time

KIT = os.path.dirname(os.path.realpath(__file__))
_spec = importlib.util.spec_from_file_location("llm_launch", os.path.join(KIT, "llm-launch.py"))
L = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(L)

DEFAULTS_FILE = os.path.join(KIT, "configs.json")
MINE = os.path.join(L.STATE_DIR, "my-configs.json")          # your changes and your own configs (never a kit file)
CHECKS = os.path.join(L.STATE_DIR, "config-checks.json")      # llm-tune --configs results, by serving setting
FIELDS = ("model", "thinking", "driver", "ctx", "kv", "draft", "sampling")
READING_FIELDS = ("model", "thinking", "driver", "ctx", "kv", "sampling")   # what the lab's reading depends on
CTX_CHOICES = (32768, 65536, 131072, 196608, 262144, 393216, 524288, 786432, 1048576)   # above 262,144: Qwen 4 (12-07); a start caps it at the model's own maximum
# listing() adds each model's largest context the lab saw hold (Qwen 4: 327,680) and the largest llm-tune found holding here
# (Kyle 12-08: Qwen 4 at 262,144 by default; the larger ones stay a choice)
SAMPLING_RANGE = {"temperature": (0.0, 2.0), "top_p": (0.0, 1.0), "top_k": (0, 1000), "min_p": (0.0, 1.0), "presence_penalty": (-2.0, 2.0)}
LEVELS = {name: val for name, val, _ in L.THINKING}
DEFAULT_PORT = 8080


def _read(path, empty):
    try:
        with open(path) as f: v = json.load(f)
        return v if isinstance(v, type(empty)) else empty
    except (OSError, ValueError): return empty


def _write(path, doc):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f: json.dump(doc, f, indent=1)
    os.replace(tmp, path)


def kit_configs():
    with open(DEFAULTS_FILE) as f: doc = json.load(f)
    return doc


def load_mine():
    m = _read(MINE, {})
    m.setdefault("version", 1)
    if not isinstance(m.get("overrides"), dict): m["overrides"] = {}
    if not isinstance(m.get("configs"), list): m["configs"] = []
    return m


def settings(c):
    return {k: c.get(k) for k in FIELDS}


def same_reading(a, b):
    """Whether two configs are the same for the lab's reading: every setting but drafting (exact speculative decoding)."""
    norm = lambda c: {k: (c.get(k) or {}) if k == "sampling" else c.get(k) for k in READING_FIELDS}
    return norm(a) == norm(b)


def all_configs():
    """[(config, kit_default or None)]: the kit's eight (with your changes) then yours, in order."""
    doc, mine = kit_configs(), load_mine()
    out = []
    for d in doc["configs"]:
        over = mine["overrides"].get(d["id"]) or {}
        c = dict(d, **{k: v for k, v in over.items() if k in FIELDS + ("name",)})
        out.append((c, d))
    ids = {c["id"] for c, _ in out}
    for c in mine["configs"]:
        if isinstance(c, dict) and c.get("id") and c["id"] not in ids: out.append((dict(c, lab=None), None)); ids.add(c["id"])
    return out


# ------------------------------------------------------------------ checking a config
def validate(raw, base=None):
    """(config, problems): the settings from `raw` (anything not given: from `base`), checked against what the kit can
    run. Never 16-bit K/V; thinking only for a model that takes a level; sampling within the engine's ranges."""
    base = base or {}
    c = {k: raw.get(k, base.get(k)) for k in FIELDS}
    c["name"] = str(raw.get("name", base.get("name")) or "").strip()
    bad = []
    if not c["name"] or len(c["name"]) > 40 or not re.fullmatch(r"[\w .,()+'&/-]+", c["name"]): bad.append("name: 1 to 40 letters, digits, spaces or . , ( ) + ' & / -")
    info = L.POLY.get(c["model"]) if isinstance(c["model"], str) and not L.is_obsolete(c["model"]) else None
    if not info: bad.append(f"model: one of the kit's models ({', '.join(sorted(n for n in L.POLY if not L.is_obsolete(n)))})")
    if info and info.get("thinking"):
        if c["thinking"] not in LEVELS: bad.append(f"thinking: one of {', '.join(LEVELS)}")
    elif c["thinking"] is not None: c["thinking"] = None
    if not isinstance(c["driver"], bool): bad.append("driver: true (the task driver) or false (plain opencode)")
    if not isinstance(c["ctx"], int) or isinstance(c["ctx"], bool) or not 8192 <= c["ctx"] <= 1048576 or c["ctx"] % 1024:
        bad.append("ctx: a number of tokens from 8,192 up, a multiple of 1,024")
    if info:
        allowed = L.POLY_KV_CHOICES if info["kv"] in L.POLY_KV_CHOICES else (info["kv"],)
        if c["kv"] is None: c["kv"] = info["kv"]
        if c["kv"] not in allowed: bad.append(f"kv: {' or '.join(allowed)} (never 16-bit on an 8 GB card)")
    if c["draft"] not in ("auto", True, False): bad.append("draft: auto, true or false")
    if info and c["draft"] is True and info["draft_kind"] not in ("file", "own"): bad.append("draft: this model has no draft model")
    s = c["sampling"] if c["sampling"] is not None else {}
    if not isinstance(s, dict): bad.append("sampling: an object (empty: the maker's own)"); s = {}
    clean = {}
    for k, v in s.items():
        if k not in SAMPLING_RANGE: bad.append(f"sampling: {k} is not one of {', '.join(SAMPLING_RANGE)}"); continue
        lo, hi = SAMPLING_RANGE[k]
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not lo <= v <= hi or (k == "top_k" and v != int(v)):
            bad.append(f"sampling: {k} from {lo} to {hi}" + (" (a whole number)" if k == "top_k" else "")); continue
        clean[k] = int(v) if k == "top_k" else float(v)
    c["sampling"] = clean
    return c, bad


def serving_key(c):
    """What llm-tune --configs measures one engine setting by: the model file, context, K/V cache and drafting (thinking
    and the driver do not change the engine's speed, so Fastest, Strong and Stronger share one)."""
    d = c.get("draft")
    return f"{c['model']}|ctx={c['ctx']}|kv={c['kv']}|draft={'auto' if d == 'auto' else 'on' if d else 'off'}"


def check_key(c, st=None):
    """The key of the check whose speeds a card shows: serving_key, plus "|keep_free=on" while the keep-8-GB-free mode is
    on (Kyle 12-08: "[the laptop's] own tuning can determine the speed it allows": llm-tune --configs then measures with it on)."""
    return serving_key(c) + ("|keep_free=on" if L.keep_free_on(L.load_state() if st is None else st) else "")


def checks_for(c, checks, st=None):
    """(the check for this config's speeds in the RAM mode in use, the check for whether its context fits): the second
    falls back to the default mode's check, since the fit is the GPU's (the keep-free mode changes only the RAM)."""
    own = checks.get(check_key(c, st))
    return own, own or checks.get(serving_key(c))


def load_checks():
    return _read(CHECKS, {})


def save_check(key, rec):
    doc = load_checks(); doc[key] = rec; _write(CHECKS, doc)


def tune_first(c):
    """Whether a config starts only after a tuning run here showed it fits (Kyle 12-04: Strongest needs a tuning run to
    see how it fits this card): a kit config marked tune_first, and any config on such a config's model file (a copy of
    Strongest, or one of yours switched to its model, is no way around it)."""
    if c.get("tune_first"): return True
    return c.get("model") in {d["model"] for d in kit_configs()["configs"] if d.get("tune_first")}


def tune_gate(c, chk):
    """Why this config may not start yet, or None. A tune_first config needs llm-tune --configs' check of its engine
    setting to have passed at the config's own context: no check, a failed one, or one that only fit at a smaller context
    keeps it closed (a missed fit stops; it never starts at a smaller context instead)."""
    if not tune_first(c): return None
    ctx = f"{c['ctx']:,}" if isinstance(c.get("ctx"), int) else "its"
    if not chk: return f"Run tuning first: it starts once tuning shows it fits this laptop at {ctx} tokens"
    held = chk.get("ctx_held")
    if chk.get("ok") and held and held >= c["ctx"]: return None
    if chk.get("ok") and held: return f"Tuning showed {ctx} tokens do not fit here (only {held:,}): it does not start at a smaller context"
    return f"Tuning did not show it fitting here ({chk.get('note') or 'see the tuning log'}): it starts only after a tuning run that fits"


# ------------------------------------------------------------------ what the dashboard shows
def found_models(st):
    """{file name: path} for the kit's PolyStrata model files found here."""
    out = {}
    for m in L.scan_models(st):
        if m.get("name") in L.POLY and m["name"] not in out: out[m["name"]] = m["path"]
    return out


def download_view(name, st, queue):
    d = L.download_entry(name)
    if not d: return None
    miss = L.missing_files(d, st)
    q = next((e for e in queue.get("downloads") or [] if e.get("key") == d["files"][0][0]), None)
    return {"file": d["files"][0][0], "label": d["label"], "bytes": sum(f[1] for f in miss), "files": [f[0] for f in miss],
            "free": L.disk_free(L.target_dir(d, st)), "keep_free": L.DISK_MARGIN,
            "status": q.get("status") if q else None, "error": q.get("error") if q else None}


def model_label(name):
    info = L.POLY.get(name) or {}
    return f"{info.get('family', name)} {info.get('size', '')}".strip()


def speed_view(chk):
    """The speeds llm-tune --configs measured here for this engine setting, or None (the dashboard then says: run tuning)."""
    if not chk: return None
    return {k: chk.get(k) for k in ("ok", "ctx", "ctx_held", "draft", "draft_compare", "decode", "decode_deep", "prompt", "at", "minutes", "note")}


def fit_here(c, chk=None):
    """The largest context known to fit on this laptop when the config's own does not, else None: the setups' check's
    (ctx_held), or llm-tune's record for the model with its own K/V cache (llm-launch poly_here_ctx, as the launcher
    proposes it: Kyle 12-08, Qwen 4 at 262,144 when it fits, else the largest that fits; a record that never tried the
    config's context does not lower it). A check that held the config's own context wins."""
    chk = chk or {}
    if chk.get("ok") and (chk.get("ctx_held") or 0) >= c["ctx"]: return None
    lows = [chk["ctx_held"]] if chk.get("ctx_held") and chk["ctx_held"] < c["ctx"] else []
    info = L.POLY.get(c.get("model")) or {}
    if info and c.get("kv") in (None, info["kv"]):
        d = chk.get("draft")
        if d is None: d = c["draft"] if isinstance(c.get("draft"), bool) else info.get("draft_default")
        here = L.poly_here_ctx(L.tuned_for(f"{c['model']}|{L.poly_tune_key(bool(d))}"), c["ctx"])
        if here and here < c["ctx"]: lows.append(here)
    return max(lows) if lows else None


def launch_for(c, path, chk=None):
    """The launch this config makes (LM-Dash posts it to /api/start; lmdash-serve gets its fields as arguments)."""
    draft = (chk or {}).get("draft") if c["draft"] == "auto" else c["draft"]
    low = fit_here(c, chk)
    ctx = low if low and not tune_first(c) else c["ctx"]   # tuning found the context does not fit here (fit_here; the
                                                           # terminal proposes the same) -- a tune_first config: never smaller
    return {"engine": "kit", "kitEngine": "polystrata", "modelPath": path, "ctx": ctx, "draft": bool(draft), "kv": c["kv"],
            "thinking": c["thinking"], "sampling": dict(c["sampling"]), "port": DEFAULT_PORT,
            "config": c["id"], "configName": c["name"], "driver": bool(c["driver"])}


def held_here(name):
    """{drafting setting: the largest context llm-tune saw hold on this laptop} for a PolyStrata model file."""
    out = {}
    for draft in (False, True):
        rec = L.tuned_for(f"{name}|{L.poly_tune_key(draft)}") or {}
        if rec.get("max_ctx"): out[draft] = int(rec["max_ctx"])
    return out


def ctx_more(c, chk):
    """{ctx, src} when more than this config's context is known to fit: the largest llm-tune found holding here (its
    drafting setting as checked, else any), else the lab's (the model's ctx_max); None otherwise."""
    info = L.POLY.get(c["model"]) or {}
    here = held_here(c["model"])
    d = (chk or {}).get("draft")
    top = here.get(bool(d)) if d is not None and bool(d) in here else max(here.values(), default=None)
    if top: return {"ctx": top, "src": "here"} if top > c["ctx"] else None
    lab = info.get("ctx_max")
    return {"ctx": int(lab), "src": "lab"} if lab and lab > c["ctx"] else None


def keep_free_view(st=None):
    """The keep-8-GB-free mode for the dashboard's toggle: whether it is on, what it does and what it cost in the lab."""
    st = L.load_state() if st is None else st
    return {"on": L.keep_free_on(st), "gb": round(L.KEEP_FREE_MIB / 1024), "label": f"Keep {round(L.KEEP_FREE_MIB / 1024)} GB of RAM free for other programs",
            "about": (f"Off (the default): a model takes the RAM free when it starts, so open your programs first; it gives RAM back"
                      f" when less than about 3 GB is free. On: it leaves {round(L.KEEP_FREE_MIB / 1024)} GB free for your other programs"
                      f" while it runs and reads more of the model from the SSD, so it writes more slowly; \"Tune this laptop\" then"
                      f" measures each setup's speed with it on. From the next start."),
            "cost": None}


def keep_free(v):
    if v not in ("on", "off"): return {"error": "keep-free: on or off"}
    st = L.load_state(); st["keep_free"] = v == "on"; L.save_state(st)
    return {"keep_free": keep_free_view(st)}


def view(c, base, st, found, checks, queue, poly_ok):
    info = L.POLY.get(c["model"]) or {}
    path = found.get(c["model"])
    own, chk = checks_for(c, checks, st)                  # own: this RAM mode's speeds; chk: whether it fits (either mode)
    changed = bool(base) and settings(c) != settings(base) or (bool(base) and c.get("name") != base.get("name"))
    low = fit_here(c, chk)
    stepped = bool(low)                                                              # it starts at a smaller context here
    gate = tune_gate(c, chk)
    lab = base.get("lab") if base and same_reading(c, base) and not stepped else None
    problems = []
    if not poly_ok: problems.append(L.poly_missing_words(dashboard=True))
    if gate: problems.append(gate)
    elif low:
        problems.append(f"{c['ctx']:,} tokens did not fit here (tuning): it starts at {low:,}")
    elif chk and chk.get("ok") is False and not chk.get("ctx_held"):
        problems.append(f"tuning could not run it here: {chk.get('note') or 'see the tuning log'}")
    sampling = dict(info.get("sampling") or {}); sampling.update(c["sampling"])
    return {
        "id": c["id"], "name": c["name"], "about": c.get("about") or "", "builtin": bool(base), "changed": changed,
        "settings": settings(c), "model_label": model_label(c["model"]), "effort": LEVELS.get(c["thinking"]),
        "sampling_effective": sampling, "sampling_own": not c["sampling"],
        "lab": lab, "lab_state": "measured" if lab else ("stepped" if stepped and base and base.get("lab") else "changed" if base and base.get("lab") else "none"),
        "model_here": bool(path), "download": None if path else download_view(c["model"], st, queue),
        "speed": speed_view(own), "serving_key": check_key(c, st),
        "draft_file": bool(L.poly_draft_file({"name": c["model"], "path": path, "dir": os.path.dirname(path)})) if path else False,
        "launch": launch_for(c, path, chk) if path else None, "problems": problems,
        "tune_first": tune_first(c), "gate": gate, "ctx_more": ctx_more(c, chk),
    }


def models_view(found):
    """The models a config may name (Advanced's menu): the kit's PolyStrata files, those here first."""
    out = []
    for name, info in L.POLY.items():
        if L.is_obsolete(name): continue                  # Kyle 12-08: Ornith is obsolete
        out.append({"file": name, "label": model_label(name), "here": name in found, "thinking": bool(info.get("thinking")),
                    "kv": info["kv"], "kv_choices": list(L.POLY_KV_CHOICES) if info["kv"] in L.POLY_KV_CHOICES else [info["kv"]],
                    "draft": info["draft_kind"] in ("file", "own"), "ctx": info["ctx"], "ctx_max": info.get("ctx_max"),
                    "sampling": dict(info["sampling"]), "experimental": bool(info.get("experimental"))})
    out.sort(key=lambda m: (not m["here"], m["label"]))
    return out


def listing():
    st = L.load_state()
    found = found_models(st)
    checks, queue, poly_ok = load_checks(), L.load_queue(), L.poly_installed()
    doc = kit_configs()
    more = {int(i["ctx_max"]) for i in L.POLY.values() if i.get("ctx_max")} | {x for n in L.POLY for x in held_here(n).values()}
    return {"version": doc.get("version"), "readings_at": doc.get("readings_at"),
            "configs": [view(c, base, st, found, checks, queue, poly_ok) for c, base in all_configs()],
            "models": models_view(found), "levels": [{"name": n, "effort": v, "note": note} for n, v, note in L.THINKING],
            "ctx_choices": sorted(set(CTX_CHOICES) | {x for x in more if 8192 <= x <= 1048576 and not x % 1024}),
            "sampling_keys": list(SAMPLING_RANGE), "active": L.read_active(),
            "poly_installed": poly_ok, "keep_free": keep_free_view(st)}


# ------------------------------------------------------------------ changing them
def _slug(name, taken):
    base = "my-" + (re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:36] or "config")
    sid, n = base, 2
    while sid in taken: sid, n = f"{base}-{n}", n + 1
    return sid


def save(raw):
    """A kit config's id: your change to it (kept apart; reset brings the kit's back). Else a config of your own (a new
    id, or the id of one of yours to change it). {"config": ...} or {"error": ...}."""
    if not isinstance(raw, dict): return {"error": "a JSON object"}
    mine = load_mine()
    kit = {d["id"]: d for d in kit_configs()["configs"]}
    cid = raw.get("id")
    if cid in kit and not raw.get("as_new"):
        base = dict(kit[cid], **(mine["overrides"].get(cid) or {}))
        c, bad = validate(raw, base)
        if bad: return {"error": "; ".join(bad)}
        over = {k: c[k] for k in FIELDS + ("name",) if c[k] != kit[cid].get(k)}
        if over: mine["overrides"][cid] = over
        else: mine["overrides"].pop(cid, None)
        _write(MINE, mine)
        return {"config": dict(kit[cid], **over, id=cid)}
    own = {x.get("id"): x for x in mine["configs"] if isinstance(x, dict)}
    base = own.get(cid) if cid in own and not raw.get("as_new") else (kit.get(raw.get("base")) or own.get(raw.get("base")) or {})
    c, bad = validate(raw, base)
    if bad: return {"error": "; ".join(bad)}
    if cid in own and not raw.get("as_new"):
        c["id"] = cid; mine["configs"] = [dict(c, about=own[cid].get("about", "")) if x.get("id") == cid else x for x in mine["configs"]]
    else:
        c["id"] = _slug(c["name"], set(kit) | set(own))
        c["about"] = f"Your own config (from {base.get('name')})." if base.get("name") else "Your own config."
        mine["configs"].append(c)
    _write(MINE, mine)
    return {"config": c}


def reset(cid):
    mine = load_mine()
    if cid not in {d["id"] for d in kit_configs()["configs"]}: return {"error": f"{cid} is not one of the kit's configs"}
    mine["overrides"].pop(cid, None); _write(MINE, mine)
    return {"reset": cid}


def delete(cid):
    mine = load_mine()
    before = len(mine["configs"])
    mine["configs"] = [x for x in mine["configs"] if not (isinstance(x, dict) and x.get("id") == cid)]
    if len(mine["configs"]) == before: return {"error": f"{cid} is not one of your own configs (the kit's own can be reset, not deleted)"}
    _write(MINE, mine)
    return {"deleted": cid}


def config_by_id(cid):
    return next(((c, b) for c, b in all_configs() if c["id"] == cid), (None, None))


def launch(cid):
    c, _ = config_by_id(cid)
    if not c: return {"error": f"no config {cid}"}
    found = found_models(L.load_state())
    if c["model"] not in found: return {"error": f"{c['model']} is not here yet: download it first"}
    chk = checks_for(c, load_checks())[1]
    gate = tune_gate(c, chk)
    if gate: return {"error": f"{c['name']}: {gate}"}
    return {"launch": launch_for(c, found[c["model"]], chk)}


def main(argv):
    cmd = argv[0] if argv else "list"
    if cmd == "list": out = listing()
    elif cmd == "save": out = save(json.loads(sys.stdin.read() or "null"))
    elif cmd in ("reset", "delete", "launch") and len(argv) > 1: out = {"reset": reset, "delete": delete, "launch": launch}[cmd](argv[1])
    elif cmd == "keep-free" and len(argv) > 1: out = keep_free(argv[1])
    else:
        print(__doc__); return 2
    print(json.dumps(out))
    return 1 if isinstance(out, dict) and "error" in out else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
