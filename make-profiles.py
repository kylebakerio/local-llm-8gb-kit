#!/usr/bin/env python3
"""Write LM-Dash's config and launch profiles for the models on this machine (run by install-lmdash.sh; safe to re-run
after downloading another model).

  make-profiles.py [--lab ~/llm-lab]

  - <lab>/dashboard/dashboard.config.json, when there is none: the PrismML llama-server at ~/llama-prism, ~/models,
    the dashboard on 127.0.0.1:3000 only (its API can start programs; nothing else on the network should reach it).
    Always: "launcher": {"kit": <this folder>} (added to a config that has none), so LM-Dash finds the kit -- its agent
    setup for opencode and its lmdash-serve, which starts the PolyStrata / EXL3 models.
  - <lab>/logs/profiles.json: one profile per tested model file found (Hugging Face downloads and ~/models), with MTP
    on and off where the file has an MTP head, each at the context tested to fit in 8 GB, the K/V cache llm-launch
    would use there (q8_0 where it holds that context, q4_0 where it does not; never f16), the model's own recommended
    sampling written out in full, and the image projector (when it is next to the model) on the CPU. The one llm-launch
    proposes is marked kitDefault (its MTP default). Profiles you made yourself are kept; ones this script made before
    are updated.
  - the mixture-of-experts models the kit runs on PolyStrata (2026-12-02), and the tested EXL3 model: LM-Dash starts
    them through this kit's lmdash-serve (engine "kit"), as llm-launch would -- the default context (kitDefault) and the
    larger one the lab saw hold, drafting as llm-launch proposes it; for Inkling 2 Mini the thinking level (balanced,
    0.4, unless LM-Dash's Simple launcher is told another).
The numbers and settings come from llm-launch.py (the same folder), so the launcher and the dashboard agree."""
import importlib.util, json, os, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("llm_launch", os.path.join(HERE, "llm-launch.py"))
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
TAG = "llm-launch preset"          # marks the profiles this script owns (config.note)
FLAG_FIELDS = {"--temp": "temp", "--top-k": "topK", "--top-p": "topP", "--min-p": "minP",
               "--presence-penalty": "presencePenalty", "--repeat-penalty": "repeatPenalty"}


def sampling_fields(model):
    flags = L.sampling_args(model)
    fields, rest = {}, []
    i = 0
    while i < len(flags):
        f = flags[i]; v = flags[i + 1] if i + 1 < len(flags) else None
        if f in FLAG_FIELDS: fields[FLAG_FIELDS[f]] = float(v)
        else: rest += [f, v]
        i += 2
    return fields, rest


# short, typeable profile names: <model>[-mtp]-<context in thousands>k, e.g. bonsai2.5-27b-97k (lmdash-cli start takes a prefix)
SLUG = {"Ternary-Bonsai-2.5-27B-PTQ1_0.gguf": "bonsai2.5-27b", "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf": "bonsai2.5-27b",
        "Ornith-1.5-9B-Q4_K_M.gguf": "ornith1.5-9b", "Ternary-Bonsai-2-9B-PTQ1_0.gguf": "bonsai2-9b",
        "Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf": "bonsai2-9b", "Ternary-Bonsai-2-9B-PQ2_0.gguf": "bonsai2-9b",
        "Ternary-Bonsai-2-9B-Q2_0.gguf": "bonsai2-9b",
        "Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0-mtp.gguf": "bonsai2.5-27b-uncensored",
        "Qwen3.8-27B-UD-IQ1_S.gguf": "qwen3.8-27b-iq1s", "Qwen3.8-27B-UD-IQ1_M.gguf": "qwen3.8-27b-iq1m"}


def nice(name):
    return SLUG.get(name) or re.sub(r"[^a-z0-9.]+", "-", re.sub(r"\.gguf$", "", name.lower())).strip("-")


def profiles_for(model):
    rec = L.RECOMMENDED.get(model["name"])
    if not rec: return {}
    meta = L.gguf_meta(model["path"])
    has_mtp = bool(meta.get("nextn_predict_layers"))
    proj = L.projector_for(model)
    fields, rest = sampling_fields(model)
    tuned = L.load_tuned()
    out = {}
    # the MTP choice llm-launch proposes (choose(): the entry's mtp_default, else on unless MTP leaves no room)
    tight = bool(rec.get("mtp_off")) and "mtp_on" in rec and not rec["mtp_on"]
    mtp_default = bool(rec.get("mtp_default", not tight)) and has_mtp
    for mtp in ([True, False] if has_mtp else [False]):
        ctx = rec.get("mtp_on" if mtp else "mtp_off")
        if not ctx: continue
        kv = L.kv_for_context(model["name"], mtp, ctx, ctx, tuned.get(f"{model['name']}|{L.setting_key(model['name'], mtp, False, proj, L.KV_DEFAULT)}"))
        cfg = {"modelPath": model["path"], "build": "prism", "ctx": ctx, "ngl": 999, "port": 8080, "devices": [],
               "fa": True, "cacheK": kv, "cacheV": kv, "jinja": True, "verbosity": 3,
               "argString": " ".join(["-np", "1", "-fit", "off"] + rest),
               "note": TAG, "kitDefault": mtp == mtp_default, **fields}
        if mtp:
            n = next((v for k, v in L.DRAFT_N.items() if model["name"].startswith(k)), 2)
            cfg.update(specType="draft-mtp", specDraftNMax=n, specDraftNMin=0)
            cfg["argString"] += f" --spec-draft-p-min 0 -ctkd {kv} -ctvd {kv}"
        if proj:
            cfg.update(mmprojPath=proj, mmprojOffload=False)      # images on the CPU (turn Images on in the launcher)
        label = f"{nice(model['name'])}{'-mtp' if mtp else ''}-{ctx // 1000}k"
        out[label] = cfg
    return out


def kit_engine_profiles(model, st=None):
    """Profiles LM-Dash starts through lmdash-serve (engine "kit"): a PolyStrata model at its default context (the one
    llm-launch proposes) and the larger one the lab saw hold, drafting as llm-launch proposes it, Inkling's thinking level
    balanced; the tested EXL3 model with MTP off and on at the contexts the lab measured. {} for anything else."""
    st = st if st is not None else L.load_state()
    out = {}
    if model.get("engine") == "exl3":
        rec = L.EXL3_RECOMMENDED.get(model["exl3"]["sig"])
        if not rec: return {}
        has = bool(model["exl3"]["mtp"]); dflt = bool(rec.get("mtp_default", True)) and has
        for mtp in ([False, True] if has else [False]):
            ctx = (rec.get("ctx") or {}).get("mtp_on" if mtp else "mtp_off")
            if not ctx: continue
            out[f"{L.model_id(model['name'])}{'-mtp' if mtp else ''}-{ctx // 1000}k"] = {
                "engine": "kit", "kitEngine": "exl3", "modelPath": model["path"], "ctx": ctx, "draft": mtp, "port": 8080,
                "note": TAG, "kitDefault": mtp == dflt}
        return out
    info = L.POLY.get(model["name"])
    if not info: return {}
    c = L.poly_default_config(st, model)
    base = L.poly_default_ctx(model, {"mtp": c["mtp"]})
    more = L.poly_larger_ctx(model, {"mtp": c["mtp"]})
    for ctx, dflt in [(base, True)] + ([(more, False)] if more else []):
        cfg = {"engine": "kit", "kitEngine": "polystrata", "modelPath": model["path"], "ctx": ctx, "draft": bool(c["mtp"]),
               "port": 8080, "kv": info["kv"], "note": TAG, "kitDefault": dflt}
        if info.get("thinking"): cfg["thinking"] = L.THINKING_DEFAULT
        out[f"{L.model_id(model['name'])}-{ctx // 1000}k"] = cfg
    return out


def kit_launcher(cfg):
    """dashboard.config.json with "launcher": {"kit": <this folder>} where it names none, and "imagesDefault": false where it
    says nothing (Kyle 12-08: on this laptop the launcher's Images switch starts off; the lab's starts on), its other keys
    as they are."""
    out, changed = dict(cfg), False
    if "imagesDefault" not in out: out["imagesDefault"] = False; changed = True
    lau = out.get("launcher") if isinstance(out.get("launcher"), dict) else {}
    if lau.get("kit") is None: out["launcher"] = dict(lau, kit=HERE); changed = True
    return out, changed


def main():
    lab = os.path.expanduser(sys.argv[sys.argv.index("--lab") + 1] if "--lab" in sys.argv else "~/llm-lab")
    dash, logs = os.path.join(lab, "dashboard"), os.path.join(lab, "logs")
    os.makedirs(logs, exist_ok=True)
    cfg_file = os.path.join(dash, "dashboard.config.json")
    if not os.path.exists(cfg_file):
        server = L.find_server(L.load_state())
        cfg = {"listenHost": "127.0.0.1", "port": 3000, "modelsRoot": "~/models",
               "llamaServerBuilds": [{"id": "prism", "label": "PrismML llama.cpp", "path": server}], "launcher": {"kit": HERE},
               "imagesDefault": False}
        with open(cfg_file, "w") as f: json.dump(cfg, f, indent=2)
        print(f"wrote {cfg_file} (llama-server: {server})")
    else:
        try:
            with open(cfg_file) as f: cfg = json.load(f)
        except (OSError, ValueError): cfg = None
        if isinstance(cfg, dict):
            cfg, changed = kit_launcher(cfg)
            if changed:
                with open(cfg_file + ".tmp", "w") as f: json.dump(cfg, f, indent=2)
                os.replace(cfg_file + ".tmp", cfg_file)
                print(f"{cfg_file}: launcher.kit = {HERE} (LM-Dash finds the kit's agent setup and its lmdash-serve there)")
    pf = os.path.join(logs, "profiles.json")
    try: doc = json.load(open(pf))
    except (OSError, ValueError): doc = {"version": 3, "profiles": {}}
    doc.setdefault("version", 3); profs = doc.setdefault("profiles", {})
    for k in [k for k, v in profs.items() if (v.get("config") or {}).get("note") == TAG]: del profs[k]
    now = int(time.time() * 1000); made = []
    chosen = {}
    st = L.load_state()
    for m in L.scan_models(st):
        if L.is_obsolete(m["name"]): continue                # Kyle 12-08: Ornith is obsolete: no profile
        for label, c in {**profiles_for(m), **kit_engine_profiles(m, st)}.items():
            # one profile per model and MTP choice: a file with an MTP head run with MTP off is the same as the plain file
            # (and a tested file wins over an inferred one: PTQ1_0 over PQ2_0 / Q2_0 for Bonsai 2 9B)
            if label in chosen:
                prev = os.path.basename(chosen[label]["modelPath"]); cur = os.path.basename(c["modelPath"])
                rank = lambda n: (bool(L.RECOMMENDED.get(n, {}).get("inferred")), "mtp" in n.lower())
                if rank(prev) <= rank(cur): continue
            chosen[label] = c
    for label, c in sorted(chosen.items()):
        profs[label] = {"config": c, "savedAt": now, "lastLoadedAt": None}; made.append((label, c["modelPath"]))
    tmp = pf + ".tmp"
    with open(tmp, "w") as f: json.dump(doc, f, indent=2)
    os.replace(tmp, pf)
    if made:
        print(f"{len(made)} launch profile(s) in {pf}:")
        for label, p in made: print(f"   {label}")
    else:
        print("No tested model files found yet. Download one (python3 llm-launch.py, then d), then run this again.")


if __name__ == "__main__":
    main()
