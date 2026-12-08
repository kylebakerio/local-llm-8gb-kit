#!/usr/bin/env python3
"""llm-tune: measure, on THIS machine, how much context a model fits in the GPU and how fast it runs.

    python3 llm-tune.py            (or: llm-tune)    every model found, every MTP setting, the ones not measured yet;
                                                     it asks whether to run the fit test, the speed test, or both
    llm-tune --fit                                   the fit test only (does it load, the largest context that holds)
    llm-tune --speed                                 the speed test only (at the context the fit test found)
    llm-tune --redo                                  measure again what was measured before
    llm-tune --one                                   pick one model and its settings (MTP, images on the CPU or the GPU)
    llm-tune --auto FILE...                          the fit test of these model files' default configs (what llm-launch
                                                     proposes), with no questions; exits 5 (and measures nothing) while a
                                                     launcher session is open, the GPU is in use, or the laptop is on battery
    llm-tune --max-context                           also find the largest context each PolyStrata model holds here, up to
                                                     the model's own maximum (Qwen 4: 1,048,576 tokens): a search, at most
                                                     120 minutes per model (with --auto FILE...: those models, no questions)
    llm-tune --qwen4 [--redo]                        compare the Qwen 4 sizes downloaded here (writing speed short and after a
                                                     48K prompt, the largest context each holds) and save which one the
                                                     launcher recommends: UD-IQ4_XS unless UD-IQ3_XXS writes at least 25%
                                                     faster after the 48K prompt or holds a larger context
    llm-tune --configs [ID...]                       the dashboard's saved configs (all, or these): a short check of
                                                     each engine setting they use -- drafting off vs on where there is a
                                                     draft model (the faster is kept), the config's context filled (one
                                                     step down if it does not fit), writing and reading speed; minutes,
                                                     at most 30 per setting; no questions
    (they combine: llm-tune --fit --one, llm-tune --speed --redo, ...)

Settings measured for a model: MTP off, plus MTP on when it has an MTP head, in its file or as a separate head file
next to it (llama-server loads that file as the draft model); when MTP on does not fit, MTP off is measured right after.
K/V cache (never f16; Kyle 11-27): q8_0 where it holds the context the kit gives the model, q4_0 only where it does not.
For a dense model with a known context (tested, or measured here with q4_0) the q8_0 test is one check at that context;
when it does not hold, q4_0 is measured as before. A dense model with no known context is measured with q4_0 first, then
q8_0 is checked at the context q4_0 found.

For each model and setting:
  1. FIT: first checks that enough system RAM is free (a server short of it would load, pass the GPU check, then
     swap). Then finds the largest context that loads
     (by halving the range), fills it to 97% with real text, then sends requests at a few depths -- llama.cpp takes a
     little more memory the first time it meets each kind of request, and a context filled to the last megabyte can
     crash on that later -- stepping down until all of it holds. The suggestion leaves at least 64 MiB of the GPU free.
     It also records the lowest free RAM, any swapping, and how often the server had to read its weights back from
     disk (major page faults: what running short of RAM looks like for weights mapped from the file) while the context
     was full.
  2. SPEED: reading and writing speed (tokens per second) at 4k, 32k and near the maximum, three answers per depth,
     with the model's own recommended sampling, at the context the fit test suggested. The GPU first cools (up to 4
     minutes) for a 4k number on a cool card; 4k is measured again at the end, after the long run. Laptop GPUs slow
     themselves down when hot: the run records the temperature, the clock and how often the GPU slowed itself, and says
     how much speed heat cost (and what helps).
  3. Saves the result in ~/.config/llm-launch/tuned.json; llm-launch then suggests this machine's number and shows
     its speed and heat.

Close other programs that use the GPU first (nvidia-smi shows them), and the ones that use a lot of RAM (a web browser)
before measuring a model that runs partly from RAM; keep the desktop on the Intel graphics (Pop's Compute or Hybrid
graphics mode). Roughly, per model and setting: fit 5-15 minutes, speed 10-15; most of it is reading long prompts.
Ctrl-C stops it and the server.

The mixture-of-experts models run on PolyStrata (when it is installed): each is measured with the launch config
llm-launch gives it by default (full quality, its drafting default, the 8-bit K/V cache, the RAM budget). PolyStrata
starts at any context and fails only when a request grows past what fits (no VRAM for the attention cache), so the
check is a prompt filling 97% of the context, then requests at 2,048 and min(32,768, a third of it) tokens, on the
server it started; it holds only if all three answer and the server stays up. The quick check (the default) starts at
the model's default context (Kyle 11-28, latest: 131,072 for the measured files, about 3-7 minutes of reading; Qwen 4:
262,144, Kyle 12-08), then 65,536 if that does not hold (Qwen 4: then the largest between 65,536 and 262,144). The
search for the largest context (Kyle 12-07) runs when asked for here ("Also find the largest context?", or
--max-context) or for a model whose larger context was chosen in the launcher ("Use up to ...
tokens?"): it starts at an estimate from this laptop's free GPU memory and RAM, tries the model's own maximum once that
holds, then halves the range between the largest that held and the smallest that did not, to 32,768 tokens (65,536
above 262,144), within 120 minutes per model. Then writing speed short and after about 24,000 tokens, and reading speed.
Saved: the largest that held (max_ctx) and the context proposed, no more than the model's default (suggested: 131,072;
Qwen 4: 262,144, Kyle 12-08); the launcher offers the larger one where it held.
Python 3.8+, standard library only; uses llm-launch.py from the same folder.
"""
import contextlib, glob, importlib.util, json, os, re, signal, subprocess, sys, threading, time, urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("llm_launch", os.path.join(HERE, "llm-launch.py"))
L = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(L)
B, D, R, N = L.B, L.D, L.R, L.N
TUNED = os.path.join(L.STATE_DIR, "tuned.json")
PORT = int(os.environ.get("LLM_TUNE_PORT") or 8095)     # the port llm-tune's own engine listens on (another when 8095 is taken)
HEADROOM_MIB = 64
CURRENT = [None]
IDLE_C = [None]        # the GPU's temperature when this run started (the cool-down aims near it)


# ------------------------------------------------------------------ GPU memory (nvidia-smi)
def gpu_index():
    """The NVIDIA GPU to measure: the only one, or the one with the most memory (a laptop dGPU)."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip().splitlines()
    rows = [[x.strip() for x in l.split(",")] for l in out if l.strip()]
    if not rows: sys.exit(f"{R}nvidia-smi lists no GPU{N}")
    best = max(rows, key=lambda r: int(r[2]))
    return best[0], best[1], int(best[2])


def mem(idx):
    out = subprocess.run(["nvidia-smi", "-i", idx, "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip()
    used, free = (int(x.strip()) for x in out.split(","))
    return used, free


# ------------------------------------------------------------------ heat: temperature, clocks, slowdowns (nvidia-smi)
HEAT_FIELDS = ["temperature.gpu", "clocks.sm", "clocks.max.sm", "power.draw", "utilization.gpu",
               "clocks_throttle_reasons.sw_thermal_slowdown", "clocks_throttle_reasons.hw_thermal_slowdown",
               "clocks_throttle_reasons.hw_power_brake_slowdown"]
BUSY_PCT = 50          # samples with the GPU at least this busy count for clocks (an idle GPU clocks down by design)
COOL_WAIT_S = 240      # longest wait for the GPU to cool before the cool-card measurement


def _num(x):
    try: return float(x)
    except (TypeError, ValueError): return None


def heat_now(idx, fields=None):
    """One reading: {temp, sm, max_sm, power, util, thermal, brake} (thermal / brake: the GPU is slowing itself for heat /
    because the charger cannot keep up; None when the driver does not report them)."""
    fields = fields or HEAT_FIELDS
    r = subprocess.run(["nvidia-smi", "-i", idx, "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=15)
    if r.returncode or not r.stdout.strip():
        if fields is HEAT_FIELDS: return heat_now(idx, HEAT_FIELDS[:5])      # an older driver: no slowdown reasons
        return None
    v = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
    act = lambda i: (v[i].lower() == "active") if len(v) > i and v[i] not in ("[N/A]", "N/A") else None
    sw, hw, brake = act(5), act(6), act(7)
    return {"t": time.time(), "temp": _num(v[0]), "sm": _num(v[1]), "max_sm": _num(v[2]), "power": _num(v[3]),
            "util": _num(v[4]), "thermal": (bool(sw or hw) if (sw is not None or hw is not None) else None), "brake": brake}


class HeatLog:
    """GPU temperature, clock and slowdown reasons every 2 s, for one model + setting (fit and speed)."""
    def __init__(self, idx):
        self.idx, self.samples, self._stop = idx, [], threading.Event()
    def __enter__(self):
        def run():
            while not self._stop.is_set():
                try:
                    h = heat_now(self.idx)
                    if h: self.samples.append(h)
                except Exception: pass
                self._stop.wait(2)
        self._t = threading.Thread(target=run, daemon=True); self._t.start(); return self
    def __exit__(self, *a):
        self._stop.set(); self._t.join()

    def stats(self, t0=None, t1=None):
        """Over [t0, t1]: peak and average temperature, the share of busy time the GPU slowed itself for heat (and for
        the charger), and its average clock while busy."""
        w = [s for s in self.samples if (t0 is None or s["t"] >= t0) and (t1 is None or s["t"] <= t1)]
        busy = [s for s in w if (s["util"] or 0) >= BUSY_PCT and s["sm"]]
        temps = [s["temp"] for s in w if s["temp"] is not None]
        share = lambda key: (sum(1 for s in busy if s[key]) / len(busy)) if busy and any(s[key] is not None for s in busy) else None
        pw = [s["power"] for s in busy if s["power"] is not None]
        return {"peak_c": max(temps) if temps else None, "avg_c": round(sum(temps) / len(temps)) if temps else None,
                "slowed": share("thermal"), "brake": share("brake"),
                "clock": round(sum(s["sm"] for s in busy) / len(busy)) if busy else None,
                "power_w": round(sum(pw) / len(pw), 1) if pw else None, "busy_n": len(busy)}

    def cool_clock(self):
        """The GPU's clock under load while it was NOT slowing itself for heat (90th percentile), None if it always was."""
        c = sorted(s["sm"] for s in self.samples if (s["util"] or 0) >= BUSY_PCT and s["sm"] and s["thermal"] is False)
        return round(c[int(len(c) * 0.9) - 1 if len(c) > 1 else 0]) if c else None

    def max_clock(self):
        return next((round(s["max_sm"]) for s in reversed(self.samples) if s["max_sm"]), None)


def cool_down(idx, target):
    """Wait (up to COOL_WAIT_S) for the GPU to cool to `target` °C; returns the temperature it reached."""
    h = heat_now(idx); t = h and h["temp"]
    if t is None or t <= target: return t
    print(f"   letting the GPU cool from {t:.0f} °C toward {target:.0f} °C first (for a cool-card number) ", end="", flush=True)
    end = time.time() + COOL_WAIT_S
    while time.time() < end:
        time.sleep(10); h = heat_now(idx); t = h and h["temp"]
        print(".", end="", flush=True)
        if t is None or t <= target: break
    print(f" {t:.0f} °C" if t is not None else "")
    return t


def ac_power():
    """True on a charger (the barrel plug or USB-C), False on battery, None if this machine does not say."""
    seen = None
    for d in glob.glob("/sys/class/power_supply/*"):
        try:
            if open(os.path.join(d, "type")).read().strip() in ("Mains", "USB"):
                seen = bool(seen) or open(os.path.join(d, "online")).read().strip() == "1"
        except OSError: pass
    return seen


def power_profile():
    """The power mode in effect (Pop's system76-power profile, else the ACPI platform profile), for the record."""
    try:
        out = subprocess.run(["system76-power", "profile"], capture_output=True, text=True, timeout=10).stdout
        m = re.search(r"Power Profile:\s*(\S+)", out)
        if m: return m.group(1)
    except Exception: pass
    try: return open("/sys/firmware/acpi/platform_profile").read().strip()
    except OSError: return None


def severity(writing_loss, slowed):
    """How much heat cost: from the writing speed lost against a cool card when there is one, else from how much of
    the time the GPU slowed itself."""
    if writing_loss is not None:
        if writing_loss < 0.05 and (slowed or 0) < 0.05: return "none"
        return "little" if writing_loss < 0.10 else "moderate" if writing_loss < 0.30 else "heavy"
    if slowed is None: return None
    return "none" if slowed < 0.05 else "little" if slowed < 0.25 else "moderate" if slowed < 0.60 else "heavy"


def heat_lines(heat, indent="   "):
    """What heat did to this measurement, in words."""
    if not heat: return []
    out = []
    sev = heat.get("severity")
    cool, hot = heat.get("cool") or {}, heat.get("hot") or {}
    head = f"{indent}{B}Heat: {sev or 'unknown'}{N}"
    if heat.get("writing_loss") is not None:
        head += (f". Writing at {L.kshort(hot.get('depth', 4096))}: {cool.get('writing')} t/s on a cool card ({cool.get('temp_c', 0):.0f} °C), "
                 f"{hot.get('writing')} t/s after a long run ({hot.get('temp_c', 0):.0f} °C): {heat['writing_loss']:.0%} slower")
        if heat.get("reading_loss") is not None: head += f"; reading {heat['reading_loss']:.0%} slower"
    out.append(head + ".")
    bits = []
    unreported = (heat.get("writing_loss") or 0) >= 0.10 and (heat.get("slowed") or 0) < 0.05
    if heat.get("peak_c") is not None: bits.append(f"the GPU peaked at {heat['peak_c']:.0f} °C")
    if heat.get("slowed") is not None and not unreported: bits.append(f"slowed itself for heat {heat['slowed']:.0%} of the speed test")
    if heat.get("clock"):
        c = f"its clock averaged {heat['clock']:,} MHz"
        if heat.get("clock_cool"): c += f" ({heat['clock_cool']:,} MHz when it was not slowed)"
        elif heat.get("clock_max"): c += f" (its top clock: {heat['clock_max']:,} MHz)"
        bits.append(c)
    if bits:
        line = "; ".join(bits)
        out.append(f"{indent}   " + line[0].upper() + line[1:] + ".")
    if unreported and cool.get("clock") and hot.get("clock"):
        pw = lambda x: f"{x['power_w']:.0f} W, " if x.get("power_w") is not None else ""
        out.append(f"{indent}   The driver reported no heat slowdown, but the GPU ran at {pw(cool)}{cool['clock']:,} MHz on the cool card and "
                   f"{pw(hot)}{hot['clock']:,} MHz after the long run.")
    if heat.get("brake"): out.append(f"{indent}   {R}The charger could not keep up {heat['brake']:.0%} of the time{N} (the GPU's \"power brake\").")
    return out


HEAT_TIPS = """{B}To lose less speed to heat{N} (then measure again: llm-tune --redo --one):
   - Raise the back of the laptop 2-3 cm (a stand, or a book under the back edge), on a hard, flat surface: not a bed,
     a couch or a lap. The fans pull air in from underneath.
   - Keep the vents clear. On an older laptop, blow the dust out of the vents and fans.
   - A cooling pad (a stand with fans) under the laptop, and a cooler room, both help.
   - Use the full-size charger the laptop came with: a weaker or USB-C charger makes the GPU hold back.
   - Power mode (the top-bar menu): measured in "{profile}". If that is Battery Life or Balanced, try Performance while
     plugged in, and compare. Whether it helps depends on the laptop."""


MAJFLT_TIGHT = 2000   # major page faults during the requests after the full prompt that mean RAM ran short: the weights
                      # kept in RAM are mapped from the model file, so when RAM runs out the kernel drops them and reads
                      # them back from disk (major faults) -- MemAvailable and swap stay quiet while that happens


def majflt(pid, stat=None):
    """The process's major page faults so far (/proc/<pid>/stat field 12), None if unknown."""
    try:
        with open(stat or f"/proc/{pid}/stat") as f: return int(f.read().rsplit(")", 1)[1].split()[9])
    except (OSError, ValueError, IndexError): return None


def swap_used():
    mi = L.meminfo()
    return mi.get("SwapTotal", 0) - mi.get("SwapFree", 0) if mi else None


class Sampler:
    """Lowest free GPU memory while a request runs, and the lowest free system RAM (MemAvailable) and the most swap in
    use (sampled every 0.25 s)."""
    def __init__(self, idx):
        self.idx, self.low, self.ram_low, self.swap_high, self._stop = idx, None, None, None, threading.Event()
    def __enter__(self):
        def run():
            while not self._stop.is_set():
                try:
                    f = mem(self.idx)[1]; self.low = f if self.low is None else min(self.low, f)
                except Exception: pass
                try:
                    mi = L.meminfo()
                    a = mi.get("MemAvailable")
                    if a is not None: self.ram_low = a if self.ram_low is None else min(self.ram_low, a)
                    if "SwapTotal" in mi:
                        sw = mi["SwapTotal"] - mi.get("SwapFree", 0)
                        self.swap_high = sw if self.swap_high is None else max(self.swap_high, sw)
                except Exception: pass
                time.sleep(0.25)
        self._t = threading.Thread(target=run, daemon=True); self._t.start(); return self
    def __exit__(self, *a):
        self._stop.set(); self._t.join()


# ------------------------------------------------------------------ the server
def start(server, model, ctx, s, log):
    p, argv = L.start_server(server, model, ctx, s["mtp"], s["draft_n"], s["proj"], s["proj_gpu"], PORT, log, kv=s.get("kv"))
    CURRENT[0] = p
    ok = L.wait_ready(p, PORT, timeout=900)
    return p, ok and p.poll() is None


def stop():
    L.stop_server(CURRENT[0]); CURRENT[0] = None
    time.sleep(1)


def post(path, body, timeout=3600):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r: return json.loads(r.read())


_SRC = None
def source_text():
    """About 4 MB of real source code: Python's own standard library."""
    global _SRC
    if _SRC is None:
        lib = os.path.dirname(os.__file__); parts, size = [], 0
        for name in sorted(os.listdir(lib)):
            if name.endswith(".py"):
                try: t = open(os.path.join(lib, name), errors="replace").read()
                except OSError: continue
                parts.append(t); size += len(t)
                if size > 4_000_000: break
        _SRC = "".join(parts)
    return _SRC


_TEXT = None
def text_tokens(n, offset=0):
    """n tokens of real source code (Python's own standard library), tokenized by the running server; `offset` starts
    further into it (a prompt that shares nothing with earlier ones, so none of it comes from the server's cache)."""
    global _TEXT
    if _TEXT is None:
        _TEXT = post("/tokenize", {"content": source_text()})["tokens"]
    t = _TEXT[offset % len(_TEXT):] + _TEXT
    while len(t) < n: t = t + _TEXT
    return t[:n]


def ask_at_depth(depth, n_predict, offset=0):
    """A chat request with about `depth` tokens of code before the question; returns llama-server's timings."""
    code = post("/detokenize", {"tokens": text_tokens(depth, offset)})["content"]
    body = {"messages": [{"role": "user", "content": code + "\n\nExplain what the code above does, part by part."}],
            "max_tokens": n_predict}
    r = post("/v1/chat/completions", body)
    return r.get("timings") or {}


# ------------------------------------------------------------------ fit
def fit(server, model, s, idx, native, logdir, info=None):
    """(largest context that held, suggested context, notes). info (a dict) gets the system RAM record: need_mib and
    avail_mib before the search (short_mib when it was not enough: then nothing is started), and while the context was
    full, min_avail_mib, swap_growth_mib and tight. s["check_at"]: no search, only whether that context loads and holds
    (with HEADROOM_MIB of the GPU left at the fullest)."""
    info = {} if info is None else info
    r = L.ram_check(model, s["mtp"], s.get("proj"), s.get("proj_gpu"), kv=s.get("kv"))
    info.update(need_mib=r["need"], avail_mib=r["avail"])
    if r["short"]:
        info["short_mib"] = r["short"]
        return None, None, (f"not enough free system RAM: the model server needs about {L.gib(r['need'])}, plus about "
                            f"{L.gib(L.RAM_HEADROOM_MIB)} for opencode and the desktop; {L.gib(r['avail'])} was free. Close other "
                            f"programs (a web browser often holds 1-3 GB) and measure again")
    swap0 = swap_used()
    def loads(ctx):
        p, ok = start(server, model, ctx, s, os.path.join(logdir, f"fit-{ctx}.log"))
        used = mem(idx)[0] if ok else None
        stop()
        print(f"   {ctx:>7,} tokens: {'loads' if ok else 'does not fit'}" + (f" ({used:,} MiB in use)" if ok else ""), flush=True)
        return ok, used
    def holds(ctx):
        """Fill to 97%, then a short and a medium request on a fresh server (new request shapes take a little more)."""
        p, ok = start(server, model, ctx, s, os.path.join(logdir, f"hold-{ctx}.log"))
        low = None
        try:
            if not ok: return False, None
            with Sampler(idx) as sm:
                post("/completion", {"prompt": text_tokens(int(ctx * 0.97) - 64), "n_predict": 32, "cache_prompt": False})
                f0 = majflt(p.pid)                # the full prompt has touched every weight once: the rest should be in RAM
                for d in (2048, min(32768, ctx // 3)):
                    ask_at_depth(d, 64)
                f1 = majflt(p.pid)
            if f0 is not None and f1 is not None: info["major_faults"] = f1 - f0
            low = sm.low
            if sm.ram_low is not None: info["min_avail_mib"] = sm.ram_low
            if sm.swap_high is not None and swap0 is not None: info["swap_growth_mib"] = max(0, sm.swap_high - swap0)
            return p.poll() is None, low
        except Exception:
            return False, low
        finally:
            stop()
    if s.get("check_at"):
        c = s["check_at"]
        print(f"   checking {c:,} tokens (the context this model gets) with a full prompt and requests at a few depths ...", flush=True)
        ok, u = loads(c)
        ok, low = holds(c) if ok else (False, None)
        if not ok or (low is not None and low < HEADROOM_MIB):
            return None, None, f"the {s.get('kv') or L.KV} K/V cache does not hold {c:,} tokens here" + (f" ({low} MiB of the GPU left)" if ok else "")
        return c, c, f"{low} MiB of the GPU stayed free at the fullest" if low is not None else ""
    lo, hi = 4096, native
    pts = {}
    ok, u = loads(lo)
    if not ok: return None, None, "it does not fit even at 4,096 tokens"
    pts[lo] = u
    ok, u = loads(hi)
    if ok: pts[hi] = u; lo = hi
    while hi - lo > 1024:
        mid = (lo + hi) // 2 // 1024 * 1024
        if mid in (lo, hi): break
        ok, u = loads(mid)
        if ok: pts[mid] = u; lo = mid
        else: hi = mid
    ctx = lo
    while ctx >= 4096:
        print(f"   checking {ctx:,} with a full prompt and requests at a few depths ...", flush=True)
        ok, low = holds(ctx)
        if ok: break
        print(f"   {ctx:,} did not hold; trying {ctx - 2048:,}", flush=True)
        ctx -= 2048
    if ctx < 4096: return None, None, "no context held under a full prompt"
    # suggestion: leave HEADROOM_MIB free, using the memory each 1,000 tokens took during the search
    ks = sorted(pts)
    slope = (pts[ks[-1]] - pts[ks[0]]) / max(1, ks[-1] - ks[0]) if len(ks) > 1 else 0.02
    need = max(0, HEADROOM_MIB - (low if low is not None else HEADROOM_MIB))
    sug = ctx if need == 0 or slope <= 0 else max(4096, int((ctx - need / slope) // 1024 * 1024))
    info["tight"] = bool((info.get("min_avail_mib") is not None and info["min_avail_mib"] < L.RAM_HEADROOM_MIB)
                         or (info.get("swap_growth_mib") or 0) > 256 or (info.get("major_faults") or 0) > MAJFLT_TIGHT)
    note = f"{low} MiB of the GPU stayed free at the fullest" if low is not None else ""
    if info.get("min_avail_mib") is not None: note += f"; {L.gib(info['min_avail_mib'])} of RAM stayed free"
    return ctx, sug, note


# ------------------------------------------------------------------ PolyStrata
# The quick check (the default) fills the model's default context (131,072), then 65,536 only if that does not hold. The
# full search (Kyle 12-07: "Qwen4 35b is built for up to 1 million context ... worth checking whether even more can fit",
# found by a search, not a fixed 262K / 196K / 131K / 65K ladder) runs on request (llm-tune --max-context, or yes to
# "Also find the largest context ...?") or for a model whose larger context was chosen in the launcher: it starts at an
# estimate from this laptop's free GPU memory and RAM (poly_estimate), tries the model's own maximum (its file's
# context_length) once that holds, then halves the range between the largest that held and the smallest that did not,
# down to SEARCH_STEP (32,768 up to 262,144, 65,536 above), within SEARCH_BUDGET_MIN minutes per model (an attempt that
# would not finish in the time left is not started: the result then says which range is still open).
QUICK_LOW = 65536                                   # the quick check's one step down
SEARCH = [False]                                    # this run searches for the largest context (--max-context / ask_search)
SEARCH_BUDGET_MIN = 120                             # the search's time limit for one model, in minutes
LAB_CARD_MIB = 7790                                 # the GPU memory the lab's numbers were measured with (the 8 GB card's)
LAB_BUDGET_MIB = 11264                              # and the RAM budget (11 GiB)
POLY_TIME_NOTE = ("A PolyStrata model is checked with one prompt that fills its context: at 131,072 tokens, the default, that "
                  "takes about 3-7 minutes of reading (about 330-740 tokens/s; this laptop may differ); Qwen 4's default, 262,144, "
                  "about twice that. A smaller context is tried only when that one does not hold.")


def search_step(ctx):
    """How close the search gets: 32,768 tokens up to 262,144, 65,536 above."""
    return 32768 if ctx <= 262144 else 65536


def ask_search():
    """Whether this run also searches for the largest context each PolyStrata model holds (asked once; no without a
    terminal)."""
    if not (sys.stdin and sys.stdin.isatty()): return False
    print(f"\n{B}The largest context{N}: llm-tune can also find how much context each PolyStrata model holds on this laptop, up to"
          f" the model's own maximum (Qwen 4: 1,048,576 tokens). It tries larger contexts with a prompt that fills each one, and"
          f" keeps the largest that holds. That takes from 15 minutes to {SEARCH_BUDGET_MIN} (its limit) for each model.")
    return L.yes("Also find the largest context?", default=False)


def poly_needs(rec, what, redo=False, top=None, search=False):
    """needs(), plus: when this run's check starts above where a record's did (`top`: a larger context chosen in the
    launcher) and the record held its own top, its fit is measured again; and when this run searches (`search`, or
    --max-context) and the record has no finished search, it is measured again with the search."""
    f, sp = needs(rec, what, redo)
    if top and what in ("fit", "both") and L.poly_measured_below(rec, top): f = True
    if (search or SEARCH[0]) and what in ("fit", "both") and not ((rec or {}).get("search") or {}).get("done"): f = True
    return f, sp
_CPT = [3.4]                                        # characters per token of the prompt text for this model (calibrated)


class PolyError(Exception):
    """A request PolyStrata refused or did not answer. kind: "vram" (HTTP 400 "no VRAM for the attention cache": the
    context does not fit), "ended" (the server went away mid-request: it does not hold either), "overflow" (the prompt
    was longer than the context: a sizing error, prompt = the server's count), "short" (the long prompt came out well
    short of the context: not a test of it), "error" (anything else: not measured)."""
    def __init__(self, msg, kind="error", prompt=None):
        super().__init__(msg); self.kind, self.prompt = kind, prompt


BASE_USED = [None]          # MiB of the GPU in use when llm-tune started (the level a stopped engine gives back)
IDX = [None]                # the GPU being measured (nvidia-smi's index)


def wait_gpu_free(idx, timeout=90):
    """Until the GPU's memory is back near where it was when llm-tune started (a PolyStrata engine that is still ending
    holds it, and the next one would size its expert cache to less). False when it is not back within timeout."""
    if idx is None or BASE_USED[0] is None: return True
    t0 = time.time()
    while True:
        try: used = mem(idx)[0]
        except Exception: return True
        if used <= BASE_USED[0] + 256: return True
        if time.time() - t0 >= timeout:
            print(f"{R}   the GPU still holds {used:,} MiB ({BASE_USED[0]:,} when llm-tune started){N}", flush=True); return False
        time.sleep(2)


class Progress:
    """While a long request runs: every `every` seconds, how long it has taken so far and about how long it should take."""
    def __init__(self, what, n_tokens, every=30, rate=330):
        self.what, self.n, self.every, self.rate = what, n_tokens, every, rate
        self._stop = threading.Event()
    def __enter__(self):
        t0 = time.time(); expect = self.n / self.rate
        def run():
            while not self._stop.wait(self.every):
                el = time.time() - t0
                print(f"      {self.what} ({self.n:,} tokens): {int(el // 60)} min {int(el % 60):02d} s so far"
                      + (f", about {max(1, round(expect / 60))} min at the lab's speed" if expect >= 60 else ""), flush=True)
        self._t = threading.Thread(target=run, daemon=True); self._t.start(); return self
    def __exit__(self, *a):
        self._stop.set(); self._t.join()


def poly_post(body, timeout=3600):
    try: return post("/v1/chat/completions", body, max(timeout, 3600))
    except urllib.error.HTTPError as e:
        try: msg = e.read().decode(errors="replace").strip()
        except Exception: msg = ""
        if "no VRAM for the attention cache" in msg: kind, n = "vram", None
        elif "exceeds the context window" in msg:
            m = re.search(r"prompt \(?(\d+) tokens", msg); kind, n = "overflow", int(m.group(1)) if m else None
        else: kind, n = "error", None
        raise PolyError(f"HTTP {e.code}: {msg[:300]}", kind, n)
    except (urllib.error.URLError, OSError) as e:     # refused, reset, closed: the server went away during the request
        raise PolyError(f"no answer: {e}", "ended")
    except ValueError as e:
        raise PolyError(f"an answer that could not be read: {e}")


QUESTION = "\n\nExplain what the code above does, part by part."
COUNT = [None]              # the server counts a prompt's tokens (/v1/messages/count_tokens): True / False once known
FILL_AT = {True: 0.97, False: 0.95}   # the long prompt's share of the context: counted exactly, or estimated (more room)


def _code(n_chars, offset):
    src = source_text(); o = offset % max(1, len(src) - 1)
    t = src[o:] + src
    while len(t) < n_chars: t += src
    return t[:n_chars]


def poly_count(content):
    """The token count of a prompt with this user message, by PolyStrata's own tokenizer and template (its Anthropic
    /v1/messages/count_tokens: the model does not run); None where the server has no such endpoint."""
    if COUNT[0] is False: return None
    try:
        n = post("/v1/messages/count_tokens", {"messages": [{"role": "user", "content": content}], "max_tokens": 1}, timeout=900).get("input_tokens")
    except Exception: n = None
    COUNT[0] = isinstance(n, int)
    return n if COUNT[0] else None


def poly_prompt(n_tokens, offset):
    """(the user message, its counted tokens or None): about n_tokens of code and the question. Where the server counts
    tokens, sized to its count (within 0.5% and never above n_tokens); else by the calibrated characters per token."""
    chars = int(n_tokens * _CPT[0])
    content = _code(chars, offset) + QUESTION
    c = poly_count(content)
    if c is None: return content, None
    for _ in range(8):
        if n_tokens * 0.995 <= c <= n_tokens or chars <= 1: break
        chars = max(1, int(chars * n_tokens / c * (0.998 if c > n_tokens else 1.0)))
        content = _code(chars, offset) + QUESTION
        c = poly_count(content)
        if c is None: return content, None
    while c > n_tokens and chars > 1:                 # never more than asked for
        chars = int(chars * 0.99); content = _code(chars, offset) + QUESTION; c = poly_count(content)
        if c is None: return content, None
    _CPT[0] = max(2.0, min(6.0, chars / max(1, c)))
    return content, c


def poly_ask(n_tokens, max_tokens, offset=0, progress=None):
    """A chat request with about n_tokens of code before the question (sized by poly_prompt); the server's own timings."""
    content, counted = poly_prompt(n_tokens, offset)
    body = {"messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, "stream": False}
    t0 = time.time()
    with (Progress(progress, n_tokens) if progress else contextlib.nullcontext()):
        r = poly_post(body, timeout=int(n_tokens / 100) + 600)          # 100 tokens/s at the least (1M: about 3 h)
    tm = r.get("timings") or {}; u = r.get("usage") or {}
    return {"prompt_n": tm.get("prompt_n") or u.get("prompt_tokens"), "pp": round(tm.get("prompt_per_second") or 0, 1),
            "tg": round(tm.get("predicted_per_second") or 0, 2), "wall_s": round(time.time() - t0, 1), "counted": counted}


def poly_calibrate():
    """Characters per token of the prompt text for the model being measured. Where the server counts tokens: a
    16,000-token sample of the long prompt's own text, counted (nothing runs). Else one request with that sample."""
    content = _code(int(16000 * _CPT[0]), FILL_OFFSET) + QUESTION
    c = poly_count(content)
    if c is None:
        r = poly_ask(16000, 4, offset=FILL_OFFSET); c = r.get("prompt_n")
        if not c: return
        _CPT[0] = max(2.0, min(6.0, _CPT[0] * 16000 / c))
    else: _CPT[0] = max(2.0, min(6.0, (len(content) - len(QUESTION)) / max(1, c)))


def poly_start(model, c, ctx, logdir):
    """PolyStrata with the launcher's config at this context: (process, '' when it is up and has part of the model on
    the GPU, 'nogpu' when it loaded without the GPU, else why it did not start). Its process is the one stop() ends."""
    if not wait_gpu_free(IDX[0]): return None, "the GPU did not give back the memory of the last start"
    p, argv = L.start_poly(model, dict(c, ctx=ctx), PORT, os.path.join(logdir, f"polystrata-{ctx}.log"))
    if p is None: return None, "PolyStrata could not be started with this model (its tokenizer could not be prepared)"
    CURRENT[0] = p
    if not (L.wait_ready(p, PORT, timeout=1800) and L.wait_loaded(p, PORT)) or p.poll() is not None:
        return p, "it did not start"
    if not L.poly_gpu_ok(getattr(p, "engine_log", None)): return p, "nogpu"
    return p, ""


def poly_speed():
    """Writing speed for a short prompt and after about 24,000 tokens, with reading speed (on the running server)."""
    short = [poly_ask(256, 128, offset=101 + i) for i in range(3)]
    deep = [poly_ask(24576, 128, offset=3000 * 24576 + 29) for _ in range(2)]     # the second: the same prompt, from the cache
    mid = lambda xs: sorted(x["tg"] for x in xs)[len(xs) // 2]
    return {256: {"reading": round(short[0]["pp"]), "writing": round(mid(short), 1)},
            24576: {"reading": round(deep[0]["pp"]), "writing": round(max(x["tg"] for x in deep), 1)}}


FILL_MIN = 0.94            # the long prompt must reach this share of the context, as the server counts it (the lab's: 0.956)
FILL_OFFSET = 7919          # where in the code the long prompt starts (the calibration reads the same text)


def poly_fill(ctx, n):
    """The long prompt of a hold, checked by the server's own count: sized again and sent once more when it came out
    longer than the context, or short of FILL_MIN of it (the calibration was taken on another part of the text).
    PolyError "short" / "overflow" when the second try is still off: then the context is not measured."""
    for attempt in (0, 1):
        try:
            r = poly_ask(n, 32, offset=FILL_OFFSET, progress="reading the prompt")
        except PolyError as e:
            if e.kind != "overflow" or attempt or not e.prompt: raise
            _CPT[0] *= n / e.prompt * 0.99; continue    # more tokens than asked for: fewer characters per token (and 1% room)
        got = r.get("prompt_n")
        if got and got >= FILL_MIN * ctx: return r
        if attempt or not got: raise PolyError(f"the long prompt came out at {got or 'an unknown number of'} tokens, short of "
                                               f"{FILL_MIN:.0%} of {ctx:,}", "short")
        print(f"   {D}the long prompt came out at {got:,} tokens: sized again and sent once more{N}", flush=True)
        _CPT[0] *= n / got
    raise PolyError("the long prompt could not be sized to the context", "overflow")


def poly_hold(model, c, ctx, logdir, calibrated, after=None):
    """The lab's hold at one context: {ctx, ok, steps, error[, unmeasured]} (and the after() result on the holding
    server). Not holding: a refusal for want of VRAM, or a server that ended. Not measured: anything else."""
    rec = {"ctx": ctx, "ok": False, "steps": []}
    try:
        p, why = poly_start(model, c, ctx, logdir)
        rec["engine_log"] = getattr(p, "engine_log", None)
        if why: rec.update(error=why, **({} if why in ("nogpu", "it did not start") else {"unmeasured": True})); return rec
        if not calibrated[0]: poly_calibrate(); calibrated[0] = True
        n0 = int(ctx * FILL_AT[COUNT[0] is not False]) - 600    # counted exactly: 97%; estimated: 95%
        rec["steps"].append(dict(poly_fill(ctx, n0), n=n0))
        if p.poll() is not None: raise PolyError("the server ended", "ended")
        for i, (n, mt) in enumerate(((2048, 64), (min(32768, ctx // 3), 64))):
            rec["steps"].append(dict(poly_ask(n, mt, offset=7919 * (i + 2)), n=n))
            if p.poll() is not None: raise PolyError("the server ended", "ended")
        rec["ok"] = True
        if after: rec["after"] = after()
    except PolyError as e:
        rec["error"] = str(e)
        if e.kind not in ("vram", "ended"): rec["unmeasured"] = True
    finally:
        stop()
    return rec


def poly_native(model):
    """The model's own maximum context (its file's context_length; 262,144 when the file does not say)."""
    return int(L.gguf_meta(model["path"]).get("context_length") or 262144)


def poly_ladder(model, c, higher=False):
    """The contexts the quick check (poly_fit) tries: the launcher's default for this model and config (Kyle 11-28,
    latest: 131,072; c["tune_top"], from poly_settings: the larger one where it was chosen in the launcher), then 65,536
    if that does not hold; never above the model's own maximum. (`higher`: kept for callers; the larger contexts are the
    search's now, poly_search.)"""
    top = min(c.get("tune_top") or L.poly_default_ctx(model, c), poly_native(model))
    return [top] + ([QUICK_LOW] if top > QUICK_LOW else [])


def poly_fit(model, c, logdir, after=None, higher=False):
    """(the context that held or None, the contexts tried, a note): down poly_ladder, stopping at the first that holds;
    stopped at once when the model loaded without the GPU."""
    ladder = poly_ladder(model, c, higher)
    tried, calibrated = [], [False]
    _CPT[0], COUNT[0] = 3.4, None                      # this model's tokenizer: calibrated, and its count endpoint probed, again
    for i, ctx in enumerate(ladder):
        print(f"   {ctx:,} tokens: starting PolyStrata, then a prompt filling it ...", flush=True)
        rec = poly_hold(model, c, ctx, logdir, calibrated, after)
        tried.append(rec)
        if rec.get("error") == "nogpu":
            return None, tried, "the model loaded without using the graphics card (none of its experts on the GPU): see the message above"
        if rec.get("unmeasured"):
            return None, tried, f"not measured: at {ctx:,} tokens, {rec['error']}"
        if rec["ok"]:
            f = rec["steps"][0]
            print(f"   {B}{ctx:,} tokens hold{N}  {D}(the full prompt read at {f['pp']:,} tokens/s in {f['wall_s'] / 60:.1f} min){N}", flush=True)
            return ctx, tried, ""
        print(f"   {ctx:,} does not hold: {rec.get('error')}", flush=True)
        if i == 0 and ladder[0] > L.POLY_DEFAULT and len(ladder) > 1:
            # Kyle 12-08 (Qwen 4: "262k by default", else the largest that fits): the default above 131,072 did not hold;
            # the low step first, then the largest between it and the default (poly_search, halving)
            low = poly_hold(model, c, ladder[1], logdir, calibrated, after)
            tried.append(low)
            if low.get("error") == "nogpu" or low.get("unmeasured") or not low["ok"]:
                break
            print(f"   {B}{ladder[1]:,} tokens hold{N}: looking for the largest context between it and {ladder[0]:,} ...", flush=True)
            lo, more, _note, _srch = poly_search(model, c, logdir, known_lo=ladder[1], known_hi=ladder[0])
            tried += more
            return max(lo or 0, ladder[1]), tried, ""
    if tried and (tried[-1].get("error") == "nogpu"):
        return None, tried, "the model loaded without using the graphics card (none of its experts on the GPU): see the message above"
    if tried and tried[-1].get("unmeasured"):
        return None, tried, f"not measured: at {tried[-1]['ctx']:,} tokens, {tried[-1]['error']}"
    return None, tried, f"no context held, from {ladder[0]:,} down to {ladder[-1]:,} tokens"


def poly_estimate(model, c, free_mib=None, avail_mib=None):
    """(tokens, why): where the search starts on this laptop. The lab's largest context for this file at the 8 GB card's
    limits (its ctx_lab_max, else ctx_max, else its default), when this laptop's GPU has at least as much free memory as
    the lab's card (LAB_CARD_MIB) and its RAM at least the model's share beside its experts; with less GPU memory free,
    that share of it (the attention cache lives in GPU memory, beside the part of the model the card holds); with too
    little RAM free now, the model's default only. Never above the model's own maximum, a multiple of the search step."""
    info = L.POLY[model["name"]]
    native = poly_native(model)
    lab = min(int(info.get("ctx_lab_max") or info.get("ctx_max") or info["ctx"]), native)
    est, why = lab, f"{lab:,} held in the lab on an 8 GB card with 16 GB of RAM"
    if free_mib is not None and free_mib < LAB_CARD_MIB - 128:
        beside = info["beside_gb"] * 1024
        share = max(0.0, (free_mib - beside) / max(1.0, LAB_CARD_MIB - beside))
        est = int(lab * min(1.0, share))
        why = f"{free_mib:,} MiB of GPU memory free here against the lab card's {LAB_CARD_MIB:,}"
    need = L.poly_server_mib(model["name"]) + 1024
    if avail_mib is not None and avail_mib < need:
        est = min(est, info["ctx"]); why = f"only {L.gib(avail_mib)} of RAM free now (the model's server needs about {L.gib(need)} beside its experts)"
    step = search_step(est)
    est = max(QUICK_LOW, min(native, est // step * step))
    return est, why


def poly_search(model, c, logdir, budget_min=None, after=None, start=None, top=None, known_lo=None, known_hi=None, progress=None):
    """The full search for the largest context this laptop holds: (the largest that held or None, the attempts, a note,
    a summary {done, lo, hi, native, start, why, minutes, budget_min}). Starts at `start` (else poly_estimate), tries the
    model's maximum (or `top`) once something held, else steps down to the default and 65,536; then halves the range
    between the largest that held (lo) and the smallest that did not (hi) to search_step. An attempt that would not finish
    in the time left (SEARCH_BUDGET_MIN, timed from the reading speed measured so far) is not started. `after` runs on the
    first server that holds (the speeds). known_lo / known_hi: a context that already held / did not hold with this config
    (an earlier search that ran out of time: it goes on from there, neither tried again). done: the answer is known to
    the step (or the maximum held). progress(summary so far) runs after each attempt (a stopped search goes on from it)."""
    budget_min = SEARCH_BUDGET_MIN if budget_min is None else budget_min
    info = L.POLY[model["name"]]
    native = min(poly_native(model), top or poly_native(model))
    try: used, free = mem(IDX[0]) if IDX[0] is not None else (None, None)
    except Exception: free = None
    est, why = poly_estimate(model, c, free, L.meminfo().get("MemAvailable")) if start is None else (min(start, native), "chosen")
    t0, tried, calibrated = time.time(), [], [False]
    lo, hi = (known_lo or None), (known_hi or None); rate = [None]; ran_after = [False]; note = ""
    def halve():                     # the next try between the largest that held and the smallest that did not
        step = search_step(lo)
        if hi - lo <= step: return None
        mid = (lo + hi) // 2 // step * step
        mid = mid if mid > lo else lo + step
        return mid if mid < hi else None
    if lo and hi: est, why = halve(), f"going on from an earlier search: {lo:,} held, {hi:,} did not"
    elif lo and est <= lo: est = native if native > lo else None
    _CPT[0], COUNT[0] = 3.4, None
    def minutes_for(ctx):            # reading slows with depth: from the speed measured at depth d, scaled by (1 + n / 400K)
        if not rate[0]: return L.poly_tune_minutes(ctx)
        pp, d = rate[0]; n = 0.97 * ctx
        return n / (pp * (1 + d / 400000) / (1 + n / 400000)) / 60 + 2
    def nxt(ctx, ok):
        if ok and hi is None: return native if ctx < native else None
        if lo is None:                 # nothing held yet: down to the default, then the quick check's low step
            lower = [x for x in (info["ctx"], QUICK_LOW) if x < ctx]
            return lower[0] if lower else None
        return halve()
    ctx = est
    print(f"   {B}Finding the largest context{N} (up to {native:,} tokens, at most {budget_min} minutes): "
          + (f"starting at {est:,} ({why})." if est else f"{lo:,} held already" + (f" and {hi:,} did not." if hi else ", the model's maximum.")), flush=True)
    while ctx:
        left = budget_min - (time.time() - t0) / 60
        if minutes_for(ctx) > left:
            note = f"the time limit ({budget_min} minutes) left {ctx:,} untried"; print(f"   {D}{note}{N}", flush=True); break
        print(f"   {ctx:,} tokens: starting PolyStrata, then a prompt filling it (about {round(minutes_for(ctx))} min) ...", flush=True)
        rec = poly_hold(model, c, ctx, logdir, calibrated, after if (after and not ran_after[0]) else None)
        tried.append(rec)
        if rec.get("error") == "nogpu":
            note = "the model loaded without using the graphics card (none of its experts on the GPU): see the message above"; break
        if rec.get("unmeasured"):
            note = f"not measured: at {ctx:,} tokens, {rec['error']}"; break
        if rec["ok"]:
            f = rec["steps"][0]; rate[0] = (f.get("pp") or 0, f.get("prompt_n") or f.get("n") or ctx) if f.get("pp") else rate[0]
            if rec.get("after") is not None: ran_after[0] = True
            lo = max(lo or 0, ctx)
            print(f"   {B}{ctx:,} tokens hold{N}  {D}(the full prompt read at {f['pp']:,} tokens/s in {f['wall_s'] / 60:.1f} min){N}", flush=True)
        else:
            hi = ctx if hi is None else min(hi, ctx)
            print(f"   {ctx:,} does not hold: {rec.get('error')}", flush=True)
        if progress and lo:
            progress({"done": False, "lo": lo, "hi": hi, "native": native, "start": est or lo, "why": why, "budget_min": budget_min,
                      "minutes": round((time.time() - t0) / 60, 1)})
        ctx = nxt(ctx, rec["ok"])
    done = bool(lo) and (lo >= native or (hi is not None and hi - lo <= search_step(lo)))
    summary = {"done": done, "lo": lo, "hi": hi, "native": native, "start": est or lo, "why": why, "budget_min": budget_min,
               "minutes": round((time.time() - t0) / 60, 1)}
    if not lo and not note: note = f"no context held, from {tried[0]['ctx']:,} down to {tried[-1]['ctx']:,} tokens" if tried else "not measured"
    if lo:
        say = (f"{lo:,} tokens hold here, the model's own maximum" if lo >= native else
               f"{lo:,} tokens hold here; {hi:,} does not" if hi else f"{lo:,} tokens hold here")
        print(f"   {B}Largest context{N}: {say}" + (f" ({note})" if note else "") + f"  {D}({summary['minutes']} min){N}", flush=True)
    return lo, tried, note, summary


# ------------------------------------------------------------------ the RAM arena (Kyle 12-07)
ARENA_BUDGET_MIN = 60          # the arena search's time limit for one context, in minutes
ARENA_RELEASE_MIB = 64         # PolyStrata's own RAM guard gave back more than this: the arena did not fit beside the rest
RELEASE_RE = re.compile(r"host RAM pressure .*released (\d+) MiB")


class RamWatch:
    """While a hold runs: the lowest MemAvailable and the most swap in use (every 0.5 s)."""
    def __init__(self):
        self.low, self.swap_high, self._stop = None, None, threading.Event()
    def __enter__(self):
        def run():
            while not self._stop.is_set():
                mi = L.meminfo(); a = mi.get("MemAvailable")
                if a is not None: self.low = a if self.low is None else min(self.low, a)
                if "SwapTotal" in mi:
                    sw = mi["SwapTotal"] - mi.get("SwapFree", 0); self.swap_high = sw if self.swap_high is None else max(self.swap_high, sw)
                self._stop.wait(0.5)
        self._t = threading.Thread(target=run, daemon=True); self._t.start(); return self
    def __exit__(self, *a):
        self._stop.set(); self._t.join(2)


def arena_released(engine_log):
    """MiB PolyStrata's host-RAM guard gave back during a run (its "host RAM pressure ... released N MiB" lines)."""
    try: return sum(int(m.group(1)) for m in RELEASE_RE.finditer(open(engine_log, errors="replace").read()))
    except (OSError, TypeError): return 0


def poly_arena_search(model, c, ctx, logdir, budget=None, budget_min=None, start=None):
    """The largest --ram-experts-mib (in ARENA_STEP_MIB steps) that holds a prompt filling `ctx` on this machine: the hold
    passes, PolyStrata's own RAM guard gives none of it back (ARENA_RELEASE_MIB), swap grows by 256 MiB at most, and the
    desktop keeps RAM_HEADROOM_MIB free. `budget`: the RAM it may take (default: what is free now, as PolyStrata would see
    it at a start). Starts at `start` (else the budget less what the model needs beside its experts at this context: the
    lab's reserve, else PolyStrata's own 4 GiB), climbs in 512 MiB while it holds, never above the budget less 1 GiB, steps
    down in 512 MiB when the start does not hold (not below the estimate less 2 GiB), then tries 256 MiB between the largest
    that held and the smallest that did not. What it finds is a cap the launcher never goes above.
    Within budget_min (ARENA_BUDGET_MIN). Returns {mib, tried, note, minutes} (mib None when none held)."""
    budget_min = ARENA_BUDGET_MIN if budget_min is None else budget_min
    name = model["name"]
    if budget is None: budget = L.meminfo().get("MemAvailable") or L.suggested_budget_mib() or 8192
    est = max(1024, budget - (L.poly_reserve_mib(name, ctx) or L.POLY_ENGINE_RESERVE_MIB))
    x = start or est
    top, floor = budget - 1024, max(1024, est - 2048)
    t0, tried, calibrated, rate = time.time(), [], [False], [None]
    _CPT[0], COUNT[0] = 3.4, None
    def minutes():
        return (0.97 * ctx / rate[0] / 60 + 2) if rate[0] else L.poly_tune_minutes(ctx)
    def attempt(mib):
        if minutes() > budget_min - (time.time() - t0) / 60: return None
        print(f"   {L.gib(mib)} for its experts: a prompt filling {ctx:,} tokens (about {round(minutes())} min) ...", flush=True)
        sw0 = swap_used() or 0
        with RamWatch() as rw:
            h = poly_hold(model, dict(c, experts_mib=mib), ctx, logdir, calibrated)
        rel = arena_released(h.get("engine_log"))
        f = (h.get("steps") or [{}])[0]
        if f.get("pp"): rate[0] = f["pp"]
        why = (h.get("error") if not h["ok"] else f"PolyStrata gave back {rel:,} MiB of it (too little free RAM)" if rel > ARENA_RELEASE_MIB
               else f"it swapped ({(rw.swap_high or 0) - sw0:,} MiB)" if (rw.swap_high or 0) - sw0 > 256
               else f"only {L.gib(rw.low)} of RAM stayed free" if rw.low is not None and rw.low < L.RAM_HEADROOM_MIB else None)
        ok = h["ok"] and not why
        tried.append({"mib": mib, "ok": ok, "why": why, "released_mib": rel, "ram_low_mib": rw.low, "swap_growth_mib": (rw.swap_high or 0) - sw0,
                      "unmeasured": bool(h.get("unmeasured")), "reading": f.get("pp"), "writing_after": f.get("tg")})
        print(f"   {L.gib(mib)}: " + ("holds" if ok else f"does not hold ({why})"), flush=True)
        return None if h.get("unmeasured") else ok
    held = miss = None; note = ""
    while x <= top:
        r = attempt(x)
        if r is None: note = "stopped: the time limit, or a check that could not be measured"; break
        if r: held = x; x += 512
        else: miss = x; break
    if held is None and miss is not None:
        x = miss - 512
        while x >= floor:
            r = attempt(x)
            if r is None: note = "stopped: the time limit, or a check that could not be measured"; break
            if r: held = x; break
            miss = x; x -= 512
    if held and miss and miss - held > L.ARENA_STEP_MIB and not note:
        r = attempt(held + L.ARENA_STEP_MIB)
        if r: held += L.ARENA_STEP_MIB
        elif r is False: miss = held + L.ARENA_STEP_MIB
    out = {"mib": held, "missed": miss, "tried": tried, "note": note, "minutes": round((time.time() - t0) / 60, 1), "estimate": est, "budget": budget}
    print(f"   {B}RAM for its experts at {ctx:,} tokens{N}: " + (f"{L.gib(held)} (the estimate was {L.gib(est)})" if held else "none held") + (f"; {note}" if note else ""), flush=True)
    return out


def save_arena(model, c, ctx, res, gname=None):
    """Into the model's tuned.json record (its default config's key): arena[ctx] = {mib, budget, measured, ...}."""
    key = f"{model['name']}|{c['key']}"
    rec = load_tuned().get(key) or {"engine": "polystrata", "max_ctx": 0, "suggested": 0, "speed": None, "measured": time.strftime("%Y-%m-%d %H:%M")}
    if res.get("mib"):
        rec.setdefault("arena", {})[str(ctx)] = {"mib": res["mib"], "budget": res["budget"], "estimate": res["estimate"], "missed": res.get("missed"),
                                                 "measured": time.strftime("%Y-%m-%d %H:%M"), "minutes": res["minutes"], "tried": res["tried"]}
        save(key, rec)


def arena_main(names):
    """llm-tune --arena [FILE...]: the RAM arena of each PolyStrata model here (or these), at the context the launcher gives it
    (its default, and the larger one where that was chosen), saved for the launcher."""
    if L.session_active() or L.read_active(): print("a model is running: stop it first, then run llm-tune --arena"); return 5
    if not take_lock(): print("another llm-tune is running: wait for it to finish"); return 5
    if not L.poly_installed(): print("PolyStrata is not installed: bash install-polystrata.sh"); return 1
    st = L.load_state()
    idx, gname, total = gpu_index()
    IDX[0], BASE_USED[0] = idx, mem(idx)[0]
    if ac_power() is False: print("on battery: plug the laptop in first"); return 5
    if not L.port_free(PORT): print(f"port {PORT} is in use (another llm-tune?)"); return 5
    for line in L.desktop_ram_lines(): print(line)
    models = [m for m in L.scan_models(st) if m["name"] in L.POLY and (not names or m["name"] in names)]
    if not models: print("no PolyStrata model to tune here"); return 1
    print(f"{B}RAM for the experts{N}: for each model, the most of the RAM free now that holds a prompt filling its context, in"
          f" {L.ARENA_STEP_MIB} MiB steps, without the engine giving any back or the laptop swapping. Normally the model takes what is"
          " free when it starts by itself; what this finds is kept as an upper limit for that context. More is faster. At most"
          f" {ARENA_BUDGET_MIN} minutes per model and context. Open the programs you normally use first: what they hold is left to them.")
    bad = 0
    for m in models:
        c = L.poly_default_config(st, m)
        for ctx in sorted({L.POLY[m["name"]]["ctx"], L.poly_default_ctx(m, c, st)}):
            print(f"\n{B}{L.POLY[m['name']]['family']} {L.POLY[m['name']]['size']}{N}, {ctx:,} tokens")
            logdir = os.path.join(L.LOG_DIR, "tune-arena-" + time.strftime("%Y%m%d-%H%M%S")); os.makedirs(logdir, exist_ok=True)
            res = poly_arena_search(m, c, ctx, logdir)
            save_arena(m, c, ctx, res, gname)
            bad += not res.get("mib")
    return 1 if bad else 0


def poly_tune_one(model, c, setting_key, gname, what="both", redo=False):
    """llm-tune for one PolyStrata model with the launcher's default config: the ladder (fit) and the speeds, saved under
    <file>|engine=polystrata,draft=on|off, where llm-launch reads it."""
    key = f"{model['name']}|{setting_key}"
    old = load_tuned().get(key)
    search = SEARCH[0] or bool(c.get("search"))
    do_fit, do_speed = poly_needs(old, what, redo, top=poly_ladder(model, c)[0], search=search)
    print(f"\n{B}{model['name']}{N}  ({L.setting_label(setting_key)}, K/V {c['kv']}"
          + (f", {L.gib(c['experts_mib'])} of RAM for its experts" if c.get("experts_mib") else "") + ")")
    if not do_fit and not do_speed:
        print(f"   nothing to measure: {(old or {}).get('note') or 'measured before'} (llm-tune --redo measures it again)"); return old
    logdir = os.path.join(L.LOG_DIR, "tune-" + time.strftime("%Y%m%d-%H%M%S")); os.makedirs(logdir, exist_ok=True)
    avail = L.meminfo().get("MemAvailable")
    if avail is not None and c.get("experts_mib") and c["experts_mib"] + L.poly_server_mib(model["name"]) > avail:
        print(f"   {R}Only {L.gib(avail)} of RAM is free now{N}: close other programs first (a web browser often holds 1-3 GB), or the result is lower than it could be.")
    t0 = time.time()
    srch_new = [None]                                           # the search this run made (its progress is cleared once saved)
    if do_fit or not (old and old.get("suggested")):
        srch = None
        if search:
            # an earlier search stopped part way (kept after each attempt) or that ran out of time: it goes on from there
            prev = load_progress().get(key) or (old or {}).get("search") or {}
            go_on = prev.get("lo") and not prev.get("done") and not redo
            before = (prev.get("minutes") or 0) if go_on else 0
            keep = lambda s: save_progress(key, dict(s, minutes=round(s["minutes"] + before, 1)))
            held, tried, note, srch = poly_search(model, c, logdir, after=poly_speed if do_speed else None, progress=keep,
                                                  known_lo=prev.get("lo") if go_on else None, known_hi=prev.get("hi") if go_on else None)
            srch_new[0] = srch
            if go_on:
                held = max(held or 0, prev["lo"]) or None
                tried = [t for t in ((old or {}).get("tried") or []) if isinstance(t, dict)] + tried
                srch["minutes"] = round(srch["minutes"] + (prev.get("minutes") or 0), 1)
            top = srch["hi"] or srch["native"]          # the smallest that did not hold, else the maximum (which held)
        else:
            held, tried, note = poly_fit(model, c, logdir, after=poly_speed if do_speed else None)
            top = poly_ladder(model, c)[0]
        if tried and tried[-1].get("unmeasured") and not held:     # neither held nor failed: nothing to save
            print(f"{R}   {note}{N}  (logs: {logdir}; llm-tune measures it again next time)"); return None
        rec = {"engine": "polystrata", "max_ctx": held or 0, "suggested": min(held or 0, L.poly_suggest_top(model["name"])), "ladder_top": top, "speed": None, "gpu": gname,
               "measured": time.strftime("%Y-%m-%d %H:%M"), "tried": [{k: v for k, v in t.items() if k != "after"} for t in tried],
               "config": {"draft": c["mtp"], "small_card": c["small_card"], "kv": c["kv"], "experts_mib": c.get("experts_mib")}}
        if srch: rec["search"] = srch
        if held and any(t.get("ok") for t in tried):
            last = next((t for t in tried if t.get("after")), None) or next(t for t in reversed(tried) if t["ok"]); f = last["steps"][0]
            if last.get("after"):
                rec["speed"] = {str(k): v for k, v in last["after"].items()}
                rec["speed"][str(f.get("prompt_n") or f["n"])] = {"reading": round(f["pp"]), "writing": round(f["tg"], 1)}
        else:
            rec["note"] = note
            print(f"{R}   {note}{N}  (logs: {logdir})")
    else:                                                       # the speed test only, at the context that held
        rec = dict(old)
        p, why = poly_start(model, c, rec["suggested"], logdir)
        try:
            if why: print(f"{R}   {rec['suggested']:,}: {why}{N}")
            else:
                poly_calibrate(); rec["speed"] = {**{str(k): v for k, v in (rec.get("speed") or {}).items()}, **{str(k): v for k, v in poly_speed().items()}}
        except PolyError as e:
            print(f"{R}   the speed test stopped: {e}{N}")
        finally:
            stop()
    rec["minutes"] = round((time.time() - t0) / 60, 1)
    save(key, rec)
    if (rec.get("search") or {}) is srch_new[0]: save_progress(key, None)     # this run's search is saved whole: clear its progress
    if rec.get("suggested"):
        print(f"{B}Result{N} ({rec['minutes']} min): {rec['max_ctx']:,} tokens hold; llm-launch proposes {rec['suggested']:,} from now on"
              + (f" and offers up to {rec['max_ctx']:,}" if rec["max_ctx"] > rec["suggested"] else ""))
        if rec.get("speed"): print("\n".join(L.speed_lines(rec, indent="   ", heat_summary=False)))
    return rec


# ------------------------------------------------------------------ speed
def measure(d, offset=0):
    """Reading and writing speed with about d tokens before the question: one answer that reads the whole prompt, two
    more on the same prompt (only the writing is new); writing is the median of the three."""
    first = ask_at_depth(d, 256, offset)
    reps = [ask_at_depth(d, 256, offset) for _ in range(2)]
    w = sorted(x.get("predicted_per_second", 0) for x in [first] + reps)
    return {"reading": round(first.get("prompt_per_second", 0)), "writing": round(w[len(w) // 2], 1)}


def heat_note(hl, t0, t1):
    st = hl.stats(t0, t1)
    bits = [f"{st['peak_c']:.0f} °C" if st["peak_c"] is not None else None, f"{st['clock']:,} MHz" if st["clock"] else None,
            f"slowed for heat {st['slowed']:.0%}" if st["slowed"] else None]
    bits = [b for b in bits if b]
    return f"  {D}({', '.join(bits)}){N}" if bits else ""


def window(hl, idx, t0):
    """Since t0: the highest temperature (the reading now if no sample fell in the window), and the GPU's average
    clock and power while busy."""
    st = hl.stats(t0, time.time())
    p = st["peak_c"]
    if p is None:
        h = heat_now(idx); p = h and h["temp"]
    return {"temp_c": p, "clock": st["clock"], "power_w": st["power_w"]}


def speed(server, model, s, ctx, logdir, idx, hl):
    """(speed by depth, heat record). The card first cools, then: 4k (the cool-card number), 32k, near the maximum, and
    4k again at the end (on a fresh part of the text) -- the number after a long run, which is what the table keeps."""
    short = min(4096, ctx // 2)                       # the cool / hot depth (a small context gets a smaller one)
    depths = sorted({d for d in (32768, int(ctx * 0.9)) if d < ctx * 0.95 and d > short})
    p, ok = start(server, model, ctx, s, os.path.join(logdir, f"speed-{ctx}.log"))
    out = {}
    try:
        if not ok: return None, None
        text_tokens(1)
        ask_at_depth(min(1024, short), 8, offset=len(_TEXT) // 3)   # a first request pays one-time setup costs: not the cool one
        target = max(50, (IDLE_C[0] or 40) + 8)
        cool_down(idx, target)
        h = heat_now(idx); t0 = time.time()
        cool = measure(short); cool.update(window(hl, idx, t0))
        if h and h["temp"] is not None: cool["temp_c"] = h["temp"]      # the cool number: the temperature it started at
        print(f"   at {short:>7,} tokens: reading {cool['reading']:>5,} t/s, writing {cool['writing']:>5} t/s   cool card"
              + (f"  {D}(started at {cool['temp_c']:.0f} °C){N}" if cool.get("temp_c") is not None else ""), flush=True)
        t_speed = t0
        for d in depths:
            t0 = time.time(); out[d] = measure(d)
            print(f"   at {d:>7,} tokens: reading {out[d]['reading']:>5,} t/s, writing {out[d]['writing']:>5} t/s"
                  + heat_note(hl, t0, time.time()), flush=True)
        t0 = time.time(); out[short] = measure(short, offset=len(_TEXT) // 2)
        hot = dict(out[short], **window(hl, idx, t0), depth=short)
        print(f"   at {short:>7,} tokens: reading {hot['reading']:>5,} t/s, writing {hot['writing']:>5} t/s   after the long run"
              + heat_note(hl, t0, time.time()), flush=True)
        st = hl.stats(t_speed, time.time())
        wl = (1 - hot["writing"] / cool["writing"]) if cool["writing"] else None
        rl = (1 - hot["reading"] / cool["reading"]) if cool["reading"] else None
        heat = {"severity": severity(None if wl is None else max(0.0, wl), st["slowed"]),
                "writing_loss": None if wl is None else round(max(0.0, wl), 3),
                "reading_loss": None if rl is None else round(max(0.0, rl), 3),
                "cool": cool, "hot": hot, "peak_c": st["peak_c"], "avg_c": st["avg_c"],
                "slowed": None if st["slowed"] is None else round(st["slowed"], 3),
                "brake": None if st["brake"] is None else round(st["brake"], 3),
                "clock": st["clock"], "clock_cool": hl.cool_clock(), "clock_max": hl.max_clock(),
                "profile": power_profile(), "ac": ac_power()}
        return {k: out[k] for k in sorted(out)}, heat
    finally:
        stop()


# ------------------------------------------------------------------ main
def load_tuned():
    try:
        with open(TUNED) as f: return json.load(f)
    except (OSError, ValueError): return {}


def save(key, rec):
    t = load_tuned(); t[key] = rec
    os.makedirs(L.STATE_DIR, exist_ok=True)
    with open(TUNED + ".tmp", "w") as f: json.dump(t, f, indent=1)
    os.replace(TUNED + ".tmp", TUNED)
    return t


# A largest-context search under way (12-08): what held and what did not so far, kept after every attempt, so that a
# search stopped part way (the dashboard's Stop, Ctrl-C, the laptop turning off) goes on from there next time. Beside
# tuned.json, which only ever gets whole records; cleared once the search's record is saved there.
SEARCH_PROGRESS = os.path.join(L.STATE_DIR, "search-progress.json")


def load_progress():
    try:
        with open(SEARCH_PROGRESS) as f: d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError): return {}


def save_progress(key, srch):
    """Keep a search's progress under its tuned.json key (None: clear it)."""
    d = load_progress()
    if srch is None and key not in d: return
    if srch is None: d.pop(key, None)
    else: d[key] = srch
    os.makedirs(os.path.dirname(SEARCH_PROGRESS), exist_ok=True)
    with open(SEARCH_PROGRESS + ".tmp", "w") as f: json.dump(d, f, indent=1)
    os.replace(SEARCH_PROGRESS + ".tmp", SEARCH_PROGRESS)


def needs(rec, what, redo=False):
    """What a setting still needs for this run: (fit, speed). A fit recorded as short of system RAM counts as not
    measured (close programs, run again); a fit-only record still needs its speed."""
    has_fit = bool(rec) and not (rec.get("ram") or {}).get("short_mib")
    has_speed = has_fit and bool(rec.get("speed"))
    held = has_fit and bool(rec.get("suggested"))
    f = what in ("fit", "both") and (redo or not has_fit)
    sp = what in ("speed", "both") and (redo or not has_speed) and (held or not has_fit or f)
    return f, sp


def minutes(model, s, what):
    """Rough minutes (low, high) for one setting: most of it is reading long prompts."""
    f, sp = what
    if s.get("engine") == "polystrata":                   # one long prompt per context tried
        search = SEARCH[0] or s.get("search")
        return ((25 if search else 7) * f + 4 * sp, (SEARCH_BUDGET_MIN if search else 15) * f + 6 * sp)
    return (5 * f + 10 * sp, 15 * f + 15 * sp)


def tune_one(server, model, s, setting_key, idx, gname, what="both", redo=False):
    """The fit test, the speed test, or both, for one model + setting; saved after each (a model that does not fit is
    recorded as such). The speed test runs at the context the fit test suggested; with no fit yet, the fit runs first.
    A PolyStrata model: poly_tune_one."""
    if s.get("engine") == "polystrata": return poly_tune_one(model, s, setting_key, gname, what, redo)
    meta = L.gguf_meta(model["path"])
    native = min(int(meta.get("context_length") or 262144), 262144)
    logdir = os.path.join(L.LOG_DIR, "tune-" + time.strftime("%Y%m%d-%H%M%S")); os.makedirs(logdir, exist_ok=True)
    label = L.setting_label(setting_key)
    print(f"\n{B}{model['name']}{N}  ({label})")
    t0 = time.time()
    with HeatLog(idx) as hl:
        return _tune_one(server, model, s, setting_key, idx, gname, native, logdir, t0, hl, what, redo)


def _tune_one(server, model, s, setting_key, idx, gname, native, logdir, t0, hl, what="both", redo=False):
    key = f"{model['name']}|{setting_key}"
    old = load_tuned().get(key)
    do_fit, do_speed = needs(old, what, redo)
    if not do_fit and not do_speed:
        print(f"   nothing to measure: {(old or {}).get('note') or 'it did not fit'} (the fit test measures it again: llm-tune --fit --one)")
        return old
    if do_speed and not do_fit and not (old and old.get("suggested") and not (old.get("ram") or {}).get("short_mib")):
        print("   no fit measured yet for this setting; the speed test needs one, so the fit test runs first")
        do_fit = True
    if do_fit:
        print(f"{B}Fit{N}: the largest context, searching 4,096 - {native:,}")
        info = {}
        held, sug, note = fit(server, model, s, idx, native, logdir, info)
        rec = {"max_ctx": held or 0, "suggested": sug or 0, "speed": None, "gpu": gname, "measured": time.strftime("%Y-%m-%d %H:%M"),
               "ram": info, **({"checked": s["check_at"]} if s.get("check_at") else {})}
        if old and old.get("speed") and held and old.get("suggested") == sug:      # same context: its speed still holds
            rec.update(speed=old["speed"], **({"heat": old["heat"]} if old.get("heat") else {}))
        if not held:
            print(f"{R}   {note}{N}  (logs: {logdir})")
            rec.update(note=note, minutes=round((time.time() - t0) / 60, 1))
            save(key, rec); return rec
        print(f"   {B}held: {held:,} tokens; suggested: {sug:,}{N}  {D}{note}{N}")
        if info.get("tight"):
            print(f"   {R}System RAM ran short while the context was full{N}"
                  + (f" ({L.gib(info['min_avail_mib'])} free at the lowest" if info.get("min_avail_mib") is not None else " (")
                  + (f", {info['swap_growth_mib']:,} MiB went to swap" if info.get("swap_growth_mib") else "")
                  + (f", {info['major_faults']:,} reads of the model back from disk)" if (info.get("major_faults") or 0) > MAJFLT_TIGHT else ")")
                  + ": with opencode running too it may slow down a lot. Close other programs while using this model.")
        rec["fit_minutes"] = round((time.time() - t0) / 60, 1)
        save(key, rec)                                     # the fit is kept even if the speed test fails
        if not do_speed:
            rec["minutes"] = rec["fit_minutes"]; save(key, rec)
            print(f"{B}Result{N} ({rec['minutes']} min): held {held:,}, suggested {sug:,} (llm-launch suggests this from now on)"
                  + ("" if rec.get("speed") else f"; speed not measured: llm-tune --speed"))
            return rec
    else:
        rec = dict(old)
    sug = rec["suggested"]
    print(f"{B}Speed{N} at {sug:,} tokens of context" + ("" if do_fit else f" (the fit test's suggestion, {rec.get('measured', '')})") + ":")
    t1 = time.time()
    try:
        rec["speed"], heat = speed(server, model, s, sug, logdir, idx, hl)
    except Exception as e:
        stop(); heat = None
        print(f"{R}   the speed test stopped with an error: {e}{N}  (logs: {logdir})")
    if heat: rec["heat"] = heat
    rec["speed_measured"] = time.strftime("%Y-%m-%d %H:%M")
    rec["speed_minutes"] = round((time.time() - t1) / 60, 1)
    rec["minutes"] = round((time.time() - t0) / 60, 1)
    save(key, rec)
    print(f"{B}Result{N} ({rec['minutes']} min): held {rec['max_ctx']:,}, suggested {sug:,} (llm-launch suggests this from now on)")
    if rec["speed"]: print("\n".join(L.speed_lines(rec, indent="   ", heat_summary=False)))
    for line in heat_lines(heat): print(line)
    return rec


def settings_for(model):
    """Every setting worth measuring, without questions: MTP off, plus MTP on when the model has a head (in its file, or
    a separate head file next to it); images on the CPU (the projector loaded there when it is next to the model); the
    q8_0 K/V cache checked at the model's context, or q4_0 first when it has none yet."""
    meta = L.gguf_meta(model["path"])
    proj = L.projector_for(model)
    draft_n = next((n for k, n in L.DRAFT_N.items() if model["name"].startswith(k)), 2)
    out = []
    for mtp in ([False, True] if meta.get("nextn_predict_layers") or L.separate_mtp_head(model) else [False]):
        s = {"mtp": mtp, "draft_n": draft_n, "proj": proj, "proj_gpu": False}
        target = dense_target(model, mtp, proj)
        if target: out.append((dict(s, kv=L.KV_DEFAULT, check_at=target), L.setting_key(model["name"], mtp, False, proj, L.KV_DEFAULT)))
        else: out.append((s, L.setting_key(model["name"], mtp, False, proj)))      # q4_0 first; q8_0 is checked at what it finds
    return out


def poly_settings(st, model):
    """A PolyStrata model's one setting to measure: the launch config llm-launch gives it by default, with the context
    its fill test starts at (tune_top: 131,072, or the larger one where that was chosen in the launcher; then it searches
    for the largest context too: search)."""
    c = L.poly_default_config(st, model)
    c["tune_top"] = L.poly_default_ctx(model, c, st)
    c["search"] = c["tune_top"] > L.POLY[model["name"]]["ctx"]      # "use more context" chosen: the full search (Kyle 12-07)
    return [(c, c["key"])]


def dense_target(model, mtp, proj=None, proj_gpu=False):
    """The context the kit gives a dense model with this setting: measured here with q4_0, else the tested number (None
    when there is neither)."""
    r = load_tuned().get(f"{model['name']}|{L.setting_key(model['name'], mtp, proj_gpu, proj)}")
    if r and r.get("suggested"): return r["suggested"]
    return (L.RECOMMENDED.get(model["name"]) or {}).get("mtp_on" if mtp else "mtp_off")


def run_todo(server, todo, idx, gname, what, redo):
    """Measure each (model, setting, key) in turn. A setting with MTP on that does not fit (in the GPU, or in system
    RAM) falls back to MTP off: that setting is measured right after it, unless it is already measured or queued.
    Returns the heat records that came out moderate or heavy."""
    queue, done, hot = list(todo), set(), []
    i = 0
    while i < len(queue):
        m, s, k = queue[i]; i += 1
        if len(queue) > 1: print(f"\n{D}[{i} of {len(queue)}]{N}", end="")
        try:
            rec = tune_one(server, m, s, k, idx, gname, what, redo)
        except Exception as e:
            stop(); print(f"{R}   {m['name']} ({L.setting_label(k)}) stopped with an error: {e}{N}"); continue
        done.add((m["name"], k))
        if s.get("engine") == "polystrata": continue           # no llama.cpp follow-ups (K/V cache or MTP fallbacks)
        if ((rec or {}).get("heat") or {}).get("severity") in ("moderate", "heavy"): hot.append(rec["heat"])
        if rec is not None:
            k4 = L.setting_key(m["name"], s["mtp"], s.get("proj_gpu"), s.get("proj"))
            k8 = L.setting_key(m["name"], s["mtp"], s.get("proj_gpu"), s.get("proj"), L.KV_DEFAULT)
            queued = lambda key: (m["name"], key) in done or any(x[0]["name"] == m["name"] and x[2] == key for x in queue[i:])
            s4 = {x: v for x, v in s.items() if x not in ("kv", "check_at")}
            if s.get("kv") == L.KV_DEFAULT and not rec.get("suggested") and not queued(k4):
                if any(needs(load_tuned().get(f"{m['name']}|{k4}"), what)):
                    print(f"   {B}{L.KV_DEFAULT} does not hold that context here, so {L.KV} is measured next{N} (the launcher then uses {L.KV} there)")
                    queue.insert(i, (m, s4, k4))
                else:
                    print(f"   {L.KV_DEFAULT} does not hold that context here; {L.KV} was measured before: the launcher uses it there")
            elif not s.get("kv") and rec.get("suggested") and not queued(k8) and needs(load_tuned().get(f"{m['name']}|{k8}"), "fit")[0]:
                print(f"   {B}next: does {L.KV_DEFAULT}, the higher-quality K/V cache, hold {rec['suggested']:,} tokens too?{N}")
                queue.insert(i, (m, dict(s4, kv=L.KV_DEFAULT, check_at=rec["suggested"]), k8))
        if s.get("mtp") and rec is not None and not rec.get("max_ctx"):
            k_off = L.setting_key(m["name"], False, s.get("proj_gpu"), s.get("proj"), s.get("kv"))
            off = load_tuned().get(f"{m['name']}|{k_off}")
            later = any(x[0]["name"] == m["name"] and x[2] == k_off for x in queue[i:])
            if (m["name"], k_off) in done or later: continue
            if needs(off, "fit")[0]:
                print(f"   {B}MTP on does not fit here, so the fit test tries MTP off next{N} (the launcher then suggests MTP off)")
                queue.insert(i, (m, dict(s, mtp=False), k_off))
            elif off and off.get("suggested"):
                print(f"   MTP on does not fit here; MTP off was measured before ({off['suggested']:,} tokens): the launcher suggests it")
    return hot


WHAT = {"f": "fit", "s": "speed", "b": "both"}


def ask_what():
    """--fit / --speed on the command line, else asked."""
    if "--fit" in sys.argv and "--speed" not in sys.argv: return "fit"
    if "--speed" in sys.argv and "--fit" not in sys.argv: return "speed"
    if "--fit" in sys.argv: return "both"
    print(f"\n{B}What to measure{N}:")
    print("   f) the fit test: does it load, and the largest context that fits (in the GPU, with enough system RAM)")
    print("   s) the speed test: reading and writing speed at that context, and what heat costs (needs a fit; runs it first if there is none)")
    print("   b) both")
    while True:
        v = L.ask("Which", "b").lower()[:1]
        if v in WHAT: return WHAT[v]


LOCK = [None]


def take_lock():
    """STATE_DIR/tune.lock, held for the whole run (one llm-tune at a time: they share the GPU and a port); None when
    another llm-tune holds it."""
    import fcntl
    os.makedirs(L.STATE_DIR, exist_ok=True)
    f = open(os.path.join(L.STATE_DIR, "tune.lock"), "a")
    try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError: f.close(); return None
    LOCK[0] = f
    return f


KIT_GPU_PROGRAMS = ("llama-server", "strata-poly", "strata", "tabbyAPI", "tabbyapi")   # a kit model server on the GPU: wait
FREE_SLACK_MIB = 1536       # --auto measures only with at least the card's total less this free (the desktop may hold some)


def auto_settings(st, model):
    """The one setting llm-launch proposes for a model by default: PolyStrata's default config, or the dense setting with
    the launcher's default MTP (llm-launch's startup check, Kyle 11-28)."""
    if model["name"] in L.POLY: return poly_settings(st, model)
    want = L.default_mtp(model)
    return [(s, k) for s, k in settings_for(model) if s["mtp"] == want][:1]


def auto_main(names):
    """llm-tune --auto FILE...: the fit test of each named model's default config, no questions. 5: not now (a launcher
    session is open, the GPU is in use, or on battery), so the caller tries again later; 0: done (or nothing to do)."""
    st = L.load_state()
    if L.session_active(): print("a model session is open: not measuring now"); return 5
    if not take_lock(): print("another llm-tune is running: not measuring now"); return 5
    idx, gname, total = gpu_index()
    used, free = mem(idx)
    IDX[0], BASE_USED[0] = idx, used
    users = L.gpu_users()
    kit = [u for u in users if u[1] in KIT_GPU_PROGRAMS]
    if kit: print("a model server is on the GPU (" + ", ".join(f"{n}, pid {p}" for p, n, m in kit) + "): not measuring now"); return 5
    if free < total - FREE_SLACK_MIB:
        others = ", ".join(f"{n} ({m:,} MiB)" for p, n, m in users) or "the desktop, if it runs on the NVIDIA card"
        print(f"only {free:,} of {total:,} MiB of the GPU is free ({others}): not measuring now"); return 5
    if used > 300: print(f"   note: {used:,} MiB of the GPU is in use" + (f" ({', '.join(n for p, n, m in users)})" if users else "")
                         + ": the result is for the card in that state")
    if ac_power() is False: print("on battery: not measuring now"); return 5
    if not L.port_free(PORT): print(f"port {PORT} is in use (another llm-tune?)"); return 5
    h0 = heat_now(idx); IDLE_C[0] = h0 and h0["temp"]
    models = {m["name"]: m for m in L.scan_models(st)}
    todo, missing = [], 0
    for n in names:
        m = models.get(n)
        if not m: print(f"{n}: not found among the models llm-launch sees"); missing += 1; continue
        if m["name"] in L.POLY and not L.poly_installed(): print(f"{n}: PolyStrata is not installed"); missing += 1; continue
        todo += [(m, s, k) for s, k in auto_settings(st, m)]
    # the dashboard's per-model steps (12-08): --speed adds the speed test, --redo measures again what was measured
    if todo: run_todo(L.find_server(st), todo, idx, gname, "both" if "--speed" in sys.argv else "fit", "--redo" in sys.argv)
    tuned = load_tuned()
    left = [k for m, s, k in todo if f"{m['name']}|{k}" not in tuned]   # nothing saved for it (an error): not done
    if left or missing or not todo: print(f"not measured: {missing + len(left)} of {len(names)}"); return 1
    return 0


# ------------------------------------------------------------------ Qwen 4: which size on this laptop (Kyle 12-07)
# Kyle 12-07: bench both sizes for speed, and "likely prefer Q4 unless there's a big speed or context penalty". Each
# size downloaded here, with the launcher's default config (UD-IQ4_XS drafting off, UD-IQ3_XXS its MTP block on: what the
# lab measured as the faster of each): its default context filled (the check every model gets), then writing speed on
# short answers and after a 48K prompt, with that prompt's reading speed; then the largest context: UD-IQ4_XS by the full
# search; UD-IQ3_XXS only where UD-IQ4_XS stopped short of the model's maximum, at the smallest context UD-IQ4_XS did not
# hold (one prompt: enough to tell whether the smaller size holds more). The pick follows L.QWEN4_PICK_RULE and is saved in
# L.QWEN4_PICK_FILE; the launcher's menus say it, with its reason, in plain words.
QWEN4_SIZES = [n for n in sorted(L.POLY, key=lambda n: -L.POLY[n]["rank"]) if n.startswith("Qwen4-35B-A3B")]
QWEN4_NOTE = ("the kit compares its two sizes on this laptop: writing speed on short answers and after a 48K prompt, and the largest "
              "context each holds. It recommends " + L.QWEN4_PICK_RULE + ". It takes about 15 minutes per size for the speeds, "
              f"then the search for UD-IQ4_XS's largest context (at most {SEARCH_BUDGET_MIN // 60} hours) and, when that stops short of the "
              "model's maximum, one long prompt for UD-IQ3_XXS just above it (up to about an hour): best run when the laptop can be left "
              "alone, plugged in.")
QWEN4_DEEP = 48000


def qwen4_speeds():
    """On the running server: writing speed on short answers (median of 3), and a 48K prompt's reading speed with the
    writing after it."""
    short = [poly_ask(256, 128, offset=101 + i) for i in range(3)]
    deep = poly_ask(QWEN4_DEEP, 128, offset=3000 * QWEN4_DEEP + 29, progress="reading a 48K prompt")
    return {256: {"reading": round(short[0]["pp"]), "writing": round(sorted(x["tg"] for x in short)[1], 1)},
            QWEN4_DEEP: {"reading": round(deep["pp"]), "writing": round(deep["tg"], 1)}}


def qwen4_bench(st, models, redo=False, budget_min=None):
    """The comparison: each size's record saved as llm-tune saves a PolyStrata measurement (its default config's key,
    with the speeds and the search), then the pick (L.qwen4_choose) saved and said. Returns the pick record or None."""
    logdir = os.path.join(L.LOG_DIR, "tune-qwen4-" + time.strftime("%Y%m%d-%H%M%S")); os.makedirs(logdir, exist_ok=True)
    out, top_hi = {}, None
    for m in sorted(models, key=lambda m: -L.POLY[m["name"]]["rank"]):          # UD-IQ4_XS first: its search bounds the other
        info = L.POLY[m["name"]]
        c = L.poly_default_config(st, m)
        key = f"{m['name']}|{c['key']}"
        old = load_tuned().get(key) or {}
        print(f"\n{B}{info['family']} {info['size']}{N}  ({L.setting_label(c['key'])}, K/V {c['kv']}"
              + (f", {L.gib(c['experts_mib'])} of RAM for its experts" if c.get("experts_mib") else "") + ")")
        t0 = time.time()
        if not redo and (old.get("speed") or {}).get(str(QWEN4_DEEP)) and (old.get("search") or {}).get("done") is not None:
            print("   measured before (llm-tune --qwen4 --redo measures it again)"); rec = old
        else:
            held, tried, note = poly_fit(m, c, logdir, after=qwen4_speeds)
            rec = {"engine": "polystrata", "max_ctx": held or 0, "suggested": min(held or 0, L.poly_suggest_top(m["name"])), "ladder_top": poly_ladder(m, c)[0],
                   "speed": None, "gpu": None, "measured": time.strftime("%Y-%m-%d %H:%M"),
                   "tried": [{k: v for k, v in t.items() if k != "after"} for t in tried],
                   "config": {"draft": c["mtp"], "small_card": False, "kv": c["kv"], "experts_mib": c.get("experts_mib")}}
            if held:
                last = tried[-1]
                rec["speed"] = {str(k): v for k, v in (last.get("after") or {}).items()}
                f = last["steps"][0]; rec["speed"][str(f.get("prompt_n") or f["n"])] = {"reading": round(f["pp"]), "writing": round(f["tg"], 1)}
                if top_hi is None:                                       # the full search (UD-IQ4_XS, or the only size here)
                    # (12-08: where the 262,144 default did not hold, poly_fit found the largest below it: not tried again)
                    missed = [t["ctx"] for t in tried if not t.get("ok") and not t.get("unmeasured")]
                    lo, tried2, note2, srch = poly_search(m, c, logdir, budget_min=budget_min, known_lo=held, known_hi=min(missed) if missed else None)
                elif top_hi:                                             # one prompt at the context UD-IQ4_XS did not hold
                    print(f"   Does it hold {top_hi:,} tokens, which the larger size did not? (one prompt that fills it) ...", flush=True)
                    t1 = time.time(); h = poly_hold(m, c, top_hi, logdir, [False]); tried2 = [h]
                    lo = top_hi if h["ok"] else None
                    print(f"   {top_hi:,} tokens " + ("hold" if lo else f"do not hold: {h.get('error')}"), flush=True)
                    srch = {"done": bool(lo), "lo": max(held, lo or 0), "hi": None if lo else top_hi, "native": poly_native(m), "start": top_hi,
                            "why": "the context the larger size did not hold", "budget_min": 0, "minutes": round((time.time() - t1) / 60, 1)}
                else:                                                    # UD-IQ4_XS held the maximum: this one cannot hold more
                    lo, tried2, srch = None, [], {"done": False, "lo": held, "hi": None, "native": poly_native(m), "start": None,
                                                  "why": "not searched: the other size held the model's maximum", "budget_min": 0, "minutes": 0}
                rec["max_ctx"] = max(held, lo or 0); rec["search"] = srch
                rec["ladder_top"] = srch.get("hi") or srch["native"]
                rec["tried"] += [{k: v for k, v in t.items() if k != "after"} for t in tried2]
            else: rec["note"] = note
            rec["minutes"] = round((time.time() - t0) / 60, 1)
            save(key, rec)
        if top_hi is None and rec.get("search"):                         # the first size's search bounds the second's
            top_hi = rec["search"].get("hi") or 0
        out[m["name"]] = rec
        if rec.get("speed"): print("\n".join(L.speed_lines(rec, indent="   ", heat_summary=False)))
    pick = L.qwen4_choose(out)
    if pick:
        L.save_qwen4_pick(pick)
        print(f"\n{B}Qwen 4 on this laptop{N}: {L.POLY[pick['pick']]['size']} is recommended. {pick['why']}")
        # (12-08: no RAM step here any more: PolyStrata sizes its RAM from what is free at each start; llm-tune --arena
        # stays for a measured upper limit)
    else:
        print(f"\n{R}Qwen 4: no size could be measured here{N} (logs: {logdir}); the launcher keeps recommending UD-IQ4_XS.")
    return pick


def qwen4_main(redo=False):
    """llm-tune --qwen4: the comparison of the Qwen 4 sizes downloaded here (no other model). Exit 0: a pick was saved."""
    if L.session_active() or L.read_active(): print("a model is running: stop it first, then run llm-tune --qwen4"); return 5
    if not take_lock(): print("another llm-tune is running: wait for it to finish"); return 5
    if not L.poly_installed(): print("PolyStrata is not installed: bash install-polystrata.sh"); return 1
    st = L.load_state()
    q4 = [m for m in L.scan_models(st) if m["name"] in QWEN4_SIZES]
    if not q4: print("no Qwen 4 file here: choose d in llm-launch to download one"); return 1
    idx, gname, total = gpu_index()
    used, free = mem(idx)
    IDX[0], BASE_USED[0] = idx, used
    if ac_power() is False: print("on battery: plug the laptop in (on battery the GPU is held back, so the speeds would be wrong)"); return 5
    if not L.port_free(PORT): print(f"port {PORT} is in use (another llm-tune?)"); return 5
    if len(q4) < 2: print(f"   {D}only {q4[0]['name']} is here: it is measured, and the comparison waits for the other size (llm-launch, d){N}")
    for line in L.desktop_ram_lines(): print(line)
    print(f"{B}Qwen 4{N}: {QWEN4_NOTE}")
    return 0 if qwen4_bench(st, q4, redo=redo) else 1


# ------------------------------------------------------------------ the dashboard's saved configs (Kyle 12-03)
# A tuning step for the dashboard's saved configs that does what the lab does now: per saved config, kept SHORT (minutes, not hours; Kyle 12-01: checks are tried optimistically, a smaller
# context only when one does not fit): configs that start the same engine (model file, context, K/V cache, drafting:
# thinking and the task driver do not change the engine's speed) are measured once. For each: when drafting is "auto" and
# the model has a draft model here, drafting off and on are each started and timed on short answers, and the faster is
# kept; then the lab's hold at the config's context (a prompt filling it, then two more requests), one step down if it
# does not fit; then writing speed on short answers and after about 24,000 tokens, and the long prompt's reading speed.
# Saved in ~/.config/llm-launch/config-checks.json (the dashboard's cards show it) and, for the model's own K/V cache, in
# tuned.json as llm-tune saves a PolyStrata measurement (llm-launch reads it). A setting that runs past CFG_CAP_S is
# stopped (the engine and everything it started) and recorded as not finished; nothing waits on a GPU that stopped answering.
CFG_CAP_S = 30 * 60            # one engine setting, at most
CFG_LADDER = (262144, 131072, 65536, 32768)
TIMED_OUT = [False]
_CFG = [None]


def cfg_mod():
    """llm-configs.py (the saved configs: which exist, their engine setting, where results go)."""
    if _CFG[0] is None:
        spec = importlib.util.spec_from_file_location("llm_configs", os.path.join(HERE, "llm-configs.py"))
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        m.L = L                   # the same launcher module as this script's (one place to patch)
        _CFG[0] = m
    return _CFG[0]


def event(kind, **kw):
    """A line the dashboard reads for its progress bar ("@@ " + JSON); people can ignore it."""
    print("@@ " + json.dumps(dict(kw, event=kind)), flush=True)


class Watchdog:
    """After `seconds`, stops the engine being measured (its whole process group): the request waiting on it then fails,
    and TIMED_OUT says why."""
    def __init__(self, seconds):
        self.seconds, self._stop = seconds, threading.Event()
    def __enter__(self):
        TIMED_OUT[0] = False
        def run():
            if not self._stop.wait(self.seconds):
                TIMED_OUT[0] = True
                print(f"{R}   time is up ({self.seconds // 60} min for this setting): stopping the engine{N}", flush=True)
                try: stop()
                except Exception: pass
        self._t = threading.Thread(target=run, daemon=True); self._t.start(); return self
    def __exit__(self, *a):
        self._stop.set(); self._t.join(2)


def cfg_ladder(ctx, native=None, known=None):
    """The config's own context, then one step down, never above the model's maximum: the largest context llm-tune saw
    hold here below it (`known`: Qwen 4's 262,144 default, else the largest that fits, Kyle 12-08), else one smaller rung
    of CFG_LADDER."""
    top = min(ctx, native) if native else ctx
    lower = [known] if known and known < top else [x for x in CFG_LADDER if x < top][:1]
    return [top] + lower


def held_here(name, draft):
    """The largest context llm-tune saw hold on this laptop for this model, with this drafting setting or without drafting
    (the step down tries both), from its records' max_ctx; None when there is none."""
    tuned = load_tuned()
    return max(int((tuned.get(f"{name}|{L.poly_tune_key(d)}") or {}).get("max_ctx") or 0) for d in {bool(draft), False}) or None


def cfg_short_speed(n=3):
    """Writing speed on short answers (the median of n), on the running server."""
    xs = [poly_ask(256, 128, offset=101 + i) for i in range(n)]
    return sorted(x["tg"] for x in xs)[len(xs) // 2]


def cfg_draft_compare(model, c, ctx, logdir, calibrated):
    """{False: tokens/s, True: tokens/s} for drafting off and on (each started at this context and timed on short
    answers); a side that did not start has None."""
    out = {}
    for d in (False, True):
        event("step", what=f"drafting {'on' if d else 'off'}: starting and timing short answers")
        cd = dict(c, mtp=d, draft_path=L.poly_draft_file(model) if d else None, key=L.poly_tune_key(d))
        try:
            p, why = poly_start(model, cd, ctx, logdir)
            if why or TIMED_OUT[0]: out[d] = None; continue
            if not calibrated[0]: poly_calibrate(); calibrated[0] = True
            out[d] = cfg_short_speed()
            print(f"   drafting {'on' if d else 'off'}: {out[d]} tokens/s written", flush=True)
        except PolyError as e:
            print(f"   drafting {'on' if d else 'off'}: {e}", flush=True); out[d] = None
        finally:
            stop()
    return out


def cfg_check(model, cfg, logdir, gname):
    """The check of one engine setting (a validated config). Its record for config-checks.json."""
    st = L.load_state()
    t0 = time.time()
    info = L.POLY[model["name"]]
    c = dict(L.poly_default_config(st, model), kv=cfg["kv"], sampling=dict(cfg["sampling"]), thinking=cfg["thinking"], small_card=False)
    # Kyle 12-08 ("[the laptop's] own tuning can determine the speed it allows"): with the keep-8-GB-free mode on, measured with it
    # (its experts' RAM from what is free now, the guard's floor), saved under its own key (llm-configs.py check_key)
    keep = L.keep_free_on(st)
    c = L.keep_free_apply(dict(c, ctx=cfg["ctx"]), model["name"], st)
    has_draft = info["draft_kind"] == "own" or bool(L.poly_draft_file(model))
    rec = {"ok": False, "ctx": cfg["ctx"], "ctx_held": None, "draft": None, "draft_compare": None, "decode": None, "decode_deep": None,
           "prompt": None, "prompt_n": None, "gpu": gname, "at": time.strftime("%Y-%m-%d %H:%M"), "minutes": None, "note": None,
           "keep_free": keep}
    _CPT[0], COUNT[0] = 3.4, None
    calibrated, tried = [False], []
    with Watchdog(CFG_CAP_S):
        if cfg["draft"] == "auto" and has_draft:
            cmp_ = cfg_draft_compare(model, c, cfg["ctx"], logdir, calibrated)
            rec["draft_compare"] = {"off": cmp_.get(False), "on": cmp_.get(True)}
            chosen = bool(cmp_.get(True) and (cmp_.get(False) is None or cmp_[True] > cmp_[False]))
        else:
            chosen = bool(cfg["draft"]) if cfg["draft"] != "auto" else False
        rec["draft"] = chosen
        c = dict(c, mtp=chosen, draft_path=L.poly_draft_file(model) if chosen else None, key=L.poly_tune_key(chosen))
        native = int(L.gguf_meta(model["path"]).get("context_length") or 0) or None
        # the largest context that fits first (Kyle 11-27): with drafting on (where it was faster) and, if that misses, off
        # at the same context, before one step down
        attempts = [(x, d) for x in cfg_ladder(cfg["ctx"], native, held_here(model["name"], chosen)) for d in ([True, False] if chosen else [False])]
        for ctx, draft in attempts:
            if TIMED_OUT[0]: break
            c = dict(c, mtp=draft, draft_path=L.poly_draft_file(model) if draft else None, key=L.poly_tune_key(draft))
            rec["draft"] = draft
            event("step", what=f"{ctx:,} tokens, drafting {'on' if draft else 'off'}: starting, then a prompt that fills it", ctx=ctx)
            print(f"   {ctx:,} tokens, drafting {'on' if draft else 'off'}: starting PolyStrata, then a prompt filling it ...", flush=True)
            h = poly_hold(model, c, ctx, logdir, calibrated, after=lambda: {"short": cfg_short_speed(), "deep": poly_ask(24576, 128, offset=3000 * 24576 + 29)})
            tried.append({k: v for k, v in h.items() if k != "after"})
            if TIMED_OUT[0]: break
            if h.get("error") == "nogpu":
                rec["note"] = "the model loaded without using the graphics card"; break
            if h.get("unmeasured"):
                rec["note"] = f"not measured at {ctx:,} tokens: {h.get('error')}"; break
            if h["ok"]:
                f = h["steps"][0]; a = h.get("after") or {}
                rec.update(ok=True, ctx_held=ctx, prompt=round(f["pp"]), prompt_n=f.get("prompt_n") or f.get("n"),
                           decode=a.get("short"), decode_deep=(a.get("deep") or {}).get("tg"))
                print(f"   {B}{ctx:,} tokens fit{N}: writes {rec['decode']} tokens/s (after 24K: {rec['decode_deep']}), "
                      f"reads {rec['prompt']:,} tokens/s", flush=True)
                break
            print(f"   {ctx:,} with drafting {'on' if draft else 'off'} does not fit: {h.get('error')}", flush=True)
        if TIMED_OUT[0]:
            rec["note"] = f"did not finish within {CFG_CAP_S // 60} minutes (stopped)"
        elif not rec["ok"] and not rec["note"]:
            rec["note"] = f"no context fit, from {tried[0]['ctx']:,} down to {tried[-1]['ctx']:,} tokens" if tried else "not measured"
    stop()
    rec["minutes"] = round((time.time() - t0) / 60, 1)
    rec["tried"] = tried
    chosen = rec["draft"]
    # llm-launch's own record (tuned.json), for the model's own K/V cache, unless a larger measurement is already there
    if rec["ok"] and cfg["kv"] == info["kv"] and not keep:      # (the keep-free mode's speeds stay out of the default's record)
        key = f"{model['name']}|{L.poly_tune_key(chosen)}"
        old = load_tuned().get(key) or {}
        if not old.get("ladder_top") or old["ladder_top"] <= cfg["ctx"]:
            save(key, {"engine": "polystrata", "max_ctx": rec["ctx_held"], "suggested": min(rec["ctx_held"], L.poly_suggest_top(model["name"])),
                       "ladder_top": cfg["ctx"], "gpu": gname, "measured": rec["at"], "minutes": rec["minutes"], "quick": "configs",
                       "speed": {"256": {"reading": None, "writing": rec["decode"]}, "24576": {"reading": None, "writing": rec["decode_deep"]},
                                 str(rec["prompt_n"] or rec["ctx_held"]): {"reading": rec["prompt"], "writing": None}},
                       "config": {"draft": chosen, "small_card": False, "kv": cfg["kv"], "experts_mib": c.get("experts_mib")}})
    return rec


def configs_main(ids):
    """llm-tune --configs [ID ...]: the saved configs' check (all of them, or these), no questions. Exit 5: not now (a
    model is running, another llm-tune, the GPU in use, on battery); 0: every setting measured; 1: some did not."""
    C = cfg_mod()
    st = L.load_state()
    if L.read_active(): print("a model is running from the dashboard: stop it first, then tune"); return 5
    if L.session_active(): print("a launcher session is open (a model may be running): close it first"); return 5
    if not take_lock(): print("another llm-tune is running: wait for it to finish"); return 5
    if not L.poly_installed(): print("PolyStrata is not installed: bash install-polystrata.sh (in a terminal)"); return 1
    idx, gname, total = gpu_index()
    used, free = mem(idx)
    IDX[0], BASE_USED[0] = idx, used
    kit = [u for u in L.gpu_users() if u[1] in KIT_GPU_PROGRAMS]
    if kit: print("a model server is on the GPU (" + ", ".join(f"{n}, pid {p}" for p, n, m in kit) + "): stop it first"); return 5
    if ac_power() is False: print("on battery: plug the laptop in (on battery the GPU is held back, so the speeds would be wrong)"); return 5
    if not L.port_free(PORT): print(f"port {PORT} is in use (another llm-tune?)"); return 5
    if used > 300: print(f"   note: {used:,} MiB of the GPU is in use already: the result is for the card in that state")
    models = {m["name"]: m for m in L.scan_models(st)}
    groups, skipped = {}, []
    for c, _base in C.all_configs():
        if ids and c["id"] not in ids: continue
        cfg, bad = C.validate(c, c)
        if bad: skipped.append((c["name"], "; ".join(bad))); continue
        if cfg["model"] not in models: skipped.append((c["name"], "its model is not downloaded")); continue
        groups.setdefault(C.check_key(cfg, st), (cfg, []))[1].append(c["name"])     # (the keep-free mode: its own keys)
    for name, why in skipped: print(f"   {D}not measured: {name} ({why}){N}")
    if ids and not groups: print("nothing to measure"); return 1
    plan = [{"key": k, "configs": names, "model": C.model_label(cfg["model"]), "ctx": cfg["ctx"]} for k, (cfg, names) in groups.items()]
    est = sum(L.poly_tune_minutes(cfg["ctx"]) + 3 for cfg, _ in groups.values())
    event("plan", groups=plan, estimate_min=est, cap_min=CFG_CAP_S // 60 * len(groups), skipped=[n for n, _ in skipped])
    print(f"{B}Tuning {len(groups)} engine setting(s) for {sum(len(n) for _, n in groups.values())} config(s){N} on {gname}: "
          f"about {est} minutes (each stops after {CFG_CAP_S // 60} at most). Keep the laptop plugged in.")
    t0, bad = time.time(), 0
    for i, (key, (cfg, names)) in enumerate(groups.items()):
        print(f"\n{B}{' / '.join(names)}{N}: {C.model_label(cfg['model'])}, {cfg['ctx']:,} tokens, K/V {cfg['kv']}", flush=True)
        event("group", index=i, key=key, configs=names)
        logdir = os.path.join(L.LOG_DIR, "tune-configs-" + time.strftime("%Y%m%d-%H%M%S")); os.makedirs(logdir, exist_ok=True)
        try:
            rec = cfg_check(models[cfg["model"]], cfg, logdir, gname)
        except Exception as e:                       # never leave an engine running
            stop(); rec = {"ok": False, "ctx": cfg["ctx"], "note": f"{type(e).__name__}: {e}"[:300], "at": time.strftime("%Y-%m-%d %H:%M")}
        rec["configs"] = names; rec["log"] = logdir
        C.save_check(key, rec)
        event("result", index=i, key=key, ok=rec["ok"], note=rec.get("note"))
        if not rec["ok"]:
            bad += 1; print(f"{R}   {rec.get('note')}{N}  (logs: {logdir})", flush=True)
            if not wait_gpu_free(IDX[0], timeout=60):
                print(f"{R}The GPU did not give its memory back: stopping here. Restart the laptop before using the GPU again.{N}")
                event("done", minutes=round((time.time() - t0) / 60, 1), ok=False, gpu_stuck=True); return 1
    event("done", minutes=round((time.time() - t0) / 60, 1), ok=not bad)
    print(f"\n{B}Done{N} in {round((time.time() - t0) / 60, 1)} minutes" + (f"; {bad} setting(s) not measured" if bad else ""))
    return 1 if bad else 0


# ------------------------------------------------------------------ the dashboard's tuning (Kyle 12-08)
# Kyle 12-08: "the tune function in dash should replace the terminal functionality, including ram and context". The
# dashboard asks llm-tune --plan (one JSON line) what can be tuned on this laptop and runs each step as its own llm-tune
# call with the arguments the step names: the tuning stays here, the dashboard only shows and starts it. The steps:
#   qwen4              --qwen4: the two Qwen 4 sizes compared and one recommended (both sizes downloaded; it includes the
#                      search for UD-IQ4_XS's largest context; 12-08: no RAM step, PolyStrata sizes that at each start)
#   configs            --configs: the saved configs' check (each engine setting's fit and speed)
#   speed:<file>       --auto --speed FILE: a llama.cpp model's fit and speed (its default setting)
#   context:<file>     --max-context --auto FILE: a PolyStrata model's largest context (a search: resumable)
# (--arena has no step yet: Kyle 12-08 wants the experts' RAM sized from what is free at each start.)
# Each: bound_min (where llm-tune stops it at the latest), estimate_min (a usual run), state (todo | resume | done |
# needs-download | unavailable), result (what was found, in words), why (for a step that cannot run), redo (what
# "measure again" adds). offer: the start-up check's "Tune these now?" (llm-launch untuned_configs: models not measured
# here, or measured below the context chosen), with the arguments it runs.
PLAN_ARGS = ("--qwen4", "--configs", "--auto", "--speed", "--max-context", "--redo")


def _writes(rec):
    """'; writes 41.2 tokens/s' from a record's speeds (the shortest prompt's), or ''."""
    sp = rec.get("speed") if isinstance(rec.get("speed"), dict) else {}
    try: k = min(sp, key=lambda x: int(x)); w = (sp[k] or {}).get("writing")
    except (ValueError, TypeError): w = None
    return f"; writes {w} tokens/s" if w else ""


def _hold_words(srch, native):
    lo, hi = srch.get("lo"), srch.get("hi")
    if not lo: return None
    if native and lo >= native: return f"{lo:,} tokens hold (the model's maximum)"
    return f"{lo:,} tokens hold" + (f"; {hi:,} does not" if hi and srch.get("done") else f"; it goes on above {lo:,}" if not srch.get("done") else "")


def plan_steps(st=None):
    st = L.load_state() if st is None else st
    models = L.scan_models(st)
    tuned = load_tuned()
    poly_ok = L.poly_installed()
    steps = []
    poly = [m for m in models if m["name"] in L.POLY]
    # the Qwen 4 comparison
    q4 = [m for m in poly if m["name"] in QWEN4_SIZES]
    if QWEN4_SIZES:
        have = {m["name"] for m in q4}
        sizes = {n: L.POLY[n]["size"] for n in QWEN4_SIZES}
        pick = L.qwen4_pick()
        step = {"id": "qwen4", "kind": "qwen4", "label": "Compare the Qwen 4 sizes", "args": ["--qwen4"], "redo": ["--redo"],
                "bound_min": 15 * len(QWEN4_SIZES) + SEARCH_BUDGET_MIN + 60, "estimate_min": 15 * len(QWEN4_SIZES) + 60}   # (12-08: no RAM step)
        if not poly_ok: step.update(state="unavailable", why="PolyStrata is not installed: bash install-polystrata.sh (in a terminal)")
        elif len(have) < len(QWEN4_SIZES):
            miss = [sizes[n] for n in QWEN4_SIZES if n not in have]
            step.update(state="needs-download", why=f"download {' and '.join(miss)} first (its setup card)" + (f"; {sizes[next(iter(have))]} is here" if have else ""))
        else: step["state"] = "done" if pick else "todo"
        if pick: step["result"] = f"{L.POLY[pick['pick']]['size']} recommended" + (f": {pick['why']}" if pick.get("why") else "")
        steps.append(step)
    # the saved configs' check
    try:
        C = cfg_mod()
        models_by = {m["name"]: m for m in models}
        groups = {}
        for c, _base in C.all_configs():
            cfg, bad = C.validate(c, c)
            if bad or cfg["model"] not in models_by: continue
            groups.setdefault(C.check_key(cfg, st), (cfg, []))[1].append(c["name"])   # with keep-8-GB-free on: its own checks
        checks = C.load_checks()
    except Exception:
        groups, checks = {}, {}
    step = {"id": "configs", "kind": "configs", "label": "Check the saved setups (fit and speed of each)", "args": ["--configs"], "redo": [],
            "bound_min": CFG_CAP_S // 60 * max(1, len(groups)), "estimate_min": sum(L.poly_tune_minutes(cfg["ctx"]) + 3 for cfg, _ in groups.values())}
    if not poly_ok: step.update(state="unavailable", why="PolyStrata is not installed: bash install-polystrata.sh (in a terminal)")
    elif not groups: step.update(state="needs-download", why="download a setup's model first (its card)")
    else:
        done = [k for k in groups if k in checks]
        step["state"] = "done" if len(done) == len(groups) else "todo"
        ok = sum(1 for k in done if (checks.get(k) or {}).get("ok"))
        step["result"] = f"{len(done)} of {len(groups)} engine setting(s) measured" + (f", {len(done) - ok} did not fit" if len(done) > ok else "") if done else None
    steps.append(step)
    # each llama.cpp model: its fit and speed
    for m in models:
        if m["name"] in L.POLY or m.get("engine") == "exl3" or m["name"] in L.OLD_MOE: continue
        sets = auto_settings(st, m)
        if not sets: continue
        s, k = sets[0]
        rec = tuned.get(f"{m['name']}|{k}")
        f, sp = needs(rec, "both")
        step = {"id": f"speed:{m['name']}", "kind": "speed", "model": m["name"], "label": f"Fit and speed: {m['name']}", "args": ["--auto", "--speed", m["name"]],
                "redo": ["--redo"], "bound_min": 30, "estimate_min": 15, "state": "todo" if (f or sp) else "done"}
        if rec and rec.get("suggested"):
            step["result"] = f"{rec['suggested']:,} tokens fit" + _writes(rec)
        steps.append(step)
    # each PolyStrata model: the largest context, and the RAM for its experts
    for m in poly:
        info = L.POLY[m["name"]]
        name = f"{info.get('family', m['name'])} {info.get('size', '')}".strip()
        c = L.poly_default_config(st, m)
        rec = tuned.get(f"{m['name']}|{c['key']}") or {}
        srch = load_progress().get(f"{m['name']}|{c['key']}") or rec.get("search") or {}     # a stopped search first
        native = srch.get("native") or poly_native(m)
        ctx_step = {"id": f"context:{m['name']}", "kind": "context", "model": m["name"], "label": f"Find the largest context: {name}",
                    "args": ["--max-context", "--auto", m["name"]], "redo": ["--redo"], "bound_min": SEARCH_BUDGET_MIN, "estimate_min": 30,
                    "state": "done" if srch.get("done") else "resume" if srch.get("lo") else "todo", "result": _hold_words(srch, native)}
        # no step for --arena (the RAM for the experts) yet: Kyle 12-08, the launcher is to size it from the RAM free at
        # each start; what llm-tune keeps of --arena after that change is mirrored then
        if not poly_ok: ctx_step.update(state="unavailable", why="PolyStrata is not installed: bash install-polystrata.sh (in a terminal)")
        steps.append(ctx_step)
    un = [x for x in L.untuned_configs(st, models) if poly_ok or x[0]["name"] not in L.POLY]
    def shown(n):   # the name a person reads: "Qwen 4 35B-A3B UD-IQ4_XS", not the file's
        info = L.POLY.get(n) or {}
        return f"{info['family']} {info.get('size', '')}".strip() if info.get("family") else n
    offer = {"models": [{"model": m["name"], "label": shown(m["name"]), "setting": L.setting_label(k), "minutes": mins} for m, k, mins in un],
             "minutes": sum(x[2] for x in un), "args": ["--auto", *[m["name"] for m, k, mins in un]]} if un else None
    return {"steps": steps, "offer": offer, "poly_installed": poly_ok, "allowed_args": list(PLAN_ARGS)}


def plan_main():
    """llm-tune --plan: the dashboard's tuning steps (plan_steps), one JSON line; measures nothing."""
    print(json.dumps(plan_steps()))
    return 0


def main():
    try: sys.stdout.reconfigure(line_buffering=True)
    except Exception: pass
    def bye(*_):
        stop(); print(); sys.exit(130)
    signal.signal(signal.SIGINT, bye); signal.signal(signal.SIGTERM, bye)
    SEARCH[0] = "--max-context" in sys.argv
    if "--plan" in sys.argv: return plan_main()
    if "--auto" in sys.argv: return auto_main([a for a in sys.argv[sys.argv.index("--auto") + 1:] if not a.startswith("--")])
    if "--qwen4" in sys.argv: return qwen4_main("--redo" in sys.argv)
    if "--arena" in sys.argv: return arena_main([a for a in sys.argv[sys.argv.index("--arena") + 1:] if not a.startswith("--")])
    if "--configs" in sys.argv: return configs_main([a for a in sys.argv[sys.argv.index("--configs") + 1:] if not a.startswith("-")])
    if not take_lock():
        print(f"{R}Another llm-tune is running{N} (perhaps one llm-launch started after a download). Wait for it to finish."); return 1
    redo = "--redo" in sys.argv
    st = L.load_state()
    server = L.find_server(st)
    idx, gname, total = gpu_index()
    used, free = mem(idx)
    IDX[0], BASE_USED[0] = idx, used
    h0 = heat_now(idx); IDLE_C[0] = h0 and h0["temp"]
    print(f"{B}GPU{N}: {gname}, {total:,} MiB, {used:,} MiB in use now" + (f", {IDLE_C[0]:.0f} °C" if IDLE_C[0] is not None else ""))
    mi = L.meminfo()
    if mi.get("MemAvailable") is not None:
        print(f"{B}System RAM{N}: {L.gib(mi['MemTotal'])}, {L.gib(mi['MemAvailable'])} free now")
        for line in L.desktop_ram_lines(): print(f"   {line.strip()}")
    if ac_power() is False:
        print(f"{R}   The laptop is on battery.{N} On battery the GPU is held back hard, so the speeds would not be its real ones.")
        if not L.yes("Measure anyway?", default=False): return 1
    if used > 300:
        print(f"{R}   {used:,} MiB is already in use.{N} The result is only right for a GPU in the same state:")
        for line in L.gpu_busy_advice(): print(line)
        if not L.yes("Measure anyway?", default=False): return 1
    if not L.port_free(PORT):
        sys.exit(f"{R}port {PORT} is in use (another llm-tune?){N}")
    one = "--one" in sys.argv
    what = ask_what()
    if not one:
        models = L.scan_models(st)
        exl = [m for m in models if m.get("engine") == "exl3"]
        if exl: print(f"   {D}(not measured here: {', '.join(m['name'] for m in exl)} -- EXL3 models; llm-tune measures llama.cpp models only){N}")
        models = [m for m in models if m.get("engine") != "exl3"]
        old = [m for m in models if m["name"] in L.OLD_MOE]
        if old: print(f"   {D}(not measured here: {', '.join(m['name'] for m in old)} -- the kit now runs these models on PolyStrata, with other files){N}")
        poly = [m for m in models if m["name"] in L.POLY]
        if poly and not L.poly_installed():
            print(f"   {D}(not measured here: {', '.join(m['name'] for m in poly)} -- PolyStrata is not installed: bash install-polystrata.sh){N}")
            poly = []
        models = [m for m in models if m["name"] not in L.POLY and m not in old]
        tuned = load_tuned()
        if poly and what in ("fit", "both"):
            print(f"\n{B}PolyStrata models{N} ({', '.join(m['name'] for m in poly)}): {POLY_TIME_NOTE}")
            if not SEARCH[0]: SEARCH[0] = ask_search()
        q4 = [m for m in poly if m["name"] in QWEN4_SIZES]
        if q4 and what in ("fit", "both", "speed") and (redo or not L.qwen4_pick()):
            print(f"\n{B}Qwen 4{N}: {QWEN4_NOTE}")
            if L.yes(f"Compare its sizes now ({', '.join(L.POLY[m['name']]['size'] for m in q4)})?", default=True):
                qwen4_bench(st, q4, redo=redo)
                print(f"\n{B}Now the other models{N}"); tuned = load_tuned()
        todo, have = [], []
        for m in models + poly:
            for s, k in (poly_settings(st, m) if m["name"] in L.POLY else settings_for(m)):
                n = poly_needs(tuned.get(f"{m['name']}|{k}"), what, redo, top=poly_ladder(m, s)[0], search=s.get("search")) if m["name"] in L.POLY \
                    else needs(tuned.get(f"{m['name']}|{k}"), what, redo)
                (todo if any(n) else have).append((m, s, k, n))
        label = {"fit": "the fit test", "speed": "the speed test", "both": "the fit and speed tests"}[what]
        print(f"\n{B}Every model found, {label}{N}: {len(todo)} to measure"
              + (f", {len(have)} already measured (llm-tune --redo measures them again)" if have else ""))
        short = []
        for m, s, k, n in todo:
            r = None
            steps = " + ".join(x for x, on in (("fit", n[0]), ("speed", n[1])) if on)
            print(f"   {m['name']}  ({L.setting_label(k)}): {steps}"
                  + (f"  {R}needs about {L.gib(r['need'] + L.RAM_HEADROOM_MIB)} of free RAM, {L.gib(r['avail'])} free now{N}" if r and r["short"] else ""))
            if r and r["short"]: short.append(m["name"])
        if not todo:
            print("   nothing left to measure"); print("\n".join(L.results_table(tuned))); return 0
        lo = sum(minutes(m, s, n)[0] for m, s, k, n in todo); hi = sum(minutes(m, s, n)[1] for m, s, k, n in todo)
        print(f"   about {lo}-{hi} minutes in all. Leave the laptop plugged in; Ctrl-C stops it (finished ones stay saved).")
        if short:
            print(f"   {R}Not enough free RAM now for {len(short)} of them:{N} those are recorded as such and skipped. Close other programs "
                  f"(a web browser often holds 1-3 GB) and run llm-tune again to measure them.")
        a = L.ask("Measure all of these (a), or pick one model (p)?", "a").lower()
        one = a.startswith("p")
        todo = [(m, s, k) for m, s, k, n in todo]
    if one:
        model = L.pick_model(st)
        if model["name"] in L.POLY:
            if not L.poly_installed(): print(f"{R}PolyStrata is not installed{N}: bash install-polystrata.sh"); return 1
            print(f"   {D}{POLY_TIME_NOTE}{N}")
            if what in ("fit", "both") and not SEARCH[0]: SEARCH[0] = ask_search()
            s1, key1 = poly_settings(st, model)[0]
            hot = run_todo(server, [(model, s1, key1)], idx, gname, what, True)
            print("\n".join(L.results_table())); return 0
        if model.get("engine") == "exl3":
            print(f"{R}llm-tune measures llama.cpp models only{N}; an EXL3 model's context is set in the launcher."); return 1
        c = L.choose(st, model, ask_ctx=False)          # the MTP / images questions
        s1 = {"mtp": c["mtp"], "draft_n": c["draft_n"], "proj": c["proj"], "proj_gpu": c["proj_gpu"], "kv": c.get("kv")}
        key1 = c["key"]
        target = dense_target(model, c["mtp"], c["proj"], c["proj_gpu"])   # q8_0 checked at its context, or q4_0 first
        if target: s1["check_at"] = target
        else: s1.pop("kv", None); key1 = L.setting_key(model["name"], c["mtp"], c["proj_gpu"], c["proj"])
        todo = [(model, s1, key1)]
        redo = True                                     # one model picked by hand: measure it (again)
    t0 = time.time()
    hot = run_todo(server, todo, idx, gname, what, redo)
    print(f"\n{B}All measurements on this machine{N}  ({round((time.time() - t0) / 60)} min this run; also: llm-launch --results, or r at its model menu)")
    print("\n".join(L.results_table()))
    print(f"{D}Saved in {TUNED}{N}")
    if hot:
        print(); print(HEAT_TIPS.format(B=B, N=N, profile=hot[-1].get("profile") or "unknown"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
