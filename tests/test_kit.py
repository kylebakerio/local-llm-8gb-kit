"""Unit tests for the launcher and llm-tune (no GPU, no network, no model server): python3 -m unittest discover -s tests

They use tiny synthetic GGUF files (a real header, sparse data) and stand-ins for nvidia-smi, /proc/meminfo and
llama-server, so they run anywhere. The interaction-mode plugin's tests run it under node (skipped when node is missing)."""
import importlib.util, json, os, re, shutil, struct, subprocess, sys, tempfile, unittest
from unittest import mock

KIT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(KIT, file))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


T = load("llm_tune", "llm-tune.py")
L = T.L            # llm-tune's own copy of the launcher: patch this one so both see it
V12_SHA = "3583abaede2d9155461515d5f826c4bb66912433fc1ff173edd72c81abb35885"   # the v1.2 prompt text the tests ran
MIB = 2**20


def write_gguf(path, tensors, kv=None, data_size=None):
    """A GGUF v3 file: the given header keys and tensors (name -> bytes), tensor data as a sparse hole."""
    kv = dict(kv or {})
    def s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
    out = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)))
    for k, v in kv.items():
        out += s(k)
        if isinstance(v, str): out += struct.pack("<I", 8) + s(v)
        else: out += struct.pack("<I", 4) + struct.pack("<I", v)
    off = 0
    for name, size in tensors.items():
        out += s(name) + struct.pack("<I", 1) + struct.pack("<Q", 1) + struct.pack("<I", 0) + struct.pack("<Q", off)
        off += size
    pad = (32 - len(out) % 32) % 32
    out += b"\0" * pad
    with open(path, "wb") as f:
        f.write(out); f.truncate(len(out) + (data_size if data_size is not None else off))
    return path


class MoEModel:
    """A synthetic 4-layer mixture-of-experts file registered in the launcher's RECOMMENDED table."""
    NAME = "test-moe-4L.gguf"

    def __init__(self, d):
        t = {"token_embd.weight": 10 * MIB}
        for i in range(4):
            t[f"blk.{i}.attn_q.weight"] = 1 * MIB
            t[f"blk.{i}.ffn_up_exps.weight"] = 100 * MIB
            t[f"blk.{i}.ffn_down_exps.weight"] = 100 * MIB
        self.path = write_gguf(os.path.join(d, self.NAME), t, {"general.architecture": "qwen35moe", "qwen35moe.context_length": 65536,
                                                              "qwen35moe.nextn_predict_layers": 1})
        self.model = {"path": self.path, "name": self.NAME, "size": os.path.getsize(self.path), "dir": d, "repo": "test"}
        self.rec = {"mtp_off": 32768, "mtp_on": 32768, "cpu_layers": {"mtp_off": 2, "mtp_on": 3}, "estimated": ["mtp_on"]}


class TestRamCheck(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.m = MoEModel(self.tmp.name)
        self.p = mock.patch.dict(L.RECOMMENDED, {MoEModel.NAME: self.m.rec}); self.p.start()

    def tearDown(self):
        self.p.stop(); self.tmp.cleanup()

    def test_fit_refuses_when_ram_is_short_without_starting_a_server(self):
        """llm-tune's fit must budget system RAM, not only the GPU: with too little MemAvailable for the experts kept in
        RAM it records 'not enough RAM' and never starts llama-server (which would pass the VRAM probe, then swap)."""
        started = []
        def fake_start(*a, **k): started.append(a); return None, False
        s = {"mtp": False, "draft_n": 2, "proj": None, "proj_gpu": False}
        with mock.patch.object(T, "start", fake_start), mock.patch.object(T, "mem", lambda idx: (0, 8000)), \
             mock.patch.object(L, "meminfo", lambda: {"MemAvailable": 1500, "SwapTotal": 0, "SwapFree": 0}, create=True):
            out = T.fit("llama-server", self.m.model, s, "0", 65536, self.tmp.name)
        self.assertEqual(started, [], "a server was started although RAM was short")
        held = out[0] if isinstance(out, tuple) else out.get("held")
        self.assertFalse(held)
        self.assertIn("RAM", out[2] if isinstance(out, tuple) else out.get("note", ""))

    def test_ram_need_counts_the_experts_in_ram_and_the_embeddings(self):
        need_off = L.ram_resident_mib(self.m.model, False)       # layers 0-1: 4 x 100 MiB + 10 MiB embeddings
        need_on = L.ram_resident_mib(self.m.model, True)         # layers 0-2: 6 x 100 MiB + 10 MiB
        self.assertAlmostEqual(need_off, 410, delta=1)
        self.assertAlmostEqual(need_on, 610, delta=1)
        r = L.ram_check(self.m.model, False, avail=410 + L.RAM_ANON_MIB + L.CACHE_RAM_MIB + L.RAM_HEADROOM_MIB + 1)
        self.assertEqual(r["short"], 0)
        r = L.ram_check(self.m.model, False, avail=1000)
        self.assertGreater(r["short"], 0)
        ok = 410 + L.RAM_ANON_MIB + L.CACHE_RAM_MIB + L.RAM_HEADROOM_MIB + 1
        r = L.ram_check(self.m.model, False, avail=ok, cache=4096)          # a budget's bigger cache fills only as it is used
        self.assertEqual((r["need"], r["short"]), (round(410 + L.RAM_ANON_MIB + 4096), 0))
        self.assertGreater(L.ram_check(self.m.model, False, avail=ok, cache=1024)["need"], 0)


class TestTuneSteps(unittest.TestCase):
    """llm-tune runs the fit test and the speed test separately, per model and setting."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tuned = os.path.join(self.tmp.name, "tuned.json")
        self.p = [mock.patch.object(T, "TUNED", self.tuned), mock.patch.object(T, "HeatLog", FakeHeat)]
        for x in self.p: x.start()
        self.model = {"path": write_gguf(os.path.join(self.tmp.name, "dense.gguf"), {"token_embd.weight": MIB}), "name": "dense.gguf",
                      "size": 1, "dir": self.tmp.name, "repo": "test"}
        self.s = {"mtp": False, "draft_n": 2, "proj": None, "proj_gpu": False}
        self.calls = []

    def tearDown(self):
        for x in self.p: x.stop()
        self.tmp.cleanup()

    def fake_fit(self, *a, **k):
        self.calls.append("fit"); return 40960, 38912, "ok"

    def fake_speed(self, server, model, s, ctx, *a, **k):
        self.calls.append(("speed", ctx)); return {"4096": {"reading": 100, "writing": 10.0}}, None

    def run_one(self, what, redo=False):
        with mock.patch.object(T, "fit", self.fake_fit), mock.patch.object(T, "speed", self.fake_speed):
            return T._tune_one("srv", self.model, self.s, "mtp=off,images=cpu", "0", "gpu", 65536, self.tmp.name, 0, None, what, redo)

    def test_fit_only_saves_the_fit_and_no_speed(self):
        rec = self.run_one("fit")
        self.assertEqual(self.calls, ["fit"])
        self.assertEqual((rec["max_ctx"], rec["suggested"], rec["speed"]), (40960, 38912, None))
        with open(self.tuned) as f: self.assertEqual(json.load(f)["dense.gguf|mtp=off,images=cpu"]["suggested"], 38912)

    def test_speed_only_uses_the_saved_fit(self):
        self.run_one("fit"); self.calls.clear()
        rec = self.run_one("speed")
        self.assertEqual(self.calls, [("speed", 38912)])          # no new fit, the fit's suggestion
        self.assertTrue(rec["speed"])

    def test_speed_without_a_fit_runs_the_fit_first(self):
        self.run_one("speed")
        self.assertEqual(self.calls, ["fit", ("speed", 38912)])

    def test_needs(self):
        fit_only = {"max_ctx": 1, "suggested": 1, "speed": None}
        both = dict(fit_only, speed={"4096": {}})
        nofit = {"max_ctx": 0, "suggested": 0, "speed": None, "note": "it does not fit"}
        ramshort = {"max_ctx": 0, "suggested": 0, "ram": {"short_mib": 500}}
        self.assertEqual(T.needs(None, "both"), (True, True))
        self.assertEqual(T.needs(fit_only, "both"), (False, True))
        self.assertEqual(T.needs(fit_only, "fit"), (False, False))
        self.assertEqual(T.needs(both, "speed"), (False, False))
        self.assertEqual(T.needs(both, "speed", redo=True), (False, True))
        self.assertEqual(T.needs(nofit, "speed"), (False, False))      # nothing to measure at a context that does not fit
        self.assertEqual(T.needs(ramshort, "fit"), (True, False))      # short of RAM last time: tried again


class FakeHeat:
    def __init__(self, idx): pass
    def __enter__(self): return self
    def __exit__(self, *a): pass


class TestMoELaunch(unittest.TestCase):
    def test_tested_layouts_match_the_lab_launch_lines(self):
        """The 35B-A3B / Gemma layouts: the experts of layers 0..n-1 in RAM with the tested -ot pattern, MTP n-max 1."""
        m = {"path": "/x/Qwen_Qwen3.6-35B-A3B-IQ3_XXS.gguf", "name": "Qwen_Qwen3.6-35B-A3B-IQ3_XXS.gguf"}
        a = L.server_argv("llama-server", m, 88064, False, 1, None, False, 8080)
        self.assertEqual(a[a.index("-ot") + 1], "blk\\.(" + "|".join(map(str, range(25))) + ")\\.ffn_.*_exps.*=CPU")
        self.assertEqual(" ".join(a[a.index("--temp"):a.index("-ot")]), "--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0")
        a = L.server_argv("llama-server", m, 88064, True, 1, None, False, 8080)
        self.assertIn("--spec-draft-n-max 1 --spec-draft-p-min 0 -ctkd q4_0 -ctvd q4_0", " ".join(a))
        self.assertTrue(a[a.index("-ot") + 1].startswith("blk\\.(0|1|") and "|26)" in a[a.index("-ot") + 1])
        g = {"path": "/x/gemma-4-26B-A4B-it-UD-IQ4_XS.gguf", "name": "gemma-4-26B-A4B-it-UD-IQ4_XS.gguf"}
        a = L.server_argv("llama-server", g, 88064, False, 2, None, False, 8080)
        self.assertIn("|19)\\.ffn_", a[a.index("-ot") + 1]); self.assertIn("--top-k 64", " ".join(a))
        o = {"path": "/x/Ornith-1.5-35B-A3B-IQ3_XXS.gguf", "name": "Ornith-1.5-35B-A3B-IQ3_XXS.gguf"}
        a = L.server_argv("llama-server", o, 88064, True, 1, None, False, 8080)
        self.assertIn("--temp 0.6 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0", " ".join(a))
        self.assertEqual(next(n for k, n in L.DRAFT_N.items() if o["name"].startswith(k)), 1)
        self.assertEqual(next((n for k, n in L.DRAFT_N.items() if "Ornith-1.5-9B-Q4_K_M.gguf".startswith(k)), 2), 2)
        b = {"path": "/x/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf", "name": "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"}
        self.assertNotIn("-ot", L.server_argv("llama-server", b, 88064, False, 3, None, False, 8080))

    def test_setting_keys(self):
        self.assertEqual(L.setting_key("Ternary-Bonsai-2.5-27B-PTQ1_0.gguf", False, False), "mtp=off,images=cpu")
        self.assertEqual(L.setting_key("Qwen_Qwen3.6-35B-A3B-IQ3_XXS.gguf", True, False), "mtp=on,images=cpu,ram_layers=27")
        self.assertIn("experts of 27 layers in RAM", L.setting_label("mtp=on,images=cpu,ram_layers=27"))


class TestDownloads(unittest.TestCase):
    def test_every_download_is_pinned_and_checked(self):
        for d in L.DOWNLOADS:
            self.assertRegex(d["rev"], r"^[0-9a-f]{40}$", d["label"])
            for name, size, sha in d["files"]:
                self.assertRegex(sha, r"^[0-9a-f]{64}$", name)
                if d.get("kind") != "dir": self.assertGreater(size, 10**8, name)
        names = [d["files"][0][0] for d in L.DOWNLOADS]
        for f in ("Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0-mtp.gguf", "gemma-4-26B-A4B-it-UD-IQ4_XS.gguf",
                  "Qwen_Qwen3.6-35B-A3B-IQ3_XXS.gguf", "Ornith-1.5-35B-A3B-IQ3_XXS.gguf"):
            self.assertIn(f, names); self.assertIn(f, L.RECOMMENDED)

    def test_a_file_that_does_not_match_its_checksum_is_not_kept(self):
        import hashlib, io
        body = b"x" * 1000
        class R(io.BytesIO):
            status = 200
            def __enter__(self): return self
            def __exit__(self, *a): pass
        d = {"repo": "a/b", "rev": "0" * 40}
        with tempfile.TemporaryDirectory() as t, mock.patch.object(L.shutil, "which", lambda x: None), \
             mock.patch.object(L.urllib.request, "urlopen", lambda *a, **k: R(body)):
            self.assertFalse(L.fetch_file(d, "m.gguf", 1000, "0" * 64, t))
            self.assertEqual(os.listdir(t), [])
            self.assertTrue(L.fetch_file(d, "m.gguf", 1000, hashlib.sha256(body).hexdigest(), t))
            self.assertEqual(os.listdir(t), ["m.gguf"])

    def test_no_room_no_download(self):
        d = {"label": "big", "repo": "a/b", "rev": "0" * 40, "files": [("big.gguf", 10**12, "0" * 64)]}
        with tempfile.TemporaryDirectory() as t, mock.patch.object(L, "MODELS_DIR", t), mock.patch.object(L, "scan_models", lambda st: []), \
             mock.patch.object(L, "fetch_file", lambda *a: self.fail("downloaded with no room")), mock.patch.object(L, "yes", lambda *a, **k: True):
            self.assertFalse(L.get_download(d, {}))


C = load("check_kit", "check-kit.py")


class TestCheckKit(unittest.TestCase):
    """check-kit.py accepts the two tested plugin sets and refuses every other combination of these plugins."""
    A = {"file": "plugins/compaction-anchor.js", "options": {"parts": ["checklist", "reinsert"]}}
    SP_CONT = {"file": "plugins/system-prompt.js", "options": {"file": "{kit}/prompts/v1-1.md", "continueText": "Continue with the task."}}
    SP = {"file": "plugins/system-prompt.js", "options": {"file": "{kit}/prompts/v1-1.md"}}
    TD = {"file": "plugins/opencode-task-driver-0.4.1.js", "options": {"mode": "focus"}}

    def bad(self, *plugins):
        out = []; C.check_setup({"id": "x", "plugins": list(plugins)}, out); return out

    def test_any_task_driver_build_counts_as_the_driver(self):
        """The rule 'compaction-anchor with reinsert, or a task driver' accepts the 0.4.1 build (the default again) as
        well as 0.4.2 (Kyle 11-27: back to 0.4.1 while the next version is tested)."""
        for f in ("plugins/opencode-task-driver-0.4.1.js", "plugins/opencode-task-driver-0.4.2.js"):
            self.assertEqual(self.bad(self.SP, dict(self.TD, file=f)), [], f)
            self.assertEqual(C.kind({"file": f}), "task-driver")

    def test_the_two_tested_sets_pass(self):
        self.assertEqual(self.bad(self.A, self.SP_CONT), [])          # standard: v1.1 + continue text + checklist + reinsert
        self.assertEqual(self.bad(self.SP, self.TD), [])              # task driver: v1.1 without the continue text + the driver

    def test_other_combinations_are_refused(self):
        slim = {"file": "plugins/compaction-anchor.js", "options": {"parts": ["slim"]}}
        nsa = {"file": "plugins/compaction-anchor.js", "options": {"parts": ["checklist", "no-stop-and-ask"]}}
        for combo in [(slim, self.SP), (self.SP_CONT, self.TD), (self.A, self.SP, self.TD), (self.A, self.TD),
                      (nsa, self.SP_CONT), (self.SP, self.SP_CONT), (dict(self.TD, options={"mode": "tasks"}), self.SP),
                      (self.SP, {"file": "plugins/something-else.js"}), ({"file": "plugins/compaction-anchor.js"}, self.SP_CONT)]:
            self.assertTrue(self.bad(*combo), [p.get("options") for p in combo])

    def test_this_kit_passes(self):
        with open(os.path.join(KIT, "kit.json")) as f: self.assertEqual(C.check(json.load(f)), [])

    def test_a_setup_without_reinsert_or_a_task_driver_is_refused(self):
        """Kyle 11-26: every session has the compaction plugin (with reinsert) or the task driver. Without either, a
        long session can lose the request to a summary (a model asked for the bug texts back after 14 summaries)."""
        checklist_only = {"file": "plugins/compaction-anchor.js", "options": {"parts": ["checklist"]}}
        for combo in [(self.SP_CONT,), (self.SP,), (), (checklist_only, self.SP_CONT)]:
            out = self.bad(*combo)
            self.assertTrue(any("reinsert" in x and "task driver" in x for x in out), (combo, out))
        self.assertEqual(self.bad(self.A, self.SP_CONT), [])
        self.assertEqual(self.bad(self.SP, self.TD), [])


class TestCheckKitDriverModes(unittest.TestCase):
    """A setup may give its task driver per interaction mode (kit.json "modes" on a driver entry): 0.4.1, the tested
    build, for autonomous; 0.4.2 with only its typed-answer handling on for plan-first and interactive. Every mode then
    gets exactly one driver, and each mode's plugin list passes the same rules as a setup."""
    IM = {"name": "im", "file": "plugins/interaction-mode.js", "untested": True, "options": {"default": "autonomous"}}
    D41 = {"file": "plugins/opencode-task-driver-0.4.1.js", "modes": ["autonomous"], "options": {"mode": "focus"}}
    D42 = {"file": "plugins/opencode-task-driver-0.4.2.js", "modes": ["plan-first", "interactive"],
           "options": {"mode": "focus", "doneNotes": False, "notesAnyTask": False, "startGate": False, "leanTools": False, "typedFirstMessage": False}}

    def setUp(self):
        self.SP = {"file": "plugins/system-prompt.js", "options": {"file": "{kit}/prompts/v1-2.md"}}

    def bad(self, *plugins):
        out = []; C.check_setup({"id": "x", "plugins": list(plugins)}, out); return out

    def test_one_driver_per_mode_passes(self):
        self.assertEqual(self.bad(self.SP, self.D41, self.D42, self.IM), [])

    def test_a_mode_without_a_driver_or_with_two_is_refused(self):
        out = self.bad(self.SP, self.D41, self.IM)                                     # plan-first / interactive: no driver
        self.assertTrue(any("plan-first" in x and ("reinsert" in x or "driver" in x) for x in out), out)
        out = self.bad(self.SP, self.D41, dict(self.D42, modes=["autonomous", "interactive"]), self.IM)
        self.assertTrue(any("autonomous" in x and "task-driver appears 2 times" in x for x in out), out)
        out = self.bad(self.SP, dict(self.TD_ALL), self.D42, self.IM)                 # a driver for every mode plus another
        self.assertTrue(any("appears 2 times" in x for x in out), out)

    TD_ALL = {"file": "plugins/opencode-task-driver-0.4.1.js", "options": {"mode": "focus"}}

    def test_modes_only_on_a_driver_and_only_known_modes(self):
        out = self.bad(dict(self.SP, modes=["autonomous"]), self.D41, self.D42, self.IM)
        self.assertTrue(any("modes" in x for x in out), out)
        out = self.bad(self.SP, dict(self.D41, modes=["autonomous", "bogus"]), self.D42, self.IM)
        self.assertTrue(any("bogus" in x for x in out), out)
        out = self.bad(self.SP, dict(self.D41, modes=[]), self.D42, self.IM)
        self.assertTrue(any("modes" in x for x in out), out)

    def test_each_modes_list_keeps_the_old_rules(self):
        anchor = {"file": "plugins/compaction-anchor.js", "options": {"parts": ["checklist", "reinsert"]}}
        out = self.bad(anchor, self.SP, self.D41, self.D42, self.IM)                 # a driver beside the anchor: in every mode
        self.assertTrue(any("without the compaction-anchor parts" in x for x in out), out)
        out = self.bad(self.SP, self.D41, dict(self.D42, options={"mode": "tasks"}), self.IM)
        self.assertTrue(any("focus mode only" in x and "interactive" in x for x in out), out)


class TestKeeperPlugins(unittest.TestCase):
    """The launcher never starts a session without the compaction plugin or the task driver: if the chosen setup's one
    cannot be loaded, it uses the other setup (saying so), and if neither can be, it stops before starting anything."""
    KIT_JSON = {"setups": [
        {"id": "standard", "name": "std", "default": True, "plugins": [
            {"name": "anchor", "file": "plugins/compaction-anchor.js", "options": {"parts": ["checklist", "reinsert"]}},
            {"name": "sp", "file": "plugins/system-prompt.js"}]},
        {"id": "task-driver", "name": "td", "ask": "?", "plugins": [
            {"name": "sp", "file": "plugins/system-prompt.js"},
            {"name": "driver", "file": "plugins/opencode-task-driver-0.4.1.js", "modes": ["autonomous"]},
            {"name": "driver for answers", "file": "plugins/opencode-task-driver-0.4.2.js", "modes": ["plan-first", "interactive"]}]}]}

    def run_with(self, missing, sid, mode=None):
        have = lambda p, quiet=False: None if p["file"] in missing else "/x/" + p["file"]
        with mock.patch.object(L, "plugin_path", have), mock.patch("builtins.print"):
            return L.usable_setup(sid, self.KIT_JSON, mode)

    def test_the_chosen_setup_is_kept_when_its_plugins_load(self):
        self.assertEqual(self.run_with(set(), "task-driver"), "task-driver")
        self.assertEqual(self.run_with({"plugins/system-prompt.js"}, "standard"), "standard")   # the prompt alone may be missing

    def test_a_missing_keeper_switches_to_the_other_setup(self):
        self.assertEqual(self.run_with({"plugins/opencode-task-driver-0.4.1.js"}, "task-driver"), "standard")
        self.assertEqual(self.run_with({"plugins/compaction-anchor.js"}, "standard"), "task-driver")

    def test_only_the_driver_of_the_sessions_mode_counts(self):
        """The driver a setup gives each mode: a missing 0.4.2 file matters only to plan-first and interactive."""
        miss = {"plugins/opencode-task-driver-0.4.2.js"}
        self.assertEqual(self.run_with(miss, "task-driver", "autonomous"), "task-driver")
        self.assertEqual(self.run_with(miss, "task-driver", "interactive"), "standard")
        self.assertEqual(self.run_with({"plugins/opencode-task-driver-0.4.1.js"}, "task-driver", "plan-first"), "task-driver")

    def test_neither_keeper_stops_before_a_session(self):
        with self.assertRaises(SystemExit):
            self.run_with({"plugins/compaction-anchor.js", "plugins/opencode-task-driver-0.4.1.js"}, "standard")

    def test_a_prompt_with_a_trailing_newline_is_refused(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.object(C, "KIT", t):
            os.makedirs(os.path.join(t, "prompts")); os.makedirs(os.path.join(t, "plugins"))
            for f, text in (("prompts/p.md", "A prompt.\n"), ("plugins/system-prompt.js", "x")):
                with open(os.path.join(t, f), "w") as fh: fh.write(text)
            import hashlib
            p = {"name": "sp", "file": "plugins/system-prompt.js", "sha256": hashlib.sha256(b"x").hexdigest(), "options": {"file": "{kit}/prompts/p.md"}}
            out = []; C.check_plugin(p, False, out, {})
            self.assertTrue(any("whitespace" in x for x in out), out)


class TestCheckKitModes(unittest.TestCase):
    """The interaction-mode plugin rides along in both tested sets, after the system prompt it edits, only with its
    "untested" marker and the tested mode (autonomous) as its default; it never stands in for the reinsert part or the task
    driver, and other plugins stay refused."""
    A, TD = TestCheckKit.A, TestCheckKit.TD
    SP_CONT = {"file": "plugins/system-prompt.js", "options": {"file": "{kit}/prompts/v1-2.md", "continueText": "Continue with the task."}}
    SP = {"file": "plugins/system-prompt.js", "options": {"file": "{kit}/prompts/v1-2.md"}}
    IM = {"name": "im", "file": "plugins/interaction-mode.js", "untested": True, "options": {"default": "autonomous"}}

    def bad(self, *plugins):
        out = []; C.check_setup({"id": "x", "plugins": list(plugins)}, out); return out

    def test_both_tested_sets_pass_with_it(self):
        self.assertEqual(self.bad(self.A, self.SP_CONT, self.IM), [])
        self.assertEqual(self.bad(self.SP, self.TD, self.IM), [])

    def test_it_needs_the_untested_marker_and_autonomous_as_default(self):
        for im in (dict(self.IM, untested=None), {k: v for k, v in self.IM.items() if k != "untested"}, dict(self.IM, untested="yes"),
                   dict(self.IM, options={"default": "interactive"}), dict(self.IM, options={"default": "plan-first"}), dict(self.IM, options={})):
            self.assertTrue(self.bad(self.A, self.SP_CONT, im), im)

    def test_it_comes_after_a_prompt_with_a_questions_section(self):
        out = self.bad(self.A, self.IM, self.SP_CONT)
        self.assertTrue(any("after system-prompt.js" in x for x in out), out)
        v11 = dict(self.SP_CONT, options={"file": "{kit}/prompts/v1-1.md", "continueText": "Continue with the task."})   # no Questions section
        out = self.bad(self.A, v11, self.IM)
        self.assertTrue(any("Questions" in x for x in out), out)

    def test_the_old_bad_combinations_stay_refused_with_it(self):
        slim = {"file": "plugins/compaction-anchor.js", "options": {"parts": ["slim"]}}
        nsa = {"file": "plugins/compaction-anchor.js", "options": {"parts": ["checklist", "no-stop-and-ask"]}}
        for combo in [(slim, self.SP), (self.SP_CONT, self.TD), (self.A, self.SP, self.TD), (self.A, self.TD), (nsa, self.SP_CONT),
                      (self.SP, self.SP_CONT), (dict(self.TD, options={"mode": "tasks"}), self.SP), (self.SP, {"file": "plugins/something-else.js"}),
                      ({"file": "plugins/compaction-anchor.js"}, self.SP_CONT), (self.A, self.SP_CONT, self.IM, self.IM)]:
            self.assertTrue(self.bad(*combo, self.IM), [p.get("options") for p in combo])

    def test_it_is_not_the_reinsert_part_or_a_task_driver(self):
        for combo in [(self.IM,), (self.SP_CONT, self.IM), (self.SP, self.IM)]:
            out = self.bad(*combo)
            self.assertTrue(any("reinsert" in x and "task driver" in x for x in out), (combo, out))

    def test_the_untested_marker_does_not_let_other_plugins_in(self):
        out = self.bad(self.A, self.SP_CONT, {"name": "x", "file": "plugins/something-else.js", "untested": True, "options": {"default": "autonomous"}})
        self.assertTrue(any("no tested setup used" in x for x in out), out)

    def test_the_kit_runs_the_tested_v12_text_with_the_plugin_last(self):
        with open(os.path.join(KIT, "kit.json")) as f: kit = json.load(f)
        for s in kit["setups"]:
            sp = [p for p in s["plugins"] if p.get("file") == "plugins/system-prompt.js"]
            self.assertEqual((sp[0]["options"]["file"], sp[0]["prompt_sha256"]), ("{kit}/prompts/v1-2.md", V12_SHA), s["id"])
            im = [p for p in s["plugins"] if p.get("file") == "plugins/interaction-mode.js"]
            self.assertEqual(len(im), 1, s["id"])
            self.assertEqual((im[0]["untested"], im[0]["options"]), (True, {"default": "autonomous"}))
            self.assertIs(s["plugins"][-1], im[0])      # last: after the prompt it edits and the task driver's planning block
        import hashlib
        with open(os.path.join(KIT, "prompts", "v1-2.md"), "rb") as f: self.assertEqual(hashlib.sha256(f.read()).hexdigest(), V12_SHA)

    def test_its_file_is_checked_for_the_banned_words(self):
        """The plugin's text goes to the model and the repo is public: the whole file, comments included, is checked."""
        import hashlib
        with tempfile.TemporaryDirectory() as t, mock.patch.object(C, "KIT", t):
            os.makedirs(os.path.join(t, "plugins"))
            body = b"// built for the benchmark\nexport const X = async () => ({});\n"
            with open(os.path.join(t, "plugins", "interaction-mode.js"), "wb") as f: f.write(body)
            out = []; C.check_plugin(dict(self.IM, sha256=hashlib.sha256(body).hexdigest()), False, out, {})
            self.assertTrue(any("mentions the benchmark" in x for x in out), out)
        with open(os.path.join(KIT, "kit.json")) as f:
            real = next(p for p in json.load(f)["setups"][0]["plugins"] if p["file"] == "plugins/interaction-mode.js")
        out = []; C.check_plugin(real, False, out, {})
        self.assertEqual(out, [])


class TestEXL3(unittest.TestCase):
    """The EXL3 path (experimental): detection, TabbyAPI's settings, its health answer. TabbyAPI itself is not run here."""
    def make(self, d, size=8570690830):
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump({"quantization_config": {"quant_method": "exl3", "bits": 2.0},
                       "text_config": {"mtp_num_hidden_layers": 1, "max_position_embeddings": 262144}}, f)
        for name, n in (("model-00001-of-00002.safetensors", size), ("model-00002-of-00002.safetensors", 1000)):
            with open(os.path.join(d, name), "wb") as f: f.truncate(n)          # sparse: no disk used
        return d

    def test_found_as_an_exl3_model_and_matched_to_its_tested_settings(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.object(L, "DEFAULT_DIRS", [t]), mock.patch.object(L, "hf_cache", lambda: os.path.join(t, "none")):
            self.make(os.path.join(t, "turboderp__Qwen3.8-27B-exl3__SCP_1.75bpw"), size=8587658013)
            with open(os.path.join(t, "config.json"), "w") as f: json.dump({"model_type": "llama"}, f)      # not EXL3: ignored
            ms = [m for m in L.scan_models({}) if m.get("engine") == "exl3"]
            self.assertEqual(len(ms), 1)
            m = ms[0]
            self.assertTrue(m["exl3"]["mtp"])
            # the lab's measured 8 GB fit: 57,344 with MTP off, minus the head's 390 MiB at 18.06 KiB/token with it on
            self.assertEqual(L.EXL3_RECOMMENDED[m["exl3"]["sig"]]["ctx"], {"mtp_off": 57344, "mtp_on": 34816})
            self.assertNotIn("model-00001-of-00002.safetensors:8570690830", L.EXL3_RECOMMENDED)      # 2.00 bpw: dropped

    def test_tabby_config_is_the_lab_layout(self):
        m = {"path": "/m/turboderp__Qwen3.8-27B-exl3__SCP_2.00bpw/", "name": "x"}
        c = L.exl3_config(m, 40960, True, 2, "4,4", 8081)
        self.assertEqual((c["network"]["host"], c["network"]["port"], c["network"]["allowed_origins"]), ("127.0.0.1", 8081, []))
        self.assertEqual((c["model"]["model_dir"], c["model"]["model_name"]), ("/m", "turboderp__Qwen3.8-27B-exl3__SCP_2.00bpw"))
        self.assertEqual((c["model"]["max_seq_len"], c["model"]["cache_size"], c["model"]["cache_mode"]), (40960, 40960, "4,4"))
        self.assertEqual(c["draft_model"], {"draft_mode": "mtp", "draft_cache_mode": "4,4", "draft_num_tokens": 2})
        self.assertTrue(c["model"]["use_generation_config"]); self.assertEqual(c["model"]["tool_format"], "auto")
        self.assertEqual(L.exl3_config(m, 40960, False, 2, "4,4", 8081)["draft_model"], {"draft_mode": "disabled"})

    def test_context_is_a_multiple_of_256(self):
        st = {}
        m = {"name": "x", "exl3": {"sig": "none", "bits": 2.0, "mtp": False, "native": 262144}}
        with mock.patch.object(L, "ask", lambda *a, **k: "40000"):
            self.assertEqual(L.choose_exl3(st, m)["ctx"], 39936)
        # 1.75 bpw: MTP on by default, at the context that fits with the head; after an MTP-on start failure, off
        m = {"name": "y", "exl3": {"sig": "model-00001-of-00002.safetensors:8587658013", "bits": 1.75, "mtp": True, "native": 262144}}
        asked = []
        with mock.patch.object(L, "yes", lambda q, default=True: asked.append(default) or default), mock.patch.object(L, "ask", lambda q, default=None: default):
            c = L.choose_exl3({}, m)
            self.assertEqual((asked, c["mtp"], c["ctx"]), ([True], True, 34816))
            c = L.choose_exl3({"_mtp_failed": {"y": True}}, m)
            self.assertEqual((asked[-1], c["mtp"], c["ctx"]), (False, False, 57344))

    def test_health_accepts_tabbys_answer(self):
        import http.server, threading
        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                b = b'{"status": "healthy", "issues": []}'
                self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
            def log_message(self, *a): pass
        srv = http.server.HTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
        try: self.assertTrue(L.health(srv.server_address[1]))
        finally: srv.shutdown(); srv.server_close()

    def test_exl3_downloads_are_whole_pinned_folders(self):
        ds = [d for d in L.DOWNLOADS if d.get("kind") == "dir"]
        self.assertEqual([d["subdir"] for d in ds], ["turboderp__Qwen3.8-27B-exl3__SCP_1.75bpw"])     # 2.00 bpw dropped
        for d in ds:
            names = {f[0] for f in d["files"]}
            self.assertTrue({"config.json", "model-00001-of-00002.safetensors", "tokenizer.json"} <= names)
            self.assertTrue(all(len(f[2]) == 64 for f in d["files"]))
            w = next(f for f in d["files"] if f[0] == "model-00001-of-00002.safetensors")
            self.assertIn(f"{w[0]}:{w[1]}", L.EXL3_RECOMMENDED)
            with tempfile.TemporaryDirectory() as t, mock.patch.object(L, "MODELS_DIR", t):
                self.assertEqual(len(L.missing_files(d)), len(d["files"]))


class TestSeparateMtpHead(unittest.TestCase):
    """Qwen3.8-27B's 1-bit files keep their MTP head in a separate file (MTP/mtp-Qwen3.8-27B-Q4_0.gguf). The download
    menu gets it with the model, the launcher offers MTP only when it is there and loads it as the draft model, and
    llm-tune measures such a model with MTP off and on."""
    REV = "4af51b3542f775b0a8e4b310bfb3f17e01c306c9"
    HEAD = ("MTP/mtp-Qwen3.8-27B-Q4_0.gguf", 1369590656, "50d9ce5a6da381bbcfb31061cf73df94a90e6faf8efeddee379a9cb8f1501c6e")
    FILES = {"Qwen3.8-27B-UD-IQ1_S.gguf": (6192222208, "3895b6eaa91e705c06ad1938d16c22e86f073c6a67df86260a1da79be3d1f887"),
             "Qwen3.8-27B-UD-IQ1_M.gguf": (6729166848, "1b5165a7149ea51e683c8eaf23372188ad9fc9d1a795386f7a1b558acf847dc6")}

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.t = self.tmp.name

    def tearDown(self): self.tmp.cleanup()

    def model(self, d, name="Qwen3.8-27B-UD-IQ1_S.gguf", nextn=0):
        os.makedirs(d, exist_ok=True)
        p = write_gguf(os.path.join(d, name), {"token_embd.weight": MIB, "blk.0.attn_q.weight": MIB},
                       {"general.architecture": "qwen35", "qwen35.nextn_predict_layers": nextn, "qwen35.context_length": 262144})
        return {"path": p, "name": name, "size": os.path.getsize(p), "dir": d, "repo": "test"}

    def head(self, d, size=None):
        p = os.path.join(d, self.HEAD[0]); os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f: f.truncate(self.HEAD[1] if size is None else size)       # sparse: no disk used
        return p

    def test_the_two_downloads_are_pinned_with_their_head(self):
        ds = [d for d in L.DOWNLOADS if d["repo"] == "unsloth/Qwen3.8-27B-GGUF"]
        self.assertEqual(len(ds), 2)
        for d in ds:
            self.assertEqual((d["rev"], d["new"]), (self.REV, "2026-11-27"))
            (name, size, sha), head = d["files"]
            self.assertEqual((size, sha), self.FILES[name])
            self.assertEqual(head, self.HEAD)
            self.assertIn("being tested", d["label"])
            self.assertFalse(any(c in f[0] for f in d["files"] for c in "*?["), "exact names only, no patterns")
        self.assertEqual(sorted(d["files"][0][0] for d in ds), sorted(self.FILES))

    def test_a_file_in_the_repos_mtp_folder_is_saved_there(self):
        import hashlib, io
        body = b"h" * 1000
        class R(io.BytesIO):
            status = 200
            def __enter__(self): return self
            def __exit__(self, *a): pass
        d = {"repo": "a/b", "rev": "0" * 40}
        with mock.patch.object(L.shutil, "which", lambda x: None), mock.patch.object(L.urllib.request, "urlopen", lambda *a, **k: R(body)):
            self.assertTrue(L.fetch_file(d, "MTP/mtp-x.gguf", 1000, hashlib.sha256(body).hexdigest(), self.t))
        self.assertTrue(os.path.isfile(os.path.join(self.t, "MTP", "mtp-x.gguf")))

    def test_the_head_is_not_listed_as_a_model(self):
        m = self.model(self.t); self.head(self.t)
        write_gguf(os.path.join(self.t, "MTP", "mtp-other.gguf"), {"blk.64.nextn.eh_proj.weight": MIB})
        with mock.patch.object(L, "DEFAULT_DIRS", [self.t]), mock.patch.object(L, "hf_cache", lambda: os.path.join(self.t, "none")):
            self.assertEqual([x["name"] for x in L.scan_models({})], [m["name"]])

    def test_the_head_is_found_where_the_menu_puts_it(self):
        m = self.model(os.path.join(self.t, "models", "x"))
        self.assertIsNone(L.mtp_head_for(m))
        self.assertEqual(L.mtp_head_for(m), None)
        p = self.head(m["dir"])
        self.assertEqual(L.mtp_head_for(m), p)                                         # in the MTP folder next to it
        os.remove(p); self.head(m["dir"], size=1000)
        self.assertIsNone(L.mtp_head_for(m))                                           # a cut-off file is not used
        # a model in the Hugging Face cache: the menu puts the head in ~/models/<repo>/MTP/, and finds it there
        hub = os.path.join(self.t, "hub"); snap = os.path.join(hub, "models--unsloth--Qwen3.8-27B-GGUF", "snapshots", self.REV)
        cached = self.model(snap); cached["repo"] = "unsloth/Qwen3.8-27B-GGUF"
        models = os.path.join(self.t, "dl")
        with mock.patch.object(L, "MODELS_DIR", models), mock.patch.object(L, "hf_cache", lambda: hub), \
             mock.patch.object(L, "DEFAULT_DIRS", []), mock.patch.object(L, "scan_models", lambda st: [cached]):
            entry = next(d for d in L.DOWNLOADS if d["files"][0][0] == "Qwen3.8-27B-UD-IQ1_S.gguf")
            with mock.patch.object(L, "have_file", lambda n, s, st=None: cached["path"] if n == cached["name"] else None):
                self.assertEqual(L.target_dir(entry, {}), L.dl_dest(entry))
                self.assertEqual([f[0] for f in L.missing_files(entry, {})], [self.HEAD[0]])
                p = self.head(L.dl_dest(entry))
                self.assertEqual(L.missing_files(entry, {}), [])                       # the menu counts it as there ...
                self.assertEqual(L.mtp_head_for(cached), p)                            # ... and the launcher finds it
        bonsai = self.model(self.t, "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf", nextn=1)
        self.assertIsNone(L.mtp_head_for(bonsai))                                      # a built-in head: no separate file

    def run_choose(self, m, tuned=None, mem=None):
        asked = []
        st = {"models": {m["name"]: mem}} if mem else {}
        with mock.patch.object(L, "load_tuned", lambda: tuned or {}), mock.patch.object(L, "yes", lambda q, default=True: asked.append((q, default)) or default), \
             mock.patch("builtins.print"):
            c = L.choose(st, m, ask_ctx=False)
        return c, asked

    def test_mtp_is_offered_only_with_the_head(self):
        m = self.model(self.t)
        c, asked = self.run_choose(m)
        self.assertEqual((c["mtp"], [q for q, _ in asked if "MTP" in q]), (False, []))   # no head file: not asked
        self.head(self.t)
        c, asked = self.run_choose(m)
        self.assertEqual([d for q, d in asked if "MTP" in q], [False])                   # asked; off until measured
        k_on = L.setting_key(m["name"], True, False)
        c, asked = self.run_choose(m, {f"{m['name']}|{k_on}": {"max_ctx": 20480, "suggested": 18432}})
        self.assertEqual([d for q, d in asked if "MTP" in q], [True])                    # llm-tune found MTP on fits
        self.assertTrue(c["mtp"])

    def test_the_server_loads_the_head_as_the_draft_model(self):
        m = self.model(self.t); head = self.head(self.t)
        a = " ".join(L.server_argv("llama-server", m, 16384, True, 2, None, False, 8080))
        self.assertIn(f"--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0 -ctkd q4_0 -ctvd q4_0 -md {head} -ngld 999", a)
        self.assertIn("--temp 1.0 --top-p 0.95 --top-k 20", a)                           # Qwen3.8-27B's own sampling
        a = L.server_argv("llama-server", m, 16384, False, 2, None, False, 8080)
        self.assertNotIn("-md", a); self.assertNotIn("--spec-type", a)
        b = self.model(self.t, "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf", nextn=1)
        self.assertNotIn("-md", L.server_argv("llama-server", b, 41984, True, 3, None, False, 8080))
        q = self.model(os.path.join(self.t, "own"), nextn=1); self.head(q["dir"])          # a file with its own head: that one is used
        self.assertNotIn("-md", L.server_argv("llama-server", q, 16384, True, 2, None, False, 8080))

    def test_llm_tune_measures_mtp_off_and_on_when_the_head_is_there(self):
        m = self.model(self.t)
        self.assertEqual([s["mtp"] for s, k in T.settings_for(m)], [False])
        self.head(self.t)
        got = T.settings_for(m)
        self.assertEqual([(s["mtp"], k) for s, k in got], [(False, "mtp=off,images=cpu"), (True, "mtp=on,images=cpu")])

    def test_the_inventory_lists_them_as_being_tested(self):
        home = os.path.join(self.t, "home"); d = os.path.join(home, "models", "q")
        self.model(d); self.head(d); self.model(d, "Qwen3.8-27B-UD-IQ1_M.gguf")
        os.remove(os.path.join(d, self.HEAD[0])); self.head(d)
        out = []
        real_isdir = os.path.isdir
        with mock.patch.object(L, "HOME", home), mock.patch.object(L, "save_state", lambda st: None), \
             mock.patch.object(L.os.path, "isdir", lambda p: False if p in ("/mnt",) or p.startswith(("/media/", "/run/media/")) else real_isdir(p)), \
             mock.patch("builtins.print", lambda *a, **k: out.append(" ".join(map(str, a)))):
            L.inventory({})
        text = "\n".join(out)
        self.assertIn("Qwen3.8-27B-UD-IQ1_S.gguf", text); self.assertIn("Qwen3.8-27B-UD-IQ1_M.gguf", text)
        self.assertIn("being tested for 8 GB", text); self.assertIn("its MTP head file is there", text)
        self.assertNotIn("mtp-Qwen3.8-27B-Q4_0.gguf  ", text)


class TestBuildPin(unittest.TestCase):
    """The kit installs PrismML's prism-b12232-f702476: the CUDA 12.8 build for driver 570 or newer, else 12.4, each
    checked by its published sha256; setup_version moved on, so the launcher offers to run setup.sh after the update."""
    TAG = "prism-b12232-f702476"
    SHA = {"12.8": "5aeef1a6c543765a488920a771c4cde0931b95f4cb52dfa9aa3c7e0e106d329f",
           "12.4": "b5750a2e4eb7369093d5ec7a1e82bf3e3772fefd5e398a46e8f245d4fb3490ed"}

    def read(self, f):
        with open(os.path.join(KIT, f)) as fh: return fh.read()

    def test_setup_installs_the_new_build(self):
        s = self.read("setup.sh")
        self.assertIn(f"PRISM={self.TAG}", s)
        self.assertIn('grep -q "build 12232"', s)                   # its --version prints "version: ... (build 12232, commit f702476)"
        self.assertIn(f'if [ "${{major:-0}}" -ge 570 ]; then cu=12.8; sha={self.SHA["12.8"]}', s)
        self.assertIn(f'else cu=12.4; sha={self.SHA["12.4"]}; fi', s)
        self.assertIn('releases/download/$PRISM/$t', s)
        self.assertNotIn("12178", s)
        with open(os.path.join(KIT, "kit.json")) as f: self.assertEqual(json.load(f)["setup_version"], 4)   # 4: the mainline engine step

    def test_the_readme_install_steps_match(self):
        r = self.read("README.md")
        t = f"llama-{self.TAG}-bin-linux-cuda-12.8-x64.tar.gz"
        self.assertIn(f"releases/download/{self.TAG}/{t}", r)
        self.assertIn(f"sha256sum {t}   # {self.SHA['12.8']}", r)
        self.assertIn("PrismML build prism-b12232", r)
        self.assertIn("## What was measured (8 GB, q4_0 K/V cache, PrismML prism-b12178)", r)   # the measurements keep their build


class TestRamSignals(unittest.TestCase):
    def test_majflt_reads_field_12(self):
        with tempfile.NamedTemporaryFile("w", suffix=".stat", delete=False) as f:
            f.write("4242 (llama-server x) S 1 4242 4242 0 -1 4194560 120 0 77 0 5 6 0 0 20 0 9 0 100 200 300\n"); path = f.name
        try: self.assertEqual(T.majflt(4242, path), 77)
        finally: os.remove(path)
        self.assertIsNone(T.majflt(-1, "/nonexistent/stat"))


class TestMtpFallback(unittest.TestCase):
    """MTP stays on by default for the 35B-A3B models; when the fit test finds MTP on does not fit on this machine (the
    GPU or system RAM), it measures MTP off right after, and the launcher then suggests MTP off."""
    QWEN = "Qwen_Qwen3.6-35B-A3B-IQ3_XXS.gguf"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tuned = os.path.join(self.tmp.name, "tuned.json")
        self.m = {"path": "/x/" + self.QWEN, "name": self.QWEN, "size": 1, "dir": "/x", "repo": "t"}
        self.s_on = {"mtp": True, "draft_n": 1, "proj": None, "proj_gpu": False}
        self.k_on, self.k_off = L.setting_key(self.QWEN, True, False), L.setting_key(self.QWEN, False, False)

    def tearDown(self): self.tmp.cleanup()

    def fake_tune(self, calls, fit_on):
        def f(server, m, s, k, idx, gname, what, redo):
            calls.append(k)
            rec = ({"max_ctx": 90112, "suggested": 88064} if (fit_on or not s["mtp"]) else
                   {"max_ctx": 0, "suggested": 0, "note": "not enough free system RAM", "ram": {"short_mib": 700}})
            T.save(f"{m['name']}|{k}", rec); return rec
        return f

    def test_mtp_on_that_does_not_fit_is_followed_by_mtp_off(self):
        calls = []
        with mock.patch.object(T, "TUNED", self.tuned), mock.patch.object(T, "tune_one", self.fake_tune(calls, False)):
            T.run_todo("srv", [(self.m, self.s_on, self.k_on)], "0", "gpu", "fit", True)
        self.assertEqual(calls, [self.k_on, self.k_off])

    def test_no_fallback_when_mtp_on_fits_or_off_is_queued(self):
        calls = []
        with mock.patch.object(T, "TUNED", self.tuned), mock.patch.object(T, "tune_one", self.fake_tune(calls, True)):
            T.run_todo("srv", [(self.m, self.s_on, self.k_on)], "0", "gpu", "fit", True)
        self.assertEqual(calls, [self.k_on])
        calls = []
        with mock.patch.object(T, "TUNED", self.tuned), mock.patch.object(T, "tune_one", self.fake_tune(calls, False)):
            T.run_todo("srv", [(self.m, self.s_on, self.k_on), (self.m, dict(self.s_on, mtp=False), self.k_off)], "0", "gpu", "fit", True)
        self.assertEqual(calls, [self.k_on, self.k_off])                  # measured once, in its own place

    def test_launcher_defaults_mtp_on_and_falls_back_to_off_from_the_fit(self):
        tuned = {}
        asked = []
        def run():
            with mock.patch.object(L, "gguf_meta", lambda p, *a: {"nextn_predict_layers": 1, "context_length": 262144}), \
                 mock.patch.object(L, "projector_for", lambda m: None), mock.patch.object(L, "load_tuned", lambda: tuned), \
                 mock.patch.object(L, "load_layouts", lambda: {}), \
                 mock.patch.object(L, "ram_check", lambda *a, **k: {"need": 10000, "avail": 14000, "short": 0}), \
                 mock.patch.object(L, "yes", lambda q, default=True: (asked.append(default) if "MTP" in q else None) or default), \
                 mock.patch("builtins.print"):
                return L.choose({"ram_budget_mib": 12288}, self.m, ask_ctx=False)
        c = run()
        self.assertTrue(c["mtp"])                                         # nothing measured here: MTP on (the tested default)
        self.assertEqual(c["kv"], "q8_0")                                 # the higher-quality cache fits a 12 GB budget
        k_on, k_off = (L.setting_key(self.QWEN, m, False, None, "q8_0") for m in (True, False))   # what llm-tune measures by default
        tuned[f"{self.QWEN}|{k_on}"] = {"max_ctx": 0, "suggested": 0, "note": "not enough free system RAM"}
        tuned[f"{self.QWEN}|{k_off}"] = {"max_ctx": 90112, "suggested": 88064}
        self.assertFalse(run()["mtp"])                                    # llm-tune: MTP on does not fit, MTP off does
        self.assertEqual(asked, [True, False])


class TestRamBudget(unittest.TestCase):
    """Kyle 11-27: a model that runs partly from system RAM asks how much RAM it may use (once; llm-launch --ram changes
    it), says that more RAM is faster but leaves less for other programs, and suggests a number with room for the desktop
    and other programs. The tested layouts fit the suggestion on a 16 GB laptop. Dense models are not asked."""
    QWEN, ORN, GEM = "Qwen_Qwen3.6-35B-A3B-IQ3_XXS.gguf", "Ornith-1.5-35B-A3B-IQ3_XXS.gguf", "gemma-4-26B-A4B-it-UD-IQ4_XS.gguf"
    MEMTOTAL_16GB = 15770                                    # MiB: what /proc/meminfo says on a 16 GB laptop

    class TTY:
        def isatty(self): return True

    def test_the_suggestion_admits_every_tested_layout_on_16_gb(self):
        b = L.suggested_budget_mib(self.MEMTOTAL_16GB)
        self.assertTrue(11 * 1024 <= b <= 12.5 * 1024, b)
        self.assertGreaterEqual(self.MEMTOTAL_16GB - b, L.RAM_LEAVE_MIB)
        with mock.patch.object(L, "load_layouts", lambda: {}):
            for name in (self.QWEN, self.ORN, self.GEM):
                for mtp in ((False, True) if L.RECOMMENDED[name].get("mtp_on") else (False,)):
                    for kv in L.KV_TYPES:
                        p = L.moe_plan({"name": name, "path": None}, mtp, kv, b)
                        self.assertTrue(p["fits"], (name, mtp, kv, p))
            # the measured q4_0 need of the tested Qwen layout (layers 0-24 + embeddings, working memory, 2 GB cache): 10.9 GB
            self.assertAlmostEqual(L.moe_plan({"name": self.QWEN, "path": None}, False, "q4_0", None)["need"], 11136, delta=2)
        self.assertEqual(L.suggested_budget_mib(64 * 1024), (64 * 1024 - 64 * 1024 // 5) // 256 * 256)   # a fifth on a bigger machine

    def ask(self, st, answers, again=False, total=15770):
        printed, saved, asked = [], [], []
        def fake_ask(q, default=None):
            asked.append(default); v = answers.pop(0); return v if v else default
        with mock.patch.object(L.sys, "stdin", self.TTY()), mock.patch.object(L, "ask", fake_ask), \
             mock.patch.object(L, "meminfo", lambda: {"MemTotal": total}), mock.patch.object(L, "save_state", lambda x: saved.append(dict(x))), \
             mock.patch("builtins.print", lambda *a, **k: printed.append(" ".join(map(str, a)))):
            b = L.ask_ram_budget(st, again)
        return b, "\n".join(printed), saved, asked

    def test_asked_once_with_a_plain_question_and_kept(self):
        st = {}
        b, text, saved, asked = self.ask(st, [""])
        sug = L.suggested_budget_mib(15770)
        self.assertEqual(b, sug // 64 * 64)
        self.assertEqual(saved[-1]["ram_budget_mib"], b)
        self.assertIn("More RAM makes it faster, but leaves less for your other programs.", text)
        self.assertIn(f"Suggested: {sug / 1024:.1f} GB", text)
        self.assertIn("This laptop has 15.4 GB", text)
        self.assertIn("llm-launch --ram", text)
        self.assertEqual(asked, [f"{sug / 1024:.1f}"])
        b2, text2, saved2, asked2 = self.ask(st, [])                 # kept: not asked again
        self.assertEqual((b2, asked2, text2), (b, [], ""))
        b3, _, saved3, asked3 = self.ask(st, ["9.5"], again=True)     # llm-launch --ram: asked again, the old answer as default
        self.assertEqual((b3, asked3), (int(9.5 * 1024) // 64 * 64, [f"{b / 1024:.1f}"]))
        b4, _, _, _ = self.ask({}, ["lots", "1", "40", "8"])            # not a number, too little, more than there is
        self.assertEqual(b4, 8192)

    def test_no_terminal_uses_the_suggestion_without_saving_it(self):
        with mock.patch.object(L, "meminfo", lambda: {"MemTotal": 15770}), mock.patch.object(L, "save_state", lambda x: self.fail("saved")):
            self.assertEqual(L.ask_ram_budget({}), L.suggested_budget_mib(15770))
            self.assertEqual(L.ask_ram_budget({"ram_budget_mib": 9000}), 9000)

    def test_a_dense_model_is_not_asked(self):
        with tempfile.TemporaryDirectory() as t:
            p = write_gguf(os.path.join(t, "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"), {"token_embd.weight": MIB}, {"general.architecture": "qwen3"})
            m = {"path": p, "name": os.path.basename(p), "size": 1, "dir": t, "repo": "x"}
            with mock.patch.object(L, "ask_ram_budget", lambda *a, **k: self.fail("asked the RAM question")), \
                 mock.patch.object(L, "yes", lambda q, default=True: self.fail(q) if "K/V" in q or "q8_0" in q else default), \
                 mock.patch("builtins.print"):
                c = L.choose({}, m, ask_ctx=False)
        self.assertEqual((c["kv"], c["cache_mib"]), ("q8_0", None))      # llm-tune checks q8_0 first; no RAM budget, the tested cache size
        self.assertIn("--cache-type-k q8_0", " ".join(L.server_argv("llama-server", m, 88064, False, 3, None, False, 8080, kv=c["kv"])))

    def test_the_budget_sizes_the_prompt_cache_and_gates_the_layout(self):
        m = {"name": self.QWEN, "path": None}
        with mock.patch.object(L, "load_layouts", lambda: {}):
            base = L.moe_plan(m, False, "q4_0", None)
            self.assertEqual(base["cache"], L.CACHE_RAM_MIB)                                        # no budget: the tested 2 GB
            room = base["resident"] + L.RAM_ANON_MIB
            self.assertEqual(L.moe_plan(m, False, "q4_0", room + 3000)["cache"], 3000)             # what the budget leaves
            self.assertEqual(L.moe_plan(m, False, "q4_0", room + 20000)["cache"], L.CACHE_MAX_MIB)
            tight = L.moe_plan(m, False, "q4_0", room + 600)
            self.assertEqual((tight["cache"], tight["fits"]), (600, True))
            self.assertFalse(L.moe_plan(m, False, "q4_0", room + 100)["fits"])
        with tempfile.TemporaryDirectory() as t:
            env = {}
            class P: pid = 1
            def fake_popen(argv, **k): env.update(k["env"]); return P()
            with mock.patch.object(L, "LOG_DIR", t), mock.patch.object(L.subprocess, "Popen", fake_popen):
                L.start_server("llama-server", {"path": "/x/m.gguf", "name": "m.gguf"}, 4096, False, 2, None, False, 8080,
                               os.path.join(t, "log"), kv="q8_0", cache_mib=3000)
        self.assertEqual(env["LLAMA_ARG_CACHE_RAM"], "3000")


class TestQualityFirst(unittest.TestCase):
    """Kyle 11-27: the default is the highest-quality setting that fits; faster, lower-quality ones stay selectable,
    marked "faster, lower quality, not recommended". For a mixture-of-experts model: the q8_0 K/V cache when its layout
    fits the RAM budget (q4_0 otherwise), and the largest file of a model offered in several sizes that fits. MTP off is
    not lower quality: it gives way before the K/V cache does."""
    QWEN = "Qwen_Qwen3.6-35B-A3B-IQ3_XXS.gguf"

    def test_q8_0_takes_more_layers_in_ram_and_its_own_key(self):
        with mock.patch.object(L, "load_layouts", lambda: {}):
            self.assertEqual(L.cpu_layers_for(self.QWEN, False), 25)
            self.assertEqual(L.cpu_layers_for(self.QWEN, False, "q8_0"), 27)       # 430 MiB more cache at 88k: layers 25-26
            self.assertEqual(L.setting_key(self.QWEN, False, False, None, "q8_0"), "mtp=off,images=cpu,kv=q8_0,ram_layers=27")
            self.assertEqual(L.setting_key(self.QWEN, True, False), "mtp=on,images=cpu,ram_layers=27")   # q4_0 keys unchanged
            self.assertEqual(L.setting_key(self.QWEN, False, False, None, "q4_0"), "mtp=off,images=cpu,ram_layers=25")
            self.assertTrue(L.layout_estimated(self.QWEN, False, "q8_0"))
            self.assertFalse(L.layout_estimated(self.QWEN, False, "q4_0"))
            self.assertIn("K/V q8_0", L.setting_label("mtp=off,images=cpu,kv=q8_0,ram_layers=27"))
        a = " ".join(L.server_argv("llama-server", {"path": "/x/" + self.QWEN, "name": self.QWEN}, 88064, True, 1, None, False, 8080, kv="q8_0"))
        self.assertIn("--cache-type-k q8_0 --cache-type-v q8_0", a)
        self.assertIn("-ctkd q8_0 -ctvd q8_0", a)

    def kv_question(self, budget, mtp=False):
        printed, asked = [], []
        with mock.patch.object(L, "load_layouts", lambda: {}), mock.patch.object(L, "yes", lambda q, default=True: asked.append((q, default)) or default), \
             mock.patch("builtins.print", lambda *a, **k: printed.append(" ".join(map(str, a)))):
            kv = L.choose_kv({"name": self.QWEN, "path": None}, mtp, budget)
        return kv, "\n".join(printed), asked

    def test_the_kv_question_defaults_to_the_best_that_fits(self):
        kv, text, asked = self.kv_question(12032)
        self.assertEqual((kv, asked), ("q8_0", [("Use q8_0?", True)]))
        self.assertIn("q8_0: the highest quality that fits (recommended)", text)
        self.assertIn("q4_0: faster, lower quality, not recommended", text)
        need8 = L.moe_plan({"name": self.QWEN, "path": None}, False, "q8_0", None)["resident"] + L.RAM_ANON_MIB + L.CACHE_MIN_MIB
        kv, text, asked = self.kv_question(need8 - 200)                       # q8_0's layout does not fit, q4_0's does
        self.assertEqual((kv, asked), ("q4_0", [("Use q8_0?", False)]))
        self.assertIn("q8_0: needs about", text); self.assertIn("more than the", text)
        self.assertIn("q4_0: the highest quality that fits (recommended)", text)
        self.assertNotIn("not recommended", text)

    def test_mtp_gives_way_before_the_kv_cache(self):
        """A budget that holds q8_0 with MTP off but not with it on: q8_0 stays, MTP off is suggested."""
        m = {"path": "/x/" + self.QWEN, "name": self.QWEN, "size": 1, "dir": "/x", "repo": "t"}
        with mock.patch.object(L, "load_layouts", lambda: {}):
            off = L.moe_plan({"name": self.QWEN, "path": None}, False, "q8_0", None)
            on = L.moe_plan({"name": self.QWEN, "path": None}, True, "q8_0", None)
        budget = (off["resident"] + on["resident"]) // 2 + L.RAM_ANON_MIB + L.CACHE_MIN_MIB
        asked = []
        with mock.patch.object(L, "gguf_meta", lambda p, *a: {"nextn_predict_layers": 1, "context_length": 262144}), \
             mock.patch.object(L, "projector_for", lambda mm: None), mock.patch.object(L, "load_tuned", lambda: {}), mock.patch.object(L, "load_layouts", lambda: {}), \
             mock.patch.object(L, "gguf_tensors", lambda p: {}), mock.patch.object(L, "meminfo", lambda: {"MemAvailable": 15000, "MemTotal": 15770}), \
             mock.patch.object(L, "yes", lambda q, default=True: asked.append((q, default)) or default), mock.patch("builtins.print"):
            c = L.choose({"ram_budget_mib": budget}, m, ask_ctx=False)
        self.assertEqual(asked, [("Use MTP?", False), ("Use q8_0?", True)])
        self.assertEqual((c["mtp"], c["kv"]), (False, "q8_0"))
        self.assertEqual(c["key"], "mtp=off,images=cpu,kv=q8_0,ram_layers=27")

    FAM = {"fam-Q2.gguf": {"family": "fam", "rank": 2, "cpu_layers": {"mtp_off": 2}, "layer_mib": [100.0] * 4, "embd_mib": 0},
           "fam-Q3.gguf": {"family": "fam", "rank": 3, "cpu_layers": {"mtp_off": 2}, "layer_mib": [400.0] * 4, "embd_mib": 0},
           "fam-Q4.gguf": {"family": "fam", "rank": 4, "cpu_layers": {"mtp_off": 3}, "layer_mib": [900.0] * 4, "embd_mib": 0}}

    def test_a_smaller_file_than_fits_is_marked_and_a_bigger_one_says_why_not(self):
        with mock.patch.dict(L.RECOMMENDED, self.FAM), mock.patch.object(L, "load_layouts", lambda: {}):
            budget = 800 + L.RAM_ANON_MIB + L.CACHE_MIN_MIB                     # Q3 needs 800 MiB in RAM: fits; Q4 2,700: does not
            all3 = {n: None for n in self.FAM}
            self.assertEqual(L.quant_advice("fam-Q3.gguf", budget, all3), "")
            self.assertEqual(L.quant_advice("fam-Q2.gguf", budget, all3), "faster, lower quality, not recommended")
            self.assertTrue(L.quant_advice("fam-Q4.gguf", budget, all3).startswith("needs about"))
            self.assertEqual(L.quant_advice("fam-Q2.gguf", budget, {"fam-Q2.gguf": None}), "")   # the only one on disk: nothing better here
            self.assertEqual(L.quant_advice("Ternary-Bonsai-2.5-27B-PTQ1_0.gguf", budget, all3), "")
            dls = [{"label": n, "repo": "a/b", "rev": "0" * 40, "new": "x", "files": [(n, 10**9, "0" * 64)]} for n in self.FAM]
            st = {"ram_budget_mib": budget}
            with mock.patch.object(L, "DOWNLOADS", dls):
                self.assertEqual([L.download_advice(d, st)[:12] for d in dls], ["faster, lowe", "recommended:", "needs about "])
                got = []
                with mock.patch.object(L, "missing_files", lambda d, st=None: d["files"]), mock.patch.object(L, "save_state", lambda x: None), \
                     mock.patch.object(L, "get_download", lambda d, st=None, ask_first=True: got.append(d["files"][0][0])), \
                     mock.patch.object(L, "disk_free", lambda *a: 10**12), mock.patch("builtins.print"):
                    L.offer_new_downloads(st)
                self.assertEqual(got, ["fam-Q3.gguf"])                                  # only the recommended size is offered
                self.assertEqual(sorted(st["offered_downloads"]), sorted(self.FAM))     # the others stay in the menu, not offered again


class TestLayoutSearch(unittest.TestCase):
    """An estimated mixture-of-experts layout: llm-tune's fit finds the fewest layers whose experts stay in RAM for the
    suggested context to load, within the RAM budget, saves it, and the launcher then uses that same layout (its keys
    agree); a setting over the RAM budget is recorded as such without starting a server."""
    QWEN = "Qwen_Qwen3.6-35B-A3B-IQ3_XXS.gguf"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.p = [mock.patch.object(L, "LAYOUTS", os.path.join(self.tmp.name, "layouts.json")), mock.patch.object(L, "STATE_DIR", self.tmp.name),
                  mock.patch.object(T, "TUNED", os.path.join(self.tmp.name, "tuned.json")), mock.patch.object(L, "gguf_tensors", lambda p: {})]
        for x in self.p: x.start()
        self.m = {"path": None, "name": self.QWEN, "size": 1, "dir": "/x", "repo": "t"}

    def tearDown(self):
        for x in self.p: x.stop()
        self.tmp.cleanup()

    def test_the_fewest_layers_that_load_within_the_budget(self):
        """It loads from 26 layers in RAM, but leaves the 512 MiB margin only from 28 (300 MiB more per layer)."""
        tried = []
        def fake_start(server, model, ctx, s, log):
            tried.append(s["cpu_layers"]); return None, s["cpu_layers"] >= 26
        free = lambda idx: (7000, (tried[-1] - 26) * 300 + 100)
        with mock.patch.object(T, "start", fake_start), mock.patch.object(T, "stop", lambda: None), mock.patch.object(T, "mem", free), \
             mock.patch("builtins.print"):
            n, ok = T.fit_layout("srv", self.m, {"mtp": False, "kv": "q8_0", "budget": None}, 88064, "0", self.tmp.name)
        self.assertEqual((n, ok), (28, True))
        self.assertEqual(tried[0], 40)                        # the most first, then halving down from there
        self.assertTrue(set(tried) <= set(range(23, 41)))     # never below the estimate (27) minus four
        budget = L.ram_resident_mib(self.m, False, kv="q8_0", n=24) + L.RAM_ANON_MIB + L.CACHE_MIN_MIB + 1
        tried.clear()
        with mock.patch.object(T, "start", fake_start), mock.patch.object(T, "stop", lambda: None), mock.patch.object(T, "mem", free), \
             mock.patch("builtins.print"):
            n, ok = T.fit_layout("srv", self.m, {"mtp": False, "kv": "q8_0", "budget": budget}, 88064, "0", self.tmp.name)
        self.assertEqual((n, ok, tried), (24, False, [24]))  # the budget allows 24 at most, and 24 does not load

    def test_the_layout_found_is_the_one_the_launcher_uses(self):
        def fake_start(server, model, ctx, s, log): return None, s["cpu_layers"] >= 26
        def fake_fit(server, model, s, idx, native, logdir, info=None):
            self.assertEqual(s["cpu_layers"], 26); return 90112, 88064, "ok"
        s = {"mtp": False, "kv": "q8_0", "budget": 14000, "draft_n": 1, "proj": None, "proj_gpu": False, "cache_mib": 2048}
        k = L.setting_key(self.QWEN, False, False, None, "q8_0")
        self.assertEqual(k, "mtp=off,images=cpu,kv=q8_0,ram_layers=27")            # estimated
        with mock.patch.object(T, "start", fake_start), mock.patch.object(T, "stop", lambda: None), mock.patch.object(T, "fit", fake_fit), \
             mock.patch.object(T, "mem", lambda idx: (6000, T.LAYOUT_MARGIN_MIB)), \
             mock.patch.object(L, "ram_check", lambda *a, **kw: {"need": 9000, "avail": 14000, "short": 0}), mock.patch("builtins.print"):
            rec = T._tune_one("srv", self.m, s, k, "0", "gpu", 131072, self.tmp.name, 0, None, "fit", False)
        self.assertEqual(rec["suggested"], 88064)
        self.assertEqual(L.cpu_layers_for(self.QWEN, False, "q8_0"), 26)
        self.assertFalse(L.layout_estimated(self.QWEN, False, "q8_0"))
        k2 = L.setting_key(self.QWEN, False, False, None, "q8_0")
        self.assertEqual(k2, "mtp=off,images=cpu,kv=q8_0,ram_layers=26")
        with open(T.TUNED) as f: self.assertIn(f"{self.QWEN}|{k2}", json.load(f))
        a = L.server_argv("s", {"path": "/x/q", "name": self.QWEN}, 88064, False, 1, None, False, 1, kv="q8_0")
        self.assertEqual(a[a.index("-ot") + 1], "blk\\.(" + "|".join(map(str, range(26))) + ")\\.ffn_.*_exps.*=CPU")
        self.assertEqual(L.cpu_layers_for(self.QWEN, False), 25)                     # the tested q4_0 layout is untouched

    def test_over_the_budget_nothing_starts(self):
        started = []
        s = {"mtp": False, "kv": "q4_0", "budget": 4000, "draft_n": 1, "proj": None, "proj_gpu": False}
        with mock.patch.object(T, "start", lambda *a, **k: started.append(1) or (None, False)), \
             mock.patch.object(L, "meminfo", lambda: {"MemAvailable": 15000}):
            held, sug, note = T.fit("srv", self.m, s, "0", 65536, self.tmp.name, info := {})
        self.assertEqual((held, started), (None, []))
        self.assertIn("more RAM than you allowed", note)
        self.assertTrue(info["over_budget"])
        self.assertEqual(T.needs({"max_ctx": 0, "suggested": 0, "ram": info}, "fit"), (True, False))   # tried again next time

    def test_settings_for_measures_the_default_kv(self):
        with mock.patch.object(L, "gguf_meta", lambda p, *a: {"nextn_predict_layers": 1}), mock.patch.object(L, "projector_for", lambda m: None):
            got = T.settings_for(dict(self.m, path="/x/" + self.QWEN), 12032)
        self.assertEqual([(s["mtp"], s["kv"], k) for s, k in got],
                         [(False, "q8_0", "mtp=off,images=cpu,kv=q8_0,ram_layers=27"), (True, "q8_0", "mtp=on,images=cpu,kv=q8_0,ram_layers=29")])
        self.assertTrue(all(s["budget"] == 12032 and s["cache_mib"] >= L.CACHE_MIN_MIB for s, k in got))


class TestKvRule(unittest.TestCase):
    """Kyle 11-27: never an f16 K/V cache; q8_0 by default, q4_0 only where q8_0 does not hold the context the kit gives
    the model. Dense models: the type follows the context (no question); llm-tune checks q8_0 once at that context."""
    B27, B9, B9M = "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf", "Ternary-Bonsai-2-9B-PTQ1_0.gguf", "Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf"

    def test_the_type_follows_the_context(self):
        self.assertEqual(L.kv_for_context(self.B27, False, 88064, 88064), "q4_0")      # q8_0 cannot hold the tested 88k
        lim, src = L.q8_limit(self.B27, False, 88064)
        self.assertEqual(src, "estimated"); self.assertTrue(40000 <= lim < 88064, lim)
        self.assertEqual(L.kv_for_context(self.B27, False, 40960, 88064), "q8_0")      # a smaller context typed in: q8_0
        self.assertEqual(L.kv_for_context(self.B9, False, 262144, 262144), "q8_0")     # 4.6 GB used at 262k: room for q8_0
        self.assertEqual(L.kv_for_context(self.B9M, True, 262144, 262144), "q4_0")     # 5.9 GB used: no room
        self.assertEqual(L.kv_for_context("someone-else-7B.gguf", False, 32768), "q8_0")   # nothing known: q8_0
        self.assertEqual(L.q8_limit(self.B27, False, 97280, {"suggested": 49152})[0], 49152)        # measured wins
        lim, _ = L.q8_limit(self.B9, False, 262144, {"suggested": 0, "checked": 262144})              # it did not hold 262k
        self.assertLess(lim, 262144)

    def choose(self, name, tuned=None, answer=None, st=None):
        with tempfile.TemporaryDirectory() as t:
            p = write_gguf(os.path.join(t, name), {"token_embd.weight": MIB}, {"general.architecture": "qwen3", "qwen3.context_length": 262144})
            m = {"path": p, "name": name, "size": 1, "dir": t, "repo": "x"}
            printed = []
            with mock.patch.object(L, "load_tuned", lambda: tuned or {}), mock.patch.object(L, "yes", lambda q, default=True: default), \
                 mock.patch.object(L, "ask", lambda q, default=None: answer or default), \
                 mock.patch("builtins.print", lambda *a, **k: printed.append(" ".join(map(str, a)))):
                return L.choose(st or {}, m), "\n".join(printed)

    def test_the_launcher_picks_it_from_the_context(self):
        c, text = self.choose(self.B27)
        self.assertEqual((c["ctx"], c["kv"], c["key"]), (88064, "q4_0", "mtp=off,images=cpu"))      # the tested key, as before
        self.assertIn("q8_0 (the higher quality) holds up to about", text)
        c, _ = self.choose(self.B27, answer="32k")
        self.assertEqual((c["kv"], c["key"], c["ctx_key"]), ("q8_0", "mtp=off,images=cpu,kv=q8_0", "mtp=off,images=cpu"))
        c, text = self.choose(self.B9)
        self.assertEqual((c["ctx"], c["kv"]), (262144, "q8_0"))
        self.assertIn("it holds this context (estimated)", text)
        c, _ = self.choose(self.B27, st={"_kv_failed": {self.B27: True}}, answer="32k")                 # it just failed with q8_0
        self.assertEqual(c["kv"], "q4_0")

    def test_llm_tune_checks_q8_0_once_at_the_context_then_falls_back(self):
        with tempfile.TemporaryDirectory() as t:
            p = write_gguf(os.path.join(t, self.B27), {"token_embd.weight": MIB}, {"general.architecture": "qwen3"})
            m = {"path": p, "name": self.B27, "size": 1, "dir": t, "repo": "x"}
            tuned = os.path.join(t, "tuned.json")
            with mock.patch.object(T, "TUNED", tuned), mock.patch.object(L, "load_tuned", lambda: T.load_tuned()):
                got = T.settings_for(m)
                self.assertEqual([(s["kv"], s["check_at"], k) for s, k in got], [("q8_0", 88064, "mtp=off,images=cpu,kv=q8_0")])
                calls = []
                def fake_tune(server, mm, ss, k, idx, gname, what, redo):
                    calls.append((k, ss.get("check_at")))
                    rec = {"max_ctx": 0, "suggested": 0, "checked": ss["check_at"]} if ss.get("kv") else {"max_ctx": 90112, "suggested": 88064}
                    T.save(f"{mm['name']}|{k}", rec); return rec
                with mock.patch.object(T, "tune_one", fake_tune), mock.patch("builtins.print"):
                    T.run_todo("srv", [(m, *got[0])], "0", "gpu", "fit", False)
                self.assertEqual(calls, [("mtp=off,images=cpu,kv=q8_0", 88064), ("mtp=off,images=cpu", None)])
                calls.clear()                                                  # both measured: nothing more next time
                with mock.patch.object(T, "tune_one", fake_tune), mock.patch("builtins.print"):
                    T.run_todo("srv", [(m, *T.settings_for(m)[0])], "0", "gpu", "fit", False)
                self.assertEqual(calls[1:], [])
            # a model with no known context: q4_0 first, then q8_0 checked at what q4_0 found
            other = dict(m, name="Other-8B.gguf")
            with mock.patch.object(T, "TUNED", os.path.join(t, "t2.json")):
                got = T.settings_for(other)
                self.assertEqual([k for s, k in got], ["mtp=off,images=cpu"])
                calls = []
                def fake2(server, mm, ss, k, idx, gname, what, redo):
                    calls.append((k, ss.get("check_at"))); rec = {"max_ctx": 65536, "suggested": 63488}; T.save(f"{mm['name']}|{k}", rec); return rec
                with mock.patch.object(T, "tune_one", fake2), mock.patch("builtins.print"):
                    T.run_todo("srv", [(other, *got[0])], "0", "gpu", "fit", False)
                self.assertEqual(calls, [("mtp=off,images=cpu", None), ("mtp=off,images=cpu,kv=q8_0", 63488)])

    def test_the_check_is_one_load_and_one_full_prompt(self):
        loads, holds = [], []
        class P:
            pid = 1
            def poll(self): return None
        def fake_start(server, model, ctx, s, log): loads.append((ctx, s.get("kv"))); return P(), True
        posted = []
        s = {"mtp": False, "draft_n": 2, "proj": None, "proj_gpu": False, "kv": "q8_0", "check_at": 88064}
        m = {"path": None, "name": self.B27}
        with tempfile.TemporaryDirectory() as t, mock.patch.object(T, "start", fake_start), mock.patch.object(T, "stop", lambda: None), \
             mock.patch.object(T, "mem", lambda idx: (7000, 900)), mock.patch.object(T, "post", lambda *a, **k: posted.append(a[0]) or {"tokens": [1] * 10}), \
             mock.patch.object(T, "ask_at_depth", lambda *a, **k: {}), mock.patch.object(T, "majflt", lambda *a: 0), \
             mock.patch.object(L, "meminfo", lambda: {"MemAvailable": 12000}), mock.patch("builtins.print"):
            held, sug, note = T.fit("srv", m, s, "0", 262144, t, {})
        self.assertEqual((held, sug), (88064, 88064))
        self.assertEqual(loads, [(88064, "q8_0"), (88064, "q8_0")])              # loads, then the full-prompt hold: no search


class TestNoF16(unittest.TestCase):
    """Every path that starts an engine passes an explicit, non-f16 K/V cache type for the model and for its draft."""
    F16 = re.compile(r"\bf16\b|\bfp16\b", re.I)

    def test_llama_server_command_lines(self):
        for name, mtp in (("Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf", True), ("Qwen_Qwen3.6-35B-A3B-IQ3_XXS.gguf", True), ("x.gguf", False)):
            for kv in (None, "q4_0", "q8_0"):
                a = L.server_argv("llama-server", {"path": "/x/" + name, "name": name}, 8192, mtp, 2, None, False, 8080, kv=kv)
                for flag in ("--cache-type-k", "--cache-type-v") + (("-ctkd", "-ctvd") if mtp else ()):
                    self.assertIn(a[a.index(flag) + 1], ("q4_0", "q8_0"), (name, kv, flag))
                self.assertIsNone(self.F16.search(" ".join(a)))
        seen = []
        with mock.patch.object(L, "start_server", lambda *a, **k: seen.append(k.get("kv")) or (None, None)), mock.patch.object(L, "wait_ready", lambda *a, **k: False):
            T.start("srv", {"path": "/x", "name": "x"}, 4096, {"mtp": False, "draft_n": 2, "proj": None, "proj_gpu": False, "kv": "q8_0"}, "/dev/null")
        self.assertEqual(seen, ["q8_0"])

    def test_tabby_and_lldash_profiles(self):
        m = {"path": "/m/turboderp__Qwen3.8-27B-exl3__SCP_1.75bpw/", "name": "x", "exl3": {"sig": "model-00001-of-00002.safetensors:8587658013"}}
        for mode in ("8,8", "4,4"):
            c = L.exl3_config(m, 20480, True, 2, mode, 8081)
            self.assertEqual((c["model"]["cache_mode"], c["draft_model"]["draft_cache_mode"]), (mode, mode))
        asked = []
        with mock.patch.object(L, "yes", lambda q, default=True: default), mock.patch("builtins.print"):
            for ctx, want in (("16k", "8,8"), ("20k", "4,4"), ("", "4,4")):   # MTP on: 8,8 holds about 18k (estimated)
                with mock.patch.object(L, "ask", lambda q, default=None, ctx=ctx: ctx or default):
                    self.assertEqual(L.choose_exl3({}, {"name": "y", "exl3": {"sig": "model-00001-of-00002.safetensors:8587658013", "bits": 1.75,
                                                                               "mtp": True, "native": 262144}})["cache_mode"], want, ctx)
            with mock.patch.object(L, "ask", lambda q, default=None: "40000"):
                self.assertEqual(L.choose_exl3({}, {"name": "z", "exl3": {"sig": "none", "bits": 2.0, "mtp": False, "native": 262144}})["cache_mode"], "8,8")
        P = load("make_profiles", "make-profiles.py")
        with tempfile.TemporaryDirectory() as t:
            for name in ("Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf", "Ternary-Bonsai-2-9B-PTQ1_0.gguf"):
                write_gguf(os.path.join(t, name), {"token_embd.weight": MIB}, {"general.architecture": "qwen3", "qwen3.nextn_predict_layers": int("mtp" in name)})
            with mock.patch.object(P.L, "load_tuned", lambda: {}), mock.patch.object(P.L, "load_state", lambda: {}):
                profs = {}
                for name in os.listdir(t):
                    profs.update(P.profiles_for({"path": os.path.join(t, name), "name": name, "dir": t}))
        self.assertEqual({k: (v["cacheK"], v["cacheV"]) for k, v in profs.items()},
                         {"bonsai2.5-27b-mtp-41k": ("q4_0", "q4_0"), "bonsai2.5-27b-88k": ("q4_0", "q4_0"), "bonsai2-9b-262k": ("q8_0", "q8_0")})
        self.assertIn("-ctkd q4_0 -ctvd q4_0", profs["bonsai2.5-27b-mtp-41k"]["argString"])
        self.assertEqual({k: (v["temp"], v["topP"], v["topK"], v["minP"], v["presencePenalty"]) for k, v in profs.items()}["bonsai2.5-27b-88k"], (1.0, 0.95, 20, 0.05, 0))


class TestExplicitSampling(unittest.TestCase):
    """Kyle 11-27: sampling is always explicit, at the maker's values, never greedy: every file the kit names gets all five
    values on its command line; any other file gets its GGUF's values, or llama.cpp's defaults written out."""
    FIVE = ("--temp", "--top-p", "--top-k", "--min-p", "--presence-penalty")

    def test_every_model_the_kit_names(self):
        names = set(L.RECOMMENDED) | {d["files"][0][0] for d in L.DOWNLOADS if d.get("kind") != "dir"} | set(L.BEING_TESTED)
        for name in sorted(names):
            a = L.server_argv("llama-server", {"path": "/nonexistent/" + name, "name": name}, 8192, False, 2, None, False, 8080)
            for f in self.FIVE: self.assertIn(f, a, name)
            self.assertEqual(L.sampling_known({"name": name, "path": None}), "kit", name)
            self.assertGreater(float(a[a.index("--temp") + 1]), 0, name)                    # never greedy
        a = L.server_argv("s", {"path": "/x", "name": "gemma-4-26B-A4B-it-UD-IQ4_XS.gguf"}, 8192, False, 2, None, False, 1)
        self.assertEqual(" ".join(a[a.index("--temp"):a.index("--temp") + 10]), "--temp 1.0 --top-p 0.95 --top-k 64 --min-p 0 --presence-penalty 0")

    # general.sampling as read from the headers of the files at the kit's pinned revisions (11-27). min_p / penalty_repeat
    # missing = the file gives none.
    GGUF = {
        "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf": {"temp": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.05},
        "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf": {"temp": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.05},
        "Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0-mtp.gguf": {"temp": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.05},
        **{f"Ternary-Bonsai-2-9B-{q}.gguf": {"temp": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "penalty_repeat": 1.0}
           for q in ("PTQ1_0", "PQ2_0-MTP-Q8_0", "PQ2_0", "Q2_0")},
        "Ornith-1.5-9B-Q4_K_M.gguf": {},
        "Ornith-1.5-35B-A3B-IQ3_XXS.gguf": {"temp": 1.0, "top_p": 0.95, "top_k": 20},
        "Qwen_Qwen3.6-35B-A3B-IQ3_XXS.gguf": {"temp": 1.0, "top_p": 0.95, "top_k": 20},
        "gemma-4-26B-A4B-it-UD-IQ4_XS.gguf": {"temp": 1.0, "top_p": 0.95, "top_k": 64},
        "Qwen3.8-27B-UD-IQ1_S.gguf": {"temp": 1.0, "top_p": 0.95, "top_k": 20},
        "Qwen3.8-27B-UD-IQ1_M.gguf": {"temp": 1.0, "top_p": 0.95, "top_k": 20},
        **{f"Inkling-2-Mini-UD-{q}.gguf": {"temp": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0} for q in ("Q2_K_XL", "Q3_K_XL", "Q4_K_XL")},
    }
    # where the kit knowingly differs from the file, and why
    KEEP = {"Ornith-1.5-35B-A3B-IQ3_XXS.gguf": {"temp": 0.6}}     # Kyle 11-27: Ornith's 0.6 until the lab's temperature test
    FLAG = {"temp": "--temp", "top_p": "--top-p", "top_k": "--top-k", "min_p": "--min-p", "penalty_repeat": "--repeat-penalty"}

    def test_the_kits_values_are_the_files_own(self):
        """Kyle 11-27: the values the weights or quant provider give; 0 for min-p only where none is given."""
        names = set(L.RECOMMENDED) | {d["files"][0][0] for d in L.DOWNLOADS if d.get("kind") != "dir"} | set(L.BEING_TESTED)
        self.assertEqual(names - set(self.GGUF), set(), "record the new file's general.sampling here")
        for name, want in self.GGUF.items():
            a = L.server_argv("llama-server", {"path": "/nonexistent/" + name, "name": name}, 8192, False, 2, None, False, 8080)
            got = {k: float(a[a.index(f) + 1]) for k, f in self.FLAG.items() if f in a}
            for k, v in want.items():
                self.assertEqual(got[k], self.KEEP.get(name, {}).get(k, v), (name, k))
            if "min_p" not in want: self.assertEqual(got["min_p"], 0.0, name)               # no maker value: 0
            self.assertEqual(float(a[a.index("--presence-penalty") + 1]), 1.0 if name.startswith("Ternary-Bonsai-2-9B") else 0.0, name)

    def test_other_files_use_their_gguf_or_the_engine_defaults_written_out(self):
        with tempfile.TemporaryDirectory() as t:
            b = write_gguf(os.path.join(t, "b.gguf"), {"token_embd.weight": MIB}, {"general.architecture": "x"})
            m = {"path": b, "name": "b.gguf"}
            self.assertIsNone(L.sampling_known(m))
            self.assertEqual(L.sampling_args(m), ["--temp", "0.8", "--top-p", "0.95", "--top-k", "40", "--min-p", "0.05", "--presence-penalty", "0"])
            with mock.patch.object(L, "gguf_meta", lambda p, want=(): {"temp": 1.0, "top_p": 0.949999988079071, "top_k": 20}):
                self.assertEqual(L.sampling_known(m), "file")
                self.assertEqual(L.sampling_args(m), ["--temp", "1", "--top-p", "0.95", "--top-k", "20", "--min-p", "0", "--presence-penalty", "0"])

    def test_the_exl3_engine_gets_all_of_them_too(self):
        m = {"path": "/m/turboderp__Qwen3.8-27B-exl3__SCP_1.75bpw/", "name": "x", "exl3": {"sig": "model-00001-of-00002.safetensors:8587658013"}}
        c = L.exl3_config(m, 20480, False, 2, "8,8", 8081)
        self.assertEqual(c["model"]["sampling"], {k: {"override": v, "force": False} for k, v in
                                                  {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0}.items()})
        with tempfile.TemporaryDirectory() as t:
            with open(os.path.join(t, "generation_config.json"), "w") as f: json.dump({"temperature": 0.7, "top_p": 0.8, "top_k": 20}, f)
            self.assertEqual(L.exl3_sampling({"path": t, "exl3": {"sig": "none"}}),
                             {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0})


class TestInkling(unittest.TestCase):
    """Inkling 2 Mini (Kyle 11-27): three sizes pinned at unsloth's revision whose root files are the mainline layout, each
    with its DSpark draft model; run only by the mainline llama.cpp engine (a newer system than Pop!_OS 22.04); explicit
    sampling (temperature 1.0, no truncation); drafting on by default; the experts of the layers outside its loop go to
    RAM first; the RAM budget picks the size."""
    REV = "8078d149286eec7193795413b9e0643da6d11fa1"
    DSP = ("dspark-Inkling-2-Mini-Q8_0.gguf", 503889952, "3da00cf7c31bbe5662b3c0d373ecf782d74d32ef43990acc158ce60c2add72e0")
    FILES = {"Inkling-2-Mini-UD-Q2_K_XL.gguf": (9138716608, "b42841608ea380ddde5a3f1125081357128a3c71b80d006246de4e31292fc6c1"),
             "Inkling-2-Mini-UD-Q3_K_XL.gguf": (13631779296, "e2d03e8c92ac21cff0e3309b95f40dfd27d1825184f0d2bc09db249797273639"),
             "Inkling-2-Mini-UD-Q4_K_XL.gguf": (17629760736, "e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3")}
    Q3 = "Inkling-2-Mini-UD-Q3_K_XL.gguf"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.t = self.tmp.name
        self.home = os.path.join(self.t, "llama-mainline")
        self.p = [mock.patch.object(L, "MAINLINE_HOME", self.home), mock.patch.object(L, "load_layouts", lambda: {})]
        for x in self.p: x.start()

    def tearDown(self):
        for x in self.p: x.stop()
        self.tmp.cleanup()

    def install_engine(self):
        os.makedirs(self.home, exist_ok=True)
        srv = os.path.join(self.home, "llama-server")
        with open(srv, "w") as f: f.write("#!/bin/sh\n")
        os.chmod(srv, 0o755)
        with open(os.path.join(self.home, "INSTALLED"), "w") as f: f.write("b12774\n")
        return srv

    def model(self, name=None, draft=True, draft_size=None):
        name = name or self.Q3
        t = {"token_embd.weight": MIB, "blk.0.attn_q.weight": MIB, **{f"blk.{i}.ffn_up_exps.weight": MIB for i in range(24)}}
        p = write_gguf(os.path.join(self.t, name), t, {"general.architecture": "inkling2_loop", "inkling2_loop.context_length": 1048576})
        if draft:
            with open(os.path.join(self.t, self.DSP[0]), "wb") as f: f.truncate(draft_size or self.DSP[1])
        return {"path": p, "name": name, "size": os.path.getsize(p), "dir": self.t, "repo": "test"}

    def test_the_downloads_are_pinned_with_their_draft_model(self):
        ds = [d for d in L.DOWNLOADS if d["repo"] == "unsloth/Inkling-2-Mini-GGUF"]
        self.assertEqual(sorted(d["files"][0][0] for d in ds), sorted(self.FILES))
        for d in ds:
            self.assertEqual((d["rev"], d["needs"], d["new"]), (self.REV, "mainline", "2026-11-27"))
            (name, size, sha), draft = d["files"]
            self.assertEqual((size, sha), self.FILES[name])
            self.assertEqual(draft, self.DSP)
            self.assertIn(name, L.RECOMMENDED)
            self.assertNotIn("Mainline_Support", name); self.assertNotIn("_Old", draft[0])

    def test_the_engine_is_mainline_and_must_be_installed(self):
        m = self.model()
        self.assertEqual(L.engine_of(m), "mainline")
        other = self.model("my-inkling-copy.gguf", draft=False)                   # by its GGUF architecture
        self.assertEqual(L.engine_of(other), "mainline")
        self.assertIsNone(L.engine_of({"name": "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf", "path": None}))
        self.assertIsNone(L.mainline_server()); self.assertIsNone(L.server_for(m, "/prism/llama-server"))
        srv = self.install_engine()
        self.assertEqual((L.mainline_server(), L.server_for(m, "/prism/llama-server")), (srv, srv))
        self.assertEqual(L.server_for({"name": "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf", "path": None}, "/prism/llama-server"), "/prism/llama-server")
        with open(os.path.join(self.home, "INSTALLED"), "w") as f: f.write("b12000\n")          # another build: not this one
        self.assertIsNone(L.mainline_server())
        with mock.patch.object(L, "DEFAULT_DIRS", [self.t]), mock.patch.object(L, "hf_cache", lambda: os.path.join(self.t, "none")):
            self.assertNotIn(self.DSP[0], [x["name"] for x in L.scan_models({})])   # the draft model is not a model

    def test_the_command_line(self):
        m = self.model()
        a = L.server_argv("llama-mainline", m, 88064, True, 3, None, False, 8080, kv="q8_0")
        j = " ".join(a)
        self.assertIn(f"--spec-type draft-dspark --spec-draft-n-max 3 --spec-draft-p-min 0 -ctkd q8_0 -ctvd q8_0 -md {os.path.join(self.t, self.DSP[0])} -ngld 999", j)
        self.assertIn("--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0 --presence-penalty 0", j)
        self.assertEqual(L.ram_layers(self.Q3, 15), [0, 1, 2, 3, 4, 5, 6, 7, 8, 18, 19, 20, 21, 22, 23])   # outside the loop first
        ot = a[a.index("-ot") + 1]
        self.assertEqual(ot, "blk\\.(" + "|".join(map(str, L.ram_layers(self.Q3, 19))) + ")\\.ffn_.*_exps.*=CPU")   # q8_0 + draft: 19
        self.assertNotIn("-md", L.server_argv("s", m, 88064, False, 3, None, False, 8080, kv="q8_0"))
        old = self.model(draft_size=402278560)                                     # the older drafter format: not used
        self.assertIsNone(L.separate_mtp_head(old))

    def test_drafting_is_on_by_default_and_the_budget_picks_the_size(self):
        m = self.model()
        asked = []
        with mock.patch.object(L, "load_tuned", lambda: {}), mock.patch.object(L, "meminfo", lambda: {"MemAvailable": 14000, "MemTotal": 15770}), \
             mock.patch.object(L, "yes", lambda q, default=True: asked.append((q, default)) or default), mock.patch("builtins.print"):
            c = L.choose({"ram_budget_mib": 12032}, m, ask_ctx=False)
        self.assertEqual(asked[0], ("Use the draft model?", True))
        self.assertTrue(c["mtp"])
        budget = L.suggested_budget_mib(15770)
        names = {n: None for n in self.FILES}
        self.assertEqual([L.quant_advice(n, budget, names)[:11] for n in sorted(self.FILES)], ["faster, low", "", "needs about"])
        with mock.patch.object(L, "missing_files", lambda d, st=None: d["files"]), mock.patch.object(L, "save_state", lambda x: None), \
             mock.patch.object(L, "disk_free", lambda *a: 10**12), mock.patch("builtins.print"):
            got = []
            with mock.patch.object(L, "get_download", lambda d, st=None, ask_first=True: got.append(d["files"][0][0])):
                L.offer_new_downloads({"ram_budget_mib": budget, "offered_downloads": [x.get("subdir") or x["files"][0][0] for x in L.DOWNLOADS if x["repo"] != "unsloth/Inkling-2-Mini-GGUF"]})
                self.assertEqual(got, [])                                           # no engine: not offered
                self.install_engine()
                L.offer_new_downloads({"ram_budget_mib": budget, "offered_downloads": [x.get("subdir") or x["files"][0][0] for x in L.DOWNLOADS if x["repo"] != "unsloth/Inkling-2-Mini-GGUF"]})
                self.assertEqual(got, [self.Q3])                                    # the recommended size only

    def test_llm_tune_uses_the_mainline_server_or_skips(self):
        m = self.model()
        with mock.patch.object(L, "gguf_meta", lambda p, *a, **k: {"arch": "inkling2_loop", "context_length": 1048576}):
            got = T.settings_for(m, 12032)
        self.assertEqual([(s["mtp"], s["kv"]) for s, k in got], [(False, "q8_0"), (True, "q8_0")])
        used = []
        def fake_tune(server, mm, ss, k, *a): used.append(server); return {"max_ctx": 1, "suggested": 1}
        with mock.patch.object(T, "tune_one", fake_tune), mock.patch("builtins.print"):
            T.run_todo("/prism/llama-server", [(m, *got[0])], "0", "gpu", "fit", False)
            self.assertEqual(used, [])                                               # not installed: skipped
            srv = self.install_engine()
            T.run_todo("/prism/llama-server", [(m, *got[0])], "0", "gpu", "fit", False)
        self.assertEqual(used, [srv])

    def test_the_engine_pin_and_its_system_check(self):
        sh = open(os.path.join(KIT, "install-mainline.sh")).read()
        self.assertIn("TAG=b12774", sh)
        self.assertIn("llama-$TAG-bin-ubuntu-cuda-12.8-x64.tar.gz 0b21de91989e04e7cca05a320b1c075046ce427b59256ba51038df61e52bd5fe", sh)
        self.assertIn("cudart-llama-$TAG-bin-ubuntu-cuda-12.8-x64.tar.gz b8fd3ce0bf1a3f437bcd2b2df81e635828d58f3c9f0606faddbe813d56589590", sh)
        self.assertIn("REL=https://github.com/ggml-org/llama.cpp/releases/download/$TAG", sh)
        self.assertIn('bash "$KIT/install-mainline.sh" --from-setup', open(os.path.join(KIT, "setup.sh")).read())
        self.assertEqual(L.MAINLINE_TAG, "b12774")
        bin_ = os.path.join(self.t, "bin"); os.makedirs(bin_)
        def run(glibc, driver, cxx):
            for name, body in (("getconf", f'echo "glibc {glibc}"'), ("nvidia-smi", f'echo "{driver}"')):
                with open(os.path.join(bin_, name), "w") as f: f.write(f"#!/bin/sh\n{body}\n")
                os.chmod(os.path.join(bin_, name), 0o755)
            lib = os.path.join(self.t, "libstdc++.so.6")
            with open(lib, "wb") as f: f.write(b"\0GLIBCXX_3.4.30\0" + (b"GLIBCXX_3.4.32\0" if cxx else b""))
            env = dict(os.environ, PATH=bin_ + ":" + os.environ["PATH"], LIBSTDCXX=lib, LLAMA_MAINLINE_HOME=self.home)
            r = subprocess.run(["bash", os.path.join(KIT, "install-mainline.sh"), "--check"], capture_output=True, text=True, env=env, timeout=30)
            return r.returncode, r.stdout
        rc, out = run("2.35", "575.64.03", False)                                  # Pop!_OS 22.04
        self.assertEqual(rc, 3); self.assertIn("glibc 2.35", out); self.assertIn("GLIBCXX_3.4.32", out)
        self.assertEqual(run("2.39", "575.64.03", True)[0], 0)                       # Pop!_OS 24.04
        rc, out = run("2.39", "550.120", True)
        self.assertEqual(rc, 3); self.assertIn("570", out)
        rc, out = run("2.39", "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.", True)
        self.assertEqual(rc, 3); self.assertIn("not found", out)
        # from setup.sh on a 22.04 system: one plain line, nothing downloaded, setup goes on
        env = dict(os.environ, PATH=bin_ + ":" + os.environ["PATH"], LIBSTDCXX=os.path.join(self.t, "libstdc++.so.6"), LLAMA_MAINLINE_HOME=self.home)
        run("2.35", "575.64.03", False)
        r = subprocess.run(["bash", os.path.join(KIT, "install-mainline.sh"), "--from-setup"], capture_output=True, text=True, env=env, timeout=30, stdin=subprocess.DEVNULL)
        self.assertEqual(r.returncode, 0); self.assertIn("cannot run on this system yet", r.stdout)
        self.assertFalse(os.path.exists(self.home + ".download"))

    def test_lldash_gets_no_profile_for_it(self):
        P = load("make_profiles2", "make-profiles.py")
        self.assertEqual(P.profiles_for(self.model()), {})


class TestOutputCap(unittest.TestCase):
    def test_no_per_response_output_cap(self):
        """opencode caps a response at 32,000 tokens unless OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX lifts it (the lab's
        no-output-cap rule): the launcher lifts it, and the model entry's output limit is the whole context."""
        env = L.opencode_env('{"x": 1}')
        self.assertEqual(env["OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX"], "1048576")
        self.assertEqual(env["OPENCODE_CONFIG_CONTENT"], '{"x": 1}')
        with tempfile.TemporaryDirectory() as t, mock.patch.object(L, "OC_CONFIG", os.path.join(t, "opencode.json")):
            prov = L.update_opencode_config("m", "m", 88064, 8080)
        self.assertEqual(prov["models"]["m"]["limit"], {"context": 88064, "input": 88064, "output": 88064})
        src = open(os.path.join(KIT, "llm-launch.py")).read()
        self.assertEqual(src.count("subprocess.call([opencode_bin()"), src.count("env=env)"))   # every opencode start gets that env


NODE = shutil.which("node")
# Loads plugins as opencode does (each export called with (input, options); input.client a stand-in for opencode's client
# that keeps each session's permission rules) and replays opencode's hook calls.
PLUGIN_RUNNER = r"""
import fs from "node:fs"; import path from "node:path"; import { pathToFileURL } from "node:url";
const spec = JSON.parse(fs.readFileSync(process.argv[1], "utf8"));
const perms = spec.perms || {}, calls = [];
const client = {
  session: {
    get: async ({ path: p }) => ({ data: { id: p.id, permission: perms[p.id] || [] } }),
    update: async ({ path: p, body }) => { for (const r of body.permission || []) calls.push([p.id, r.permission, r.action]); perms[p.id] = [...(perms[p.id] || []), ...(body.permission || [])]; return { data: {} }; },
  },
  tui: { showToast: async ({ body }) => { toasts.push(body); return { data: true }; } },
};
const toasts = [];
const hooks = [];
for (const [file, opts] of spec.plugins) {
  const dst = path.join(spec.tmp, hooks.length + "-" + path.basename(file).replace(/\.js$/, ".mjs"));   // .mjs: an ES module on any node
  fs.copyFileSync(file, dst);
  for (const f of Object.values(await import(pathToFileURL(dst).href))) hooks.push(await f({ directory: spec.tmp, client }, opts));
}
const each = async (name, input, output) => { for (const h of hooks) if (h[name]) await h[name](input, output); return output; };
const out = [];
for (const [op, ...a] of spec.ops) {
  if (op === "keys") out.push(hooks.map((h) => Object.keys(h).sort()));
  else if (op === "config") { for (const h of hooks) if (h.config) await h.config(a[0]); out.push(a[0]); }
  else if (op === "event") { await each("event", { event: a[0] }, undefined); out.push(null); }
  else if (op === "idle") { await each("event", { event: { type: "session.status", properties: { sessionID: a[0], status: { type: "idle" } } } }, undefined); out.push(null); }
  else if (op === "system") out.push((await each("experimental.chat.system.transform", { sessionID: a[0], model: {} }, { system: a[1] })).system);
  else if (op === "chat") { await each("chat.message", { sessionID: a[0] }, { message: {}, parts: a[1] }); out.push(null); }
  else if (op === "command") { const parts = a[2], o = { parts }; await each("command.execute.before", { command: a[0], sessionID: a[1], arguments: "" }, o); out.push({ same: o.parts === parts, parts }); }
  else if (op === "before") { try { await each("tool.execute.before", { tool: a[1], sessionID: a[0], callID: "c" }, { args: a[2] || {} }); out.push(null); } catch (e) { out.push(String(e.message)); } }
  else if (op === "after") { await each("tool.execute.after", { tool: a[1], sessionID: a[0], callID: "c", args: {} }, { title: "", output: "", metadata: {} }); out.push(null); }
  else if (op === "key") { const m = globalThis[Symbol.for("opencode.interaction-mode")]; out.push(m ? (m.get(a[0]) ?? null) : null); }
  else if (op === "calls") out.push(calls.slice());
  else if (op === "toasts") out.push(toasts.slice());
  else if (op === "read") { try { out.push(JSON.parse(fs.readFileSync(path.join(spec.tmp, a[0]), "utf8"))); } catch { out.push(null); } }
}
console.log(JSON.stringify(out));
"""
# opencode 1.18.34's system message for the main agent (its own prompt, the environment lines, the project's AGENTS.md,
# the skills), the title writer's and the summarizer's (their own prompt only)
ENV_LINES = ("You are powered by the model named m. The exact model ID is llama-local/m\n"
             "Here is some useful information about the environment you are running in:\n<env>\n  Working directory: /p\n</env>\n")
AGENTS = "Instructions from: /p/AGENTS.md\n# Questions\n- The project's own section, never touched.\n"
MAIN = ("You are opencode, an interactive CLI tool that helps users with software engineering tasks.\n\nBe concise.\n" + ENV_LINES + AGENTS +
        "Skills provide specialized instructions and workflows for specific tasks.")
TITLE = "You are a title generator. You output ONLY a thread title. Nothing else."
SUMMARY = "You are a helpful AI assistant tasked with summarizing conversations."
REFUSED = "Questions wait until the end: make the most sensible assumption, note it, and keep going; list it in your final message."
TYPED = [{"type": "text", "text": "Fix the two bugs"}]


@unittest.skipUnless(NODE, "node is not installed")
class TestModePlugin(unittest.TestCase):
    """plugins/interaction-mode.js: autonomous sends the tested v1.2 text exactly; plan-first and interactive (untested)
    replace only its Questions section; plan-first's window ends at the first sign of work; the question tool follows the
    mode; /interactive, /plan-first and /autonomous switch the session."""
    IM = os.path.join(KIT, "plugins", "interaction-mode.js")
    SP = os.path.join(KIT, "plugins", "system-prompt.js")

    def run_ops(self, plugins, ops, perms=None):
        with tempfile.TemporaryDirectory() as t:
            plugins = [[f, dict(o, dir=t)] for f, o in plugins]          # their event logs go here, not under ~
            spec = os.path.join(t, "spec.json")
            with open(spec, "w") as f: json.dump({"tmp": t, "plugins": plugins, "ops": ops, "perms": perms or {}}, f)
            r = subprocess.run([NODE, "--no-warnings", "--input-type=module", "-e", PLUGIN_RUNNER, spec], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads(r.stdout)

    def im(self, default): return [self.IM, {"default": default}]
    def sp(self): return [self.SP, {"file": os.path.join(KIT, "prompts", "v1-2.md"), "continueText": "Continue with the task."}]

    @classmethod
    def setUpClass(cls):
        with open(os.path.join(KIT, "prompts", "v1-2.md")) as f: cls.V12 = f.read()
        cls.TESTED = cls.V12 + "\n" + ENV_LINES + AGENTS + "Skills provide specialized instructions and workflows for specific tasks."
        cls.AUTO = cls.V12[cls.V12.index("# Questions\n"):cls.V12.index("\n\n# Plan and track")]

    def section(self, text):
        """The Questions section of the prompt part (before the environment lines)."""
        head = text[:text.index("You are powered by")]
        return head[head.index("# Questions\n"):head.index("\n\n# Plan and track")]

    def test_autonomous_sends_the_tested_v12_text(self):
        ops = [["config", {}], ["chat", "s1", TYPED], ["system", "s1", [MAIN]], ["system", "s1", [TITLE]], ["system", "s1", [SUMMARY]],
               ["before", "s1", "write"], ["idle", "s1"], ["chat", "s1", TYPED], ["system", "s1", [MAIN]], ["key", "s1"]]
        out = self.run_ops([self.sp(), self.im("autonomous")], ops)
        self.assertEqual(out[2], [self.TESTED])                                  # v1.2 exactly, as the tested sessions get it
        self.assertEqual(out[3:5], [[TITLE], [SUMMARY]])
        self.assertEqual(out[8], [self.TESTED])
        self.assertEqual(out[9], "autonomous")
        self.assertEqual(self.run_ops([self.sp()], [["system", "s1", [MAIN]]]), [[self.TESTED]])    # the prompt plugin alone: the same
        self.assertEqual(self.run_ops([self.sp(), self.im("bogus")], [["system", "s1", [MAIN]]]), [[self.TESTED]])   # unknown default: autonomous
        keys = self.run_ops([self.im("autonomous")], [["keys"]])[0][0]            # nothing that changes messages, tools or parameters
        self.assertEqual(keys, sorted(["config", "event", "chat.message", "command.execute.before", "tool.execute.before",
                                       "tool.execute.after", "experimental.chat.system.transform"]))

    def test_the_other_modes_replace_only_the_questions_section(self):
        for mode, first in (("interactive", "- The user is at the keyboard and can answer questions."),
                            ("plan-first", "- The user is here now but will be away while you work.")):
            got = self.run_ops([self.sp(), self.im(mode)], [["system", "s1", [MAIN]], ["system", "s1", [TITLE]]])
            text = got[0][0]
            sec = self.section(text)
            self.assertTrue(sec.startswith("# Questions\n" + first), (mode, sec))
            self.assertNotIn("Work without asking the user anything", text, mode)
            start = self.TESTED.index(self.AUTO)
            self.assertEqual(text[:start] + self.AUTO + text[start + len(sec):], self.TESTED, mode)    # only the section differs
            self.assertIn("List the assumptions you made, and any questions that blocked you", text)   # the final-message line stays
            self.assertIn(AGENTS, text)                                                                 # AGENTS.md's own section untouched
            self.assertEqual(got[1], [TITLE])
            self.assertIsNone(C.BANNED.search(sec))
        # opencode's own prompt (no Questions section of its own): the section goes at the end
        text = self.run_ops([self.im("interactive")], [["system", "s1", [MAIN]]])[0][0]
        self.assertTrue(text.startswith(MAIN + "\n\n# Questions\n- The user is at the keyboard"), text[-300:])

    def test_plan_first_window_ends_at_the_first_sign_of_work(self):
        def window(*ops):
            out = self.run_ops([self.sp(), self.im("plan-first")], [["chat", "s1", TYPED], ["key", "s1"], *ops, ["key", "s1"], ["system", "s1", [MAIN]]])
            self.assertEqual(out[1], "plan-first")
            return out[-2], out[-1][0]
        bash = lambda c: ["before", "s1", "bash", {"command": c}]
        for ends in ([["before", "s1", t]] for t in ("edit", "write", "patch", "apply_patch", "file_tasks", "add_task")):
            self.assertEqual(window(*ends), ("autonomous", self.TESTED), ends)    # then the tested text again
        for c in ("echo x > a.txt", "cat > a.py <<'EOF'\nx = 1\nEOF", "sed -i 's/a/b/' f", "rm -f a", "mkdir -p d", "git commit -m x",
                  "git checkout -- f", "cat a | tee b", "npm install", "pip install x", "printf hi >> log"):
            self.assertEqual(window(bash(c))[0], "autonomous", c)
        for c in ("ls -la", "cat a.txt", "grep -n x f 2>&1", "git status", "git diff", "npm test", "ls > /dev/null", 'python3 -c "print(1 > 2)"',
                  "echo 'a > b'", "pytest -q"):
            self.assertEqual(window(bash(c))[0], "plan-first", c)
        for t in ("read", "grep", "glob", "todowrite", "task"):
            self.assertEqual(window(["before", "s1", t])[0], "plan-first", t)
        self.assertEqual(window(["before", "s1", "question"], ["after", "s1", "question"])[0], "autonomous")   # a question-tool answer
        self.assertEqual(window(["idle", "s1"], ["chat", "s1", [{"type": "text", "text": "Use option A"}]]), ("autonomous", self.TESTED))
        self.assertEqual(window(["chat", "s1", [{"type": "text", "text": "Also this"}]])[0], "plan-first")   # before any reply: still planning
        self.assertEqual(window(["idle", "s1"], ["chat", "s1", [{"type": "text", "text": "Continue with the task.", "synthetic": True}]])[0], "plan-first")
        planning = self.run_ops([self.sp(), self.im("plan-first")], [["system", "s1", [MAIN]]])[0][0]
        self.assertIn("ask all your questions in one round", self.section(planning))

    def test_the_question_tool_follows_the_mode(self):
        q = lambda sid: ["before", sid, "question"]
        out = self.run_ops([self.im("autonomous")], [q("s1")])
        self.assertEqual(out, [REFUSED])
        self.assertEqual(self.run_ops([self.im("interactive")], [["chat", "s1", TYPED], q("s1"), ["before", "s1", "write"], q("s1")]), [None, None, None, None])
        out = self.run_ops([self.im("plan-first")], [["chat", "s1", TYPED], q("s1"), ["before", "s1", "edit"], q("s1"), ["calls"]])
        self.assertEqual(out, [None, None, None, REFUSED, []])                    # after the window: refused, the tool list left alone
        # taken out of the tool list for an autonomous session (a session rule), once; put back only if this plugin took it out
        out = self.run_ops([self.im("autonomous")], [["config", {}], ["chat", "s1", TYPED], ["chat", "s1", TYPED], ["calls"],
                                                    ["command", "interactive", "s1", [{"type": "text", "text": "t"}]], ["calls"],
                                                    ["command", "autonomous", "s1", [{"type": "text", "text": "t"}]], ["calls"]])
        self.assertEqual(out[3], [["s1", "question", "deny"]])
        self.assertEqual(out[5], [["s1", "question", "deny"], ["s1", "question", "allow"]])
        self.assertEqual(out[7], [["s1", "question", "deny"], ["s1", "question", "allow"], ["s1", "question", "deny"]])
        run_session = {"r1": [{"permission": "question", "pattern": "*", "action": "deny"}]}     # as `opencode run` makes it
        out = self.run_ops([self.im("autonomous")], [["config", {}], ["chat", "r1", TYPED], ["command", "interactive", "r1", [{"type": "text", "text": "t"}]], ["calls"]], run_session)
        self.assertEqual(out[-1], [])                                             # already out; its own rule is never undone
        self.assertEqual(self.run_ops([self.im("interactive")], [["chat", "s1", TYPED], ["calls"]])[-1], [])
        self.assertEqual(self.run_ops([self.im("autonomous")], [["event", {"type": "session.created", "properties": {"info": {"id": "k", "parentID": "s1"}}}],
                                                               ["chat", "k", TYPED], q("k"), ["calls"]])[2:], [None, []])   # sub-agent sessions left alone

    def test_the_three_commands(self):
        cfg = self.run_ops([self.im("autonomous")], [["config", {"command": {"mine": {"template": "m"}}}]])[0]["command"]
        self.assertEqual(sorted(cfg), ["autonomous", "interactive", "mine", "plan-first"])
        part = lambda: [{"type": "text", "text": "template text"}]
        ops = [["config", {}], ["chat", "s1", TYPED]]
        for name in ("interactive", "plan-first", "autonomous", "plan-first"):
            ops += [["command", name, "s1", part()], ["key", "s1"], ["system", "s1", [MAIN]]]
        ops += [["before", "s1", "write"], ["key", "s1"], ["command", "init", "s1", part()], ["key", "s2"]]
        out = self.run_ops([self.sp(), self.im("autonomous")], ops)
        for i, (name, mode) in enumerate((("interactive", "interactive"), ("plan-first", "plan-first"), ("autonomous", "autonomous"), ("plan-first", "plan-first"))):
            cmd, key, system = out[2 + 3 * i: 5 + 3 * i]
            self.assertTrue(cmd["same"], name)                                    # opencode keeps using its own array
            self.assertEqual(len(cmd["parts"]), 1)
            self.assertEqual((cmd["parts"][0]["type"], cmd["parts"][0]["synthetic"]), ("text", True))   # a task driver skips it
            self.assertNotIn("\n", cmd["parts"][0]["text"])
            self.assertEqual(key, mode)
            self.assertEqual(system[0] == self.TESTED, mode == "autonomous", name)
        self.assertEqual(out[-4:], [None, "autonomous", {"same": True, "parts": part()}, None])   # the reopened window closes; other commands untouched; another session unknown until seen
        # a person's own command of the same name is theirs: left alone
        out = self.run_ops([self.im("autonomous")], [["config", {"command": {"interactive": {"template": "mine"}}}],
                                                    ["command", "interactive", "s1", part()], ["key", "s1"]])
        self.assertEqual((out[0]["command"]["interactive"], out[1]["parts"], out[2]), ({"template": "mine"}, part(), None))


def kit_json():
    with open(os.path.join(KIT, "kit.json")) as f: return json.load(f)


def driver_entry(mode):
    """kit.json's task-driver entry for this interaction mode in the default setup."""
    d = next(s for s in kit_json()["setups"] if s.get("default"))
    return next(p for p in d["plugins"] if "task-driver" in p["file"] and mode in p.get("modes", ["autonomous", "plan-first", "interactive"]))


@unittest.skipUnless(NODE, "node is not installed")
class TestModeAndDriver(unittest.TestCase):
    """The default setup's task driver per interaction mode (kit.json's order: the driver, then the mode plugin).
    Autonomous runs 0.4.1, the tested build. 0.4.1 takes a typed answer for a new request and closes the request it
    answers, so plan-first and interactive run 0.4.2 with only its typed-answer handling on: there a typed answer joins the
    request, and in autonomous mode that build does exactly what 0.4.1 does."""
    REQUEST = [{"type": "text", "text": "Fix the two checkout bugs: totals and the coupon field"}]
    ANSWER = [{"type": "text", "text": "Use the store currency for totals"}]

    def session(self, entry, mode, extra=()):
        drv = [os.path.join(KIT, entry["file"]), dict(entry.get("options") or {})]
        im = [os.path.join(KIT, "plugins", "interaction-mode.js"), {"default": mode}]
        ops = [["chat", "s1", self.REQUEST], ["idle", "s1"], ["chat", "s1", self.ANSWER], *extra, ["read", "s1.json"], ["key", "s1"]]
        out = TestModePlugin.run_ops(self, [drv, im], ops)
        return out[-2], out[-1]

    def test_autonomous_runs_041_and_the_other_modes_042_with_typed_answers(self):
        self.assertEqual(driver_entry("autonomous")["file"], "plugins/opencode-task-driver-0.4.1.js")
        for m in ("plan-first", "interactive"):
            e = driver_entry(m)
            self.assertEqual(e["file"], "plugins/opencode-task-driver-0.4.2.js")
            self.assertEqual(e["options"], {"mode": "focus", "doneNotes": False, "notesAnyTask": False, "startGate": False,
                                            "leanTools": False, "typedFirstMessage": False})   # interactiveAnswers: its default, on

    def test_041_takes_her_answer_for_a_new_request(self):
        """Why 0.4.1 is not used when the user is there to answer: the answer closes the request as done."""
        st, key = self.session(driver_entry("autonomous"), "interactive")
        self.assertEqual(key, "interactive")
        self.assertEqual([t["status"] for t in st["tasks"]], ["done", "open"])
        self.assertEqual(st["tasks"][1]["details"], "Use the store currency for totals")

    def test_in_plan_first_and_interactive_her_answer_joins_the_request(self):
        for mode in ("interactive", "plan-first"):
            st, key = self.session(driver_entry(mode), mode)
            self.assertEqual(key, {"interactive": "interactive", "plan-first": "autonomous"}[mode])   # plan first: the answer ends the planning
            self.assertEqual(len(st["tasks"]), 1, mode)
            self.assertEqual(st["tasks"][0]["status"], "open")
            self.assertIn("Use the store currency for totals", st["tasks"][0]["details"])
            self.assertIn("Fix the two checkout bugs", st["tasks"][0]["details"])
            self.assertIsNone(st.get("pending"), mode)                       # no prompt of its own while the user can answer

    def test_in_autonomous_the_042_entry_does_what_041_does(self):
        def strip(st):
            st = {k: v for k, v in st.items() if k not in ("features", "plan_phase")}
            if st.get("pending"): st["pending"] = {k: v for k, v in st["pending"].items() if k != "at"}
            return st
        a, _ = self.session(driver_entry("autonomous"), "autonomous")
        b, _ = self.session(driver_entry("interactive"), "autonomous")
        self.assertEqual(strip(a), strip(b))
        sys_a = TestModePlugin.run_ops(self, [[os.path.join(KIT, driver_entry("autonomous")["file"]), {"mode": "focus"}]],
                                       [["chat", "s1", self.REQUEST], ["system", "s1", [MAIN]]])
        sys_b = TestModePlugin.run_ops(self, [[os.path.join(KIT, driver_entry("interactive")["file"]), dict(driver_entry("interactive")["options"])]],
                                       [["chat", "s1", self.REQUEST], ["system", "s1", [MAIN]]])
        self.assertEqual(sys_a, sys_b)                                          # the same planning text, not 0.4.2's one line


class TestDefaultSetup(unittest.TestCase):
    """v1.2 + the task driver is the default setup (0.4.1, the tested build, in autonomous mode); v1.2 + the compaction
    plugin is the lighter one, offered at each start. An answer saved while the other setup was the default no longer
    counts."""
    D41_SHA = "bad0a8e04e939152c00b515c76fa62ef832fc2dd19ed4c7495520ffe44998675"
    D42_SHA = "34faa56d695c973c9e7d55b53d6b20d42718efa24724a6d41a4edb038efe40d0"

    def test_the_driver_setup_is_the_default_with_041(self):
        k = kit_json()
        d = next(s for s in k["setups"] if s.get("default"))
        self.assertEqual((d["id"], d["name"], k["setup"]), ("task-driver", "task driver 0.4.1 + v1.2 prompt", d["name"]))
        files = [p["file"] for p in d["plugins"]]
        self.assertEqual(files, ["plugins/system-prompt.js", "plugins/opencode-task-driver-0.4.1.js", "plugins/opencode-task-driver-0.4.2.js",
                                 "plugins/interaction-mode.js"])
        sp, d41, d42 = d["plugins"][0], d["plugins"][1], d["plugins"][2]
        self.assertNotIn("continueText", sp["options"])                              # the driver handles the turn after a summary
        self.assertEqual((d41["sha256"], d41["options"], d41["modes"]), (self.D41_SHA, {"mode": "focus"}, ["autonomous"]))
        self.assertEqual((d42["sha256"], d42["modes"]), (self.D42_SHA, ["plan-first", "interactive"]))
        import hashlib
        for e in (d41, d42):
            with open(os.path.join(KIT, e["file"]), "rb") as f: self.assertEqual(hashlib.sha256(f.read()).hexdigest(), e["sha256"])
        light = next(s for s in k["setups"] if not s.get("default"))
        self.assertIn("much more reliable on complex tasks, but can take much longer", light["ask"])
        self.assertIn("plugins/compaction-anchor.js", [p["file"] for p in light["plugins"]])

    def test_each_session_gets_the_driver_of_its_mode(self):
        for mode, want in (("autonomous", "0.4.1"), (None, "0.4.1"), ("plan-first", "0.4.2"), ("interactive", "0.4.2")):
            cfg = json.loads(L.session_config({"models": {}}, "task-driver", mode))
            drivers = [(f, o) for f, o in cfg["plugin"] if "task-driver" in f]
            self.assertEqual(len(drivers), 1, mode)
            self.assertTrue(drivers[0][0].endswith(f"/plugins/opencode-task-driver-{want}.js"), (mode, drivers))
            self.assertEqual([f.rsplit("/", 1)[-1] for f, o in cfg["plugin"]],
                             ["system-prompt.js", f"opencode-task-driver-{want}.js", "interaction-mode.js"])
        cfg = json.loads(L.session_config({"models": {}}, "standard", "interactive"))
        self.assertFalse(any("task-driver" in f for f, o in cfg["plugin"]))

    def test_the_printed_setup_line_names_the_driver_used(self):
        self.assertEqual(L.setup_label("task-driver", "autonomous"), "task driver 0.4.1 + v1.2 prompt, autonomous")
        self.assertEqual(L.setup_label("task-driver", "interactive"),
                         "task driver 0.4.1 + v1.2 prompt, interactive (untested), with task driver 0.4.2's handling of typed answers")
        self.assertEqual(L.setup_label("standard", "plan-first"), "v1.2 prompt + checklist + reinsert, plan first (untested)")

    def test_an_answer_from_before_the_switch_no_longer_counts(self):
        class TTY:
            def isatty(self): return True
        asked, answers, saved = [], [], []
        def fake_yes(q, default=True):
            asked.append(default); v = answers.pop(0); return default if v is None else v
        st = {"setup": "standard"}                                 # saved under the old default (the driver was off)
        with mock.patch.object(L.sys, "stdin", TTY()), mock.patch.object(L, "yes", fake_yes), \
             mock.patch.object(L, "save_state", lambda x: saved.append(dict(x))), mock.patch("builtins.print"):
            answers[:] = [None]; self.assertEqual(L.choose_setup(st), "task-driver")      # Enter: the new default
            answers[:] = [True]; self.assertEqual(L.choose_setup(st), "standard")         # she picks the lighter one
            answers[:] = [None]; self.assertEqual(L.choose_setup(st), "standard")         # remembered now
        self.assertEqual(asked, [False, False, True])
        self.assertEqual(saved[-1], {"setup": "standard", "setup_default": "task-driver"})
        self.assertEqual(L.choose_setup({"setup": "standard"}), "task-driver")               # no terminal: the same rule
        self.assertEqual(L.choose_setup({"setup": "standard", "setup_default": "task-driver"}), "standard")


@unittest.skipUnless(NODE, "node is not installed")
class TestSwitchWarning(unittest.TestCase):
    """A session started autonomous has the 0.4.1 driver, which takes a typed answer for a new request: /interactive and
    /plan-first there say so in their notice (never to the model); a session started in either mode does not."""
    IM = os.path.join(KIT, "plugins", "interaction-mode.js")

    def toasts(self, opts, cmd):
        out = TestModePlugin.run_ops(self, [[self.IM, opts]], [["config", {}], ["chat", "s1", TYPED],
                                                               ["command", cmd, "s1", [{"type": "text", "text": "t"}]], ["toasts"]])
        return out[2], out[-1]

    def test_the_notice_warns_only_where_the_driver_cannot_take_answers(self):
        for cmd in ("interactive", "plan-first"):
            cmdout, t = self.toasts({"default": "autonomous", "answersAsRequests": True}, cmd)
            self.assertEqual(len(t), 1)
            self.assertIn("takes a typed answer as a new request", t[0]["message"])
            self.assertIn("llm-launch", t[0]["message"])
            self.assertEqual(t[0]["variant"], "warning")
            self.assertNotIn("new request", cmdout["parts"][0]["text"])                # the model's note is unchanged
            _, t = self.toasts({"default": "autonomous"}, cmd)
            self.assertNotIn("new request", t[0]["message"])
        _, t = self.toasts({"default": "autonomous", "answersAsRequests": True}, "autonomous")
        self.assertNotIn("new request", t[0]["message"])

    def test_the_launcher_passes_it_only_to_041_sessions(self):
        opts = lambda sid, mode: next(o for f, o in json.loads(L.session_config({"models": {}}, sid, mode))["plugin"] if f.endswith("interaction-mode.js"))
        self.assertEqual(opts("task-driver", "autonomous"), {"default": "autonomous", "answersAsRequests": True})
        self.assertEqual(opts("task-driver", "interactive"), {"default": "interactive"})
        self.assertEqual(opts("task-driver", "plan-first"), {"default": "plan-first"})
        self.assertEqual(opts("standard", "autonomous"), {"default": "autonomous"})


class TestLauncherMode(unittest.TestCase):
    """The launcher asks how the agent should work at each start (remembered), and starts the mode plugin in that mode in
    every setup; a fresh install starts autonomous, the tested mode."""
    PROV = {"npm": "@ai-sdk/openai-compatible", "models": {}}

    def plugin_opts(self, sid, mode):
        cfg = json.loads(L.session_config(self.PROV, sid, mode))
        return [{k: v for k, v in o.items() if k != "answersAsRequests"} for f, o in cfg["plugin"] if f.endswith("/plugins/interaction-mode.js")]

    def test_every_setup_gets_the_plugin_with_the_chosen_mode(self):
        for sid in ("standard", "task-driver"):
            for mode in ("autonomous", "plan-first", "interactive"):
                self.assertEqual(self.plugin_opts(sid, mode), [{"default": mode}], (sid, mode))
            self.assertEqual(self.plugin_opts(sid, None), [{"default": "autonomous"}])    # no answer: kit.json's default
        self.assertEqual(L.kit_mode_default(), "autonomous")

    def test_the_question_and_its_remembered_answer(self):
        class TTY:
            def isatty(self): return True
        asked, answers, saved, printed = [], [], [], []
        def fake_ask(q, default=None):
            asked.append((q, default)); v = answers.pop(0); return v if v else default
        st = {}
        with mock.patch.object(L.sys, "stdin", TTY()), mock.patch.object(L, "ask", fake_ask), mock.patch.object(L, "save_state", lambda s: saved.append(dict(s))), \
             mock.patch("builtins.print", lambda *a, **k: printed.append(" ".join(map(str, a)))):
            for given, want in (([""], "autonomous"), (["p"], "plan-first"), ([""], "plan-first"), (["i"], "interactive"),
                                (["plan first"], "plan-first"), (["maybe", "A"], "autonomous")):
                answers[:] = given; self.assertEqual(L.choose_mode(st), want, given)
        text = "\n".join(printed)
        for line in ("How should the agent work?", "(a) as autonomously as possible: good for long or overnight sessions",
                     "lists its assumptions and any blocking questions at the end", "(p) plan first: it asks its questions up front, then works on its own (untested)",
                     "(i) interactive: it asks its questions up front and as they come up (untested)"):
            self.assertIn(line, text)
        self.assertEqual([d for _, d in asked], ["a", "a", "p", "p", "i", "p", "p"])        # the last answer is the next default
        self.assertEqual(saved[-1]["mode"], "autonomous")
        with mock.patch.object(L, "ask", lambda *a, **k: self.fail("asked without a terminal")):
            self.assertEqual(L.choose_mode({"mode": "plan-first"}), "plan-first")        # no terminal: the remembered mode
            self.assertEqual(L.choose_mode({"mode": "bogus"}), "autonomous")
        self.assertIsNone(L.choose_mode({}, {"setups": [{"id": "s", "default": True, "plugins": [{"file": "plugins/system-prompt.js"}]}]}))

    def test_the_mode_reaches_opencode_and_the_printed_setup_line(self):
        with open(os.path.join(KIT, "llm-launch.py")) as f: src = f.read()
        self.assertEqual(src.count("session_config(prov, sid, mode)"), 2)               # the launch and --attach
        self.assertEqual(src.count("mode = choose_mode(st)"), 2)
        self.assertEqual([L.mode_label(m) for m in ("autonomous", "plan-first", "interactive", None)],
                         [", autonomous", ", plan first (untested)", ", interactive (untested)", ""])


if __name__ == "__main__":
    unittest.main()
