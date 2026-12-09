"""The dashboard's saved configs (Kyle 12-03), the tuning step for them, and the kit as the dashboard's update channel.
No GPU, no network, no model server: the same stand-ins as test_kit.py.  python3 -m unittest discover -s tests"""
import contextlib, hashlib, io, json, os, sys, tempfile, threading, time, unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_kit import KIT, L, T, MIB, NEED_RELEASE, write_gguf   # noqa: E402  (one launcher module, patched in one place)

C = T.cfg_mod()
Q3, IQ4, UNC = "Inkling-2-Mini-UD-Q3_K_XL.gguf", "Inkling-2-Mini-UD-IQ4_XS.gguf", "Inkling-2-Mini-Uncensored-AD-IQ3_S.gguf"
QW4, QW3 = "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
DSPARK = ("dspark-Inkling-2-Mini-Q8_0.gguf", 402278560)


def load_check_kit():
    import importlib.util
    spec = importlib.util.spec_from_file_location("check_kit", os.path.join(KIT, "check-kit.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


class Scratch(unittest.TestCase):
    """A scratch state folder: your configs and the checks never touch the real ~/.config/llm-launch."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.t = self.tmp.name
        self.patches = [mock.patch.object(C, "MINE", os.path.join(self.t, "my-configs.json")),
                        mock.patch.object(C, "CHECKS", os.path.join(self.t, "config-checks.json")),
                        mock.patch.object(L, "STATE_DIR", self.t), mock.patch.object(L, "ACTIVE", os.path.join(self.t, "active.json")),
                        mock.patch.object(L, "STATE_FILE", os.path.join(self.t, "state.json")),          # never the real state.json
                        mock.patch.object(L, "QUEUE", os.path.join(self.t, "queue.json")),
                        mock.patch.object(L, "poly_installed", lambda: True)]
        for p in self.patches: p.start()
        self.models_dir = os.path.join(self.t, "models"); os.makedirs(self.models_dir)

    def tearDown(self):
        for p in reversed(self.patches): p.stop()
        self.tmp.cleanup()

    def model(self, name, draft=False, native=1048576):
        d = os.path.join(self.models_dir, name.split("-UD-")[0].split("-AD-")[0] + ("-x" if "Uncensored" in name else ""))  # a folder per repo
        os.makedirs(d, exist_ok=True)
        p = write_gguf(os.path.join(d, name), {"token_embd.weight": MIB}, {"general.architecture": "x", "x.context_length": native})
        if draft:
            with open(os.path.join(d, DSPARK[0]), "wb") as f: f.truncate(DSPARK[1])      # sparse
        return {"path": p, "name": name, "size": 1, "dir": d, "repo": "x"}

    def here(self, *models):
        return mock.patch.object(L, "scan_models", lambda st: list(models))

    def listing(self, *models):
        with self.here(*models): return {c["id"]: c for c in C.listing()["configs"]}


class TestSavedConfigs(Scratch):
    def test_the_eight_configs_kyle_named(self):
        doc = C.kit_configs()
        want = {"qwen4": (QW4, None, True), "qwen4-light": (QW3, None, True),               # Kyle 12-07: Qwen 4 first
                "fastest": (Q3, "balanced", False), "strong": (Q3, "balanced", True), "stronger": (Q3, "high", True),
                "strongest": (IQ4, "max", True), "uncensored-fast": (UNC, "balanced", True), "uncensored-strong": (UNC, "high", True)}
        self.assertEqual([c["id"] for c in doc["configs"]], list(want))
        for c in doc["configs"]:
            self.assertEqual((c["model"], c["thinking"], c["driver"]), want[c["id"]], c["id"])
            want_ctx = 262144 if c["id"].startswith("qwen4") else 131072                         # Kyle 12-08: Qwen 4 at 262K by default
            self.assertEqual((c["ctx"], c["kv"], c["draft"], c["sampling"]), (want_ctx, "q8_0", "auto", {}), c["id"])
        self.assertEqual(C.LEVELS["balanced"], 0.4); self.assertEqual(C.LEVELS["high"], 0.9); self.assertEqual(C.LEVELS["max"], 0.99)
        self.assertEqual([c["id"] for c in doc["configs"] if c.get("tune_first")], ["strongest"])     # Kyle 12-04
        bad = []; load_check_kit().check_configs(doc, bad)
        self.assertEqual(bad, [])

    def test_uncensored_strong_shows_no_reading_and_borrows_none(self):
        doc = C.kit_configs()
        self.assertIsNone(next(c for c in doc["configs"] if c["id"] == "uncensored-strong")["lab"])
        v = self.listing()["uncensored-strong"]
        self.assertEqual((v["lab"], v["lab_state"]), (None, "none"))
        doc2 = json.loads(json.dumps(doc))
        doc2["configs"][7]["lab"] = dict(doc2["configs"][6]["lab"])          # someone copies the fast one's number in
        bad = []; load_check_kit().check_configs(doc2, bad)
        self.assertTrue(any("uncensored-strong" in b for b in bad), bad)

    def test_the_readings_are_the_lab_pages_numbers(self):
        lab = {c["id"]: c["lab"] for c in C.kit_configs()["configs"]}
        self.assertEqual((lab["strong"]["strength"], lab["strong"]["lo"], lab["strong"]["hi"]), (43.6, 33.9, 58.6))   # the drawn range
        self.assertEqual((lab["stronger"]["problems"], lab["strongest"]["problems"], lab["uncensored-fast"]["problems"]), (10, 10, 16))
        self.assertIn("candidate", lab["uncensored-fast"]["note"])                                                    # B2, not 4.3-2

    def test_no_lab_speed_is_ever_shown(self):
        """Kyle 12-03: lab speeds are not shown (they do not apply to another machine). The kit file has no speed at all, and
        a card shows a speed only from a check run on this machine."""
        text = open(os.path.join(KIT, "configs.json")).read()
        for word in ("speed", "tok/s", "tokens/s", "decode", "prompt_per_second", "estimate"):
            self.assertNotIn(word, text.lower().replace("speeds are never copied", ""), word)
        doc = C.kit_configs(); doc["configs"][2]["lab"]["speed"] = 39.0
        bad = []; load_check_kit().check_configs(doc, bad)
        self.assertTrue(any("speed" in b for b in bad), bad)
        q3 = self.model(Q3)
        views = self.listing(q3)
        self.assertTrue(all(v["speed"] is None for v in views.values()))           # nothing measured here: no speed
        key = C.serving_key(C.kit_configs()["configs"][2])
        C.save_check(key, {"ok": True, "ctx": 131072, "ctx_held": 131072, "draft": False, "decode": 31.5, "decode_deep": 28.0,
                           "prompt": 402, "at": "2026-12-03 18:00", "minutes": 9.5})
        views = self.listing(q3)
        self.assertEqual({k for k, v in views.items() if v["speed"]}, {"fastest", "strong", "stronger"})   # one engine setting
        self.assertEqual(views["strong"]["speed"]["decode"], 31.5)

    def test_a_reading_only_while_the_settings_are_the_measured_ones(self):
        self.assertIn("config", C.save({"id": "strong", "draft": True}))                 # drafting: the same answers
        v = self.listing()["strong"]
        self.assertEqual((v["changed"], v["lab_state"], v["lab"]["strength"]), (True, "measured", 43.6))
        for change in ({"thinking": "max"}, {"ctx": 65536}, {"kv": "q4_0"}, {"sampling": {"temperature": 0.7}}, {"driver": False}):
            C.reset("strong"); self.assertIn("config", C.save(dict(change, id="strong")))
            v = self.listing()["strong"]
            self.assertEqual((v["lab"], v["lab_state"]), (None, "changed"), change)
        C.reset("strong")
        v = self.listing()["strong"]
        self.assertEqual((v["changed"], v["lab"]["strength"]), (False, 43.6))

    def test_save_reset_delete_never_touch_the_kit_file(self):
        f = os.path.join(KIT, "configs.json"); before = hashlib.sha256(open(f, "rb").read()).hexdigest()
        r = C.save({"id": "fastest", "name": "Quick", "ctx": 65536})
        self.assertEqual(json.load(open(C.MINE))["overrides"]["fastest"], {"name": "Quick", "ctx": 65536})
        mine = C.save({"base": "strongest", "name": "Big context", "ctx": 262144})["config"]
        self.assertEqual((mine["model"], mine["thinking"], mine["ctx"]), (IQ4, "max", 262144))
        self.assertTrue(mine["id"].startswith("my-"))
        views = self.listing()
        self.assertEqual((views["fastest"]["name"], views[mine["id"]]["builtin"], views[mine["id"]]["lab"]), ("Quick", False, None))
        self.assertIn("error", C.delete("strong"))                                       # the kit's own: reset, not delete
        self.assertEqual(C.delete(mine["id"]), {"deleted": mine["id"]})
        self.assertEqual(C.reset("fastest"), {"reset": "fastest"})
        self.assertEqual(json.load(open(C.MINE))["overrides"], {})
        self.assertEqual(hashlib.sha256(open(f, "rb").read()).hexdigest(), before)
        self.assertNotIn("error", r)

    def test_what_a_config_may_not_be(self):
        base = C.kit_configs()["configs"][3]
        for change, word in (({"kv": "f16"}, "kv"), ({"kv": "q4_1"}, "kv"), ({"thinking": "huge"}, "thinking"), ({"ctx": 1000}, "ctx"),
                             ({"ctx": 131073}, "ctx"), ({"driver": "yes"}, "driver"), ({"model": "other.gguf"}, "model"),
                             ({"sampling": {"temperature": 5}}, "temperature"), ({"sampling": {"top_k": 1.5}}, "top_k"),
                             ({"sampling": {"seed": 1}}, "seed"), ({"name": ""}, "name"), ({"draft": "maybe"}, "draft")):
            c, bad = C.validate(change, base)
            self.assertTrue(any(word in b for b in bad), (change, bad))
        c, bad = C.validate({"model": "gemma-4-26B-A4B-it-UD-Q3_K_M.gguf", "kv": "q8_0", "thinking": "max"}, base)
        self.assertTrue(any("int8" in b for b in bad), bad)                               # Gemma 4: its own int8 only
        c, bad = C.validate({"model": "gemma-4-26B-A4B-it-UD-Q3_K_M.gguf", "kv": "int8", "thinking": "max"}, base)
        self.assertEqual((bad, c["thinking"]), ([], None))                                # no level for a model that takes none
        self.assertIn("error", C.save({"id": "strong", "kv": "f16"}))
        self.assertFalse(os.path.exists(C.MINE))

    def test_engine_settings_are_shared_and_the_launch_follows_the_check(self):
        keys = {c["id"]: C.serving_key(c) for c in C.kit_configs()["configs"]}
        self.assertEqual(len({keys["fastest"], keys["strong"], keys["stronger"]}), 1)
        self.assertEqual(keys["uncensored-fast"], keys["uncensored-strong"])
        self.assertEqual(len(set(keys.values())), 5)                       # + the two Qwen 4 sizes (12-07)
        q3 = self.model(Q3, draft=True)
        v = self.listing(q3)["fastest"]
        self.assertEqual({k: v["launch"][k] for k in ("engine", "kitEngine", "ctx", "draft", "kv", "thinking", "config", "driver", "port")},
                         {"engine": "kit", "kitEngine": "polystrata", "ctx": 131072, "draft": False, "kv": "q8_0", "thinking": "balanced",
                          "config": "fastest", "driver": False, "port": 8080})
        C.save_check(keys["strong"], {"ok": True, "ctx": 131072, "ctx_held": 65536, "draft": True, "decode": 30.0})
        v = self.listing(q3)["strong"]
        self.assertEqual((v["launch"]["ctx"], v["launch"]["draft"], v["launch"]["driver"]), (65536, True, True))
        self.assertTrue(any("did not fit here" in p for p in v["problems"]))
        self.assertEqual((v["lab"], v["lab_state"]), (None, "stepped"))                  # not the measured context: no reading
        self.assertEqual(self.listing(q3)["fastest"]["lab"], None)                        # (one engine setting: all three)
        s = self.listing()["strongest"]
        self.assertEqual((s["model_here"], s["launch"]), (False, None))
        self.assertEqual((s["download"]["file"], s["download"]["bytes"]), (IQ4, 15733756512 + DSPARK[1]))


class TestStrongestTuneFirst(Scratch):
    """Kyle 12-04: "of course the 'strongest' needs a tuning run to see how it fits": Strongest is offered, marked to run
    tuning first, and does not start until a tuning run here showed it fits at its own context (no fallback)."""
    def test_strongest_is_offered_but_closed_until_a_tuning_run_fits_at_its_context(self):
        iq4 = self.model(IQ4, draft=True)
        key = C.serving_key(C.config_by_id("strongest")[0])
        with self.here(iq4):
            v = self.listing(iq4)["strongest"]
            self.assertTrue(v["tune_first"]); self.assertIsNotNone(v["launch"])          # offered, with its launch drawn
            self.assertRegex(v["gate"], r"^Run tuning first.*131,072 tokens"); self.assertIn(v["gate"], v["problems"])
            self.assertIn("Run tuning first", C.launch("strongest")["error"])
            self.assertEqual([c["gate"] for k, c in self.listing(iq4).items() if k != "strongest" and not c["tune_first"]], [None] * 7)
            for rec, why in (({"ok": False, "ctx": 131072, "ctx_held": None, "note": "no context fit"}, "did not show it fitting"),
                             ({"ok": False, "ctx": 131072, "note": "did not finish within 30 minutes (stopped)"}, "within 30 minutes"),
                             ({"ok": True, "ctx": 131072, "ctx_held": 65536, "draft": False, "decode": 20.0}, "do not fit here")):
                C.save_check(key, rec)
                v = self.listing(iq4)["strongest"]
                self.assertIn(why, v["gate"], rec); self.assertIn("error", C.launch("strongest"))
                self.assertEqual(v["launch"]["ctx"], 131072, "never a smaller context instead")
            C.save_check(key, {"ok": True, "ctx": 131072, "ctx_held": 131072, "draft": True, "decode": 18.0, "prompt": 300})
            v = self.listing(iq4)["strongest"]
            self.assertEqual((v["gate"], v["launch"]["ctx"], v["launch"]["draft"]), (None, 131072, True))
            self.assertEqual(v["problems"], [])
            self.assertEqual(C.launch("strongest")["launch"]["config"], "strongest")

    def test_no_way_around_it_through_a_copy_or_another_model(self):
        iq4, q3 = self.model(IQ4), self.model(Q3)
        copy = C.save({"base": "strongest", "as_new": True, "name": "Big one"})["config"]
        mine = C.save({"base": "strong", "as_new": True, "name": "Switched", "model": IQ4, "thinking": "max"})["config"]
        with self.here(iq4, q3):
            views = self.listing(iq4, q3)
            for cid in (copy["id"], mine["id"]):
                self.assertTrue(views[cid]["tune_first"], cid); self.assertRegex(views[cid]["gate"], "^Run tuning first")
                self.assertIn("error", C.launch(cid))
            self.assertEqual(views["strong"]["gate"], None)
            C.save({"id": "strongest", "model": Q3})                                     # Strongest changed to another model: still gated
            self.assertTrue(self.listing(iq4, q3)["strongest"]["tune_first"])

    def test_lmdash_serve_refuses_a_gated_config(self):
        """The dashboard's disabled Start is not the stop: lmdash-serve, which starts it, refuses too."""
        import importlib.machinery
        iq4 = self.model(IQ4)
        loader = importlib.machinery.SourceFileLoader("lmdash_serve", os.path.join(KIT, "lmdash-serve"))
        S = importlib.util.module_from_spec(importlib.util.spec_from_loader("lmdash_serve", loader)); loader.exec_module(S)
        argv = ["--model", iq4["path"], "--ctx", "131072", "--port", "8190", "--thinking", "max", "--config", "strongest"]
        def run():
            err = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err), \
                 mock.patch.object(S, "configs_mod", lambda: C), mock.patch.object(S.L, "load_state", lambda: {"ram_budget_mib": 12032}), \
                 mock.patch.object(S.L, "meminfo", lambda: {"MemAvailable": 14000, "MemTotal": 15770}), \
                 mock.patch.object(S.L, "poly_installed", lambda: False), mock.patch.object(S.L, "start_poly", side_effect=AssertionError("started")):
                try: code = S.main(argv)
                except SystemExit as e: code = e.code
            return code, err.getvalue()
        code, err = run()
        self.assertEqual(code, 2); self.assertIn("Strongest: Run tuning first", err)
        C.save_check(C.serving_key(C.config_by_id("strongest")[0]), {"ok": True, "ctx": 131072, "ctx_held": 65536})
        self.assertIn("do not fit here", run()[1])
        C.save_check(C.serving_key(C.config_by_id("strongest")[0]), {"ok": True, "ctx": 131072, "ctx_held": 131072})
        code, err = run()
        self.assertNotIn("Strongest:", err); self.assertIn("PolyStrata is not installed", err)   # past the gate


class TestKitPlumbing(Scratch):
    def test_the_iq4_xs_file_is_pinned_like_setups_own(self):
        d = L.download_entry(IQ4)
        self.assertEqual(d["files"][0], (IQ4, 15733756512, "374970bf6f151fc50da49419751c3e77b82e373a3b9445ded617bd386cd12163"))
        self.assertEqual(d["remote"][IQ4], ("ea0c79b2ecd73669e774c8519b79bfabfddbc027", "Mainline_Support/Inkling-2-Mini-UD-IQ4_XS.gguf_file"))
        self.assertNotIn("new", d)                                                         # never pushed at start
        info = L.POLY[IQ4]
        self.assertAlmostEqual(info["arena_gb"], 14.0355, places=3)
        self.assertFalse(L.poly_fits(IQ4, 11264))                                           # 16 GB: part from the SSD
        self.assertIn("SSD", L.poly_advice(IQ4, 11264, [Q3, IQ4]))
        self.assertEqual(L.poly_advice(Q3, 11264, [Q3, IQ4, "Inkling-2-Mini-UD-Q4_K_XL.gguf"]), "")   # Q3 stays the pick

    def test_the_run_config_takes_a_configs_kv_and_sampling(self):
        m = self.model(Q3)
        c = dict(L.poly_default_config({"ram_budget_mib": 12032}, m), ctx=131072)
        cfg = L.poly_config(m, dict(c, kv="q4_0", sampling={"temperature": 0.6, "top_k": 40}), 8190, "/pack", "/log")
        self.assertEqual(cfg["args"][cfg["args"].index("--kv") + 1], "q4_0")
        self.assertEqual(cfg["sampling"], {"temperature": 0.6, "top_p": 1.0, "top_k": 40, "min_p": 0.0, "presence_penalty": 0.0})
        cfg = L.poly_config(m, dict(c, kv="f16"), 8190, "/pack", "/log")
        self.assertEqual(cfg["args"][cfg["args"].index("--kv") + 1], "q8_0")               # never 16-bit
        self.assertEqual(cfg["sampling"], L.POLY[Q3]["sampling"])

    def test_plain_is_opencode_as_it_comes(self):
        prov = {"npm": "x", "models": {}}
        cfg = json.loads(L.session_config(prov, plain=True))
        self.assertEqual(cfg["plugin"], [])
        self.assertEqual(cfg["compaction"], L.load_kit()["opencode_config"]["compaction"])  # the same opencode settings

    def test_attach_follows_the_running_config(self):
        calls = []
        L.write_active({"config": "fastest", "name": "Fastest", "driver": False, "port": 8080, "pid": os.getpid(),
                        "model": "/m/" + Q3, "ctx": 131072})
        self.assertEqual(L.read_active(8080)["config"], "fastest")
        self.assertIsNone(L.read_active(8081))
        def fake_call(argv, env=None): calls.append(json.loads(env["OPENCODE_CONFIG_CONTENT"])); return 0
        with mock.patch.object(L, "health", lambda port: True), mock.patch.object(L, "check_opencode_config", lambda: True), \
             mock.patch.object(L.urllib.request, "urlopen", side_effect=OSError("no /props")), \
             mock.patch.object(L, "update_opencode_config", lambda *a: {"models": {}}), mock.patch.object(L, "opencode_bin", lambda: "opencode"), \
             mock.patch.object(L.subprocess, "call", fake_call), mock.patch.object(L.sys.stdin, "isatty", lambda: False), \
             mock.patch("builtins.print"):
            self.assertEqual(L.attach(8080), 0)
        self.assertEqual(calls[-1]["plugin"], [])                                          # Fastest: plain
        L.clear_active(pid=os.getpid() + 1); self.assertTrue(os.path.exists(L.ACTIVE))   # only its own record
        L.clear_active(pid=os.getpid()); self.assertIsNone(L.read_active())
        L.write_active({"config": "x", "pid": 2**22 + 7, "port": 8080})                    # a process that is gone
        self.assertIsNone(L.read_active(8080))

    def test_attach_finds_the_dashboards_port(self):
        # LM-Dash serves its model on its own port (8097, or one after it) since 12-07: --attach with no --port goes there
        L.write_active({"config": "strong", "driver": True, "port": 8097, "pid": os.getpid(), "model": "/m/" + Q3, "ctx": 131072})
        try:
            self.assertEqual(L.attach_port(), 8097)
            L.write_active({"config": "strong", "port": 8183, "pid": os.getpid()})
            self.assertEqual(L.attach_port(), 8183)
            L.write_active({"config": "x", "pid": 2**22 + 7, "port": 8097})                # its process is gone
            self.assertEqual(L.attach_port(), L.DEFAULT_PORT)
        finally:
            L.clear_active()
        self.assertEqual(L.attach_port(), L.DEFAULT_PORT)                                   # nothing from the dashboard

    @NEED_RELEASE
    def test_attach_with_the_driver_gets_the_kits_setup(self):
        calls = []
        L.write_active({"config": "strong", "driver": True, "port": 8080, "pid": os.getpid(), "model": "/m/" + Q3, "ctx": 131072})
        def fake_call(argv, env=None): calls.append(json.loads(env["OPENCODE_CONFIG_CONTENT"])); return 0
        with mock.patch.object(L, "health", lambda port: True), mock.patch.object(L, "check_opencode_config", lambda: True), \
             mock.patch.object(L.urllib.request, "urlopen", side_effect=OSError("no /props")), \
             mock.patch.object(L, "update_opencode_config", lambda *a: {"models": {}}), mock.patch.object(L, "opencode_bin", lambda: "opencode"), \
             mock.patch.object(L, "sidebar_config", lambda st: None), mock.patch.object(L, "load_state", lambda: {}), \
             mock.patch.object(L.subprocess, "call", fake_call), mock.patch.object(L.sys.stdin, "isatty", lambda: False), \
             mock.patch("builtins.print"):
            self.assertEqual(L.attach(8080), 0)
            self.assertEqual(L.attach(8080, plain=True), 0)                                # --plain wins
        names = [os.path.basename(p[0]) for p in calls[0]["plugin"]]
        self.assertTrue(any("task-driver" in n for n in names) and any("system-prompt" in n for n in names), names)
        self.assertEqual(calls[1]["plugin"], [])

    def test_no_terminal_takes_defaults_and_runs_only_the_questionless_setup(self):
        """Kyle 12-08 ("[the laptop] just runs an update and gets it all fixed"): without a terminal (the dashboard's update) the parts
        are brought up to date by setup.sh --no-launch --yes, which asks nothing and needs no sudo; never the plain setup.sh."""
        calls = []
        with mock.patch.object(L, "NONINTERACTIVE", [True]):
            self.assertEqual(L.ask("Context", default="65536"), "65536")
            self.assertTrue(L.yes("Update now?", default=True))
            with mock.patch.object(L, "load_kit", lambda: {"setup_version": 99}), mock.patch.object(L, "opencode_version", lambda: None), \
                 mock.patch.object(L, "component_states", lambda kit=None: {"setup": "old", "opencode": "missing", "llama.cpp": "ok", "polystrata": "ok", "exl3": "missing"}), \
                 mock.patch.object(L.subprocess, "call", lambda a, **k: calls.append(a) or 0), mock.patch("builtins.print"):
                self.assertTrue(L.check_setup())
        self.assertEqual(calls, [["bash", os.path.join(KIT, "setup.sh"), "--no-launch", "--yes"]])

    def test_one_download_at_a_time_with_its_size(self):
        with mock.patch.object(L, "worker_alive", lambda q=None: True):
            self.assertIn("already running", L.queue_one(IQ4)["error"])
        self.assertIn("not in this kit", L.queue_one("other.gguf")["error"])
        started = []
        with mock.patch.object(L, "worker_alive", lambda q=None: False), mock.patch.object(L, "scan_models", lambda st: []), \
             mock.patch.object(L, "load_state", lambda: {}), mock.patch.object(L, "MODELS_DIR", self.models_dir), \
             mock.patch.object(L, "start_worker", lambda: started.append(1)):
            with mock.patch.object(L, "disk_free", lambda p=None: 10 * 10**9):
                self.assertIn("not enough disk", L.queue_one(IQ4)["error"])
            with mock.patch.object(L, "disk_free", lambda p=None: 100 * 10**9):
                r = L.queue_one(IQ4)
        self.assertEqual((r["queued"], r["bytes"], started), (L.download_entry(IQ4)["label"], 15733756512 + DSPARK[1], [1]))
        self.assertEqual([e["key"] for e in L.load_queue()["downloads"]], [IQ4])

    def test_the_first_start_without_the_dashboard_offers_to_install_it(self):
        """The upgrade path: the kit updates in the terminal, the dashboard is not installed yet: the launcher says what it
        is and offers install-lmdash.sh (yes by default), then opens it; no, or a failed install (Node.js missing), goes
        on to the terminal menu."""
        class Menu(Exception): pass
        def run(answer, rc=0, installs=True):
            got = {"calls": [], "ran": []}
            dash = [None]
            def call(argv):
                got["calls"].append(argv)
                if installs and rc == 0: dash[0] = "/dash"
                return rc
            with mock.patch.object(L.sys, "argv", ["llm-launch.py"]), mock.patch.object(L, "dashboard_dir", lambda: dash[0]), \
                 mock.patch.object(L, "run_dashboard", lambda d: got["ran"].append(d) or 0), mock.patch.object(L, "post_update", lambda: False), \
                 mock.patch.object(L.sys.stdin, "isatty", lambda: True), mock.patch.object(L, "updates_waiting", lambda timeout=8: []), \
                 mock.patch.object(L, "check_setup", lambda kit=None, states=None: True), \
                 mock.patch.object(L, "ask", lambda prompt, default=None: answer), mock.patch.object(L.subprocess, "call", call), \
                 mock.patch.object(L, "load_state", side_effect=Menu()), mock.patch.object(L.signal, "signal", lambda *a: None), mock.patch("builtins.print"), \
                 mock.patch.object(L, "whatsnew_once", lambda: None):                     # (never this machine's own "seen" mark or stdin)
                try: got["code"] = L.main()
                except Menu: got["code"] = "menu"
            return got
        g = run("")                                                                       # Enter: yes
        self.assertEqual((g["calls"], g["ran"], g["code"]), ([["bash", L.LMDASH_SCRIPT]], ["/dash"], 0))
        g = run("n")
        self.assertEqual((g["calls"], g["ran"], g["code"]), ([], [], "menu"))
        g = run("y", rc=1, installs=False)                                                # no Node.js: the installer says how
        self.assertEqual((len(g["calls"]), g["ran"], g["code"]), (1, [], "menu"))

    def test_llm_launch_opens_the_dashboard(self):
        ran = []
        argv = ["llm-launch.py"]
        with mock.patch.object(L.sys, "argv", argv), mock.patch.object(L, "dashboard_dir", lambda: "/dash"), \
             mock.patch.object(L, "run_dashboard", lambda d: ran.append(d) or 0), mock.patch.object(L, "post_update", lambda: False), \
             mock.patch.object(L.sys.stdin, "isatty", lambda: False):
            self.assertEqual(L.main(), 0)
        self.assertEqual(ran, ["/dash"])
        with mock.patch.object(L.sys, "argv", ["llm-launch.py", "--menu"]), mock.patch.object(L, "dashboard_dir", lambda: "/dash"), \
             mock.patch.object(L, "run_dashboard", lambda d: ran.append(d) or 0), mock.patch.object(L, "post_update", lambda: False), \
             mock.patch.object(L.sys.stdin, "isatty", lambda: False), mock.patch.object(L, "load_state", side_effect=RuntimeError("menu")):
            with self.assertRaises(RuntimeError): L.main()                                  # the terminal menu goes on
        self.assertEqual(ran, ["/dash"])

    def test_the_dashboard_is_started_again_after_an_update(self):
        rcs, envs = [L.RESTART_CODE, 0], []
        class P:
            def __init__(self, argv, cwd=None, env=None): envs.append(env); self.rc = rcs.pop(0)
            def poll(self): return None
            def wait(self, timeout=None): return self.rc
        with mock.patch.object(L.subprocess, "Popen", P), mock.patch.object(L, "_answers", side_effect=[False, True, True]), \
             mock.patch.object(L, "open_browser", lambda url: True), mock.patch("builtins.print"):
            self.assertEqual(L.run_dashboard("/dash", node="/usr/bin/node"), 0)
        self.assertEqual(len(envs), 2)
        self.assertEqual((envs[0]["LMDASH_SUPERVISED"], envs[0]["LMDASH_KIT_DIR"]), ("1", L.KIT))
        # the names from before LM-Dash too: a dashboard bundle not updated yet reads LLDASH_SUPERVISED / LLDASH_KIT_DIR
        self.assertEqual((envs[0]["LLDASH_SUPERVISED"], envs[0]["LLDASH_KIT_DIR"]), ("1", L.KIT))

    def test_the_dashboard_update_installs_the_pinned_bundle(self):
        d = os.path.join(self.t, "dash"); os.makedirs(d); open(os.path.join(d, "server4.js"), "w").close()
        open(os.path.join(d, "BUNDLE"), "w").write("lldash-dashboard-old.tar.gz\n")
        calls = []
        with mock.patch.object(L, "dashboard_dir", lambda: d), mock.patch.object(L, "NONINTERACTIVE", [True]), \
             mock.patch.object(L.subprocess, "call", lambda argv: calls.append(argv) or 0), mock.patch("builtins.print"):
            self.assertTrue(L.update_dashboard())
            open(os.path.join(d, "BUNDLE"), "w").write(L.dashboard_bundle_wanted() + "\n")
            self.assertFalse(L.update_dashboard())
        self.assertEqual(calls, [["bash", L.LMDASH_SCRIPT, "--update"]])
        st = json.dumps(L.kit_status())
        self.assertIn('"wanted"', st)


class TestLmdashServeConfigs(Scratch):
    def serve(self, argv):
        import importlib.machinery
        loader = importlib.machinery.SourceFileLoader("lmdash_serve", os.path.join(KIT, "lmdash-serve"))
        spec = importlib.util.spec_from_loader("lmdash_serve", loader)
        S = importlib.util.module_from_spec(spec); loader.exec_module(S)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
             mock.patch.object(S.L, "load_state", lambda: {"ram_budget_mib": 12032}), \
             mock.patch.object(S.L, "meminfo", lambda: {"MemAvailable": 14000, "MemTotal": 15770}):
            try: code = S.main(argv)
            except SystemExit as e: code = e.code
        return code, out.getvalue(), err.getvalue()

    def test_a_configs_kv_and_sampling_reach_the_run_config(self):
        p = self.model(Q3)["path"]
        base = ["--model", p, "--ctx", "131072", "--port", "8190"]
        code, out, _ = self.serve(base + ["--kv", "q4_0", "--temp", "0.6", "--top-k", "40", "--thinking", "high", "--check"])
        self.assertEqual(code, 0)
        cfg = json.loads(out[out.index("{"):])
        self.assertEqual(cfg["args"][cfg["args"].index("--kv") + 1], "q4_0")
        self.assertEqual((cfg["sampling"]["temperature"], cfg["sampling"]["top_k"], cfg["reasoning_effort"]), (0.6, 40, 0.9))
        self.assertIn("K/V q4_0", out)
        for bad in (["--kv", "f16"], ["--temp", "5"], ["--top-k", "1.5"], ["--min-p", "2"], ["--config", "Bad Id"]):
            code, _, err = self.serve(base + bad + ["--check"])
            self.assertEqual(code, 2, (bad, err))


class TestKeepFreeAndContexts(Scratch):
    """Kyle 12-08: the dashboard's toggle for keeping 8 GB of RAM free (llm-configs.py keep-free on|off; listed with what
    it does and what it cost in the lab), and Qwen 4's larger contexts offered in the editor and said on its card."""
    def test_the_toggle_turns_it_on_and_off(self):
        kf = C.listing()["keep_free"]
        self.assertEqual((kf["on"], kf["gb"]), (False, 8)); self.assertIn("Keep 8 GB of RAM free", kf["label"])
        self.assertIn("open your programs first", kf["about"]); self.assertIn("From the next start", kf["about"])
        self.assertIs(C.keep_free("on")["keep_free"]["on"], True)
        self.assertIs(L.load_state()["keep_free"], True); self.assertIs(C.listing()["keep_free"]["on"], True)
        self.assertIs(C.keep_free("off")["keep_free"]["on"], False); self.assertIs(L.load_state()["keep_free"], False)
        self.assertIn("error", C.keep_free("maybe"))
        with contextlib.redirect_stdout(io.StringIO()) as out: code = C.main(["keep-free", "on"])
        self.assertEqual((code, json.loads(out.getvalue())["keep_free"]["on"]), (0, True))
        # Kyle 12-08: "[the laptop's] own tuning can determine the speed it allows": no lab speed beside the switch
        self.assertIsNone(C.keep_free_view()["cost"]); self.assertFalse(hasattr(L, "KEEP_FREE_COST"))
        self.assertIn("Tune this laptop", C.keep_free_view()["about"])

    def test_with_it_on_the_cards_speeds_are_measured_with_it_and_the_fit_carries_over(self):
        """The setups' check measures in the RAM mode in use, kept apart (check_key); whether a context fits is the GPU's, so
        the default mode's check still decides it."""
        q3 = self.model(Q3, draft=True)
        base = C.serving_key(C.kit_configs()["configs"][3])
        C.save_check(base, {"ok": True, "ctx": 131072, "ctx_held": 65536, "draft": False, "decode": 30.0, "at": "2026-12-08 10:00"})
        v = self.listing(q3)["strong"]
        self.assertEqual((v["speed"]["decode"], v["launch"]["ctx"], v["serving_key"]), (30.0, 65536, base))
        C.keep_free("on")
        v = self.listing(q3)["strong"]
        self.assertEqual((v["speed"], v["launch"]["ctx"], v["serving_key"]), (None, 65536, base + "|keep_free=on"))   # run tuning; the fit stays
        C.save_check(base + "|keep_free=on", {"ok": True, "ctx": 131072, "ctx_held": 65536, "draft": False, "decode": 21.0, "at": "2026-12-08 12:30"})
        self.assertEqual(self.listing(q3)["strong"]["speed"]["decode"], 21.0)
        C.keep_free("off")
        self.assertEqual(self.listing(q3)["strong"]["speed"]["decode"], 30.0)

    def test_the_terminal_says_the_keep_free_speeds_not_the_defaults(self):
        """12-08: with the keep-8-GB-free switch on, llm-launch's context step showed the DEFAULT mode's speeds
        (tuned.json holds only those). It says the setups check's speeds measured with the mode on, else "run tuning", as the
        dashboard's cards do; with the switch off, the default's speeds as before."""
        qw = self.model(QW4)
        key = f"{QW4}|engine=polystrata,draft=off"
        with open(os.path.join(self.t, "tuned.json"), "w") as f:
            json.dump({key: {"engine": "polystrata", "max_ctx": 262144, "suggested": 262144, "ladder_top": 262144, "measured": "2026-12-08 09:00",
                             "speed": {"256": {"reading": None, "writing": 41.5}, "24576": {"reading": None, "writing": 37.25}}}}, f)
        def terminal(st):
            lines = []
            with mock.patch.object(L, "meminfo", lambda: {"MemAvailable": 14000, "MemTotal": 15770}), mock.patch.object(L, "scan_models", lambda st: [qw]), \
                 mock.patch.object(L, "yes", lambda q, default=True: default), mock.patch.object(L, "ask", lambda q, default=None: default), \
                 mock.patch("builtins.print", lambda *a, **k: lines.append(" ".join(str(x) for x in a))):
                L.choose_poly(st, qw)
            return "\n".join(lines)
        off = terminal({})
        self.assertIn("41.5", off); self.assertNotIn("kept free (measured here", off)          # the default: its own speeds
        on = terminal({"keep_free": True})
        self.assertNotIn("41.5", on); self.assertNotIn("37.25", on)                            # never the default's speeds
        self.assertIn("not measured on this laptop yet -- run tuning", on)
        base = C.serving_key(C.kit_configs()["configs"][0])
        self.assertTrue(base.startswith(QW4 + "|"), base)
        C.save_check(base + "|keep_free=on", {"ok": True, "ctx": 262144, "ctx_held": 262144, "draft": False, "decode": 23.5,
                                              "decode_deep": 19.75, "prompt": 812, "at": "2026-12-08 12:40", "keep_free": True})
        C.save_check(base, {"ok": True, "ctx": 262144, "ctx_held": 262144, "draft": False, "decode": 41.5, "at": "2026-12-08 09:00"})
        on = terminal({"keep_free": True})
        self.assertIn("8.0 GB of RAM kept free (measured here by the setups check)", on)
        self.assertIn("262,144 tokens: writes 23.5 tokens/s (after 24K: 19.75), reads 812 tokens/s", on)
        self.assertNotIn("41.5", on); self.assertNotIn("run tuning", on)
        self.assertEqual([r["decode"] for r in L.keep_free_checks(QW4)], [23.5])           # only the mode's own records
        self.assertEqual(L.keep_free_checks(QW4, draft=True), [])                             # a drafting-on start: none measured
        # the setups check's tuned.json record has no reading at 256 / 24,576 (None): shown as "-", it used to crash
        self.assertIn("-", "\n".join(L.speed_lines({"speed": {"256": {"reading": None, "writing": 41.5}, "262144": {"reading": 900, "writing": None}}})))

    def test_the_editor_offers_the_larger_contexts_and_the_card_says_more_fits(self):
        qw, q3 = self.model(QW4), self.model(Q3)
        got = C.listing(); views = self.listing(qw, q3)
        self.assertIn(327680, got["ctx_choices"]); self.assertEqual(got["ctx_choices"], sorted(got["ctx_choices"]))
        self.assertEqual((views["qwen4"]["launch"]["ctx"], views["qwen4"]["ctx_more"]), (262144, {"ctx": 327680, "src": "lab"}))
        self.assertEqual(views["strong"]["ctx_more"], {"ctx": 262144, "src": "lab"})
        with open(os.path.join(self.t, "tuned.json"), "w") as f:
            json.dump({f"{QW4}|engine=polystrata,draft=off": {"engine": "polystrata", "max_ctx": 360448, "ladder_top": 393216}}, f)
        with self.here(qw): got = C.listing()
        self.assertIn(360448, got["ctx_choices"])
        self.assertEqual(next(c for c in got["configs"] if c["id"] == "qwen4")["ctx_more"], {"ctx": 360448, "src": "here"})
        with open(os.path.join(self.t, "tuned.json"), "w") as f:
            json.dump({f"{QW4}|engine=polystrata,draft=off": {"engine": "polystrata", "max_ctx": 262144, "ladder_top": 294912}}, f)
        self.assertIsNone(self.listing(qw)["qwen4"]["ctx_more"])                       # 262,144 is the most that held here

    def test_the_dashboard_starts_where_the_terminal_would(self):
        """Kyle 12-08: 262,144 when it fits, else the largest that fits -- the same in the dashboard as in llm-launch: a
        search here that found 262,144 not holding lowers the card's start even before the setups' check ran; a record
        that never tried 262,144 (made when the default was 131,072) does not."""
        qw = self.model(QW4)
        key = f"{QW4}|engine=polystrata,draft=off"
        def tuned(rec):
            with open(os.path.join(self.t, "tuned.json"), "w") as f: json.dump({key: rec}, f)
        tuned({"engine": "polystrata", "max_ctx": 229376, "suggested": 229376, "ladder_top": 262144, "search": {"done": True, "lo": 229376, "hi": 262144}})
        v = self.listing(qw)["qwen4"]
        self.assertEqual(v["launch"]["ctx"], 229376)
        self.assertIn("262,144 tokens did not fit here (tuning): it starts at 229,376", v["problems"])
        with mock.patch.object(L, "meminfo", lambda: {"MemAvailable": 14000, "MemTotal": 15770}), mock.patch.object(L, "scan_models", lambda st: [qw]), \
             mock.patch.object(L, "yes", lambda q, default=True: default), mock.patch.object(L, "ask", lambda q, default=None: default), mock.patch("builtins.print"):
            self.assertEqual(L.choose_poly({}, qw)["ctx"], 229376)                         # the terminal: the same
        tuned({"engine": "polystrata", "max_ctx": 131072, "suggested": 131072, "ladder_top": 131072})
        v = self.listing(qw)["qwen4"]
        self.assertEqual((v["launch"]["ctx"], [p for p in v["problems"] if "did not fit" in p]), (262144, []))
        C.save_check(C.serving_key(C.kit_configs()["configs"][0]), {"ok": True, "ctx": 262144, "ctx_held": 262144, "draft": False})
        tuned({"engine": "polystrata", "max_ctx": 229376, "ladder_top": 262144})
        self.assertEqual(self.listing(qw)["qwen4"]["launch"]["ctx"], 262144)             # the setups' own check held it: it starts there


class TestTuneConfigs(Scratch):
    """llm-tune --configs: one check per engine setting, drafting compared only where a draft model is here, the config's
    context filled (one step down if it does not fit), stopped at the time cap, saved where the cards read it."""
    def fake(self, fails=(), draft_tps=(42.0, 38.0), block=False):
        test = self
        self.starts, self.stopped, self.gate = [], [], threading.Event()
        class P:
            def __init__(self, ctx, mtp): self.ctx, self.mtp, self.engine_log, self.ended = ctx, mtp, "/x/engine.log", False
            def poll(self): return 1 if self.ended else None
        def start_poly(model, c, port, log):
            p = P(c["ctx"], c["mtp"]); test.starts.append((model["name"], c["ctx"], c["mtp"], c["kv"])); return p, ["argv"]
        def stop_server(p):
            if p: p.ended = True
            test.stopped.append(p); test.gate.set()
        def ask(n, max_tokens, offset=0, progress=None):
            p = T.CURRENT[0]
            if p is None or p.ended: raise T.PolyError("no answer", "ended")
            if block and n > 30000:
                test.gate.wait(10); raise T.PolyError("no answer: the server went away", "ended")
            if p.ctx in fails and n > 30000: raise T.PolyError("HTTP 400: no VRAM for the attention cache", "vram")
            tg = draft_tps[0] if p.mtp else draft_tps[1]
            return {"prompt_n": n, "pp": 410.0, "tg": tg - (4 if n > 20000 else 0), "wall_s": 1.0}
        return [mock.patch.object(L, "start_poly", start_poly), mock.patch.object(L, "wait_ready", lambda *a, **k: True),
                mock.patch.object(L, "wait_loaded", lambda *a, **k: True), mock.patch.object(L, "poly_gpu_ok", lambda log, wait_s=None: True),
                mock.patch.object(L, "stop_server", stop_server), mock.patch.object(T, "poly_ask", ask),
                mock.patch.object(T, "poly_calibrate", lambda: None), mock.patch.object(T, "gpu_index", lambda: ("0", "Laptop GPU", 8188)),
                mock.patch.object(T, "mem", lambda idx: (12, 8000)), mock.patch.object(L, "gpu_users", lambda: []),
                mock.patch.object(T, "ac_power", lambda: True), mock.patch.object(L, "port_free", lambda p: True),
                mock.patch.object(T, "take_lock", lambda: True), mock.patch.object(L, "session_active", lambda: False),
                mock.patch.object(T, "wait_gpu_free", lambda idx, timeout=90: True), mock.patch.object(T, "TUNED", os.path.join(self.t, "tuned.json")),
                mock.patch.object(L, "LOG_DIR", os.path.join(self.t, "logs")), mock.patch.object(L, "load_state", lambda: {"ram_budget_mib": 12032}),
                mock.patch.object(L, "meminfo", lambda: {"MemAvailable": 14000, "MemTotal": 15770})]

    def run_tune(self, ids=(), models=(), **kw):
        with contextlib.ExitStack() as es:
            for x in self.fake(**kw): es.enter_context(x)
            es.enter_context(self.here(*models))
            out = io.StringIO()
            with contextlib.redirect_stdout(out): code = T.configs_main(list(ids))
        return code, out.getvalue()

    def test_three_engine_settings_for_six_configs(self):
        q3, iq4, unc = self.model(Q3, draft=True), self.model(IQ4), self.model(UNC)
        code, out = self.run_tune(models=(q3, iq4, unc))
        self.assertEqual(code, 0, out)
        checks = json.load(open(C.CHECKS))
        self.assertEqual(len(checks), 3)
        rec = checks[C.serving_key(C.kit_configs()["configs"][2])]
        self.assertEqual(rec["configs"], ["Fastest", "Strong", "Stronger"])
        self.assertEqual((rec["ok"], rec["ctx_held"], rec["draft"], rec["draft_compare"]), (True, 131072, True, {"off": 38.0, "on": 42.0}))
        self.assertEqual((rec["decode"], rec["decode_deep"], rec["prompt"]), (42.0, 38.0, 410))
        self.assertEqual(json.load(open(C.CHECKS))[C.serving_key(C.kit_configs()["configs"][6])]["draft_compare"], None)   # no draft model
        events = [json.loads(l[3:]) for l in out.splitlines() if l.startswith("@@ ")]
        self.assertEqual(events[0]["event"], "plan"); self.assertEqual(len(events[0]["groups"]), 3)
        self.assertEqual(events[-1], {"event": "done", "minutes": events[-1]["minutes"], "ok": True})
        tuned = json.load(open(os.path.join(self.t, "tuned.json")))
        self.assertEqual(tuned[f"{Q3}|engine=polystrata,draft=on"]["max_ctx"], 131072)     # llm-launch reads it too
        self.assertFalse(any(s[0] == UNC and s[2] for s in self.starts))                   # never drafting without a draft model
        views = self.listing(q3, iq4, unc)
        self.assertEqual(views["strong"]["launch"]["draft"], True)                         # auto: the faster here

    def test_drafting_off_when_it_is_slower_and_a_step_down(self):
        q3 = self.model(Q3, draft=True)
        code, out = self.run_tune(ids=("strong",), models=(q3,), draft_tps=(30.0, 38.0), fails=(131072,))
        rec = json.load(open(C.CHECKS))[C.serving_key(C.kit_configs()["configs"][3])]
        self.assertEqual((rec["draft"], rec["ctx_held"], rec["ok"]), (False, 65536, True))
        self.assertEqual([s[1] for s in self.starts], [131072, 131072, 131072, 65536])     # off, on, the fill, one step down
        self.assertIn("did not fit here", self.listing(q3)["strong"]["problems"][0])

    def test_drafting_that_wins_but_misses_the_context_is_retried_off_before_a_step_down(self):
        q3 = self.model(Q3, draft=True)
        with contextlib.ExitStack() as es:
            for x in self.fake(draft_tps=(42.0, 38.0)): es.enter_context(x)
            es.enter_context(self.here(q3))
            real_hold = T.poly_hold
            def hold(model, c, ctx, logdir, calibrated, after=None):             # with drafting on, 131,072 does not fit
                if c["mtp"] and ctx == 131072: T.stop(); return {"ctx": ctx, "ok": False, "steps": [], "error": "HTTP 400: no VRAM for the attention cache"}
                return real_hold(model, c, ctx, logdir, calibrated, after)
            es.enter_context(mock.patch.object(T, "poly_hold", hold))
            with contextlib.redirect_stdout(io.StringIO()): code = T.configs_main(["strong"])
        rec = json.load(open(C.CHECKS))[C.serving_key(C.kit_configs()["configs"][3])]
        self.assertEqual((code, rec["ok"], rec["ctx_held"], rec["draft"]), (0, True, 131072, False))   # the full context, drafting off
        self.assertEqual(rec["draft_compare"], {"off": 38.0, "on": 42.0})
        self.assertEqual(self.listing(q3)["strong"]["lab"]["strength"], 43.6)                         # its own context: the reading stays

    def test_a_setting_that_runs_too_long_is_stopped(self):
        unc = self.model(UNC)
        with mock.patch.object(T, "CFG_CAP_S", 0.3):
            code, out = self.run_tune(ids=("uncensored-fast",), models=(unc,), block=True)
        rec = json.load(open(C.CHECKS))[C.serving_key(C.kit_configs()["configs"][6])]
        self.assertEqual(code, 1)
        self.assertEqual((rec["ok"], rec["ctx_held"]), (False, None))
        self.assertIn("did not finish", rec["note"])                                       # not "does not fit"
        self.assertTrue(self.stopped)

    def test_a_qwen4_config_steps_down_to_the_largest_that_held_here(self):
        """Kyle 12-08: Qwen 4 at 262,144 when it fits, else the largest that fits: the one step down is what llm-tune saw
        hold here below it (else 131,072)."""
        qw = self.model(QW4)
        with open(os.path.join(self.t, "tuned.json"), "w") as f:
            json.dump({f"{QW4}|engine=polystrata,draft=off": {"engine": "polystrata", "max_ctx": 229376, "ladder_top": 262144}}, f)
        code, out = self.run_tune(ids=("qwen4",), models=(qw,), fails=(262144,))
        rec = json.load(open(C.CHECKS))[C.serving_key(C.kit_configs()["configs"][0])]
        self.assertEqual((rec["ok"], rec["ctx"], rec["ctx_held"]), (True, 262144, 229376), out)
        self.assertEqual([s[1] for s in self.starts if s[1] != 262144], [229376])          # not 131,072
        v = self.listing(qw)["qwen4"]
        self.assertEqual(v["launch"]["ctx"], 229376)
        self.assertIn("262,144 tokens did not fit here (tuning): it starts at 229,376", v["problems"])

    def test_with_keep_free_on_the_check_runs_with_it_and_keeps_it_apart(self):
        q3 = self.model(Q3, draft=True)
        seen = []
        real = T.poly_start
        def poly_start(model, c, ctx, logdir):
            seen.append((c.get("min_free_mib"), c.get("experts_mib"))); return real(model, c, ctx, logdir)
        with mock.patch.object(T, "poly_start", poly_start), mock.patch.object(L, "keep_free_on", lambda st: True), \
             mock.patch.object(L, "keep_free_mib", lambda st: L.KEEP_FREE_MIB):
            code, out = self.run_tune(ids=("strong",), models=(q3,))
        self.assertTrue(seen and all(x == (L.KEEP_FREE_FLOOR_MIB, 14000 - 9216) for x in seen), seen)   # every start with its flags
        checks = json.load(open(C.CHECKS))
        key = C.serving_key(C.kit_configs()["configs"][3])
        self.assertEqual(list(checks), [key + "|keep_free=on"], out)
        self.assertIs(checks[key + "|keep_free=on"]["keep_free"], True)
        self.assertFalse(os.path.exists(os.path.join(self.t, "tuned.json")))           # the default's record is not touched

    def test_not_while_a_model_runs(self):
        L.write_active({"config": "strong", "pid": os.getpid(), "port": 8080})
        code, out = self.run_tune(models=(self.model(Q3),))
        self.assertEqual(code, 5); self.assertIn("stop it first", out)
        self.assertFalse(os.path.exists(C.CHECKS))


if __name__ == "__main__":
    unittest.main()
