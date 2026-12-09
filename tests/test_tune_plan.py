"""llm-tune --plan (Kyle 12-08: "the tune function in dash should replace the terminal functionality, including ram and
context"): the dashboard's tuning steps, read from this kit -- the Qwen 4 comparison (only with both sizes here, else what
to download), the saved configs' check, each llama.cpp model's fit and speed, each PolyStrata model's largest-context
search (resumable), and the start-up check's "Tune these now?" offer -- each with its time bound, its state and what
it found. No step for --arena yet (the experts' RAM: Kyle 12-08). Measures nothing; no GPU here."""
import importlib.util, json, os, sys, unittest
from unittest import mock

KIT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("llm_tune_plan", os.path.join(KIT, "llm-tune.py"))
T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
L = T.L

Q4, Q3 = sorted(T.QWEN4_SIZES, key=lambda n: "IQ3" in n)          # UD-IQ4_XS, UD-IQ3_XXS
INK = "Inkling-2-Mini-UD-Q3_K_XL.gguf"
DENSE = "Bonsai-2.5-27B-Q4_K_M.gguf"
KEY = "engine=polystrata,draft=off"


class FakeC:
    def __init__(self, configs=(), checks=None): self.configs, self.checks = list(configs), dict(checks or {})
    def all_configs(self): return [(c, c) for c in self.configs]
    def validate(self, c, base): return dict(c), []
    def serving_key(self, c): return f"{c['model']}|ctx={c['ctx']}"
    def check_key(self, c, st=None): return self.serving_key(c)
    def load_checks(self): return self.checks


def plan(models, tuned=None, pick=None, untuned=(), configs=(), checks=None, poly=True):
    ms = [{"name": n, "path": f"/m/{n}", "dir": "/m"} for n in models]
    with mock.patch.object(L, "scan_models", lambda st: ms), mock.patch.object(L, "poly_installed", lambda: poly), \
         mock.patch.object(L, "qwen4_pick", lambda: pick), mock.patch.object(L, "untuned_configs", lambda st, m=None: list(untuned)), \
         mock.patch.object(L, "poly_default_config", lambda st, m: {"key": KEY, "mtp": False}), mock.patch.object(L, "poly_default_ctx", lambda m, c, st=None: 131072), \
         mock.patch.object(T, "poly_native", lambda m: 1048576), mock.patch.object(T, "load_tuned", lambda: dict(tuned or {})), \
         mock.patch.object(T, "cfg_mod", lambda: FakeC(configs, checks)), \
         mock.patch.object(T, "auto_settings", lambda st, m: [({"mtp": False}, "mtp=off")]):
        return T.plan_steps(st={})


class TestTunePlan(unittest.TestCase):
    def test_qwen4_needs_both_sizes_says_what_to_download_then_runs_and_shows_its_pick(self):
        p = plan([Q4])
        q = next(s for s in p["steps"] if s["id"] == "qwen4")
        self.assertEqual(q["state"], "needs-download")
        self.assertIn(L.POLY[Q3]["size"], q["why"])
        q = next(s for s in plan([Q4, Q3])["steps"] if s["id"] == "qwen4")
        self.assertEqual((q["state"], q["args"], q["redo"]), ("todo", ["--qwen4"], ["--redo"]))
        self.assertGreaterEqual(q["bound_min"], T.SEARCH_BUDGET_MIN)
        q = next(s for s in plan([Q4, Q3], pick={"pick": Q4, "why": "it holds more context"})["steps"] if s["id"] == "qwen4")
        self.assertEqual(q["state"], "done")
        self.assertEqual(q["result"], f"{L.POLY[Q4]['size']} recommended: it holds more context")

    def test_the_context_search_todo_then_resumable_then_done_with_what_it_found(self):
        steps = {s["id"]: s for s in plan([INK])["steps"]}
        c = steps[f"context:{INK}"]
        self.assertEqual((c["state"], c["args"], c["bound_min"]), ("todo", ["--max-context", "--auto", INK], T.SEARCH_BUDGET_MIN))
        rec = {f"{INK}|{KEY}": {"search": {"lo": 196608, "hi": None, "done": False}}}
        c = {s["id"]: s for s in plan([INK], tuned=rec)["steps"]}[f"context:{INK}"]
        self.assertEqual(c["state"], "resume")
        self.assertIn("196,608 tokens hold", c["result"])
        rec = {f"{INK}|{KEY}": {"search": {"lo": 262144, "hi": 327680, "done": True}}}
        c = {s["id"]: s for s in plan([INK], tuned=rec)["steps"]}[f"context:{INK}"]
        self.assertEqual((c["state"], c["result"]), ("done", "262,144 tokens hold; 327,680 does not"))

    def test_no_arena_step_yet(self):
        # Kyle 12-08: the experts' RAM is to be sized from what is free at each start; --arena is mirrored once that lands
        p = plan([INK, Q4, Q3])
        self.assertFalse([x for x in p["steps"] if x["id"].startswith("arena") or "--arena" in x["args"]])
        self.assertNotIn("--arena", T.PLAN_ARGS)

    def test_the_saved_configs_and_a_llama_model_fit_and_speed(self):
        cfgs = [{"id": "fastest", "name": "Fastest", "model": INK, "ctx": 131072}]
        s = {x["id"]: x for x in plan([INK, DENSE], configs=cfgs)["steps"]}
        self.assertEqual((s["configs"]["state"], s["configs"]["args"]), ("todo", ["--configs"]))
        s = {x["id"]: x for x in plan([INK, DENSE], configs=cfgs, checks={f"{INK}|ctx=131072": {"ok": True}})["steps"]}
        self.assertEqual((s["configs"]["state"], s["configs"]["result"]), ("done", "1 of 1 engine setting(s) measured"))
        d = s[f"speed:{DENSE}"]
        self.assertEqual((d["state"], d["args"], d["redo"]), ("todo", ["--auto", "--speed", DENSE], ["--redo"]))
        rec = {f"{DENSE}|mtp=off": {"suggested": 65536, "speed": {"4096": {"reading": 900, "writing": 31.5}, "32768": {"writing": 20.0}}}}
        d = {x["id"]: x for x in plan([DENSE], tuned=rec)["steps"]}[f"speed:{DENSE}"]
        self.assertEqual((d["state"], d["result"]), ("done", "65,536 tokens fit; writes 31.5 tokens/s"))
        self.assertEqual(plan([DENSE])["steps"][1]["state"], "needs-download", "no saved config's model here")

    def test_the_startup_offer_and_only_known_arguments(self):
        m = {"name": INK}
        p = plan([INK, Q4, Q3], untuned=[(m, KEY, 7)])
        self.assertEqual(p["offer"], {"models": [{"model": INK, "label": f"{L.POLY[INK]['family']} {L.POLY[INK]['size']}", "setting": L.setting_label(KEY), "minutes": 7}],
                                      "minutes": 7, "args": ["--auto", INK]}, "the offer names the model as a person reads it, the file as the tool takes it")
        self.assertIsNone(plan([INK])["offer"])
        for s in p["steps"]:
            for a in s["args"] + s["redo"]:
                self.assertTrue(a in T.PLAN_ARGS or a in (INK, Q4, Q3), a)

    def test_without_polystrata_its_steps_say_why(self):
        s = {x["id"]: x for x in plan([INK, Q4, Q3], poly=False)["steps"]}
        for k in ("qwen4", "configs", f"context:{INK}"):
            self.assertEqual(s[k]["state"], "unavailable", k)
            self.assertIn("PolyStrata", s[k]["why"]); self.assertNotIn("bash", s[k]["why"])   # 12-08: the dashboard's button, no command

    def test_plan_prints_one_json_line_and_main_routes_it(self):
        with mock.patch.object(T, "plan_steps", lambda: {"steps": [], "offer": None}), mock.patch("builtins.print") as pr:
            self.assertEqual(T.plan_main(), 0)
        self.assertEqual(json.loads(pr.call_args[0][0]), {"steps": [], "offer": None})
        src = open(os.path.join(KIT, "llm-tune.py")).read()
        self.assertIn('if "--plan" in sys.argv: return plan_main()', src)

    def test_auto_takes_speed_and_redo_for_the_dashboards_steps(self):
        src = open(os.path.join(KIT, "llm-tune.py")).read()
        self.assertIn('"both" if "--speed" in sys.argv else "fit", "--redo" in sys.argv', src)


if __name__ == "__main__":
    unittest.main()


class TestSearchKeptWhenStopped(unittest.TestCase):
    """The dashboard's Stop (SIGTERM: llm-tune stops its server and exits) or the laptop turning off in the middle of a
    largest-context search: what held and what did not so far is kept (search-progress.json, beside tuned.json, which
    only ever gets whole records), and the next run goes on from there (12-08)."""

    def setUp(self):
        import tempfile
        self.dir = tempfile.mkdtemp()
        self.p = mock.patch.object(T, "SEARCH_PROGRESS", os.path.join(self.dir, "search-progress.json")); self.p.start()
        self.addCleanup(self.p.stop)

    def test_the_search_reports_after_each_attempt(self):
        seen = []
        hold = lambda model, c, ctx, logdir, cal, after: {"ok": ctx <= 200000, "ctx": ctx, "error": None if ctx <= 200000 else "out of memory",
                                                          "steps": [{"pp": 900, "n": ctx, "wall_s": 60, "tg": 30}]}
        with mock.patch.object(T, "poly_hold", hold), mock.patch.object(T, "poly_native", lambda m: 262144), \
             mock.patch.object(L, "poly_tune_minutes", lambda ctx: 1), mock.patch.object(L, "meminfo", lambda: {}), mock.patch("builtins.print"):
            T.poly_search({"name": INK}, {}, self.dir, start=131072, progress=lambda s: seen.append((s["lo"], s["hi"], s["done"])))
        self.assertEqual(seen[:2], [(131072, None, False), (131072, 262144, False)], "kept after every attempt, before the search ends")
        self.assertTrue(all(lo and not done for lo, hi, done in seen))

    def test_a_stopped_search_goes_on_from_what_was_kept_and_is_cleared_once_saved(self):
        key = f"{INK}|{KEY}"
        T.save_progress(key, {"done": False, "lo": 196608, "hi": 262144, "native": 262144, "minutes": 40})
        got, saved = {}, {}
        def search(model, c, logdir, **kw):
            got.update(kw)
            kw["progress"]({"done": False, "lo": 229376, "hi": 262144, "native": 262144, "budget_min": 120, "minutes": 5})
            got["kept"] = T.load_progress().get(key)      # on disk while the search runs: a Stop now keeps it
            return 229376, [{"ok": True, "ctx": 229376, "steps": [{"pp": 900, "n": 229376, "wall_s": 60, "tg": 30}]}], "", \
                {"done": True, "lo": 229376, "hi": 245760, "native": 262144, "minutes": 9}
        c = {"mtp": False, "small_card": False, "kv": "q8_0", "search": True}
        with mock.patch.object(T, "load_tuned", lambda: {}), mock.patch.object(T, "poly_search", search), \
             mock.patch.object(T, "poly_needs", lambda *a, **k: (True, False)), mock.patch.object(T, "poly_ladder", lambda m, c: [262144]), \
             mock.patch.object(L, "meminfo", lambda: {}), mock.patch.object(T, "save", lambda k, r: saved.update({k: r})), \
             mock.patch.object(L, "LOG_DIR", self.dir), mock.patch("builtins.print"):
            T.poly_tune_one({"name": INK}, c, KEY, "GPU", what="fit")
        self.assertEqual((got["known_lo"], got["known_hi"]), (196608, 262144), "went on from the stopped search")
        self.assertEqual((got["kept"]["lo"], got["kept"]["minutes"]), (229376, 45), "kept with the earlier minutes added")
        self.assertEqual(saved[key]["search"]["minutes"], 49)
        self.assertNotIn(key, T.load_progress(), "cleared once the whole record is saved")

    def test_the_plan_shows_a_stopped_search_as_resumable(self):
        T.save_progress(f"{INK}|{KEY}", {"done": False, "lo": 196608, "hi": None, "native": 1048576, "minutes": 12})
        c = {s["id"]: s for s in plan([INK])["steps"]}[f"context:{INK}"]
        self.assertEqual((c["state"], c["result"]), ("resume", "196,608 tokens hold; it goes on above 196,608"))


class TestSpeedOnlyKeepsAStoppedSearch(unittest.TestCase):
    def test_a_speed_test_does_not_clear_a_stopped_searchs_progress(self):
        import tempfile
        d = tempfile.mkdtemp()
        key = f"{INK}|{KEY}"
        old = {"engine": "polystrata", "suggested": 131072, "max_ctx": 131072, "speed": None, "search": {"lo": 131072, "done": False}}
        with mock.patch.object(T, "SEARCH_PROGRESS", os.path.join(d, "p.json")), mock.patch.object(T, "load_tuned", lambda: {key: old}), \
             mock.patch.object(T, "poly_needs", lambda *a, **k: (False, True)), mock.patch.object(T, "poly_ladder", lambda m, c: [262144]), \
             mock.patch.object(T, "poly_start", lambda *a: (None, "no room")), mock.patch.object(T, "stop", lambda: None), \
             mock.patch.object(L, "meminfo", lambda: {}), mock.patch.object(T, "save", lambda k, r: None), \
             mock.patch.object(L, "LOG_DIR", d), mock.patch("builtins.print"):
            T.save_progress(key, {"done": False, "lo": 196608, "hi": None, "minutes": 30})
            T.poly_tune_one({"name": INK}, {"mtp": False, "small_card": False, "kv": "q8_0"}, KEY, "GPU", what="speed")
            self.assertEqual(T.load_progress()[key]["lo"], 196608)
