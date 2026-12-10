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
V13_SHA = "49c05b46b95c83ba0a547c978b715ac2976a9efb76a4573c4399f118e1d5be38"   # the v1.3 prompt text (the lab's sysprompts/v1-3.md; release v0.4.3-2)
V13B_SHA = "baaa2479874ce99bc39480f5ccf92775b869c7666ec4d92d2e056f35f2db2669"  # the v1.3b prompt text the lab runs (its sysprompts/v1-3b.md; release v0.4.4)
MIB = 2**20


# The task driver, system-prompt.js and the v1.3 text are no copies in this kit (Kyle 12-02): kit.json names the driver's
# GitHub release (v0.4.4c) by URL and sha256, and the launcher keeps the downloads in ~/.config/llm-launch/plugins/. For
# the tests, the launcher's download folder is a scratch one, filled from a local copy of the release's files: the folder
# KIT_RELEASE_DIR names (the release's files under their asset or kept names), else the launcher's own kept downloads
# (llm-launch --fetch-plugins makes them), each checked against kit.json's sha256. Nothing is downloaded; the tests that
# run those files skip when they are not here.
def _downloads():
    """[(save_as, url, sha256)] for every file kit.json has the launcher download."""
    with open(os.path.join(KIT, "kit.json")) as f: k = json.load(f)
    out = []
    for s in k["setups"]:
        for p in s["plugins"]:
            for e in ([p] if p.get("url") else []) + list(p.get("with") or []):
                out.append((e.get("save_as") or os.path.basename(e["url"]), e["url"], e["sha256"]))
    return out


def _stage_release():
    import hashlib
    kept = L.PLUGIN_DIR
    L.PLUGIN_DIR = tempfile.mkdtemp(prefix="kit-tests-plugins-")         # never the real one
    have = 0
    for name, url, sha in _downloads():
        for d in (os.environ.get("KIT_RELEASE_DIR"), kept):
            for n in (name, os.path.basename(url)):
                f = os.path.join(d, n) if d else None
                if f and os.path.isfile(f) and hashlib.sha256(open(f, "rb").read()).hexdigest() == sha:
                    shutil.copy(f, os.path.join(L.PLUGIN_DIR, name)); have += 1; break
            else: continue
            break
    return have == len(_downloads())


RELEASE = _stage_release()
REAL_FETCHED = L._fetched                                                 # (the download tests use it, with a stand-in network)
if not RELEASE: L._fetched = lambda e, label, quiet=False: None          # the tests download nothing
NEED_RELEASE = unittest.skipUnless(RELEASE, "the task driver's release files are not here: run llm-launch --fetch-plugins once, "
                                            "or set KIT_RELEASE_DIR to a folder with them")
DRIVER_JS = os.path.join(L.PLUGIN_DIR, "opencode-task-driver-0.4.4c.js")
SP_JS = os.path.join(L.PLUGIN_DIR, "system-prompt-0.4.4c.js")
V13B_MD = os.path.join(L.PLUGIN_DIR, "v1-3b.md")
DRIVER_URL = "https://github.com/kylebakerio/opencode-task-driver/releases/download/v0.4.4c/opencode-task-driver.js"
NEED_RELEASE_WHY = "the task driver's release files are not here: run llm-launch --fetch-plugins once, or set KIT_RELEASE_DIR"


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


class TestDownloads(unittest.TestCase):
    def test_every_download_is_pinned_and_checked(self):
        for d in L.DOWNLOADS:
            self.assertRegex(d["rev"], r"^[0-9a-f]{40}$", d["label"])
            for name, size, sha in d["files"]:
                self.assertRegex(sha, r"^[0-9a-f]{64}$", name)
                if d.get("kind") != "dir": self.assertGreater(size, 10**8, name)
        names = [d["files"][0][0] for d in L.DOWNLOADS]
        for f in ("Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0-mtp.gguf",):
            self.assertIn(f, names); self.assertIn(f, L.RECOMMENDED)
        for f in ("gemma-4-26B-A4B-it-UD-IQ4_XS.gguf", "Qwen_Qwen3.6-35B-A3B-IQ3_XXS.gguf", "Ornith-1.5-35B-A3B-IQ3_XXS.gguf"):
            self.assertNotIn(f, names); self.assertNotIn(f, L.RECOMMENDED)    # Kyle 11-27: no MoE model on llama.cpp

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
    """check-kit.py accepts the one tested plugin set (Kyle 11-28: no lighter setup any more) and refuses every other
    combination: no compaction-anchor (the task driver has its own compaction anchor), always a task driver, never a
    second setup or a question offering one."""
    SP = {"file": "plugins/system-prompt.js", "options": {"file": "{kit}/prompts/v1-3.md"}}
    SP_CONT = {"file": "plugins/system-prompt.js", "options": {"file": "{kit}/prompts/v1-3.md", "continueText": "Continue with the task."}}
    TD = {"file": "plugins/opencode-task-driver-0.4.3-2.js", "options": {"mode": "focus"}}
    A = {"file": "plugins/compaction-anchor.js", "options": {"parts": ["checklist", "reinsert"]}}

    def bad(self, *plugins):
        out = []; C.check_setup({"id": "x", "plugins": list(plugins)}, out); return out

    def test_any_task_driver_build_counts_as_the_driver(self):
        for f in ("plugins/opencode-task-driver-0.4.1.js", "plugins/opencode-task-driver-0.4.2-2.js", "plugins/opencode-task-driver-0.4.3-2.js"):
            self.assertEqual(self.bad(self.SP, dict(self.TD, file=f)), [], f)
            self.assertEqual(C.kind({"file": f}), "task-driver")

    def test_the_tested_set_passes(self):
        self.assertEqual(self.bad(self.SP, self.TD), [])

    def test_other_combinations_are_refused(self):
        for combo in [(self.SP_CONT, self.TD), (self.A, self.SP, self.TD), (self.A, self.TD), (self.A, self.SP_CONT), (self.A, self.SP),
                      (self.SP, self.SP, self.TD), (dict(self.TD, options={"mode": "tasks"}), self.SP), (self.SP, self.TD, {"file": "plugins/something-else.js"}),
                      ({"file": "plugins/compaction-anchor.js"}, self.SP, self.TD)]:
            self.assertTrue(self.bad(*combo), [p.get("file") for p in combo])

    def test_the_compaction_plugin_is_not_part_of_the_kit(self):
        out = self.bad(self.A, self.SP, self.TD)
        self.assertTrue(any("no tested setup used" in x for x in out), out)
        self.assertEqual(C.kind(self.A), "other")
        self.assertFalse(os.path.exists(os.path.join(KIT, "plugins", "compaction-anchor.js")))
        self.assertFalse(os.path.exists(os.path.join(KIT, "prompts", "v1-2.md")))
        with open(os.path.join(KIT, "check-kit.py")) as f: self.assertNotIn("compaction-anchor", f.read())

    def test_this_kit_passes(self):
        with open(os.path.join(KIT, "kit.json")) as f: self.assertEqual(C.check(json.load(f)), [])

    def test_a_setup_without_a_task_driver_is_refused(self):
        """Kyle 11-26: every session has a keeper of the request (now always the task driver). Without one, a long
        session can lose the request to a summary (a model asked for the bug texts back after 14 summaries)."""
        for combo in [(self.SP_CONT,), (self.SP,), (), (self.A, self.SP_CONT)]:
            out = self.bad(*combo)
            self.assertTrue(any("needs a task driver" in x for x in out), (combo, out))

    def test_one_setup_and_no_question_offering_another(self):
        """Kyle 11-28: "we dont need to offer a lighter mode anymore. remove any question that offers it." """
        k = kit_json()
        self.assertEqual(C.check(k), [])
        two = json.loads(json.dumps(k)); two["setups"].append(dict(two["setups"][0], id="other", default=False, name="other"))
        self.assertTrue(any("exactly one setup" in x for x in C.check(two)), C.check(two))
        ask = json.loads(json.dumps(k)); ask["setups"][0]["ask"] = "Use the task driver?"
        self.assertTrue(any("'ask'" in x for x in C.check(ask)), C.check(ask))
        per = dict(k, model_setups=[{"prefix": "Inkling-2-Mini", "setup": "task-driver"}])
        self.assertTrue(any("model_setups" in x for x in C.check(per)), C.check(per))


class TestNeutralWording(unittest.TestCase):
    """The repo is public: no tracked file says anything about the people involved, not even a third-person pronoun; the
    text says "this laptop", "the user" or a name the repo already carries."""
    WORDS = re.compile(r"\b(he|him|his|himself|she|her|hers|herself)\b", re.I)

    def test_no_tracked_file_uses_a_personal_pronoun(self):
        r = subprocess.run(["git", "-C", KIT, "ls-files"], capture_output=True, text=True)
        files = r.stdout.split() if r.returncode == 0 and r.stdout.strip() else \
            [os.path.relpath(os.path.join(d, f), KIT) for d, _, fs in os.walk(KIT) if ".git" not in d for f in fs]
        hits = []
        for f in files:
            try:
                with open(os.path.join(KIT, f), encoding="utf-8") as fh: text = fh.read()
            except (OSError, UnicodeDecodeError): continue
            if f == "tests/test_kit.py": text = text.replace(self.WORDS.pattern, "")
            hits += [f"{f}:{i}" for i, line in enumerate(text.split("\n"), 1) if self.WORDS.search(line)]
        self.assertEqual(hits, [])

    def test_the_laptop_section_and_its_references_match(self):
        with open(os.path.join(KIT, "README.md")) as f: text = f.read()
        self.assertIn("**On this laptop** (measured with `llm-tune`", text)
        self.assertEqual(text.count("(see *On this laptop*"), 2)


class TestCheckKitDriverModes(unittest.TestCase):
    """A setup may give its task driver per interaction mode (kit.json "modes" on a driver entry). Every mode then gets
    exactly one driver, and each mode's plugin list passes the same rules as a setup."""
    IM = {"name": "im", "file": "plugins/interaction-mode.js", "untested": True, "options": {"default": "autonomous"}}
    D41 = {"file": "plugins/opencode-task-driver-0.4.1.js", "modes": ["autonomous"], "options": {"mode": "focus"}}
    D42 = {"file": "plugins/opencode-task-driver-0.4.2.js", "modes": ["plan-first", "interactive"],
           "options": {"mode": "focus", "doneNotes": False, "notesAnyTask": False, "startGate": False, "leanTools": False, "typedFirstMessage": False}}

    def setUp(self):
        self.SP = {"file": "plugins/system-prompt.js", "options": {"file": "{kit}/prompts/v1-3.md"}}

    def bad(self, *plugins):
        out = []; C.check_setup({"id": "x", "plugins": list(plugins)}, out); return out

    def test_one_driver_per_mode_passes(self):
        self.assertEqual(self.bad(self.SP, self.D41, self.D42, self.IM), [])

    def test_a_mode_without_a_driver_or_with_two_is_refused(self):
        out = self.bad(self.SP, self.D41, self.IM)                                     # plan-first / interactive: no driver
        self.assertTrue(any("plan-first" in x and "needs a task driver" in x for x in out), out)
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
        cont = dict(self.SP, options={"file": "{kit}/prompts/v1-3.md", "continueText": "Continue with the task."})
        out = self.bad(cont, self.D41, self.D42, self.IM)                             # two takers of the turn after a summary
        self.assertTrue(any("would both replace the turn after a summary" in x and "interactive" in x for x in out), out)
        out = self.bad(self.SP, self.D41, dict(self.D42, options={"mode": "tasks"}), self.IM)
        self.assertTrue(any("focus mode only" in x and "interactive" in x for x in out), out)


class TestKeeperPlugins(unittest.TestCase):
    """The launcher never starts a session without the task driver: if the setup's driver (for this mode) cannot be
    loaded, it stops before starting anything; there is no other setup to fall back to (Kyle 11-28)."""
    KIT_JSON = {"setups": [
        {"id": "task-driver", "name": "td", "default": True, "plugins": [
            {"name": "sp", "file": "plugins/system-prompt.js"},
            {"name": "driver", "file": "plugins/opencode-task-driver-0.4.1.js", "modes": ["autonomous"]},
            {"name": "driver for answers", "file": "plugins/opencode-task-driver-0.4.2.js", "modes": ["plan-first", "interactive"]}]}]}

    def run_with(self, missing, mode=None):
        have = lambda p, quiet=False: None if p["file"] in missing else "/x/" + p["file"]
        with mock.patch.object(L, "plugin_path", have), mock.patch("builtins.print"):
            return L.usable_setup("task-driver", self.KIT_JSON, mode)

    def test_the_setup_is_kept_when_its_driver_loads(self):
        self.assertEqual(self.run_with(set()), "task-driver")
        self.assertEqual(self.run_with({"plugins/system-prompt.js"}), "task-driver")   # the prompt alone may be missing

    def test_a_missing_driver_stops_before_a_session(self):
        with self.assertRaises(SystemExit) as e:
            self.run_with({"plugins/opencode-task-driver-0.4.1.js"})
        self.assertIn("task driver cannot be loaded", str(e.exception))
        self.assertNotIn("compaction", str(e.exception))

    def test_only_the_driver_of_the_sessions_mode_counts(self):
        miss = {"plugins/opencode-task-driver-0.4.2.js"}
        self.assertEqual(self.run_with(miss, "autonomous"), "task-driver")
        with self.assertRaises(SystemExit): self.run_with(miss, "interactive")
        self.assertEqual(self.run_with({"plugins/opencode-task-driver-0.4.1.js"}, "plan-first"), "task-driver")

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
    """The interaction-mode plugin rides along in the tested set, after the system prompt it edits, only with its
    "untested" marker and the tested mode (autonomous) as its default; it never stands in for the task driver, and
    other plugins stay refused."""
    SP, SP_CONT, TD, A = TestCheckKit.SP, TestCheckKit.SP_CONT, TestCheckKit.TD, TestCheckKit.A
    IM = {"name": "im", "file": "plugins/interaction-mode.js", "untested": True, "options": {"default": "autonomous"}}

    def bad(self, *plugins):
        out = []; C.check_setup({"id": "x", "plugins": list(plugins)}, out); return out

    def test_the_tested_set_passes_with_it(self):
        self.assertEqual(self.bad(self.SP, self.TD, self.IM), [])

    def test_it_needs_the_untested_marker_and_autonomous_as_default(self):
        for im in (dict(self.IM, untested=None), {k: v for k, v in self.IM.items() if k != "untested"}, dict(self.IM, untested="yes"),
                   dict(self.IM, options={"default": "interactive"}), dict(self.IM, options={"default": "plan-first"}), dict(self.IM, options={})):
            self.assertTrue(self.bad(self.SP, self.TD, im), im)

    def test_it_comes_after_a_prompt_with_a_questions_section(self):
        out = self.bad(self.IM, self.SP, self.TD)
        self.assertTrue(any("after system-prompt.js" in x for x in out), out)
        v11 = dict(self.SP, options={"file": "{kit}/prompts/v1-1.md"})                 # no Questions section
        out = self.bad(v11, self.TD, self.IM)
        self.assertTrue(any("Questions" in x for x in out), out)

    def test_the_old_bad_combinations_stay_refused_with_it(self):
        for combo in [(self.SP_CONT, self.TD), (self.A, self.SP, self.TD), (self.A, self.SP_CONT), (dict(self.TD, options={"mode": "tasks"}), self.SP),
                      (self.SP, self.TD, {"file": "plugins/something-else.js"}), (self.SP, self.TD, self.IM)]:
            self.assertTrue(self.bad(*combo, self.IM), [p.get("file") for p in combo])

    def test_it_is_not_a_task_driver(self):
        for combo in [(self.IM,), (self.SP_CONT, self.IM), (self.SP, self.IM)]:
            out = self.bad(*combo)
            self.assertTrue(any("needs a task driver" in x for x in out), (combo, out))

    def test_the_untested_marker_does_not_let_other_plugins_in(self):
        out = self.bad(self.SP, self.TD, {"name": "x", "file": "plugins/something-else.js", "untested": True, "options": {"default": "autonomous"}})
        self.assertTrue(any("no tested setup used" in x for x in out), out)

    def test_the_kit_runs_the_tested_prompt_text_with_the_plugin_last(self):
        """v1.3 with the task driver (Kyle 11-28: as the lab runs it now); v1.2 is gone with the lighter setup. Since 12-02
        the prompt and system-prompt.js come from the driver's release, beside it (no copies in this kit)."""
        with open(os.path.join(KIT, "kit.json")) as f: kit = json.load(f)
        self.assertEqual(len(kit["setups"]), 1)
        rel = "https://github.com/kylebakerio/opencode-task-driver/releases/download/v0.4.4c/"
        for s in kit["setups"]:
            sp = [p for p in s["plugins"] if C.kind(p) == "system-prompt"]
            self.assertEqual((sp[0]["url"], sp[0]["save_as"], sp[0]["sha256"]),
                             (rel + "system-prompt.js", "system-prompt-0.4.4c.js", "cade1bb37241b67de1efb8dad990c9fd507f1c9b7a8ec67a9473a4842db73790"))
            self.assertEqual((sp[0]["options"]["file"], sp[0]["prompt_sha256"]), ("{plugins}/v1-3b.md", V13B_SHA), s["id"])
            self.assertEqual(sp[0]["with"], [{"url": rel + "v1-3b.md", "save_as": "v1-3b.md", "sha256": V13B_SHA}])
            im = [p for p in s["plugins"] if p.get("file") == "plugins/interaction-mode.js"]
            self.assertEqual(len(im), 1, s["id"])
            self.assertEqual((im[0]["untested"], im[0]["options"]), (True, {"default": "autonomous"}))
            self.assertIs(s["plugins"][-1], im[0])      # last: after the prompt it edits and the task driver's planning block
        self.assertFalse(os.path.exists(os.path.join(KIT, "prompts", "v1-3.md")) or os.path.exists(os.path.join(KIT, "prompts", "v1-3b.md")))
        self.assertFalse(os.path.exists(os.path.join(KIT, "plugins", "system-prompt.js")))
        if RELEASE:
            import hashlib
            with open(V13B_MD, "rb") as f: self.assertEqual(hashlib.sha256(f.read()).hexdigest(), V13B_SHA)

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
            real = next(p for p in json.load(f)["setups"][0]["plugins"] if p.get("file") == "plugins/interaction-mode.js")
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
            # the lab's fit inside the 11-27 calibrated 8 GB cap: 43,008 with MTP off (measured); with it on, the head's
            # measured 290 MiB less at the measured 17.4 KiB per token (estimated until measured in the cap)
            r = L.EXL3_RECOMMENDED[m["exl3"]["sig"]]
            self.assertEqual((r["ctx"], r["ctx8"], r["estimated"]), ({"mtp_off": 43008, "mtp_on": 25600}, {"mtp_off": 22528, "mtp_on": 13312}, ["mtp_on"]))
            self.assertIs(r["mtp_default"], False)                          # Kyle 11-28: off by default (slower prompt, a smaller context)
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
        # 1.75 bpw: MTP off by default (Kyle 11-28), at its full context; on is the option, at the context beside the head
        m = {"name": "y", "exl3": {"sig": "model-00001-of-00002.safetensors:8587658013", "bits": 1.75, "mtp": True, "native": 262144}}
        asked = []
        with mock.patch.object(L, "yes", lambda q, default=True: asked.append((q, default)) or default), mock.patch.object(L, "ask", lambda q, default=None: default):
            c = L.choose_exl3({}, m)
            self.assertEqual(([d for q, d in asked], c["mtp"], c["ctx"]), ([False], False, 43008))
            self.assertIn("105.4 vs 103.2 s", asked[0][0]); self.assertIn("25,600", asked[0][0])
            c = L.choose_exl3({"models": {"y": {"draft": True}}}, m)               # turned on: its own lower context
            self.assertEqual((c["mtp"], c["ctx"]), (True, 25600))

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
        self.assertEqual([d for q, d in asked if "MTP" in q], [False])                   # asked; its 1.3 GB head leaves too little room
        k_on = L.setting_key(m["name"], True, False)
        c, asked = self.run_choose(m, {f"{m['name']}|{k_on}": {"max_ctx": 20480, "suggested": 18432}})
        self.assertEqual([d for q, d in asked if "MTP" in q], [True])                    # llm-tune found MTP on fits here: on, as before
        self.assertTrue(c["mtp"])
        m = self.model(self.t, "Qwen3.8-27B-UD-IQ1_M.gguf")                              # its head does not fit beside it: not offered
        c, asked = self.run_choose(m)
        self.assertEqual(([q for q, _ in asked if "MTP" in q], c["mtp"]), ([], False))
        k_on = L.setting_key(m["name"], True, False)                                     # unless llm-tune found it fits on this machine
        c, asked = self.run_choose(m, {f"{m['name']}|{k_on}": {"max_ctx": 9216, "suggested": 8192}})
        self.assertEqual([d for q, d in asked if "MTP" in q], [True])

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
        self.assertEqual([(s["mtp"], k) for s, k in got], [(False, "mtp=off,images=cpu,kv=q8_0"), (True, "mtp=on,images=cpu,kv=q8_0")])   # q8_0 checked at the tested contexts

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
        self.assertIn("tested on 8 GB: up to 84,992 tokens", text); self.assertIn("its MTP head file is there", text)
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
        with open(os.path.join(KIT, "kit.json")) as f: self.assertEqual(json.load(f)["setup_version"], 5)   # 4: the mainline engine step; 5: PolyStrata v0.2.20-poly.12 (12-07)

    def test_the_readme_install_steps_match(self):
        r = self.read("README.md")
        t = f"llama-{self.TAG}-bin-linux-cuda-12.8-x64.tar.gz"
        self.assertIn(f"releases/download/{self.TAG}/{t}", r)
        self.assertIn(f"sha256sum {t}   # {self.SHA['12.8']}", r)
        self.assertIn("PrismML build prism-b12232", r)
        self.assertIn("## What was measured (8 GB, q4_0 K/V cache, PrismML llama.cpp)", r)
        m = r[r.index("## What was measured"):]
        self.assertIn("with prism-b12232", m[:1500]); self.assertIn("prism-b12178", m[:1500])        # each measurement keeps its build


class TestRamSignals(unittest.TestCase):
    def test_majflt_reads_field_12(self):
        with tempfile.NamedTemporaryFile("w", suffix=".stat", delete=False) as f:
            f.write("4242 (llama-server x) S 1 4242 4242 0 -1 4194560 120 0 77 0 5 6 0 0 20 0 9 0 100 200 300\n"); path = f.name
        try: self.assertEqual(T.majflt(4242, path), 77)
        finally: os.remove(path)
        self.assertIsNone(T.majflt(-1, "/nonexistent/stat"))


class TestMtpFallback(unittest.TestCase):
    """MTP stays on by default where it costs little context (Bonsai 2 9B's MTP file); when the fit test finds MTP on does
    not fit on this machine (the GPU or system RAM), it measures MTP off right after, and the launcher then suggests MTP off."""
    QWEN = "Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf"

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
        with mock.patch.object(T, "TUNED", self.tuned), mock.patch.object(T, "tune_one", self.fake_tune(calls, False)), mock.patch("builtins.print"):
            T.run_todo("srv", [(self.m, self.s_on, self.k_on)], "0", "gpu", "fit", True)
        self.assertEqual(calls[:2], [self.k_on, self.k_off])
        self.assertEqual(calls[2:], [self.k_off + ",kv=q8_0"])            # then q8_0 checked at what MTP off holds

    def test_no_fallback_when_mtp_on_fits_or_off_is_queued(self):
        calls = []
        with mock.patch.object(T, "TUNED", self.tuned), mock.patch.object(T, "tune_one", self.fake_tune(calls, True)), mock.patch("builtins.print"):
            T.run_todo("srv", [(self.m, self.s_on, self.k_on)], "0", "gpu", "fit", True)
        self.assertEqual([k for k in calls if "kv=" not in k], [self.k_on])
        calls = []
        with mock.patch.object(T, "TUNED", self.tuned), mock.patch.object(T, "tune_one", self.fake_tune(calls, False)), mock.patch("builtins.print"):
            T.run_todo("srv", [(self.m, self.s_on, self.k_on), (self.m, dict(self.s_on, mtp=False), self.k_off)], "0", "gpu", "fit", True)
        self.assertEqual([k for k in calls if "kv=" not in k], [self.k_on, self.k_off])     # measured once, in its own place

    def test_launcher_defaults_mtp_on_and_falls_back_to_off_from_the_fit(self):
        """Ornith 1.5 9B (MTP on by default, not measured); Bonsai 2 9B's MTP file is off by default since 11-28."""
        self.QWEN = "Ornith-1.5-9B-Q4_K_M.gguf"; self.m = dict(self.m, name=self.QWEN, path="/x/" + self.QWEN)
        tuned = {}
        asked = []
        def run():
            with mock.patch.object(L, "gguf_meta", lambda p, *a: {"nextn_predict_layers": 1, "context_length": 262144}), \
                 mock.patch.object(L, "projector_for", lambda m: None), mock.patch.object(L, "load_tuned", lambda: tuned), \
                 mock.patch.object(L, "ram_check", lambda *a, **k: {"need": 10000, "avail": 14000, "short": 0}), \
                 mock.patch.object(L, "yes", lambda q, default=True: (asked.append(default) if "MTP" in q else None) or default), \
                 mock.patch("builtins.print"):
                return L.choose({}, self.m, ask_ctx=False)
        c = run()
        self.assertTrue(c["mtp"])                                         # nothing measured here: MTP on (the tested default)
        k_on, k_off = (L.setting_key(self.QWEN, m, False) for m in (True, False))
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
        self.assertEqual(c["kv"], "q8_0")                                 # llm-tune checks q8_0 first
        self.assertIn("--cache-type-k q8_0", " ".join(L.server_argv("llama-server", m, 88064, False, 3, None, False, 8080, kv=c["kv"])))



class TestKvRule(unittest.TestCase):
    """Kyle 11-27: never an f16 K/V cache; q8_0 by default, q4_0 only where q8_0 does not hold the context the kit gives
    the model. Dense models: the type follows the context (no question); llm-tune checks q8_0 once at that context."""
    B27, B9, B9M = "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf", "Ternary-Bonsai-2-9B-PTQ1_0.gguf", "Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf"

    def test_the_type_follows_the_context(self):
        self.assertEqual(L.kv_for_context(self.B27, False, 97280, 97280), "q4_0")      # q8_0 cannot hold the tested 97k
        lim, src = L.q8_limit(self.B27, False, 97280)
        self.assertEqual(src, "estimated"); self.assertTrue(40000 <= lim < 97280, lim)
        self.assertEqual(L.kv_for_context(self.B27, False, 40960, 97280), "q8_0")      # a smaller context typed in: q8_0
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
        self.assertEqual((c["ctx"], c["kv"], c["key"]), (97280, "q4_0", "mtp=off,images=cpu"))      # the tested key, as before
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
                self.assertEqual([(s["kv"], s["check_at"], k) for s, k in got], [("q8_0", 97280, "mtp=off,images=cpu,kv=q8_0")])
                calls = []
                def fake_tune(server, mm, ss, k, idx, gname, what, redo):
                    calls.append((k, ss.get("check_at")))
                    rec = {"max_ctx": 0, "suggested": 0, "checked": ss["check_at"]} if ss.get("kv") else {"max_ctx": 90112, "suggested": 88064}
                    T.save(f"{mm['name']}|{k}", rec); return rec
                with mock.patch.object(T, "tune_one", fake_tune), mock.patch("builtins.print"):
                    T.run_todo("srv", [(m, *got[0])], "0", "gpu", "fit", False)
                self.assertEqual(calls, [("mtp=off,images=cpu,kv=q8_0", 97280), ("mtp=off,images=cpu", None)])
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

    def test_tabby_and_lmdash_profiles(self):
        m = {"path": "/m/turboderp__Qwen3.8-27B-exl3__SCP_1.75bpw/", "name": "x", "exl3": {"sig": "model-00001-of-00002.safetensors:8587658013"}}
        for mode in ("8,8", "4,4"):
            c = L.exl3_config(m, 20480, True, 2, mode, 8081)
            self.assertEqual((c["model"]["cache_mode"], c["draft_model"]["draft_cache_mode"]), (mode, mode))
        asked = []
        with mock.patch.object(L, "yes", lambda q, default=True: True), mock.patch("builtins.print"):
            for ctx, want in (("12k", "8,8"), ("16k", "4,4"), ("", "4,4")):   # MTP on: 8,8 holds about 13k (estimated)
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
                         {"bonsai2.5-27b-mtp-50k": ("q4_0", "q4_0"), "bonsai2.5-27b-97k": ("q4_0", "q4_0"), "bonsai2-9b-262k": ("q8_0", "q8_0")})
        self.assertIn("-ctkd q4_0 -ctvd q4_0", profs["bonsai2.5-27b-mtp-50k"]["argString"])
        self.assertEqual({k: (v["temp"], v["topP"], v["topK"], v["minP"], v["presencePenalty"]) for k, v in profs.items()}["bonsai2.5-27b-97k"], (1.0, 0.95, 20, 0.05, 0))


class TestExplicitSampling(unittest.TestCase):
    """Kyle 11-27: sampling is always explicit, at the maker's values, never greedy: every file the kit names gets all five
    values on its command line; any other file gets its GGUF's values, or llama.cpp's defaults written out."""
    FIVE = ("--temp", "--top-p", "--top-k", "--min-p", "--presence-penalty")

    def test_every_model_the_kit_names(self):
        names = set(L.RECOMMENDED) | {d["files"][0][0] for d in L.DOWNLOADS if d.get("kind") != "dir" and d.get("needs") != "polystrata"} | set(L.BEING_TESTED)
        for name in sorted(names):
            a = L.server_argv("llama-server", {"path": "/nonexistent/" + name, "name": name}, 8192, False, 2, None, False, 8080)
            for f in self.FIVE: self.assertIn(f, a, name)
            self.assertEqual(L.sampling_known({"name": name, "path": None}), "kit", name)
            self.assertGreater(float(a[a.index("--temp") + 1]), 0, name)                    # never greedy
        a = L.server_argv("s", {"path": "/x", "name": "Qwen3.8-27B-UD-IQ1_S.gguf"}, 8192, False, 2, None, False, 1)
        self.assertEqual(" ".join(a[a.index("--temp"):a.index("--temp") + 10]), "--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0")

    # general.sampling as read from the headers of the files at the kit's pinned revisions (11-27). min_p / penalty_repeat
    # missing = the file gives none.
    GGUF = {
        "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf": {"temp": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.05},
        "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf": {"temp": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.05},
        "Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0-mtp.gguf": {"temp": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.05},
        **{f"Ternary-Bonsai-2-9B-{q}.gguf": {"temp": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "penalty_repeat": 1.0}
           for q in ("PTQ1_0", "PQ2_0-MTP-Q8_0", "PQ2_0", "Q2_0")},
        "Ornith-1.5-9B-Q4_K_M.gguf": {},
        "Qwen3.8-27B-UD-IQ1_S.gguf": {"temp": 1.0, "top_p": 0.95, "top_k": 20},
        "Qwen3.8-27B-UD-IQ1_M.gguf": {"temp": 1.0, "top_p": 0.95, "top_k": 20},
    }
    # where the kit knowingly differs from the file, and why
    KEEP = {}
    FLAG = {"temp": "--temp", "top_p": "--top-p", "top_k": "--top-k", "min_p": "--min-p", "penalty_repeat": "--repeat-penalty"}

    def test_the_kits_values_are_the_files_own(self):
        """Kyle 11-27: the values the weights or quant provider give; 0 for min-p only where none is given."""
        names = set(L.RECOMMENDED) | {d["files"][0][0] for d in L.DOWNLOADS if d.get("kind") != "dir" and d.get("needs") != "polystrata"} | set(L.BEING_TESTED)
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


class TestPolyStrata(unittest.TestCase):
    """Kyle 11-27: the mixture-of-experts models run on PolyStrata only, at full quality by default: no tail skip, no
    attention requantizing, no BF16 loop controllers (PolyStrata's lossy small-card settings are offered as "faster,
    lower quality, not recommended"), "answer_room": false, an 8-bit K/V cache, the maker's sampling in the config's
    sampling block, drafting only where it was measured faster, the RAM budget as --ram-experts-mib, and the files
    PolyStrata's own installer picks for an 8 GB card and 16 GB of RAM."""
    PICKS = {"Qwen 3.6 35B-A3B": "Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf",                  # (Ornith: obsolete, Kyle 12-08)
             "Gemma 4 26B-A4B": "gemma-4-26B-A4B-it-UD-Q3_K_M.gguf", "Inkling 2 Mini": "Inkling-2-Mini-UD-Q3_K_XL.gguf"}
    # PolyStrata setup.py's HF_REVISIONS at ce7010d6 (Inkling: unsloth's later revision, the same bytes as setup's pin)
    REVS = {"unsloth/Qwen3.6-35B-A3B-MTP-GGUF": "5bc3e238d916f48a861bac2f8a1990a0e9b7e98d", "mudler/Ornith-1.5-35B-A3B-APEX-MTP-GGUF": "4c326713c52d13fdb40983a2a09a46cca8e88739",
            "unsloth/gemma-4-26B-A4B-it-GGUF": "c099eb48e663fd284577b04978a94ffccb261841", "unsloth/Inkling-2-Mini-GGUF": "8078d149286eec7193795413b9e0643da6d11fa1"}
    SHA = {"Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf": "ed7cda7e38985b4fcff76475865135039641d2bfbac3c169df15ca770f37fb0c",
           "Ornith-1.5-35B-A3B-APEX-MTP-I-Mini.gguf": "09c342594abf0cb0cda9e899977956b61e37da79b5e5ffbe77874512dbe78148",
           "gemma-4-26B-A4B-it-UD-Q3_K_M.gguf": "811882f6df81c8ea204a5d382f196d6bd601245091786912d4c70df41cdfa052",
           "Inkling-2-Mini-UD-Q3_K_XL.gguf": "e2d03e8c92ac21cff0e3309b95f40dfd27d1825184f0d2bc09db249797273639"}
    BUDGET_16GB = None

    def setUp(self):
        self.budget = L.suggested_budget_mib(15770)
        self.tmp = tempfile.TemporaryDirectory(); self.t = self.tmp.name
        self.p = [mock.patch.object(L, "POLY_HOME", os.path.join(self.t, "polystrata"))]
        for x in self.p: x.start()

    def tearDown(self):
        for x in self.p: x.stop()
        self.tmp.cleanup()

    def install(self):
        h = L.POLY_HOME
        for f in ("venv/bin/python", "engine/strata-poly", "PolyStrata/terminal/serve/server.py"):
            os.makedirs(os.path.dirname(os.path.join(h, f)), exist_ok=True); open(os.path.join(h, f), "w").close()
        with open(os.path.join(h, "INSTALLED"), "w") as f: f.write(L.POLY_STAMP_PREFIX + " requirements 0123456789abcdef\n")
        with open(os.path.join(h, "lib_dirs.txt"), "w") as f: f.write("/x/nvidia/cu13/lib\n")

    def model(self, name):
        p = write_gguf(os.path.join(self.t, name), {"token_embd.weight": MIB}, {"general.architecture": "qwen35moe", "qwen35moe.context_length": 262144})
        return {"path": p, "name": name, "size": 1, "dir": self.t, "repo": "x"}

    def test_the_downloads_are_setups_pins_and_only_moe_files_run_there(self):
        q4 = lambda n: L.POLY[n]["family"] == L.QWEN4_FAMILY                 # Qwen 4: its own test (TestQwen4First)
        ds = [d for d in L.DOWNLOADS if d.get("needs") == "polystrata" and not L.POLY[d["files"][0][0]].get("experimental") and not q4(d["files"][0][0])]
        self.assertEqual(len(ds), 9)                                          # setup's pins less Ornith's 3 (obsolete, Kyle 12-08)
        for d in ds:
            name, size, sha = d["files"][0]
            self.assertEqual(d["rev"], self.REVS[d["repo"]], name)
            self.assertEqual([f[0] for f in d["files"][1:]], {"gemma": ["MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf"],
                             "Inkli": ["dspark-Inkling-2-Mini-Q8_0.gguf"]}.get(name[:5], []), name)   # the draft model; no image files
            if name.startswith("Inkling"):                                    # PolyStrata's drafter format: its pinned revision
                self.assertEqual(d["files"][1][1:], (402278560, "2ec78510da837e8fc3be54a14757a0c5fbd2d8d9e85a0d92853fafdf674f3773"))
                self.assertEqual(d["remote"]["dspark-Inkling-2-Mini-Q8_0.gguf"], ("ea0c79b2ecd73669e774c8519b79bfabfddbc027", "dspark-Inkling-2-Mini-Q8_0.gguf"))
            if name.startswith("gemma"):
                self.assertEqual(d["files"][1][1:], (461766816, "6326fb9f5e487aa8dcdd313a091e3c67724cb2a666ec3b7d2895b5b26d93ed1b"))
            self.assertIn(name, L.POLY)
            if name in self.SHA: self.assertEqual(sha, self.SHA[name])
        self.assertEqual(sorted(n for n in L.POLY if not L.POLY[n].get("experimental") and not q4(n) and not L.is_obsolete(n)), sorted(d["files"][0][0] for d in ds))
        self.assertFalse([d for d in L.DOWNLOADS if L.is_obsolete(d["files"][0][0])])     # Kyle 12-08: Ornith is obsolete
        for old, new in L.OLD_MOE.items():
            self.assertNotIn(old, [d["files"][0][0] for d in L.DOWNLOADS]); self.assertIn(new, L.POLY)
        self.assertEqual(L.engine_of({"name": "Inkling-2-Mini-UD-Q3_K_XL.gguf"}), "polystrata")
        self.assertIsNone(L.engine_of({"name": "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"}))

    def test_the_budget_picks_setups_sizes_and_marks_the_others(self):
        names = list(L.POLY)
        for fam, pick in self.PICKS.items():
            self.assertTrue(L.poly_fits(pick, self.budget), pick)
            self.assertEqual(L.poly_advice(pick, self.budget, names), "", pick)
            for n in names:
                if L.POLY[n]["family"] != fam or n == pick: continue
                a = L.poly_advice(n, self.budget, names)
                if L.POLY[n]["rank"] < L.POLY[pick]["rank"]: self.assertEqual(a, "smaller and faster, a little less accurate", n)
                else: self.assertIn("read from the SSD", a, n); self.assertTrue(a.startswith("higher quality, slower here"), n)
        self.assertEqual(L.poly_experts_mib(self.budget), self.budget - L.POLY_SERVER_MIB)

    def test_only_the_recommended_size_is_offered_and_only_once_installed(self):
        st = {"ram_budget_mib": self.budget, "offered_downloads": [x.get("subdir") or x["files"][0][0] for x in L.DOWNLOADS if x.get("needs") != "polystrata"]}
        got = []
        with mock.patch.object(L, "missing_files", lambda d, st=None: d["files"]), mock.patch.object(L, "save_state", lambda x: None), \
             mock.patch.object(L, "disk_free", lambda *a: 10**12), mock.patch.object(L, "get_download", lambda d, st=None, ask_first=True: got.append(d["files"][0][0])), \
             mock.patch("builtins.print"):
            L.offer_new_downloads(dict(st, offered_downloads=list(st["offered_downloads"])))
            self.assertEqual(got, [])                                          # PolyStrata not installed: not offered
            self.install()
            L.offer_new_downloads(st)
        self.assertEqual(sorted(got), sorted(list(self.PICKS.values()) + ["Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"]))   # Qwen 4: its recommended size
        self.assertEqual([L.download_advice(d, st)[:12] for d in L.DOWNLOADS if d["files"][0][0] in self.PICKS.values()], ["recommended:"] * 3)

    def test_the_run_config_is_full_quality_with_explicit_sampling(self):
        self.install()
        for name, info in L.POLY.items():
            m = self.model(name)
            c = {"ctx": info["ctx"], "experts_mib": 8000, "small_card": False, "mtp": True, "draft_path": None}
            cfg = L.poly_config(m, c, 8090, "/p/pack", "/p/engine.log")
            a = cfg["args"]
            self.assertNotIn("--tail-skip", a); self.assertNotIn("--attn-requant", a); self.assertNotIn("--loop-bf16", a)
            self.assertEqual(cfg["env"], {"STRATA_ROUTE_TAIL_SKIP": "0"})
            self.assertIs(cfg["answer_room"], False)
            kv = a[a.index("--kv") + 1]
            self.assertEqual(kv, "int8" if name.startswith("gemma") else "q8_0", name)       # 8 bits: never fp16 (nor int8k: fp16 values)
            self.assertEqual(a[a.index("--ram-experts-mib") + 1], "8000")
            self.assertEqual(a[a.index("--max-context") + 1], str(info["ctx"]))
            self.assertEqual(sorted(cfg["sampling"]), ["min_p", "presence_penalty", "temperature", "top_k", "top_p"])
            self.assertEqual(cfg["sampling"], info["sampling"])
            self.assertEqual((cfg["host"], cfg["model_name"], cfg["port"]), ("127.0.0.1", L.model_id(name), 8090))
            self.assertEqual(cfg["lib_dirs"], ["/x/nvidia/cu13/lib"])
            self.assertNotIn("--no-draft", a)                                                 # drafting on (Kyle 11-27)
            self.assertNotIn("--draft-model", a)                                              # own block, or no draft file here
            off = L.poly_config(m, dict(c, mtp=False), 8090, "/p/pack", "/p/engine.log")
            self.assertEqual("--no-draft" in off["args"], info["draft_kind"] == "own", name)
            self.assertIs(off["mtp"], False)
            if info["draft_kind"] == "file":
                on = L.poly_config(m, dict(c, draft_path="/m/draft.gguf"), 8090, "/p/pack", "/p/engine.log")
                self.assertEqual(on["args"][on["args"].index("--draft-model") + 1], "/m/draft.gguf")
            if info["small_card"]:
                small = L.poly_config(m, dict(c, small_card=True), 8090, "/p/pack", "/p/engine.log")
                self.assertEqual(small["args"][-len(info["small_card"]):], info["small_card"])
                self.assertNotIn("env", small)
        self.assertIn("8% slower", L.POLY["Inkling-2-Mini-UD-Q3_K_XL.gguf"]["draft_note"])   # measured slower: off by default
        ink = L.POLY["Inkling-2-Mini-UD-Q3_K_XL.gguf"]
        # Kyle 11-28 (latest): "go back to setting [the] default to 131k unless later tests show otherwise": 131,072 by
        # default; 262,144, where the lab saw it hold (with drafting off for Inkling), is the larger choice
        self.assertEqual(L.POLY_DEFAULT, 131072)
        self.assertFalse(hasattr(L, "POLY_LIGHTER"))
        self.assertEqual((ink["ctx"], ink["ctx_src"], ink["ctx_max"], ink["ctx_max_draft"], ink["kv"], ink["small_card"] is not None),
                         (131072, "measured", 262144, 131072, "q8_0", True))
        self.assertIn("| Inkling 2 Mini | UD-Q3_K_XL | 13.6 GB, plus 0.4 GB for its draft model | 131,072; up to 262,144 with drafting off (measured by the lab) |",
                      open(os.path.join(KIT, "README.md")).read())
        for name, info in L.POLY.items():                                                 # Kyle: never on where it measured slower
            self.assertEqual(info["draft_default"], name.startswith(("Qwen3.6", "Qwen4-35B-A3B-UD-IQ3_XXS")), name)
        # slower with it on for short prompts, about even after 24K (on was a little faster there for Ornith)
        self.assertEqual(L.POLY["Ornith-1.5-35B-A3B-APEX-MTP-I-Mini.gguf"]["draft_note"],
                         "slower with it on for short prompts (67.9 vs 72.9 tokens/s), about even after 24K (60.3 vs 59.3)")
        self.assertEqual(L.POLY["gemma-4-26B-A4B-it-UD-Q3_K_M.gguf"]["draft_note"],
                         "slower with it on for short prompts (23.8 vs 27.0 tokens/s), even after 24K (18.3 vs 18.4)")
        r = open(os.path.join(KIT, "README.md")).read()
        self.assertNotIn("both measured slower with it on", r)
        self.assertIn("Off means no draft model or draft block", r)                    # PolyStrata's own prompt-lookup guessing stays
        self.assertIn("about even after 24K", r)
        self.assertEqual(sorted(i["family"] for i in L.POLY.values() if i.get("lookup")),
                         ["Gemma 4 26B-A4B"] * 3 + ["Ornith 1.5 35B-A3B"] * 3 + ["Qwen 4 35B-A3B"] * 2)
        # measured holding 262,144 (with drafting on) on a card and RAM like the laptop's: the picks; the other sizes not yet.
        # The default: 131,072 (Kyle 11-28, latest); 262,144 the larger choice where it held
        for name, info in L.POLY.items():
            if name in ("Ornith-1.5-35B-A3B-APEX-MTP-I-Mini.gguf", "gemma-4-26B-A4B-it-UD-Q3_K_M.gguf") or name.startswith(("Qwen3.6", "Qwen4-35B-A3B")):
                top = 327680 if name.startswith("Qwen4") else 262144                                        # Qwen 4: the lab's 12-08 search
                dflt = 262144 if name.startswith("Qwen4") else 131072                                       # Kyle 12-08: Qwen 4 at 262K by default
                self.assertEqual((info["ctx"], info["ctx_src"], info.get("ctx_max"), info.get("ctx_max_draft")), (dflt, "measured", top, None), name)
            elif not name.startswith("Inkling-2-Mini-UD-Q3") and not info.get("experimental"):
                self.assertEqual((info["ctx"], info["ctx_src"], info.get("ctx_max")), (65536, "default", None), name)
        r = open(os.path.join(KIT, "README.md")).read()
        self.assertIn("| Ornith 1.5 35B-A3B | APEX-I-MINI | 14.4 GB | 131,072; up to 262,144 (measured by the lab) |", r)
        self.assertIn("| Gemma 4 26B-A4B | UD-Q3_K_M | 12.7 GB, plus 0.5 GB for its draft model | 131,072; up to 262,144 (measured by the lab) |", r)
        self.assertNotIn("default ceiling", r); self.assertNotIn("lighter choice", r)
        self.assertIn("**131,072 tokens is the default**", r)
        self.assertIn("which of the two is stronger is still being tested", r)
        # the lab's data (11-28): on the same 16 single bugs, drafting off at both, about the same share solved and the
        # same writing speed at the same depth
        self.assertIn("So far the two solve about the same share of problems (9/16 at 131,072, 18/31 at 262,144), and generate at"
                      " the same speed at the same depth; longer sessions are still being tested.", r)
        for old in ("solved fewer problems at 131,072", "writes faster deep in a conversation", "more runs at 131,072 are under way"):
            self.assertNotIn(old, r)
        b = L.blurb({"name": "Inkling-2-Mini-UD-Q3_K_XL.gguf"})
        self.assertNotIn("8 at 131K", b); self.assertIn("about the same at 131K", b)
        self.assertIn("4 of 16", L.blurb({"name": "Ornith-1.5-35B-A3B-APEX-MTP-I-Mini.gguf"}))
        self.assertIn("measured faster", L.POLY["Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf"]["draft_note"])
        self.assertEqual(L.POLY["Ornith-1.5-35B-A3B-APEX-MTP-I-Mini.gguf"]["sampling"]["temperature"], 0.6)   # Kyle: until the lab's test

    def test_the_questions(self):
        m = self.model("Inkling-2-Mini-UD-Q3_K_XL.gguf")
        with open(os.path.join(self.t, "dspark-Inkling-2-Mini-Q8_0.gguf"), "wb") as f: f.truncate(402278560)   # sparse
        asked, printed = [], []
        with mock.patch.object(L, "yes", lambda q, default=True: asked.append((q, default)) or default), \
             mock.patch.object(L, "ask", lambda q, default=None: default), mock.patch.object(L, "meminfo", lambda: {"MemAvailable": 14000, "MemTotal": 15770}), \
             mock.patch.object(L, "scan_models", lambda st: [m]), mock.patch("builtins.print", lambda *a, **k: printed.append(" ".join(map(str, a)))):
            c = L.choose_poly({"ram_budget_mib": self.budget}, m)
        self.assertEqual(asked[0], ("Use them? (faster, lower quality, not recommended)", False))
        self.assertTrue(asked[1][0].startswith("Use drafting?") and "8% slower" in asked[1][0], asked)
        self.assertIn("262,144 does not fit with it", asked[1][0])             # Kyle 11-28: on only up to 131,072
        self.assertIs(asked[1][1], False)                                      # Kyle 11-27: never on by default where it measured slower
        # 262,144: the larger choice where the lab saw it hold, no by default, saying which is stronger is being tested
        more = [(q, d) for q, d in asked if q.startswith("Use up to")]
        self.assertEqual(more, [("Use up to 262,144 tokens?", False)])
        self.assertFalse(any(q.startswith("Use 131,072") for q, d in asked), asked)
        self.assertIn("still being tested", "\n".join(printed))
        self.assertNotIn("writes faster deep in a conversation", "\n".join(printed))   # the same speed at the same depth (lab, 11-28)
        # Kyle 11-28 (latest): 131,072 tokens by default, drafting off, full quality, K/V q8_0
        self.assertEqual((c["ctx"], c["small_card"], c["kv"], c["experts_mib"], c["engine"]), (131072, False, "q8_0", None, "polystrata"))   # its experts fit: PolyStrata's own choice
        st = {"ram_budget_mib": self.budget, "models": {m["name"]: {"lighter_ctx": False}}}       # an answer to the old question
        with mock.patch.object(L, "yes", lambda q, default=True: True if q.startswith("Use up to") else default), \
             mock.patch.object(L, "ask", lambda q, default=None: default), mock.patch.object(L, "meminfo", lambda: {"MemAvailable": 14000, "MemTotal": 15770}), \
             mock.patch.object(L, "scan_models", lambda st: [m]), mock.patch("builtins.print"):
            self.assertEqual(L.choose_poly(st, m)["ctx"], 262144)                               # asked for: the larger one
        self.assertIs(st["models"][m["name"]].get("more_ctx"), True)
        self.assertNotIn("lighter_ctx", st["models"][m["name"]])                               # the old question's answer is gone
        again = []
        with mock.patch.object(L, "yes", lambda q, default=True: again.append((q, default)) or default), \
             mock.patch.object(L, "ask", lambda q, default=None: default), mock.patch.object(L, "meminfo", lambda: {"MemAvailable": 14000, "MemTotal": 15770}), \
             mock.patch.object(L, "scan_models", lambda st: [m]), mock.patch("builtins.print"):
            self.assertEqual(L.choose_poly(st, m)["ctx"], 262144)                               # remembered: the next default
        self.assertIn(("Use up to 262,144 tokens?", True), again)
        self.assertEqual((c["mtp"], c["draft_path"]), (False, None))
        on_printed = []
        with mock.patch.object(L, "yes", lambda q, default=True: True), mock.patch.object(L, "ask", lambda q, default=None: default), \
             mock.patch.object(L, "meminfo", lambda: {"MemAvailable": 14000, "MemTotal": 15770}), \
             mock.patch.object(L, "scan_models", lambda st: [m]), mock.patch("builtins.print", lambda *a, **k: on_printed.append(" ".join(map(str, a)))):
            c2 = L.choose_poly({"ram_budget_mib": self.budget, "models": {m["name"]: {"ctx": {c["key"]: 262144}}}}, m)   # turned on: the draft model next to it
        self.assertEqual((c2["mtp"], c2["draft_path"], c2["ctx"]), (True, os.path.join(self.t, "dspark-Inkling-2-Mini-Q8_0.gguf"), 131072))   # the context it holds with it
        self.assertNotEqual(c2["key"], c["key"])                               # the 262K used with drafting off is not offered with it on
        self.assertNotIn("More is possible", "\n".join(on_printed))          # with drafting on, 131,072 is the most it holds
        # it just failed to start with drafting on: off is suggested, and the failure text offers it
        asked.clear()
        with mock.patch.object(L, "yes", lambda q, default=True: asked.append((q, default)) or default), \
             mock.patch.object(L, "ask", lambda q, default=None: default), mock.patch.object(L, "meminfo", lambda: {"MemAvailable": 14000, "MemTotal": 15770}), \
             mock.patch.object(L, "scan_models", lambda st: [m]), mock.patch("builtins.print"):
            c = L.choose_poly({"ram_budget_mib": self.budget, "_mtp_failed": {m["name"]: True}}, m)
        self.assertEqual((asked[1][1], c["mtp"], c["draft_path"]), (False, False, None))
        out = []
        with tempfile.NamedTemporaryFile("w", suffix=".log") as f, mock.patch.object(L, "gpu_busy_advice", lambda i: []), \
             mock.patch("builtins.print", lambda *a, **k: out.append(" ".join(map(str, a)))):
            L.explain_poly_failure(f.name, {"mtp": True})
        self.assertTrue(any("drafting off" in l for l in out), out)
        text = "\n".join(printed)
        self.assertIn("measured by the lab", text)
        asked.clear()
        q = self.model("gemma-4-26B-A4B-it-UD-Q3_K_M.gguf")
        with mock.patch.object(L, "yes", lambda q, default=True: asked.append(q) or default), mock.patch.object(L, "ask", lambda q, default=None: default), \
             mock.patch.object(L, "meminfo", lambda: {"MemAvailable": 14000}), mock.patch.object(L, "scan_models", lambda st: [q]), mock.patch("builtins.print"):
            c = L.choose_poly({"ram_budget_mib": self.budget}, q)
        self.assertEqual((asked, c["ctx"], c["mtp"]), (["Use up to 262,144 tokens?"], 131072, False))   # no small-card settings for Gemma; its draft file is not here: off
        os.makedirs(os.path.join(self.t, "MTP"), exist_ok=True)
        with open(os.path.join(self.t, "MTP", "mtp-gemma-4-26B-A4B-it-Q8_0.gguf"), "wb") as f: f.truncate(461766816)   # sparse
        for q in (q, self.model("Ornith-1.5-35B-A3B-APEX-MTP-I-Mini.gguf")):
            asked.clear()
            with mock.patch.object(L, "yes", lambda x, default=True: asked.append((x, default)) or default), mock.patch.object(L, "ask", lambda x, default=None: default), \
                 mock.patch.object(L, "meminfo", lambda: {"MemAvailable": 14000}), mock.patch.object(L, "scan_models", lambda st, q=q: [q]), mock.patch("builtins.print"):
                c = L.choose_poly({"ram_budget_mib": self.budget}, q)
            self.assertEqual(([d for x, d in asked if x.startswith("Use drafting?")], c["mtp"], c["ctx"]), ([False], False, 131072), q["name"])   # measured slower: off
            self.assertIn(("Use up to 262,144 tokens?", False), asked)                    # it held 262,144 with drafting on too
            self.assertTrue(any("slower with it on for short prompts" in x for x, d in asked), asked)

    def test_the_ram_budget_only_ever_lowers_polystratas_own_choice(self):
        """PolyStrata holds all the experts outside the GPU when they fit in free RAM, else free RAM less 4 GiB: the budget
        (less the server's part) is passed only when it is lower, so it is a ceiling, never more than the engine takes."""
        big, pick = "Inkling-2-Mini-UD-Q4_K_XL.gguf", "Inkling-2-Mini-UD-Q3_K_XL.gguf"
        ours = self.budget - L.POLY_SERVER_MIB
        self.assertIsNone(L.poly_ram_flag(pick, self.budget, 14000))            # its 7.5 GB fit: nothing passed
        self.assertEqual(L.poly_ram_flag(big, self.budget, 14000), ours)         # 11.2 GB would all be held: the budget caps it
        self.assertEqual(L.poly_ram_flag(big, self.budget, 11000), ours)         # 10.4 GiB still fit in 11000 free: capped
        self.assertIsNone(L.poly_ram_flag(big, self.budget, 10000))              # they do not: PolyStrata takes 10000 - 4096 < ours
        self.assertEqual(L.poly_ram_flag(big, 8192, 14000), 8192 - L.POLY_SERVER_MIB)
        m = self.model(big)
        cfg = L.poly_config(m, {"ctx": 65536, "experts_mib": None, "small_card": False}, 8090, "/p/pack", "/p/log")
        self.assertNotIn("--ram-experts-mib", cfg["args"])

    def test_old_files_and_a_missing_engine_are_refused_with_what_to_do(self):
        printed = []
        models = [self.model("Qwen_Qwen3.6-35B-A3B-IQ3_XXS.gguf"), self.model("Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf")]
        answers = ["1", "2", "q"]
        with mock.patch.object(L, "scan_models", lambda st: models), mock.patch.object(L, "load_tuned", lambda: {}), \
             mock.patch.object(L, "ask", lambda q, default=None: answers.pop(0)), \
             mock.patch("builtins.print", lambda *a, **k: printed.append(" ".join(map(str, a)))):
            with self.assertRaises(SystemExit): L.pick_model({})
        text = "\n".join(printed)
        self.assertIn("This file was for llama.cpp", text); self.assertIn("Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf (choose d)", text)
        self.assertIn("runs on PolyStrata (experimental). PolyStrata is not installed: bash", text)   # 12-08: or "needs an update"
        self.install(); answers[:] = ["2"]
        with mock.patch.object(L, "scan_models", lambda st: models), mock.patch.object(L, "load_tuned", lambda: {}), \
             mock.patch.object(L, "ask", lambda q, default=None: answers.pop(0)), mock.patch("builtins.print"):
            self.assertEqual(L.pick_model({})["name"], "Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf")
        self.assertTrue(L.poly_installed())

    def test_llm_tune_measures_the_polystrata_ones_and_leaves_the_old_files_out(self):
        """Since 11-28 llm-tune measures the PolyStrata models (TestTunePolyStrata); the old llama.cpp MoE files stay out."""
        src = open(os.path.join(KIT, "llm-tune.py")).read()
        self.assertIn('old = [m for m in models if m["name"] in L.OLD_MOE]', src)
        m = self.model("Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf")
        with mock.patch.object(L, "meminfo", lambda: {"MemAvailable": 14000, "MemTotal": 15770}):
            [(c, k)] = T.poly_settings({"ram_budget_mib": self.budget}, m)
        self.assertEqual((c["engine"], k), ("polystrata", "engine=polystrata,draft=on"))

    def test_the_installer_pins_and_checks_the_driver(self):
        sh = open(os.path.join(KIT, "install-polystrata.sh")).read()
        for pin in ("COMMIT=461eeedf3863208539302fe731624cfc2dbfd16e", "ENGINE=strata-poly-linux-x64-cuda13-7c16e2d38bef8f3b.tar.gz",   # v0.2.20-poly.12
                    "ENGINE_URL=$REPO/releases/download/v0.2.20-poly.12/$ENGINE",
                    "ENGINE_SHA=ab51d2677c1d518257a7ab624649d1370028f5e951fb27f3da0eebd3a3189e74", "UV_SHA=c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83",
                    "--require-hashes --no-deps -r \"$KIT/polystrata/requirements.txt\""):
            self.assertIn(pin, sh)
        self.assertIn('bash "$KIT/install-polystrata.sh" $([ "$YES" = 1 ] && echo --yes || echo --from-setup)', open(os.path.join(KIT, "setup.sh")).read())
        self.assertTrue(L.POLY_STAMP_PREFIX.startswith("polystrata 461eeedf3863208539302fe731624cfc2dbfd16e engine 7c16e2d38bef8f3b"))
        req = [l for l in open(os.path.join(KIT, "polystrata", "requirements.txt")) if l.strip() and not l.startswith("#")]
        self.assertTrue(all("--hash=sha256:" in l for l in req))
        self.assertTrue(any(l.startswith("nvidia-cublas==13.0.2.14 ") for l in req) and any(l.startswith("nvidia-cuda-runtime==13.0.96 ") for l in req))
        bin_ = os.path.join(self.t, "bin"); os.makedirs(bin_)
        def run(driver, *args):
            with open(os.path.join(bin_, "nvidia-smi"), "w") as f: f.write(f'#!/bin/sh\necho "{driver}"\n')
            os.chmod(os.path.join(bin_, "nvidia-smi"), 0o755)
            env = dict(os.environ, PATH=bin_ + ":" + os.environ["PATH"], POLYSTRATA_HOME=os.path.join(self.t, "ps"))
            return subprocess.run(["bash", os.path.join(KIT, "install-polystrata.sh"), *args], capture_output=True, text=True, env=env, timeout=30, stdin=subprocess.DEVNULL)
        r = run("575.64.03", "--check"); self.assertEqual(r.returncode, 3); self.assertIn("580 or newer", r.stdout)
        self.assertEqual(run("580.95.05", "--check").returncode, 0)
        r = run("NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.", "--check")
        self.assertEqual(r.returncode, 3); self.assertIn("not found", r.stdout)
        r = run("575.64.03", "--from-setup")                                   # setup goes on; nothing downloaded
        self.assertEqual(r.returncode, 0); self.assertIn("Skipped", r.stdout)
        self.assertFalse(os.path.exists(os.path.join(self.t, "ps")))

    # general.sampling read from the headers of PolyStrata's files at those revisions (11-27); min_p: none given
    GGUF = {**{f"Qwen3.6-35B-A3B-{q}.gguf": {"temperature": 1.0, "top_p": 0.95, "top_k": 20} for q in ("UD-Q2_K_XL", "UD-Q3_K_M", "UD-Q4_K_M")},
            **{f"Ornith-1.5-35B-A3B-APEX-MTP-I-{q}.gguf": {"temperature": 1.0, "top_p": 0.95, "top_k": 20} for q in ("Mini", "Compact", "Quality")},
            **{f"gemma-4-26B-A4B-it-{q}.gguf": {"temperature": 1.0, "top_p": 0.95, "top_k": 64} for q in ("UD-Q2_K_XL", "UD-Q3_K_M", "UD-Q4_K_M")},
            **{f"Inkling-2-Mini-{q}.gguf": {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0} for q in ("UD-Q2_K_XL", "UD-Q3_K_XL", "UD-Q4_K_XL", "UD-IQ4_XS")},
            "Inkling-2-Mini-Uncensored-AD-IQ3_S.gguf": {"temperature": 1.0},    # AtomicChat's file: temp only (11-28); the rest as stock Inkling
            **{f"Qwen4-35B-A3B-{q}-00001-of-00002.gguf": {"temperature": 1.0, "top_p": 0.95, "top_k": 20} for q in ("UD-IQ4_XS", "UD-IQ3_XXS")}}   # (12-07)

    def test_the_sampling_is_the_files_own(self):
        self.assertEqual(sorted(self.GGUF), sorted(L.POLY))
        for name, want in self.GGUF.items():
            got = L.POLY[name]["sampling"]
            for k, v in want.items():
                self.assertEqual(got[k], 0.6 if (k == "temperature" and name.startswith("Ornith")) else v, (name, k))   # Ornith: 0.6 until the lab's test
            if "min_p" not in want: self.assertEqual(got["min_p"], 0.0, name)
            self.assertEqual(got["presence_penalty"], 0.0)


class TestThinkingLevel(unittest.TestCase):
    """Kyle 12-01: "enable selecting thinking level for inkling". Inkling 2 Mini (stock and Uncensored) gets a question
    and a flag: low 0.2, balanced 0.4 (default, as tested), medium 0.7, high 0.9 (the model's own default), max 0.99.
    The level always goes into PolyStrata's run config as a number ("reasoning_effort"), balanced too (Kyle 12-01: 0.4
    on every file, not PolyStrata's per-file default); no other model is asked, and none gets it, whatever was saved.
    llm-launch --thinking LEVEL is used for that start and kept as the default; the question pre-selects it."""
    setUp, tearDown, install, model = TestPolyStrata.setUp, TestPolyStrata.tearDown, TestPolyStrata.install, TestPolyStrata.model
    INK = ("Inkling-2-Mini-UD-Q2_K_XL.gguf", "Inkling-2-Mini-UD-Q3_K_XL.gguf", "Inkling-2-Mini-UD-Q4_K_XL.gguf", "Inkling-2-Mini-Uncensored-AD-IQ3_S.gguf",
           "Inkling-2-Mini-UD-IQ4_XS.gguf")
    C = {"ctx": 131072, "experts_mib": None, "small_card": False, "mtp": False, "draft_path": None}

    def choose(self, st, m, answers=None):
        """choose_poly with every question at its default, the thinking question answered from `answers` when given:
        -> (the launch config, [(question, default)], printed lines)."""
        asked, printed = [], []
        def ask(q, default=None):
            asked.append((q, default))
            return answers.pop(0) if (answers and q == "Thinking") else default
        with mock.patch.object(L, "yes", lambda q, default=True: default), mock.patch.object(L, "ask", ask), \
             mock.patch.object(L, "meminfo", lambda: {"MemAvailable": 14000, "MemTotal": 15770}), mock.patch.object(L, "scan_models", lambda st: [m]), \
             mock.patch.object(L, "load_tuned", lambda: {}), mock.patch.object(L, "save_state", lambda st: self.fail("saved inside choose_poly")), \
             mock.patch("builtins.print", lambda *a, **k: printed.append(" ".join(map(str, a)))):
            return L.choose_poly(st, m), asked, printed

    def test_the_levels_and_what_can_be_typed(self):
        self.assertEqual([(n, v) for n, v, _ in L.THINKING], [("low", 0.2), ("balanced", 0.4), ("medium", 0.7), ("high", 0.9), ("max", 0.99)])
        self.assertEqual(L.THINKING_DEFAULT, "balanced")
        self.assertEqual([L.thinking_label(n) for n, _, _ in L.THINKING],
                         ["low 0.2", "balanced 0.4 (default, as tested)", "medium 0.7", "high 0.9 (the model's own default)", "max 0.99 (slowest, most tokens)"])
        for typed, want in (("high", "high"), (" HIGH ", "high"), ("0.9", "high"), ("4", "high"), ("0.99", "max"), ("5", "max"), ("1", "low"),
                            ("0.2", "low"), ("0.4", "balanced"), ("2", "balanced"), ("medium", "medium"), ("", None), ("m", None), ("0.5", None),
                            ("6", None), ("0", None), ("extreme", None), (None, None)):
            self.assertEqual(L.thinking_level(typed), want, typed)
        self.assertEqual(sorted(n for n, i in L.POLY.items() if i.get("thinking")), sorted(self.INK))   # Inkling only, stock and Uncensored

    def test_the_run_config_carries_the_level_as_a_number(self):
        self.install()
        for name in self.INK:
            m = self.model(name)
            before = L.poly_config(m, self.C, 8090, "/p/pack", "/p/engine.log")             # no level at all: balanced
            self.assertEqual(before["reasoning_effort"], 0.4, name)
            for level, val, _ in L.THINKING:
                cfg = L.poly_config(m, dict(self.C, thinking=level), 8090, "/p/pack", "/p/engine.log")
                if level == "balanced": self.assertEqual(cfg, before, name)               # 0.4 written, on every file
                self.assertEqual(cfg["reasoning_effort"], val, (name, level))
                self.assertIs(type(cfg["reasoning_effort"]), float)                       # a number, never a name PolyStrata could remap
                self.assertIn(f'"reasoning_effort": {val}', json.dumps(cfg))
                rest = lambda x: {k: v for k, v in x.items() if k != "reasoning_effort"}
                self.assertEqual(rest(cfg), rest(before), (name, level))                  # nothing else changes
                self.assertIs(cfg["answer_room"], False)
        c = L.poly_default_config({"ram_budget_mib": 12032}, self.model("Inkling-2-Mini-UD-Q3_K_XL.gguf"))   # llm-tune's: balanced
        self.assertNotIn("thinking", c)
        self.assertEqual(L.poly_config(self.model("Inkling-2-Mini-UD-Q3_K_XL.gguf"), dict(c, ctx=131072), 8090, "/p", "/p/l")["reasoning_effort"], 0.4)
        for name, info in L.POLY.items():          # the other models: never a level; Qwen 4: its fixed effort ("high", 12-07)
            if not info.get("thinking"):
                self.assertEqual(L.poly_config(self.model(name), self.C, 8090, "/p", "/p/l").get("reasoning_effort"), info.get("effort"), name)
        self.assertEqual(sorted(n for n, i in L.POLY.items() if i.get("effort")), sorted(n for n in L.POLY if n.startswith("Qwen4-35B-A3B")))
        self.assertNotIn("thinking", L.poly_tune_key(False) + L.poly_tune_key(True, True))    # saved contexts and measurements keep their keys

    def test_only_inkling_is_asked_and_only_inkling_gets_it(self):
        self.install()
        for name in L.POLY:
            m = self.model(name)
            ink = name in self.INK
            st = {"ram_budget_mib": self.budget, "thinking": "max"}
            c, asked, printed = self.choose(st, m)
            self.assertEqual([d for q, d in asked if q == "Thinking"], ["max"] if ink else [], name)   # the saved choice is the default
            self.assertEqual(any("how much the model thinks" in p for p in printed), ink, name)
            self.assertEqual(c["thinking"], "max" if ink else None, name)
            self.assertNotIn("thinking", c["key"])                                    # saved contexts keep their keys
            cfg = L.poly_config(m, dict(c, thinking="max"), 8090, "/p/pack", "/p/log")   # a saved level never reaches another model
            self.assertEqual(cfg.get("reasoning_effort"), 0.99 if ink else L.POLY[name].get("effort"), name)
            if ink: self.assertLess([q for q, d in asked].index("Context"), [q for q, d in asked].index("Thinking"))   # asked after the context
        for name in ("Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf", "Qwen3.8-27B-UD-IQ1_S.gguf"):     # llama.cpp models: no such question
            self.assertNotIn(name, L.POLY)
        import inspect
        self.assertEqual(inspect.getsource(L).count("choose_thinking("), 2)                    # its def, and one call: in choose_poly
        self.assertIn('choose_thinking(st) if info.get("thinking") else None', inspect.getsource(L.choose_poly))

    def test_the_question_lists_the_levels_and_keeps_the_answer(self):
        self.install()
        m = self.model("Inkling-2-Mini-UD-Q3_K_XL.gguf")
        st = {"ram_budget_mib": self.budget}
        c, asked, printed = self.choose(st, m)
        self.assertEqual((c["thinking"], st["thinking"], [d for q, d in asked if q == "Thinking"]), ("balanced", "balanced", ["balanced"]))   # fresh: balanced
        self.assertEqual(L.poly_config(m, c, 8090, "/p/pack", "/p/log")["reasoning_effort"], 0.4)
        text = "\n".join(printed)
        for i, line in enumerate(("low 0.2", "balanced 0.4 (default, as tested)", "medium 0.7", "high 0.9 (the model's own default)",
                                  "max 0.99 (slowest, most tokens)"), 1):
            self.assertIn(f"   {i}) {line}", printed)
        self.assertIn("several times more tokens", text)
        c, asked, printed = self.choose(st, m, answers=["extreme", "4"])                  # a wrong answer is asked again
        self.assertEqual((c["thinking"], st["thinking"]), ("high", "high"))
        self.assertEqual(len([q for q, d in asked if q == "Thinking"]), 2)
        self.assertTrue(any("a number from 1 to 5" in p for p in printed), printed)
        self.assertEqual(L.poly_config(m, c, 8090, "/p/pack", "/p/log")["reasoning_effort"], 0.9)
        c, asked, printed = self.choose(st, m)                                             # remembered: the next default
        self.assertEqual([d for q, d in asked if q == "Thinking"], ["high"])

    def test_the_flag_starts_with_the_level_and_keeps_it(self):
        class GoesOn(Exception): pass
        def goes_on(*a, **k): raise GoesOn()
        with tempfile.TemporaryDirectory() as t, mock.patch.object(L, "STATE_DIR", t), mock.patch.object(L, "STATE_FILE", os.path.join(t, "state.json")), \
             mock.patch.object(L, "post_update", goes_on), mock.patch("builtins.print"):
            def run(*args):
                with mock.patch.object(L.sys, "argv", ["llm-launch", *args]), mock.patch.object(L.signal, "signal", lambda *a: None):
                    return L.main()
            L.save_state({"mode": "autonomous", "sidebar": False})
            with self.assertRaises(GoesOn): run("--thinking", "high")                          # saved, then the launch goes on
            self.assertEqual(L.load_state(), {"mode": "autonomous", "sidebar": False, "thinking": "high"})   # the other choices are kept
            with self.assertRaises(GoesOn): run("--thinking", "0.99")
            self.assertEqual(L.load_state()["thinking"], "max")
            with self.assertRaises(GoesOn): run("--thinking", "balanced")
            self.assertEqual(L.load_state()["thinking"], "balanced")
            for bad in (("--thinking",), ("--thinking", "extreme"), ("--thinking", "0.5")):
                self.assertEqual(run(*bad), 1, bad)                                           # a wrong level: stops before anything starts
                self.assertEqual(L.load_state()["thinking"], "balanced")
            # this start: the question pre-selects the flag's level, so Enter keeps it
            with self.assertRaises(GoesOn): run("--thinking", "medium")
            self.install()
            m = self.model("Inkling-2-Mini-UD-Q3_K_XL.gguf")
            c, asked, printed = self.choose(dict(L.load_state(), ram_budget_mib=self.budget), m)
        self.assertEqual(([d for q, d in asked if q == "Thinking"], c["thinking"]), (["medium"], "medium"))
        self.assertEqual(L.poly_config(m, c, 8090, "/p/pack", "/p/log")["reasoning_effort"], 0.7)
        import inspect
        src = inspect.getsource(L.main)
        self.assertLess(src.index('"--thinking" in sys.argv'), src.index("post_update()"))      # before the launch, which then goes on
        self.assertIn('thinking {thinking_label(c[\'thinking\'])}', src)                   # the start line says the level
        self.assertIn("--thinking high", L.__doc__)

    def test_the_readme_says_it(self):
        with open(os.path.join(KIT, "README.md")) as f: r = f.read()
        self.assertIn("low 0.2, balanced 0.4 (default, as tested), medium 0.7, high 0.9 (the model's own default) or max 0.99 (slowest, most tokens)", r)
        self.assertEqual(r.count("Higher levels took several times more tokens for little or no gain in our tests."), 2)
        self.assertIn("`llm-launch --thinking LEVEL` starts with that level and keeps it as the default", r)
        self.assertIn("so balanced means 0.4 on every file", r)
        self.assertIn("Other models have no such setting and are not asked.", r)


class TestDriverRelease(unittest.TestCase):
    """Kyle 12-02: "you should have been pushing the updates to the plugin itself and having the kit reference it." The
    task driver, system-prompt.js and the v1.3b text come from the driver's GitHub release v0.4.4c, pinned by sha256:
    downloaded once into ~/.config/llm-launch/plugins/ (each with its own name), kept and used from there (offline too),
    never used when the bytes differ; without them the launcher stops before a model starts, saying what to do."""
    def setUp(self):
        self.t = tempfile.mkdtemp(); self.addCleanup(shutil.rmtree, self.t, True)
        for x in (mock.patch.object(L, "PLUGIN_DIR", os.path.join(self.t, "plugins")), mock.patch.object(L, "STATE_DIR", self.t),
                  mock.patch.object(L, "_fetched", TestDriverRelease.real_fetched)):
            x.start(); self.addCleanup(x.stop)
        self.served, self.asked = {}, []

    real_fetched = staticmethod(REAL_FETCHED)

    def entry(self, **kw):
        import hashlib
        self.served = {"https://x/v9/opencode-task-driver.js": b"driver", "https://x/v9/sp.js": b"prompt plugin", "https://x/v9/p.md": b"The prompt."}
        sha = lambda u: hashlib.sha256(self.served[u]).hexdigest()
        sp = {"name": "sp", "url": "https://x/v9/sp.js", "save_as": "sp-9.js", "sha256": sha("https://x/v9/sp.js"),
              "with": [{"url": "https://x/v9/p.md", "save_as": "p.md", "sha256": sha("https://x/v9/p.md")}], "options": {"file": "{plugins}/p.md"}}
        drv = {"name": "driver", "url": "https://x/v9/opencode-task-driver.js", "save_as": "opencode-task-driver-9.js", "sha256": sha("https://x/v9/opencode-task-driver.js")}
        return {"setups": [{"id": "task-driver", "name": "td", "default": True, "plugins": [dict(sp, **kw), drv]}]}

    def urlopen(self, url, timeout=None):
        self.asked.append(url)
        if url not in self.served: raise OSError("offline")
        import io
        class R(io.BytesIO):
            def __enter__(s): return s
            def __exit__(s, *a): return False
        return R(self.served[url])

    def test_downloaded_once_checked_and_kept_then_used_offline(self):
        kit = self.entry()
        with mock.patch.object(L.urllib.request, "urlopen", self.urlopen), mock.patch("builtins.print"):
            self.assertEqual(L.usable_setup("task-driver", kit), "task-driver")
            got = {os.path.basename(p["url"]): L.plugin_path(p) for p, _ in [(q, 0) for q in kit["setups"][0]["plugins"]]}
        self.assertEqual(sorted(os.listdir(os.path.join(self.t, "plugins"))), ["opencode-task-driver-9.js", "p.md", "sp-9.js"])
        self.assertEqual(got["opencode-task-driver.js"], os.path.join(self.t, "plugins", "opencode-task-driver-9.js"))
        self.assertEqual(sorted(set(self.asked)), ["https://x/v9/opencode-task-driver.js", "https://x/v9/p.md", "https://x/v9/sp.js"])
        n = len(self.asked)
        self.served = {}                                                      # offline now: the kept files are used
        with mock.patch.object(L.urllib.request, "urlopen", self.urlopen), mock.patch("builtins.print"):
            self.assertEqual(L.usable_setup("task-driver", kit), "task-driver")
        self.assertEqual(len(self.asked), n)                                  # nothing asked of the network
        self.assertEqual(L._subst("{plugins}/p.md"), os.path.join(self.t, "plugins", "p.md"))

    def test_wrong_bytes_are_never_used(self):
        kit = self.entry()
        printed = []
        with mock.patch.object(L.urllib.request, "urlopen", self.urlopen), mock.patch("builtins.print", lambda *a, **k: printed.append(" ".join(map(str, a)))):
            self.served["https://x/v9/opencode-task-driver.js"] = b"something else"
            with self.assertRaises(SystemExit) as e: L.usable_setup("task-driver", kit)
        self.assertFalse(os.path.exists(os.path.join(self.t, "plugins", "opencode-task-driver-9.js")))
        self.assertTrue(any("does not match its checksum" in p for p in printed), printed)
        self.assertIn("The task driver cannot be loaded", str(e.exception))

    def test_never_downloaded_and_offline_stops_with_what_to_do(self):
        kit = self.entry()
        with mock.patch.object(L.urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(OSError("offline"))), mock.patch("builtins.print"):
            with self.assertRaises(SystemExit) as e: L.usable_setup("task-driver", kit)
        msg = str(e.exception)
        self.assertIn("The task driver cannot be loaded", msg)
        self.assertIn("downloaded once from the driver's GitHub release (https://x/v9/)", msg)
        self.assertIn("connect to the internet once", msg); self.assertIn("llm-launch --fetch-plugins", msg)
        # the driver kept, only its prompt missing: the setup is the two together, so it stops too and says which
        kit = self.entry(); os.makedirs(os.path.join(self.t, "plugins"), exist_ok=True)
        with open(os.path.join(self.t, "plugins", "opencode-task-driver-9.js"), "wb") as f: f.write(b"driver")
        with mock.patch.object(L.urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(OSError("offline"))), mock.patch("builtins.print"):
            with self.assertRaises(SystemExit) as e: L.usable_setup("task-driver", kit)
        self.assertIn("The system prompt the task driver was tested with cannot be loaded", str(e.exception))

    def test_the_driver_is_told_apart_by_its_file_name_not_the_repos(self):
        kit = self.entry()
        sp, drv = kit["setups"][0]["plugins"]
        sp = dict(sp, url="https://github.com/kylebakerio/opencode-task-driver/releases/download/v9/system-prompt.js")
        self.assertFalse(L._keeper(sp)); self.assertTrue(L._keeper(drv))
        self.assertEqual(C.kind(sp), "system-prompt")

    def test_check_kit_rules_for_release_files(self):
        k = kit_json()
        sp = next(p for p in k["setups"][0]["plugins"] if C.kind(p) == "system-prompt")
        out = []; C.check_plugin(sp, False, out, {}); self.assertEqual(out, [])
        for change, words in (({"options": {"file": "{plugins}/other.md"}}, "is not one of this plugin's 'with' files"),
                              ({"prompt_sha256": "0" * 64}, "is not pinned by its prompt_sha256"),
                              ({"with": [{"url": "u"}]}, "each 'with' file needs a url and a sha256")):
            out = []; C.check_plugin(dict(sp, **change), False, out, {})
            self.assertTrue(any(words in x for x in out), (change, out))
        served = {sp["url"]: b"wrong", sp["with"][0]["url"]: b"The prompt mentions a benchmark."}
        import io
        with mock.patch.object(C.urllib.request, "urlopen", lambda u, timeout=None: io.BytesIO(served[u])), mock.patch.dict(C.FETCHED, clear=True):
            out = []; C.check_plugin(sp, True, out, {})
        self.assertTrue(any("does not match its sha256" in x and "system-prompt.js" in x for x in out), out)
        self.assertTrue(any("v1-3b.md does not match its sha256" in x for x in out), out)
        self.assertTrue(any("v1-3b.md mentions the benchmark" in x for x in out), out)
        with mock.patch.object(C.urllib.request, "urlopen", lambda u, timeout=None: (_ for _ in ()).throw(OSError("HTTP Error 404"))):
            out = []; C.check_plugin(sp, True, out, {})
        self.assertTrue(any("could not download" in x and "404" in x for x in out), out)

    def test_the_readme_says_where_it_comes_from(self):
        with open(os.path.join(KIT, "README.md")) as f: r = f.read()
        self.assertIn("**The task driver comes from its own GitHub release now, not a copy in this kit,** together with the v1.3 system prompt", r)
        self.assertIn("**Back to task driver v4.3-2 with the v1.3 prompt.**", r)
        self.assertIn("**Task driver v4.4 and the v1.3b prompt for every model.**", r)
        self.assertIn("**Task driver v4.4b: one more look for edge cases.**", r)



class TestKyleFeedback1127(unittest.TestCase):
    """Kyle 11-27: lighter wording for smaller files ("not recommended" only for PolyStrata's lossy speed settings), a
    short description of each model in the selector, and drafting on by default (with the context that fits beside it;
    off, with more context, is the option)."""
    def test_not_recommended_only_for_the_small_card_settings(self):
        for f in ("llm-launch.py", "README.md"):
            for line in open(os.path.join(KIT, f)):
                if "not recommended" in line: self.assertIn("mall-card" if f == "README.md" else "Use them?", line, (f, line))
        self.assertIn("smaller and faster, a little less accurate", open(os.path.join(KIT, "README.md")).read())

    def test_every_model_in_the_selector_has_a_short_description(self):
        names = set(L.RECOMMENDED) | set(L.POLY) | set(L.BEING_TESTED) | set(L.OLD_MOE)
        for n in names:
            b = L.blurb({"name": n})
            self.assertTrue(b, n)
            self.assertTrue(15 <= len(b.split()) <= 25, (n, len(b.split()), b))           # Kyle: about 15 to 25 words
            self.assertIsNone(C.BANNED.search(b))
        for sig, r in L.EXL3_RECOMMENDED.items():
            b = L.blurb({"name": "x", "engine": "exl3", "exl3": {"sig": sig}})
            self.assertTrue(b and 15 <= len(b.split()) <= 25, b)
        self.assertIn("8 GB", L.blurb({"name": "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"}))
        self.assertIn("Qwen 3.6", L.blurb({"name": "Ornith-1.5-35B-A3B-APEX-MTP-I-Mini.gguf"}))
        self.assertNotEqual(L.blurb({"name": "Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0-mtp.gguf"}), L.blurb({"name": "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"}))
        printed = []
        m = {"path": "/x/Inkling-2-Mini-UD-Q3_K_XL.gguf", "name": "Inkling-2-Mini-UD-Q3_K_XL.gguf", "size": 1, "dir": "/x", "repo": "r"}
        with mock.patch.object(L, "scan_models", lambda st: [m]), mock.patch.object(L, "load_tuned", lambda: {}), \
             mock.patch.object(L, "ask", lambda q, default=None: "q"), mock.patch("builtins.print", lambda *a, **k: printed.append(" ".join(map(str, a)))):
            with self.assertRaises(SystemExit): L.pick_model({})
        self.assertIn(L.blurb(m), "\n".join(printed))

    def test_drafting_is_on_by_default_with_the_context_beside_it(self):
        with tempfile.TemporaryDirectory() as t:
            for name, on, off in (("Ornith-1.5-9B-Q4_K_M.gguf", 180224, 249856),):        # Bonsai 2.5: off by default since 11-28 (TestBonsaiMtpOff)
                p = write_gguf(os.path.join(t, name), {"token_embd.weight": MIB}, {"general.architecture": "qwen35", "qwen35.nextn_predict_layers": 1})
                m = {"path": p, "name": name, "size": 1, "dir": t, "repo": "x"}
                asked = []
                with mock.patch.object(L, "load_tuned", lambda: {}), mock.patch.object(L, "yes", lambda q, default=True: asked.append((q, default)) or default), \
                     mock.patch.object(L, "ask", lambda q, default=None: default), mock.patch("builtins.print"):
                    c = L.choose({}, m)
                    self.assertEqual([d for q, d in asked if "MTP" in q], [True], name)
                    self.assertEqual((c["mtp"], c["ctx"]), (True, on), name)               # the context that fits beside the head
                    c = L.choose({"models": {name: {"draft": False}}}, m)                   # an answer given is kept
                    self.assertEqual((c["mtp"], c["ctx"]), (False, off), name)
                self.assertTrue(any("off: more context" in q for q, d in asked), asked)
                self.assertTrue(any("not measured yet" in q for q, d in asked), asked)

    def test_a_file_from_another_revision_comes_from_there(self):
        import hashlib, io
        body = b"d" * 1000
        urls = []
        class R(io.BytesIO):
            status = 200
            def __enter__(self): return self
            def __exit__(self, *a): pass
        d = {"repo": "a/b", "rev": "1" * 40, "remote": {"dspark.gguf": ("2" * 40, "old/dspark.gguf")}}
        with tempfile.TemporaryDirectory() as t, mock.patch.object(L.shutil, "which", lambda x: "/usr/bin/hf"), \
             mock.patch.object(L.subprocess, "call", lambda *a, **k: self.fail("hf CLI used for a file from another revision")), \
             mock.patch.object(L.urllib.request, "urlopen", lambda req, **k: urls.append(req.full_url) or R(body)):
            self.assertTrue(L.fetch_file(d, "dspark.gguf", 1000, hashlib.sha256(body).hexdigest(), t))
            self.assertTrue(os.path.isfile(os.path.join(t, "dspark.gguf")))
        self.assertEqual(urls, [f"{L.HF}/a/b/resolve/{'2' * 40}/old/dspark.gguf"])


class TestCalibratedContexts1127(unittest.TestCase):
    """Kyle 11-27: the dense models' tested contexts follow the lab's 11-27 fit inside the 8 GB cap calibrated to the
    laptop's own llm-tune result (Bonsai 2.5 27B: held 100,352, suggested 97,280 with MTP off, on the laptop itself and
    in the cap); an MTP-on context not measured in that cap is marked estimated; drafting is never on by default where
    it measured slower, or where its head leaves too little room for context."""
    B25, B25M, UNC = "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf", "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf", "Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0-mtp.gguf"

    def test_the_entries(self):
        R = L.RECOMMENDED
        self.assertEqual(R[self.B25]["mtp_off"], 97280)
        self.assertEqual((R[self.B25M]["mtp_off"], R[self.B25M]["mtp_on"]), (97280, 50176))         # MTP on measured in the cap 11-27 too
        self.assertFalse(R[self.B25M].get("estimated") or R[self.B25M].get("inferred"))
        self.assertEqual((R[self.UNC]["mtp_off"], R[self.UNC]["mtp_on"]), (96256, 50176))         # measured in the cap, both (the lower MTP-off fit of two)
        self.assertFalse(R[self.UNC].get("inferred") or R[self.UNC].get("estimated"))
        # measured in the cap 11-27: IQ1_S holds 16,384 with MTP on (off by default, pending Kyle); IQ1_M none
        S, M = R["Qwen3.8-27B-UD-IQ1_S.gguf"], R["Qwen3.8-27B-UD-IQ1_M.gguf"]
        self.assertEqual((S["mtp_off"], S["mtp_on"], S["mtp_default"], S.get("estimated")), (84992, 16384, False, None))
        self.assertEqual((M["mtp_off"], M["mtp_on"], M["mtp_no_fit"], M.get("estimated")), (57344, None, True, None))
        self.assertFalse(set(R) & L.BEING_TESTED)
        # the 8-bit cache, measured on the stock -mtp file: 53,248 with MTP off, 26,624 with it on
        self.assertEqual([L.q8_limit(self.B25M, m, R[self.B25M]["mtp_on" if m else "mtp_off"]) for m in (False, True)], [(53248, "measured"), (26624, "measured")])
        self.assertEqual(L.q8_limit(self.B25, False, 97280)[1], "estimated")                 # the plain file was not measured at q8_0

    def choose(self, name, nextn=1, head=False):
        with tempfile.TemporaryDirectory() as t:
            p = write_gguf(os.path.join(t, name), {"token_embd.weight": MIB}, {"general.architecture": "qwen35", "qwen35.nextn_predict_layers": nextn})
            if head:
                h = os.path.join(t, "MTP", "mtp-Qwen3.8-27B-Q4_0.gguf"); os.makedirs(os.path.dirname(h))
                with open(h, "wb") as f: f.truncate(1369590656)
            m = {"path": p, "name": name, "size": 1, "dir": t, "repo": "x"}
            asked, printed = [], []
            with mock.patch.object(L, "load_tuned", lambda: {}), mock.patch.object(L, "yes", lambda q, default=True: asked.append((q, default)) or default), \
                 mock.patch.object(L, "ask", lambda q, default=None: default or self.fail(f"no default for {q}")), \
                 mock.patch("builtins.print", lambda *a, **k: printed.append(" ".join(map(str, a)))):
                c = L.choose({}, m)
            return c, [(q, d) for q, d in asked if "MTP" in q], "\n".join(printed)

    def test_a_measured_context_says_tested_and_an_estimated_one_says_so(self):
        c, asked, text = self.choose(self.B25M)
        self.assertEqual((c["mtp"], c["ctx"]), (False, 97280))                  # MTP off by default (Kyle 11-28)
        self.assertIn("Tested to fit", text); self.assertNotIn("stimated", text.split("K/V cache")[0])   # measured: no estimate mark
        self.assertIn("62 vs 34", asked[0][0])
        printed = []                                   # the EXL3 model's MTP-on context is estimated: its lines say so
        m = {"name": "y", "exl3": {"sig": "model-00001-of-00002.safetensors:8587658013", "bits": 1.75, "mtp": True, "native": 262144}}
        with mock.patch.object(L, "yes", lambda q, default=True: True), mock.patch.object(L, "ask", lambda q, default=None: default), \
             mock.patch("builtins.print", lambda *a, **k: printed.append(" ".join(map(str, a)))):
            self.assertEqual(L.choose_exl3({}, m)["ctx"], 25600)
        self.assertIn("25,600 tokens with MTP on (estimated)", "\n".join(printed))
        self.assertIn("Estimated from the lab's measurements for an 8 GB card: 25,600", "\n".join(printed))
        c, asked, text = self.choose(self.UNC)
        self.assertEqual((c["mtp"], c["ctx"]), (False, 96256))
        self.assertIn("Tested to fit", text)
        self.assertIn("57 vs 34", asked[0][0])                                 # its own writing speeds, measured in the cap

    def test_mtp_is_off_where_its_head_leaves_too_little_room(self):
        c, asked, text = self.choose("Qwen3.8-27B-UD-IQ1_S.gguf", nextn=0, head=True)
        self.assertEqual([d for q, d in asked], [False])
        self.assertIn("36 vs 27", asked[0][0])
        self.assertEqual((c["mtp"], c["ctx"]), (False, 84992))
        self.assertIn("16,384 tokens with MTP on", text)
        c, asked, text = self.choose("Qwen3.8-27B-UD-IQ1_M.gguf", nextn=0, head=True)
        self.assertEqual((asked, c["mtp"], c["ctx"]), ([], False, 57344))                # not offered: it does not fit
        self.assertIn("does not fit", text)

    def test_the_1_bit_files_get_lmdash_profiles(self):
        P = load("make_profiles", "make-profiles.py")
        with tempfile.TemporaryDirectory() as t:
            profs = {}
            for name in ("Qwen3.8-27B-UD-IQ1_S.gguf", "Qwen3.8-27B-UD-IQ1_M.gguf"):
                p = write_gguf(os.path.join(t, name), {"token_embd.weight": MIB}, {"general.architecture": "qwen35", "qwen35.nextn_predict_layers": 0})
                with mock.patch.object(P.L, "load_tuned", lambda: {}), mock.patch.object(P.L, "load_state", lambda: {}):
                    profs.update(P.profiles_for({"path": p, "name": name, "dir": t}))
        self.assertEqual({k: (v["ctx"], v["cacheK"], "specType" in v) for k, v in profs.items()},
                         {"qwen3.8-27b-iq1s-84k": (84992, "q4_0", False), "qwen3.8-27b-iq1m-57k": (57344, "q4_0", False)})   # MTP off only

    def test_profiles_follow_the_entries(self):
        r = open(os.path.join(KIT, "README.md")).read()
        self.assertIn("bonsai2.5-27b-97k", r)
        for row in ("| Qwen3.8-27B-UD-IQ1_S, separate MTP head | on | 18,432 | 16,384", "| Qwen3.8-27B-UD-IQ1_M, separate MTP head | on | none: it does not fit",
                    "| Ternary-Bonsai-2.5-27B-PTQ1_0-mtp, q8_0 K/V cache | off / on | 53,248 / 27,648 | 53,248 / 26,624 |", "| Bonsai 2.5 27B | 62.3 (at 50,176) | 34.0 (at 97,280) |",
                    "| Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0-mtp | off | 96,256 | 96,256 |", "| Bonsai 2.5 27B Uncensored | 57.3 (at 50,176) | 34.1 (at 50,176) |"):
            self.assertIn(row, r)
        for f in ("README.md", "install-lmdash.sh", "make-profiles.py"):
            text = open(os.path.join(KIT, f)).read()
            for old in ("88,064", "88064", "-88k", "-mtp-41k", "41,984", "57,000 tokens", "34,816", "30,000 tokens", "390 MiB",
                        "estimated from the Uncensored", "not measured in this limit yet"):
                self.assertNotIn(old, text, (f, old))


class TestPolyStrataUsesTheGpu(unittest.TestCase):
    """After PolyStrata's engine has loaded the model, the launcher requires the engine's own line "loaded in X s; N of M
    routed experts in VRAM (G GiB)" with N > 0 (lab: Inkling 2 Mini 987 of 3072, Qwen 3.6 4529 of 10496). Without it, or
    with N = 0, it stops with a plain message instead of letting the model run slowly on the CPU."""
    LINES = ("strata-poly: loaded in 10.5 s; 987 of 3072 routed experts in VRAM (3.8 GiB), 9 CPU threads",
             "strata-poly: loaded in 11.1 s; 4529 of 10496 routed experts in VRAM (4.3 GiB), 9 CPU threads")

    def check(self, text):
        out = []
        with tempfile.TemporaryDirectory() as t:
            log = os.path.join(t, "engine.log")
            if text is not None:
                with open(log, "w") as f: f.write("strata-poly: STRATA_FDEC: decode attention ...\n" + text + "\n")
            with mock.patch("builtins.print", lambda *a, **k: out.append(" ".join(map(str, a)))):
                return L.poly_gpu_ok(log, wait_s=0), "\n".join(out)

    def test_its_load_line_with_experts_on_the_gpu_passes(self):
        for line, want in zip(self.LINES, ("987 of 3,072", "4,529 of 10,496")):
            ok, text = self.check(line)
            self.assertTrue(ok, line); self.assertIn(want, text)

    def test_no_experts_on_the_gpu_or_no_line_stops_it(self):
        for text in ("strata-poly: loaded in 10.5 s; 0 of 3072 routed experts in VRAM (0.0 GiB), 9 CPU threads", "strata-poly: ready for requests", None):
            ok, said = self.check(text)
            self.assertFalse(ok, text)
            self.assertIn("the model loaded without using the graphics card", said)

    def test_the_start_waits_for_it_before_warming_up(self):
        class P:
            def poll(self): return None
        p = P()
        with tempfile.TemporaryDirectory() as t:
            p.engine_log = os.path.join(t, "engine.log")
            warm = []
            for text, want in (("strata-poly: loaded in 10.5 s; 0 of 3072 routed experts in VRAM (0.0 GiB)", "no-gpu"), (self.LINES[0], "ok")):
                with open(p.engine_log, "w") as f: f.write(text + "\n")
                with mock.patch.object(L, "wait_ready", lambda *a, **k: True), mock.patch.object(L, "wait_loaded", lambda *a, **k: True), \
                     mock.patch.object(L, "warm_up", lambda *a, **k: warm.append(1) or True), mock.patch.object(L, "POLY_GPU_WAIT_S", 0), \
                     mock.patch("builtins.print"):
                    self.assertEqual(L.server_up(p, 8090, {"engine": "polystrata"}, poly=True), want)
            self.assertEqual(warm, [1])                                       # never warmed up on the CPU
        with mock.patch.object(L, "wait_ready", lambda *a, **k: True), mock.patch.object(L, "warm_up", lambda *a, **k: True):
            self.assertEqual(L.server_up(p, 8090, {}), "ok")                  # llama.cpp: no such check

    def test_start_poly_says_where_the_engine_log_is(self):
        made = []
        class FakeP:
            def __init__(self, *a, **k): made.append(self)
        with tempfile.TemporaryDirectory() as t, mock.patch.object(L, "LOG_DIR", t), mock.patch.object(L, "poly_pack", lambda m: "/p/pack"), \
             mock.patch.object(L, "poly_config", lambda m, c, port, pack, log: {"log": log}), mock.patch.object(L, "poly_python", lambda: "/py"), \
             mock.patch.object(L, "poly_terminal", lambda: t), mock.patch.object(L, "poly_lib_dirs", lambda: []), mock.patch.object(L.subprocess, "Popen", FakeP):
            p, _ = L.start_poly({"name": "x"}, {}, 8090, os.path.join(t, "server.log"))
            self.assertTrue(p.engine_log.startswith(t) and p.engine_log.endswith("engine.log"))


class TestTunePolyStrata(unittest.TestCase):
    """llm-tune measures the PolyStrata models too (until 11-28 it skipped them): the kit's exact launch config, the lab's
    hold (a prompt filling int(ctx * 0.97) - 600 tokens, then 2,048, then min(32,768, ctx / 3), each writing a few tokens;
    it holds only if all three answer and the server stays up) from the model's default context down (Kyle 11-28,
    latest: 131,072, then 65,536), stopping at the first that holds; the search for the largest context (Kyle 12-07)
    when asked first (--max-context), or when the larger context was chosen in the launcher. A context that does not fit
    only fails when a request grows (HTTP 400, no VRAM for the attention cache): starting is not enough. Saved where the
    launcher reads it."""
    INK = "Inkling-2-Mini-UD-Q3_K_XL.gguf"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.t = self.tmp.name

    def tearDown(self): self.tmp.cleanup()

    def model(self, name=INK, native=262144):
        p = write_gguf(os.path.join(self.t, name), {"token_embd.weight": MIB}, {"general.architecture": "x", "x.context_length": native})
        return {"path": p, "name": name, "size": 1, "dir": self.t, "repo": "x"}

    def test_the_launch_config_is_the_launchers_default(self):
        st = {"ram_budget_mib": 12032}
        with mock.patch.object(L, "meminfo", lambda: {"MemAvailable": 14000, "MemTotal": 15770}):
            c = L.poly_default_config(st, self.model())
            q = L.poly_default_config(st, self.model("Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf"))
        self.assertEqual((c["engine"], c["mtp"], c["draft_path"], c["small_card"], c["kv"]), ("polystrata", False, None, False, "q8_0"))
        self.assertEqual(c["experts_mib"], L.poly_ram_flag(self.INK, 12032, 14000))
        self.assertEqual((c["key"], q["key"], q["mtp"]), ("engine=polystrata,draft=off", "engine=polystrata,draft=on", True))
        self.assertEqual(L.setting_label("engine=polystrata,draft=off"), "PolyStrata, drafting off")
        self.assertEqual(L.setting_label("engine=polystrata,draft=on,small=on"), "PolyStrata, drafting on, small-card settings")

    def fake(self, fails=(), ends=(), gpu=True, short=(), overflow=()):
        """start / requests stand-ins: a context in `fails` answers the fill with HTTP 400 (the attention cache), one in
        `ends` has its server end after the fill; `short` / `overflow`: {ctx: how many fill attempts come out at 80% of
        the tokens asked for / are refused as longer than the context}. Records every start and request."""
        short, overflow = dict(short), dict(overflow)
        self.starts, self.asks, self.stopped = [], [], []
        test = self
        class P:
            def __init__(self, ctx): self.ctx, self.engine_log, self.ended = ctx, "/x/engine.log", False
            def poll(self): return 1 if self.ended else None
        def start_poly(model, c, port, log):
            p = P(c["ctx"]); test.starts.append((c["ctx"], c["mtp"], c.get("experts_mib"), c["kv"])); return p, ["argv"]
        bad = fails if callable(fails) else (lambda ctx: ctx in fails)
        def ask(n, max_tokens, offset=0, progress=None):
            p = T.CURRENT[0]; test.asks.append((p.ctx, n, max_tokens))
            if bad(p.ctx) and n > 30000:
                raise T.PolyError("HTTP 400: invalid request: no VRAM for the attention cache (8 MiB more)", kind="vram")
            if p.ctx in ends and n > 30000: p.ended = True
            if n > 0.9 * p.ctx and overflow.get(p.ctx):
                overflow[p.ctx] -= 1; raise T.PolyError("HTTP 400: request exceeds the context window", kind="overflow", prompt=p.ctx + 10)
            if n > 0.9 * p.ctx and short.get(p.ctx):
                short[p.ctx] -= 1; return {"prompt_n": int(n * 0.8), "pp": 330.0, "tg": 30.0, "wall_s": 1.0}
            return {"prompt_n": n, "pp": 330.0, "tg": 30.0 if n > 20000 else 40.0, "wall_s": 1.0}
        return [mock.patch.object(L, "start_poly", start_poly), mock.patch.object(L, "wait_ready", lambda *a, **k: True),
                mock.patch.object(L, "wait_loaded", lambda *a, **k: True), mock.patch.object(L, "poly_gpu_ok", lambda log, wait_s=None: gpu),
                mock.patch.object(L, "stop_server", lambda p: test.stopped.append(p)), mock.patch.object(T, "poly_ask", ask),
                mock.patch.object(T, "poly_calibrate", lambda: None), mock.patch.object(T.time, "sleep", lambda s: None),
                mock.patch.object(T, "mem", lambda idx: (100, 7790)), mock.patch.object(L, "meminfo", lambda: {"MemAvailable": 12000, "MemTotal": 15770})]

    def run_search(self, name=INK, native=262144, budget_min=None, **kw):
        m = self.model(name, native=native)
        c = {"engine": "polystrata", "mtp": False, "draft_path": None, "small_card": False, "kv": "q8_0", "experts_mib": None, "key": "engine=polystrata,draft=off"}
        import contextlib
        with contextlib.ExitStack() as es:
            for x in self.fake(**kw): es.enter_context(x)
            with mock.patch("builtins.print"): return T.poly_search(m, c, self.t, budget_min=budget_min)

    def run_fit(self, higher=False, name=INK, **kw):
        m = self.model(name)
        c = {"engine": "polystrata", "mtp": False, "draft_path": None, "small_card": False, "kv": "q8_0", "experts_mib": None, "key": "engine=polystrata,draft=off"}
        import contextlib
        with contextlib.ExitStack() as es:
            for x in self.fake(**kw): es.enter_context(x)
            with mock.patch("builtins.print"): return T.poly_fit(m, c, self.t, higher=higher)

    def test_the_quick_check_is_the_default_then_one_step_down(self):
        held, tried, note = self.run_fit()
        self.assertEqual((held, [t["ctx"] for t in tried]), (131072, [131072]))          # by default: its default, 131,072
        self.assertEqual(self.starts[0], (131072, False, None, "q8_0"))                   # the kit's launch config
        self.assertEqual([a for a in self.asks if a[0] == 131072],
                         [(131072, int(131072 * 0.97) - 600, 32), (131072, 2048, 64), (131072, min(32768, 131072 // 3), 64)])
        held, tried, note = self.run_fit(fails=(131072,))
        self.assertEqual((held, [t["ctx"] for t in tried]), (65536, [131072, 65536]))
        self.assertIn("attention cache", tried[0]["error"])
        self.assertEqual(len(self.stopped), 2)                                            # its own engine, each time
        held, tried, note = self.run_fit(name="Inkling-2-Mini-Uncensored-AD-IQ3_S.gguf")
        self.assertEqual((held, [t["ctx"] for t in tried]), (131072, [131072]))
        self.assertFalse(hasattr(T, "POLY_LADDER_HIGH"))                                  # no fixed 262K / 196K / 131K / 65K ladder (Kyle 12-07)

    Q4 = "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"

    def test_the_search_finds_the_largest_context_up_to_the_models_own_maximum(self):
        """Kyle 12-07: Qwen 4 is built for 1,048,576 tokens; the search starts at the estimate (the lab's 327,680 on a
        laptop like the lab's), tries the maximum once that holds, then halves the range to 65,536 above 262,144."""
        held, tried, note, sm = self.run_search(name=self.Q4, native=1048576, fails=lambda ctx: ctx > 700000)
        self.assertEqual([t["ctx"] for t in tried], [327680, 1048576, 655360, 851968, 720896])
        self.assertEqual((held, sm["lo"], sm["hi"], sm["native"], sm["done"]), (655360, 655360, 720896, 1048576, True))
        held, tried, note, sm = self.run_search(name=self.Q4, native=1048576)               # the maximum holds: two prompts
        self.assertEqual(([t["ctx"] for t in tried], held, sm["done"]), ([327680, 1048576], 1048576, True))
        held, tried, note, sm = self.run_search(native=262144, fails=(262144,))            # Inkling: from 262,144 down, then up
        self.assertEqual([t["ctx"] for t in tried], [262144, 131072, 196608, 229376])
        self.assertEqual((held, sm["hi"], sm["done"]), (229376, 262144, True))              # to 32,768 at and below 262,144
        held, tried, note, sm = self.run_search(native=262144, fails=lambda ctx: True)
        self.assertEqual(([t["ctx"] for t in tried], held, sm["done"]), ([262144, 131072, 65536], None, False))
        self.assertIn("no context held", note)

    def test_the_qwen4_bench_measures_both_sizes_and_saves_the_pick(self):
        """llm-tune --qwen4: each size's default config (IQ4_XS drafting off, IQ3_XXS its MTP block on), its default context
        filled, writing short and after a 48K prompt; the full search for UD-IQ4_XS; one prompt for UD-IQ3_XXS at the
        context UD-IQ4_XS did not hold; then the pick, saved where the launcher reads it."""
        q4, q3 = "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
        m4, m3 = self.model(q4, native=1048576), self.model(q3, native=1048576)
        import contextlib
        limit = {}
        with tempfile.TemporaryDirectory() as t, mock.patch.object(T, "TUNED", os.path.join(t, "tuned.json")), \
             mock.patch.object(L, "STATE_DIR", t), mock.patch.object(L, "LOG_DIR", t), mock.patch.object(L, "QWEN4_PICK_FILE", os.path.join(t, "pick.json")):
            with contextlib.ExitStack() as es:
                for x in self.fake(fails=lambda ctx: ctx > limit[T.CURRENT[0].name]): es.enter_context(x)
                real = L.start_poly
                def start_poly(model, c, port, log):
                    p, argv = real(model, c, port, log); p.name = model["name"]; return p, argv
                es.enter_context(mock.patch.object(L, "start_poly", start_poly))
                limit.update({q4: 700000, q3: 800000})
                with mock.patch("builtins.print"):
                    pick = T.qwen4_bench({"ram_budget_mib": 11264}, [m3, m4])
            tuned = json.load(open(os.path.join(t, "tuned.json")))
            r4, r3 = tuned[f"{q4}|engine=polystrata,draft=off"], tuned[f"{q3}|engine=polystrata,draft=on"]
            self.assertEqual([x["ctx"] for x in r4["tried"]], [262144, 327680, 1048576, 655360, 851968, 720896])   # from the lab's 327,680
            self.assertEqual((r4["max_ctx"], r4["search"]["hi"], r4["search"]["done"]), (655360, 720896, True))
            self.assertEqual([x["ctx"] for x in r3["tried"]], [262144, 720896])          # one prompt above the other's largest
            self.assertEqual(r3["max_ctx"], 720896)
            self.assertEqual(sorted(r4["speed"], key=int), ["256", "48000", str(int(262144 * 0.97) - 600)])
            self.assertEqual([(c, m) for c, m, e, k in self.starts][:1], [(262144, False)])  # IQ4_XS first, drafting off, its 262K default
            self.assertIn((262144, True), [(c, m) for c, m, e, k in self.starts])           # IQ3_XXS with its MTP block
            self.assertEqual(pick["pick"], q3); self.assertIn("larger context", pick["why"])
            self.assertEqual(L.qwen4_pick()["pick"], q3)

    def test_a_search_that_ran_out_of_time_goes_on_from_there(self):
        m = self.model(self.Q4, native=1048576)
        c = {"engine": "polystrata", "mtp": False, "draft_path": None, "small_card": False, "kv": "q8_0", "experts_mib": None, "key": "engine=polystrata,draft=off"}
        import contextlib
        with contextlib.ExitStack() as es:
            for x in self.fake(fails=lambda ctx: ctx > 700000): es.enter_context(x)
            with mock.patch("builtins.print"):
                held, tried, note, sm = T.poly_search(m, c, self.t, known_lo=655360, known_hi=851968)
        self.assertEqual([t["ctx"] for t in tried], [720896])                            # neither end tried again
        self.assertEqual((held, sm["lo"], sm["hi"], sm["done"]), (655360, 655360, 720896, True))

    def test_the_arena_search_finds_the_largest_ram_that_holds_in_fine_steps(self):
        """Kyle 12-07: "6gb is a huge drop from 8. Can it not tune finer?" From the estimate (the budget less Qwen 4's 5 GiB),
        up in 512 MiB while a fill holds, then 256 MiB between the largest that held and the smallest that did not."""
        m = self.model(self.Q4, native=1048576)
        c = {"engine": "polystrata", "mtp": False, "draft_path": None, "small_card": False, "kv": "q8_0", "experts_mib": 6912, "key": "engine=polystrata,draft=off"}
        import contextlib
        def run(limit, budget=12032, log_text=None, **kw):
            logp = os.path.join(self.t, "engine.log")
            with open(logp, "w") as f: f.write(log_text or "")
            with contextlib.ExitStack() as es:
                for x in self.fake(fails=lambda ctx: self.starts[-1][2] > limit): es.enter_context(x)
                real = L.start_poly
                def start_poly(model, cc, port, log):
                    p, argv = real(model, cc, port, log); p.engine_log = logp; return p, argv
                es.enter_context(mock.patch.object(L, "start_poly", start_poly))
                with mock.patch("builtins.print"): return T.poly_arena_search(m, c, 131072, self.t, budget, **kw)
        res = run(8000)                                                                 # the estimate: 12,032 less PolyStrata's own 4 GiB
        self.assertEqual([t["mib"] for t in res["tried"]], [7936, 8448, 8192])
        self.assertEqual((res["mib"], res["missed"], res["estimate"]), (7936, 8192, 7936))
        res = run(6500)                                                                 # the estimate does not hold: down, then up
        self.assertEqual([t["mib"] for t in res["tried"]], [7936, 7424, 6912, 6400, 6656])
        self.assertEqual(res["mib"], 6400)
        res = run(99999, log_text="strata-poly: host RAM pressure (avail=2149 MiB < soft_floor=3072 MiB): released 1536 MiB of engine host buffers\n")
        self.assertIsNone(res["mib"])                                                   # the engine gave RAM back: never "holds"
        self.assertIn("gave back 1,536 MiB", res["tried"][0]["why"])
        res = run(99999, budget=9216)                                                   # never above the budget less 1 GiB
        self.assertLessEqual(max(t["mib"] for t in res["tried"]), 8192); self.assertEqual(res["mib"], max(t["mib"] for t in res["tried"]))

    def test_the_launcher_uses_the_arena_tuned_for_its_context(self):
        key = f"{self.Q4}|engine=polystrata,draft=off"
        tuned = {key: {"max_ctx": 262144, "suggested": 131072, "arena": {"131072": {"mib": 7680, "budget": 12032}, "262144": {"mib": 7424, "budget": 12032}}}}
        with mock.patch.object(L, "load_tuned", lambda: tuned), mock.patch.object(L, "meminfo", lambda: {"MemAvailable": 14000}):
            self.assertEqual(L.poly_tuned_arena(self.Q4, False, 131072, 12032), 7680)
            self.assertEqual(L.poly_tuned_arena(self.Q4, False, 65536, 12032), 7680)      # what holds a longer prompt holds a shorter one
            self.assertEqual(L.poly_tuned_arena(self.Q4, False, 196608, 12032), 7424)
            self.assertIsNone(L.poly_tuned_arena(self.Q4, False, 524288, 12032))          # not tuned that far
            self.assertIsNone(L.poly_tuned_arena(self.Q4, False, 131072, 11264))          # another RAM setting
            self.assertIsNone(L.poly_tuned_arena(self.Q4, True, 131072, 12032))           # another drafting setting
            mib, how = L.poly_auto_arena(self.Q4, False, 131072, {})                    # a cap: never more than held here
            self.assertEqual(mib, 7680); self.assertIn("held on this laptop", how)
            mib, how = L.poly_auto_arena(self.Q4, False, 524288, {})                    # not measured that far: PolyStrata sizes itself
            self.assertIsNone(mib); self.assertIn("takes what is free", how)

    def test_the_search_starts_from_this_laptops_memory_and_keeps_to_its_time(self):
        m = self.model(self.Q4, native=1048576)
        c = {"mtp": False}
        self.assertEqual(T.poly_estimate(m, c, 7790, 12000)[0], 327680)                     # a card and RAM like the lab's (12-08)
        est, why = T.poly_estimate(m, c, 6500, 12000)                                       # less GPU memory free here
        self.assertLess(est, 327680); self.assertEqual(est % 32768, 0); self.assertIn("6,500 MiB", why)
        est, why = T.poly_estimate(m, c, 7790, 4000)                                        # little RAM free now: its default
        self.assertEqual(est, 262144); self.assertIn("RAM", why)
        with mock.patch.dict(L.POLY[self.Q4], ctx_lab_max=917504):
            self.assertEqual(T.poly_estimate(m, c, 7790, 12000)[0], 917504)                 # the lab's own search result
        held, tried, note, sm = self.run_search(name=self.Q4, native=1048576, budget_min=20)   # 1,048,576 would not finish in time
        self.assertEqual(([t["ctx"] for t in tried], held, sm["done"]), ([327680], 327680, False))
        self.assertIn("time limit", note); self.assertIn("1,048,576", note)

    def test_a_server_that_ends_does_not_hold_and_no_context_at_all_is_said(self):
        held, tried, note = self.run_fit(ends=(131072,))
        self.assertEqual(held, 65536)
        held, tried, note = self.run_fit(name="Inkling-2-Mini-Uncensored-AD-IQ3_S.gguf", fails=(131072, 65536))
        self.assertEqual((held, [t["ctx"] for t in tried]), (None, [131072, 65536]))
        self.assertIn("65,536", note)
        held, tried, note = self.run_fit(fails=(131072, 65536))
        self.assertEqual((held, [t["ctx"] for t in tried]), (None, [131072, 65536]))

    def test_the_search_runs_when_more_context_was_chosen_in_the_launcher(self):
        """Kyle 11-28 (latest): the fill test checks the default, 131,072; the larger context only when it was chosen (the
        launcher's "Use up to 262,144 tokens?", remembered for the model) or asked for in llm-tune -- and then (Kyle 12-07)
        by the search for the largest context, measured again until a search has finished."""
        m = self.model()
        chose = {"ram_budget_mib": 12032, "models": {self.INK: {"more_ctx": True}}}
        with mock.patch.object(L, "meminfo", lambda: {"MemAvailable": 14000, "MemTotal": 15770}):
            plain, = T.poly_settings({"ram_budget_mib": 12032}, m)
            mine, = T.poly_settings(chose, m)
            on = dict(L.poly_default_config(chose, m), mtp=True)
        self.assertEqual((L.poly_default_ctx(m, plain[0]), L.poly_default_ctx(m, plain[0], chose)), (131072, 262144))
        self.assertEqual(L.poly_default_ctx(m, on, chose), 131072)                       # drafting on: 131,072 is the most it holds
        self.assertEqual([T.poly_ladder(m, plain[0])[0], T.poly_ladder(m, mine[0])[0]], [131072, 262144])
        self.assertEqual((plain[0]["search"], mine[0]["search"]), (False, True))            # chosen: the search
        held = {"max_ctx": 131072, "suggested": 131072, "ladder_top": 131072, "speed": {"256": {}}}
        with mock.patch.object(T, "SEARCH", [False]):
            self.assertEqual(T.poly_needs(held, "fit", top=131072)[0], False)
            self.assertEqual(T.poly_needs(held, "fit", top=262144)[0], True)               # chosen: measured again
            self.assertEqual(T.poly_needs(held, "fit", search=True)[0], True)              # no finished search yet
            self.assertEqual(T.poly_needs(dict(held, search={"done": True}), "fit", search=True)[0], False)
            self.assertEqual(T.poly_needs(dict(held, ladder_top=262144), "fit", top=262144)[0], False)   # 262,144 measured: it did not hold
            self.assertEqual(T.poly_needs(None, "fit", top=262144)[0], True)
        with mock.patch.object(T, "SEARCH", [True]):                                       # --max-context
            self.assertEqual(T.poly_needs(held, "fit")[0], True)

    def test_a_fill_that_comes_out_short_is_sent_again_and_never_counted_as_holding(self):
        """The prompt is sized from a calibration on another part of the text: if the server counts it well short of the
        context (under 94%), the top of the cache was never tested. It is sized again from that count and sent once
        more; still short, the context is not measured at all (neither held nor failed)."""
        held, tried, note = self.run_fit(short={131072: 1})
        self.assertEqual(held, 131072)
        self.assertEqual(len([a for a in self.asks if a[1] > 100000]), 2)                 # sent again, then right
        held, tried, note = self.run_fit(short={131072: 2})
        self.assertEqual((held, len(tried)), (None, 1)); self.assertTrue(tried[0]["unmeasured"])
        self.assertIn("not measured", note)

    def test_a_prompt_longer_than_the_context_is_a_sizing_error_not_a_miss(self):
        held, tried, note = self.run_fit(overflow={131072: 1})
        self.assertEqual(held, 131072)                                                    # sized again from the server's count
        held, tried, note = self.run_fit(overflow={131072: 2})
        self.assertEqual((held, len(tried)), (None, 1)); self.assertTrue(tried[0]["unmeasured"])

    def test_the_server_says_which_kind_of_refusal(self):
        import io, urllib.error
        def http(body):
            return urllib.error.HTTPError("u", 400, "Bad Request", {}, io.BytesIO(body.encode()))
        for body, kind, prompt in (('{"error": "invalid request: no VRAM for the attention cache (8 MiB more)"}', "vram", None),
                                   ('{"error": "request exceeds the context window: prompt (263000 tokens) leaves no room"}', "overflow", 263000),
                                   ('{"error": "malformed"}', "error", None)):
            def raise_it(*a, body=body, **k): raise http(body)
            with mock.patch.object(T, "post", raise_it):
                with self.assertRaises(T.PolyError) as cm: T.poly_post({})
            self.assertEqual((cm.exception.kind, cm.exception.prompt), (kind, prompt), body)
        def gone(*a, **k): raise ConnectionResetError("reset")
        with mock.patch.object(T, "post", gone):
            with self.assertRaises(T.PolyError) as cm: T.poly_post({})
        self.assertEqual(cm.exception.kind, "ended")                                      # the server went away mid-request

    def test_each_start_waits_for_the_last_engines_gpu_memory(self):
        """PolyStrata sizes its expert cache to the VRAM free when it starts: an engine still ending would shrink it."""
        seen = iter([3000, 2500, 400, 400])
        with mock.patch.object(T, "mem", lambda idx: (next(seen), 0)), mock.patch.object(T, "BASE_USED", [300]), \
             mock.patch.object(T.time, "sleep", lambda s: None), mock.patch("builtins.print"):
            self.assertTrue(T.wait_gpu_free("0", timeout=60))
        with mock.patch.object(T, "mem", lambda idx: (3000, 0)), mock.patch.object(T, "BASE_USED", [300]), \
             mock.patch.object(T.time, "time", iter(range(0, 10000, 30)).__next__), mock.patch.object(T.time, "sleep", lambda s: None), \
             mock.patch("builtins.print"):
            self.assertFalse(T.wait_gpu_free("0", timeout=60))

    def test_it_stops_when_the_model_loaded_without_the_gpu(self):
        held, tried, note = self.run_fit(gpu=False)
        self.assertEqual((held, len(tried)), (None, 1))
        self.assertIn("without using the graphics card", note)

    def test_the_result_is_saved_where_the_launcher_reads_it(self):
        m = self.model()
        import contextlib
        with tempfile.TemporaryDirectory() as t, mock.patch.object(T, "TUNED", os.path.join(t, "tuned.json")), \
             mock.patch.object(L, "STATE_DIR", t), mock.patch.object(L, "LOG_DIR", t), mock.patch.object(T, "SEARCH", [True]):
            with contextlib.ExitStack() as es:
                for x in self.fake(fails=lambda ctx: ctx > 200000): es.enter_context(x)
                with mock.patch("builtins.print"):
                    c = L.poly_default_config({"ram_budget_mib": 12032}, m)
                    rec = T.tune_one("srv", m, c, c["key"], 0, "GPU", "both", False)
            saved = json.load(open(os.path.join(t, "tuned.json")))
            r = saved[f"{self.INK}|engine=polystrata,draft=off"]
            self.assertEqual((r["max_ctx"], r["suggested"], r["engine"], r["ladder_top"]), (196608, 131072, "polystrata", 229376))   # proposed: the default
            self.assertEqual(sorted(int(d) for d in r["speed"]), [256, 24576, int(131072 * 0.97) - 600])   # on the first that held
            self.assertEqual([x["ctx"] for x in r["tried"]], [262144, 131072, 196608, 229376])
            self.assertEqual((r["search"]["lo"], r["search"]["hi"], r["search"]["done"]), (196608, 229376, True))
            # the launcher proposes it, and says where it came from
            printed = []
            with mock.patch.object(L, "load_tuned", lambda: saved), mock.patch.object(L, "yes", lambda q, default=True: default), \
                 mock.patch.object(L, "ask", lambda q, default=None: default), mock.patch.object(L, "scan_models", lambda st: [m]), \
                 mock.patch.object(L, "meminfo", lambda: {"MemAvailable": 14000, "MemTotal": 15770}), \
                 mock.patch("builtins.print", lambda *a, **k: printed.append(" ".join(map(str, a)))):
                c2 = L.choose_poly({"ram_budget_mib": 12032}, m)
            self.assertEqual(c2["ctx"], 131072)
            self.assertIn("Measured on this machine (llm-tune", "\n".join(printed))
            self.assertIn("More is possible: up to 196,608 tokens (held here)", "\n".join(printed))   # the larger choice: what held here
            self.assertEqual(T.poly_needs(r, "both"), (False, False))
            with mock.patch.object(T, "SEARCH", [False]): self.assertEqual(T.poly_needs(dict(r, ladder_top=131072), "both"), (False, False))
            self.assertEqual(T.poly_needs(dict(r, search=None), "both")[0], True)               # --max-context: no finished search yet

    def test_speed_on_a_record_the_fit_alone_made(self):
        """llm-tune --auto fits only; a later llm-tune --speed measures the speeds on that record (string depth keys, as
        JSON keeps them; until 11-28 this raised "keywords must be strings" after the server had run)."""
        import contextlib
        m = self.model()
        with tempfile.TemporaryDirectory() as t, mock.patch.object(T, "TUNED", os.path.join(t, "tuned.json")), \
             mock.patch.object(L, "STATE_DIR", t), mock.patch.object(L, "LOG_DIR", t), \
             mock.patch.object(L, "meminfo", lambda: {"MemAvailable": 14000, "MemTotal": 15770}):
            with contextlib.ExitStack() as es:
                for x in self.fake(): es.enter_context(x)
                with mock.patch("builtins.print"):
                    c = L.poly_default_config({"ram_budget_mib": 12032}, m)
                    T.tune_one("srv", m, c, c["key"], 0, "GPU", "fit", False)            # what --auto does
                    r = json.load(open(os.path.join(t, "tuned.json")))[f"{self.INK}|{c['key']}"]
                    self.assertEqual((r["suggested"], r["speed"], r["ladder_top"]), (131072, None, 131072))
                    T.tune_one("srv", m, c, c["key"], 0, "GPU", "speed", False)          # llm-tune --speed later
            r = json.load(open(os.path.join(t, "tuned.json")))[f"{self.INK}|{c['key']}"]
            self.assertEqual(sorted(r["speed"], key=int), ["256", "24576"])
            self.assertEqual(r["suggested"], 131072)

    def fill_server(self, ctx, chars_per_token, counts=True):
        """A stand-in PolyStrata server: it counts a prompt's tokens at its own rate (not the calibration's), answers
        /v1/messages/count_tokens when `counts`, and refuses a prompt longer than the context with its 400."""
        import io, urllib.error
        sent = []
        def post(path, body, timeout=3600):
            text = body["messages"][0]["content"]
            n = int(len(text) / chars_per_token) + 12                               # + the chat template's tokens
            if path == "/v1/messages/count_tokens":
                if not counts: raise urllib.error.HTTPError("u", 404, "Not Found", {}, io.BytesIO(b"{}"))
                return {"input_tokens": n}
            sent.append(n)
            if n > ctx:
                raise urllib.error.HTTPError("u", 400, "Bad Request", {}, io.BytesIO(
                    f'{{"error": "request exceeds the context window: prompt ({n} tokens) leaves no room to answer"}}'.encode()))
            return {"timings": {"prompt_n": n, "prompt_per_second": 330.0, "predicted_per_second": 30.0}}
        return post, sent

    def run_hold(self, post, ctx, calibrate=False):
        class P:
            engine_log = "/x/engine.log"
            def poll(self): return None
        with mock.patch.object(T, "post", post), mock.patch.object(T, "poly_start", lambda m, c, x, d: (P(), "")), \
             mock.patch.object(T, "stop", lambda: None), mock.patch.object(T, "Progress", lambda *a, **k: contextlib.nullcontext()), \
             mock.patch("builtins.print"):
            T._CPT[0] = 3.4; T.COUNT[0] = None
            return T.poly_hold({"name": self.INK}, {}, ctx, self.t, [not calibrate])

    def test_the_fill_is_counted_by_the_server_and_never_overflows(self):
        """Seen on the laptop (11-28): a 4,000-token calibration came out 5% off, the 131,072 fill overflowed, and the
        retry was sized the wrong way and overflowed more: nothing ever held. Now the server counts the prompt
        (/v1/messages/count_tokens) and the fill is sized to it; without that endpoint, an overflow is corrected the
        right way (fewer characters per token)."""
        import contextlib
        globals()["contextlib"] = contextlib
        for cpt in (3.27, 3.53):                                                # 4% denser, 4% sparser than 3.4
            post, sent = self.fill_server(131072, cpt)
            rec = self.run_hold(post, 131072)
            self.assertTrue(rec["ok"], (cpt, rec.get("error")))
            self.assertEqual(len([n for n in sent if n > 100000]), 1, sent)      # one long prompt, right the first time
            self.assertTrue(0.94 * 131072 <= rec["steps"][0]["prompt_n"] <= 131072, rec["steps"][0])
        post, sent = self.fill_server(131072, 3.27, counts=False)                # no counting: estimated, corrected the right way
        rec = self.run_hold(post, 131072)
        self.assertTrue(rec["ok"], rec.get("error"))
        self.assertTrue(all(n <= 131072 for n in sent[-3:]), sent)
        self.assertGreaterEqual(rec["steps"][0]["prompt_n"], 0.94 * 131072)
        post, sent = self.fill_server(131072, 3.53, counts=False)                # sparser: short, sized again
        rec = self.run_hold(post, 131072)
        self.assertTrue(rec["ok"], rec.get("error"))

    def test_the_fill_shows_progress_and_the_time_is_said_up_front(self):
        self.assertIn("at 131,072 tokens, the default", T.POLY_TIME_NOTE); self.assertIn("about 3-7 minutes", T.POLY_TIME_NOTE)
        asked, said = [], []
        class TTY:
            def isatty(self): return True
        with mock.patch.object(L, "yes", lambda q, default=True: asked.append((q, default)) or True), mock.patch.object(T.sys, "stdin", TTY()), \
             mock.patch("builtins.print", lambda *a, **k: said.append(" ".join(map(str, a)))):
            self.assertTrue(T.ask_search())
        self.assertEqual(asked, [("Also find the largest context?", False)])
        self.assertIn(f"{T.SEARCH_BUDGET_MIN} (its limit)", "\n".join(said)); self.assertIn("1,048,576", "\n".join(said))   # the time, said up front
        with mock.patch.object(T.sys, "stdin", None): self.assertFalse(T.ask_search())
        import time as _time
        out = []
        with mock.patch("builtins.print", lambda *a, **k: out.append(" ".join(map(str, a)))):
            with T.Progress("reading the prompt", 250000, every=0.05):
                _time.sleep(0.2)
        self.assertTrue(any("reading the prompt" in l and "so far" in l for l in out), out)

    def test_ctrl_c_stops_its_own_engine_by_pid(self):
        stopped = []
        class P: pass
        p = P()
        T.CURRENT[0] = p
        with mock.patch.object(L, "stop_server", lambda x: stopped.append(x)), mock.patch.object(T.time, "sleep", lambda s: None):
            T.stop()
        self.assertEqual((stopped, T.CURRENT[0]), ([p], None))
        import inspect
        self.assertIn("os.killpg(p.pid", inspect.getsource(L.stop_server))               # its own process group, by the PID it started
        self.assertIn("CURRENT[0] = p", inspect.getsource(T.poly_start))


ANCHOR_RUNNER = r"""
import fs from "node:fs"; import path from "node:path"; import { pathToFileURL } from "node:url";
const spec = JSON.parse(fs.readFileSync(process.argv[1], "utf8"));
const dst = path.join(spec.tmp, "anchor-" + path.basename(spec.file).replace(/\.js$/, ".mjs"));
fs.copyFileSync(spec.file, dst);
const client = { session: { messages: async ({ path: p }) => ({ data: spec.store[p.id] }), todo: async () => ({ data: [] }) } };
const mod = await import(pathToFileURL(dst).href);
const hooks = await Object.values(mod)[0]({ client, directory: spec.tmp }, { dir: spec.tmp, parts: spec.parts });
const out = [];
for (const [op, ...a] of spec.ops) {
  if (op === "compacting") { const o = { context: [] }; await hooks["experimental.session.compacting"]({ sessionID: a[0] }, o); out.push(o.context); }
  else if (op === "view") { const o = { messages: a[0] }; await hooks["experimental.chat.messages.transform"]({}, o); out.push(o.messages); }
}
console.log(JSON.stringify(out));
"""


class TestAtomicChatInkling(unittest.TestCase):
    """Kyle 11-28: AtomicChat's uncensored edit of Inkling 2 Mini, downloadable and selectable as an experimental option
    (never a default or a recommended pick): the same engine and settings as stock Inkling 2 Mini (PolyStrata, full
    quality, K/V q8_0, drafting off, 131,072 tokens until measured, its sampling), and the task driver as for stock Inkling."""
    NAME = "Inkling-2-Mini-Uncensored-AD-IQ3_S.gguf"
    STOCK = "Inkling-2-Mini-UD-Q3_K_XL.gguf"

    def test_the_download_is_pinned_and_checked(self):
        d = next(d for d in L.DOWNLOADS if d["files"][0][0] == self.NAME)
        self.assertEqual((d["repo"], d["rev"], d["needs"]), ("AtomicChat/Inkling-2-Mini-Uncensored-GGUF", "c5667da36fe35da026fbee394d00547a921e98ab", "polystrata"))
        self.assertEqual(d["files"], [(self.NAME, 13340510176, "23a8e6792481b6f1d0ebad51399e9ee2a2c2be8525b09ed1ae6737811159f892")])
        self.assertIn("experimental", d["label"].lower())
        self.assertNotIn("new", d)                                            # not offered at start: only in the download menu (d)
        self.assertTrue(L.download_advice(d, {"ram_budget_mib": 12032}).startswith("experimental"))   # never "recommended"

    def test_it_runs_like_stock_inkling(self):
        a, b = L.POLY[self.NAME], L.POLY[self.STOCK]
        for k in ("kv", "draft_kind", "draft_file", "draft_default", "small_card", "sampling"):
            self.assertEqual(a[k], b[k], k)
        self.assertEqual((a["ctx"], a["ctx_src"], a.get("ctx_max"), a["experimental"]), (131072, "expected", None, True))
        self.assertNotEqual(a["family"], b["family"])                         # never compared with stock's sizes, never its pick
        self.assertAlmostEqual(a["arena_gb"], 11.59, places=2)                # its routed experts, from the file's header
        self.assertEqual(L.engine_of({"name": self.NAME}), "polystrata")
        self.assertEqual(L.the_setup(), "task-driver")                          # the one setup, as for every model
        self.assertNotEqual(L.poly_pack.__code__, None)
        st = {"ram_budget_mib": 12032}
        with mock.patch.object(L, "meminfo", lambda: {"MemAvailable": 14000, "MemTotal": 15770}):
            c = L.poly_default_config(st, {"name": self.NAME, "path": "/m/" + self.NAME, "dir": "/m"})
        self.assertEqual((c["mtp"], c["kv"], c["small_card"], c["key"]), (False, "q8_0", False, "engine=polystrata,draft=off"))

    def test_it_is_labelled_experimental(self):
        b = L.blurb({"name": self.NAME})
        self.assertTrue(b.startswith("Experimental") and "AtomicChat" in b and "refuses" in b, b)
        r = open(os.path.join(KIT, "README.md")).read()
        self.assertIn("Experimental: an uncensored edit of Inkling 2 Mini by AtomicChat", r)
        self.assertIn("Inkling-2-Mini-Uncensored-AD-IQ3_S.gguf", r)
        with tempfile.TemporaryDirectory() as t:
            p = write_gguf(os.path.join(t, self.NAME), {"token_embd.weight": MIB}, {"general.architecture": "inkling2_loop", "inkling2_loop.context_length": 1048576})
            m = {"path": p, "name": self.NAME, "size": 1, "dir": t, "repo": "x"}
            printed = []
            with mock.patch.object(L, "yes", lambda q, default=True: default), mock.patch.object(L, "ask", lambda q, default=None: default), \
                 mock.patch.object(L, "meminfo", lambda: {"MemAvailable": 14000, "MemTotal": 15770}), mock.patch.object(L, "scan_models", lambda st: [m]), \
                 mock.patch.object(L, "load_tuned", lambda: {}), mock.patch("builtins.print", lambda *a, **k: printed.append(" ".join(map(str, a)))):
                c = L.choose_poly({"ram_budget_mib": 12032}, m)
        self.assertEqual((c["ctx"], c["mtp"]), (131072, False))
        self.assertIn("expected from stock Inkling 2 Mini", "\n".join(printed))
        self.assertNotIn("Use up to", "\n".join(printed))


class TestBonsaiMtpOff(unittest.TestCase):
    """Kyle 11-28: Bonsai 2.5 27B (stock and Uncensored) defaults to MTP off at its full measured context (97,280 /
    96,256); MTP on stays an option at 50,176. On the same 3 problems, MTP on both ways and only the context differing,
    the 50K runs compacted 6-15 times against 0-2 at 97K, wrote about twice the tokens and took 1.7-3.4x as long, for
    the same quality (2/3 both): MTP's faster writing did not make up for the extra work."""
    def choose(self, name, tuned=None, mem=None):
        with tempfile.TemporaryDirectory() as t:
            p = write_gguf(os.path.join(t, name), {"token_embd.weight": MIB}, {"general.architecture": "qwen35", "qwen35.nextn_predict_layers": 1})
            m = {"path": p, "name": name, "size": 1, "dir": t, "repo": "x"}
            asked, printed = [], []
            with mock.patch.object(L, "load_tuned", lambda: tuned or {}), mock.patch.object(L, "yes", lambda q, default=True: asked.append((q, default)) or default), \
                 mock.patch.object(L, "ask", lambda q, default=None: default), mock.patch("builtins.print", lambda *a, **k: printed.append(" ".join(map(str, a)))):
                c = L.choose({"models": {name: mem}} if mem else {}, m)
            return c, [(q, d) for q, d in asked if "MTP" in q], "\n".join(printed)

    def test_off_by_default_at_the_full_context(self):
        for name, off in (("Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf", 97280), ("Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0-mtp.gguf", 96256)):
            self.assertIs(L.RECOMMENDED[name]["mtp_default"], False)
            c, asked, text = self.choose(name)
            self.assertEqual(([d for q, d in asked], c["mtp"], c["ctx"]), ([False], False, off), name)
            self.assertIn("the smaller context it leaves made our runs take 2 to 3 times longer overall", asked[0][0])
            c, asked, text = self.choose(name, mem={"draft": True})                   # turned on: its own lower context
            self.assertEqual((c["mtp"], c["ctx"]), (True, 50176), name)

    def test_a_fit_measured_here_does_not_turn_it_back_on(self):
        name = "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"
        k_on = L.setting_key(name, True, False)
        c, asked, text = self.choose(name, tuned={f"{name}|{k_on}": {"max_ctx": 53248, "suggested": 50176}})
        self.assertEqual([d for q, d in asked], [False])

    def test_the_readme_says_so(self):
        r = open(os.path.join(KIT, "README.md")).read()
        self.assertIn("Bonsai 2.5 27B (both files) has MTP off by default", r)
        self.assertIn("2 to 3 times longer overall", r)


class TestDraftingOffWhereSlower1128(unittest.TestCase):
    """Kyle's rule ("don't add drafting as default if it makes it slower in any tests"): Bonsai 2 9B's MTP file read the
    prompt slower with MTP on (1,403 vs 1,729 tokens/s), and the EXL3 model's 40K prompt took longer with it (105.4 vs
    103.2 s) while its head cuts the context to about 25,600 from 43,008: both off by default, on as the option. Ornith
    1.5 9B is not measured: it stays on. After this, MTP / drafting is on by default for Qwen 3.6 and Ornith 1.5 9B only."""
    def test_bonsai_2_9b_mtp_off(self):
        name = "Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf"
        self.assertIs(L.RECOMMENDED[name]["mtp_default"], False)
        with tempfile.TemporaryDirectory() as t:
            p = write_gguf(os.path.join(t, name), {"token_embd.weight": MIB}, {"general.architecture": "qwen35", "qwen35.nextn_predict_layers": 1})
            m = {"path": p, "name": name, "size": 1, "dir": t, "repo": "x"}
            asked, printed = [], []
            with mock.patch.object(L, "load_tuned", lambda: {}), mock.patch.object(L, "yes", lambda q, default=True: asked.append((q, default)) or default), \
                 mock.patch.object(L, "ask", lambda q, default=None: default), mock.patch("builtins.print", lambda *a, **k: printed.append(" ".join(map(str, a)))):
                c = L.choose({}, m)
        mq = [(q, d) for q, d in asked if "MTP" in q]
        self.assertEqual(([d for q, d in mq], c["mtp"], c["ctx"]), ([False], False, 262144))
        self.assertIn("1,403 vs 1,729", mq[0][0])
        self.assertNotIn("With MTP on, an 8 GB card holds only", "\n".join(printed))   # the same context either way: no such note

    def test_the_drafting_on_defaults_left(self):
        on = [n for n, r in L.RECOMMENDED.items() if "mtp_on" in r and r.get("mtp_default", True) and r.get("mtp_on")]
        self.assertEqual(on, ["Ornith-1.5-9B-Q4_K_M.gguf"])
        self.assertEqual(L.mtp_speed("Ornith-1.5-9B-Q4_K_M.gguf"), "not measured yet")
        self.assertEqual([n for n, i in L.POLY.items() if i["draft_default"]], [n for n in L.POLY if n.startswith(("Qwen3.6", "Qwen4-35B-A3B-UD-IQ3_XXS"))])
        self.assertFalse(any(r.get("mtp_default", True) for r in L.EXL3_RECOMMENDED.values()))
        r = open(os.path.join(KIT, "README.md")).read()
        self.assertIn("On by default: Qwen 3.6 and Qwen 4 UD-IQ3_XXS (PolyStrata), and Ornith 1.5 9B (not measured yet).", r)


class TestStartupCheck(unittest.TestCase):
    """Kyle 11-28: at start, the launcher offers to download the suggested models that are missing (all at once, in the
    background, one at a time, through the hash-checked download path), then asks whether to tune each one when its
    download finishes, then offers to tune the downloaded models whose default config has no tuning data. Answers are
    remembered; nothing is asked without a terminal; a tune never runs while a model is running."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.t = self.tmp.name
        self.p = [mock.patch.object(L, "STATE_DIR", self.t), mock.patch.object(L, "QUEUE", os.path.join(self.t, "queue.json")),
                  mock.patch.object(L, "TUNE_PID", os.path.join(self.t, "tune.pid")),
                  mock.patch.object(L, "SESSIONS", os.path.join(self.t, "sessions")), mock.patch.object(L, "save_state", lambda st: None)]
        for x in self.p: x.start()

    def tearDown(self):
        for x in self.p: x.stop()
        self.tmp.cleanup()

    def model(self, name):
        p = write_gguf(os.path.join(self.t, name), {"token_embd.weight": MIB}, {"general.architecture": "x", "x.context_length": 262144})
        return {"path": p, "name": name, "size": 1, "dir": self.t, "repo": "x"}

    def names(self, ds): return [d["files"][0][0] for d in ds]

    def test_the_suggested_models_are_the_picks_not_the_experimental_ones(self):
        with mock.patch.object(L, "poly_installed", lambda: True):
            got = self.names(L.suggested_missing({"ram_budget_mib": 12032}, []))
        self.assertEqual(got, ["Ternary-Bonsai-2.5-27B-PTQ1_0.gguf", "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",   # Qwen 4 first (12-07)
                               "Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf",                                              # no Ornith (obsolete, 12-08)
                               "gemma-4-26B-A4B-it-UD-Q3_K_M.gguf", "Inkling-2-Mini-UD-Q3_K_XL.gguf"])
        self.assertNotIn("Inkling-2-Mini-Uncensored-AD-IQ3_S.gguf", got)
        with mock.patch.object(L, "poly_installed", lambda: False):
            self.assertEqual(self.names(L.suggested_missing({}, [])), ["Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"])   # PolyStrata missing: its models wait
        have = [self.model("Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"), self.model("Inkling-2-Mini-UD-Q2_K_XL.gguf")]
        with mock.patch.object(L, "poly_installed", lambda: True):
            got = self.names(L.suggested_missing({"ram_budget_mib": 12032}, have))
        self.assertNotIn("Ternary-Bonsai-2.5-27B-PTQ1_0.gguf", got); self.assertNotIn("Inkling-2-Mini-UD-Q3_K_XL.gguf", got)   # a file of that model is there

    def check(self, st, answers, models=(), missing=None, untuned=None, free=10**12, tty=True):
        asked, started, ran = [], [], []
        class TTY:
            def isatty(self): return tty
        def ask(q, default=None):
            asked.append(q); return answers.pop(0) if answers else default
        miss = missing if missing is not None else [d for d in L.DOWNLOADS if d["files"][0][0] == "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"]
        with mock.patch.object(L.sys, "stdin", TTY()), mock.patch.object(L, "ask", ask), mock.patch.object(L, "suggested_missing", lambda st, m=None: miss), \
             mock.patch.object(L, "untuned_configs", lambda st, m=None: untuned or []), mock.patch.object(L, "disk_free", lambda p=None: free), \
             mock.patch.object(L, "start_worker", lambda: started.append(1)), mock.patch.object(L, "run_tunes_now", lambda names: ran.append(names) or 0), \
             mock.patch("builtins.print"):
            L.startup_check(st, list(models))
        return asked, started, ran

    def test_the_question_flow(self):
        st = {}
        asked, started, ran = self.check(st, ["y", "y"])
        self.assertEqual(len(asked), 2)
        self.assertTrue(asked[0].startswith("Download all 1 (") and "never" in asked[0], asked)
        self.assertTrue(asked[1].startswith("Tune each model automatically when its download finishes?"), asked)
        q = L.load_queue()
        self.assertEqual(([d["key"] for d in q["downloads"]], q["auto_tune"], started), (["Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"], True, [1]))
        self.assertTrue(all(d["status"] == "queued" for d in q["downloads"]))
        # untuned configs: offered, run one at a time through llm-tune
        un = [({"name": "Inkling-2-Mini-UD-Q3_K_XL.gguf"}, "engine=polystrata,draft=off", 7)]
        asked, started, ran = self.check({}, ["y"], missing=[], untuned=un)
        self.assertEqual(asked, ["Tune these now? (about 7 min) [y = yes, n = not now, never = never ask]"])
        self.assertEqual(ran, [["Inkling-2-Mini-UD-Q3_K_XL.gguf"]])

    def test_answers_are_remembered(self):
        st = {}
        asked, started, _ = self.check(st, ["n"])
        self.assertEqual((len(asked), started), (1, []))
        asked, _, _ = self.check(st, [])                                     # the same set: not asked again
        self.assertEqual(asked, [])
        more = [d for d in L.DOWNLOADS if d["files"][0][0] in ("Ternary-Bonsai-2.5-27B-PTQ1_0.gguf", "Inkling-2-Mini-UD-Q3_K_XL.gguf")]
        asked, _, _ = self.check(st, ["n"], missing=more)                     # something changed: asked again
        self.assertEqual(len(asked), 1)
        asked, _, _ = self.check(st, ["never"], missing=more[:1] + more[1:] + [d for d in L.DOWNLOADS if d["files"][0][0] == "gemma-4-26B-A4B-it-UD-Q3_K_M.gguf"])
        asked, _, _ = self.check(st, [], missing=more, untuned=[({"name": "x.gguf"}, "k", 10)])
        self.assertEqual(asked, [])                                          # never ask: nothing, ever

    def test_no_terminal_no_questions_and_not_enough_disk(self):
        asked, started, ran = self.check({}, ["y", "y"], tty=False)
        self.assertEqual((asked, started, ran), ([], [], []))
        out = []
        with mock.patch("builtins.print", lambda *a, **k: out.append(" ".join(map(str, a)))):
            pass
        asked, started, _ = self.check({}, ["y"], free=10**9)                 # 1 GB free: not offered, said why
        self.assertEqual((asked, started), ([], []))

    def test_the_queue_downloads_one_at_a_time_and_stops_on_a_full_disk(self):
        ds = [d for d in L.DOWNLOADS if d["files"][0][0] in ("Ternary-Bonsai-2.5-27B-PTQ1_0.gguf", "Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf", "gemma-4-26B-A4B-it-UD-Q3_K_M.gguf")]
        q = L.new_queue(ds, auto_tune=False)
        got = []
        def fetch(d):
            got.append(d["files"][0][0])
            if d["files"][0][0].startswith("Qwen"): return False
            if d["files"][0][0].startswith("gemma"): raise L.DiskFull("12.6 GB needed, 3.0 GB free")
            return True
        q = L.run_queue(q, fetch=fetch, tune=lambda names: 0, active=lambda: False, sleep=lambda s: None)
        self.assertEqual([d["status"] for d in q["downloads"]], ["done", "failed", "stopped"])
        self.assertIn("disk", q["stopped"])
        text = "\n".join(L.queue_lines(q))
        self.assertIn("failed", text); self.assertIn("disk", text)

    def test_no_tuning_while_a_model_runs(self):
        ds = [d for d in L.DOWNLOADS if d["files"][0][0] == "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"]
        q = L.new_queue(ds, auto_tune=True)
        busy = iter([True, True, False])
        tuned, slept = [], []
        q = L.run_queue(q, fetch=lambda d: True, tune=lambda names: tuned.append(list(names)) or 0, active=lambda: next(busy, False),
                        sleep=lambda s: slept.append(s))
        self.assertEqual(tuned, [["Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"]])
        self.assertEqual(len(slept), 2)                                      # waited for the model to stop first
        self.assertEqual(q["tunes"][0]["status"], "done")
        q = L.run_queue(L.new_queue(ds, auto_tune=True), fetch=lambda d: True, tune=lambda names: 1, active=lambda: False, sleep=lambda s: None)
        self.assertEqual(q["tunes"][0]["status"], "failed")                   # the lab's numbers stay; it is untuned still
        L.session_mark()
        self.assertTrue(L.session_active())
        L.session_unmark()
        self.assertFalse(L.session_active())

    def test_tuning_now_is_not_blocked_by_this_launchers_own_session(self):
        L.session_mark()
        seen = []
        with mock.patch.object(L.subprocess, "call", lambda *a, **k: seen.append(L.session_active()) or 0):
            self.assertEqual(L.run_tunes_now(["x.gguf"]), 0)
        self.assertEqual(seen, [False])                                       # its marker is off while it tunes
        self.assertTrue(L.session_active())                                   # and back on after
        L.session_unmark()

    def test_a_tune_running_at_start_can_be_stopped_and_runs_again_later(self):
        ds = [d for d in L.DOWNLOADS if d["files"][0][0] == "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"]
        rcs = iter([130, 0])                                                  # stopped for a session (Ctrl-C / SIGTERM), then done
        q = L.run_queue(L.new_queue(ds, auto_tune=True), fetch=lambda d: True, tune=lambda names: next(rcs), active=lambda: False, sleep=lambda s: None)
        self.assertEqual(q["tunes"][0]["status"], "done")
        killed = []
        with open(L.TUNE_PID, "w") as f: f.write("4242")
        L.save_queue(dict(L.new_queue(ds), worker_pid=4141, tunes=[{"model": "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf", "status": "tuning"}]))
        alive = iter([True, True, False])                                     # the worker, the tune; then the tune is gone
        with mock.patch.object(L, "_alive", lambda pid, what=None: next(alive, False)), mock.patch.object(L.os, "killpg", lambda pid, sig: killed.append((pid, sig))), \
             mock.patch.object(L, "gpu_users", lambda: []), mock.patch.object(L.time, "sleep", lambda s: None), \
             mock.patch.object(L, "yes", lambda q, default=True: default), mock.patch("builtins.print"):
            self.assertTrue(L.stop_running_tune())
        self.assertEqual(killed, [(4242, L.signal.SIGTERM)])                  # its own process group, by the PID it recorded

    def test_one_tune_at_a_time(self):
        """Every llm-tune holds STATE_DIR/tune.lock: a second one measures nothing (--auto exits 5), and the worker counts a
        held lock as busy, like an open launcher."""
        with mock.patch.object(T.L, "STATE_DIR", self.t):
            a = T.take_lock(); self.assertIsNotNone(a)
            self.assertIsNone(T.take_lock())                                    # held: no second one
            self.assertTrue(L.tune_locked())
            with mock.patch.object(T.L, "session_active", lambda: False), mock.patch.object(T.sys, "argv", ["llm-tune", "--auto", "x.gguf"]), \
                 mock.patch("builtins.print"):
                self.assertEqual(T.main(), 5)
            a.close()
            self.assertFalse(L.tune_locked())
        self.assertTrue(L.worker_busy.__doc__)

    def test_auto_waits_for_free_vram_not_a_used_threshold(self):
        """NVIDIA graphics mode keeps some of the card in use all the time: --auto goes on when enough is free and no kit
        model server or other llm-tune is on the GPU; otherwise it says what is there and waits (5)."""
        base = [mock.patch.object(T.L, "session_active", lambda: False), mock.patch.object(T, "take_lock", lambda: object()),
                mock.patch.object(T, "gpu_index", lambda: ("0", "GPU", 8192)), mock.patch.object(T, "heat_now", lambda idx: None),
                mock.patch.object(T, "ac_power", lambda: True), mock.patch.object(T.L, "port_free", lambda p: True),
                mock.patch.object(T.L, "scan_models", lambda st: []), mock.patch.object(T.L, "load_state", lambda: {})]
        import contextlib
        def run(used, free, users):
            out = []
            with contextlib.ExitStack() as es:
                for x in base: es.enter_context(x)
                es.enter_context(mock.patch.object(T, "mem", lambda idx: (used, free)))
                es.enter_context(mock.patch.object(T.L, "gpu_users", lambda: users))
                es.enter_context(mock.patch("builtins.print", lambda *a, **k: out.append(" ".join(map(str, a)))))
                return T.auto_main(["x.gguf"]), "\n".join(out)
        rc, text = run(600, 7400, [(77, "Xorg", 550)])
        self.assertNotIn("not measuring now", text)                           # the desktop on the card: still measured
        rc, text = run(4800, 3200, [(91, "llama-server", 4600)])
        self.assertEqual(rc, 5); self.assertIn("llama-server", text)          # a kit server: wait, saying so
        rc, text = run(4100, 3900, [(55, "blender", 4000)])
        self.assertEqual(rc, 5); self.assertIn("blender", text)               # too little free: wait, naming what holds it

    def test_auto_says_when_nothing_was_measured(self):
        with mock.patch.object(T.L, "session_active", lambda: False), mock.patch.object(T, "take_lock", lambda: object()), \
             mock.patch.object(T, "gpu_index", lambda: ("0", "GPU", 8192)), mock.patch.object(T, "mem", lambda idx: (100, 8000)), \
             mock.patch.object(T, "heat_now", lambda idx: None), mock.patch.object(T, "ac_power", lambda: True), mock.patch.object(T.L, "port_free", lambda p: True), \
             mock.patch.object(T.L, "scan_models", lambda st: []), mock.patch.object(T.L, "load_state", lambda: {}), mock.patch("builtins.print"):
            self.assertNotEqual(T.auto_main(["nowhere.gguf"]), 0)               # not found: not "done"

    def test_never_means_no_download_offers_at_all(self):
        st = {"startup_check": {"never": True}}
        with mock.patch.object(L, "get_download", lambda *a, **k: self.fail("offered")), mock.patch.object(L, "poly_installed", lambda: True), \
             mock.patch.object(L, "missing_files", lambda d, st=None: d["files"]), mock.patch("builtins.print"):
            L.offer_new_downloads(st)

    def test_a_failed_auto_tune_is_offered_again(self):
        ink = self.model("Inkling-2-Mini-UD-Q3_K_XL.gguf")
        ds = [d for d in L.DOWNLOADS if d["files"][0][0] == ink["name"]]
        L.save_queue(dict(L.new_queue(ds, auto_tune=True), tunes=[{"model": ink["name"], "status": "failed", "error": "x"}]))
        L.load_queue()["downloads"][0]["status"] = "done"
        q = L.load_queue(); q["downloads"][0]["status"] = "done"; L.save_queue(q)
        asked, started, ran = self.check({}, ["n"], models=[ink], missing=[], untuned=[(ink, "engine=polystrata,draft=off", 7)])
        self.assertEqual(len(asked), 1)                                       # offered: its tune failed (the queue, over, was shown once)
        q = dict(L.new_queue(ds, auto_tune=True), tunes=[{"model": ink["name"], "status": "queued"}]); q["downloads"][0]["status"] = "done"; L.save_queue(q)
        with mock.patch.object(L, "worker_alive", lambda q=None: True):
            asked, started, ran = self.check({}, [], models=[ink], missing=[], untuned=[(ink, "engine=polystrata,draft=off", 7)])
        self.assertEqual(asked, [])                                           # its tune is still queued: not offered twice

    def test_stopping_a_tune_waits_until_the_gpu_is_free(self):
        ds = [d for d in L.DOWNLOADS if d["files"][0][0] == "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"]
        with open(L.TUNE_PID, "w") as f: f.write("4242")
        L.save_queue(dict(L.new_queue(ds), worker_pid=4141, tunes=[{"model": "x.gguf", "status": "tuning"}]))
        alive = iter([True, True, True, False])                              # the tune's PID: there, then gone
        users = iter([[(1, "strata-poly", 5000)], []])
        waited = []
        with mock.patch.object(L, "worker_alive", lambda q=None: True), mock.patch.object(L, "_alive", lambda pid, what=None: next(alive, False)), \
             mock.patch.object(L.os, "killpg", lambda pid, sig: None), mock.patch.object(L, "gpu_users", lambda: next(users, [])), \
             mock.patch.object(L, "yes", lambda q, default=True: default), mock.patch.object(L.time, "sleep", lambda s: waited.append(s)), \
             mock.patch("builtins.print"):
            self.assertTrue(L.stop_running_tune())
        self.assertGreaterEqual(len(waited), 2)

    def test_after_a_reboot_the_queue_goes_on_and_a_finished_one_is_shown_once(self):
        ds = [d for d in L.DOWNLOADS if d["files"][0][0] == "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"]
        q = L.new_queue(ds, auto_tune=True); q["downloads"][0]["status"] = "downloading"; L.save_queue(q)   # its worker died
        asked, started, _ = self.check({}, [], missing=ds)
        self.assertEqual((asked, started), ([], [1]))                         # picked up again, not asked again
        q = L.load_queue(); q["downloads"][0].update(status="failed", error="checksum"); L.save_queue(q)
        out = []
        with mock.patch("builtins.print", lambda *a, **k: out.append(" ".join(map(str, a)))):
            L.queue_finished_once()
        self.assertTrue(any("failed" in l for l in out))
        self.assertFalse(os.path.exists(L.QUEUE)); self.assertTrue(os.path.exists(os.path.join(self.t, "queue-done.json")))

    def test_a_declined_model_is_not_followed_by_its_companions(self):
        d = next(d for d in L.DOWNLOADS if d["files"][0][0] == "Qwen3.8-27B-UD-IQ1_S.gguf")
        asked = []
        with mock.patch.object(L, "missing_files", lambda d, st=None: list(d["files"])), mock.patch.object(L, "target_dir", lambda d, st=None: self.t), \
             mock.patch.object(L, "disk_free", lambda p=None: 10**12), mock.patch.object(L, "yes", lambda q, default=True: asked.append(q) or False), \
             mock.patch.object(L, "fetch_file", lambda *a: self.fail("downloaded")), mock.patch("builtins.print"):
            self.assertFalse(L.get_download(d, {}))
        self.assertEqual(len(asked), 1)                                       # the model only, not its MTP head file

    def test_the_readme_says_where_a_larger_context_was_measured(self):
        r = open(os.path.join(KIT, "README.md")).read()
        self.assertNotIn("only where it held here", r)
        self.assertIn("The launcher then proposes the default (131,072; Qwen 4: 262,144), or less if only less held here (and says so), and offers the larger context where it held.", r)

    def test_check_models_asks_again_after_never(self):
        st = {"startup_check": {"never": True, "downloads_declined": ["x"]}}
        L.reset_startup_answers(st)
        self.assertEqual(st["startup_check"], {})
        self.assertIn("llm-launch --check-models", open(os.path.join(KIT, "README.md")).read())

    def test_session_markers_are_tied_to_the_process(self):
        L.session_mark()
        f = os.path.join(L.SESSIONS, str(os.getpid()))
        with open(f, "w") as fh: fh.write("1")                               # a PID reused by another process: not this session
        self.assertFalse(L.session_active())
        L.session_mark(); self.assertTrue(L.session_active()); L.session_unmark()

    def test_a_tune_short_of_ram_counts_as_not_measured(self):
        ink = self.model("Inkling-2-Mini-UD-Q3_K_XL.gguf")
        tuned = {f"{ink['name']}|engine=polystrata,draft=off": {"max_ctx": 0, "suggested": 0, "ram": {"short_mib": 900}}}
        with mock.patch.object(L, "load_tuned", lambda: tuned):
            self.assertEqual(len(L.untuned_configs({}, [ink])), 1)

    def test_untuned_configs_are_the_launchers_defaults(self):
        ink, b25 = self.model("Inkling-2-Mini-UD-Q3_K_XL.gguf"), self.model("Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf")
        exl = {"name": "turboderp__Qwen3.8-27B-exl3__SCP_1.75bpw", "engine": "exl3", "path": self.t}
        with mock.patch.object(L, "load_tuned", lambda: {}), mock.patch.object(L, "gguf_meta", lambda p, *a: {"nextn_predict_layers": 1}):
            got = L.untuned_configs({}, [ink, b25, exl])
        self.assertEqual([(m["name"], k) for m, k, mins in got],
                         [("Inkling-2-Mini-UD-Q3_K_XL.gguf", "engine=polystrata,draft=off"), ("Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf", "mtp=off,images=cpu,kv=q8_0")])
        tuned = {"Inkling-2-Mini-UD-Q3_K_XL.gguf|engine=polystrata,draft=off": {"max_ctx": 131072, "suggested": 131072}}
        with mock.patch.object(L, "load_tuned", lambda: tuned), mock.patch.object(L, "gguf_meta", lambda p, *a: {"nextn_predict_layers": 1}):
            self.assertEqual([m["name"] for m, k, mins in L.untuned_configs({}, [ink, b25])], ["Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"])

    def test_the_auto_tune_checks_131072_and_searches_only_when_more_was_chosen(self):
        """Kyle 11-28 (latest): the startup check's tune fill-tests the default, 131,072 (about 9 minutes); a model whose
        "Use up to 262,144 tokens?" was answered yes gets llm-tune's search for the largest context (Kyle 12-07; at most
        SEARCH_MAX_MIN minutes, said as such) until a search has finished; one that ran out of time goes on next time."""
        ink = self.model("Inkling-2-Mini-UD-Q3_K_XL.gguf")
        key = f"{ink['name']}|engine=polystrata,draft=off"
        self.assertEqual(L.TUNE_MIN["polystrata"], L.poly_tune_minutes(131072))
        self.assertEqual((L.poly_tune_minutes(131072), L.poly_tune_minutes(262144)), (9, 15))
        chose = {"models": {ink["name"]: {"more_ctx": True}}}
        with mock.patch.object(L, "load_tuned", lambda: {}):
            self.assertEqual([mins for m, k, mins in L.untuned_configs({}, [ink])], [9])
            self.assertEqual([mins for m, k, mins in L.untuned_configs(chose, [ink])], [L.SEARCH_MAX_MIN])
        at131 = {key: {"max_ctx": 131072, "suggested": 131072, "ladder_top": 131072}}
        with mock.patch.object(L, "load_tuned", lambda: at131):
            self.assertEqual(L.untuned_configs({}, [ink]), [])
            self.assertEqual([(k, mins) for m, k, mins in L.untuned_configs(chose, [ink])], [("engine=polystrata,draft=off", L.SEARCH_MAX_MIN)])
        searched = lambda **s: {key: {"max_ctx": 229376, "suggested": 131072, "ladder_top": 262144, "search": s}}
        for srch, again in (({"done": True, "lo": 229376, "hi": 262144}, False),              # found: nothing to do
                            ({"done": False, "lo": 131072, "hi": 262144}, True),              # ran out of time: it goes on
                            ({"done": False, "lo": None, "hi": 131072}, False)):              # nothing held: not offered again
            with mock.patch.object(L, "load_tuned", lambda: searched(**srch)):
                self.assertEqual(bool(L.untuned_configs(chose, [ink])), again, srch)

    def test_llm_tune_auto_measures_the_named_defaults_without_questions(self):
        m = self.model("Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf")
        got = []
        with mock.patch.object(T.L, "scan_models", lambda st: [m]), mock.patch.object(T.L, "load_state", lambda: {}), \
             mock.patch.object(T, "gpu_index", lambda: ("0", "GPU", 8192)), mock.patch.object(T, "mem", lambda idx: (100, 8000)), \
             mock.patch.object(T, "heat_now", lambda idx: None), mock.patch.object(T, "ac_power", lambda: True), \
             mock.patch.object(T.L, "find_server", lambda st: "srv"), mock.patch.object(T.L, "session_active", lambda: False), \
             mock.patch.object(T, "run_todo", lambda server, todo, idx, gname, what, redo: got.append((todo, what)) or [T.save(f"{m['name']}|{k}", {"max_ctx": 1, "suggested": 1}) for _, _, k in todo] and []), \
             mock.patch.object(T, "TUNED", os.path.join(self.t, "tuned.json")), mock.patch.object(T, "take_lock", lambda: object()), \
             mock.patch.object(T.L, "port_free", lambda p: True), mock.patch.object(T.L, "gguf_meta", lambda p, *a: {"nextn_predict_layers": 1}), \
             mock.patch.object(T.L, "yes", lambda *a, **k: self.fail("asked")), mock.patch.object(T.L, "ask", lambda *a, **k: self.fail("asked")), \
             mock.patch.object(T.sys, "argv", ["llm-tune", "--auto", m["name"]]), mock.patch("builtins.print"):
            self.assertEqual(T.main(), 0)
            (todo, what), = got
            self.assertEqual(([k for _, _, k in todo], what), (["mtp=off,images=cpu,kv=q8_0"], "fit"))
            with mock.patch.object(T.L, "session_active", lambda: True):
                self.assertEqual(T.main(), 5)                                    # a model is running: not now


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
client.session.promptAsync = async ({ body }) => { sent.push(body.parts.map((x) => x.text).join("")); return { data: {} }; };   // a plugin's own follow-up
const sent = [];
const toasts = [];
const hooks = [];
for (const [file, opts] of spec.plugins) {
  const dst = path.join(spec.tmp, hooks.length + "-" + path.basename(file).replace(/\.js$/, ".mjs"));   // .mjs: an ES module on any node
  fs.copyFileSync(file, dst);
  for (const f of Object.values(await import(pathToFileURL(dst).href))) hooks.push(await f({ directory: spec.tmp, client }, opts));
}
const each = async (name, input, output) => { for (const h of hooks) if (h[name]) await h[name](input, output); return output; };
const out = [];
let n = 0;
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
  else if (op === "step") { await each("experimental.chat.messages.transform", {}, { messages: [{ info: { id: "m" + (++n), sessionID: a[0], role: "user", time: { created: 4e12 } }, parts: [{ id: "p" + n, type: "text", text: "go" }] }] }); out.push(null); }
  else if (op === "call") {     // one model step with one tool call: the hooks before it run; a plugin's own tool then runs
    await each("experimental.chat.messages.transform", {}, { messages: [{ info: { id: "m" + (++n), sessionID: a[0], role: "user", time: { created: 4e12 } }, parts: [{ id: "p" + n, type: "text", text: "go" }] }] });
    try { await each("tool.execute.before", { tool: a[1], sessionID: a[0], callID: "call" + n }, { args: a[2] || {} }); }
    catch (e) { out.push("REFUSED: " + String(e.message)); continue; }
    const h = hooks.find((x) => x.tool && x.tool[a[1]]);
    out.push(h ? String(await h.tool[a[1]].execute(a[2] || {}, { sessionID: a[0], messageID: "m" + n, agent: "build" })) : "RAN");
  }
  else if (op === "lines") { try { out.push(fs.readFileSync(path.join(spec.tmp, a[0]), "utf8").trim().split("\n").map((l) => JSON.parse(l))); } catch { out.push(null); } }
  else if (op === "key") { const m = globalThis[Symbol.for("opencode.interaction-mode")]; out.push(m ? (m.get(a[0]) ?? null) : null); }
  else if (op === "calls") out.push(calls.slice());
  else if (op === "sent") out.push(sent.slice());
  else if (op === "turn-end") {   // a model turn ends: busy, then idle (the driver acts only on an idle after a busy)
    for (const t of ["busy", "idle"]) await each("event", { event: { type: "session.status", properties: { sessionID: a[0], status: { type: t } } } }, undefined);
    out.push(null);
  }
  else if (op === "resend") { await each("chat.message", { sessionID: a[0] }, { message: {}, parts: [{ type: "text", text: sent[sent.length - 1] || "" }] }); out.push(null); }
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
    """plugins/interaction-mode.js: autonomous sends the tested v1.3b text exactly; plan-first and interactive (untested)
    replace only its Questions section; plan-first's window ends at the first sign of work; the question tool follows the
    mode; /interactive, /plan-first and /autonomous switch the session."""
    IM = os.path.join(KIT, "plugins", "interaction-mode.js")
    SP = SP_JS

    def run_ops(self, plugins, ops, perms=None):
        with tempfile.TemporaryDirectory() as t:
            plugins = [[f, dict(o, dir=t)] for f, o in plugins]          # their event logs go here, not under ~
            spec = os.path.join(t, "spec.json")
            with open(spec, "w") as f: json.dump({"tmp": t, "plugins": plugins, "ops": ops, "perms": perms or {}}, f)
            r = subprocess.run([NODE, "--no-warnings", "--input-type=module", "-e", PLUGIN_RUNNER, spec], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads(r.stdout)

    def im(self, default): return [self.IM, {"default": default}]
    def sp(self): return [self.SP, {"file": V13B_MD}]

    @classmethod
    def setUpClass(cls):
        if not RELEASE: raise unittest.SkipTest(NEED_RELEASE_WHY)
        with open(V13B_MD) as f: cls.V13 = f.read()
        cls.TESTED = cls.V13 + "\n" + ENV_LINES + AGENTS + "Skills provide specialized instructions and workflows for specific tasks."
        cls.AUTO = cls.V13[cls.V13.index("# Questions\n"):cls.V13.index("\n\n# Understand before changing")]

    def section(self, text):
        """The Questions section of the prompt part (before the environment lines)."""
        head = text[:text.index("You are powered by")]
        return head[head.index("# Questions\n"):head.index("\n\n# Understand before changing")]

    def test_autonomous_sends_the_tested_v13_text(self):
        ops = [["config", {}], ["chat", "s1", TYPED], ["system", "s1", [MAIN]], ["system", "s1", [TITLE]], ["system", "s1", [SUMMARY]],
               ["before", "s1", "write"], ["idle", "s1"], ["chat", "s1", TYPED], ["system", "s1", [MAIN]], ["key", "s1"]]
        out = self.run_ops([self.sp(), self.im("autonomous")], ops)
        self.assertEqual(out[2], [self.TESTED])                                  # v1.3 exactly, as the tested sessions get it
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
    """kit.json's task-driver entry for this interaction mode in the task-driver setup."""
    d = next(s for s in kit_json()["setups"] if s["id"] == "task-driver")
    return next(p for p in d["plugins"] if "task-driver" in os.path.basename(p.get("file") or p.get("url")) and mode in p.get("modes", ["autonomous", "plan-first", "interactive"]))


@unittest.skipUnless(NODE, "node is not installed")
@NEED_RELEASE
class TestModeAndDriver(unittest.TestCase):
    """Kyle 12-08 (B4 released as v4.4, "the default everywhere"; before, 11-28: 4.3-2): every model runs the lab's v4.4 build
    (opencode-task-driver 0.4.4), all of its options at their defaults (choiceGate, choiceOneTask, todoBeforeWrite, bashWriteGate,
    investigateFirst, hideTools on; the todo list not forced first), in every interaction mode. Its handling of typed answers reads the mode the interaction-mode
    plugin publishes. The start choice comes first (start_multi_task / start_single_task, every other tool refused
    until then); the multi path keeps 4.2.1's rules (filing first, the 3rd refusal or failed filing cancels the list);
    the single path asks for a todo list first. In the TUI the plugin sends its own follow-ups (the re-prompt after a
    text-only stop before the choice, the todo end check): delivery "prompt"."""
    REQUEST = [{"type": "text", "text": "Fix the two checkout bugs: totals and the coupon field"}]
    ANSWER = [{"type": "text", "text": "Use the store currency for totals"}]
    TASKS = {"tasks": [{"title": "Totals", "details": "Fix the totals"}, {"title": "Coupon", "details": "Fix the coupon field"}]}
    STARTED = "Task list started."
    BLOCKED = "REFUSED: Not run: the task list is started and its tasks are not filed yet"
    CHOOSE = "REFUSED: Not run: before anything else, call start_single_task() or start_multi_task(): nothing else first."
    REPROMPT = "Before anything else, call start_single_task() or start_multi_task(): nothing else first."
    GATE = ("Before you start working, call one of these two tools: if the user's request is multiple discrete tasks that can be split up and "
            "worked on sequentially, call start_multi_task(); otherwise, if it is one task (even if it may have many sub-tasks as you work "
            "towards completion), call start_single_task(). Several symptoms of one bug, the steps of one change, and investigating then "
            "fixing one problem are each one task.")
    FEATURES = ("implicit-tasks", "compaction-anchor", "step-lists", "request-words", "planner-notes", "done-notes", "notes-any-task",
                "start-gate", "lean-tools", "interactive-answers", "typed-first-message", "task-wording", "file-first", "final-report",
                "choice-gate", "single-todo-end-check", "choice-one-task", "hide-tools", "single-inert", "short-bash", "short-close",
                "todo-before-write", "bash-write-gate", "investigate-first", "edge-check", "improve-check", "continue-last")   # the lab's v4.4 key (= cand-1203b4's) + 0.4.4b's edge check + 0.4.4c's two

    def drive(self, mode, ops):
        drv = [DRIVER_JS, dict(driver_entry(mode).get("options") or {})]
        im = [os.path.join(KIT, "plugins", "interaction-mode.js"), {"default": mode}]
        return TestModePlugin.run_ops(self, [drv, im], ops)

    def test_every_mode_runs_the_v44b_build_with_all_of_its_parts(self):
        for m in ("autonomous", "plan-first", "interactive"):
            e = driver_entry(m)
            self.assertEqual((e["url"], e["save_as"], e["options"], "modes" in e), (DRIVER_URL, "opencode-task-driver-0.4.4c.js", {"mode": "focus"}, False), m)
        out = self.drive("autonomous", [["lines", ".events.jsonl"], ["chat", "s1", self.REQUEST], ["step", "s1"], ["system", "s1", [MAIN]]])
        loaded = out[0][0]
        self.assertEqual((loaded["event"], loaded["version"], loaded["mode"]), ("loaded", "0.4.4c", "focus"))
        self.assertEqual([f for f in self.FEATURES if f not in loaded["features"]], [])
        self.assertNotIn("single-todo-first", loaded["features"])                  # 4.3-2's todo list first is gone
        self.assertIn("<task_planning>\n" + self.GATE + "\n</task_planning>", out[-1][0])   # the start choice's gate, wording B

    def test_the_start_choice_comes_first_and_a_text_stop_is_prompted_once(self):
        out = self.drive("autonomous", [["chat", "s1", self.REQUEST], ["call", "s1", "read"], ["turn-end", "s1"], ["sent"], ["turn-end", "s1"], ["sent"]])
        self.assertEqual(out[1], self.CHOOSE)
        self.assertEqual((out[3], out[5]), ([self.REPROMPT], [self.REPROMPT]))   # the plugin sends it itself (delivery prompt): once
        out = self.drive("interactive", [["chat", "s1", self.REQUEST], ["turn-end", "s1"], ["sent"]])
        self.assertEqual(out[-1], [])                                         # the user is there to answer: no prompt of its own

    def test_in_plan_first_and_interactive_an_answer_joins_the_request(self):
        for mode in ("interactive", "plan-first"):
            st, key = self.drive(mode, [["chat", "s1", self.REQUEST], ["idle", "s1"], ["chat", "s1", self.ANSWER], ["read", "s1.json"], ["key", "s1"]])[-2:]
            self.assertEqual(key, {"interactive": "interactive", "plan-first": "autonomous"}[mode])   # plan first: the answer ends the planning
            self.assertEqual([t["status"] for t in st["tasks"]], ["open"], mode)
            self.assertIn("Use the store currency for totals", st["tasks"][0]["details"])
            self.assertIn("Fix the two checkout bugs", st["tasks"][0]["details"])
            self.assertIsNone(st.get("pending"), mode)                       # no prompt of its own while the user can answer

    def test_an_answer_while_a_list_is_started_joins_it_and_filing_is_still_first(self):
        for mode in ("interactive", "plan-first"):
            out = self.drive(mode, [["chat", "s1", self.REQUEST], ["call", "s1", "start_multi_task"], ["idle", "s1"], ["chat", "s1", self.ANSWER],
                                  ["call", "s1", "read"], ["call", "s1", "file_tasks", self.TASKS], ["call", "s1", "read"], ["read", "s1.json"]])
            self.assertTrue(out[1].startswith(self.STARTED), out[1])
            self.assertTrue(out[4].startswith(self.BLOCKED), (mode, out[4]))      # the answer is not a new request: still started
            self.assertTrue(out[5].startswith("Filed 2 tasks"), out[5])
            self.assertEqual(out[6], "RAN")
            self.assertIn("Use the store currency for totals", json.dumps(out[-1]))     # kept with the request

    def test_in_autonomous_a_typed_message_is_a_new_request_with_its_own_choice(self):
        out = self.drive("autonomous", [["chat", "s1", self.REQUEST], ["call", "s1", "start_multi_task"], ["idle", "s1"], ["chat", "s1", self.ANSWER],
                                      ["call", "s1", "read"], ["read", "s1.json"]])
        self.assertTrue(out[1].startswith(self.STARTED))
        self.assertEqual(out[4], self.CHOOSE)                                  # the list started for the last request is not this one's
        self.assertEqual([(t["status"], t["details"]) for t in out[-1]["tasks"]][1], ("open", "Use the store currency for totals"))

    def test_the_421_rules_hold_on_the_multi_path_beside_the_mode_plugin(self):
        bad = {"tasks": [{"title": " ", "details": "x"}]}
        out = self.drive("interactive", [["chat", "s1", self.REQUEST], ["call", "s1", "start_multi_task"], ["call", "s1", "start_multi_task"],
                                       ["call", "s1", "file_tasks", bad], ["call", "s1", "file_tasks", bad], ["call", "s1", "file_tasks", bad],
                                       ["call", "s1", "read"]])
        self.assertTrue(out[2].startswith("REFUSED: The task list is already started; the next step is to file its tasks. Call file_tasks"), out[2])
        self.assertTrue(out[3].startswith("Error: task 1 has no title") and "The tasks are not filed yet" in out[3], out[3])
        self.assertIn("There is no task list for this request after all", out[5])     # the 3rd failed filing cancels the list
        self.assertEqual(out[6], "RAN")
        out = self.drive("interactive", [["chat", "s1", self.REQUEST], ["call", "s1", "start_multi_task"], ["call", "s1", "read"],
                                       ["call", "s1", "question"], ["call", "s1", "read"], ["call", "s1", "read"]])
        self.assertTrue(out[2].startswith(self.BLOCKED) and out[3].startswith(self.BLOCKED), out)
        self.assertTrue(out[4].startswith("REFUSED: Not run: there is no task list for this request after all"), out[4])
        self.assertEqual(out[5], "RAN")

    def test_the_single_path_investigates_first_and_changes_wait_for_a_step_list(self):
        """v4.4: reading and commands run at once; a file change (an edit, or a bash command that writes a file) waits for a
        short step list (todowrite) and is refused with a text that says nothing was changed; after the list it runs."""
        steps = {"todos": [{"content": "Fix the totals", "status": "in_progress", "priority": "high"}]}
        out = self.drive("autonomous", [["chat", "s1", self.REQUEST], ["call", "s1", "start_single_task"], ["call", "s1", "read"],
                                        ["call", "s1", "bash", {"command": "ls src"}], ["call", "s1", "edit"],
                                        ["call", "s1", "bash", {"command": "echo x > src/a.js"}], ["call", "s1", "todowrite", steps], ["call", "s1", "edit"]])
        self.assertTrue(out[1].startswith("Noted: work on the request as one task. First investigate: read the code and, for a bug, work out the "
                                          "underlying cause"), out[1])
        self.assertEqual(out[2:4], ["RAN", "RAN"])
        refused = ("REFUSED: Not run, nothing was changed: first finish investigating (for a bug, its underlying cause), then write a short step "
                   "list for this task with todowrite. File changes are accepted after that.")
        self.assertEqual(out[4:6], [refused, refused])
        self.assertEqual(out[6:8], ["RAN", "RAN"])

    def test_its_own_follow_up_is_not_a_new_request(self):
        """The kit's default path: in the TUI the driver sends its follow-ups itself (opencode's promptAsync), and each one
        comes back as a message of the session; it continues the task list, never opening a new request or choice."""
        out = self.drive("autonomous", [["chat", "s1", self.REQUEST], ["call", "s1", "start_multi_task"], ["call", "s1", "file_tasks", self.TASKS],
                                        ["turn-end", "s1"], ["sent"], ["resend", "s1"], ["call", "s1", "read"], ["read", "s1.json"]])
        self.assertTrue(out[2].startswith("Filed 2 tasks"), out[2])
        self.assertEqual(len(out[4]), 1, out[4])                                # one follow-up at the idle
        self.assertEqual(out[6], "RAN")
        st = out[-1]
        self.assertEqual([t["title"] for t in st["tasks"]], ["Totals", "Coupon"])   # no new implicit task
        self.assertEqual(st["tasks"][0]["status"], "open")

    def test_a_session_switched_to_interactive_takes_answers(self):
        out = self.drive("autonomous", [["config", {}], ["chat", "s1", self.REQUEST], ["idle", "s1"],
                                      ["command", "interactive", "s1", [{"type": "text", "text": "t"}]], ["chat", "s1", self.ANSWER], ["read", "s1.json"]])
        self.assertEqual([t["status"] for t in out[-1]["tasks"]], ["open"])
        self.assertIn("Use the store currency for totals", out[-1]["tasks"][0]["details"])

    def test_nothing_the_model_sees_names_the_lab(self):
        with open(DRIVER_JS) as f: text = f.read()
        self.assertIsNone(re.search(r"bench|harness|grading|grader|scorer|hidden test", text, re.I))


class TestDefaultSetup(unittest.TestCase):
    """Kyle 12-08: task driver v4.4 + the v1.3b prompt for every model, the released default (11-28 until then: v4.3-2 + v1.3), and nothing else:
    "we dont need to offer a lighter mode anymore. remove any question that offers it." No setup question, and the
    answers saved for it (per model, Inkling 2 Mini's included) no longer count and are dropped."""
    SHA = "92b316a04cdda30731b8d3c0c8dc1af16ccf074f6efa2720c73c9cfc54c77697"   # the lab's task-driver-0.4.4c.js (its v4.4c key; release v0.4.4c)
    PROMPT_SHA = "baaa2479874ce99bc39480f5ccf92775b869c7666ec4d92d2e056f35f2db2669"   # the lab's sysprompts/v1-3b.md

    def test_the_driver_setup_has_v44b_and_v13b(self):
        k = kit_json()
        self.assertEqual(len(k["setups"]), 1)
        d = k["setups"][0]
        self.assertEqual((d["id"], d["name"], d.get("default"), k["setup"], k.get("model_setups"), d.get("ask")),
                         ("task-driver", "task driver v4.4c + v1.3b prompt", True, d["name"], None, None))
        files = [p.get("file") or p.get("url") for p in d["plugins"]]
        self.assertEqual(files, [DRIVER_URL.replace("opencode-task-driver.js", "system-prompt.js"), DRIVER_URL, "plugins/interaction-mode.js"])
        sp, drv = d["plugins"][0], d["plugins"][1]
        self.assertNotIn("continueText", sp["options"])                              # the driver handles the turn after a summary
        self.assertEqual((sp["options"]["file"], sp["prompt_sha256"]), ("{plugins}/v1-3b.md", self.PROMPT_SHA))
        self.assertEqual((drv["sha256"], drv["save_as"], drv["options"]), (self.SHA, "opencode-task-driver-0.4.4c.js", {"mode": "focus"}))
        # Kyle 12-02: no copies of the driver, its system-prompt plugin or its prompt in this kit: the release's files
        self.assertEqual(sorted(os.listdir(os.path.join(KIT, "plugins"))), ["driver-tui-0.2.0.tsx", "interaction-mode.js"])
        self.assertEqual(sorted(os.listdir(os.path.join(KIT, "prompts"))), ["v1-1.md"])     # (a test's prompt with no Questions section)
        if RELEASE:
            import hashlib
            with open(DRIVER_JS, "rb") as f: body = f.read()
            self.assertEqual(hashlib.sha256(body).hexdigest(), self.SHA)
            self.assertTrue(body.startswith(b"// opencode-task-driver 0.4.4c -- built from"), body[:80])
            with open(V13B_MD, "rb") as f: self.assertEqual(hashlib.sha256(f.read()).hexdigest(), self.PROMPT_SHA)
        for old in ("plugins/opencode-task-driver-0.4.1.js", "plugins/opencode-task-driver-0.4.2.js", "plugins/opencode-task-driver-0.4.2-2.js",
                    "plugins/opencode-task-driver-0.4.3-2.js", "plugins/opencode-task-driver-0.4.4-cb2.js", "prompts/v1-3-b2.md"):
            self.assertFalse(os.path.exists(os.path.join(KIT, old)), old)              # no longer shipped
        for gone in ("plugins/compaction-anchor.js", "prompts/v1-2.md", "tests/fixtures/compaction-anchor-1.0.js"):
            self.assertFalse(os.path.exists(os.path.join(KIT, gone)), gone)

    @NEED_RELEASE
    def test_each_session_gets_the_driver_of_its_mode(self):
        for mode, want in (("autonomous", "0.4.4c"), (None, "0.4.4c"), ("plan-first", "0.4.4c"), ("interactive", "0.4.4c")):
            cfg = json.loads(L.session_config({"models": {}}, "task-driver", mode))
            drivers = [(f, o) for f, o in cfg["plugin"] if "task-driver" in os.path.basename(f)]
            self.assertEqual(len(drivers), 1, mode)
            self.assertEqual(drivers[0][0], "file://" + os.path.join(L.PLUGIN_DIR, f"opencode-task-driver-{want}.js"), mode)   # the kept download
            self.assertEqual([f.rsplit("/", 1)[-1] for f, o in cfg["plugin"]],
                             ["system-prompt-0.4.4c.js", f"opencode-task-driver-{want}.js", "interaction-mode.js"])
            self.assertEqual(cfg["plugin"][0][1], {"file": V13B_MD})                     # {plugins}/v1-3b.md: the kept download
        cfg = json.loads(L.session_config({"models": {}}, None, "interactive"))      # no id given: the one setup
        self.assertEqual(sum("task-driver" in os.path.basename(f) for f, o in cfg["plugin"]), 1)

    def test_the_printed_setup_line_names_the_driver_used(self):
        self.assertEqual(L.setup_label("task-driver", "autonomous"), "task driver v4.4c + v1.3b prompt, autonomous")
        self.assertEqual(L.setup_label("task-driver", "interactive"), "task driver v4.4c + v1.3b prompt, interactive (untested)")
        self.assertEqual(L.setup_label(None, "plan-first"), "task driver v4.4c + v1.3b prompt, plan first (untested)")

    def test_no_setup_question_and_old_answers_are_dropped(self):
        class TTY:
            def isatty(self): return True
        INK, B25 = "Inkling-2-Mini-UD-Q3_K_XL.gguf", "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"
        st = {"setup": "standard", "setup_default": "task-driver", "mode": "autonomous",
              "models": {INK: {"setup": "standard", "setup_default": "task-driver", "ctx": 262144},
                         B25: {"setup": "task-driver", "setup_default": "standard"}}}
        saved = []
        with mock.patch.object(L.sys, "stdin", TTY()), mock.patch.object(L, "yes", lambda *a, **k: self.fail("asked: " + str(a))), \
             mock.patch.object(L, "ask", lambda *a, **k: self.fail("asked: " + str(a))), \
             mock.patch.object(L, "save_state", lambda x: saved.append(json.loads(json.dumps(x)))), mock.patch("builtins.print"):
            self.assertEqual(L.the_setup(st), "task-driver")
            self.assertEqual(L.the_setup(st), "task-driver")
        self.assertEqual(st, {"mode": "autonomous", "models": {INK: {"ctx": 262144}, B25: {}}})   # Inkling's old answer is gone too
        self.assertEqual(len(saved), 1)                                         # saved once, when something was dropped
        self.assertEqual(L.the_setup({}), "task-driver")
        self.assertEqual(L.the_setup(), "task-driver")
        self.assertFalse(hasattr(L, "choose_setup") or hasattr(L, "default_setup_for"))
        with open(os.path.join(KIT, "llm-launch.py")) as f: src = f.read()
        self.assertNotIn("lighter setup", src)
        self.assertNotIn("compaction-anchor", src)


class TestSubagentToolOff(unittest.TestCase):
    """v4.4 was measured with opencode's sub-agent (task) tool off (the lab's harness: tools.task false, permission.task deny,
    last); the setup says so in its own opencode settings, which only its sessions get: never a plain session."""
    PROV = {"npm": "@ai-sdk/openai-compatible", "models": {}}

    def test_the_setup_turns_the_subagent_tool_off(self):
        s = kit_json()["setups"][0]
        self.assertEqual(s.get("opencode_config"), {"tools": {"task": False}, "permission": {"task": "deny"}})

    def test_driver_sessions_get_it_and_plain_ones_do_not(self):
        with mock.patch.object(L, "fetch_plugins", lambda kit: []):
            for mode in (None,) + tuple(L.MODES):
                cfg = json.loads(L.session_config(self.PROV, "task-driver", mode))
                self.assertEqual((cfg["tools"], cfg["permission"]), ({"task": False}, {"task": "deny"}), mode)
                self.assertEqual(cfg["compaction"], {"reserved": 22528})                   # kit.json's own opencode settings stay
            plain = json.loads(L.session_config(self.PROV, plain=True))
        self.assertNotIn("tools", plain); self.assertNotIn("permission", plain)
        self.assertEqual(plain["compaction"], {"reserved": 22528})


class TestEdgeCheckSwitch(unittest.TestCase):
    """Task driver v4.4b's closing edge-check turn: on by default (the driver's own default); llm-launch --edge-check off turns it off in
    the launcher's sessions (the driver gets edgeCheck: false), on brings it back. Kept with the launcher's other choices."""
    PROV = {"npm": "@ai-sdk/openai-compatible", "models": {}}

    def setUp(self):
        self.t = tempfile.mkdtemp(); self.addCleanup(shutil.rmtree, self.t, True)
        self.state = os.path.join(self.t, ".config", "llm-launch")
        self.printed = []
        for p in (mock.patch.object(L, "STATE_DIR", self.state), mock.patch.object(L, "STATE_FILE", os.path.join(self.state, "state.json")),
                  mock.patch.object(L, "fetch_plugins", lambda kit: [(p, "/x/" + (p.get("save_as") or os.path.basename(p.get("file") or ""))) for s in kit["setups"] for p in s["plugins"]]),
                  mock.patch("builtins.print", lambda *a, **k: self.printed.append(" ".join(map(str, a))))):
            p.start(); self.addCleanup(p.stop)

    def driver_opts(self, mode=None):
        cfg = json.loads(L.session_config(self.PROV, "task-driver", mode))
        return [o for f, o in cfg["plugin"] if "task-driver" in os.path.basename(f)]

    def run_cli(self, *args):
        with mock.patch.object(L.sys, "argv", ["llm-launch", *args]), mock.patch.object(L.signal, "signal", lambda *a: None):
            return L.main()

    def test_on_by_default_off_by_the_command(self):
        for mode in (None,) + tuple(L.MODES): self.assertEqual(self.driver_opts(mode), [{"mode": "focus"}], mode)
        L.save_state({"mode": "autonomous"})
        self.assertEqual(self.run_cli("--edge-check", "off"), 0)
        self.assertEqual(L.load_state(), {"mode": "autonomous", "edge_check": False})       # the other choices are kept
        for mode in (None,) + tuple(L.MODES): self.assertEqual(self.driver_opts(mode), [{"mode": "focus", "edgeCheck": False}], mode)
        self.assertTrue(any("edge" in x for x in self.printed), self.printed)
        self.assertEqual(self.run_cli("--edge-check", "on"), 0)
        self.assertEqual(self.driver_opts(), [{"mode": "focus"}])
        for bad in (("--edge-check",), ("--edge-check", "maybe")):
            self.assertEqual(self.run_cli(*bad), 1)
            self.assertEqual(L.load_state()["edge_check"], True)

    def test_the_command_is_documented(self):
        with open(os.path.join(KIT, "llm-launch.py")) as f: src = f.read()
        self.assertIn("python3 llm-launch.py --edge-check off", src)
        with open(os.path.join(KIT, "README.md")) as f: self.assertIn("llm-launch --edge-check off", f.read())


class TestImproveCheckSwitch(TestEdgeCheckSwitch):
    """Task driver v4.4c's closing improvements line (after the edge check: "Did you see any obvious candidates for easy improvements ...
    propose them to the user as optional follow-up tasks."): on by default; llm-launch --improve-check off turns it off (improveCheck:
    false), on brings it back; independent of --edge-check."""

    def test_on_by_default_off_by_the_command(self):
        L.save_state({"mode": "autonomous", "edge_check": False})
        self.assertEqual(self.run_cli("--improve-check", "off"), 0)
        self.assertEqual(L.load_state(), {"mode": "autonomous", "edge_check": False, "improve_check": False})
        for mode in (None,) + tuple(L.MODES): self.assertEqual(self.driver_opts(mode), [{"mode": "focus", "edgeCheck": False, "improveCheck": False}], mode)
        self.assertTrue(any("improvement" in x for x in self.printed), self.printed)
        self.assertEqual(self.run_cli("--improve-check", "on"), 0)
        self.assertEqual(self.driver_opts(), [{"mode": "focus", "edgeCheck": False}])
        for bad in (("--improve-check",), ("--improve-check", "maybe")):
            self.assertEqual(self.run_cli(*bad), 1)
            self.assertEqual(L.load_state()["improve_check"], True)

    def test_the_command_is_documented(self):
        with open(os.path.join(KIT, "llm-launch.py")) as f: src = f.read()
        self.assertIn("python3 llm-launch.py --improve-check off", src)
        with open(os.path.join(KIT, "README.md")) as f: self.assertIn("llm-launch --improve-check off", f.read())

    def test_the_kit_pins_the_v4_4c_driver(self):
        with open(os.path.join(KIT, "kit.json")) as f: kit = json.load(f)
        urls = [p.get("url") or "" for s in kit["setups"] for p in s["plugins"]]
        self.assertTrue(any(u.endswith("/v0.4.4c/opencode-task-driver.js") for u in urls), urls)
        self.assertFalse(any("/v0.4.4b/" in u for u in urls), urls)


class TestSetupPerModel(unittest.TestCase):
    """Kyle 11-28: every model, in every mode, runs the one setup: the task driver (with v1.3b and the mode plugin), never
    without it, never with the compaction plugin."""
    MODELS = ("Inkling-2-Mini-UD-Q3_K_XL.gguf", "Inkling-2-Mini-UD-Q2_K_XL.gguf", "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf",
              "Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0-mtp.gguf", "Qwen3.8-27B-UD-IQ1_S.gguf", "Ornith-1.5-35B-A3B-APEX-MTP-I-Mini.gguf",
              "gemma-4-26B-A4B-it-UD-Q3_K_M.gguf", "Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf", "turboderp__Qwen3.8-27B-exl3__SCP_1.75bpw", None)

    @NEED_RELEASE
    def test_every_session_has_the_driver_and_never_the_compaction_plugin(self):
        for m in self.MODELS:
            st = {"models": {m: {"setup": "standard", "setup_default": "task-driver"}}} if m else {}
            with mock.patch.object(L, "save_state", lambda x: None):
                sid = L.the_setup(st)
            for mode in L.MODES:
                cfg = json.loads(L.session_config({"models": {}}, sid, mode))
                files = [f.rsplit("/", 1)[-1] for f, o in cfg["plugin"]]
                self.assertEqual(files, ["system-prompt-0.4.4c.js", "opencode-task-driver-0.4.4c.js", "interaction-mode.js"], (m, mode))

    def test_the_launcher_and_attach_use_the_one_setup(self):
        import inspect
        self.assertIn("sid = the_setup(st)", inspect.getsource(L.main))
        self.assertIn("sid = the_setup(st)", inspect.getsource(L.attach))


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

    def test_the_launcher_passes_it_only_to_sessions_whose_driver_cannot_take_answers(self):
        opts = lambda sid, mode: next(o for f, o in json.loads(L.session_config({"models": {}}, sid, mode))["plugin"] if f.endswith("interaction-mode.js"))
        self.assertEqual(opts("task-driver", "autonomous"), {"default": "autonomous"})       # v4.2.1 takes answers in every mode
        self.assertEqual(opts("task-driver", "interactive"), {"default": "interactive"})
        self.assertEqual(opts("task-driver", "plan-first"), {"default": "plan-first"})


class TestSidebar(unittest.TestCase):
    """The task driver's list in opencode's sidebar: a TUI plugin, for the sessions the launcher starts only, on by default,
    off with llm-launch --sidebar off; never part of a setup (the model does not see it)."""
    def setUp(self):
        self.t = tempfile.mkdtemp(); self.addCleanup(shutil.rmtree, self.t, True)
        self.state = os.path.join(self.t, ".config", "llm-launch")
        self.printed = []
        env = {k: v for k, v in os.environ.items() if k != "OPENCODE_TUI_CONFIG"}
        for p in (mock.patch.object(L, "STATE_DIR", self.state), mock.patch.object(L, "STATE_FILE", os.path.join(self.state, "state.json")),
                  mock.patch.object(L, "TUI_JSON", os.path.join(self.state, "tui.json")), mock.patch.object(L, "opencode_version", lambda: "1.18.34"),
                  mock.patch.dict(os.environ, env, clear=True),
                  mock.patch("builtins.print", lambda *a, **k: self.printed.append(" ".join(map(str, a))))):
            p.start(); self.addCleanup(p.stop)

    def written(self):
        with open(os.path.join(self.state, "tui.json")) as f: return json.load(f)

    def test_a_fresh_install_gets_it(self):
        path = L.sidebar_config({})                                     # no saved choice, no ~/.config/llm-launch yet
        self.assertEqual(path, os.path.join(self.state, "tui.json"))
        self.assertEqual(self.written(), {"$schema": "https://opencode.ai/tui.json", "plugin_enabled": {"internal:sidebar-todo": False},
                                          "plugin": [["file://" + os.path.join(KIT, "plugins", "driver-tui-0.2.0.tsx"), {}]]})
        self.assertEqual(self.printed, [])
        self.assertEqual(sorted(os.listdir(self.state)), ["tui.json"])
        self.assertEqual(L.opencode_env("{}", path)["OPENCODE_TUI_CONFIG"], path)
        self.assertEqual(L.sidebar_config({"sidebar": True}), path)

    def test_off_leaves_opencode_as_it_was(self):
        with mock.patch.object(L, "opencode_version", lambda: self.fail("asked for the version although it is off")):
            self.assertIsNone(L.sidebar_config({"sidebar": False}))
        self.assertFalse(os.path.exists(self.state))
        self.assertNotIn("OPENCODE_TUI_CONFIG", L.opencode_env("{}", None))
        self.assertNotIn("OPENCODE_TUI_CONFIG", L.opencode_env("{}"))
        self.assertEqual(L.opencode_env("{}"), dict(os.environ, OPENCODE_CONFIG_CONTENT="{}", OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX="1048576"))

    def test_the_switch(self):
        def run(*args):
            with mock.patch.object(L.sys, "argv", ["llm-launch", *args]), mock.patch.object(L.signal, "signal", lambda *a: None):
                return L.main()
        L.save_state({"mode": "autonomous"})
        self.assertEqual(run("--sidebar", "off"), 0)
        self.assertEqual(L.load_state(), {"mode": "autonomous", "sidebar": False})      # the other choices are kept
        self.assertIsNone(L.sidebar_config(L.load_state()))
        self.assertEqual(run("--sidebar", "on"), 0)
        self.assertIsNotNone(L.sidebar_config(L.load_state()))
        for bad in (("--sidebar",), ("--sidebar", "maybe")):
            self.assertEqual(run(*bad), 1)
            self.assertEqual(L.load_state()["sidebar"], True)

    def test_the_opencode_version(self):
        for v, want in (("1.18.34", "full"), ("1.18.35", "beside"), ("1.19.0", "beside"), ("2.0.0", "beside"), ("1.18.33", None), ("1.9.99", None),
                        ("", None), ("local", None), ("1.18.34-beta.1", None)):
            shutil.rmtree(self.state, True)
            with mock.patch.object(L, "opencode_version", lambda: v):
                path = L.sidebar_config({})
            if want is None:
                self.assertIsNone(path, v); self.assertFalse(os.path.exists(self.state), v); continue
            self.assertEqual("plugin_enabled" in self.written(), want == "full", v)      # a newer one keeps opencode's own panel

    def test_a_tui_config_of_your_own_is_left_alone(self):
        with mock.patch.dict(os.environ, {"OPENCODE_TUI_CONFIG": "/mine/tui.json"}):
            self.assertIsNone(L.sidebar_config({}))
            self.assertEqual(L.opencode_env("{}", L.sidebar_config({}))["OPENCODE_TUI_CONFIG"], "/mine/tui.json")
        self.assertFalse(os.path.exists(self.state))

    def test_a_missing_or_changed_file_or_a_folder_it_cannot_write_only_loses_the_sidebar(self):
        k = json.loads(json.dumps(kit_json())); k["sidebar"]["sha256"] = "0" * 64
        self.assertIsNone(L.sidebar_config({}, k))
        k.pop("sidebar")
        self.assertIsNone(L.sidebar_config({}, k))                      # a kit without one
        with open(os.path.join(self.t, "file"), "w"): pass
        with mock.patch.object(L, "STATE_DIR", os.path.join(self.t, "file", "x")):
            self.assertIsNone(L.sidebar_config({}))

    @NEED_RELEASE
    def test_it_is_no_part_of_the_setup_and_never_a_session_plugin(self):
        for mode in L.MODES:
            cfg = json.loads(L.session_config({"models": {}}, None, mode))
            self.assertEqual([f.rsplit("/", 1)[-1] for f, o in cfg["plugin"]],
                             ["system-prompt-0.4.4c.js", "opencode-task-driver-0.4.4c.js", "interaction-mode.js"])
            self.assertNotIn("driver-tui", json.dumps(cfg))
        with open(os.path.join(KIT, "llm-launch.py")) as f: src = f.read()
        self.assertEqual(src.count("opencode_env(session_config(prov, sid, mode), sidebar_config(st))"), 2)     # the launch and --attach
        self.assertNotIn('"tui.json")', src.replace('TUI_JSON = os.path.join(STATE_DIR, "tui.json")', ""))      # never your own one

    @NEED_RELEASE
    def test_setup_lists_it(self):
        with mock.patch.object(L.sys, "argv", ["llm-launch", "--fetch-plugins"]), mock.patch.object(L.signal, "signal", lambda *a: None):
            self.assertEqual(L.main(), 0)
        self.assertTrue(any("driver-tui-0.2.0.tsx" in x for x in self.printed), self.printed)
        with open(os.path.join(KIT, "setup.sh")) as f: self.assertIn("--fetch-plugins", f.read())

    @NEED_RELEASE
    def test_the_file_is_the_driver_repos_build_and_looks_where_the_driver_writes(self):
        sb = kit_json()["sidebar"]
        with open(os.path.join(KIT, sb["file"])) as f: text = f.read()
        self.assertTrue(text.startswith("/** @jsxImportSource @opentui/solid */\n// opencode-task-driver's sidebar 0.2.0 -- built from"), text[:120])
        with open(DRIVER_JS) as f: drv = f.read()
        self.assertIn('path.join(base, "opencode", "task-driver")', drv)
        self.assertIn('join((env && env.XDG_DATA_HOME) || join(home, ".local", "share"), "opencode", "task-driver")', text)
        self.assertFalse(os.path.exists(os.path.join(KIT, "plugins", "driver-tui-0.1.0.tsx")))                  # no longer shipped
        name = 'replace(/[^A-Za-z0-9_-]/g, "_") + ".json"'
        self.assertIn(name, drv); self.assertIn(name, text)

    def test_it_reads_only_and_sends_nothing(self):
        """A task's details are the window's own dialog: the file writes nothing and calls nothing of the session."""
        with open(os.path.join(KIT, kit_json()["sidebar"]["file"])) as f: text = f.read()
        self.assertEqual(sorted(set(re.findall(r"\bfs\.(\w+)", text))), ["readFileSync", "statSync"])
        for word in ("api.client", "fetch(", "promptAsync", "session.prompt", "kv.set", "child_process", "process.kill", "plugins.deactivate", "plugins.activate"):
            self.assertNotIn(word, text)
        self.assertIn('slashName: "tasks"', text)
        with open(os.path.join(KIT, "plugins", "interaction-mode.js")) as f: self.assertNotRegex(f.read(), r"""["']tasks["']\s*[:\]]""")   # no other /tasks
        with open(os.path.join(KIT, "README.md")) as f: readme = f.read()
        self.assertIn("type `/tasks` and press Enter", readme)

    def test_check_kit_rules(self):
        self.assertEqual(C.check(kit_json()), [])
        def bad(**change):
            k = json.loads(json.dumps(kit_json())); k["sidebar"].update(change); return C.check(k)
        for change, words in (({"sha256": "0" * 64}, "does not match its sha256"), ({"file": "plugins/nothing.tsx"}, "no .tsx file"),
                              ({"file": "plugins/interaction-mode.js"}, "no .tsx file"), ({"hides": ["some-other-plugin"]}, "not one of opencode's sidebar panels"),
                              ({"options": {"dir": "/elsewhere"}}, "same 'dir' option"), ({"extra": 1}, "unknown key"), ({"name": ""}, "needs a name")):
            got = bad(**change)
            self.assertTrue(any(words in x for x in got), (change, got))
        k = json.loads(json.dumps(kit_json()))
        k["setups"][0]["plugins"].append({"name": "x", "file": k["sidebar"]["file"], "sha256": k["sidebar"]["sha256"]})
        self.assertTrue(any("not a session plugin" in x for x in C.check(k)), C.check(k))
        with mock.patch.object(C, "KIT", self.t):
            os.makedirs(os.path.join(self.t, "plugins"))
            body = 'import x from "left-pad"\nexport default { id: "a", tui: 1 }\n'
            with open(os.path.join(self.t, "plugins", "s.tsx"), "w") as f: f.write(body)
            import hashlib
            out = []; C.check_sidebar({"name": "n", "file": "plugins/s.tsx", "sha256": hashlib.sha256(body.encode()).hexdigest()}, [], out)
            self.assertEqual(out, ["n: imports left-pad (opencode provides only solid-js, @opentui/* and node's modules)"])


class TestLauncherMode(unittest.TestCase):
    """The launcher asks how the agent should work at each start (remembered), and starts the mode plugin in that mode in
    every setup; a fresh install starts autonomous, the tested mode."""
    PROV = {"npm": "@ai-sdk/openai-compatible", "models": {}}

    def plugin_opts(self, sid, mode):
        cfg = json.loads(L.session_config(self.PROV, sid, mode))
        return [{k: v for k, v in o.items() if k != "answersAsRequests"} for f, o in cfg["plugin"] if f.endswith("/plugins/interaction-mode.js")]

    def test_every_setup_gets_the_plugin_with_the_chosen_mode(self):
        for sid in ("task-driver",):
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


class TestLmdashServe(unittest.TestCase):
    """lmdash-serve (2026-12-02): LM-Dash's Simple launcher starts the kit's PolyStrata / EXL3 models through it, exactly
    as llm-launch starts them -- the same run config (RAM budget, K/V, sampling, drafting, the thinking level as a number:
    balanced 0.4 unless told another), the same start and checks, no questions. And make-profiles.py writes the profiles
    LM-Dash starts that way, plus "launcher": {"kit": ...} so LM-Dash finds the kit."""
    INK = "Inkling-2-Mini-UD-Q3_K_XL.gguf"

    def setUp(self):
        import importlib.machinery
        self.tmp = tempfile.TemporaryDirectory(); self.t = self.tmp.name
        loader = importlib.machinery.SourceFileLoader("lmdash_serve", os.path.join(KIT, "lmdash-serve"))
        spec = importlib.util.spec_from_loader("lmdash_serve", loader)
        self.S = importlib.util.module_from_spec(spec); loader.exec_module(self.S)

    def tearDown(self): self.tmp.cleanup()

    def model(self, name=INK, native=262144):
        return write_gguf(os.path.join(self.t, name), {"token_embd.weight": MIB}, {"general.architecture": "x", "x.context_length": native})

    def run_main(self, argv):
        import io, contextlib
        out, err = io.StringIO(), io.StringIO()
        code = None
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
             mock.patch.object(self.S.L, "load_state", lambda: {"ram_budget_mib": 12032}), \
             mock.patch.object(self.S.L, "meminfo", lambda: {"MemAvailable": 14000, "MemTotal": 15770}):
            try: code = self.S.main(argv)
            except SystemExit as e: code = e.code
        return code, out.getvalue(), err.getvalue()

    def test_check_writes_llm_launchs_run_config_with_the_thinking_level_as_a_number(self):
        p = self.model()
        code, out, _ = self.run_main(["--model", p, "--ctx", "131072", "--port", "8190", "--check"])
        self.assertEqual(code, 0)
        cfg = json.loads(out[out.index("{"):])
        self.assertEqual(cfg["reasoning_effort"], 0.4)                       # balanced, sent explicitly
        self.assertNotIn("--draft-model", cfg["args"])                       # drafting off: llm-launch's default for Inkling
        self.assertEqual(cfg["args"][cfg["args"].index("--max-context") + 1], "131072")
        self.assertEqual((cfg["port"], cfg["host"], cfg["answer_room"]), (8190, "127.0.0.1", False))
        self.assertIn("thinking balanced (0.4)", out)
        for level, want in (("low", 0.2), ("medium", 0.7), ("high", 0.9), ("max", 0.99)):
            code, out, _ = self.run_main(["--model", p, "--ctx", "131072", "--port", "8190", "--thinking", level, "--check"])
            self.assertEqual(json.loads(out[out.index("{"):])["reasoning_effort"], want, level)
        code, _, err = self.run_main(["--model", p, "--ctx", "131072", "--port", "8190", "--thinking", "huge", "--check"])
        self.assertEqual(code, 2); self.assertIn("low, balanced, medium, high, max", err)

    def test_only_the_kits_engine_models(self):
        bonsai = write_gguf(os.path.join(self.t, "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"), {"token_embd.weight": MIB}, {"general.architecture": "qwen3"})
        code, _, err = self.run_main(["--model", bonsai, "--ctx", "65536", "--port", "8190", "--check"])
        self.assertEqual(code, 2); self.assertIn("LM-Dash starts llama.cpp models itself", err)
        code, _, err = self.run_main(["--model", os.path.join(self.t, "nothing.gguf"), "--ctx", "65536", "--port", "8190", "--check"])
        self.assertEqual(code, 2); self.assertIn("no model file", err)
        q = self.model("Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf")
        code, _, err = self.run_main(["--model", q, "--ctx", "65536", "--port", "8190", "--thinking", "high", "--check"])
        self.assertEqual(code, 2); self.assertIn("takes no thinking level", err)
        code, _, err = self.run_main(["--model", self.model(), "--ctx", "131072", "--port", "8190"])
        self.assertEqual(code, 2); self.assertIn("PolyStrata is not installed", err)      # nothing started without it

    def test_a_start_says_loading_then_ready_on_its_port_and_a_failure_ends_with_one_error_line(self):
        p = self.model()
        class FakeP:
            pid, engine_log = 999999, None
            def poll(self): return 0
            def wait(self): return 0
        started, stopped = [], []
        def start_poly(model, c, port, log):
            started.append((model["name"], c["ctx"], c["thinking"], port)); return FakeP(), ["argv"]
        for up, code_want in (("ok", 1), ("failed", 1)):
            with mock.patch.object(self.S.L, "poly_installed", lambda: True), mock.patch.object(self.S.L, "start_poly", start_poly), \
                 mock.patch.object(self.S.L, "server_up", lambda *a, **k: up), mock.patch.object(self.S.L, "LOG_DIR", self.t), \
                 mock.patch.object(self.S.L, "explain_poly_failure", lambda log, c: print("PolyStrata did not start. (explained)")), \
                 mock.patch.object(self.S, "stop", lambda q: stopped.append(up)):
                code, out, err = self.run_main(["--model", p, "--ctx", "131072", "--port", "8191", "--thinking", "high"])
            self.assertEqual(code, code_want)
            self.assertTrue(out.startswith(f"load_model: loading model '{p}'"))
            if up == "ok":
                self.assertIn("ready: http://127.0.0.1:8191\n", out)
                self.assertIn("error: the engine stopped", err)               # it ended on its own: said so
            else:
                self.assertNotIn("ready:", out)
                self.assertEqual(err.strip().splitlines()[-1], "error: PolyStrata did not start: see the log above")
                self.assertEqual(stopped[-1], "failed")
        self.assertEqual(started[0], (self.INK, 131072, "high", 8191))

    def test_stop_ends_the_engines_whole_group_inside_three_seconds(self):
        q = subprocess.Popen(["sh", "-c", "trap '' TERM; sleep 30 & sleep 30"], start_new_session=True)
        t0 = __import__("time").time()
        self.S.stop(q)
        self.assertIsNotNone(q.poll())
        self.assertLess(__import__("time").time() - t0, 3.0)

    def test_make_profiles_writes_the_kit_engine_profiles_and_launcher_kit(self):
        P = load("make_profiles", "make-profiles.py")
        p = self.model()
        with mock.patch.object(P.L, "meminfo", lambda: {"MemAvailable": 14000, "MemTotal": 15770}):
            profs = P.kit_engine_profiles({"path": p, "name": self.INK, "dir": self.t}, {"ram_budget_mib": 12032})
        self.assertEqual({k: (v["engine"], v["kitEngine"], v["ctx"], v["draft"], v["kitDefault"], v.get("thinking")) for k, v in profs.items()},
                         {"inkling-2-mini-ud-q3-k-xl-131k": ("kit", "polystrata", 131072, False, True, "balanced"),
                          "inkling-2-mini-ud-q3-k-xl-262k": ("kit", "polystrata", 262144, False, False, "balanced")})
        self.assertEqual(P.kit_engine_profiles({"path": "/x/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf", "name": "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf", "dir": "/x"}, {}), {})
        cfg, changed = P.kit_launcher({"port": 3000, "launcher": {"default": "simple"}})
        self.assertTrue(changed)
        self.assertEqual(cfg, {"port": 3000, "launcher": {"default": "simple", "kit": KIT}, "imagesDefault": False})   # 12-08: Images off here
        self.assertEqual(P.kit_launcher(cfg), (cfg, False))                 # already named: left as it is
        # the llama.cpp presets: the one llm-launch proposes is marked
        for name in ("Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf",):
            q = write_gguf(os.path.join(self.t, name), {"token_embd.weight": MIB}, {"general.architecture": "qwen3", "qwen3.nextn_predict_layers": 1})
            with mock.patch.object(P.L, "load_tuned", lambda: {}), mock.patch.object(P.L, "load_state", lambda: {}):
                lp = P.profiles_for({"path": q, "name": name, "dir": self.t})
        self.assertEqual({k: v["kitDefault"] for k, v in lp.items()}, {"bonsai2.5-27b-mtp-50k": False, "bonsai2.5-27b-97k": True})


class TestLocalBinOnThePath(unittest.TestCase):
    """install-lmdash.sh puts lmdash, lmdash-cli and llm-launch in ~/.local/bin; it (and every kit update, which need not
    reinstall the dashboard) puts ~/.local/bin on the PATH (Kyle 12-04): one marked block in ~/.profile and ~/.bashrc,
    written once, with $HOME left for the shell (no home path in the file) and a guard, so sourcing it twice adds it once."""
    BASE = "/usr/bin:/bin"

    def run_path_only(self, home, path=BASE):
        return subprocess.run(["bash", os.path.join(KIT, "install-lmdash.sh"), "--path-only"], capture_output=True, text=True,
                              env={"HOME": home, "PATH": path}, timeout=30)

    def shell_path(self, home, cmd):
        r = subprocess.run(["bash", "-ic", cmd], capture_output=True, text=True, env={"HOME": home, "PATH": self.BASE, "TERM": "dumb"},
                           stdin=subprocess.DEVNULL, timeout=30)
        return r.stdout.strip().splitlines()[-1]

    def test_one_block_each_written_once_and_a_new_terminal_finds_the_commands(self):
        with tempfile.TemporaryDirectory() as h:
            with open(os.path.join(h, ".bashrc"), "w") as f: f.write('case $- in\n    *i*) ;;\n      *) return;;\nesac\nalias ll="ls -l"\n')
            r = self.run_path_only(h)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("open a new terminal or run: source ~/.bashrc", r.stdout)
            self.run_path_only(h)                                                     # again: nothing more
            for name in (".profile", ".bashrc"):
                with open(os.path.join(h, name)) as f: text = f.read()
                self.assertEqual(text.count(L.PATH_MARK), 1, name)
                self.assertNotIn(h, text, "no home path written: $HOME stays for the shell")
                self.assertIn('"$HOME/.local/bin', text)
            with open(os.path.join(h, ".bashrc")) as f: self.assertTrue(f.read().startswith('case $- in'), "the lines already there are kept")
            want = os.path.join(h, ".local", "bin")
            p = self.shell_path(h, 'echo "$PATH"')                                     # a new terminal
            self.assertEqual(p.split(":").count(want), 1, p)
            p = self.shell_path(h, 'source ~/.bashrc; source ~/.bashrc; echo "$PATH"')  # "source ~/.bashrc" again and again
            self.assertEqual(p.split(":").count(want), 1, p)

    def test_already_on_the_path_says_nothing_to_do(self):
        with tempfile.TemporaryDirectory() as h:
            r = self.run_path_only(h, path=os.path.join(h, ".local", "bin") + ":" + self.BASE)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertNotIn("source ~/.bashrc", r.stdout)

    def test_the_installer_and_every_update_do_it(self):
        src = open(os.path.join(KIT, "install-lmdash.sh")).read()
        self.assertIn(L.PATH_MARK, src)
        self.assertLess(src.index("local_bin_on_path\n"), src.index('[ "$UPDATE" = 1 ]'), "the --update run does it too")
        self.assertLess(src.index('"--path-only"'), src.index("command -v node"), "--path-only needs no Node.js and no download")
        for installed in (True, False):                                               # once the commands are there
            calls = []
            with tempfile.TemporaryDirectory() as h, mock.patch.object(L, "HOME", h), \
                 mock.patch.dict(os.environ, {"LLM_LAUNCH_UPDATED_FROM": json.dumps(["abc1234", L.load_kit().get("setup")])}), \
                 mock.patch.object(L, "fetch_plugins", lambda kit: []), mock.patch.object(L, "check_setup", lambda kit=None: True), \
                 mock.patch.object(L, "update_dashboard", lambda: False), mock.patch.object(L, "whatsnew_once", lambda: False), \
                 mock.patch.object(L.subprocess, "call", lambda a, **k: calls.append(a) or 0), mock.patch("builtins.print"):
                if installed:
                    os.makedirs(os.path.join(h, ".local", "bin")); open(os.path.join(h, ".local", "bin", "llm-launch"), "w").close()
                self.assertTrue(L.post_update())
            self.assertEqual(["bash", L.LMDASH_SCRIPT, "--path-only"] in calls, installed)


class TestLmDashRename(unittest.TestCase):
    """Kyle 12-08: the dashboard is LM-Dash (it was LL-Dash). An installed kit keeps working through an update: the old
    file names are links to the new (an llm-launch from before runs install-lldash.sh and reads its BUNDLE= line; a
    dashboard bundle from before starts the kit's lldash-serve), the old commands, LLDASH_HOME and the PATH block from
    before still count, and --path-only adds the new command names beside the old ones."""
    BASE = "/usr/bin:/bin"

    def test_the_old_file_names_are_links_to_the_new(self):
        for old, new in (("install-lldash.sh", "install-lmdash.sh"), ("lldash-serve", "lmdash-serve")):
            p = os.path.join(KIT, old)
            self.assertTrue(os.path.islink(p), old)
            self.assertEqual(os.readlink(p), new, old)
            self.assertEqual(os.path.realpath(p), os.path.realpath(os.path.join(KIT, new)))
            self.assertTrue(os.access(p, os.X_OK), old)

    def test_an_llm_launch_from_before_finds_the_new_bundle_through_the_old_name(self):
        """lldash-20261208c's llm-launch read install-lldash.sh's BUNDLE= (re '^BUNDLE=(\\S+)') and compared it with
        the installed one: through the link it sees the new bundle, so its update installs it."""
        old = re.search(r'^BUNDLE=(\S+)', open(os.path.join(KIT, "install-lldash.sh")).read(), re.M).group(1)
        self.assertEqual(old, L.dashboard_bundle_wanted())
        self.assertTrue(old.startswith("lmdash-dashboard-"), old)
        rel = re.search(r'^REL=(\S+)', open(os.path.join(KIT, "install-lmdash.sh")).read(), re.M).group(1)
        self.assertRegex(rel, r"^lmdash-\d{8}[a-z]?$")

    def test_lldash_home_still_names_the_folder(self):
        code = "import importlib.util,sys; s=importlib.util.spec_from_file_location('L', sys.argv[1]); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); print(m.LMDASH_HOME)"
        run = lambda env: subprocess.run([sys.executable, "-c", code, os.path.join(KIT, "llm-launch.py")], capture_output=True, text=True,
                                         env=dict({"PATH": os.environ["PATH"], "HOME": "/h"}, **env), timeout=60).stdout.strip().splitlines()[-1]
        self.assertEqual(run({}), "/h/llm-lab")
        self.assertEqual(run({"LLDASH_HOME": "/old"}), "/old")
        self.assertEqual(run({"LMDASH_HOME": "/new", "LLDASH_HOME": "/old"}), "/new")

    def test_path_only_keeps_the_old_block_and_adds_the_new_commands(self):
        with tempfile.TemporaryDirectory() as h:
            lab = os.path.join(h, "llm-lab", "dashboard"); os.makedirs(lab); open(os.path.join(lab, "server4.js"), "w").close()
            b = os.path.join(h, ".local", "bin"); os.makedirs(b)
            for n in ("lldash", "lldash-cli", "llm-launch"):                           # what lldash-20261208c's installer wrote
                with open(os.path.join(b, n), "w") as f: f.write("#!/usr/bin/env bash\n")
            block = f"\n{L.OLD_PATH_MARK}\ncase x in esac\n# <<< local-llm-8gb-kit <<<\n"
            for name in (".profile", ".bashrc"):
                with open(os.path.join(h, name), "w") as f: f.write("# already there\n" + block)
            r = subprocess.run(["bash", os.path.join(KIT, "install-lmdash.sh"), "--path-only"], capture_output=True, text=True,
                               env={"HOME": h, "PATH": self.BASE}, timeout=30)
            self.assertEqual(r.returncode, 0, r.stderr)
            for name in (".profile", ".bashrc"):
                with open(os.path.join(h, name)) as f: text = f.read()
                self.assertEqual((text.count(L.OLD_PATH_MARK), text.count(L.PATH_MARK)), (1, 0), f"{name}: no second block")
            for n in ("lmdash", "lmdash-cli", "lldash", "lldash-cli", "llm-launch"):
                p = os.path.join(b, n)
                self.assertTrue(os.access(p, os.X_OK), n)
            self.assertIn(f'cd "{lab}" && exec node server4.js', open(os.path.join(b, "lmdash")).read())
            self.assertEqual(open(os.path.join(b, "lmdash")).read(), open(os.path.join(b, "lldash")).read())
            self.assertIn(os.path.join(lab, "dash-cli", "cli.js"), open(os.path.join(b, "lmdash-cli")).read())
            self.assertIn(f'exec python3 "{os.path.realpath(KIT)}/llm-launch.py"', open(os.path.join(b, "llm-launch")).read())
        with tempfile.TemporaryDirectory() as h:                                      # no dashboard installed: only the PATH block
            r = subprocess.run(["bash", os.path.join(KIT, "install-lldash.sh"), "--path-only"], capture_output=True, text=True,
                               env={"HOME": h, "PATH": self.BASE}, timeout=30)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertFalse(os.path.exists(os.path.join(h, ".local", "bin", "lmdash")))
            with open(os.path.join(h, ".bashrc")) as f: self.assertEqual(f.read().count(L.PATH_MARK), 1)

    def test_kit_status_says_supervised_for_either_name(self):
        for env, want in (({}, False), ({"LMDASH_SUPERVISED": "1"}, True), ({"LLDASH_SUPERVISED": "1"}, True)):
            clean = {k: v for k, v in os.environ.items() if k not in ("LMDASH_SUPERVISED", "LLDASH_SUPERVISED")}
            with mock.patch.dict(os.environ, dict(clean, **env), clear=True), mock.patch.object(L, "updates_waiting", lambda timeout=8: []):
                self.assertIs(L.kit_status()["dashboard"]["supervised"], want, env)


class TestWhatsNew(unittest.TestCase):
    """WHATSNEW.md (Kyle 12-04: "an intro/walkthrough on how to use the new stuff, what command to start using"):
    short, plain, linked from the README; llm-launch shows it once per version of its text on a terminal start (and right
    after a terminal update), then waits for Enter so the dashboard's output does not scroll it away."""

    def text(self): return open(os.path.join(KIT, "WHATSNEW.md")).read()

    def test_it_says_how_to_start_in_one_screen(self):
        t = self.text()
        lines = t.rstrip("\n").split("\n")
        self.assertLessEqual(len(lines), 32, "under one screen")
        self.assertLessEqual(max(map(len, lines)), 80, "fits an 80-column terminal")
        for s in ("llm-launch", "llm-launch --attach", "llm-launch --menu", "source ~/.bashrc", "Tune all setups", "Check for updates",
                  "Help: how this works", "15.7 GB"):
            self.assertIn(s, t, s)
        for c in json.load(open(os.path.join(KIT, "configs.json")))["configs"]:
            self.assertIn(c["name"].split(" (")[0], t, c["name"])
        for w in (r"127\.0\.0\.1", r"\blab\b", r"driver v", r"v1\.3", r"PolyStrata"):     # plain words: no addresses, versions, engines
            self.assertIsNone(re.search(w, t, re.I), w)
        self.assertIn("(WHATSNEW.md)", open(os.path.join(KIT, "README.md")).read())

    def test_shown_once_per_text_and_never_without_a_terminal(self):
        out = []
        with tempfile.TemporaryDirectory() as t, mock.patch.object(L, "STATE_DIR", t), mock.patch.object(L, "WHATSNEW_SEEN", os.path.join(t, "whatsnew-seen")), \
             mock.patch("builtins.print", lambda *a, **k: out.append(" ".join(map(str, a)))), mock.patch("builtins.input", lambda p="": "") as _i, \
             mock.patch.object(L.sys.stdin, "isatty", lambda: True):
            self.assertTrue(L.whatsnew_once())
            self.assertIn("llm-launch --attach", "\n".join(out))
            self.assertNotIn("**", "\n".join(out), "markdown marks are not printed")
            self.assertFalse(L.whatsnew_once(), "once")
            with open(os.path.join(t, "whatsnew-seen"), "w") as f: f.write("an older text")
            with mock.patch.object(L, "NONINTERACTIVE", [True]): self.assertFalse(L.whatsnew_once(), "the dashboard's update job: no")
            self.assertTrue(L.whatsnew_once(), "a changed text is shown again")
        with tempfile.TemporaryDirectory() as t, mock.patch.object(L, "STATE_DIR", t), mock.patch.object(L, "WHATSNEW_SEEN", os.path.join(t, "s")), \
             mock.patch("builtins.print"), mock.patch.object(L.sys.stdin, "isatty", lambda: False):
            self.assertFalse(L.whatsnew_once())
            self.assertFalse(os.path.exists(os.path.join(t, "s")), "not marked seen when nobody saw it")

    def test_main_shows_it_before_the_dashboard_starts(self):
        import inspect
        src = inspect.getsource(L.main)
        self.assertLess(src.index("whatsnew_once()"), src.index("dash = dashboard_dir()"))
        self.assertGreater(src.index("whatsnew_once()"), src.index('if "--attach" in sys.argv'))
        self.assertIn("whatsnew_once()", inspect.getsource(L.post_update))


class HuggingFaceToken(unittest.TestCase):
    """Downloads use a Hugging Face token when there is one (HF_TOKEN, else the file `hf auth login` writes, which
    `llm-launch --hf-login` writes too); it is sent to huggingface.co only, never on to the file servers it redirects to."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.env = mock.patch.dict(os.environ, {"HF_HOME": self.tmp}, clear=False)
        self.env.start(); self.addCleanup(self.env.stop)
        for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_TOKEN_PATH"): os.environ.pop(k, None)

    def test_no_token_means_no_header(self):
        self.assertIsNone(L.hf_token())
        r = L.hf_request(L.HF + "/org/repo/resolve/abc/x.gguf")
        self.assertFalse(r.has_header("Authorization"))

    def test_the_env_wins_then_the_login_file(self):
        with open(os.path.join(self.tmp, "token"), "w") as fh: fh.write("hf_file\n")
        self.assertEqual(L.hf_token(), "hf_file")
        os.environ["HF_TOKEN"] = "hf_env"
        self.assertEqual(L.hf_token(), "hf_env")

    def test_sent_to_huggingface_only_and_not_on_redirects(self):
        os.environ["HF_TOKEN"] = "hf_x"
        r = L.hf_request(L.HF + "/org/repo/resolve/abc/x.gguf", {"Range": "bytes=5-"})
        self.assertEqual(r.unredirected_hdrs.get("Authorization"), "Bearer hf_x")
        self.assertNotIn("Authorization", r.headers)                      # not copied onto a redirect
        self.assertEqual(r.get_header("Range"), "bytes=5-")
        self.assertFalse(L.hf_request("https://example.org/file").has_header("Authorization"))

    def test_login_checks_the_token_then_saves_it_private(self):
        with mock.patch.object(L, "hf_whoami", return_value=("someone", None)), \
             mock.patch("getpass.getpass", return_value="  hf_good \n"):
            self.assertEqual(L.hf_login(), 0)
        p = os.path.join(self.tmp, "token")
        self.assertEqual(open(p).read().strip(), "hf_good")
        self.assertEqual(os.stat(p).st_mode & 0o777, 0o600)
        self.assertEqual(L.hf_token(), "hf_good")
        self.assertEqual(L.hf_logout(), 0)
        self.assertFalse(os.path.exists(p))

    def test_a_token_huggingface_refuses_is_not_saved(self):
        with mock.patch.object(L, "hf_whoami", return_value=(None, "Hugging Face did not accept this token")), \
             mock.patch("getpass.getpass", return_value="hf_bad"):
            self.assertEqual(L.hf_login(), 1)
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "token")))


class TestQwen4First(unittest.TestCase):
    """Kyle 12-07: the kit prioritizes Qwen 4 35B-A3B (UD-IQ4_XS recommended, UD-IQ3_XXS the lighter size, both on
    PolyStrata v0.2.20-poly.12 at unsloth's revision 85a51187), prefers UD-IQ4_XS "unless there's a big speed or context
    penalty" (llm-tune --qwen4 measures both here), and finds the largest context by a search, not a fixed ladder."""
    IQ4, IQ3 = "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.t = self.tmp.name

    def tearDown(self): self.tmp.cleanup()

    def model(self, name, native=1048576):
        p = write_gguf(os.path.join(self.t, name), {"token_embd.weight": MIB}, {"general.architecture": "qwen4exp", "qwen4exp.context_length": native})
        return {"path": p, "name": name, "size": 1, "dir": self.t, "repo": "x"}

    def test_the_downloads_pin_unsloths_revision_and_share_the_ngram_table(self):
        d4, d3 = L.DOWNLOADS[0], L.DOWNLOADS[1]                                   # first in the download menu
        self.assertEqual([d["files"][0][0] for d in (d4, d3)], [self.IQ4, self.IQ3])
        table = (21760487616, "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e")   # Q8_0 (Kyle 12-09): UD-Q6_K's part 2
        for d, size, sha, sub in ((d4, 20516282464, "513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c", "UD-IQ4_XS"),
                                  (d3, 17214963808, "5dd9d1b30830d9573649aa1d2d2e5a6533e2f6c8eba27bd6e042c6a2adb50ecb", "UD-IQ3_XXS")):
            self.assertEqual((d["repo"], d["rev"], d["needs"]), ("unsloth/Qwen4-35B-A3B-GGUF", "85a51187d937d87d799be9a10fa30732ee31432c", "polystrata"))
            (n1, s1, h1), (n2, s2, h2) = d["files"]
            self.assertEqual((s1, h1), (size, sha)); self.assertEqual((s2, h2), table)
            self.assertEqual(n2, n1.replace("-00001-of-", "-00002-of-"))
            self.assertEqual(d["remote"][n1], (d["rev"], f"{sub}/{n1}")); self.assertEqual(d["remote"][n2], (d["rev"], "UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00002-of-00002.gguf"))
            self.assertIn(n1, L.POLY); self.assertTrue(d.get("new"))
        self.assertTrue(L.download_advice(d4, {"ram_budget_mib": 11264}).startswith("recommended"))
        self.assertFalse(L.download_advice(d3, {"ram_budget_mib": 11264}).startswith("recommended"))

    def test_a_second_size_links_the_table_it_already_has(self):
        body, table = b"model-a", b"the shared n-gram table"
        import hashlib
        h = lambda b: hashlib.sha256(b).hexdigest()
        da = {"label": "A", "repo": "u/q", "rev": "r1", "files": [("Q-A-00001-of-00002.gguf", len(body), h(body)), ("Q-A-00002-of-00002.gguf", len(table), h(table))]}
        db = {"label": "B", "repo": "u/q", "rev": "r1", "files": [("Q-B-00001-of-00002.gguf", len(body), h(body)), ("Q-B-00002-of-00002.gguf", len(table), h(table))]}
        models = os.path.join(self.t, "models"); dest = os.path.join(models, "u__q"); os.makedirs(dest)
        for n, b in (("Q-A-00001-of-00002.gguf", body), ("Q-A-00002-of-00002.gguf", table), ("Q-B-00001-of-00002.gguf", body)):
            open(os.path.join(dest, n), "wb").write(b)
        def no_network(*a, **k): raise AssertionError("downloaded")
        with mock.patch.object(L, "DOWNLOADS", [da, db]), mock.patch.object(L, "MODELS_DIR", models), mock.patch.object(L, "scan_models", lambda st: []), \
             mock.patch.object(L.urllib.request, "urlopen", no_network), mock.patch.object(L.shutil, "which", lambda x: None), mock.patch("builtins.print"):
            self.assertEqual(L.shared_file(db, *db["files"][1], st={}), os.path.join(dest, "Q-A-00002-of-00002.gguf"))
            self.assertTrue(L.get_download(db, {}, ask_first=False))
        b2 = os.path.join(dest, "Q-B-00002-of-00002.gguf")
        self.assertEqual(open(b2, "rb").read(), table)
        self.assertEqual(os.stat(b2).st_ino, os.stat(os.path.join(dest, "Q-A-00002-of-00002.gguf")).st_ino)   # one file on disk

    def test_qwen4_leaves_five_gib_of_the_budget_beside_its_experts(self):
        """The lab at the 8 GB card + 11 GiB RAM limits: an 8 GiB expert arena (budget less 3 GiB) was stopped for want of
        RAM by long prompts; 6 GiB (budget less 5 GiB) held a 232,891-token prompt. The other models keep 3 GiB."""
        self.assertEqual(L.poly_experts_mib(11264, self.IQ4), 6144)                       # a RAM limit set by hand (llm-launch --ram)
        self.assertEqual(L.poly_experts_mib(11264, "Inkling-2-Mini-UD-Q3_K_XL.gguf"), 8192)
        self.assertFalse(L.poly_fits(self.IQ4, 11264))                                    # part of it is read from the SSD

    def test_polystrata_sizes_itself_from_the_ram_free_at_each_start(self):
        """Kyle 12-08: "you just open apps first and then let it automatically size itself". No --ram-experts-mib by default
        (PolyStrata takes what is free at its start less 4 GiB), except where the lab measured that too thin (Qwen 4 at 262,144:
        6,912 MiB held, 7,168 did not, in 11 GiB): there the RAM free at this start less 4,608. Caps: llm-tune --arena, --ram."""
        ink = "Inkling-2-Mini-UD-Q3_K_XL.gguf"
        with mock.patch.object(L, "load_tuned", lambda: {}):
            mib, how = L.poly_auto_arena(self.IQ4, False, 131072, {}, avail=14000)
            self.assertIsNone(mib); self.assertIn("PolyStrata takes what is free when it starts", how); self.assertIn("9.7 GB", how)
            self.assertIsNone(L.poly_auto_arena(self.IQ4, False, 262144, {}, avail=14000)[0])                   # at 262,144 too (12-08: it held)
            self.assertIsNone(L.poly_auto_arena(self.IQ4, False, 327680, {}, avail=20000)[0])                   # every expert fits: all of them
            mib, how = L.poly_auto_arena(self.IQ4, False, 262144, {"ram_budget_mib": 11264}, avail=14000)
            self.assertEqual(mib, 11264 - 5120); self.assertIn("RAM limit you set", how)                       # an optional limit
            with mock.patch.dict(L.POLY[self.IQ4], reserve_mib={262144: 4608}):                                # where a reserve is measured
                self.assertEqual(L.poly_auto_arena(self.IQ4, False, 262144, {}, avail=14000)[0], 14000 - 4608)
            self.assertIsNone(L.poly_auto_arena(ink, False, 131072, {}, avail=9000)[0])                        # the others: by itself
        self.assertEqual([L.poly_reserve_mib(self.IQ4, c) for c in (65536, 131072, 262144, 1048576)], [None] * 4)   # PolyStrata's own everywhere
        self.assertIsNone(L.poly_reserve_mib(ink, 262144))

    def test_the_run_config_is_the_labs_qwen4_lane(self):
        with mock.patch.object(L, "POLY_HOME", os.path.join(self.t, "ps")), mock.patch.object(L, "meminfo", lambda: {"MemAvailable": 14000, "MemTotal": 15770}):
            for name, draft in ((self.IQ4, False), (self.IQ3, True)):
                m = self.model(name)
                c = dict(L.poly_default_config({}, m), ctx=131072)                     # no RAM limit set (the default)
                cfg = L.poly_config(m, c, 8090, "/p/pack", "/p/engine.log")
                a = cfg["args"]
                self.assertEqual((c["mtp"], "--no-draft" in a, cfg.get("mtp", True)), (draft, not draft, draft), name)   # IQ3_XXS: its own MTP block
                self.assertEqual((cfg["arch"], cfg["reasoning_effort"], cfg["answer_room"], cfg["env"]), ("qwen4exp", "high", False, {"STRATA_ROUTE_TAIL_SKIP": "0"}))
                self.assertEqual((a[a.index("--kv") + 1], a[a.index("--max-context") + 1]), ("q8_0", "131072"))
                self.assertNotIn("--ram-experts-mib", a)                                  # at 131,072 PolyStrata sizes itself (12-08)
                self.assertEqual(cfg["sampling"], {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0})
        self.assertFalse(L.POLY[self.IQ4].get("thinking")); self.assertIsNone(L.POLY[self.IQ4]["small_card"])

    def test_qwen4_is_first_in_the_model_list_and_the_saved_setups(self):
        names = ["Inkling-2-Mini-UD-Q3_K_XL.gguf", self.IQ3, "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf", self.IQ4]
        for n in names: self.model(n)
        open(os.path.join(self.t, self.IQ4.replace("-00001-", "-00002-")), "w").close()      # the table: never listed as a model
        with mock.patch.object(L, "DEFAULT_DIRS", [self.t]), mock.patch.object(L, "hf_cache", lambda: os.path.join(self.t, "nohub")):
            got = [m["name"] for m in L.scan_models({})]
        self.assertEqual(got, [self.IQ3, self.IQ4, "Inkling-2-Mini-UD-Q3_K_XL.gguf", "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"])
        with open(os.path.join(KIT, "configs.json")) as f: cfgs = json.load(f)["configs"]
        self.assertEqual([(c["id"], c["model"]) for c in cfgs[:2]], [("qwen4", self.IQ4), ("qwen4-light", self.IQ3)])
        self.assertTrue(L.blurb({"name": self.IQ4}).startswith("The kit's first choice"))

    def rec(self, w, ctx):
        return {"max_ctx": ctx, "speed": {"256": {"writing": w + 10}, "48000": {"reading": 740, "writing": w}}}

    def test_the_pick_is_iq4_xs_unless_a_big_speed_or_context_penalty(self):
        pick = lambda w4, c4, w3, c3: (L.qwen4_choose({self.IQ4: self.rec(w4, c4), self.IQ3: self.rec(w3, c3)}) or {}).get("pick")
        self.assertEqual(pick(32.9, 1048576, 36.6, 1048576), self.IQ4)        # the lab's numbers: 11% faster is not enough
        self.assertEqual(pick(30.0, 1048576, 37.5, 1048576), self.IQ3)        # 25% faster or more
        self.assertEqual(pick(30.0, 1048576, 37.0, 1048576), self.IQ4)        # 23%
        self.assertEqual(pick(32.9, 655360, 36.6, 720896), self.IQ3)          # IQ4_XS holds a smaller context
        self.assertEqual(pick(32.9, 0, 36.6, 262144), self.IQ3)               # IQ4_XS held nothing here
        self.assertEqual(pick(32.9, 262144, 36.6, 0), self.IQ4)
        self.assertIsNone(L.qwen4_choose({self.IQ4: self.rec(33, 262144)}))      # one size: nothing to choose between
        p = L.qwen4_choose({self.IQ4: self.rec(30.0, 655360), self.IQ3: self.rec(31.0, 720896)})
        self.assertIn("larger context", p["why"]); self.assertIn("720,896", p["why"]); self.assertEqual(p["rule"], L.QWEN4_PICK_RULE)
        self.assertIn("25%", L.QWEN4_PICK_RULE)
        with mock.patch.object(L, "QWEN4_PICK_FILE", os.path.join(self.t, "pick.json")):
            self.assertEqual(L.poly_note(self.IQ4), L.POLY[self.IQ4]["advice"])  # nothing measured here: the kit's default
            L.save_qwen4_pick(p)
            self.assertTrue(L.poly_note(self.IQ3).startswith("recommended here"))
            self.assertIn("recommends UD-IQ3_XXS", L.poly_note(self.IQ4))
            self.assertTrue(L.download_advice(L.DOWNLOADS[1], {}).startswith("recommended"))
            self.assertFalse(L.download_advice(L.DOWNLOADS[0], {}).startswith("recommended"))

    def test_choosing_more_context_offers_the_search_and_uses_what_held(self):
        """Kyle 12-07: the full search runs on request, or when "use more context" is chosen; each choice said in plain words."""
        m = self.model(self.IQ4)
        key = f"{self.IQ4}|engine=polystrata,draft=off"
        tuned = {key: {"engine": "polystrata", "max_ctx": 131072, "suggested": 131072, "ladder_top": 131072, "measured": "2026-12-07 22:00"}}
        class TTY:
            def isatty(self): return True
        def run(answers, after_search=None):
            ran, asked, printed = [], [], []
            def yes(q, default=True):
                asked.append(q); return answers.pop(0)
            def run_tunes_now(names, search=False):
                ran.append((names, search))
                if after_search: tuned[key] = after_search
                return 0
            with mock.patch.object(L, "load_tuned", lambda: tuned), mock.patch.object(L, "yes", yes), mock.patch.object(L, "ask", lambda q, default=None: default), \
                 mock.patch.object(L, "scan_models", lambda st: [m]), mock.patch.object(L, "run_tunes_now", run_tunes_now), \
                 mock.patch.object(L, "meminfo", lambda: {"MemAvailable": 14000, "MemTotal": 15770}), mock.patch.object(L.sys, "stdin", TTY()), \
                 mock.patch.object(L, "load_state", lambda: {"ram_budget_mib": 11264}), \
                 mock.patch("builtins.print", lambda *a, **k: printed.append(" ".join(map(str, a)))):
                c = L.choose_poly({"ram_budget_mib": 11264}, m)
            return c, ran, asked, "\n".join(printed)
        found = dict(tuned[key], max_ctx=655360, ladder_top=720896, search={"done": True, "lo": 655360, "hi": 720896})
        c, ran, asked, out = run([False, True, True], after_search=found)          # drafting off; more context; search now
        self.assertEqual(ran, [([self.IQ4], True)])
        self.assertEqual(c["ctx"], 655360)
        self.assertIn("Find the largest context now?", asked); self.assertIn("built for up to 1,048,576 tokens", out)
        self.assertIn("655,360 tokens hold on this laptop", out)
        c, ran, asked, out = run([False, True])                                     # a finished search: offered as held here, no new search
        self.assertEqual((ran, c["ctx"]), ([], 655360)); self.assertIn("up to 655,360 tokens (held here)", out)
        tuned[key] = dict(found, max_ctx=131072, ladder_top=131072, search=None)    # only the quick check here
        c, ran, asked, out = run([False, True, False])                              # no search now: the lab's 327,680
        self.assertEqual((ran, c["ctx"]), ([], 327680))

    def test_the_desktop_and_browser_ram_is_reported_in_plain_words(self):
        """Kyle 12-08: how much RAM the desktop session and the browsers hold on the laptop (for a headless decision): read
        only, Pss where it can be read (a browser's processes share pages), else VmRSS."""
        proc = os.path.join(self.t, "proc")
        def p(pid, comm, argv0, pss=None, rss=None):
            d = os.path.join(proc, str(pid)); os.makedirs(d)
            open(os.path.join(d, "comm"), "w").write(comm + "\n")
            open(os.path.join(d, "cmdline"), "wb").write(argv0.encode() + b"\0--flag\0")
            if pss is not None: open(os.path.join(d, "smaps_rollup"), "w").write(f"Rss: 999999 kB\nPss: {pss * 1024} kB\n")
            open(os.path.join(d, "status"), "w").write(f"Name: {comm}\nVmRSS: {(rss or 0) * 1024} kB\n")
        p(10, "gnome-shell", "/usr/bin/gnome-shell", pss=600)
        p(11, "Xorg", "/usr/lib/xorg/Xorg", rss=150)                                   # another user's: VmRSS
        p(12, "pipewire", "/usr/bin/pipewire", pss=20)
        p(20, "firefox", "/usr/lib/firefox/firefox", pss=500)
        p(21, "Isolated Web Co", "/usr/lib/firefox/firefox", pss=300)                 # a firefox child process
        p(22, "chrome", "/opt/google/chrome/chrome", pss=700)
        p(30, "python3", "/usr/bin/python3", pss=4000)                                 # neither
        os.makedirs(os.path.join(proc, "self"))
        with mock.patch.object(L, "meminfo", lambda: {"MemTotal": 15770, "MemAvailable": 9000}), mock.patch.object(L, "STATE_DIR", self.t):
            r = L.desktop_ram(proc)
            self.assertEqual((r["desktop"], r["browsers"]), (770, 1500))
            self.assertEqual(r["top"][0], (800, "firefox"))
            lines = L.desktop_ram_lines(r)
        self.assertIn("desktop (the screen, sound and the background helpers) uses about 0.8 GB", lines[0])
        self.assertIn("web browsers about 1.5 GB; 8.8 GB of the 15.4 GB is free", lines[0])
        self.assertEqual(json.load(open(os.path.join(self.t, "desktop-ram.json")))["browsers"], 1500)


class TestQwen4At262kAndKeepFree(unittest.TestCase):
    """Kyle 12-08: Qwen 4 at 262,144 tokens by default ("262k by default"), else the largest context that fits here; the
    larger ones (327,680 in the lab, or what llm-tune's search finds here) stay a choice. And "a fixed 'keep 8gb free'":
    an optional mode, off by default, that keeps 8 GB of RAM free for other programs while a model on PolyStrata runs
    (PolyStrata's RAM guard floor, --conversation-cache-min-free-mib, plus the experts' RAM sized from what is free at the
    start); the default stays PolyStrata sizing itself."""
    IQ4, IQ3 = "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
    INK = "Inkling-2-Mini-UD-Q3_K_XL.gguf"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.t = self.tmp.name
        self.p = [mock.patch.object(L, "STATE_DIR", self.t), mock.patch.object(L, "STATE_FILE", os.path.join(self.t, "state.json")),
                  mock.patch.object(L, "QWEN4_PICK_FILE", os.path.join(self.t, "pick.json"))]
        for x in self.p: x.start()

    def tearDown(self):
        for x in self.p: x.stop()
        self.tmp.cleanup()

    def model(self, name, native=1048576):
        p = write_gguf(os.path.join(self.t, name), {"token_embd.weight": MIB}, {"general.architecture": "x", "x.context_length": native})
        return {"path": p, "name": name, "size": 1, "dir": self.t, "repo": "x"}

    def choose(self, st, m, tuned=None, answers=None, avail=14000):
        asked, printed = [], []
        def yes(q, default=True):
            asked.append((q, default)); return answers.pop(0) if answers else default
        with mock.patch.object(L, "load_tuned", lambda: tuned or {}), mock.patch.object(L, "yes", yes), \
             mock.patch.object(L, "ask", lambda q, default=None: default), mock.patch.object(L, "scan_models", lambda st: [m]), \
             mock.patch.object(L, "meminfo", lambda: {"MemAvailable": avail, "MemTotal": 15770}), \
             mock.patch("builtins.print", lambda *a, **k: printed.append(" ".join(map(str, a)))):
            c = L.choose_poly(st, m)
        return c, asked, "\n".join(printed)

    # ---- 262,144 by default
    def test_qwen4_defaults_to_262144_and_the_others_keep_theirs(self):
        for n in (self.IQ4, self.IQ3):
            self.assertEqual((L.POLY[n]["ctx"], L.POLY[n]["ctx_max"], L.POLY[n]["ctx_src"]), (262144, 327680, "measured"), n)
            self.assertEqual(L.poly_default_ctx(self.model(n), {"mtp": L.POLY[n]["draft_default"]}), 262144, n)
            self.assertEqual(L.poly_suggest_top(n), 262144)
        self.assertEqual(L.POLY[self.INK]["ctx"], 131072)                       # Inkling etc. keep 131,072 (Kyle 11-28)
        self.assertEqual((L.poly_suggest_top(self.INK), L.poly_suggest_top("Ornith-1.5-35B-A3B-APEX-MTP-I-Compact.gguf")), (131072, 131072))
        with open(os.path.join(KIT, "configs.json")) as f: cfgs = {c["id"]: c for c in json.load(f)["configs"]}
        self.assertEqual((cfgs["qwen4"]["ctx"], cfgs["qwen4-light"]["ctx"], cfgs["strong"]["ctx"]), (262144, 262144, 131072))
        profiles = importlib.util.spec_from_file_location("make_profiles", os.path.join(KIT, "make-profiles.py"))
        P = importlib.util.module_from_spec(profiles); profiles.loader.exec_module(P)
        with mock.patch.object(L, "meminfo", lambda: {"MemAvailable": 14000, "MemTotal": 15770}):
            got = P.kit_engine_profiles(self.model(self.IQ4), {})                # LM-Dash's profiles: 262,144 the default one
        self.assertEqual(sorted((v["ctx"], v["kitDefault"]) for v in got.values()), [(262144, True), (327680, False)])

    def test_what_held_here_decides_below_262144(self):
        here = L.poly_here_ctx
        self.assertIsNone(here(None, 262144)); self.assertIsNone(here({"max_ctx": 0}, 262144))
        # a record made when the default was 131,072 (it held at its top): 262,144 was never tried here
        self.assertEqual(here({"max_ctx": 131072, "suggested": 131072, "ladder_top": 131072}, 262144), 262144)
        self.assertEqual(here({"max_ctx": 327680, "suggested": 131072, "ladder_top": 393216}, 262144), 262144)   # a search found more
        self.assertEqual(here({"max_ctx": 229376, "ladder_top": 262144}, 262144), 229376)    # tried, did not hold: the largest that did

    def test_the_launcher_proposes_262144_and_offers_327680_no_by_default(self):
        m = self.model(self.IQ4)
        st = {}
        c, asked, out = self.choose(st, m)
        self.assertEqual(c["ctx"], 262144)
        self.assertIn(("Use up to 327,680 tokens?", False), asked)
        self.assertIs(st["models"][self.IQ4].get("more_ctx"), False)           # no: 262,144 is not "more" (it was > 131,072)
        c, asked, out = self.choose(st, m)
        self.assertEqual(c["ctx"], 262144); self.assertIn(("Use up to 327,680 tokens?", False), asked)   # and stays so
        c, asked, out = self.choose(st, m, answers=[False, True])               # drafting off; yes to more
        self.assertEqual(c["ctx"], 327680); self.assertIs(st["models"][self.IQ4]["more_ctx"], True)
        key = f"{self.IQ4}|engine=polystrata,draft=off"
        old = {key: {"engine": "polystrata", "max_ctx": 131072, "suggested": 131072, "ladder_top": 131072, "measured": "2026-12-07 22:00"}}
        c, asked, out = self.choose({}, m, tuned=old)                            # measured when the default was 131,072
        self.assertEqual(c["ctx"], 262144); self.assertNotIn("did not hold", out)
        low = {key: {"engine": "polystrata", "max_ctx": 229376, "suggested": 229376, "ladder_top": 262144, "measured": "2026-12-08 12:00"}}
        c, asked, out = self.choose({}, m, tuned=low)                            # 262,144 did not fit here: the largest that did
        self.assertEqual(c["ctx"], 229376); self.assertIn("262,144 did not hold on this laptop", out)
        self.assertFalse(any(q.startswith("Use up to") for q, _ in asked))      # nothing larger to offer

    def test_llm_tune_finds_the_largest_below_262144_when_it_does_not_hold(self):
        t = TestTunePolyStrata("test_the_quick_check_is_the_default_then_one_step_down"); t.setUp()
        try:
            held, tried, note = t.run_fit(name=self.IQ4)
            self.assertEqual((held, [x["ctx"] for x in tried]), (262144, [262144]))
            held, tried, note = t.run_fit(name=self.IQ4, fails=lambda ctx: ctx > 230000)
            self.assertEqual((held, [x["ctx"] for x in tried]), (229376, [262144, 65536, 163840, 196608, 229376]))
            held, tried, note = t.run_fit(name=self.IQ4, fails=lambda ctx: ctx > 65536)
            self.assertEqual((held, [x["ctx"] for x in tried]), (65536, [262144, 65536, 163840, 98304]))
            held, tried, note = t.run_fit(name=self.IQ4, fails=lambda ctx: True)
            self.assertEqual((held, [x["ctx"] for x in tried]), (None, [262144, 65536])); self.assertIn("no context held", note)
            held, tried, note = t.run_fit(fails=(131072,))                      # Inkling (131,072): one step down, as before
            self.assertEqual((held, [x["ctx"] for x in tried]), (65536, [131072, 65536]))
        finally:
            t.tearDown()

    def test_the_qwen4_comparison_does_not_try_262144_again_where_it_did_not_hold(self):
        t = TestTunePolyStrata("test_the_quick_check_is_the_default_then_one_step_down"); t.setUp()
        try:
            import contextlib
            m4 = t.model(self.IQ4, native=1048576)
            with tempfile.TemporaryDirectory() as d, mock.patch.object(T, "TUNED", os.path.join(d, "tuned.json")), \
                 mock.patch.object(L, "LOG_DIR", d), mock.patch.object(L, "QWEN4_PICK_FILE", os.path.join(d, "pick.json")), contextlib.ExitStack() as es:
                for x in t.fake(fails=lambda ctx: ctx > 230000): es.enter_context(x)
                with mock.patch("builtins.print"): T.qwen4_bench({}, [m4])
                r4 = json.load(open(os.path.join(d, "tuned.json")))[f"{self.IQ4}|engine=polystrata,draft=off"]
            self.assertEqual([x["ctx"] for x in r4["tried"]], [262144, 65536, 163840, 196608, 229376])   # no 327,680 / 262,144 again
            self.assertEqual((r4["max_ctx"], r4["suggested"], r4["search"]["done"]), (229376, 229376, True))
        finally:
            t.tearDown()

    def test_the_configs_check_steps_down_to_what_held_here(self):
        self.assertEqual(T.cfg_ladder(262144, 1048576), [262144, 131072])
        self.assertEqual(T.cfg_ladder(262144, 1048576, 229376), [262144, 229376])
        self.assertEqual(T.cfg_ladder(262144, 1048576, 327680), [262144, 131072])
        self.assertEqual(T.cfg_ladder(131072), [131072, 65536])

    # ---- keep 8 GB free
    def test_keep_free_is_off_by_default_and_matches_polystratas_guard(self):
        self.assertFalse(L.keep_free_on({})); self.assertIsNone(L.keep_free_mib({}))
        self.assertEqual(L.keep_free_mib({"keep_free": True}), 8192)
        f = L.KEEP_FREE_FLOOR_MIB                                                # PolyStrata's soft floor: N + min(512, N / 4)
        self.assertEqual(f + min(512, f // 4), L.KEEP_FREE_MIB)
        with mock.patch.object(L, "load_tuned", lambda: {}):
            mib, how = L.poly_auto_arena(self.IQ4, False, 262144, {}, avail=11264, keep=8192)
            self.assertEqual(mib, 11264 - 8192 - 1024); self.assertIn("keeping 8.0 GB free", how)
            self.assertEqual(L.poly_auto_arena(self.IQ4, False, 262144, {}, avail=9000, keep=8192)[0], 1024)   # PolyStrata's least
            self.assertIsNone(L.poly_auto_arena(self.IQ4, False, 262144, {}, avail=40000, keep=8192)[0])       # every expert fits beside it
            self.assertIsNone(L.poly_auto_arena(self.IQ4, False, 262144, {}, avail=11264)[0])                  # off: it sizes itself
            self.assertEqual(L.poly_auto_arena(self.IQ4, False, 262144, {"ram_budget_mib": 6144}, avail=20000, keep=8192)[0], 1024)   # a limit still caps it

    def test_keep_free_puts_the_guards_floor_in_the_run_config(self):
        m = self.model(self.IQ4)
        with mock.patch.object(L, "POLY_HOME", os.path.join(self.t, "ps")), mock.patch.object(L, "meminfo", lambda: {"MemAvailable": 11264, "MemTotal": 15770}):
            c = dict(L.poly_default_config({}, m), ctx=262144)
            a = L.poly_config(m, c, 8090, "/p/pack", "/p/engine.log")["args"]
            self.assertNotIn("--conversation-cache-min-free-mib", a); self.assertNotIn("--ram-experts-mib", a)
            a = L.poly_config(m, dict(c, experts_mib=2048, min_free_mib=L.KEEP_FREE_FLOOR_MIB), 8090, "/p/pack", "/p/engine.log")["args"]
            self.assertEqual((a[a.index("--conversation-cache-min-free-mib") + 1], a[a.index("--ram-experts-mib") + 1]), ("7680", "2048"))

    def test_the_launcher_uses_it_and_tuning_measures_the_default(self):
        m = self.model(self.IQ4)
        with mock.patch.object(L, "POLY_HOME", os.path.join(self.t, "ps")):
            c, asked, out = self.choose({"keep_free": True}, m, avail=11264)
            self.assertEqual((c["min_free_mib"], c["experts_mib"], c["ctx"]), (7680, 2048, 262144))
            self.assertIn("8.0 GB kept free for other programs", out); self.assertIn("--keep-free off", out)
            c, asked, out = self.choose({}, m, avail=11264)
            self.assertEqual((c["min_free_mib"], c["experts_mib"]), (None, None)); self.assertIn("--keep-free on", out)
            with mock.patch.object(L, "meminfo", lambda: {"MemAvailable": 11264, "MemTotal": 15770}), mock.patch.object(L, "load_tuned", lambda: {}):
                d = L.poly_default_config({"keep_free": True}, m)                  # llm-tune's and the profiles' config
            self.assertEqual((d.get("min_free_mib"), d["experts_mib"]), (None, None))

    def test_the_flag_turns_it_on_and_off(self):
        def run(*argv):
            with mock.patch.object(L.sys, "argv", ["llm-launch.py", *argv]), mock.patch("builtins.print"):
                return L.main()
        self.assertEqual(run("--keep-free", "on"), 0); self.assertIs(L.load_state()["keep_free"], True)
        self.assertEqual(run("--keep-free", "off"), 0); self.assertIs(L.load_state()["keep_free"], False)
        self.assertEqual(run("--keep-free", "maybe"), 1)
        self.assertIn("--keep-free on", L.__doc__)

    def test_lmdash_serve_starts_with_it(self):
        import importlib.machinery, io, contextlib
        loader = importlib.machinery.SourceFileLoader("lmdash_serve_kf", os.path.join(KIT, "lmdash-serve"))
        spec = importlib.util.spec_from_loader("lmdash_serve_kf", loader); S = importlib.util.module_from_spec(spec); loader.exec_module(S)
        p = self.model(self.IQ4)["path"]
        for st, floor in (({"keep_free": True}, "7680"), ({}, None)):
            out = io.StringIO()
            with contextlib.redirect_stdout(out), mock.patch.object(S.L, "load_state", lambda st=st: dict(st)), \
                 mock.patch.object(S.L, "meminfo", lambda: {"MemAvailable": 11264, "MemTotal": 15770}), mock.patch.object(S.L, "load_tuned", lambda: {}):
                self.assertEqual(S.main(["--model", p, "--ctx", "262144", "--port", "8190", "--check"]), 0)
            text = out.getvalue(); a = json.loads(text[text.index("{"):])["args"]
            if floor:
                self.assertEqual((a[a.index("--conversation-cache-min-free-mib") + 1], a[a.index("--ram-experts-mib") + 1]), (floor, "2048"))
                self.assertIn("8.0 GB of RAM kept free (2.0 GB for its experts)", text)
            else:
                self.assertNotIn("--conversation-cache-min-free-mib", a); self.assertNotIn("kept free", text)


class TestHfSignInAndImages(unittest.TestCase):
    """Kyle 12-08: the dashboard signs in to Hugging Face the way llm-launch --hf-login does (the token on stdin, checked with
    huggingface.co, kept mode 600 where hf keeps its own; never printed), and images are off by default on this laptop."""
    TOKEN = "hf_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.t = self.tmp.name
        self.p = [mock.patch.object(L, "STATE_DIR", self.t), mock.patch.object(L, "STATE_FILE", os.path.join(self.t, "state.json")),
                  mock.patch.object(L, "HF_ACCOUNT", os.path.join(self.t, "hf-account.json")),
                  mock.patch.dict(os.environ, {"HF_TOKEN_PATH": os.path.join(self.t, "hf", "token"), "HF_TOKEN": "", "HUGGING_FACE_HUB_TOKEN": ""})]
        for x in self.p: x.start()

    def tearDown(self):
        for x in reversed(self.p): x.stop()
        self.tmp.cleanup()

    def main(self, *argv, stdin=""):
        import io, contextlib
        out = io.StringIO()
        with mock.patch.object(L.sys, "argv", ["llm-launch.py", *argv]), mock.patch.object(L.sys, "stdin", io.StringIO(stdin)), contextlib.redirect_stdout(out):
            code = L.main()
        return code, out.getvalue()

    def test_status_login_logout_as_json_never_the_token(self):
        whoami = mock.patch.object(L, "hf_whoami", lambda tok: ("someone", None) if tok == self.TOKEN else (None, "Hugging Face did not accept this token"))
        with whoami:
            self.assertEqual(json.loads(self.main("--hf-status")[1]), {"signed_in": False, "user": None, "source": None, "error": None})
            code, out = self.main("--hf-login", "--token-stdin", "--json", stdin=self.TOKEN + "\n")
            self.assertEqual((code, json.loads(out)), (0, {"ok": True, "user": "someone"}))
            path = os.environ["HF_TOKEN_PATH"]
            self.assertEqual(open(path).read().strip(), self.TOKEN); self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)
            code, out = self.main("--hf-status")
            self.assertEqual(json.loads(out), {"signed_in": True, "user": "someone", "source": "file", "error": None})
            self.assertNotIn(self.TOKEN, out + open(L.HF_ACCOUNT).read())
            code, out = self.main("--hf-login", "--token-stdin", "--json", stdin="hf_" + "Z" * 34 + "\n")
            self.assertEqual(code, 1); self.assertNotIn("hf_ZZ", out); self.assertIn("did not accept", out)
            self.assertEqual(open(path).read().strip(), self.TOKEN)                       # a refused token changes nothing
            self.assertIn("not a Hugging Face token", self.main("--hf-login", "--token-stdin", "--json", stdin="abc\n")[1])
            code, out = self.main("--hf-logout", "--json")
            self.assertEqual(json.loads(out), {"ok": True, "signed_in": False}); self.assertFalse(os.path.exists(path))

    def test_images_are_off_by_default_with_a_switch(self):
        self.assertFalse(L.images_on({}))
        self.assertEqual(self.main("--images", "on")[0], 0); self.assertIs(L.load_state()["images"], True)
        self.assertEqual(self.main("--images", "off")[0], 0); self.assertIs(L.load_state()["images"], False)
        self.assertEqual(self.main("--images", "maybe")[0], 1)
        spec = importlib.util.spec_from_file_location("make_profiles_img", os.path.join(KIT, "make-profiles.py"))
        P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
        cfg, changed = P.kit_launcher({"port": 3000})
        self.assertEqual((cfg["imagesDefault"], changed), (False, True))                  # the dashboard's Images switch starts off here
        self.assertEqual(P.kit_launcher({"imagesDefault": True, "launcher": {"kit": "/k"}}), ({"imagesDefault": True, "launcher": {"kit": "/k"}}, False))


class TestUpgradeFromAnOlderPolyStrata(unittest.TestCase):
    """Kyle 12-08 (the laptop "wouldn't launch inkling, said no polystrata"): the 12-07 kit pinned PolyStrata poly.12, so an
    install from before (poly.9 / poly.11 stamp) read as not installed, and a kit update -- the dashboard's too -- never
    updated it. Now: an older stamp is "old", said as an update (one command, or the dashboard's button), and the update
    after a kit update runs install-polystrata.sh --yes (asked first in a terminal; without asking from the dashboard)."""
    OLD = "polystrata b9eced7b0000000000000000000000000000000 engine 6a6e023b1970c1e2 requirements 0123456789abcdef"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.h = self.tmp.name
        self.ps = os.path.join(self.h, "polystrata")
        for f in ("venv/bin/python", "engine/strata-poly", "PolyStrata/terminal/serve/server.py"):
            os.makedirs(os.path.dirname(os.path.join(self.ps, f)), exist_ok=True); open(os.path.join(self.ps, f), "w").close()
        self.stamp(self.OLD)
        self.p = [mock.patch.object(L, "POLY_HOME", self.ps), mock.patch.object(L, "HOME", self.h), mock.patch.object(L, "STATE_DIR", self.h),
                  mock.patch.object(L, "STATE_FILE", os.path.join(self.h, "state.json"))]
        for x in self.p: x.start()

    def tearDown(self):
        for x in reversed(self.p): x.stop()
        L.NONINTERACTIVE[0] = False
        self.tmp.cleanup()

    def stamp(self, s):
        with open(os.path.join(self.ps, "INSTALLED"), "w") as f: f.write(s + "\n")

    def installer(self, calls):
        def call(a, **k):
            calls.append(a)
            if a[:2] == ["bash", os.path.join(KIT, "install-polystrata.sh")]: self.stamp(L.POLY_STAMP_PREFIX + " requirements 0123456789abcdef")
            return 0
        return call

    def test_an_older_stamp_is_an_update_not_a_missing_install(self):
        self.assertEqual((L.poly_state(), L.poly_installed()), ("old", False))
        w = L.poly_missing_words(dashboard=False)                                            # the terminal's own output
        self.assertIn("needs an update", w); self.assertIn("install-polystrata.sh", w); self.assertNotIn("not installed", w)
        d = L.poly_missing_words(dashboard=True)                                             # what the dashboard shows (12-08)
        self.assertIn("Update PolyStrata", d); self.assertNotIn("bash", d); self.assertIn("0.1 GB", d)
        os.remove(os.path.join(self.ps, "INSTALLED"))
        self.assertEqual(L.poly_state(), "missing"); self.assertIn("not installed", L.poly_missing_words(dashboard=False))
        self.assertIn("Install PolyStrata", L.poly_missing_words(dashboard=True))

    def test_a_kit_update_updates_it_and_the_dashboards_update_does_not_ask(self):
        for interactive, answer in ((False, None), (True, True), (True, False)):
            self.stamp(self.OLD); calls, asked = [], []
            L.NONINTERACTIVE[0] = not interactive
            with mock.patch.dict(os.environ, {"LLM_LAUNCH_UPDATED_FROM": json.dumps(["abc1234", L.load_kit().get("setup")])}), \
                 mock.patch.object(L, "fetch_plugins", lambda kit: []), mock.patch.object(L, "check_setup", lambda kit=None: True), \
                 mock.patch.object(L, "update_dashboard", lambda: False), mock.patch.object(L, "whatsnew_once", lambda: False), \
                 mock.patch.object(L, "yes", lambda q, default=True: asked.append((q, default)) or answer), \
                 mock.patch.object(L.subprocess, "call", self.installer(calls)), mock.patch("builtins.print"):
                self.assertTrue(L.post_update())
            ran = ["bash", os.path.join(KIT, "install-polystrata.sh"), "--yes"] in calls
            self.assertEqual(ran, answer is not False, (interactive, answer))
            self.assertEqual(asked, [("Update it now?", True)] if interactive else [], (interactive, answer))
            self.assertEqual(L.poly_state(), "old" if answer is False else "ok")

    def test_the_cards_status_and_starts_say_update(self):
        self.assertEqual(L.kit_status()["polystrata"], "old") if hasattr(L, "kit_status") else None
        src = open(os.path.join(KIT, "lmdash-serve")).read()
        self.assertIn("fail(L.poly_missing_words(dashboard=True))", src)
        sh = open(os.path.join(KIT, "install-polystrata.sh")).read()
        self.assertIn('YES=0; [ "${1:-}" = "--yes" ] && YES=1', sh); self.assertIn('[ "$YES" = 1 ] || read -r -p', sh)
        self.assertIn("PolyStrata needs an update", sh)


class TestParallelDownload(unittest.TestCase):
    """Kyle 12-08 (signed in, "but didn't notice faster downloads"): without the hf tool a file came as one stream. A big
    file now comes as several ranged requests at once, resumable part by part, the sha256 check unchanged; a server that
    ignores Range gets one stream as before."""
    def serve(self, data, ranges=True, fail_once=()):
        import http.server, threading
        failed = set()
        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_GET(self):
                if self.path == "/redirect":
                    self.send_response(302); self.send_header("Location", "/file"); self.end_headers(); return
                rng = self.headers.get("Range")
                if rng and ranges:
                    a, b = rng.split("=")[1].split("-"); a = int(a); b = int(b) if b else len(data) - 1
                    if a in fail_once and a not in failed and b > 0:
                        failed.add(a); self.send_response(500); self.end_headers(); return
                    self.send_response(206); self.send_header("Content-Length", str(b - a + 1)); self.end_headers(); self.wfile.write(data[a:b + 1])
                else:
                    self.send_response(200); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.shutdown)
        return f"http://127.0.0.1:{srv.server_port}"

    def test_parts_at_once_resumable_and_one_stream_without_ranges(self):
        import hashlib, random
        data = bytes(random.Random(7).getrandbits(8) for _ in range(3 * 2**20 + 123))
        base = self.serve(data, fail_once={0})
        with tempfile.TemporaryDirectory() as t, mock.patch("builtins.print"):
            tmp = os.path.join(t, "f.part")
            self.assertTrue(L.fetch_parallel(base + "/redirect", tmp, len(data), streams=4))
            self.assertEqual(hashlib.sha256(open(tmp, "rb").read()).hexdigest(), hashlib.sha256(data).hexdigest())
            self.assertFalse(os.path.exists(tmp + ".json"))                                  # done: no progress file left
            # a stopped one: parts 0 and 2 done, 1 and 3 not yet (their bytes zero): it goes on from the progress file
            step = -(-len(data) // 4)
            with open(tmp, "wb") as fh: fh.write(data[:step] + bytes(step) + data[2 * step:3 * step] + bytes(len(data) - 3 * step))
            json.dump({"size": len(data), "done": [step, 0, step, 0]}, open(tmp + ".json", "w"))
            self.assertTrue(L.fetch_parallel(base + "/file", tmp, len(data), streams=4))
            self.assertEqual(open(tmp, "rb").read(), data)
            plain = self.serve(data, ranges=False)
            self.assertIsNone(L.fetch_parallel(plain + "/file", os.path.join(t, "g.part"), len(data), streams=4))
        import inspect
        src = inspect.getsource(L.fetch_file)
        self.assertLess(src.index("elif hf:"), src.index("fetch_parallel(url"))             # the hf tool, where installed, first
        self.assertIn("sha256_file(tmp", src)


class TestEveryPinnedPartStaysCurrent(unittest.TestCase):
    """Kyle 12-08: "I hope the polystrata version download update isn't only for polystrata". Each part the kit pins --
    the llama.cpp build, opencode, PolyStrata, the optional EXL3 engine, the one-time setup -- reads ok / old / missing, and
    anything old is brought up to date by setup.sh --no-launch --yes after a kit update (and at a start)."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.h = self.tmp.name
        os.makedirs(os.path.join(self.h, "llama-prism"))
        self.srv = os.path.join(self.h, "llama-prism", "llama-server")
        self.llama("11815")
        self.ps = os.path.join(self.h, "polystrata"); self.ex = os.path.join(self.h, "exl3")
        for f in ("venv/bin/python", "engine/strata-poly", "PolyStrata/terminal/serve/server.py"):
            os.makedirs(os.path.dirname(os.path.join(self.ps, f)), exist_ok=True); open(os.path.join(self.ps, f), "w").close()
        open(os.path.join(self.ps, "INSTALLED"), "w").write("polystrata old engine 6a6e023b1970c1e2 requirements 0\n")
        os.makedirs(self.ex); open(os.path.join(self.ex, "INSTALLED"), "w").write("tabby old exllamav3 1.6.0 requirements 0\n")
        open(os.path.join(self.h, "setup_version"), "w").write("1\n")
        self.p = [mock.patch.object(L, "HOME", self.h), mock.patch.object(L, "POLY_HOME", self.ps), mock.patch.object(L, "EXL3_HOME", self.ex),
                  mock.patch.object(L, "SETUP_VERSION_FILE", os.path.join(self.h, "setup_version")),
                  mock.patch.object(L, "opencode_version", lambda: "1.0.0")]
        for x in self.p: x.start()

    def tearDown(self):
        for x in reversed(self.p): x.stop()
        self.tmp.cleanup()

    def llama(self, build):
        with open(self.srv, "w") as f: f.write(f"#!/bin/sh\necho 'version: 1 (build {build})' >&2\n")
        os.chmod(self.srv, 0o755)

    def test_an_older_home_reads_old_part_by_part_and_a_current_one_ok(self):
        kit = dict(L.load_kit(), setup_version=1)
        st = L.component_states(kit)
        self.assertEqual({k: st[k] for k in ("llama.cpp", "opencode", "polystrata", "exl3", "setup")},
                         {"llama.cpp": "old", "opencode": "old", "polystrata": "old", "exl3": "old", "setup": "ok"})
        self.llama(L.prism_pin())
        open(os.path.join(self.ps, "INSTALLED"), "w").write(L.installer_stamp("install-polystrata.sh") + "\n")
        open(os.path.join(self.ex, "INSTALLED"), "w").write(L.installer_stamp("install-exl3.sh") + "\n")
        with mock.patch.object(L, "opencode_version", lambda: kit["opencode"]):
            st = L.component_states(kit)
            self.assertEqual({st[k] for k in ("setup", "opencode", "llama.cpp", "polystrata", "exl3")}, {"ok"})
        os.remove(os.path.join(self.ex, "INSTALLED")); os.remove(self.srv)
        st = L.component_states(kit)
        self.assertEqual((st["exl3"], st["llama.cpp"]), ("missing", "missing"))

    def test_old_parts_are_updated_by_the_questionless_setup_and_optional_missing_ones_are_left(self):
        calls = []
        for states, run in (({"setup": "ok", "opencode": "ok", "llama.cpp": "ok", "polystrata": "ok", "exl3": "missing"}, False),
                            ({"setup": "ok", "opencode": "ok", "llama.cpp": "old", "polystrata": "ok", "exl3": "missing"}, True),
                            ({"setup": "ok", "opencode": "ok", "llama.cpp": "ok", "polystrata": "ok", "exl3": "old"}, True)):
            calls.clear()
            with mock.patch.object(L, "NONINTERACTIVE", [True]), mock.patch.object(L.subprocess, "call", lambda a, **k: calls.append(a) or 0), mock.patch("builtins.print"):
                L.check_setup(L.load_kit(), states)
            self.assertEqual(bool(calls), run, states)
        sh = open(os.path.join(KIT, "setup.sh")).read()
        for s in ('--yes) YES=1', 'ask() { local a; [ "$YES" = 1 ] && return 0;', '[ "$YES" = 1 ] && { echo "   (graphics mode',
                  '$([ "$YES" = 1 ] && echo --yes || echo --from-setup)', 'a=""; [ "$YES" = 1 ] || read -r -p "   Install the EXL3 engine?'):
            self.assertIn(s, sh)
        src = open(os.path.join(KIT, "llm-launch.py")).read()
        self.assertLess(src.index("        check_setup()                                # brought up to date at a start too"), src.index("    dash = dashboard_dir()\n    if not dash"))


class TestOrnithIsObsolete(unittest.TestCase):
    """Kyle 12-08: "Ornith is obsolete": not in the download menu or the setups; a file here is listed as obsolete, not
    started, and the launcher offers to delete it (no by default, remembered); --delete-obsolete deletes on a yes."""
    def test_offered_for_deletion_never_deleted_unasked(self):
        with tempfile.TemporaryDirectory() as t:
            f = os.path.join(t, "Ornith-1.5-35B-A3B-APEX-MTP-I-Mini.gguf"); open(f, "wb").write(b"x" * 10)
            m = {"name": os.path.basename(f), "path": f, "dir": t}
            st, saved = {}, []
            with mock.patch.object(L, "scan_models", lambda st: [m]), mock.patch.object(L, "save_state", lambda s: saved.append(dict(s))), \
                 mock.patch("builtins.print"):
                with mock.patch.object(L, "yes", lambda q, default=True: default):
                    self.assertEqual(L.offer_delete_obsolete(st), 0); self.assertTrue(os.path.exists(f))       # no by default
                    self.assertEqual(st["obsolete_declined"], [m["name"]])
                with mock.patch.object(L, "yes", side_effect=AssertionError("asked again")):
                    self.assertEqual(L.offer_delete_obsolete(st), 0)                                           # remembered
                with mock.patch.object(L, "yes", lambda q, default=True: True):
                    self.assertEqual(L.offer_delete_obsolete(st, ask_first=False), 1); self.assertFalse(os.path.exists(f))
        self.assertTrue(L.is_obsolete("Ornith-1.5-9B-Q4_K_M.gguf")); self.assertFalse(L.is_obsolete("Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"))
        self.assertFalse(any("Ornith" in json.dumps(c) for c in json.load(open(os.path.join(KIT, "configs.json")))["configs"]))


class TestPartsAskedInTheDashboard(unittest.TestCase):
    """Kyle 12-08: "the dash apparently told [the user] to run the bash command ... it should just ask if [the user] wants the download and
    then do it ... mostly important going forward for other new engine updates". --kit-status lists every part to update
    (label, size); llm-launch --update-part ID runs its own command; no text the dashboard shows names a command."""
    def test_the_parts_listed_and_updated_by_id(self):
        states = {"setup": "ok", "opencode": "ok", "llama.cpp": "old", "polystrata": "old", "exl3": "missing"}
        with mock.patch.object(L, "scan_models", lambda st: []):
            got = L.kit_parts(states, {})
        self.assertEqual([(p["id"], p["state"], p["size"]) for p in got], [("polystrata", "old", "about 0.1 GB"), ("llama.cpp", "old", "about 0.2 GB")])
        self.assertTrue(all(p["label"] and p["what"] for p in got))
        with mock.patch.object(L, "scan_models", lambda st: [{"name": "x", "engine": "exl3"}]):
            self.assertIn("exl3", [p["id"] for p in L.kit_parts(dict(states, exl3="missing"), {})])        # an EXL3 model here needs it
        calls = []
        seq = iter(["old", "ok"])
        with mock.patch.object(L.subprocess, "call", lambda a, **k: calls.append(a) or 0), \
             mock.patch.object(L, "component_states", lambda kit=None: {"polystrata": next(seq)}), mock.patch("builtins.print"):
            self.assertEqual(L.update_part("polystrata"), 1)                                  # still old after: not done
            self.assertEqual(L.update_part("polystrata"), 0)
            self.assertEqual(L.update_part("nonsense"), 2)
        self.assertEqual(calls[0], ["bash", os.path.join(KIT, "install-polystrata.sh"), "--yes"])
        for pid, p in L.PARTS.items():                                                       # every part's command exists here
            self.assertTrue(os.path.isfile(os.path.join(KIT, p["run"][0])), pid)

    def test_no_dashboard_text_names_a_command(self):
        for f in ("llm-configs.py", "lmdash-serve"):
            src = open(os.path.join(KIT, f)).read()
            self.assertNotIn("install-polystrata.sh')}", src, f); self.assertNotIn("install-exl3.sh')}", src, f)
        self.assertIn("poly_missing_words(dashboard=True)", open(os.path.join(KIT, "llm-configs.py")).read())
        self.assertNotIn("why=L.poly_missing_words()", open(os.path.join(KIT, "llm-tune.py")).read())


class TestQwen4OldTableStaysInstalled(unittest.TestCase):
    """12-10 (the 12-08 lesson: an update must not make an installed engine read as missing): a Qwen 4 whose part 2 is the old
    IQ4_NL table is complete in the download menu; only a missing part 2 is missing, and the Q8_0 table is the asked upgrade."""
    def test_old_table_is_not_a_missing_file(self):
        d = next(x for x in L.DOWNLOADS if "Qwen4-35B-A3B-UD-IQ4_XS-00001" in x["files"][0][0])
        with tempfile.TemporaryDirectory() as t:
            p = os.path.join(t, d["files"][0][0]); open(p, "wb").truncate(d["files"][0][1])
            two = os.path.join(t, d["files"][1][0])
            with mock.patch.object(L, "have_file", lambda n, s, st=None: p if n == d["files"][0][0] else None), \
                 mock.patch.object(L, "target_dir", lambda dd, st=None: t):
                self.assertEqual([f[0] for f in L.missing_files(d, {})], [d["files"][1][0]])                       # no part 2 at all
                open(two, "wb").truncate(L.QWEN4_TABLE_IQ4NL[0])                                                    # the old IQ4_NL table
                self.assertEqual(L.missing_files(d, {}), [])
                open(two, "wb").truncate(L.QWEN4_TABLE[0])                                                          # the Q8_0 table
                self.assertEqual(L.missing_files(d, {}), [])
                open(two, "wb").truncate(12345)                                                                     # a broken file is still missing
                self.assertEqual([f[0] for f in L.missing_files(d, {})], [d["files"][1][0]])


class TestQwen4Q8Table(unittest.TestCase):
    """Kyle 12-09: "yes download the q8 ngram table and use that ... make that the default everywhere. It gets read off of
    ssd". New downloads get the Q8_0 table as part 2; a Qwen 4 already here with the IQ4_NL table is asked (a part, 21.8 GB),
    upgraded in place by its sha-checked download, and its measurements dropped so tuning measures it again."""
    def test_state_upgrade_and_measurements_dropped(self):
        with tempfile.TemporaryDirectory() as t:
            names = ["Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"]
            ms = []
            for n in names:
                p = os.path.join(t, n); open(p, "wb").close()
                with open(p.replace("-00001-", "-00002-"), "wb") as f: f.truncate(L.QWEN4_TABLE_IQ4NL[0])        # sparse
                ms.append({"name": n, "path": p, "dir": t})
            json.dump({names[0] + "|engine=polystrata,draft=off": {"max_ctx": 1}, "Inkling-2-Mini-UD-Q3_K_XL.gguf|x": {"max_ctx": 2}}, open(os.path.join(t, "tuned.json"), "w"))
            fetched = []
            def fetch_file(d, name, size, sha, dest):
                fetched.append((name, size, sha, (d["remote"] or {}).get(name)))
                with open(os.path.join(dest, name), "wb") as f: f.truncate(size)
                return True
            with mock.patch.object(L, "scan_models", lambda st: ms), mock.patch.object(L, "STATE_DIR", t), \
                 mock.patch.object(L, "QWEN4_PICK_FILE", os.path.join(t, "pick.json")), mock.patch.object(L, "fetch_file", fetch_file), \
                 mock.patch.object(L, "disk_free", lambda p=None: 10**12), mock.patch("builtins.print"):
                self.assertEqual(L.qwen4_table_state({}), "old")
                self.assertIn("qwen4-table", [p["id"] for p in L.kit_parts({"qwen4-table": "old"}, {})])
                self.assertEqual(L.upgrade_qwen4_table({}), 0)
                self.assertEqual(L.qwen4_table_state({}), "ok")
                with mock.patch.object(L, "disk_free", lambda p=None: 10**9):
                    for n in names: open(os.path.join(t, n.replace("-00001-", "-00002-")), "wb").truncate(L.QWEN4_TABLE_IQ4NL[0])
                    self.assertEqual(L.upgrade_qwen4_table({}), 1)                                # not enough disk: nothing fetched
            self.assertEqual([f[1:] for f in fetched], [(L.QWEN4_TABLE[0], L.QWEN4_TABLE[1], L.QWEN4_TABLE_REMOTE)] * 2)
            self.assertEqual(list(json.load(open(os.path.join(t, "tuned.json")))), ["Inkling-2-Mini-UD-Q3_K_XL.gguf|x"])
        self.assertEqual(L.qwen4_table_state.__name__, "qwen4_table_state")
        self.assertNotIn("qwen4-table", [k for k in ("setup", "opencode", "llama.cpp", "polystrata", "exl3")])    # never by setup.sh
