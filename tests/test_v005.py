"""复核外部评测反例。所有变体只在内存或测试副本中产生。"""
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pytorch_bridge.dependencies import local_sources
from pytorch_bridge.diagnose import audit_projection
from tools.claim_text import inspect_quote
from tools.review import decisions, identity
from verify import Rejected


class Review(unittest.TestCase):
    def inspect(self, text):
        row = {"baseline.correct": 2, "promote.correct": 0, "baseline.total": 2, "promote.total": 2}
        return inspect_quote(text, {"fp32": row}, {"device": "cpu"})

    def test_quantities(self):
        for text in ("干预后 2 道题都答错。", "干预前两道题都答对，干预后全部题目都答错了。",
                     "干预后答对两道题中的零道。", "干预前答对两道，干预后答对零道。",
                     "答对数从两变为零，GPU 上未测试。"):
            with self.subTest(text=text):
                facts, errors = self.inspect(text)
                self.assertFalse(errors)
                self.assertTrue(all(f["match"] for f in facts))
                self.assertIn("promote.correct", {f.get("metric") for f in facts})

    def test_bad_quantities(self):
        for text in ("干预后所有题目都答对了。", "干预后没有一道题答错。", "干预后答对 0 道，共测试 200 道题。",
                     "干预前答对 2 道，干预后答对两道。", "干预后两题都答对", "干预后三道题都答错",
                     "干预后答对十二道", "答对数从 2 变为 0，CPU 上未测试。"):
            with self.subTest(text=text):
                self.assertIn(1, [v["code"] for v in self.inspect(text)[1]])
        self.assertIn(2, [v["code"] for v in self.inspect("干预后答对一百二道题")[1]])

    def test_unsupported_approval(self):
        note = dict(packet_sha256=identity({}), reviewer="审查测试",
                    decisions={k: dict(decision="一致", reason="测试中的同一句理由") for k in "ab"})
        for reason in ("ok", "OK!!!", "好好好好好好", "测试中的同一句理由"):
            note["decisions"]["a"]["reason"] = reason
            with self.assertRaises(Rejected):
                decisions({}, note, "ab")

    def test_transitive_local_dependencies(self):
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            base = root / "pytorch_bridge/adapters"
            base.mkdir(parents=True)
            one = base / "custom.py"
            one.write_text("from . import first\n")
            (base / "first.py").write_text("from ..second import op\n")
            (base.parent / "second.py").write_text("import support\n")
            (root / "support.py").write_text("x = 2")
            (base / "other.py").write_text("x = 3")
            self.assertEqual({p.name for p in local_sources(one, root)},
                             {"first.py", "second.py", "support.py", "custom.py"})

    def test_portable_generated_json(self):
        from verify import write_json
        with TemporaryDirectory() as folder:
            file = Path(folder) / "sample.json"
            write_json(file, dict(x="a"))
            self.assertEqual(file.read_bytes(), b'{\n  "x": "a"\n}\n')

    def test_cross_device_projection(self):
        from pytorch_bridge.compare import paired
        site = dict(required=.8, intervention_check="projection-v1")
        arm = dict(logit=1., weight=.8, delta_context=.1, distribution=[.8, .2], projected=[.8])
        a = dict(id="a", length=2, visible=[0, 1], label=1, logit=1., weights=[.5, .5], scores=[0., 0.],
                 keys=[[1], [1]], query_vector=[0], residual=[0], attention=[0], promote=arm, erase=arm,
                 values=[[1.], [0.]], projected=[.5])
        b = dict(a, values=[[0.], [1.]], promote=dict(arm, projected=[.2]))
        d = dict(weight=.5, gap_sufficient=False, diagnosis="相同")
        result = paired(a, b, d, d, site)
        self.assertEqual(result["max_error"], 1.)
        self.assertGreater(result["errors"]["promote.projected"], .5)

    def test_offline_recompute(self):
        site = dict(target=1, required=.75)
        row = dict(length=2, weights=[.5, .5], visible=[0, 1], query_vector=[1.], values=[[0.], [2.]], projected=[1.],
                   promote=dict(distribution=[.25, .75], projected=[1.5], delta_context=.5, weight=.75),
                   erase=dict(distribution=[1., 0.], projected=[0.], delta_context=1., weight=0.))
        audit_projection(row, site, "fp32")
        for key, value in (("projected", [1.]), ("delta_context", 0.), ("weight", 1.),
                           ("distribution", [.5, .75]), ("distribution", [.25, .75, .5]),
                           ("distribution", [.25, .75, 0.])):
            copy = deepcopy(row)
            copy["promote"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit_projection(copy, site, "fp32")


@unittest.skipUnless(find_spec("torch") and find_spec("numpy"), "需要 PyTorch")
class Interventions(unittest.TestCase):
    def exercise(self, old="", new=""):
        import torch
        import pytorch_bridge.intervene as executor
        from pytorch_bridge.probe import observed_arm
        site = dict(heads=2, head=1, query=0, target=1)
        weights = torch.tensor([[.2, .5, .3]])
        values = torch.tensor([[[1., 0.], [0., 1.], [2., 2.]]])
        x = torch.tensor([[[1., 1., .8, 1.1], [1., 1., 1., 1.], [2., 1., 0., 0.]]])
        proj = torch.nn.Identity()
        source = Path(executor.__file__).read_text(encoding="utf8")
        if old:
            self.assertEqual(source.count(old), 1)
            source = source.replace(old, new)
        scope = {"__package__": "pytorch_bridge"}
        exec(compile(source, "<intervention-test>", "exec"), scope)
        with patch("pytorch_bridge.probe.run_arm", scope["run_arm"]):
            return observed_arm(lambda: proj(x).sum((1, 2)), proj, site, x, weights, values, .8)

    def test_windows_version_source(self):
        from types import SimpleNamespace
        from pytorch_bridge.runtime import operating_system
        env = SimpleNamespace(major=10, minor=0, build=26300, service_pack_major=0,
                              platform_version=(10, 0, 26100))
        with patch("sys.platform", "win32"), patch("sys.getwindowsversion", return_value=env, create=True):
            self.assertEqual(operating_system(), "Windows-10.0.26300-SP0 kernel32-10.0.26100")
            env.build += 1
            self.assertIn("26301", operating_system())

    def test_correct_nonzero_head(self):
        self.assertGreater(self.exercise()[0]["delta_context"], 0)

    def test_wrong_interventions(self):
        for old, new in (("others / mass * (1 - requested)", "others / mass"),
                         ("selected.copy_(replacement)", "selected.copy_(replacement * .5)"),
                         ("others[:, key] = 0", "pass"), ("[:, query, head]", "[:, query, 0]"),
                         ("selected.copy_(replacement)", "pass"), ("logit=y", "logit=y + 1")):
            with self.subTest(old=old, new=new), self.assertRaisesRegex(ValueError, "投影输入|模型输出"):
                self.exercise(old, new)

    def test_helper_change_expires_current_only(self):
        from tests.test_v002 import command, project
        from verify import load
        root = project("helper_v005")
        bridge = root / "pytorch_bridge"
        src = bridge / "adapter.py"
        src.write_bytes(src.read_bytes() + b"\nfrom . import local_helper\n")
        helper = bridge / "local_helper.py"
        helper.write_text("from . import local_math\n")
        math = bridge / "local_math.py"
        math.write_text("gain = 1\n")
        command(root, "run", "case.json", "--dtypes", "fp32")
        folder = next((root / "runs/bridge").iterdir())
        plan = load(folder / "plan.json")
        self.assertIn("pytorch_bridge/local_math.py", plan["inputs"]["files"])
        self.assertEqual((folder / "source/pytorch_bridge/local_math.py").read_bytes(), math.read_bytes())
        math.write_text("gain = 42\n")
        command(root, "audit", folder)
        self.assertIn("过期", command(root, "audit", folder, "--current", code=1))

    def test_unregistered_lazy_file(self):
        from tests.test_v002 import command, project
        root = project("lazy_v005")
        bridge = root / "pytorch_bridge"
        (bridge / "extra_math.py").write_text("gain = 1\n")
        src = bridge / "adapter.py"
        src.write_bytes(src.read_bytes() + b'\nimport importlib\nimportlib.import_module("pytorch_bridge.extra_math")\n')
        command(root, "run", "case.json", "--dtypes", "fp32", code=1)
        stderr = next((root / "runs/bridge").glob("*/model.stderr"))
        self.assertIn("未登记的运行时源码", stderr.read_text(encoding="utf8"))



class ModelClaims(unittest.TestCase):
    def test_property_failure_only_for_registered_claim(self):
        from tools.claims import model_binding
        pin = "a" * 64
        a, b = [dict(id=i, kind="experiment", model_contract_sha256=pin) for i in ("unit", "causal")]
        spec = dict(claims=[a, b], experiment=dict(dtypes=["fp32"]))
        linked = dict(contract=pin, changes=[], gaps=[], scope=dict(dtype="fp32"),
                      requires=[dict(claim=c["id"]) for c in (a, b)], blocked_claims=["unit"],
                      counterexamples=[dict(node="property/tril/unit_sum", claim="unit")], level="已发现不一致")
        plan = dict(timing="预定判据")
        self.assertTrue(model_binding(a, spec, linked, plan)[1])
        self.assertFalse(model_binding(b, spec, linked, plan)[1])
        self.assertTrue(model_binding(b, spec, None, plan)[1])
        self.assertTrue(model_binding(b, spec, linked, dict(timing="事后观察"))[1])
        self.assertTrue(model_binding(dict(b, model_contract_sha256="b" * 64), spec, linked, plan)[1])
        for fail in (dict(gaps=["缺数值对照"]), dict(changes=["改了公式"]), dict(scope=dict(dtype="bf16")),
                     dict(counterexamples=[dict(node="gradient/q")]), dict(requires=[dict(claim="other")])):
            self.assertTrue(model_binding(b, spec, dict(linked, **fail), plan)[1])
        del b["model_contract_sha256"]
        self.assertTrue(model_binding(b, spec, linked, plan)[1])

    def test_single_run_cannot_establish_repetition_or_proof(self):
        from tools.research_report import guard
        for text in ("在多次重复实验中答对数都从 2 降到 0。", "该结论已由 Lean 证明。", "注意力份额决定答对数。"):
            with self.subTest(text=text):
                self.assertTrue(guard(dict(kind="experiment"), dict(quote=text, steps=[]))[1])

    def test_theorem_labels(self):
        from tools.model_labels import expected_levels, EXACT
        op = expected_levels(dict(nodes=[], math_spec={}))
        self.assertEqual(op["independent"], EXACT)
        self.assertIn("反例", op["sigmoidMass"])
        self.assertTrue(all(op[k] != EXACT for k in ("sigmoidMass", "sigmoidRange", "futureZero")))
        decoder = expected_levels(dict(decoder={}))
        self.assertEqual([k for k in decoder if decoder[k] == EXACT], ["graph"])

    def test_prediction_disagreement_inside_tolerance(self):
        from tools.model_replay import diagnostics
        from tools.model_replay import decision
        c = dict(node="logits", top1=dict(observed=2, expected=7), observed=.00001, expected=0.,
                 worst_actual=.00001, worst_expected=0., atol=.00005, rtol=.00005, max_abs=.00001,
                 max_ratio=.00001 / .00005)
        c["match"] = decision(c)
        self.assertFalse(c["match"])
        report = diagnostics([dict(case="s", checks=[c, dict(node="later", match=False)])])
        self.assertEqual(report["top1_changes"], [dict(case="s", node="logits", observed=2, expected=7)])
        self.assertEqual(report["first_failure"]["node"], "logits")


@unittest.skipUnless(find_spec("torch") and find_spec("numpy"), "需要 PyTorch")
class ModelReadings(unittest.TestCase):
    def test_foreign_contract_keeps_original_bytes(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from types import SimpleNamespace
        import torch
        from tools import model_audit, model_replay
        from verify import ROOT, sha
        with TemporaryDirectory() as tmp, patch.object(model_audit, "RUNS", Path(tmp)), redirect_stdout(StringIO()):
            path = Path(tmp) / "external.json"
            args = SimpleNamespace(factory=ROOT / "examples/model_gated.py", threads=torch.get_num_threads(),
                                   lock=path, against=None, once=False, inspection=False, attention=None,
                                   requires=None, spec=None, bridge=None, lean=False)
            self.assertEqual(model_audit.run(args), 0)
            data = path.read_bytes().replace(b"\n", b"\r\n")
            path.write_bytes(data)
            args.lock, args.against, args.sha256 = None, path, sha(data)
            self.assertEqual(model_audit.run(args), 0)
            saved, = (Path(tmp) / "research").glob("*/contract.json")
            self.assertEqual(saved.read_bytes(), data)
            self.assertEqual(model_replay.replay(saved.parent, sha((saved.parent / "manifest.json").read_bytes())), 0)
            path.write_bytes(data + b" ")
            with self.assertRaisesRegex(Rejected, "契约与另存的指纹不同"):
                model_audit.run(args)

    def test_training_steps_and_scaling(self):
        from examples.model_adamw import example
        from tools.model_audit import capture, check
        from tools.model_graph import Unsupported
        from tools.model_replay import reconcile
        case = example("cpu", "bf16", steps=4)
        for k in (False, 0, -1, 1.5):
            with self.assertRaisesRegex(Unsupported, "正整数"):
                capture(dict(case, training_steps=k))
        runner, g, gaps = capture(case)
        r = check(case, runner, g, g, gaps)
        self.assertEqual(r["level"], "有限测试暂未发现差异", r["counterexamples"][:2])
        self.assertEqual([c["observed"] for t in r["steps"] for c in t["checks"] if c["node"] == "scale"],
                         [128., 256., 256., 512.])
        reconcile(r, g)
        scale = next(c for c in r["steps"][-1]["checks"] if c["node"] == "scale")
        with patch.dict(scale, dict(observed=256., expected=256.)):
            with self.assertRaisesRegex(Rejected, "AMP"):
                reconcile(r, g)
        r["steps"].pop(2)
        with self.assertRaisesRegex(Rejected, "训练步骤"):
            reconcile(r, g)

    def test_numerical_readings_cannot_be_replaced_with_flags(self):
        from examples.model_gated import build
        from tools.model_audit import capture, check
        from tools.model_graph import Unsupported
        from tools.model_replay import reconcile
        case = build()
        req = dict(claim="x", site="tril", properties=["causal"])
        with self.assertRaisesRegex(Unsupported, "重复"):
            capture(case, requires=[req, req])
        runner, g, gaps = capture(case, requires=[req])
        r = check(case, runner, g, g, gaps)
        reconcile(r, g)
        c = r["tests"][0]["checks"][0]
        with patch.dict(c, dict(observed=True, expected=True)):
            c.pop("max_abs")
            with self.assertRaisesRegex(Rejected, "数值误差"):
                reconcile(r, g)
        with patch.dict(c, dict(claim="x")):
            with self.assertRaisesRegex(Rejected, "单项结论"):
                reconcile(r, g)
        r["diagnostics"]["last_token_pairs"] = 12
        with self.assertRaisesRegex(Rejected, "末位词元"):
            reconcile(r, g)

    def test_controls_recompute_including_resealed_summary(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from tools import controls
        from verify import ROOT, load, sha, write_json
        with TemporaryDirectory() as tmp, patch.object(controls, "RUNS", Path(tmp)), redirect_stdout(StringIO()):
            controls.run(ROOT / "examples/controls.json")
            folder, = (Path(tmp) / "research").iterdir()
            saved = folder / "manifest.json"
            self.assertEqual(controls.replay(folder, sha(saved.read_bytes())), 0)
            raw = load(folder / "raw.json")
            raw[0]["arms"]["baseline"]["history"][0]["step"] = 5
            with self.assertRaisesRegex(Rejected, "顺序"):
                controls.summarize(raw, load(folder / "plan.json")["config"])
            result = load(folder / "result.json")
            result["total"]["baseline"] += 1
            write_json(folder / "result.json", result)
            with self.assertRaisesRegex(Rejected, "清单"):
                controls.replay(folder, sha(saved.read_bytes()))
            write_json(saved, controls.manifest(folder))
            with self.assertRaisesRegex(Rejected, "逐题重算"):
                controls.replay(folder, sha(saved.read_bytes()))
