"""独立对照、错配检测和因果反例。PyTorch 缺席时纯档案/因果测试仍可运行。"""
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

from tools.causal import UNIDENTIFIED, backdoor, challenge, distinguish, paired, standardize
from tools.research_report import FIELDS, challenge_reports, guard, model_report
from verify import ROOT, Rejected, load, sha, write_json


class Causation(unittest.TestCase):
    def setUp(self):
        self.plan = load(ROOT / "examples/challenge.json")

    def test_alternative_fits_all_but_disagrees_under_do(self):
        result = challenge(self.plan)
        c = result["competition"]
        self.assertEqual((c["status"], result["exit"]), (UNIDENTIFIED, 1))
        self.assertEqual(len(c["compatible"]), 127)
        self.assertEqual(len(c["experiments"]), 7)
        left, right = c["witness"]["models"]
        self.assertEqual(left["fitted"], right["fitted"])
        self.assertEqual(left["fitted"], list(self.plan["arms"].values()))
        self.assertNotEqual(left["prediction"], right["prediction"])
        self.assertIn(["interference", "compensation"], c["compatible"])

    def test_additional_observation_rules_out_hypotheses(self):
        t = dict(arm="promote", blocked=["gradient"], observed=self.plan["arms"]["baseline"])
        c = distinguish(self.plan["arms"], [t])
        self.assertEqual(c["compatible"], [["gradient"]])
        self.assertIsNone(c["witness"])
        self.assertEqual(c["status"], UNIDENTIFIED)
        c = distinguish(self.plan["arms"], [t, dict(t, observed=self.plan["arms"]["promote"])])
        self.assertEqual(c["compatible"], [])
        self.assertTrue(c["rejected"])

    def test_equal_outcomes_no_invented_counterexample(self):
        c = distinguish(dict(baseline=[1], promote=[1]), [])
        self.assertIsNone(c["witness"])
        self.assertEqual(c["experiments"][0]["discriminated_pairs"], 0)

    def test_mismatched_budget_parameters_data_seeds(self):
        self.plan["design"]["promote"].update(seeds=[4], budget=500, model="other", distribution="test2", parameters="new")
        r = challenge(self.plan)
        self.assertEqual(set(r["claims"][0]["out_of_scope"]), {"model", "seeds", "distribution", "budget", "parameters"})
        self.assertTrue(any("混杂" in v for v in r["design_issues"]))

    def test_adjustment_and_positivity(self):
        graph = self.plan["graph"]
        self.assertFalse(backdoor(dict(graph, adjust=[]))["sufficient"])
        self.assertFalse(backdoor(dict(graph, adjust=["M"], observed=["M", "T", "Y"]))["sufficient"])
        self.assertEqual(standardize(self.plan["cells"], graph)["standardized_difference"], "1/10")
        self.assertNotIn("standardized_difference", standardize(self.plan["cells"][:1], graph))
        self.plan["cells"][0]["success"] = 4
        with self.assertRaises(Rejected):
            challenge(self.plan)

    def test_collider_is_not_a_control(self):
        graph = dict(treatment="X", outcome="Y", edges=[["A", "X"], ["A", "Z"], ["B", "Z"], ["B", "Y"]],
                     observed=["X", "Y", "Z"], adjust=[])
        self.assertTrue(backdoor(graph)["sufficient"])
        self.assertFalse(backdoor(dict(graph, adjust=["Z"]))["sufficient"])
        graph["edges"].append(["Z", "B"])
        with self.assertRaises(Rejected):
            backdoor(graph)

    def test_uncertainty_paired_not_independent_arms(self):
        self.assertEqual(paired([1, 1], [0, 0])["paired_p"], .5)
        self.assertEqual(paired([1, 0], [1, 0])["paired_p"], 1)
        with self.assertRaises(Rejected):
            paired([1], [0, 1])

    def test_causal_language_and_step_and_structured_gate(self):
        c = dict(kind="experiment")
        for text in ("答对数提高是因为干扰减少", "This is due to training", "V 缩放导致提升", "对所有模型成立"):
            self.assertTrue(guard(c, dict(quote=text, steps=[]))[1])
        self.assertTrue(guard(c, dict(quote="读数相同", steps=[dict(actual=dict(argument="源于梯度大小"))]))[1])
        for kind in ("mechanism", "causal", "conjecture", "association"):
            self.assertTrue(guard(dict(c, inference=kind), dict(quote="答对 3 题", steps=[]))[1])
        self.assertFalse(guard(c, dict(quote="答对数由 2 变为 0", steps=[]))[1])

    def test_individual_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.plan["claims"].append(dict(self.plan["claims"][0], id="second"))
            challenge_reports(root, self.plan, challenge(self.plan))
            for i in range(1, 3):
                self.assertEqual(list(load(root / f"claim-{i:03d}.json")["sections"]), list(FIELDS))
                self.assertIn(UNIDENTIFIED, (root / f"claim-{i:03d}.md").read_text(encoding="utf8"))

    def test_model_replay_requires_right_anchor_and_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(root / "graph.json", {})
            from tools.review import identity
            # 用带读数的记录检查轮次绑定，缺少 tests 的中止记录会更早被拒绝。
            row = dict(case="input", failed=[], checks=[dict(node="eager/FX", observed=0., expected=0.,
                                                              max_abs=0., atol=0., match=True)])
            write_json(root / "result.json", dict(graph_sha256=identity({}), tests=[row],
                                                   bridge=dict(receipt="other", plan_sha256="plan")))
            write_json(root / "manifest.json", {p.name: sha(p.read_bytes()) for p in root.iterdir()})
            digest = sha((root / "manifest.json").read_bytes())
            execution = dict(recomputed=True, issues=[], receipt_sha256="wanted", plan_sha256="plan")
            with self.assertRaisesRegex(Rejected, "另一轮"):
                model_report(root, digest, execution)
            with self.assertRaisesRegex(Rejected, "另一轮"):
                model_report(root, digest, dict(execution, receipt_sha256="other", plan_sha256="changed"))
            write_json(root / "graph.json", {"changed": 1})
            with self.assertRaisesRegex(Rejected, "改动"):
                model_report(root, digest, execution)


if find_spec("torch"):
    import torch
    from torch import nn
    from examples.model_block import build
    from tools.controls import summarize, trial
    from tools.model_audit import affected, capture, check
    from tools.model_graph import Unsupported
    from tools.model_lean import CONDITIONAL, DIFFERENT, EXACT, FINITE, UNKNOWN, generate

    class Head(nn.Module):
        def __init__(self, scale=True, axis=-1):
            super().__init__()
            self.scale, self.axis = scale, axis
            self.w = nn.Parameter(torch.eye(4, dtype=torch.float64))

        def forward(self, x):
            scores = (x @ self.w) @ x.transpose(0, 1)
            if self.scale:
                scores = scores * .5
            return torch.softmax(scores, dim=self.axis) @ x + x

    def make(model):
        return dict(model=model, inputs=(torch.arange(8, dtype=torch.float64).reshape(2, 4) / 10,))

    @torch.fx.wrap
    def cube(x):
        return x ** 3

    def independent_cube(x):
        return x * x * x

    class Extension(nn.Module):
        def forward(self, x):
            return cube(x)

    class Model(unittest.TestCase):
        @classmethod
        def setUpClass(cls):
            cls.threads = torch.get_num_threads()
            torch.set_num_threads(1)

        @classmethod
        def tearDownClass(cls):
            torch.set_num_threads(cls.threads)

        def compare(self, original, current):
            before = capture(original)[1]
            runner, actual, gaps = capture(current)
            return check(current, runner, before, actual, gaps)

        def test_omitted_scale(self):
            r = self.compare(make(Head()), make(Head(False)))
            self.assertEqual(r["level"], DIFFERENT)
            self.assertTrue(any(x["node"] == "eager/contract" for x in r["counterexamples"]))

        def test_wrong_softmax_axis(self):
            r = self.compare(make(Head()), make(Head(axis=0)))
            self.assertEqual(r["numerical"], DIFFERENT)
            self.assertTrue(any(d["field"].endswith(".dim") for d in r["changes"]))

        def test_frozen_parameter_same_values(self):
            frozen = make(Head())
            frozen["model"].w.requires_grad_(False)
            r = self.compare(make(Head()), frozen)
            self.assertEqual((r["level"], r["numerical"]), (DIFFERENT, FINITE))
            self.assertTrue(any(v["field"] == "state.w.role" for v in r["changes"]))

        def test_alias_fixed_position_and_lean_binding(self):
            a = capture(build())[1]
            self.assertEqual(a["state"]["query"]["alias"], a["state"]["key"]["alias"])
            self.assertEqual(a["state"]["position"]["role"], "buffer")
            self.assertEqual(a["state"]["value"]["role"], "fixed")
            spec, proof, goals, mapping = generate(a, deepcopy(a))
            self.assertEqual(set(goals.values()), {EXACT, CONDITIONAL})
            self.assertIn("dotInside", spec)
            self.assertIn("Finset.sum_mul", proof)
            self.assertNotIn("state:key", mapping["contract"]["arguments"])
            self.assertIn("TorchLean.Softmax", proof)
            self.assertIn("normRows", spec)

        def test_changed_assumption_and_topology(self):
            a = make(Head())
            a["assumptions"] = ["only positives"]
            self.assertEqual(self.compare(make(Head()), a)["level"], DIFFERENT)
            x, y = build(), build()
            for d in (x, y):
                del d["optimizer"], d["target"]
            y["model"].key = nn.Parameter(x["model"].query.detach().clone())
            self.assertEqual(self.compare(x, y)["level"], DIFFERENT)

        def test_unsupported_node_and_custom_rule(self):
            a = make(Extension())
            r = self.compare(a, a)
            self.assertEqual(r["level"], UNKNOWN)
            a["extensions"] = {cube: independent_cube}
            self.assertEqual(self.compare(a, a)["level"], FINITE)
            graph = capture(a)[1]
            with self.assertRaises(Unsupported):
                generate(graph, graph)

        def test_branch_cannot_be_silently_dropped(self):
            class Branch(nn.Module):
                def forward(self, x):
                    return x if x.sum() > 0 else x.relu()
            with self.assertRaises(torch.fx.proxy.TraceError):
                capture(make(Branch()))

        def test_training_state_gradient_and_momentum(self):
            r = self.compare(build(), build())
            self.assertEqual((r["level"], len(r["tests"]), len(r["steps"])), (FINITE, 7, 2))
            self.assertTrue(any(v["node"].startswith("momentum/") for v in r["steps"][1]["checks"]))
            self.assertEqual(r["lean"]["status"], UNKNOWN)

        def test_wrong_gradient_and_update(self):
            b = build()
            b["model"].query.register_hook(lambda g: torch.zeros_like(g))
            r = self.compare(build(), b)
            self.assertEqual(r["level"], DIFFERENT)
            self.assertTrue(any(x["node"] == "gradient/query" for x in r["counterexamples"]))
            self.assertFalse(any(x["node"] == "step/query" for x in r["counterexamples"]))

        def test_wrong_optimizer_step_with_correct_gradient(self):
            b = build()
            def drift(*_):
                with torch.no_grad():
                    b["model"].query.add_(1e-8)
            b["optimizer"].register_step_post_hook(drift)
            r = self.compare(build(), b)
            self.assertEqual(r["level"], DIFFERENT)
            self.assertTrue(any(x["node"] == "step/query" for x in r["counterexamples"]))

        def test_unsupported_optimizer(self):
            c = build()
            c["optimizer"] = torch.optim.RMSprop([v for v in c["model"].parameters() if v.requires_grad])
            with self.assertRaises(Unsupported):
                capture(c)

        def test_dependency_impact_limited_to_matching_contract(self):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                p = root / "claims" / "a"
                p.mkdir(parents=True)
                write_json(p / "result.json", dict(model=dict(contract="A", scope=dict(receipt="r")),
                           claims=[dict(id="joint", kind="joint"), dict(id="pure", kind="math")]))
                self.assertEqual(affected("A", root)[0]["claims"], ["joint"])
                self.assertEqual(affected("B", root), [])

        def test_matched_norm_and_control(self):
            cfg = load(ROOT / "examples/controls.json")
            cfg["seeds"] = [13, 23]
            xs = [trial(cfg, k) for k in cfg["seeds"]]
            self.assertEqual(xs[0], trial(cfg, 13))
            for record in xs:
                arms = record["arms"]
                for x, y in zip(arms["baseline"]["history"], arms["matched"]["history"]):
                    self.assertAlmostEqual(x["gradient"], y["applied"], delta=1e-12)
            self.assertEqual(len(summarize(xs, cfg)["per_seed"]), 2)


        def test_seven_contrasts_are_executed_and_paired(self):
            cfg = load(ROOT / "examples/controls.json")
            xs = [trial(cfg, k) for k in cfg["seeds"]]
            r = summarize(xs, cfg)
            self.assertEqual(len(r["comparisons"]), 7)
            self.assertTrue(r["comparisons"]["interference"]["violations"])
            self.assertNotIn("fresh", r["competition"]["table"])
            self.assertEqual(r["competition"]["status"], UNIDENTIFIED)
            for x in xs:
                arms = x["arms"]
                self.assertEqual(len(arms), 11)
                self.assertEqual(len(arms["longer"]["history"]), 2 * cfg["steps"])
                self.assertTrue(all(s["head_gradient"] is None for s in arms["freeze"]["history"]))
                self.assertEqual(arms["decay_scaled"]["decay"], .05)
                for one, two in zip(arms["baseline"]["history"], arms["relative"]["history"]):
                    self.assertAlmostEqual(one["relative"], two["relative"], delta=1e-12)
            xs[0]["arms"]["relative"]["history"][1]["relative"] += .01
            with self.assertRaisesRegex(Rejected, "逐步匹配"):
                summarize(xs, cfg)

        def test_dropping_a_control_or_step_is_rejected(self):
            cfg = load(ROOT / "examples/controls.json")
            cfg["seeds"] = [13, 19]
            xs = [trial(cfg, k) for k in cfg["seeds"]]
            xs[0]["arms"]["longer"]["history"].pop()
            with self.assertRaisesRegex(Rejected, "预算"):
                summarize(xs, cfg)
            del xs[0]["arms"]["longer"]
            with self.assertRaisesRegex(Rejected, "实验臂"):
                summarize(xs, cfg)
