"""本轮复审反例。测试使用本地构造数据，不把构造的干预当成真实实验。"""
from copy import deepcopy
from fractions import Fraction
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from verify import ROOT, Rejected, load, sha, write_json
from tools.causal import TESTS, challenge, paired
from tools.research_report import guard, model_report


class BoundReport(unittest.TestCase):
    def test_finite_status_cannot_hide_missing_evidence(self):
        from tools.review import identity
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            execution = dict(recomputed=True, issues=[], receipt_sha256="receipt", plan_sha256="plan")
            # 每次只移除一类证据，防止上一个反例的拒绝原因遮住下一个。
            cases = ["input", "zero", "constant", "random0", "random1", "random2", "random3"]
            factory = b"# synthetic report fixture\n"
            (path / "factory.py.txt").write_bytes(factory)
            graph = dict(behavior={case: {} for case in cases}, assumptions=[], factory=sha(factory),
                         inputs=[{"dtype": "torch.float64"}])
            checks = [dict(match=True, node=node, index=[], observed=0., expected=0., max_abs=0., atol=tol)
                      for node, tol in (("eager/FX", 0.), ("eager/contract", 1e-9))]
            r = dict(level="有限测试暂未发现差异", bridge=dict(receipt="receipt", plan_sha256="plan"),
                     tests=[dict(checks=checks, failed=[], case=case) for case in cases],
                     breakdown={"前向": dict(tested=14, failed=0, exact=14)},
                     changes=[], gaps=[], steps=[], counterexamples=[], lean={}, limits=[])

            def save():
                write_json(path / "graph.json", graph)
                write_json(path / "contract.json", graph)
                r.update(graph_sha256=identity(graph), contract_sha256=sha((path / "contract.json").read_bytes()))
                write_json(path / "result.json", r)
                write_json(path / "manifest.json", {p.name: sha(p.read_bytes()) for p in path.iterdir()
                                                   if p.name != "manifest.json"})
                return sha((path / "manifest.json").read_bytes())

            self.assertEqual(model_report(path, save(), execution)["level"], r["level"])
            with patch.dict(checks[0]), self.assertRaisesRegex(Rejected, "缺少数值误差或读数"):
                del checks[0]["index"]
                model_report(path, save(), execution)
            with patch.dict(r, tests=r["tests"][:-1]), self.assertRaisesRegex(Rejected, "全部样本"):
                model_report(path, save(), execution)
            with patch.dict(graph, math_spec={}), self.assertRaisesRegex(Rejected, "独立规范"):
                model_report(path, save(), execution)
            plan = dict(steps=2, amp=None, atol=2e-6, update_atol=1e-12)
            with patch.dict(graph, optimizer=plan), self.assertRaisesRegex(Rejected, "训练步骤"):
                model_report(path, save(), execution)


class Hypotheses(unittest.TestCase):
    def setUp(self):
        self.p = load(ROOT / "examples/challenge.json")

    def block(self, *blocked):
        return dict(arm="promote", blocked=list(blocked), observed=self.p["arms"]["promote"])

    def test_exclusive_contradicted_even_when_present_everywhere(self):
        self.p["interventions"] = [self.block("interference"), self.block(*(k for k in TESTS if k != "interference"))]
        r = challenge(self.p)
        self.assertEqual(len(r["competition"]["compatible"]), 63)
        self.assertEqual(r["exit"], 1)
        claim = r["claims"][0]
        self.assertEqual(claim["objections"][0]["refuted_exclusive"]["test"], 2)
        self.assertEqual(claim["identification"]["unique"], "排除")
        self.assertEqual(claim["identification"]["present"], "全部符合")
        self.assertEqual(claim["identification"]["necessary"], "排除")
        self.assertEqual(claim["identification"]["sufficient"], "全部符合")
        self.assertFalse(claim["citable"])

    def test_discriminate_without_repeating_old_tests(self):
        self.p["interventions"] = [self.block(k) for k in TESTS]
        c = challenge(self.p)["competition"]
        self.assertEqual(len(c["compatible"]), 120)
        best = c["next"]
        self.assertEqual(best["discriminated_pairs"], 3591)
        self.assertEqual(len(best["ideal_do"]["blocked"]), 6)
        self.assertEqual(best["ideal_do"], c["witness"]["do"])
        self.assertNotEqual(*[m["prediction"] for m in c["witness"]["models"]])

    def test_no_zero_information_recommendation(self):
        from tools.causal import distinguish
        base = dict(baseline=[0], promote=[0])
        self.assertIsNone(distinguish(base, [])["next"])
        self.assertEqual(distinguish(dict(base, erase=[1]), [])["next"]["ideal_do"]["arm"], "erase")

    def test_empty_family_is_not_evidence_for_any_path(self):
        self.p["interventions"] = [self.block(*TESTS)]
        r = challenge(self.p)
        self.assertEqual(r["exit"], 1)
        self.assertIsNone(r["competition"]["next"])
        self.assertEqual(r["claims"][0]["identification"]["present"], "无相容模型")

    def test_words_cannot_override_numbers_and_scope(self):
        claim = self.p["claims"][0]
        claim.update(kind="fact", exclusive=None)
        for text in ("本次10题答对数从 8 变为 100。", "本次 10 道题中，答对数从 8 变为 7。",
                     "答对数从 8 变为 9，在所有模型上都成立。", "准确率从80%提高到100%。"):
            with self.subTest(text=text):
                claim.update(text=text)
                r = challenge(self.p)
                self.assertEqual(r["exit"], 1)
                self.assertTrue(r["claims"][0]["objections"])
        claim.update(text="本次10题答对数从8变为9。")
        self.assertEqual(challenge(self.p)["exit"], 4)

    def test_joint_necessity_is_not_individual_sufficiency(self):
        self.p["rule"] = "all"
        self.p["interventions"] = [self.block(k) for k in TESTS]
        for t in self.p["interventions"]:
            if t["blocked"][0] in ("interference", "gradient"):
                t["observed"] = self.p["arms"]["baseline"]
        r = challenge(self.p)
        self.assertEqual(r["competition"]["compatible"], [["gradient", "interference"]])
        self.assertIsNone(r["competition"]["next"])
        c = r["claims"][0]["identification"]
        self.assertEqual((c["necessary"], c["sufficient"], c["joint_required"]), ("全部符合", "排除", "全部符合"))
        self.assertEqual(r["exit"], 1)

    def test_declared_scope_and_words_are_both_checked(self):
        c = self.p["claims"][0]
        c.update(exclusive=None, kind="fact")
        self.assertEqual(challenge(self.p)["exit"], 1)
        for text, allowed in (("在所有种子都成立", False), ("适用于所有参数", False), ("不能推广到所有输入", True),
                              ("cannot generalize to all models", True), ("cannot generalize to all seeds but all inputs", False)):
            c["text"] = text
            self.assertEqual(challenge(self.p)["exit"], 4 if allowed else 1, text)
            self.assertEqual(bool(guard(dict(kind="experiment"), dict(quote=text, steps=[]))[1]), not allowed)

    def test_small_p_is_never_zero(self):
        p = paired([0] * 1200, [1] * 1200)
        self.assertIsNone(p["paired_p"])
        self.assertEqual(Fraction(p["paired_p_exact"]), Fraction(1, 2**1199))
        self.assertEqual(paired([0] * 4096, [1] * 4096)["paired_p_exact"], f"1/{2**4095}")
        self.assertIsNone(paired([0] * 4097, [1] * 4097)["paired_p_exact"])

    def test_causal_noun_disclaimer_and_actual_claim(self):
        def flagged(t):
            return guard(dict(kind="experiment"), dict(quote=t, steps=[]))[1]
        for suffix in ("未验证因果关系", "不作因果推断", "使用了因果掩码", "使用了 causal mask",
                       "no causal inference", "using causal masking"):
            self.assertFalse(flagged("答对数从 2 变为 0，" + suffix), suffix)
            self.assertTrue(flagged(suffix + "，但改善是因为梯度变化"))
        for s in ("存在因果关系", "因果掩码使得分数提高", "a causal effect", "未验证因果关系，但 A 导致 B"):
            self.assertTrue(flagged(s))


if find_spec("torch"):
    import torch
    from torch import nn
    from tools.model_audit import capture, check
    from tools.model_lean import DIFFERENT, UNKNOWN, FINITE, generate
    from tools.model_graph import Unsupported
    from tools.model_tests import output_digests, search
    from examples.model_block import build

    class Independent(unittest.TestCase):
        def setUp(self):
            self.case = build()
            self.runner, self.g, gaps = capture(self.case)
            self.assertFalse(gaps)
            self.spec = self.g["math_spec"] = load(ROOT / "examples/block.spec.json")

        def test_independent_expression_and_operator_lemmas(self):
            spec, proof, goals, mapping = generate(self.g, self.g)
            self.assertIn("independent", goals)
            self.assertIn("Goal.independent : Prop := Extracted = Independent", spec)
            self.assertIn("Reference.attention true", mapping["independent"]["nodes"]["z"]["term"])
            self.assertIn("emitAtt true", spec)
            self.assertIn("have h_attention := @Answer.attention", proof)
            self.assertEqual(set(goals), set(load(ROOT / "tools/operators/study.json")["goals"])
                             | {"graph", "independent", "mask8"})
            self.assertNotIn(self.spec["question"], spec + proof)

        def test_reject_hidden_assumption_freeze_untying_and_ignored_nodes(self):
            for field, value in (("assumptions", ["只对零输入"]), ("aliases", {}),
                                 ("nodes", self.spec["nodes"] + [["unused", "relu", "h"]]),
                                 ("output", "r"), ("nodes", [["x", "sorry", "input:x"]]),
                                 ("extra", "忽略"), ("bindings", dict(self.spec["bindings"], **{"state:query": ["fixed", [4, 4]]}))):
                with self.subTest(field=field):
                    g = dict(self.g, math_spec=dict(self.spec, **{field: value}))
                    with self.assertRaises(Unsupported):
                        generate(g, g)

        def test_bad_shape_scale_and_mask_types(self):
            for index, arg, value in ((4, -1, True), (4, -2, 1), (4, -1, float("nan")),
                                      (0, -1, "state:query"), (7, -1, 0)):
                g = deepcopy(self.g)
                g["math_spec"]["nodes"][index][arg] = value
                with self.assertRaises(Unsupported):
                    generate(g, g)

        def test_falsify_math_independently_of_pinned_graph(self):
            for i, j, value in ((4, -1, 1.), (4, -2, False), (6, 2, "z"), (4, slice(2, 5), ["v", "k", "q"])):
                with self.subTest(value=value):
                    g = deepcopy(self.g)
                    g["math_spec"]["nodes"][i][j] = value
                    generate(g, g)
                    rows = []
                    search(self.case, self.runner, g, g, rows)
                    self.assertEqual({x["node"] for row in rows for x in row["failed"]}, {"eager/independent"})

        def test_observed_behavior_rechecked_without_loading_old_weights(self):
            from tools.model_audit import historical
            before = {"behavior": output_digests(self.case)}
            self.assertEqual(historical(before, before)["level"], FINITE)
            with torch.no_grad():
                self.case["model"].norm.bias.add_(2.)
            after = {"behavior": output_digests(self.case)}
            result = historical(before, after)
            self.assertEqual(result["level"], DIFFERENT)
            self.assertEqual(list(result["cases"].values()), [False] * 7)

    def sample(relu=False):
        model = nn.Sequential(nn.Linear(1, 1, bias=False)).double()
        if relu:
            model.append(nn.ReLU())
        with torch.no_grad():
            model[0].weight.zero_()
        x = torch.ones(1, 1, dtype=torch.double)
        return dict(model=model, inputs=(x,), optimizer=torch.optim.SGD(model.parameters(), lr=.1), target=x.clone())

    def evaluate(c, pinned=None):
        runner, graph, gaps = capture(c)
        return check(c, runner, pinned or graph, graph, gaps)

    class TrainingIntegrity(unittest.TestCase):
        def test_final_step_drift(self):
            for mode in ("swap", "freeze", "group", "lr", "extra_state", "silent"):
                with self.subTest(mode=mode):
                    c = sample()
                    m = c["model"]
                    def post(opt, *unused):
                        post.n += 1
                        if post.n == 2:
                            if mode == "swap":
                                m[0].weight = nn.Parameter(torch.full_like(m[0].weight, 9.), requires_grad=False)
                            elif mode == "freeze":
                                m[0].weight.requires_grad_(False)
                            elif mode == "group":
                                opt.param_groups[0]["params"] = []
                            elif mode == "lr":
                                opt.param_groups[0]["lr"] = 0.
                            elif mode == "extra_state":
                                opt.state[torch.tensor(3.)] = {"hidden": 1}
                    post.n = 0
                    c["optimizer"].register_step_post_hook(post)
                    r = evaluate(c, capture(sample())[1])
                    self.assertEqual(r["level"], UNKNOWN if mode == "silent" else DIFFERENT)
                    self.assertTrue(r["gaps"])
                    if mode != "silent":
                        self.assertTrue(r["counterexamples"])
                    if mode == "swap":
                        self.assertEqual(m[0].weight.item(), 9.)
                        self.assertIn(9., [x.get("observed") for x in r["counterexamples"]])

        def test_clean_last_step_forward(self):
            r = evaluate(sample())
            self.assertEqual(r["level"], FINITE)
            last = r["steps"][-1]
            self.assertIn("post_forward", [x["node"] for x in last["checks"]])

        def test_relu_kink_is_inconclusive(self):
            r = evaluate(sample(True))
            self.assertEqual(r["level"], UNKNOWN)
            self.assertFalse(r["counterexamples"])
            self.assertIn("单侧", str(r["gaps"]))

        def test_new_weight_cannot_reconstruct_old_behavior(self):
            c = sample()
            del c["optimizer"], c["target"]
            with torch.no_grad():
                c["model"][0].weight.fill_(1.)
            graph = capture(c)[1]
            with torch.no_grad():
                c["model"][0].weight.fill_(2.)
            r = evaluate(c, graph)
            self.assertEqual(r["level"], DIFFERENT)
            self.assertEqual(r["history"]["level"], UNKNOWN)
            self.assertEqual(r["implementation"], FINITE)
            self.assertEqual(r["numerical"], UNKNOWN)
