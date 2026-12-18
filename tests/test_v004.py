"""新架构、独立规范、依赖、反例和离线复核。小模型不下载预训练权重。"""
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.causal import challenge, inference
from tools.claim_judge import judge, predict
from tools.model_replay import archive, decision, reconcile, replay
from verify import ROOT, Rejected, load, sha, write_json


class Interrupted(unittest.TestCase):
    def test_incomplete_record_cannot_support_a_claim(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "factory.py.txt").write_bytes(b"example")
            (folder / "报告.md").write_bytes(b"trace failed")

            def seal(level):
                write_json(folder / "result.json", dict(level=level, gaps=["trace failed"], rerun=["trace"]))
                write_json(folder / "manifest.json", {p.name: sha(p.read_bytes()) for p in folder.iterdir()
                                                      if p.name != "manifest.json"})
                return sha((folder / "manifest.json").read_bytes())

            key = seal("暂时无法验证")
            with redirect_stdout(StringIO()) as out:
                self.assertEqual(replay(folder, key), 4)
            self.assertIn("trace failed", out.getvalue())
            with self.assertRaisesRegex(Rejected, "无法绑定实验"):
                archive(folder, key, {"receipt_sha256": "unrelated"})
            with self.assertRaisesRegex(Rejected, "声称已验证"):
                replay(folder, seal("有限测试暂未发现差异"))
            write_json(folder / "graph.json", {"factory": "wrong"})
            with self.assertRaisesRegex(Rejected, "工厂文件指纹"):
                replay(folder, seal("暂时无法验证"))
            write_json(folder / "graph.json", {"factory": sha(b"example")})
            key = seal("暂时无法验证")
            self.assertIsNone(archive(folder, key)[1])
            (folder / "factory.py.txt").write_bytes(b"modified")
            with self.assertRaisesRegex(Rejected, "材料有改动"):
                replay(folder, key)


class Claims(unittest.TestCase):
    def test_counts_have_no_epsilon(self):
        for k in ("correct", "total", "flips"):
            for a, b in [(f"baseline.{k}", 2), ("bounds.max_weight", f"promote.{k}")]:
                with self.assertRaisesRegex(Rejected, "容差须为零"):
                    predict(dict(metric=a, value=b, op="=", atol=100), {}, 0.)
        self.assertEqual(predict(dict(metric="baseline.correct", value=0, op="=", atol=0),
                                 {"baseline.correct": 2}, 1.), "未获支持")

    @staticmethod
    def result(text, quote="答对数从 2 变为 0。"):
        step = dict(uses=["raw"], target="按组求和")
        c = dict(id="s", kind="experiment", goals=[], scope="仅本批次", question="答对几题？", steps=[step],
                 prediction=dict(metric="promote.correct", op="<", value="baseline.correct", atol=0),
                 metrics={"baseline.correct": 0, "promote.correct": 0})
        a = dict(id="s", line=1, quote=quote, scope=c["scope"], kind=c["kind"], goals=[],
                 steps=[dict(step, argument=text)], autofill=["values"],
                 values={"fp32": {"baseline.correct": 2, "promote.correct": 0}}, prediction={"fp32": "获支持"})
        execution = dict(status="已执行", timing="预定判据", issues=[], conditions={})
        r = dict(groups=dict(fp32=dict(outcomes=dict(baseline=dict(correct=2, total=2), promote=dict(correct=0, total=2)),
                                        tolerance=0., details=[dict(weight=.6, lower=.1, ceiling=None)] * 2)))
        return judge(c, [a], [quote], {}, {}, execution, r, [], [])

    def test_false_count_inside_derivation(self):
        good = self.result("答对数从 2 变为 0。")
        self.assertEqual(good["issues"], [])
        bad = self.result("答对数从 2 变为 2。")
        self.assertEqual(bad["text_status"], "与证据冲突")
        self.assertIn("第 1 步", bad["steps"][0]["issues"][0]["reason"])

    def test_autofill_cannot_supply_missing_comparison(self):
        r = self.result("按组求和。", "基线答对数为 2。")
        self.assertTrue(any("比较双方" in i["reason"] for i in r["issues"]))

    def test_unregistered_seed_cannot_reverse_effect(self):
        p = load(ROOT / "examples/challenge.json")
        p["cells"] = [dict(stratum=dict(seed=k), treated=t, success=s, total=n)
                      for k, t, s, n in [(19, 0, 1, 3), (19, 1, 0, 1), (96, 0, 7, 7), (96, 1, 9, 9)]]
        with self.assertRaisesRegex(Rejected, "未登记种子"):
            challenge(p)
        for d in p["design"].values():
            d["seeds"].append(96)
        r = challenge(p)
        self.assertTrue(any("配对依据" in v for v in r["design_issues"]))
        p["pairs"] = [dict(id=str(i), seed=k, stratum=dict(seed=k), baseline=b, promote=t)
                      for i, (b, t) in enumerate(zip(p["arms"]["baseline"], p["arms"]["promote"]))
                      for k in [19 if i < 5 else 96]]
        with self.assertRaisesRegex(Rejected, "重建"):
            challenge(p)
        p["cells"] = []
        self.assertEqual(len(challenge(p)["adjustment"]["cells"]), 4)
        p["pairs"][0]["baseline"] ^= 1
        with self.assertRaisesRegex(Rejected, "原读数"):
            challenge(p)

    def test_causal_wording(self):
        self.assertEqual(inference("提升归功于特征干扰减少。", "fact"), "mechanism")

    def test_mismatched_error_witness(self):
        with self.assertRaisesRegex(Rejected, "最大误差"):
            decision(dict(observed=1., expected=0., max_abs=0., atol=0.))
        with self.assertRaisesRegex(Rejected, "逐元素容差"):
            decision(dict(observed=1., expected=0., max_abs=1., atol=.01, rtol=.01,
                          worst_actual=1., worst_expected=0., max_ratio=1.))


if find_spec("torch"):
    import numpy as np
    import torch
    from examples.model_gated import build
    from examples.model_block import Block, build as block
    from tools.model_audit import capture, check, coverage
    from tools.model_graph import Unsupported
    from tools.model_lean import DIFFERENT, FINITE, UNKNOWN, generate
    from tools.model_tests import search, train

    @torch.fx.wrap
    def mystery(x):
        return x / (1 + x.square())

    def reference(x):
        return x / (1 + np.square(x))

    class NewLayer(torch.nn.Module):
        def forward(self, x):
            z = torch.einsum("ij,kj->ik", x, x)
            return mystery(z) + z.mean(dim=1, keepdim=True)

    class Architectures(unittest.TestCase):
        def test_first_seen_operator_without_and_with_reference(self):
            x = torch.eye(3, dtype=torch.float64)
            case = dict(model=NewLayer(), inputs=(x,))
            runner, g, gaps = capture(case)
            self.assertIn("mystery", str(gaps))
            self.assertEqual(check(case, runner, g, g, gaps)["level"], UNKNOWN)
            case["extensions"] = {mystery: reference}
            runner, g, gaps = capture(case)
            self.assertNotIn("goals", coverage(g, gaps))
            r = check(case, runner, g, g, gaps)
            self.assertEqual(r["level"], FINITE, r["gaps"])
            self.assertNotIn("audit", r["lean"])
            case["extensions"] = {mystery: lambda v: v}
            runner, g, gaps = capture(case)
            self.assertEqual(check(case, runner, g, g, gaps)["level"], DIFFERENT)

        def test_unused_and_overridden_extensions(self):
            case = build()
            case["extensions"] = {mystery: reference}
            self.assertIn("未在图中出现", str(capture(case)[2]))
            case["extensions"] = {torch.sigmoid: reference}
            with self.assertRaises(Unsupported):
                capture(case)

        def test_sigmoid_mass_is_not_a_probability(self):
            case = build()
            req = load(ROOT / "examples/unit-sum.requires.json")
            runner, g, gaps = capture(case, requires=req)
            r = check(case, runner, g, g, gaps)
            self.assertEqual(r["level"], DIFFERENT)
            self.assertEqual(r["numerical"], FINITE)
            self.assertEqual(r["blocked_claims"], [req[0]["claim"]])
            self.assertEqual({v["node"] for v in r["counterexamples"]}, {"property/tril/unit_sum"})
            self.assertTrue(all(t["properties"]["tril"]["future"] == 0 for t in r["tests"]))
            reconcile(r, g)
            r["tests"][1]["properties"]["tril"]["row_sum"] = 1
            with self.assertRaisesRegex(Rejected, "标记冲突"):
                reconcile(r, g)

        def test_missing_site_or_unknown_property(self):
            for site, prop in [("missing", "unit_sum"), ("tril", "monotone")]:
                with self.assertRaises(Unsupported):
                    capture(build(), requires=[dict(site=site, properties=[prop], claim="C")])

        def test_formula_loss_gradient_and_update(self):
            case = build()
            runner, g, gaps = capture(case)
            g["math_spec"] = load(ROOT / "examples/gated.spec.json")
            _, _, goals, _ = generate(g, g)
            self.assertTrue({"sigmoidMass", "sigmoidRange", "independent", "futureZero"} <= goals.keys())
            rows, steps = [], []
            search(case, runner, g, g, rows)
            train(case, g, steps)
            self.assertFalse(gaps or any(r["failed"] for r in rows + steps))
            self.assertEqual((len(rows), len(steps)), (7, 2))

        def test_wrong_scale_or_mask_changes_independent_result(self):
            for op, value in [("scale", 1), ("tril", 1)]:
                case = build()
                runner, g, _ = capture(case)
                m = g["math_spec"] = load(ROOT / "examples/gated.spec.json")
                next(n for n in m["nodes"] if n[1] == op)[-1] = value
                rows, steps = [], []
                search(case, runner, g, g, rows)
                train(case, g, steps)
                self.assertTrue(any(v["node"] == "eager/independent" for r in rows for v in r["failed"]))
                self.assertTrue(any(v["node"] == "gradient/q" for r in steps for v in r["failed"]))

        def test_intentional_change_must_match_independent_scale(self):
            def forward(self, x):
                h = x + self.position
                q, k, v = h @ self.query, h @ self.key, h @ self.value
                z = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, scale=.75)
                return self.norm(h + torch.relu(z))

            with patch.object(Block, "forward", forward):
                case = block()
                runner, g, _ = capture(case)
                m = g["math_spec"] = load(ROOT / "examples/block.spec.json")
                rows = []
                search(case, runner, g, g, rows)
                self.assertTrue(any(c["node"] == "eager/independent" for t in rows for c in t["failed"]))
                next(n for n in m["nodes"] if n[1] == "attention")[-1] = .75
                rows = []
                search(case, runner, g, g, rows)
                self.assertEqual([c for t in rows for c in t["failed"]], [])

        def test_frozen_or_added_assumption(self):
            _, g, _ = capture(build())
            g["math_spec"] = load(ROOT / "examples/gated.spec.json")
            g["state"]["q"]["role"] = "fixed"
            with self.assertRaisesRegex(Unsupported, "参数角色"):
                generate(g, g)
            g["assumptions"].append("所有分数均为零")
            with self.assertRaisesRegex(Unsupported, "假设"):
                generate(g, g)

        def test_squared_relu_large_intermediate_keeps_absolute_failure(self):
            def forward(self, x):
                h = x + self.position
                q, k, v = h @ self.query, h @ self.key, h @ self.value
                a = torch.relu((q @ k.transpose(0, 1)) * .5)
                return self.norm(h + torch.relu((a * a) @ v))

            with patch.object(Block, "forward", forward):
                case = block()
                del case["optimizer"], case["target"]
                runner, g, gaps = capture(case)
                r = check(case, runner, g, g, gaps)
            self.assertEqual(r["level"], DIFFERENT)
            self.assertEqual(r["implementation"], FINITE)
            self.assertTrue(any(v["max_abs"] > v["atol"] == 1e-9 and v["relative_at_max"] < 1e-14
                                for v in r["counterexamples"]))

        def test_offline_alias_is_trainable_and_frozen_value_is_exact(self):
            case = block()
            runner, g, gaps = capture(case)
            r = check(case, runner, g, g, gaps)
            self.assertEqual(r["level"], FINITE)
            reconcile(r, g)
            checks = {v["node"]: v for v in r["steps"][0]["checks"]}
            self.assertEqual(g["state"]["key"]["alias"], "query")
            self.assertEqual(checks["parameter/key"]["atol"], g["optimizer"]["atol"])
            self.assertEqual(checks["parameter/value"]["atol"], 0.)
            checks["parameter/value"]["atol"] = g["optimizer"]["atol"]
            with self.assertRaisesRegex(Rejected, "容差"):
                reconcile(r, g)

        def test_offline_requires_optimizer_state_and_fixed_policy(self):
            case = build()
            runner, g, gaps = capture(case)
            r = check(case, runner, g, g, gaps)
            self.assertEqual(r["level"], FINITE)
            reconcile(r, g)
            with patch.dict(g["optimizer"], {"atol": .5}):
                with self.assertRaisesRegex(Rejected, "容差"):
                    reconcile(r, g)
            checks = r["steps"][0]["checks"]
            checks.remove(next(v for v in checks if v["node"] == "exp_avg_sq/q"))
            with self.assertRaisesRegex(Rejected, "优化器状态"):
                reconcile(r, g)

        def test_offline_cannot_turn_a_failed_observation_green(self):
            case = build()
            runner, g, gaps = capture(case)
            r = check(case, runner, g, g, gaps)
            reconcile(r, g)
            c = r["tests"][0]["checks"][0]
            c.update(observed=c["expected"] + 1, max_abs=1.)
            with self.assertRaises(Rejected):
                reconcile(r, g)
            c["atol"] = 100.
            with self.assertRaisesRegex(Rejected, "容差"):
                reconcile(r, g)

        def test_custom_backward_cannot_hide_behind_correct_forward(self):
            class Incorrect(torch.autograd.Function):
                @staticmethod
                def forward(ctx, x):
                    return x.square()

                @staticmethod
                def backward(ctx, grad):
                    return grad * 0

            class TrainingModel(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.w = torch.nn.Parameter(torch.eye(2, dtype=torch.float64))

                def forward(self, x):
                    return Incorrect.apply(x @ self.w)

            m = TrainingModel()
            x = torch.eye(2, dtype=torch.float64)
            case = dict(model=m, inputs=(x,), target=x * .5, optimizer=torch.optim.SGD(m.parameters(), lr=.01))
            runner, g, gaps = capture(case)
            r = check(case, runner, g, g, gaps)
            self.assertEqual(r["implementation"], FINITE)
            self.assertIn("gradient/w", {c["node"] for c in r["counterexamples"]})
            self.assertEqual(r["level"], DIFFERENT)

        @unittest.skipUnless(find_spec("transformers"), "需要可选解码器依赖")
        def test_new_llama_formula_needs_new_rule(self):
            from transformers import LlamaConfig, LlamaForCausalLM
            from examples.model_llama_variant import modify
            torch.manual_seed(23)
            cfg = LlamaConfig(vocab_size=23, hidden_size=16, intermediate_size=24, num_hidden_layers=2,
                              num_attention_heads=4, num_key_value_heads=2, use_cache=False, tie_word_embeddings=True)
            cfg._attn_implementation = "eager"
            model = LlamaForCausalLM(cfg).eval()
            modify(model, 0)
            case = dict(model=model, inputs=(torch.tensor([[2, 1, 6, 4]]),))
            runner, old, gaps = capture(case)
            r = check(case, runner, old, old, gaps)
            failed = {c["node"] for c in r["counterexamples"]}
            self.assertTrue({"normalizer/0", "score_scale/0"} <= failed)
            with self.assertRaises(Unsupported):
                generate(old, old)
            rules = dict(question="只改变第零层", default="standard", layers={"0": dict(normalizer="sigmoid", scale=.75)})
            runner, g, gaps = capture(case, rules)
            r = check(case, runner, g, g, gaps)
            self.assertEqual(r["level"], FINITE, r["gaps"])
            self.assertFalse(r["tests"][0]["properties"]["weights/0"]["holds"]["unit_sum"])
            self.assertTrue(r["tests"][0]["properties"]["weights/1"]["holds"]["unit_sum"])
            reconcile(r, g)
            rules["layers"]["2"] = rules["layers"]["0"]
            with self.assertRaises(Unsupported):
                capture(case, rules)
