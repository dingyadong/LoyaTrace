"""原句和表格分开核对。14 句的预期按 6 题、3 → 3、单层单头 GPU 记录固定。"""
from importlib.util import find_spec
import shutil
import unittest

from tools.claim_text import inspect_quote


CASES = [
    ("将目标键份额从 0.2 提高到 0.8 后，答对数从 3 变为 3。", "fp32 原始份额"),
    ("第 0 到 15 层中，答对数从 3 变为 3。", "干预层"),
    ("在 GPU 上答对数从 3 变为 3，未测试 CPU。", None),
    ("本轮未使用 GPU，答对数从 3 变为 3。", "设备"),
    ("在 GPU 上，干预前后分别答对 3 道和 6 道。", "fp32 promote.correct"),
    ("在 GPU 上答对数从 3 变为 3，未测试 fp16。", None),
    ("在 GPU 上答对数从 3 变为 3，不能推广到所有设备。", None),
    ("在 GPU 上，干预后 6 道题中答对 3 道。", None),
    ("在 GPU 上，答对数从 3 变为 3。", None),
    ("在 GPU 上，答对数从 3 变为 6。", "fp32 promote.correct"),
    ("在 CPU 上，答对数从 3 变为 3。", "设备"),
    ("在 GPU 上，未测试 CPU，答对数从 3 变为 6。", "fp32 promote.correct"),
    ("在 GPU 上，将目标键份额指定为 0.9 后，答对数从 3 变为 3。", "指定份额"),
    ("在 GPU 上，干预第 9 层后，答对数从 3 变为 3。", "干预层"),
]


class QuoteReview(unittest.TestCase):
    def setUp(self):
        self.conditions = dict(model={"name": "LlamaForCausalLM"}, device="cuda",
                               site=dict(layer="model.layers.15", head=5, query=-1, target=1, required=0.8))
        self.row = {"baseline.total": 6, "promote.total": 6, "erase.total": 6,
                    "baseline.correct": 3, "promote.correct": 3, "erase.correct": 3,
                    "bounds.min_weight": 0.02, "bounds.max_weight": 0.14}
        self.values = {"fp32": self.row}

    def inspect(self, quote):
        return inspect_quote(quote, self.values, self.conditions)

    def test_fourteen_quotes(self):
        for i, (quote, conflict) in enumerate(CASES, 1):
            with self.subTest(case=i, quote=quote):
                facts, issues = self.inspect(quote)
                self.assertEqual([f["field"] for f in facts if f["match"] is False],
                                 [conflict] if conflict else [])
                self.assertEqual([x["code"] for x in issues], [1] if conflict else [])
                actual = {f["field"]: f["reported"] for f in facts}
                self.assertEqual(actual["fp32 promote.correct"], "6" if i in (5, 10, 12) else "3")
                if i == 8:
                    self.assertEqual(actual["样本数"], "6")
                else:
                    self.assertEqual(actual["fp32 baseline.correct"], "3")

    def test_full_sentence_and_single_changes(self):
        quote = ("在 GPU 上，使用 fp32 精度，将第 15 层第 5 个注意力头的目标键份额指定为 0.8，"
                 "干预前后分别答对 3 道和 3 道，共 6 道题，尚未测试 CPU。")
        facts, issues = self.inspect(quote)
        self.assertEqual(issues, [])
        self.assertEqual(len(facts), 9)
        self.assertTrue(all(f["match"] for f in facts))
        for a, b, field in (("15", "12", "干预层"), ("5 个", "7 个", "注意力头"), ("0.8", "0.7", "指定份额"),
                            ("共 6", "共 5", "样本数"), ("和 3", "和 6", "fp32 promote.correct"),
                            ("fp32", "fp16", "精度"), ("CPU", "GPU", "设备")):
            with self.subTest(replaced=a):
                facts, issues = self.inspect(quote.replace(a, b))
                self.assertEqual([f["field"] for f in facts if f["match"] is False], [field])
                self.assertIn(1, [i["code"] for i in issues])

    def test_parameters_and_numbering(self):
        for phrase in ("model.layers.15 head=5 query=-1 target=1", "第15层第5个头，查询位置 -1，目标键 1",
                       "第15层，未干预第9层，第5个头，查询位置-1，键 1，指定份额 0.8",
                       "layer 15, head 5, target key 1, query -1, target share set to 80%"):
            facts, issues = self.inspect(phrase + "，答对数保持不变。")
            self.assertFalse(issues)
            self.assertTrue({"干预层", "注意力头", "查询位置", "目标键"} <= {x["field"] for x in facts if x["match"]})
        for phrase in ("layers 0 to 15", "层号=0", "head 6", "target key 8", "query 1", "指定份额为0.81",
                       "本轮没有干预第 15 层", "指定注意力权重为0.9"):
            with self.subTest(phrase=phrase):
                self.assertIn(1, [i["code"] for i in self.inspect(phrase)[1]])
        self.conditions["site"]["layer"] = "block"
        self.assertEqual(self.inspect("干预第0层")[1][0]["code"], 2)

    def test_scope_and_negated_presence(self):
        for phrase in ("未测试 CPU", "未使用 fp16", "未在 CPU 上运行", "CPU 未测试", "GPU, not CPU",
                       "without CPU", "GPU 而非 CPU", "未测试 CPU 或 fp16", "did not test on CPU", "CPU was not tested", "did not use fp16", "不适用于所有模型",
                       "cannot generalize to all devices", "不覆盖全部数据集"):
            with self.subTest(phrase=phrase):
                facts, issues = self.inspect(phrase + "，答对数保持不变")
                self.assertFalse(issues, phrase)
                self.assertTrue(any(f["match"] and f["field"] in ("设备", "精度", "适用范围") for f in facts))
        for phrase in ("未使用 GPU", "并非使用 GPU", "不是在 GPU 上运行", "未测试 CPU 和 fp32", "没有测试 float32", "GPU 未测试", "未使用 CUDA", "without GPU",
                       "GPU was not used", "did not run on GPU", "所有设备均适用", "all models"):
            with self.subTest(phrase=phrase):
                self.assertIn(1, [i["code"] for i in self.inspect(phrase)[1]])

    def test_distribution_is_not_a_constant(self):
        for token, code in (("0.2", 1), ("0.1", 2)):
            facts, issues = self.inspect(f"注意力权重从{token}调整到0.8，答对数从3变成3")
            self.assertEqual([i["code"] for i in issues], [code])
            self.assertFalse(any(f.get("metric") and f["match"] is False for f in facts))
        self.row["bounds.min_weight"] = self.row["bounds.max_weight"] = 0.2
        facts, issues = self.inspect("将目标键份额从20%调至80%，答对数持平")
        self.assertFalse(issues)
        self.assertTrue(any(f["field"] == "fp32 原始份额" and f["match"] for f in facts))

    def test_counts_rates_and_direction(self):
        for phrase in ("干预前后各答对 3 道", "干预后共 6 道题，其中答对 3 道", "干预后 6 道题中答对 3 道",
                       "干预后 6 道题中有 3 道答对", "干预后答对 6 题中的 3 题", "干预后结果：共6道题，答对3道",
                       "accuracy was 50% before and after", "准确率由0.5变为50%", "答对数没有提高", "干预后答对3/6", "正确率保持不变",
                       "After intervention, 3 out of 6 were correct", "3 correct before and 3 correct after"):
            with self.subTest(phrase=phrase):
                facts, issues = self.inspect(phrase)
                self.assertFalse(issues)
                self.assertTrue(any(f.get("metric", "").endswith(("correct", "accuracy", "direction")) for f in facts))
        for phrase in ("干预后 8 道题中答对 3 道", "干预后 6 道题中答对 6 道", "准确率从50%提高到50%",
                       "干预后答对 3/0", "正确率为 50% 变为 100%", "答对数增加", "3 correct before and 6 correct after",
                       "Correct answers went from 3 to 6", "Correct answers were 3 and 6, respectively", "3 and 6 correct answers before and after, respectively"):
            with self.subTest(phrase=phrase):
                self.assertIn(1, [i["code"] for i in self.inspect(phrase)[1]])

    def test_unknowns_never_become_counts(self):
        for phrase in ("训练轮数从 3 到 6", "温度 0.2 → 0.8", "位置在 0 到 15", "损失从 3 变为 3",
                       "与 CPU 相比", "compared to CPU", "未知指标为 3.1e-2", "准确率高达 9 成"):
            with self.subTest(phrase=phrase):
                facts, issues = self.inspect(phrase + "，答对数从 3 变为 3")
                self.assertEqual({i["code"] for i in issues}, {2})
                self.assertTrue(any(f["match"] is None for f in facts))
                self.assertFalse(any(f["match"] is False for f in facts))

    def test_mixed_precision_scopes(self):
        self.values["bf16"] = dict(self.row, **{"promote.correct": 2})
        for quote in ("fp32 3 → 3，bf16 3 → 2", "fp32 答对数不变，bf16 答对数下降，未测试 fp16"):
            self.assertEqual(self.inspect(quote)[1], [])
        for quote in ("fp32 3 → 3，bf16 3 → 3", "未测试 bf16，fp32 3 → 3", "fp32 和 bf16 答对数都不变"):
            self.assertIn(1, [i["code"] for i in self.inspect(quote)[1]])

    def test_wrong_clause_survives_scope_note(self):
        for phrase in ("未测试 CPU，干预后答对 6 道", "未测试 fp16，干预后答对 6 道", "不能推广到所有设备，干预后答对 6 道"):
            facts, issues = self.inspect(phrase)
            self.assertEqual([f["field"] for f in facts if f["match"] is False], ["fp32 promote.correct"])
            self.assertEqual([i["code"] for i in issues], [1])


if find_spec("torch") and find_spec("numpy"):
    class QuoteGate(unittest.TestCase):
        def test_approval_cannot_override_unknowns_or_conflicts(self):
            from tests.test_claims import opinion_fixture, review
            from tests.test_v002 import command, project
            from verify import load

            root = project("quote_gate")
            command(root, "run", "case.json", "--dtypes", "fp32")
            folder = next((root / "runs/bridge").iterdir())
            command(root, "review", "--from-run", folder, code=4)
            p = next((root / "runs/claims").glob("*/submission.json"))
            shutil.copyfile(p.with_name("spec.json"), root / "spec.json")
            sub = load(p)
            for quote, code in (("在 CPU 上，答对数从 2 变为 0，未登记的指标为 42。", 4),
                                ("仅使用 CPU。", 4), ("在 CPU 上，答对数从 2 变为 1。", 1)):
                with self.subTest(quote=quote):
                    sub["text"] = sub["answers"][0]["quote"] = quote
                    note = opinion_fixture(root, sub, code)
                    result, md, _ = review(root, sub, code, note)
                    row = result["claims"][0]
                    self.assertEqual(row["review"], "独立意见一致")
                    self.assertFalse(row["citable"])
                    self.assertEqual(row["text_status"], "与证据冲突" if code == 1 else "尚未核对完整")
                    self.assertIn(row["text_status"], md)

            sub["text"] = sub["answers"][0]["quote"] = "答对数从 2 变为 0，这说明干预改变了模型的策略。"
            result, _, dest = review(root, sub, 4)
            self.assertFalse(result["claims"][0]["citable"])
            fields = next(iter(load(dest / "blank.json")["claims"].values()))["decisions"]
            self.assertTrue(any("文字推论" in field for field in fields))
