"""核查候选表的输入限制、生成命题和 Lean 审核结果。"""
import json
from itertools import product
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from table_model import build
from verify import load


class Table(unittest.TestCase):
    def cli(self, filename, code, *phrases, source=None):
        command = [sys.executable, "verify.py", "table", str(filename)]
        if source is not None:
            command.extend(["--source", source])
        result = subprocess.run(command,
                                encoding="utf-8", stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                cwd=ROOT, timeout=120)
        print(result.stdout, end="", flush=True)
        self.assertEqual(result.returncode, code, result.stdout)
        self.assertNotIn("Traceback", result.stdout)
        for phrase in phrases:
            self.assertIn(phrase, result.stdout)
        return result.stdout

    def test_ambiguous_and_unique(self):
        self.cli("examples/table.json", 0, "不能唯一确定", "唯一确定为 1", "5 条命题")

    def test_symbol_names(self):
        data = {"标题": "符号 a*b*c", "题目": ["a*b*c", "abc", "[补测](x)"],
                "候选": {"甲  甲": [1, 0, 1], r"乙\|乙": [1, 0, 0]},
                "已知": {}, "待查": {"a*b*c": None, "abc": None, "[补测](x)": None}}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "symbols.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            out = self.cli(path, 0, "「a*b*c」在候选内唯一确定为 1", "「abc」在候选内唯一确定为 0")
        saved = ROOT / out.splitlines()[0].split()[-1]
        report = (saved / "报告.md").read_text(encoding="utf-8")
        self.assertIn(r"「a\*b\*c」在候选内唯一确定为 1", report)
        self.assertIn("「abc」在候选内唯一确定为 0", report)
        self.assertIn(r"「\[补测\](x)」", report)
        self.assertIn("甲&#160; 甲", report)
        self.assertIn(r"乙\\\|乙", report)
        self.assertEqual(load(saved / "input.json"), data)

    def test_last_row_disagrees(self):
        data = {"标题": "仅最后一行不同", "题目": ["共同", "分歧"],
                "候选": {str(i): [7, int(i == 1023)] for i in range(1024)},
                "已知": {}, "待查": {"共同": 7, "分歧": 0}}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "last.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            self.cli(path, 2, "有 1024 个候选符合", str(list(range(1024))),
                     "唯一确定为 7", "反例为候选 1023", "已验证拒绝依据")

    def test_with_gaps(self):
        data = {"标题": "不同输出", "题目": ["甲", "乙", "丙"],
                "候选": {"u": [2, 7, 3], "v": [9, 3, 4], "w": [2, 1, 3]},
                "已知": {"甲": 2}, "待查": {"乙": 7, "丙": 4}}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "test.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            self.cli(path, 2, "[0, 2]", "反例为候选 2", "反例为候选 0", "7 条命题")

    def test_single_row_no_evidence(self):
        data = {"标题": "单行", "题目": ["x"], "候选": {"h": [8]},
                "已知": {}, "待查": {"x": 8}}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "test.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            self.cli(path, 0, "唯一确定为 8", "4 条命题")

    def test_invalid_table(self):
        data = load(ROOT / "examples/table.json")
        for field, value in [("候选", {}), ("题目", ["x", "x", "x"]), ("候选", {"h": [1]}),
                             ("候选", {"h": [-1, 0, 1]}), ("候选", {"h": [True, 0, 1]}),
                             ("已知", {"未知题": 0}), ("待查", {"甲": 1.0}), ("待查", {}),
                             ("标题", "跨\n行"), ("待查", {"乙": "2"}), ("多余", "信息")]:
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                build({**data, field: value})

    def test_small_binary_tables(self):
        # 直接求相容行输出的集合。这里只检查翻译时的分支，实际证明另由 CLI 测试。
        rows = [list(pair) for pair in product(range(2), repeat=2)]
        cases = 0
        for n in (1, 2, 3):
            for matrix in product(rows, repeat=n):
                for col, known, claim in product(range(2), (None, 0, 1), (None, 0, 1, 2)):
                    keys = ["甲", "乙"]
                    query = keys[col]
                    seen = {} if known is None else {keys[1-col]: known}
                    data = {"标题": "二值表", "题目": keys, "已知": seen, "待查": {query: claim},
                            "候选": {str(i): row for i, row in enumerate(matrix)}}
                    outputs = {i: row[col] for i, row in enumerate(matrix)
                               if known is None or row[1-col] == known}
                    possible = set(outputs.values())
                    files = build(data)
                    goals = json.loads(files["study.json"])["goals"]
                    spec = files["Spec.lean"].decode()
                    self.assertIn("lookup", goals, data)
                    self.assertIn(f"def requested : Vector (Fin 2) 1 := #v[⟨{col}, by decide⟩]", spec, data)
                    wrong = claim is not None and possible != {claim}
                    self.assertEqual(files["decision.txt"], b"reject" if not possible or wrong else b"accept", data)
                    self.assertIn("decision", goals, data)
                    proposed = "none" if claim is None else f"some {claim}"
                    self.assertIn(f"def proposed : Vector (Option Nat) 1 := #v[{proposed}]", spec, data)
                    self.assertIn(f'.zip proposed.toList = [(some "{query}", {proposed})]', spec, data)
                    self.assertIn(f"then List.range 1 else []) = {[0] if possible else []}", spec, data)
                    self.assertIn(f"invalid.map Fin.val = {[0] if possible and wrong else []}", spec, data)
                    self.assertIn('(include_str "decision.txt")', spec, data)
                    self.assertEqual("empty" in goals, not possible, data)
                    self.assertEqual("refute0" in goals, bool(possible) and wrong, data)
                    if possible and wrong:
                        bad = next(i for i, value in outputs.items() if value != claim)
                        self.assertIn(f"fit {bad} = true ∧ proposed[0] = some {claim} ∧ "
                                      f"rows[{bad}][requested[0]] ≠ {claim}", spec, data)
                    self.assertEqual("query0" in goals, bool(possible), data)
                    if len(possible) == 1:
                        expected = f"rows[i][requested[0]] = {next(iter(possible))})"
                        self.assertIn(expected, spec, data)
                    elif len(possible) == 2:
                        self.assertIn("不能唯一确定", goals["query0"], data)
                    cases += 1
        self.assertEqual(cases, 2016)
        print(f"已对照 {cases} 个小表查询的翻译分支", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    unittest.main(verbosity=2)
