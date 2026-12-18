"""反例只写入独立测试目录，不改登记表、原始数据或真实实验。"""
from datetime import datetime
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import check_all
from pytorch_bridge.diagnose import bounds, diagnosis, share
from pytorch_bridge.evidence import (HERE, check_groups, checked_archive, contracts, digest, execute,
                                     inspect_rows, process_checks, seal)
from verify import RUNS, Rejected, load, registry, sha, write_json
from tools.review import FIELDS, identity, opinion


class Bridge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = RUNS / "tests" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        print("实验拒绝样例", cls.root, flush=True)

    def setUp(self):
        self.dest = self.root / self._testMethodName
        self.dest.mkdir(parents=True)
        self.q = load(HERE / "question.json")
        self.site = dict(target=0, scoring="cosine", gain=1, required=.8)
        p = share(1, 2)
        self.row = dict(visible=[0, 1], scores=[1, -1], weights=[p, 1-p],
                        query_vector=[1], keys=[[1], [-1]])

    def test_quantifier_or_premise_edited(self):
        for k in ("quantifiers", "premises", "domain", "conclusion", "bindings"):
            with self.subTest(field=k), self.assertRaisesRegex(ValueError, "题意"):
                contracts(dict(self.q, **{k: "任意整网保证正确"}), registry(), "cosine")

    def test_incomplete_or_reused_review(self):
        example = dict(original=self.q, formulas={"test": "example"})
        decisions = {k: dict(decision="一致", reason=f"仅限单元测试，核对字段 {k}") for k in FIELDS}
        note = dict(reviewer="测试用", decisions=decisions, packet_sha256=identity(example))
        blob = json.dumps(note).encode()
        self.assertTrue(opinion(example, blob, sha(blob)))
        with self.assertRaisesRegex(Rejected, "已变化"):
            opinion(dict(example, formulas={"test": "weaker"}), blob, sha(blob))
        with self.assertRaisesRegex(Rejected, "指纹不同"):
            opinion(example, blob + b" ", sha(blob))
        decisions.pop("premises")
        partial = json.dumps(note).encode()
        with self.assertRaisesRegex(Rejected, "未逐项核对"):
            opinion(example, partial, sha(partial))

    def test_stale_proof_or_wrong_applicability(self):
        binding = dict(pin="1" * 64, goals=["main"])
        q = dict(self.q, bindings={"Example": binding})
        with self.assertRaisesRegex(ValueError, "Example"):
            contracts(q, {"Example": "0" * 64}, "cosine", digest(q))
        with self.assertRaisesRegex(ValueError, "打分规则"):
            contracts(self.q, {}, "softmax")
        self.assertEqual(contracts(q, {"Example": binding["pin"]}, "cosine", digest(q)), q["bindings"])

    def test_nonzero_and_scoring_premises(self):
        with self.assertRaisesRegex(ValueError, "非零"):
            bounds(dict(self.row, query_vector=[0]), self.site, "fp64")
        with self.assertRaisesRegex(ValueError, "无偏置"):
            bounds(dict(self.row, scores=[2, 0]), self.site, "fp64")

    def test_masked_target_and_wrong_probability(self):
        with self.assertRaisesRegex(ValueError, "遮蔽"):
            bounds(dict(self.row, visible=[1, 3]), self.site, "fp64")
        with self.assertRaisesRegex(ValueError, "Softmax"):
            bounds(dict(self.row, weights=[.1, .9]), self.site, "fp64")

    def test_limits_and_diagnoses(self):
        d = bounds(self.row, self.site, "fp64")
        self.assertAlmostEqual(d["lower"], d["ceiling"])
        dot = bounds(self.row, dict(self.site, scoring="softmax"), "fp64")
        self.assertIsNone(dot["ceiling"])
        r = dict(label=1, logit=-1, promote=dict(logit=1))
        self.assertIn("后续读取", diagnosis(d, r, 1e-12))
        self.assertIn("训练不足", diagnosis(dict(d, weight=.3), r, 1e-12))
        self.assertIn("架构上限", diagnosis(dict(d, ceiling=.5), r, 1e-12))
        self.assertIn("证据不足", diagnosis(dict(d, weight=.8), r, 1e-12))

    def test_omitted_rows_or_precision(self):
        plan = dict(site=self.site, ids=["a", "b"], dtypes=["fp64", "fp16"])
        partial = dict(site=self.site, ids=["a"], dtype="fp64")
        with self.assertRaisesRegex(ValueError, "样本清单"):
            inspect_rows(partial, plan, "fp64")
        write_json(self.dest / "raw-fp64.json", partial)
        with self.assertRaisesRegex(ValueError, "精度组不全"):
            check_groups(self.dest, plan)

    def test_unrun_with_result_only(self):
        write_json(self.dest / "result.json", {"status": "通过"})
        with self.assertRaises(FileNotFoundError):
            checked_archive(self.dest)
        with self.assertRaises(FileNotFoundError):
            process_checks(self.dest, {"model": []}, "abc")

    def test_full_passes_claims_only_to_experiment(self):
        runs = self.dest / "runs"
        runs.mkdir()
        target = runs / "bridge/20000101-000000-000000"
        script = self.dest / "pytorch_bridge/check.py"
        script.parent.mkdir()
        script.write_text(f"""import sys
from pathlib import Path
dest = Path({str(target)!r})
if sys.argv[1:] == ["--claims-spec", "spec.json"]:
    dest.mkdir(parents=True)
    print("UserWarning: different environment", file=sys.stderr, flush=True)
    print("本轮目录", dest)
elif sys.argv[1:] == ["--audit", str(dest)] and dest.exists():
    print("仅按存档复算")
else:
    raise SystemExit(2)
""", encoding="utf-8")
        with patch.object(check_all, "ROOT", self.dest), patch.object(check_all, "RUNS", runs):
            ok, _ = check_all.bridge(sys.executable, runs, Path("spec.json"))
        self.assertTrue(ok)
        self.assertIn("UserWarning", (runs / "bridge.stderr").read_text(encoding="utf-8"))
        self.assertNotIn("UserWarning", (runs / "bridge.log").read_text(encoding="utf-8"))
        self.assertIn("仅按存档复算", (runs / "bridge.log").read_text(encoding="utf-8"))

    def test_full_rejects_reused_run(self):
        runs = self.dest / "runs"
        old = runs / "bridge/20000101-000000-000000"
        old.mkdir(parents=True)
        write_json(old / "result.json", {"status": "通过"})
        script = self.dest / "pytorch_bridge/check.py"
        script.parent.mkdir()
        script.write_text(f"print('本轮目录', {str(old)!r})", encoding="utf-8")
        with patch.object(check_all, "ROOT", self.dest), patch.object(check_all, "RUNS", runs):
            ok, _ = check_all.bridge(sys.executable, runs)
        self.assertFalse(ok)
        self.assertIn("未取得新存档", (runs / "bridge.log").read_text(encoding="utf-8"))

    def test_nonzero_after_printing_success(self):
        cmd = [sys.executable, "-c", "print('PASS'); raise SystemExit(7)"]
        with self.assertRaisesRegex(ValueError, "退出码 7"):
            execute(self.dest, "model", cmd, "abc")
        self.assertEqual(load(self.dest / "model.exit.json")["exit"], 7)
        self.assertIn(b"PASS", (self.dest / "model.log").read_bytes())
        with self.assertRaisesRegex(ValueError, "未成功执行"):
            process_checks(self.dest, {"model": cmd}, "abc")

    def test_wrong_plan_and_changed_log(self):
        cmd = [sys.executable, "-c", "print('sample')"]
        execute(self.dest, "model", cmd, "abc")
        with self.assertRaisesRegex(ValueError, "计划"):
            process_checks(self.dest, {"model": cmd}, "def")
        write_json(self.dest / "plan.json", {})
        (self.dest / "SHA256SUMS").write_bytes(seal(self.dest))
        (self.dest / "model.log").write_bytes(b"edited")
        with self.assertRaisesRegex(ValueError, "修改"):
            checked_archive(self.dest)

    def test_failed_run_never_passes(self):
        write_json(self.dest / "failure.json", {"status": "失败"})
        write_json(self.dest / "result.json", {"status": "通过"})
        (self.dest / "SHA256SUMS").write_bytes(seal(self.dest))
        with self.assertRaisesRegex(ValueError, "运行已失败"):
            checked_archive(self.dest)


if __name__ == "__main__":
    unittest.main(verbosity=2)
