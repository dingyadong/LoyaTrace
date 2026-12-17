"""v0.02.1 回归。使用独立进程、空登记目录和真实实验收据。"""
from importlib.util import find_spec
import os
from pathlib import PureWindowsPath
import shutil
import subprocess
import sys
import unittest

from tests.test_v002 import BASE, ROOT, command, project
from pytorch_bridge.evidence import manifest_bytes, seal, sums
from tools.claim_evidence import replay
from verify import Rejected, load, sha, write_json


def isolated(root, *args, expected=4):
    cmd = [sys.executable, "-B", "-S", "-X", "utf8", "loyatrace.py", *map(str, args)]
    proc = subprocess.run(cmd, cwd=root, capture_output=True, encoding="utf8", timeout=120,
                          env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONPATH=""))
    text = proc.stdout + proc.stderr
    with (root / "isolated.log").open("a", encoding="utf8") as log:
        log.write(f"{args} -> {proc.returncode}\n{text}\n")
    if proc.returncode != expected or "Traceback" in text:
        raise AssertionError(text)
    return text


class TextEvidence(unittest.TestCase):
    def setUp(self):
        self.data = dict(model={"name": "LlamaForCausalLM"}, device="cuda")
        self.values = {"fp32": {"baseline.correct": 3, "promote.correct": 3,
                                 "baseline.total": 6, "promote.total": 6,
                                 "baseline.accuracy": .5, "promote.accuracy": .5,
                                 "bounds.max_ceiling": .75, "bounds.min_lower": .25}}

    def problems(self, text):
        from tools.claim_text import inspect_quote
        checks, issues = inspect_quote(text, self.values, self.data)
        return [i["reason"] for i in issues]

    def test_misquoted_3_to_6(self):
        for quote in ("本次 6 道题中，fp32 干预前答对 3 道，干预后答对 6 道。",
                      "答对数从 3 变为 6。", "FP32: 3 -> 6", "Correct answers rose from 3 to 6.",
                      "干预后答对了 6/6。", "3 → 6"):
            with self.subTest(quote=quote):
                self.assertIn("复算 3", str(self.problems(quote)))

    def test_scope_rates_direction_and_bounds(self):
        for phrase in ("本次共 8 题", "fp16 答对数从 3 变为 3", "干预后准确率为 100%",
                       "准确率由 50% 提高到 70%", "accuracy increased", "答对数降低了",
                       "模型为 DemoModel", "CPU 上答对 3 题", "全部模型都适用",
                       "份额上界为 0.85", "份额下界为 0.5", "baseline.correct = 6"):
            with self.subTest(phrase=phrase):
                self.assertTrue(self.problems(phrase))

    def test_consistent_and_decimal(self):
        for quote in ("本次 6 道题中，fp32 干预前答对 3 道，干预后答对 3 道。",
                      "FP32 3/6 → 3/6", "准确率从 50% 变为 50%", "答对数不变",
                      "份额上界为0.75", "模型为 LlamaForCausalLM", "FP32: 3 -> 3"):
            with self.subTest(quote=quote):
                self.assertFalse(self.problems(quote))

    def test_sentence_split(self):
        from tools.claim_text import multiple_sentences
        for text in ("A. B! C?", "Yes! No.", "A; B", "A。其他", "Foo? More", "It rose. It fell."):
            self.assertTrue(multiple_sentences(text), text)
        for text in ("The value is 0.5.", "v0.02.1", "Demo.Goal.main", "数值为 1.23。", "Done!"):
            self.assertFalse(multiple_sentences(text), text)

    def test_full_requires_confined_directory(self):
        with self.assertRaisesRegex(Rejected, "runs/full"):
            replay({}, dict(kind="full", directory="runs/bridge/20000101-000000-000000"))

    def test_bound_conflict_reaches_claim_report(self):
        from pytorch_bridge.diagnose import BoundConflict, bounds, share
        from tools.claim_evidence import problem
        # 分数和 Softmax 各自的偏差都在容差内，合成后的实测份额仍可能越过余弦上界。
        w = share(1, 2.00002) + .0000195
        row = dict(scores=[1.00001, -1.00001], weights=[w, 1 - w], visible=[0, 1],
                   keys=[[1], [-1]], query_vector=[1])
        with self.assertRaises(BoundConflict) as failure:
            bounds(row, dict(target=0, required=.5, scoring="cosine", gain=1), "fp32")
        self.assertIn("证据冲突", problem(failure.exception)["reason"])
        self.assertIn("高于余弦份额上界", str(failure.exception))

    def test_deps_no_packages(self):
        dest = project("deps_empty")
        msg = isolated(dest, "deps", expected=1)
        self.assertIn("transformers 未安装", msg)
        self.assertIn("deps --install", msg)
        self.assertIn("PyTorch", isolated(dest, "deps", "--install", expected=2))

    def test_workers_argument(self):
        dest = project("worker_limit")
        command(dest, "check", "--workers", "0", code=2)
        self.assertIn("--workers", command(dest, "check", "--help"))


if find_spec("torch") and find_spec("numpy"):
    class Remote(unittest.TestCase):
        @classmethod
        def setUpClass(cls):
            cls.producer = project("sender")
            command(cls.producer, "run", "case.json", "--dtypes", "fp32")
            cls.source = next((cls.producer / "runs/bridge").iterdir())
            cls.digest = sha((cls.source / "SHA256SUMS").read_bytes())

        def setUp(self):
            self.dest = BASE / self._testMethodName
            for d in ("tools", "pytorch_bridge"):
                shutil.copytree(self.producer / d, self.dest / d)
            for file in ("verify.py", "loyatrace.py", "check_all.py", "VERSION"):
                shutil.copyfile(self.producer / file, self.dest / file)
            (self.dest / "pytorch_bridge/question.json").unlink()
            self.run_dir = self.dest / "received" / self.source.name
            shutil.copytree(self.source, self.run_dir)

        def packet(self):
            return sorted((self.dest / "runs/claims").glob("*/result.json"))[-1].parent

        def test_remote_no_torch_registry_or_original_paths(self):
            args = ("review", "--from-run", self.run_dir)
            self.assertIn("复算答对数 2 → 0", isolated(self.dest, *args))
            status = load(self.packet() / "result.json")
            self.assertFalse(status["claims"][0]["citable"])
            self.assertEqual(status["execution"]["receipt_trust"], "未核对外部指纹")
            isolated(self.dest, *args, "--receipt-sha256", self.digest)
            packet = self.packet()
            status = load(packet / "result.json")
            self.assertEqual(status["execution"]["receipt_trust"], "外部指纹一致")
            self.assertEqual(status["claims"][0]["verdict"], "待独立复核")
            self.assertFalse((self.dest / "registry.json").exists())
            self.assertFalse((self.dest / "runs/claims/specs").exists())
            isolated(self.dest, "review", "--packet", packet, "--receipt-sha256", self.digest)
            self.assertIn("指纹", isolated(self.dest, *args, "--receipt-sha256", "a"*64, expected=1))

        def test_conflicting_quote_and_correct_numbers(self):
            args = ("review", "--from-run", self.run_dir, "--before", 2, "--after", 0)
            isolated(self.dest, *args, "--quote", "干预前答对 2 道，干预后答对 2 道。", expected=1)
            row = load(self.packet() / "result.json")["claims"][0]
            self.assertFalse(row["citable"])
            self.assertEqual(row["verdict"], "结论与证据不符")
            self.assertEqual(row["metrics"]["fp32"]["promote.correct"]["delta"], 0)
            self.assertEqual(row["autofill"], ["prediction"])
            self.assertIn("复算 0", str(row["issues"]))
            isolated(self.dest, *args, "--quote", "A. B! C?", expected=1)

        def test_resealed_question_change(self):
            q = self.run_dir / "source/pytorch_bridge/question.json"
            q.write_bytes(q.read_bytes() + b" ")
            (self.run_dir / "SHA256SUMS").write_bytes(seal(self.run_dir))
            self.assertIn("源码副本", isolated(self.dest, "review", "--from-run", self.run_dir, expected=1))

        def test_opinion_transfers_but_receipt_is_independent(self):
            from tests.test_claims import opinion_fixture
            command(self.producer, "review", "--from-run", self.source, code=4)
            original = sorted((self.producer / "runs/claims").glob("*/submission.json"))[-1]
            shutil.copyfile(original.with_name("spec.json"), self.producer / "spec.json")
            note = opinion_fixture(self.producer, load(original))
            path = self.dest / "TEST_ONLY.json"
            write_json(path, note)
            isolated(self.dest, "review", "--from-run", self.run_dir)
            packet = self.packet()
            args = ("review", "--packet", packet, "--opinion", path, "--trusted-sha256", sha(path.read_bytes()))
            isolated(self.dest, *args)
            row = load(self.packet() / "result.json")["claims"][0]
            self.assertEqual(row["review"], "独立意见一致")
            self.assertFalse(row["citable"])
            isolated(self.dest, *args, "--receipt-sha256", self.digest, expected=0)
            self.assertTrue(load(self.packet() / "result.json")["claims"][0]["citable"])
            isolated(self.dest, *args, "--receipt-sha256", "1"*64, expected=1)

        def test_legacy_order_and_duplicate_receipt(self):
            receipt = self.run_dir / "SHA256SUMS"
            old = manifest_bytes(sums(self.run_dir), PureWindowsPath)
            receipt.write_bytes(old)
            isolated(self.dest, "audit", self.run_dir, "--trusted-sha256", sha(old), expected=0)
            receipt.write_bytes(old + old.splitlines(keepends=True)[0])
            isolated(self.dest, "audit", self.run_dir, expected=1)

        def test_replaced_anchor_prevents_approval(self):
            anchors = self.dest / "runs/receipts"
            anchors.mkdir(parents=True)
            (anchors / (self.source.name + ".sha256")).write_text("b"*64, encoding="ascii")
            isolated(self.dest, "review", "--from-run", self.run_dir, "--receipt-sha256", self.digest, expected=1)
            status = load(self.packet() / "result.json")
            self.assertTrue(status["execution"]["recomputed"])
            self.assertFalse(status["claims"][0]["citable"])
            self.assertIn("与本机执行时另存的收据指纹不同", str(status["claims"][0]["issues"]))

        def test_current_missing_torch_is_not_archive_failure(self):
            msg = isolated(self.dest, "audit", self.run_dir, "--current", expected=1)
            self.assertIn("历史复算已完成", msg)
            self.assertIn("当前环境或本地输入核对失败", msg)

        def test_joint_questions_and_answers_without_lean(self):
            root = project("multi_sender")
            command(root, "run", "--questions", ROOT / "examples/joint-questions.json", "--dtypes", "fp32")
            folder = next((root / "runs/bridge").iterdir())
            incoming = self.dest / "received" / "异机 副本"
            shutil.copytree(folder, incoming)
            args = ("review", "--from-run", incoming)
            isolated(self.dest, *args)
            self.assertEqual(set(load(self.packet() / "answers.json")), {"counts", "sum"})
            digest = sha((folder / "SHA256SUMS").read_bytes())
            answers = ROOT / "examples/joint-answers.json"
            isolated(self.dest, *args, "--answers", answers, "--receipt-sha256", digest)
            status = load(self.packet() / "result.json")
            a, b = status["claims"]
            self.assertEqual([r["verdict"] for r in (a, b)], ["待独立复核"]*2)
            proof = b["formulas"]["Demo.Goal.main"]
            self.assertTrue((self.dest / proof["report"]).is_file())
            self.assertFalse((self.dest / "studies").exists())
            self.assertEqual(proof["receipt_sha256"], status["execution"]["proofs"]["Demo"]["receipt_sha256"])
            partial = self.dest / "partial.json"
            write_json(partial, {"counts": load(answers)["counts"]})
            isolated(self.dest, *args, "--answers", partial, "--receipt-sha256", digest)
            self.assertEqual(load(self.packet() / "result.json")["claims"][1]["coverage"], "未覆盖")
            path = incoming / "proofs/Demo/Proof.lean"
            path.write_bytes(path.read_bytes() + b" ")
            (incoming / "SHA256SUMS").write_bytes(seal(incoming))
            self.assertIn("证明源码", isolated(self.dest, *args, "--answers", answers, expected=1))
