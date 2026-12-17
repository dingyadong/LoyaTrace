"""只测全套复核的归属判定。在独立目录用真实 Lean 检查制造交错运行。"""
import datetime
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from verify import COMMON, fingerprint, write_json

# 测试副本里用此任务代替登记核对，确保第二份存档产生在本轮检查与最终汇总之间。
OTHER = """
from pathlib import Path
import shutil
import subprocess
import sys
import time

end = time.monotonic() + 90
while not list(Path('runs/check/Alpha').glob('*/SHA256SUMS')):
    if time.monotonic() >= end:
        raise TimeoutError('未等到本轮 Alpha 的存档')
    time.sleep(0.1)

def cli(*args):
    subprocess.run([sys.executable, '-X', 'utf8', 'verify.py', *args], check=True)

case = Path.cwd().name
if case == 'added':
    shutil.copytree('studies/Alpha', 'studies/Beta')
    cli('pin', 'Beta')
    cli('check', 'Beta')
else:
    if case == 'changed':
        with Path('studies/Alpha/Proof.lean').open('a', encoding='utf-8') as f:
            f.write('-- 后续修改')
    if case == 'damaged':
        next(Path('runs/check/Alpha').glob('*/报告.md')).write_bytes(b'error')
    if case == 'rejected':
        p = Path('studies/Alpha/Proof.lean')
        p.write_bytes(p.read_bytes().replace(b'by done', b'by unfold Goal.main; decide'))
    cli('check', 'Alpha')
"""

SCOPE = """
import unittest
from verify import registry, fingerprint, snapshot

class Scope(unittest.TestCase):
    def test_alpha(self):
        self.assertEqual(registry()['Alpha'], fingerprint(snapshot('Alpha')))
"""


class Full(unittest.TestCase):
    def check_batch(self, case, code):
        work = ROOT / "runs/tests" / datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f") / case
        print(f"全套归属测试 {work}", flush=True)
        study = work / "studies/Alpha"
        study.mkdir(parents=True)
        for f in (*COMMON, "check_all.py"):
            shutil.copyfile(ROOT / f, work / f)
        write_json(study / "study.json", {"title": "相加", "scope": "自然数", "goals": {"main": "2+2=4"}})
        (study / "Spec.lean").write_text("import Framework\ndef Goal.main : Prop := 2 + 2 = 4\n")
        proof = "done" if case == "rejected" else "unfold Goal.main; decide"
        (study / "Proof.lean").write_text("import Spec\ntheorem Answer.main : Goal.main := by " + proof + "\n")
        files = {p.name: p.read_bytes() for p in study.iterdir()}
        files.update({f: (work / f).read_bytes() for f in COMMON})
        write_json(work / "registry.json", {"Alpha": fingerprint(files)})
        (work / "tools").mkdir()
        (work / "tools/check_registry.py").write_text(OTHER, encoding="utf-8")
        (work / "tests").mkdir()
        (work / "tests/test_scope.py").write_text(SCOPE, encoding="utf-8")
        with (work / "console.log").open("wb") as log:
            proc = subprocess.run([sys.executable, "-X", "utf8", "check_all.py"], cwd=work,
                                  stdout=log, stderr=subprocess.STDOUT, timeout=240)
        report = (work / "最新复核.md").read_text(encoding="utf-8")
        batch = next((work / "runs/full").iterdir())
        self.assertIn("| 登记指纹与源码核对 | 通过 |", report, report)
        self.assertIn("| 结束时核对源码与存档 | 通过 |", report, report)
        self.assertEqual(proc.returncode, code, report)
        receipts = sorted((work / "runs/check").glob("*/*/result.json"))
        self.assertEqual(len(receipts), 2)
        self.assertIn(receipts[0].parent.name, report)
        self.assertNotIn(receipts[1].parent.name, report)
        self.assertIn(receipts[0].parent.name, (batch / "proof.log").read_text(encoding="utf-8"))
        saved = (batch / "summary.md").read_text(encoding="utf-8")
        self.assertEqual(saved.replace("](../../../", "]("), report)
        return report

    def test_added(self):
        self.assertIn("新增 Beta", self.check_batch("added", 1))

    def test_changed(self):
        self.assertIn("记录已过期", self.check_batch("changed", 1))

    def test_damaged(self):
        self.assertIn("存档不一致", self.check_batch("damaged", 1))

    def test_identical(self):
        report = self.check_batch("identical", 0)
        self.assertIn("全套复核通过", report)
        self.assertIn("本轮未指定 --pytorch，不包含 PyTorch 实验", report)
        self.assertIn("未审核 AI 回答", report)

    def test_rejected(self):
        self.assertIn("拒绝", self.check_batch("rejected", 1))


if __name__ == "__main__":
    unittest.main()
