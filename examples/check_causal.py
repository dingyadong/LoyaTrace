"""仅作隔离回归测试。对每个 2×2 实数分数矩阵，因果掩码使第 0 行第 1 列权重为零。"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify import COMMON, ROOT, Rejected, certify, require, write_json
from torchlean_deps import checked_library


SPEC = """import Framework
import TorchLean.NN.Attention.CausalMask

open TorchLean

def Goal.main : Prop := ∀ scores : Tensor ℝ [2, 2],
  Tensor.get2 (Softmax.innermost scores (some (Attention.causalMask 2 2 0))) 0 1 = 0
"""
GOOD = """import Spec

theorem Answer.main : Goal.main := by
  intro scores
  exact TorchLean.Softmax.innermost_causalMask_eq_zero scores 0 1 (by decide)
"""
WRONG = "import Spec\ntheorem Answer.main : True := True.intro\n"


def main(folder):
    files = {key: (ROOT / key).read_bytes() for key in (*COMMON, "torchlean.lock.json")}
    files["Spec.lean"] = SPEC.encode()
    info = {"goals": {"main": "对所有二阶实数分数矩阵，掩码使首行未来键权重为零"}}
    for name, proof in (("correct", GOOD), ("wrong", WRONG)):
        dest = folder / name
        dest.mkdir(parents=True)
        files["Proof.lean"] = proof.encode()
        try:
            result = certify(files, info, dest, sys.stdout)
        except Rejected as exc:
            if name != "wrong" or "statement mismatch: Answer.main must have type exactly Goal.main" not in str(exc):
                raise
            print("已按预期拒绝用 True 替换原命题")
        else:
            require(name == "correct", "错误命题意外通过")
            write_json(dest / "audit.json", result)
    checked_library(files)
    print("TorchLean 因果掩码正反例通过")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main(Path(sys.argv[1]) / "mask")
