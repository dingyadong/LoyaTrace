"""演示正确的读数与被改写的原句如何得到不同结果。"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pytorch_bridge.check import parser, request_from, run
from tools.quick_review import from_run
from verify import ROOT, require


def main():
    request = request_from(parser().parse_args([str(ROOT / "examples/demo.json")]))
    folder = run(request)
    good = from_run(folder, 2, 0, "本次 2 道题中，答对数从 2 变为 0。")
    require(good == 4, f"正确读数应待独立复核，实际退出码 {good}")
    bad = from_run(folder, 2, 0, "本次 2 道题中，答对数从 2 变为 2。")
    require(bad == 1, f"原句错误应被拒绝，实际退出码 {bad}")
    print("两份回答填写了相同的数字。第一份待独立复核，第二份因原句与实测不符被拒绝。")


if __name__ == "__main__":
    main()
