"""为 LoyaTrace 创建本地登记表。可选演示只在本机生成。"""
import argparse
import subprocess
import sys

from verify import REGISTRY, ROOT, SOURCES, STUDIES, Rejected, confirm_version, environment, pin, write_json


def demo():
    study = STUDIES / "Demo"
    folder = ROOT / "work/demo"
    if study.exists() or folder.exists():
        raise SystemExit("演示目录已存在，未覆盖。可以直接运行 python verify.py check Demo")
    study.mkdir(parents=True)
    write_json(study / "study.json", dict(title="自然数加零", scope="任意自然数，含零",
                                          goals=dict(main="对任意自然数 n，n + 0 = n")))
    (study / "Spec.lean").write_bytes(
        "import Framework\n\ndef Goal.main : Prop := ∀ n : Nat, n + 0 = n\n".encode())
    (study / "Proof.lean").write_bytes(
        b"import Spec\n\ntheorem Answer.main : Goal.main := by\n  intro n\n  rfl\n")
    pin("Demo", None)

    # 手工构造的单位映射只用于演示 Hook、干预与复算。
    folder.mkdir(parents=True)
    eye = [[1, 0], [0, 1]]
    write_json(folder / "model.json", {"block.qkv.weight": eye * 3, "block.proj.weight": eye})
    write_json(folder / "samples.json", [
        dict(id="a", x=[[1, 0], [-2, 0], [0, 1]], label=1),
        dict(id="b", x=[[-1, 0], [2, 0], [0, 1]], label=0),
    ])
    print("已生成独立示例。用 python verify.py check Demo 检查证明。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="额外创建一个数学示例和一组合成输入")
    parser.add_argument("--lean", help="仅限首次初始化，显式选择已安装的 Lean，如 4.37.0-rc2")
    args = parser.parse_args()
    if args.lean:
        if REGISTRY.exists() or SOURCES.exists() or any(STUDIES.glob("*/study.json")):
            parser.error("仅首次初始化可指定版本，已有课题请使用 migrate")
        data = f"leanprover/lean4:v{args.lean}\n".encode()
        try:
            lean, env, expected = environment({"lean-toolchain": data, "Spec.lean": b""}, sys.stdout)
            version = subprocess.check_output([str(lean), "--version"], env=env, text=True, timeout=30).strip()
            confirm_version(version, expected)
        except (Rejected, OSError, subprocess.SubprocessError) as exc:
            parser.error(str(exc))
        (ROOT / "lean-toolchain").write_bytes(data)
        print("已选用", version, "。仅核对编译器，使用 Mathlib 或 TorchLean 需要匹配的依赖。")
    for path in (REGISTRY, SOURCES):
        if not path.exists():
            with path.open("x", encoding="utf-8") as f:
                f.write("{}\n")
            print("已创建", path.name)
    if args.demo:
        demo()


if __name__ == "__main__":
    main()
