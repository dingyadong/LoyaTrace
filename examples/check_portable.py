"""在独立目录、禁用 site 的解释器下复核真实存档。只改新建的副本。"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def verify(test, message):
    if not test:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path, help="全新复核目录")
    parser.add_argument("run", type=Path, help="有预测判据的单项实验目录")
    parser.add_argument("--receipt-sha256", required=True)
    parser.add_argument("--linked", nargs=2, metavar=("REPORT", "SHA256"), help="绑定此实验的模型报告与独立摘要")
    parser.add_argument("--model", nargs=2, action="append", default=[], metavar=("REPORT", "SHA256"))
    args = parser.parse_args()
    dest = args.dest.resolve()
    verify(sys.flags.no_site and all(importlib.util.find_spec(k) is None for k in ("torch", "numpy", "transformers")),
           "请使用干净的 Python -I -S -B 环境")
    verify(digest(args.run / "SHA256SUMS") == args.receipt_sha256, "实验收据不符")
    dest.mkdir(parents=True)
    for name in ("loyatrace.py", "check_all.py", "verify.py", "VERSION"):
        shutil.copyfile(ROOT / name, dest / name)
    for name in ("tools", "pytorch_bridge"):
        shutil.copytree(ROOT / name, dest / name, ignore=shutil.ignore_patterns("__pycache__"))
    env = dict(os.environ, PATH=str(Path(sys.executable).parent), PYTHONPATH="", CUDA_VISIBLE_DEVICES="")
    verify(not shutil.which("lean", path=env["PATH"]) and not (dest / "registry.json").exists(), "隔离失败")
    print(sys.version, dest, flush=True)

    def call(label, cmd, expected):
        proc = subprocess.run([sys.executable, "-S", "-B", "-X", "utf8", "loyatrace.py", *cmd], cwd=dest, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf8")
        log = dict(python=sys.version, args=proc.args, exit=proc.returncode, expected=expected,
                   stdout=proc.stdout, stderr=proc.stderr)
        (dest / (label + ".json")).write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf8")
        print(label, proc.returncode, flush=True)
        verify(proc.returncode == expected and "Traceback" not in proc.stderr, str(log))
        return proc.stdout + proc.stderr

    shutil.copytree(args.run, dest / "incoming" / "实验 data")
    review = ["review", "--from-run", "incoming/实验 data", "--receipt-sha256", args.receipt_sha256]
    call("review", review, 4)
    for i, (path, sha256) in enumerate(([args.linked] if args.linked else []) + args.model):
        verify(digest(Path(path) / "manifest.json") == sha256, "原报告摘要不符")
        local = f"incoming/模型 {i}"
        copy = dest / local
        shutil.copytree(path, copy)
        result = read(copy / "result.json")
        expected = {"有限测试暂未发现差异": 0, "已发现不一致": 1, "暂时无法验证": 4}[result["level"]]
        replay = ["model", "replay", local, "--sha256", sha256]
        message = "清单和已存读数复算一致" if "tests" in result else "清单与中止记录一致"
        verify(message in call(f"replay-{i}", replay, expected), "未完成存档复核")
        verify("独立摘要不符" in call(f"wrong-digest-{i}", replay[:-1] + ["0" * 64], 1), "未拒绝错误摘要")
        if i == 0 and args.linked:
            cmd = review + ["--model-report", local, "--model-sha256", sha256]
            call("linked", cmd, 1 if expected == 1 else 4)
            last = read(sorted((dest / "runs/claims").glob("*/result.json"))[-1])
            verify(last["execution"]["recomputed"] and last["model"]["level"] == result["level"] and
                   last["model"]["counterexamples"] == result["counterexamples"] and
                   not any(c["citable"] for c in last["claims"]), "联审丢失证据或改变判定")
        target = copy / ("graph.json" if (copy / "graph.json").is_file() else "factory.py.txt")
        original = target.read_bytes()
        try:
            target.write_bytes(original + b" ")
            verify("改动" in call(f"tamper-{i}", replay, 1), "未拒绝篡改")
        finally:
            target.write_bytes(original)
    print("离线复核流程符合预期，未执行模型、Lean 或原机器硬件检查。")


if __name__ == "__main__":
    main()
