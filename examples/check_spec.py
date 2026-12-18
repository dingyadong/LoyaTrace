"""用同一实现核对正确规范和故意改错缩放的规范。只在本轮新目录留存记录。"""
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify import ROOT, RUNS, load, require, sha, write_json
from tools.model_replay import archive


def run(factory, *args):
    cmd = [sys.executable, "-B", "-X", "utf8", "loyatrace.py", "model", factory, *map(str, args)]
    print(subprocess.list2cmdline(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, encoding="utf8")
    print(proc.stdout, flush=True)
    return proc


def main(folder):
    folder.mkdir(parents=True)
    for label in ("correct", "wrong_scale", "gated"):
        name = "gated" if label == "gated" else "block"
        factory = f"examples/model_{name}.py"
        spec = load(ROOT / f"examples/{name}.spec.json")
        if label == "wrong_scale":
            attention, = (row for row in spec["nodes"] if row[1] == "attention")
            require(attention[-1] == .5, "示例基准已变更")
            attention[-1] = 1
        source = folder / (label + ".spec.json")
        contract = folder / (label + ".contract.json")
        write_json(source, spec)
        require(run(factory, "--lock", contract, "--spec", source).returncode == 0, "锁定失败")
        prior = set((RUNS / "research").iterdir())
        pin = sha(contract.read_bytes())
        proc = run(factory, "--against", contract, "--sha256", pin)
        path = Path(proc.stdout.splitlines()[0].removeprefix("模型检查 "))
        require(path.parent == RUNS / "research" and path not in prior, "缺本轮新记录")
        result = load(path / "result.json")
        require(result["contract_sha256"] == pin and load(path / "graph.json")["math_spec"] == spec,
                "复核未绑定本轮独立规范")
        rows = result["tests"]
        require(len(rows) == 7 and all(any(x["node"] == "eager/independent" for x in row["checks"])
                                       for row in rows), "独立数值对照不全")
        lean = result["lean"]
        if label != "wrong_scale":
            require(proc.returncode == 0 and not result["gaps"] and not result["counterexamples"] and
                    len(result["steps"]) == 2 and lean["audit"] and "independent" in lean["levels"] and
                    set(load(ROOT / "tools/operators/study.json")["goals"]) <= lean["levels"].keys(),
                    "正例的 Lean 证明或模型对照没有通过")
        else:
            log = (path / "lean.log").read_text(encoding="utf8")
            require(proc.returncode == 1 and lean.get("error") and not lean.get("audit") and
                    "Proof.lean" in log and "unsolved goals" in log and
                    any(v["node"] == "eager/independent" for v in result["counterexamples"]),
                    "须同时观测到错误缩放的数值反例和证明失败")
        replayed, _ = archive(path, sha((path / "manifest.json").read_bytes()))
        require(replayed["level"] == result["level"], "异机复核丢失模型判定")
        if label == "gated":
            levels = lean["levels"]
            require("反例" in levels["sigmoidMass"] and "等价" not in levels["sigmoidRange"]
                    and "等价" not in levels["futureZero"], "不能将反例或局部性质标成等价性")
        print(label, "符合预期", path, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
