"""从源码复核所有登记课题、核对登记指纹并运行测试。"""
from concurrent.futures import ThreadPoolExecutor
import argparse
from contextlib import nullcontext
import datetime
from pathlib import Path
import re
import subprocess
import sys

from verify import (ROOT, RUNS, Rejected, decode, fingerprint, hashes, load, manifest, metadata,
                    registry, registration_lock, require, sha, snapshot, write_json)


def worker_count(value):
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("并发数须为正整数")
    return count


def run(args, log=subprocess.PIPE, errors=subprocess.PIPE, python=sys.executable):
    return subprocess.run([python, "-X", "utf8", *args], cwd=ROOT, stdout=log, stderr=errors)


def run_step(path, args, python=sys.executable):
    print(f"正在复核　{path.relative_to(ROOT)}", flush=True)
    with path.open("wb") as log, path.with_suffix(".stderr").open("wb") as err:
        return run(args, log, err, python).returncode


def formal_record(folder, name, pin):
    """只读指定的 check 存档。复用相同的内核输出、源码和清单核对。"""
    require(folder.parent == RUNS / "check" / name and
            re.fullmatch(r"[0-9]{8}-[0-9]{6}-[0-9]{6}", folder.name), "必须引用指定课题的正式 check 存档")
    return verified_proof(folder, name, pin, snapshot(name))


def verified_proof(folder, name, pin, files):
    """比对给定的源码、登记指纹、内核输出与收据，不运行存档中的程序。"""
    saved = hashes({f: (folder / f).read_bytes() for f in files})
    require(manifest(folder, saved) == (folder / "SHA256SUMS").read_bytes(), "存档不一致")
    record = load(folder / "result.json")
    require(record["name"] == name and record["sha256"] == saved, "存档不一致")
    require(record["pin"] == pin == fingerprint(files) and saved == hashes(files), "记录已过期")
    require(record["status"] == "通过", "本轮结果未通过")
    audit = record["audit"]
    goals = list(metadata(files["study.json"])["goals"])
    require([g["id"] for g in audit["goals"]] == goals, "命题清单不一致")
    for item in [audit, *audit["goals"]]:
        extra = set(item["axioms"]) - {"propext", "Quot.sound", "Classical.choice"}
        require(not extra, f"含未经允许的公理 {sorted(extra)}")
    last = (folder / "check.log").read_bytes().splitlines()[-1]
    require(decode(last) == {k: v for k, v in audit.items() if k != "version"}, "公理或公式与内核日志不一致")
    return record


def evidence(name, pin, proc):
    # 每个进程只检查一题。首行在加载证明前发出，后续报错中也可能有相似的文本。
    first = proc.stdout.partition(b"\n")[0].decode("utf-8", errors="replace").rstrip("\r")
    found = re.fullmatch(rf"正在检查 {name}　runs[\\/]check[\\/]{name}[\\/]([0-9]{{8}}-[0-9]{{6}}-[0-9]{{6}})", first)
    if not found:
        return False, f"{name}　未取得本轮存档路径，退出码 {proc.returncode}。"
    folder = RUNS / "check" / name / found[1]
    path = folder.relative_to(ROOT).as_posix()
    try:
        require(proc.returncode == 0, f"拒绝，退出码 {proc.returncode}")
        goals = formal_record(folder, name, pin)["audit"]["goals"]
    except (Rejected, OSError, ValueError, KeyError, IndexError, TypeError) as err:
        label = f"[{name}]({path}/check.log)" if (folder / "check.log").is_file() else name
        return False, f"{label}　{err}。"
    return True, f"[{name}]({path}/报告.md)　通过，内核核验 {len(goals)} 条命题。"


def inputs(pins):
    files = {p for pattern in ("*.py", "*.lean", "*.json", "lean-toolchain", "tests/*.py",
                               "tools/*.py", "tools/operators/*.lean", "tools/operators/study.json", "pytorch_bridge/*.py", "pytorch_bridge/*.json",
                               "examples/*.py", "examples/*.json", "requirements*.txt", "lakefile.toml", "studies/*/题意.json",
                               "studies/*/environment.lock.json", "pytorch_bridge/adapters/*.py",
                               "pytorch_bridge/adapters/*.json", "VERSION", "examples/*.yaml",
                               "loyatrace", "loyatrace.cmd")
             for p in ROOT.glob(pattern)}
    for name in pins:
        files.update((ROOT / "studies" / name).glob("*.lean"))
        files.add(ROOT / "studies" / name / "study.json")
    return {p.relative_to(ROOT).as_posix(): sha(p.read_bytes()) for p in sorted(files)}


def bridge(python, folder, claims_spec=None, config=None):
    """只接收本轮启动的进程返回的目录，再独立复算其全部收据。"""
    cmd = [python, "-B", "-X", "utf8", "pytorch_bridge/check.py"]
    # 清单只在运行前提交。复算只认该轮存档内的计划。
    experiment = [*cmd, "--claims-spec", str(claims_spec)] if claims_spec else cmd
    if config:
        experiment = [*experiment, str(config)]
    path = folder / "bridge.log"
    print(f"正在复核　{path.relative_to(ROOT)}", flush=True)
    try:
        with path.open("wb") as log, path.with_suffix(".stderr").open("wb") as err:
            started = set((RUNS / "bridge").glob("*"))
            proc = subprocess.run(experiment, cwd=ROOT, stdout=log, stderr=err)
        require(proc.returncode == 0, f"对接进程退出码 {proc.returncode}")
        with path.open(encoding="utf-8") as log:
            first = log.readline().rstrip("\r\n")
        label, _, dest = first.partition(" ")
        target = Path(dest)
        require(label == "本轮目录" and target.parent == RUNS / "bridge" and target not in started
                and re.fullmatch(r"[0-9]{8}-[0-9]{6}-[0-9]{6}", target.name), "未取得新存档")
        with path.open("ab") as log, path.with_suffix(".stderr").open("ab") as err:
            replay = subprocess.run([*cmd, "--audit", dest], cwd=ROOT, stdout=log, stderr=err)
        require(replay.returncode == 0, f"对接存档复算退出码 {replay.returncode}")
        return True, f"[通过]({target.relative_to(ROOT).as_posix()}/报告.md)"
    except (OSError, Rejected, IndexError, ValueError) as err:
        with path.open("a", encoding="utf-8") as log:
            log.write(f"\n未通过　{err}\n")
        return False, "未通过"


def main(frozen=False, pytorch=None, claims_spec=None, experiment=None, torchlean=False, workers=4):
    start = datetime.datetime.now().astimezone()
    folder = RUNS / "full" / start.strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True)
    latest = ROOT / "最新复核.md"
    latest.write_text(f"# 本轮尚未完成\n\n开始于 {start.isoformat()}。\n", encoding="utf-8")
    pins = registry()
    write_json(folder / "registry.json", pins)
    initial = inputs(pins)
    if experiment:
        initial["experiment_config"] = sha(experiment.read_bytes())
        (folder / "experiment.config").write_bytes(experiment.read_bytes())
    write_json(folder / "inputs.json", initial)
    proof = folder / "proof.log"
    print(f"正在复核　{len(pins)} 个登记课题　{proof.relative_to(ROOT)}", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        source = pool.submit(run_step, folder / "source.log", ["tools/check_registry.py"])
        tests = pool.submit(run_step, folder / "tests.log", ["-m", "unittest", "discover", "-s", "tests", "-v"])
        if torchlean:
            mask = pool.submit(run_step, folder / "torchlean.log", ["examples/check_causal.py", str(folder)])
        if pytorch:
            model = pool.submit(bridge, pytorch, folder, claims_spec, experiment)
        if torchlean and pytorch:
            formulas = pool.submit(run_step, folder / "formulas.log",
                                   ["examples/check_spec.py", str(folder / "formulas")], pytorch)
        jobs = {name: pool.submit(run, ["verify.py", "check", name]) for name in pins}
        with proof.open("wb") as log, proof.with_suffix(".stderr").open("wb") as err:
            for name, job in jobs.items():
                proc = job.result()
                log.write(proc.stdout)
                err.write(proc.stderr)
                log.flush()
                print(f"{name}　退出码 {proc.returncode}", flush=True)

    status = run_step(folder / "status.log", ["verify.py", "status"])
    results = [evidence(name, pins[name], job.result()) for name, job in jobs.items()]
    passed = bool(pins) and all(ok for ok, _ in results)
    lines = ["| 检查 | 结果 | 完整记录 |", "|---|---|---|"]
    base = folder.relative_to(ROOT).as_posix()
    lines.append(f"| 本轮登记课题与存档 | {sum(ok for ok, _ in results)}/{len(pins)} 通过 | [proof.log]({base}/proof.log) |")
    for tag, title, code in (
        ("source", "登记指纹与源码核对", source.result()),
        ("tests", "证明审计、候选表和工具测试", tests.result()),
        ("status", "结束时核对源码与存档", status),
    ):
        path = folder / (tag + ".log")
        output = path.read_text(encoding="utf-8", errors="replace")
        ok = code == 0
        if tag == "tests":
            # unittest 将用例与汇总写到标准错误。保留独立的程序输出。
            path = path.with_suffix(".stderr")
            output = path.read_text(encoding="utf-8", errors="replace")
            found = re.search(r"^Ran ([1-9][0-9]*) tests? in ", output, re.M)
            ok = ok and found is not None and output.rstrip().endswith("OK")
            if found:
                title += f"（{found[1]} 项）"
        result = "通过" if ok else f"未通过，退出码 {code}"
        if not ok:
            passed = False
            print(output[-2000:])
        lines.append(f"| {title} | {result} | [{path.name}]({base}/{path.name}) |")

    if torchlean:
        ok = mask.result() == 0
        passed = passed and ok
        lines.append(f"| TorchLean 因果掩码正反例 | {'通过' if ok else '未通过'} | [torchlean.log]({base}/torchlean.log) |")
    if torchlean and pytorch:
        ok = formulas.result() == 0
        passed = passed and ok
        lines.append(f"| 标准与门控注意力的独立规范、算子证明和错误缩放反例 | {'通过' if ok else '未通过'} | [formulas.log]({base}/formulas.log) |")
    if pytorch:
        ok, result = model.result()
        passed = passed and ok
        lines.append(f"| PyTorch 探针与干预、存档复算 | {result} | [bridge.log]({base}/bridge.log) |")
    lines += ["", f"最多并发 {workers} 个检查任务。标准错误单独保存。", "",
              " · ".join(f"[{p.name}]({base}/{p.name})" for p in sorted(folder.glob("*.stderr"))
                         if p.stat().st_size) + f" · [测试标准输出]({base}/tests.log)", ""]
    lines += ["", f"[开始时的登记表]({base}/registry.json) · [本次存档]({base}/summary.md)", ""]
    if not torchlean:
        lines += ["本轮未指定 --torchlean，没有额外运行因果掩码正反例。", ""]
    if not pytorch:
        lines += ["本轮未指定 --pytorch，不包含 PyTorch 实验。", ""]
    lines += ["本页只汇总执行检查。未审核 AI 回答或签发中文结论，逐条判定见 tools/claims.py 的独立报告。", ""]
    try:
        end = registry()
        changes = [f"新增 {n}" for n in end if n not in pins]
        changes += [f"移除 {n}" for n in pins if n not in end]
        changes += [f"换版 {n}" for n in pins if n in end and pins[n] != end[n]]
        require(pins, "登记表为空")
        require(not changes, "复核期间登记有变动，请重跑。" + "，".join(changes))
        final = inputs(pins)
        if experiment:
            final["experiment_config"] = sha(experiment.read_bytes())
        changed = sorted(k for k in initial.keys() | final.keys() if initial.get(k) != final.get(k))
        require(not changed, "复核期间输入有变动，请重跑。" + "，".join(changed))
        lines += [("本轮暂停登记写入。" if frozen else "") +
                  f"[复核输入指纹]({base}/inputs.json) 在开始和结束时一致。", ""]
    except (Rejected, OSError, ValueError) as err:
        lines.append(f"登记核对失败。{err}")
        passed = False
    lines += ["", "## 本轮证明", "", *("- " + msg for _, msg in results)]
    finish = datetime.datetime.now().astimezone()
    conclusion = "全套复核通过" if passed else "全套复核未通过"
    report = "\n".join([f"# {conclusion}", "", f"{start.isoformat(timespec='seconds')} 至 {finish.isoformat(timespec='seconds')}",
                        "", *lines, "", "只列本次直接运行的检查。结束时的状态还会查看其他进程的最新记录。"
                        "源文件修改后须重跑。内核检查的是 Lean 命题，数据核对和测试的范围见[使用说明](README.md)。", ""])
    (folder / "summary.md").write_text(report.replace("](", "](../../../"), encoding="utf-8")
    latest.write_text(report, encoding="utf-8")
    print(conclusion, latest)
    return int(not passed)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=worker_count, default=4, help="最大并发任务数，默认 4")
    parser.add_argument("--freeze", action="store_true", help="复核期间让新的 pin 等待，退出时自动释放")
    parser.add_argument("--pytorch", metavar="PYTHON", help="额外用此解释器重跑模型对接并复算存档")
    parser.add_argument("--claims-spec", type=Path, help="把已固定的主张和判据纳入本轮实验计划")
    parser.add_argument("--torchlean", action="store_true", help="额外检查因果掩码正反例")
    parser.add_argument("--experiment", type=Path, help="本轮要执行的模型配置")
    args = parser.parse_args()
    if args.experiment and not args.pytorch:
        parser.error("--experiment 需要 --pytorch")
    if args.claims_spec and not args.pytorch:
        parser.error("--claims-spec 需要 --pytorch")
    with registration_lock() if args.freeze else nullcontext():
        sys.exit(main(args.freeze, args.pytorch, args.claims_spec, args.experiment, args.torchlean, args.workers))
