"""绑定研究问题、正式存档和实际执行记录。只用标准库，便于独立检查与负例测试。"""
import json
from datetime import datetime
from pathlib import Path, PurePosixPath, PureWindowsPath
import subprocess

from verify import ROOT, load, sha, write_json
from check_all import evidence
from .diagnose import analyze, check, TOLERANCE

HERE = Path(__file__).resolve().parent
QUESTION_SHA256 = "7e7c9233613ccd549507b73aabe001f0c5cc6ce5df86ac910967caaa261abe09"


def digest(obj):
    return sha(json.dumps(obj, sort_keys=True, allow_nan=False).encode())


def contracts(question, pins, scoring, expected=QUESTION_SHA256):
    check(digest(question) == expected, "题意、前提、量词或对应定理有变更，须重新核对")
    check(scoring in ("cosine", "softmax") and question["scoring"] == scoring, "打分规则与题意不符")
    for name, binding in question["bindings"].items():
        check(name != "model" and pins.get(name) == binding["pin"], f"{name} 非法或不是约定的命题版本")
        goals = binding["goals"]
        check(goals and len(set(goals)) == len(goals), f"{name} 命题缺失或重复")
    return question["bindings"]


def proof_record(folder, name, binding):
    # 与 check_all 共用逐项审计。只认这次子进程首行指向的存档。
    stdout = (folder / (name + ".log")).read_bytes()
    receipt = load(folder / (name + ".exit.json"))
    proc = subprocess.CompletedProcess(receipt["command"], receipt["exit"], stdout)
    ok, reason = evidence(name, binding["pin"], proc)
    check(ok, reason)
    run = stdout.splitlines()[0].decode().split("　")[1]
    dest = ROOT / run
    record = load(dest / "result.json")
    goals = {g["id"]: g["statement"] for g in record["audit"]["goals"]}
    return dict(report=(dest / "报告.md").relative_to(ROOT).as_posix(),
                receipt_sha256=sha((dest / "SHA256SUMS").read_bytes()),
                statements={g: goals[g] for g in binding["goals"]})


def execute(folder, tag, argv, plan_hash):
    started = datetime.now().astimezone().isoformat()
    with (folder / (tag + ".log")).open("xb") as out, (folder / (tag + ".stderr")).open("xb") as err:
        proc = subprocess.run(argv, cwd=ROOT, stdout=out, stderr=err)
    write_json(folder / (tag + ".exit.json"), dict(command=argv, plan_sha256=plan_hash,
               log_sha256=sha((folder / (tag + ".log")).read_bytes()),
               start=started, end=datetime.now().astimezone().isoformat(), exit=proc.returncode))
    check(proc.returncode == 0, f"{tag} 退出码 {proc.returncode}，见 {tag}.log 和 {tag}.stderr")


def process_checks(folder, commands, plan_hash):
    for tag, argv in commands.items():
        receipt = load(folder / (tag + ".exit.json"))
        check(receipt["command"] == argv and receipt["plan_sha256"] == plan_hash,
              f"{tag} 命令或计划不符")
        start, end = (datetime.fromisoformat(receipt[k]) for k in ("start", "end"))
        check(type(receipt["exit"]) is int and receipt["exit"] == 0 and start <= end,
              f"{tag} 未成功执行，退出码 {receipt['exit']}，见 {tag}.log 和 {tag}.stderr")
        log = (folder / (tag + ".log")).read_bytes()
        check(log and receipt["log_sha256"] == sha(log), f"{tag}.log 缺失或已修改")


def inspect_rows(raw, plan, dtype, expected=None):
    check(raw["dtype"] == dtype and raw["site"] == plan["site"] and raw["ids"] == plan["ids"],
          "精度、干预位置或预先固定的样本清单不一致")
    check([r["label"] for r in raw["rows"]] == plan["labels"], "标签或样本数不符")
    check(raw["model"] == plan["model"], "模型版本与计划不符")
    if "tokens" in plan:
        check([r["input_ids"] for r in raw["rows"]] == plan["tokens"], "输入词元序列不符")
    for row in raw["rows"]:
        check(len(row["residual"]) == len(row["attention"]) > 0, "残差或注意力分量缺失")
    if plan.get("schema") in (2, 3):
        check(raw["device"] == plan["environment"]["device"], "执行设备不符")
        check(set(expected) == {"state_sha256", "inputs_sha256"}, "独立张量指纹不全")
        for key, value in expected.items():
            check(raw.get(key) == value, f"{dtype} {key} 张量指纹与独立重建不符")
    check(all(type(r["label"]) is int for r in raw["rows"]), "标签必须是整数")
    digest(raw)  # 禁止 JSON 的非有限浮点扩展。
    return analyze(raw)


def check_groups(folder, plan, expected=None):
    dtypes = plan["dtypes"]
    check(dtypes and len(set(dtypes)) == len(dtypes) and set(dtypes) <= TOLERANCE.keys(), "精度清单无效")
    actual = {p.name for p in folder.glob("raw-*.json")}
    filenames = {f"raw-{d}.json" for d in dtypes}
    check(actual == filenames, f"原始精度组不全或多出未申报的组，差异 {sorted(filenames ^ actual)}")
    results = {}
    log = (folder / "model.log").read_text(encoding="utf-8").splitlines()
    env = plan["environment"]
    header = (f"environment {digest(env)}" if plan.get("schema") in (2, 3) else
              f"CPU {env['python']} {env['torch']} threads {env['threads']}")
    check(len(log) == 1 + len(dtypes) and log[0] == header,
          "模型日志的运行环境或精度组数不符")
    for dtype in dtypes:
        raw = load(folder / f"raw-{dtype}.json")
        results[dtype] = inspect_rows(raw, plan, dtype, expected[dtype] if expected is not None else None)
        line = f"{dtype} {len(raw['rows'])} {raw['state_sha256']} {raw['inputs_sha256']} {digest(raw)}"
        check(log[len(results)] == line, f"{dtype} model.log 与原始记录不符")
    return results


def sums(folder):
    return {p.relative_to(folder).as_posix(): sha(p.read_bytes())
            for p in folder.rglob("*") if p.is_file() and p != folder / "SHA256SUMS"}


def manifest_bytes(files, order=PurePosixPath):
    return "".join(f"{files[f]}  {f}\n" for f in sorted(files, key=order)).encode()


def seal(folder):
    return manifest_bytes(sums(folder))


def checked_archive(folder):
    check(not (folder / "failure.json").exists(), "运行已失败")
    folder = folder.resolve()
    for path in folder.rglob("*"):
        check(not path.is_symlink() and path.resolve() == path, "存档中含链接或路径重定向")
    receipt = (folder / "SHA256SUMS").read_bytes()
    files = sums(folder)
    actual = manifest_bytes(files)
    # 旧版按宿主系统排序。只接受两种逐字节一致的清单，外部指纹始终按原件核对。
    if receipt != actual and receipt != manifest_bytes(files, PureWindowsPath):
        changed = set(receipt.decode().splitlines()) ^ set(actual.decode().splitlines())
        names = sorted({s.partition("  ")[2] for s in changed})
        raise ValueError(f"存档被修改或文件缺失 {names}")
    return load(folder / "plan.json")
