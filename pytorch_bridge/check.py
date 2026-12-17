"""重跑指定正式命题和 PyTorch 干预实验，或按存档复算。"""
import argparse
from datetime import datetime
import platform
from pathlib import Path
import sys
import traceback

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify import ROOT, RUNS, hashes, load, registry, sha, snapshot, write_json
from pytorch_bridge.diagnose import check
from pytorch_bridge.evidence import (HERE, check_groups, checked_archive,
                                     contracts, digest, execute, process_checks, proof_record, seal)
from pytorch_bridge.adapter import configure, sources
from pytorch_bridge.probe import DTYPES


def commands(folder, plan):
    python = [sys.executable, "-B", "-X", "utf8"]
    jobs = {name: [*python, "verify.py", "check", name] for name in plan["bindings"]}
    jobs["model"] = [*python, str(HERE / "worker.py"), str(folder)]
    return jobs


def inputs(plan):
    files = [*HERE.glob("*.py"), HERE / "question.json", ROOT / "check_all.py", ROOT / "verify.py",
             *sources(plan)]
    if "claims_spec" in plan:
        files.extend([ROOT / "tools/claim_spec.py", ROOT / "tools/review.py", ROOT / plan["claims_spec"]["source"]])
    return dict(files={str(f): sha(f.read_bytes()) for f in files},
                formal={name: hashes(snapshot(name)) for name in plan["bindings"]})


def prepare(plan):
    configure(plan)
    check(0 < plan["site"]["required"] < 1, "目标份额必须严格介于 0 和 1")
    check(len(set(plan["dtypes"])) == len(plan["dtypes"]), "精度不得重复")
    if "claims_spec" in plan:
        from tools.claim_spec import registered
        frozen = registered(plan["claims_spec"])
        question = load(ROOT / plan["claims_spec"]["source"])
        plan["bindings"] = contracts(question, registry(), plan["site"]["scoring"], digest(frozen))
    else:
        question = load(HERE / "question.json")
        plan["bindings"] = contracts(question, registry(), plan["site"]["scoring"])
    plan["question"] = question
    plan["environment"] = dict(python=sys.version, executable=sys.executable, torch=torch.__version__,
                               os=platform.platform(), device="cpu", threads=1, deterministic=True)
    plan["inputs"] = inputs(plan)
    if "claims_spec" in plan:
        from tools.claim_spec import match_plan
        plan["claims_sha256"] = match_plan(plan, plan["claims_spec"])
    return plan


def assess(folder, plan):
    request = load(folder / "request.json")
    check(load(folder / "plan.json") == plan, "运行时计划已变化")
    files = plan["inputs"]["files"]
    changed = [p for p in files if not Path(p).is_file() or sha(Path(p).read_bytes()) != files[p]]
    check(not changed, f"存档已过期，输入有变 {changed}")
    check(digest(prepare(request)) == digest(plan), "存档已过期，请求、实验计划、环境或正式命题有变")
    process_checks(folder, commands(folder, plan), digest(plan))
    proofs = {name: proof_record(folder, name, entry) for name, entry in plan["bindings"].items()}
    groups = check_groups(folder, plan)
    return dict(status="指定检查通过", question_status="题意待独立复核",
                evidence=dict(proofs="只核对所列 Lean 公式" if proofs else "本轮无数学证明",
                              groups="仅限指定样本与干预", generalization="证据不足"),
                plan_sha256=digest(plan), proofs=proofs, groups=groups)


def report(plan, result):
    site = plan["site"]
    lines = ["# 指定检查通过，题意待独立复核", "", plan["question"]["question"], "",
             "[预先固定的问题、前提、样本和参数](plan.json) · [逐行结果](result.json) · [文件指纹](SHA256SUMS)",
             "", "## 正式命题", ""]
    for name, p in result["proofs"].items():
        labels = "、".join("Goal." + g for g in p["statements"])
        lines.append(f"- [{name}](../../../{p['report']}) 的 {labels} 通过本轮内核检查。")
    if not result["proofs"]:
        lines.append("本轮没有绑定 Lean 命题，仅核对数值与实验记录。")
    lines += ["", "## PyTorch 干预实验", "",
              f"模型 {plan['model']['name']}，权重 {Path(plan['checkpoint']).name}，"
              f"输入 {Path(plan['data']).name}，共 {len(plan['ids'])} 行。",
              "本轮未进行训练。" if plan["model"]["trained"] else "使用未训练的演示模型。", "",
              f"按零起始编号，{site['layer']} 的头 {site['head']}，查询 {site['query']}，目标键 {site['target']}。"
              f"在输出投影前把该份额分别指定为 {site['required']:.6g} 和 0，其他键按原比例重分配。"
              "下表记录答对数和相对基线的最大输出绝对变化。", "",
              "| 精度及原始记录 | 基线 | 指定份额 | 清零 | 指定份额最大变化 | 清零最大变化 |",
              "|---|---:|---:|---:|---:|---:|"]
    for dtype, group in result["groups"].items():
        b, p, e = (group["outcomes"][k] for k in ("baseline", "promote", "erase"))
        lines.append(f"| [{dtype}](raw-{dtype}.json) | {b['correct']} | {p['correct']} | {e['correct']} | "
                     f"{p['max_abs_delta']:.6g} | {e['max_abs_delta']:.6g} |")
    lines += ["", "[实际进程日志](model.log) · [退出码](model.exit.json)", ""]
    for dtype, group in result["groups"].items():
        counts = "，".join(f"{k} {n} 行" for k, n in group["counts"].items())
        caps = [r["ceiling"] for r in group["details"] if r["ceiling"] is not None]
        ceiling = f"。实数余弦上限在 {min(caps):.6f} 到 {max(caps):.6f} 之间" if caps else ""
        lines.append(f"- {dtype} 的绝对容差为 {group['tolerance']}。{counts}{ceiling}。")
    lines += ["", "## 证据边界", "", plan["question"]["conclusion"],
              "干预可以越过原打分机制的上限。它测量固定网络对一次内部替换的响应。"
              "本轮没有训练新模型。浮点容差是实验设置，未证明整网浮点误差界或 GPU 一致性。"
              "题意、因果解释及任何额外推广均未获自动认证。", ""]
    return "\n".join(lines)


def audit(folder):
    plan = checked_archive(folder)
    result = assess(folder, plan)
    check(result == load(folder / "result.json")
          and report(plan, result) == (folder / "报告.md").read_text(encoding="utf-8"),
          "存档结论与逐行重算不符")
    print("存档与当前输入一致，本次只重算检查项，未重跑实验", folder)
    return plan, result


def run(plan):
    folder = RUNS / "bridge" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True)
    print("本轮目录", folder, flush=True)
    write_json(folder / "request.json", plan)
    try:
        prepare(plan)
        write_json(folder / "plan.json", plan)
        for tag, argv in commands(folder, plan).items():
            print("正在运行", tag, flush=True)
            execute(folder, tag, argv, digest(plan))
        result = assess(folder, plan)
        (folder / "报告.md").write_text(report(plan, result), encoding="utf-8")
        write_json(folder / "result.json", result)
        (folder / "SHA256SUMS").write_bytes(seal(folder))
    except (Exception, KeyboardInterrupt):
        write_json(folder / "failure.json", dict(status="未通过", traceback=traceback.format_exc()))
        raise
    print(result["status"], result["question_status"], folder / "报告.md")
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, help="只核验已有存档")
    parser.add_argument("--claims-spec", type=Path, help="运行前将固定的主张清单和判据写入计划")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "work/demo/model.json")
    parser.add_argument("--data", type=Path, default=ROOT / "work/demo/samples.json")
    parser.add_argument("--layer", default="block")
    parser.add_argument("--head", type=int, default=0)
    parser.add_argument("--query", type=int, default=0)
    parser.add_argument("--target", type=int, default=1)
    parser.add_argument("--required", type=float, default=.8)
    parser.add_argument("--dtypes", nargs="+", choices=tuple(DTYPES), default=list(DTYPES))
    args = parser.parse_args()
    if args.audit:
        if args.claims_spec:
            parser.error("复算不得替换原计划中的清单")
        return audit(args.audit.resolve())
    site = dict(layer=args.layer, head=args.head, query=args.query, target=args.target, required=args.required)
    plan = dict(checkpoint=str(args.checkpoint.resolve()), data=str(args.data.resolve()),
                site=site, dtypes=args.dtypes)
    if args.claims_spec:
        plan["claims_spec"] = load(args.claims_spec)
    run(plan)


if __name__ == "__main__":
    main()
