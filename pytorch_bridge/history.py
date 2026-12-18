"""只读历史收据和逐样本输出。这里不导入 torch，也不加载存档内的代码。"""
from pathlib import PureWindowsPath
import re

from verify import COMMON, SPEC, identifier, load, sha, hashes
from check_all import verified_proof
from .diagnose import check, TOLERANCE
from .evidence import check_groups, checked_archive, digest, process_checks


def commands(plan, origin):
    python = [origin["executable"], "-B", "-X", "utf8"]
    jobs = {name: [*python, "verify.py", "check", identifier(name)] for name in plan["bindings"]}
    jobs["model"] = [*python, "pytorch_bridge/worker.py", f"runs/bridge/{origin['id']}"]
    return jobs


def result_for(plan, proofs, groups):
    return dict(status="指定检查通过", question_status="题意待独立复核",
                evidence=dict(proofs="只核对所列 Lean 公式" if proofs else "本轮无数学证明",
                              groups="仅限指定样本与干预", generalization="证据不足"),
                plan_sha256=digest(plan), proofs=proofs, groups=groups)


def report(plan, result):
    site = plan["site"]
    lines = ["# 指定检查通过，题意待独立复核", "", plan["question"]["question"], "",
             "[预先固定的问题、前提、样本和参数](plan.json) · [逐行结果](result.json) · [文件指纹](SHA256SUMS)",
             "", "## 正式命题", ""]
    if plan.get("schema") in (2, 3):
        env = plan["environment"]
        lines[3:3] = [f"设备 {env.get('gpu', env['device'])}，PyTorch {env['torch']}，线程 {env['threads']}，"
                      f"种子 {env['seed']}。下表只核对此次输入，未签发可引用结论。", ""]
        if site.get("intervention_check") == "projection-v1":
            lines[3:3] = ["已独立核对干预前后整张投影输入及模型输出。离线逐行复算目标头的权重、V 及向量变化。", ""]
        if "context_atol" in site:
            for dtype, group in result["groups"].items():
                err = max(d["context_abs_error"] for d in group["details"])
                lines.extend([f"- {dtype} 投影输入重建的最大绝对差为 {err:.10g}，预定容差 {site['context_atol'][dtype]}。", ""])
        if site.get("task") == "next_token":
            lines[3:3] = ["用整段文本的最后一个词元作标签。输出变化按全词表分数的最大绝对差计算。"
                          "查询位置 -1 表示输入末位。Softmax 计算使用 FP32。", ""]
    for name, p in result["proofs"].items():
        labels = "、".join("Goal." + g for g in p["statements"])
        link = f"proofs/{name}/报告.md" if plan.get("proof_copies") else "../../../" + p["report"]
        lines.append(f"- [{name}]({link}) 的 {labels} 通过本轮内核检查。")
    if not result["proofs"]:
        lines.append("本轮没有绑定 Lean 命题，仅核对数值与实验记录。")
    lines += ["", "## PyTorch 干预实验", "",
              f"模型 {plan['model']['name']}，权重 {PureWindowsPath(plan['checkpoint']).name}，"
              f"输入 {PureWindowsPath(plan['data']).name}，共 {len(plan['ids'])} 行。",
              "本轮未进行训练。" if plan["model"]["trained"] is not False else "使用未训练的演示模型。", "",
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
    if plan.get("schema") in (2, 3):
        lines.extend(["", "强制改变目标份额可能提高或降低其原值。另见原始逐题输出和执行环境。", ""])
    return "\n".join(lines)



def receipts(folder, plan):
    request = load(folder / "request.json")
    if plan.get("schema") in (2, 3):
        if plan["schema"] == 3:
            check(plan["site"].get("intervention_check") == "projection-v1", "缺失干预检查契约")
        origin = load(folder / "origin.json")
        check(re.fullmatch(r"\d{8}-\d{6}-\d{6}", origin["id"]), "无效运行编号")
        check(digest(origin) == plan["origin_sha256"] and digest(request) == plan["request_sha256"],
              "请求或执行来源与计划不符")
        jobs = commands(plan, origin)
        check(plan["comparison"] == {d: TOLERANCE[d] for d in plan["dtypes"]}, "预定复现标准不符")
        check(request["dtypes"] == plan["dtypes"] and
              request.get("adapter", "demo") == plan["adapter"] and request["site"].items() <= plan["site"].items()
              and all(PureWindowsPath(request[k]).name == plan[k] for k in ("checkpoint", "data"))
              and request.get("claims_spec") == plan.get("claims_spec"), "请求与执行计划不符")
        env = plan["environment"]
        check(request.get("device", "cpu") in ("auto", env["device"]) and env["device"] in ("cpu", "cuda")
              and request.get("threads", 1) == env["threads"] and request.get("seed", 0) == env["seed"]
              and env["deterministic"] is True, "执行环境与申请不符")
        for name, h in plan["inputs"]["files"].items():
            if name not in ("checkpoint", "data") and not name.startswith("asset/"):
                p = (folder / "source" / name).resolve()
                check(p.is_relative_to((folder / "source").resolve()) and sha(p.read_bytes()) == h,
                      f"运行源码副本不符 {name}")
        check(plan["bindings"] == plan["question"]["bindings"], "证明绑定有变")
        check(plan["inputs"]["formal"].keys() == plan["bindings"].keys(), "证明输入清单不符")
        expected = plan["tensors"]
        check(expected.keys() == set(plan["dtypes"]), "张量记录与精度不符")
    else:
        check("schema" not in plan and plan["environment"]["device"] == "cpu", "未知旧版计划格式")
        # v0.01 保存的是原始绝对命令。仅核对字符串，不访问旧机器路径。
        python = [plan["environment"]["executable"], "-B", "-X", "utf8"]
        jobs = {name: [*python, "verify.py", "check", identifier(name)] for name in plan["bindings"]}
        worker, target = load(folder / "model.exit.json")["command"][-2:]
        check(PureWindowsPath(worker).name == "worker.py" and worker in plan["inputs"]["files"] and
              PureWindowsPath(target).parent.name == "bridge" and
              re.fullmatch(r"\d{8}-\d{6}-\d{6}", PureWindowsPath(target).name), "旧命令不符")
        jobs["model"] = [*python, worker, target]
        check(all(request[k] == plan[k] for k in ("dtypes", "checkpoint", "data")) and
              request["site"].items() <= plan["site"].items(), "旧请求不符")
        expected = None
    process_checks(folder, jobs, digest(plan))
    return expected


def proof_files(names):
    required = {*COMMON, *SPEC, "Proof.lean"}
    check(set(names) in (required, required | {"torchlean.lock.json", "torchlean_deps.py"}),
          "正式证明源码清单不符")
    return [*names, "check.log", "result.json", "报告.md", "SHA256SUMS"]


def verify_copy(folder, name, plan, ref):
    """用启动前的文件指纹和实际证明收据核对同轮证明。"""
    binding = plan["bindings"][name]
    copied = folder / "proofs" / name
    expected = plan["inputs"]["formal"][name]
    files = {k: (copied / k).read_bytes() for k in expected}
    check(hashes(files) == expected, f"{name} 证明源码与实验计划不符")
    check(sha((copied / "SHA256SUMS").read_bytes()) == ref["receipt_sha256"], f"{name} 证明收据不符")
    record = verified_proof(copied, name, binding["pin"], files)
    statements = {g["id"]: g["statement"] for g in record["audit"]["goals"]}
    check(ref["statements"] == {k: statements[k] for k in binding["goals"]}, f"{name} 所引公式不符")


def replay(folder, trusted=None, *, verbose=True):
    folder = folder.resolve()
    plan = checked_archive(folder)
    if plan.get("schema") in (2, 3):
        sources = {n for n in plan["inputs"]["files"] if n not in ("checkpoint", "data") and not n.startswith("asset/")}
        required = {"plan.json", "origin.json", "request.json", "result.json", "报告.md", "SHA256SUMS"}
        required.update("source/" + name for name in sources)
        if plan.get("proof_copies"):
            for name in plan["bindings"]:
                files = proof_files(plan["inputs"]["formal"][identifier(name)])
                required.update(f"proofs/{name}/{key}" for key in files)
        required.update(f"raw-{d}.json" for d in plan["dtypes"])
        required.update(tag + ext for tag in [*plan["bindings"], "model"] for ext in (".log", ".stderr", ".exit.json"))
        check(required == {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()},
              "归档文件有缺失或多余")
    receipt = sha((folder / "SHA256SUMS").read_bytes())
    if trusted is not None:
        check(trusted.lower() == receipt, "外部收据指纹不符")
    expected = receipts(folder, plan)
    if plan.get("schema") in (2, 3) and "claims_spec" in plan:
        from tools.claim_spec import archived_question
        archived_question(folder, plan)
    groups = check_groups(folder, plan, expected)
    saved = load(folder / "result.json")
    check(set(saved["proofs"]) == set(plan["bindings"]), "所列证明不完整")
    for name, binding in plan["bindings"].items():
        ref = saved["proofs"][name]
        if plan.get("proof_copies"):
            verify_copy(folder, name, plan, ref)
        first = (folder / (name + ".log")).read_text(encoding="utf8").splitlines()[0].replace("\\", "/")
        match = re.fullmatch(rf"正在检查 {name}　(runs/check/{name}/\d{{8}}-\d{{6}}-\d{{6}})", first)
        check(match and ref["report"] == match[1] + "/报告.md"
              and set(ref["statements"]) == set(binding["goals"])
              and re.fullmatch("[0-9a-f]{64}", ref["receipt_sha256"]), "正式证明路径、目标或收据标识不符")
    result = result_for(plan, saved["proofs"], groups)
    check(digest(result) == digest(saved), "逐行复算与结果文件不符")
    check(report(plan, result) == (folder / "报告.md").read_text(encoding="utf8"), "报告与复算结果不符")
    if verbose:
        print("存档与清单一致，进程收据和逐题复算通过", folder)
        print("收据 SHA256", receipt, "已核对外部指纹" if trusted else "未提供外部指纹")
        for dtype, group in groups.items():
            print(dtype, "原始、指定、清零答对数", *(group["outcomes"][k]["correct"] for k in
                                                 ("baseline", "promote", "erase")))
        print("本次只读历史记录，未加载当前权重、重跑模型或重验证明。")
    return plan, result
