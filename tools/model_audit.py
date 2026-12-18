"""固定预期计算图，再按外部摘要校验，独立报告契约、有限测试和 Lean 的结果。"""
import importlib.util
from datetime import datetime
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from pytorch_bridge.probe import digest
from .model_decoder import FAMILIES, capture_decoder, link_decoder, search_decoder
from .model_graph import Unsupported, array, source, trace
from .model_properties import register
from .model_replay import breakdown, diagnostics
from .model_lean import LIBRARY, DIFFERENT, FINITE, UNKNOWN, generate, prove
from .model_tests import ATOL, SEED, optimizer_spec, output_digests, search, train, training_hooks
from .review import identity
from verify import RUNS, Rejected, decode, load, require, sha, write_json

FAILURES = (Unsupported, torch.fx.proxy.TraceError, RuntimeError, ValueError, TypeError, KeyError,
            IndexError, NotImplementedError, ArithmeticError, StopIteration, AttributeError, OSError)


def capture(case, attention=None, requires=None):
    model, xs = case["model"], case["inputs"]
    require(isinstance(xs, tuple) and xs and all(torch.is_tensor(x) for x in xs), "inputs 需要非空张量元组")
    require(not case.keys() - {"model", "inputs", "assumptions", "extensions", "optimizer", "target", "bridge", "amp", "training_steps"},
            "build 有未处理的字段")
    assumptions = case.get("assumptions", [])
    require(isinstance(assumptions, list) and all(isinstance(a, str) for a in assumptions), "假设须逐项列出")
    gaps = []
    if type(model).__name__ in FAMILIES:
        runner, graph, gaps = capture_decoder(case, attention)
    else:
        if attention is not None:
            raise Unsupported("逐层注意力规范限解码器，通用架构请使用 --spec")
        runner, graph = trace(model, xs, case.get("extensions", {}), gaps)
    env = dict(torch=str(torch.__version__), numpy=np.__version__, threads=torch.get_num_threads(),
               deterministic=torch.are_deterministic_algorithms_enabled())
    if xs[0].is_cuda:
        env.update(gpu=torch.cuda.get_device_name(xs[0].device), cuda=torch.version.cuda,
                   capability=list(torch.cuda.get_device_capability(xs[0].device)),
                   tf32=torch.backends.cuda.matmul.allow_tf32, cudnn=torch.backends.cudnn.version())
    graph.update(schema=2, assumptions=assumptions, optimizer=optimizer_spec(case), environment=env,
                 checker={p.name: sha(p.read_bytes()) for p in Path(__file__).parent.glob("model_*.py")})
    graph["checker"].update({p.name: sha(p.read_bytes()) for p in LIBRARY.glob("*.lean")})
    graph["checker"]["study.json"] = sha((LIBRARY / "study.json").read_bytes())
    register(graph, [] if requires is None else requires)
    return runner, graph, gaps


def changes(old, new, path=""):
    if type(old) == type(new) and isinstance(old, (dict, list)):
        if isinstance(old, list):
            old, new = dict(enumerate(old)), dict(enumerate(new))
        items = []
        for key in sorted(old.keys() | new.keys()):
            k = (path + "." + str(key)).lstrip(".")
            if key not in old or key not in new:
                items.append(dict(field=k, change="移除" if key not in new else "新增",
                                  value=old[key] if key in old else new[key]))
            else:
                items.extend(changes(old[key], new[key], k))
        return items
    return [] if type(old) == type(new) and old == new else [dict(field=path, before=old, after=new)]


def implications(delta):
    roots = {d["field"].split(".")[0] for d in delta}
    if not roots:
        return []
    impacted = ["当前模型的有限对照与依赖它的实验结论"]
    if roots - {"environment", "input_hash", "optimizer"}:
        impacted.append("当前模型与 Goal.graph、独立规范 Goal.independent、局部 Goal.mask* 的对应关系及相关联合结论")
    if "optimizer" in roots or roots - {"environment", "input_hash"}:
        impacted.append("涉及训练过程的梯度、更新与因果解释")
    return impacted


def affected(contract_hash, runs=RUNS):
    """只列出明确依赖这一版契约的本地记录，不修改原始存档或否定历史定理。"""
    refs = []
    for area in ("claims", "research"):
        for path in sorted((runs / area).glob("*/result.json")):
            row = load(path)
            if not isinstance(row, dict):
                continue
            if area == "claims" and (row.get("model") or {}).get("contract") == contract_hash:
                refs.append(dict(report=path.relative_to(runs).as_posix(),
                                 claims=[c["id"] for c in row["claims"] if c["kind"] != "math"],
                                 receipt=row["model"]["scope"]["receipt"]))
            if area == "research" and row.get("contract_sha256") == contract_hash:
                refs.append(dict(report=path.relative_to(runs).as_posix(), goals=list(row.get("lean", {}).get("levels", {})),
                                 receipt=row.get("bridge", {}).get("receipt")))
    return refs


def historical(pinned, current):
    old, new = pinned.get("behavior", {}), current.get("behavior", {})
    if not old or old.keys() != new.keys():
        return dict(level=UNKNOWN, scope="缺同批次历史输出指纹，不能用当前权重重建旧模型")
    results = {tag: old[tag]["y"] == new[tag]["y"] if old[tag]["x"] == new[tag]["x"] else None for tag in old}
    level = DIFFERENT if False in results.values() else UNKNOWN if None in results.values() else FINITE
    return dict(level=level, scope="相同输入的输出逐位指纹，空值表示输入变化", cases=results)


def check(case, runner, pinned, current, gaps, dest=None, lean=False):
    rows, steps = [], []
    delta = changes(pinned, current)
    history = historical(pinned, current)
    lean = lean or "math_spec" in pinned
    hooks = training_hooks(case)
    formal = dict(status=UNKNOWN, scope="尚未运行 Lean")
    if not gaps:
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                if "decoder" in current:
                    if delta:
                        gaps.append("解码器契约已变，原数值对照不适用")
                    else:
                        search_decoder(case, runner, current, rows)
                else:
                    if "math_spec" in pinned and not delta:
                        generate(pinned, current)
                    search(case, runner, pinned, current, rows)
                if current["optimizer"] and not delta:
                    train(case, pinned, steps)
        except FAILURES as exc:
            gaps.append(f"数值检查未完成 {type(exc).__name__} {exc}")
    gaps.extend(hooks)
    if delta and current["optimizer"]:
        gaps.append("契约已变，未在已变模型上执行原训练计划")
    if not delta and not gaps:
        try:
            if lean:
                formal = prove(pinned, current, dest)
            elif dest:
                spec, _, _, mapping = generate(pinned, current)
                (dest / "Spec.lean").write_text(spec, encoding="utf8")
                write_json(dest / "mapping.json", mapping)
        except Unsupported as exc:
            formal["scope"] = f"未覆盖的 Lean 运算 {exc}"
        except (Rejected, OSError, subprocess.SubprocessError) as exc:
            formal["scope"] = "Lean 核验未完成 " + str(exc)
            formal["error"] = True
    failures = [dict(v, case=row.get("case", row.get("step"))) for row in rows + steps for v in row["failed"]]
    blocked = sorted({c["claim"] for c in failures if "claim" in c})
    numerical = DIFFERENT if any("claim" not in c for c in failures) else UNKNOWN if gaps or not rows else FINITE
    implementation = UNKNOWN
    if rows and not gaps:
        names = ("eager/FX", "eager/current") if any(v["node"].startswith("eager/current")
                 for v in rows[0]["checks"]) else ("eager/FX", "eager/contract")
        if "decoder" in current:
            names = ("eager/", "fp32/", "score_scale/", "normalizer/", "softmax_axis/", "archive/")
        implementation = DIFFERENT if any(v["node"].startswith(names) for row in rows for v in row["failed"]) else FINITE
    if any(c["node"] == "eager/independent" for c in failures):
        implementation = DIFFERENT
    if any(c["field"].startswith("state.") and c["field"].endswith(".value") for c in delta):
        numerical = history["level"]
    if lean and not formal.get("audit"):
        gaps.append("请求的 Lean 核对未完成，" + formal["scope"])
    level = DIFFERENT if delta or failures else UNKNOWN if gaps else numerical
    return dict(level=level, numerical=numerical, implementation=implementation, history=history,
                blocked_claims=blocked,
                scope="模型契约与指定执行样本。结构差异本身不推出两个函数的输出必然不同。",
                training=(f"已指定 {current['optimizer']['steps']} 步 {current['optimizer']['type']}，实际完成 {len(steps)} 步，见 steps"
                          if current["optimizer"] else "未提供优化器与目标，只检查前向"),
                changes=delta, rerun=implications(delta) + blocked, gaps=gaps, lean=formal, tests=rows, steps=steps,
                diagnostics=diagnostics(rows + steps),
                breakdown=breakdown(rows + steps, "decoder" in current),
                counterexamples=failures, seed=SEED, atol=current.get("decoder", {}).get("atol", ATOL),
                limits=["可信的本地工厂、源码、FX 跟踪和翻译器是信任基础。只跟踪本次执行模式与形状。",
                        "独立 fp64 近似使用逐元素绝对与相对阈值，详见 decoder。ATen 回放要求与原输出完全相同。"
                        if "decoder" in current else "NumPy float64 为独立近似，记录最大绝对差。阈值不是全域舍入误差证明。",
                        "测试使用当前参数值。实数定义将输入、参数与固定表符号化，未验证参数来源及初始化。",
                        "训练仅核对已登记步数的 MSE 计划。差分使用 fp64 近似，AMP 逐步在当前主参数处对照，未证明低精度梯度。"])


def link(case, folder, receipt):
    from pytorch_bridge.history import replay
    folder = folder.resolve()
    actual = sha((folder / "SHA256SUMS").read_bytes())
    if receipt is None:
        receipt = (RUNS / "receipts" / (folder.name + ".sha256")).read_text(encoding="ascii").strip()
    require(actual == receipt, "实验外部收据不符")
    plan, result = replay(folder, receipt, verbose=False)
    b = case["bridge"]
    if type(case["model"]).__name__ in FAMILIES:
        rows = load(folder / "raw-fp32.json")["rows"]
        return dict(receipt=actual, plan_sha256=result["plan_sha256"], **link_decoder(case, plan, rows))
    ids, y, dtype = b["ids"], b["labels"], b["dtype"]
    model, args = case["model"], case["inputs"]
    require(plan["adapter"] == "demo" and ids == plan["ids"] and y.tolist() == plan["labels"] and
            source(type(model))["sha256"] == plan["inputs"]["files"]["pytorch_bridge/adapter.py"],
            "模型来源、样本或标签不同")
    fingerprints = dict(state_sha256=digest(model.state_dict().items()),
                        inputs_sha256=digest((str((ids, i)), t) for i, t in enumerate((*args, y))))
    require(fingerprints == plan["tensors"][dtype], "模型权重或真实输入张量不同")
    rows = load(folder / f"raw-{dtype}.json")["rows"]
    require([r["id"] for r in rows] == ids and np.array_equal(array(model(*args)[0]), [r["logit"] for r in rows]),
            "当前逐题基线输出与实验不一致")
    return dict(receipt=actual, dtype=dtype, tensors=fingerprints, plan_sha256=result["plan_sha256"],
                ids=ids, scope="仅核对该精度的基线逐题输出，未证明干预臂的语义")


def factory(path):
    spec = importlib.util.spec_from_file_location("loyatrace_case", path.resolve())
    require(spec is not None and spec.loader is not None, "请选择可信 .py 工厂")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.build()


def coverage(graph, gaps):
    info = dict(sites=graph["sites"], requires=graph["requires"], unused=graph.get("unused", []),
                gaps=list(gaps), training=graph["optimizer"], extensions=graph.get("extensions", {}),
                lean="未尝试翻译", mode="只盘点，未验证")
    if "decoder" in graph:
        info["attention"] = {k: rec["scores"] for k, rec in graph["graphs"].items()}
    else:
        info["expressions"] = {row["name"]: row["expression"] for row in graph["nodes"]}
        info["hidden_weights"] = [row["name"] for row in graph["nodes"] if row["op"] == "sdpa"]
    if not gaps:
        try:
            _, _, goals, _ = generate(graph, graph)
            info["lean"] = "候选目标，未证明"
            info["goals"] = list(goals)
        except Unsupported as exc:
            info["lean"] = "无法完整翻译 " + str(exc)
    return info


def run(args):
    dest = RUNS / "research" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    dest.mkdir(parents=True)
    print("模型检查", dest)
    pinned = None
    if args.against:
        data = args.against.read_bytes()
        require(sha(data) == args.sha256, "契约与另存的指纹不同")
        pinned = decode(data)
        # 外部指纹约束原始字节。重新序列化会改变缩进或换行，破坏异机复核。
        (dest / "contract.json").write_bytes(data)
    torch.set_num_threads(args.threads)
    path = args.factory
    source_bytes = path.read_bytes()
    (dest / "factory.py.txt").write_bytes(source_bytes)
    try:
        case = factory(path)
        prior = pinned or {}
        attention = load(args.attention) if args.attention else prior.get("decoder", {}).get("attention")
        needs = load(args.requires) if args.requires else prior.get("requires", [])
        require(isinstance(needs, list) and not (args.requires and not needs), "请提供非空性质依赖数组")
        require(not args.attention or attention is not None, "注意力规范为空")
        runner, graph, gaps = capture(case, attention, needs)
        if "decoder" not in graph and not gaps and (args.lock or args.once or "behavior" in prior):
            graph["behavior"] = output_digests(case)
        if args.spec:
            graph["math_spec"] = load(args.spec)
            if not args.inspection:
                generate(graph, graph)
        if pinned and "math_spec" in pinned:
            graph["math_spec"] = pinned["math_spec"]
        graph["factory"] = sha(source_bytes)
        require(source_bytes == path.read_bytes(), "运行期间工厂源码改变")
        identity(graph)
        write_json(dest / "graph.json", graph)
        info = coverage(graph, gaps + training_hooks(case))
        write_json(dest / "coverage.json", info)
        if args.inspection:
            if "decoder" not in graph and not args.spec:
                bindings = {"input:" + r["name"]: ["input", r["output"]["shape"]]
                            for r in graph["nodes"] if r["op"] == "placeholder"}
                aliases = {}
                for k, v in graph["state"].items():
                    if v["alias"] == k:
                        bindings["state:" + k] = [v["role"], v["shape"]]
                    else:
                        aliases["state:" + k] = "state:" + v["alias"]
                write_json(dest / "spec-template.json", dict(question="", assumptions=graph["assumptions"],
                           bindings=bindings, aliases=aliases, nodes=[], output=""))
                print("已列出输入和参数，请独立填写问题与公式。见 spec-template.json")
            if info.get("hidden_weights"):
                print("融合注意力不直接暴露内部权重，未检查内部行和", info["hidden_weights"])
            print("只盘点，未验证。可观察矩阵", graph["sites"], "未用参数", info["unused"])
            for line in info.get("expressions", {}).values():
                print(line)
            if "attention" in info:
                print("逐层分数路径", next(iter(info["attention"].values())))
            print("Lean", info["lean"], "缺口", info["gaps"], "详见 coverage.json 和 graph.json")
            return 4 if info["gaps"] or "goals" not in info else 0
        if args.once:
            pinned = graph
            write_json(dest / "contract.json", pinned)
            args.sha256 = sha((dest / "contract.json").read_bytes())
        if args.lock:
            gaps.extend(training_hooks(case))
            require(not gaps, "无法固定未覆盖的计算图 " + "，".join(gaps))
            blob = (dest / "graph.json").read_bytes()
            with args.lock.open("xb") as f:
                f.write(blob)
            print("已固定计算图" + ("及独立规范" if "math_spec" in graph else "") + "，尚未验证。SHA256", sha(blob))
            return 0
        if args.bridge:
            require(not attention and not graph.get("overrides"),
                    "自定义注意力不可复用标准注意力干预记录，须独立验证干预定义")
            bridge = link(case, args.bridge, args.receipt_sha256)
        report = check(case, runner, pinned, graph, gaps, dest, args.lean)
        if args.bridge:
            report["bridge"] = bridge
        report["contract_sha256"] = args.sha256
        report["graph_sha256"] = identity(graph)
        if info.get("hidden_weights"):
            report["limits"].append("融合注意力只核对输出，不直接观察内部权重。")
        if info["unused"]:
            report["limits"].append("图中未使用的参数或缓冲区 " + str(info["unused"]))
        if info["extensions"]:
            report["limits"].append("外部算子仅与用户提供的参考函数作有限测试，未证明参考函数正确。")
        report["mode"] = "本次生成契约，无历史基准" if args.once else "外部指纹固定契约"
        if args.once:
            report["history"] = dict(level=UNKNOWN, scope="本次未与先前版本比较")
    except FAILURES + (Rejected,) as exc:
        report = dict(level=UNKNOWN, gaps=[f"{type(exc).__name__} {exc}"], rerun=["当前模型依赖尚无法确认"])
    if args.against and pinned and report["level"] != FINITE:
        report["affected"] = affected(args.sha256)
    write_json(dest / "result.json", report)
    counts = [f"- {key}共 {item['tested']} 项，完全相同 {item['exact']} 项，未通过 {item['failed']} 项"
              for key, item in report.get("breakdown", {}).items()]
    conflicts = [f"- 样本或步骤 {v['case']}，{v['node']}，"
                 + (f"首选词元 {v['top1']['observed']} 与 {v['top1']['expected']} 不同，"
                    if "top1" in v and v["top1"]["observed"] != v["top1"]["expected"] else "")
                 + (f"最大误差与容差之比 {v['max_ratio']:.4g}，坐标 {v['worst_index']}" if "max_ratio" in v else
                    f"最大绝对差 {v['max_abs']:.4g}，相对差 {v.get('relative_at_max')}，{v.get('abs_diagnosis')}"
                    if "max_abs" in v else f"实测 {v.get('observed')}，预期 {v.get('expected')}") for v in report.get("counterexamples", [])[:30]]
    witnesses = [f"- {t['case']}，{s}，行 {m['row']} 的和为 {m['row_sum']:.9g}，不满足 {', '.join(bad)}"
                 for t in report.get("tests", []) for s, m in t.get("properties", {}).items()
                 if (bad := [k for k, yes in m["holds"].items() if not yes])]
    spec = (pinned or {}).get("math_spec") or (pinned or {}).get("decoder", {}).get("attention")
    diag = report.get("diagnostics", {})
    token = diag.get("last_token_pairs", 0)
    summary = [f"按记录顺序首个不一致项　{diag['first_failure']}"] if diag.get("first_failure") else []
    if token:
        summary.append(f"末位词元预测对比 {token} 组，首选词元不同 {len(diag['top1_changes'])} 组。"
                       "首选词元相同也不能抵消中间值超限。")
    lines = ["# 模型核对", "", report["level"], report.get("mode", ""), report.get("training", ""),
             "独立数学规范或逐层规则　" + (str(spec.get("question")) if isinstance(spec, dict) else "未提供"),
             ("解码器实际图与同精度前向　" if pinned and "decoder" in pinned else "当前前向输出　") + report.get("implementation", UNKNOWN),
             "包含中间值和参考精度的数值对照　" + report.get("numerical", UNKNOWN),
             "历史行为　" + str(report.get("history", UNKNOWN)),
             "## 分项对照", *summary, "\n".join(counts), "## 不一致的项目（最多列 30 条）", "\n".join(conflicts) or "没有记录到超限项。",
             "## 中间值与结论依赖", "候选矩阵的有限样本检查，按末轴求和，因果性只检查主对角线上方的值。只阻止显式登记且观测到违反的依赖。",
             "不能沿用的结论　" + str(report.get("blocked_claims", [])), *witnesses[:20],
             "## 限制与缺口", *report.get("limits", []), *report["gaps"],
             "", "## 变更与影响", *report["rerun"], *[d["field"] for d in report.get("changes", [])],
             "", "## Lean", str(report.get("lean", {}).get("scope", "未运行")),
             *[f"- {k}　{v}" for k, v in report.get("lean", {}).get("levels", {}).items()], "", "[逐项记录](result.json)"]
    (dest / "报告.md").write_text("\n\n".join(lines), encoding="utf8")
    seal = {p.name: sha(p.read_bytes()) for p in dest.iterdir()}
    write_json(dest / "manifest.json", seal)
    fingerprint = sha((dest / "manifest.json").read_bytes())
    formal = report.get("lean", {})
    print(report["level"], "Lean", formal.get("levels") or formal.get("scope", "未运行"),
          report["gaps"], "报告摘要", fingerprint)
    if report["level"] == DIFFERENT or report.get("lean", {}).get("error"):
        return 1
    if report["level"] == UNKNOWN or args.lean and not report["lean"].get("audit"):
        return 4
    return 0
