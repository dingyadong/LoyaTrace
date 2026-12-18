"""启动一轮模型实验，或严格核对当前源码、权重、输入、环境与指定存档。"""
import argparse
from copy import deepcopy
from datetime import datetime
import os
from pathlib import Path
import sys
import traceback

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify import ROOT, RUNS, hashes, load, registry, snapshot, write_json
from pytorch_bridge.diagnose import check, TOLERANCE
from pytorch_bridge.evidence import (check_groups, contracts, digest, execute, proof_record, seal)
from pytorch_bridge.history import commands, proof_files, receipts, replay, report, result_for
from pytorch_bridge.probe import DTYPES
from pytorch_bridge.runtime import adapter, configure_device, dependency_files, file_hash, locate


def prepare(request, origin=None, overrides=None, *, copies=None):
    plan = deepcopy(request)
    plan.update(locate(request, overrides))
    plan["adapter"] = request.get("adapter", "demo")
    module = adapter(plan["adapter"])
    dtypes, site = plan["dtypes"], plan["site"]
    check(dtypes and len(set(dtypes)) == len(dtypes) and set(dtypes) <= DTYPES.keys(), "精度清单无效")
    check(all(type(site[k]) is int for k in ("head", "query", "target")) and
          type(site["required"]) in (float, int) and 0 < site["required"] < 1, "位置或目标份额无效")
    plan["environment"] = configure_device(request, dtypes, getattr(module, "PACKAGES", ()))
    plan.update(schema=3, request_sha256=digest(request), origin_sha256=digest(origin),
                comparison={d: TOLERANCE[d] for d in dtypes})
    module.configure(plan)
    site["intervention_check"] = "projection-v1"
    site["context_atol"] = {d: TOLERANCE[d] for d in dtypes}
    if "claims_spec" in plan:
        from tools.claim_spec import registered
        frozen = registered(plan["claims_spec"])
        question = load(ROOT / plan["claims_spec"]["source"])
        plan["bindings"] = contracts(question, registry(), site["scoring"], digest(frozen))
    else:
        question = load(ROOT / module.QUESTION)
        plan["bindings"] = contracts(question, registry(), site["scoring"], module.QUESTION_SHA256)
    plan["question"] = question
    if plan["bindings"]:
        plan["proof_copies"] = True
    assets = dependency_files(module, plan)
    files = {name: file_hash(f) for name, f in assets.items()}
    if copies:
        for key, f in assets.items():
            if key not in ("checkpoint", "data") and not key.startswith("asset/"):
                dest = copies / key
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(f.read_bytes())
    plan["inputs"] = dict(files=files, formal={name: hashes(snapshot(name)) for name in plan["bindings"]})
    plan["tensors"] = {d: module.expected_tensors(plan, d) for d in dtypes}
    for k in ("checkpoint", "data"):
        plan[k] = Path(request[k]).name
    if "claims_spec" in plan:
        from tools.claim_spec import match_plan
        plan["claims_sha256"] = match_plan(plan, plan["claims_spec"])
    return plan


def assess(folder, plan, overrides=None):
    request, origin = load(folder / "request.json"), load(folder / "origin.json")
    check(digest(load(folder / "plan.json")) == digest(plan), "运行时计划已变化")
    # 重新加载当前源码、模型和数据，独立重建张量指纹。归档的张量值不能替代此步骤。
    current = prepare(request, origin, overrides)
    check(digest(current) == digest(plan), "存档已过期，实验输入、张量、源码、计划、环境或正式命题有变")
    receipts(folder, plan)
    proofs = {name: proof_record(folder, name, entry) for name, entry in plan["bindings"].items()}
    return result_for(plan, proofs, check_groups(folder, plan, current["tensors"]))


def audit(folder, overrides=None):
    plan, saved = replay(folder, verbose=False)
    check(plan.get("schema") == 3, "旧版存档已过期，历史复算请用 loyatrace audit")
    result = assess(folder, plan, overrides)
    check(digest(result) == digest(saved), "存档结论与独立复算不符")
    print("存档与当前输入、张量和环境一致，未重跑模型", folder)
    return plan, result


def run(request):
    folder = RUNS / "bridge" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True)
    print("本轮目录", folder, flush=True)
    try:
        request = deepcopy(request)
        for key in ("checkpoint", "data"):
            path = (ROOT / request[key]).resolve()
            request[key] = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)
        origin = dict(id=folder.name, executable=sys.executable, root=str(ROOT))
        write_json(folder / "request.json", request)
        write_json(folder / "origin.json", origin)
        plan = prepare(request, origin, copies=folder / "source")
        write_json(folder / "plan.json", plan)
        for tag, argv in commands(plan, origin).items():
            print("正在运行", tag, plan["environment"]["device"], flush=True)
            execute(folder, tag, argv, digest(plan))
        result = assess(folder, plan)
        for name, ref in result["proofs"].items():
            src = (ROOT / ref["report"]).parent
            dest = folder / "proofs" / name
            dest.mkdir(parents=True)
            for key in proof_files(plan["inputs"]["formal"][name]):
                (dest / key).write_bytes((src / key).read_bytes())
        (folder / "报告.md").write_text(report(plan, result), encoding="utf-8")
        write_json(folder / "result.json", result)
        (folder / "SHA256SUMS").write_bytes(seal(folder))
        replay(folder, verbose=False)
        receipt = file_hash(folder / "SHA256SUMS")
        # 本机另存执行时收据。导入的记录不能写入此目录。
        anchors = RUNS / "receipts"
        anchors.mkdir(exist_ok=True)
        with (anchors / (folder.name + ".sha256")).open("x", encoding="ascii") as f:
            f.write(receipt)
        print("实验收据 SHA256", receipt)
    except (Exception, KeyboardInterrupt):
        write_json(folder / "failure.json", dict(status="未通过", traceback=traceback.format_exc()))
        raise
    for dtype, group in result["groups"].items():
        print(dtype, "基线、指定、清零答对数", *(group["outcomes"][k]["correct"] for k in
                                             ("baseline", "promote", "erase")), "/", len(plan["ids"]))
    print(result["status"], result["question_status"], folder / "报告.md")
    return folder


def read_config(path):
    if path.suffix in (".yaml", ".yml"):
        import yaml

        class Unique(yaml.SafeLoader):
            def construct_mapping(self, node, deep=False):
                row = super().construct_mapping(node, deep)
                check(len(row) == len(node.value), "YAML 配置中有重复键")
                return row

        return yaml.load(path.read_text(encoding="utf8"), Loader=Unique)
    return load(path)


def request_from(options):
    opts = vars(options).copy()
    config = opts.pop("config", None)
    cfg = read_config(config) if config else {}
    check(isinstance(cfg, dict) and not cfg.keys() - opts.keys(), "配置有未知字段")
    cfg.update({k: v for k, v in opts.items() if v is not None})
    name = cfg.get("adapter", "demo")
    llama = name == "llama"
    defaults = dict(layer="model.layers.0" if llama else "block", head=0, query=-1 if llama else 0,
                    target=0 if llama else 1, required=.8)
    site = {k: cfg.pop(k, v) for k, v in defaults.items()}
    cfg.setdefault("dtypes", ["fp32"] if llama else list(DTYPES))
    cfg.setdefault("checkpoint", "work/SmolLM2-135M/model.safetensors" if llama else "work/demo/model.json")
    cfg.setdefault("data", "examples/next_token.json" if llama else "work/demo/samples.json")
    check(isinstance(cfg["dtypes"], list), "dtypes 应为精度数组")
    spec = cfg.pop("claims_spec", None)
    prediction = cfg.pop("predict", None)
    questions_file = cfg.pop("questions", None)
    check(sum(v is not None for v in (prediction, spec, questions_file)) <= 1,
          "--predict、--claims-spec、--questions 只能选一项")
    cfg["site"] = site
    if spec is not None:
        cfg["claims_spec"] = load(ROOT / spec)
    if questions_file is not None:
        from tools.quick_review import questions
        cfg["claims_spec"] = questions(prepare(cfg), ROOT / questions_file)
    if prediction is not None:
        from tools.quick_review import preregister
        cfg["claims_spec"] = preregister(prepare(cfg), prediction)
    return cfg


def parser(repeat=False):
    p = argparse.ArgumentParser(description=__doc__)
    if repeat:
        p.add_argument("original", type=Path, help="与本地可信配置重新运行的结果对照")
    p.add_argument("config", type=Path, nargs=None if repeat else "?", help="本地 JSON 或 YAML 文件")
    for opt in ("adapter", "checkpoint", "data", "layer", "claims-spec"):
        p.add_argument("--" + opt)
    for opt in ("head", "query", "target", "threads", "seed"):
        p.add_argument("--" + opt, type=int)
    p.add_argument("--required", type=float)
    p.add_argument("--dtypes", nargs="+", choices=tuple(DTYPES))
    p.add_argument("--device", choices=["cpu", "cuda", "auto"])
    p.add_argument("--questions", help="从一份问题文件绑定命题版本并预登记多项判据")
    p.add_argument("--predict", choices=["increase", "decrease", "same"])
    return p


def main():
    p = parser()
    p.add_argument("--audit", type=Path)
    args = p.parse_args()
    folder = vars(args).pop("audit")
    if folder:
        if any(v is not None for v in vars(args).values()):
            p.error("复算不得替换原计划")
        return audit(folder.resolve())
    run(request_from(args))


if __name__ == "__main__":
    main()
