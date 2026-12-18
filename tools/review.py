"""生成逐项题意审查材料，或对照外部固定的独立意见。这个入口不签发数学或实验证明。"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_all import formal_record
from verify import ROOT, RUNS, decode, load, registry, require, sha, snapshot, write_json

FIELDS = ("question", "domain", "quantifiers", "premises", "conclusion")


def formal(name, binding, ref, *, verified_copy=None):
    """按路径和收据双重定位。禁止用另一次通过记录填补缺失的引用。"""
    pin = binding["pin"]
    if verified_copy is None:
        require(registry().get(name) == pin, f"{name} 登记指纹不同")
        report = (ROOT / ref["report"]).resolve()
        require(report.name == "报告.md", f"{name} 非正式报告")
        folder = report.parent
        record = formal_record(folder, name, pin)
    else:
        # history.replay 已把本轮副本与启动前的源码、内核日志和所引收据逐一比对。
        folder = verified_copy
        report = folder / "报告.md"
        record = load(folder / "result.json")
        require(record["pin"] == pin and record["name"] == name, f"{name} 副本与原题不符")
    receipt = sha((folder / "SHA256SUMS").read_bytes())
    require(receipt == ref["receipt_sha256"], f"{name} 证明轮次或收据不一致")
    upstream = {}
    if verified_copy is None and "torchlean.lock.json" in record["sha256"]:
        from torchlean_deps import workspace, checked_library
        files = snapshot(name)
        checked_library(files)
        # 只做源码导航，名称命中不算语义证明。真正引用的模块仍由内核检查。
        words = set(re.findall(r"\w+", (folder / "Spec.lean").read_text(encoding="utf-8")))
        for module in load(folder / "torchlean.lock.json")["modules"]:
            path = workspace(files) / "TorchLean" / (module.replace(".", "/") + ".lean")
            hits = {}
            for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                m = re.match(r"^(?:noncomputable )?(?:def|abbrev|structure) ([\w.]+)", line)
                if m and m[1].split(".")[-1] in words:
                    hits[str(i)] = line
            if hits:
                upstream[path.relative_to(ROOT).as_posix()] = hits
    goals = {g["id"]: g for g in record["audit"]["goals"]}
    ids = binding["goals"]
    require(isinstance(ids, list) and ids and len(set(ids)) == len(ids) and set(ids) <= goals.keys(),
            f"{name} 命题列表无效")
    statements = {g: goals[g]["statement"] for g in ids}
    if "statements" in ref:
        require(statements == ref["statements"], f"{name} 所引公式与证明不一致")
    definitions = {}
    for f in ("Spec.lean", "Framework.lean"):
        path = folder / f
        lines = path.read_text(encoding="utf-8").splitlines()
        definitions[path.relative_to(ROOT).as_posix()] = "\n".join(
            f"{i}  {line}" for i, line in enumerate(lines, 1))
    return dict(report=report.relative_to(ROOT).as_posix(), receipt_sha256=receipt, pin=pin,
                explicit={g: goals[g].get("explicit") for g in ids},
                statements=statements, kinds={g: goals[g]["kind"] for g in ids},
                definitions=definitions, upstream=upstream, scope=load(folder / "study.json")["scope"])


def packet(question, records):
    for key in FIELDS:
        x = question[key]
        require(isinstance(x, str) and x.strip() or
                key == "premises" and isinstance(x, list) and x and all(isinstance(v, str) and v.strip() for v in x),
                f"{key} 未填写")
    require(question["bindings"], "必须指定课题和命题")
    studies = {}
    for name, binding in question["bindings"].items():
        require(name in records, f"缺少 {name} 的指定存档")
        studies[name] = formal(name, binding, records[name])
    return dict(original=question, proofs=studies), {k: v["report"] for k, v in studies.items()}


def identity(material):
    return sha(json.dumps(material, sort_keys=True, allow_nan=False).encode())


def decisions(material, note, fields):
    require(note["packet_sha256"] == identity(material), "题意、定义域、量词、前提、结论或形式命题已变化")
    require(isinstance(note["reviewer"], str) and note["reviewer"].strip(), "缺少审查者")
    require(isinstance(note["decisions"], dict) and set(note["decisions"]) == set(fields), "独立意见未逐项核对")
    reasons = set()
    for key, item in note["decisions"].items():
        require(isinstance(item, dict) and item.get("decision") in ("一致", "不一致")
                and isinstance(item.get("reason"), str), f"{key} 缺少判断或依据")
        reason = re.sub(r"[\W_]", "", item["reason"]).casefold()
        require(len(reason) >= 6 and len(set(reason)) >= 4 and reason not in reasons,
                f"{key} 请给出针对该项的具体依据，不能只写 ok 或重复同一理由")
        reasons.add(reason)
    return all(x["decision"] == "一致" for x in note["decisions"].values())


def opinion(material, blob, trusted):
    require(sha(blob) == trusted, "独立意见与外部给定的指纹不同")
    return decisions(material, decode(blob), FIELDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", type=Path)
    parser.add_argument("--records", type=Path, required=True, help="含 proofs 的指定证明清单或对接 result.json")
    parser.add_argument("--review", type=Path)
    parser.add_argument("--trusted-sha256", help="从审查方独立取得的意见文件 SHA-256")
    args = parser.parse_args()
    require(bool(args.review) == bool(args.trusted_sha256), "意见文件和外部指纹须同时提供")
    material, reports = packet(load(args.question), load(args.records)["proofs"])
    dest = RUNS / "review" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    dest.mkdir(parents=True)
    write_json(dest / "packet.json", material)
    write_json(dest / "reports.json", reports)
    print("题意审查材料", dest, flush=True)
    blank = dict(packet_sha256=identity(material), reviewer="",
                 decisions={k: dict(decision="", reason="") for k in FIELDS})
    write_json(dest / "blank.json", blank)
    if not args.review:
        print("题意待独立复核。仅生成材料，不能据此认可中文结论。")
        return 2
    blob = args.review.read_bytes()
    (dest / "opinion.json").write_bytes(blob)
    agreed = opinion(material, blob, args.trusted_sha256)
    state = "外部意见逐项一致" if agreed else "外部意见指出不一致"
    write_json(dest / "result.json", dict(review=state, sha256=args.trusted_sha256,
                                           packet_sha256=identity(material), opinion=decode(blob)))
    print(state, "本地校验不认证审查者身份，也不核验实验。")
    return 0 if agreed else 1


if __name__ == "__main__":
    sys.exit(main())
