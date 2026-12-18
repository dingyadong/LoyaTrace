"""可重跑的 CPU 合成训练实验。只检验配对训练和范数匹配，不把操作解释成纯中介干预。"""
from datetime import datetime
from math import isfinite
from pathlib import Path

from .causal import TESTS, UNIDENTIFIED, distinguish, paired
from .research_report import save
from .review import identity
from verify import RUNS, load, require, sha, write_json


# 名称、操作、可证伪的逐题预测。操作不是对潜在中介的理想阻断。
PREDICTION = "若 V 梯度范数序列在 1e-12 绝对误差内一致就足以保证逐题正误一致，matched 应复现 baseline，only_norm 应复现 promote"
ARMS = dict(baseline="V 原值", promote="缩放 V", matched="缩放并匹配基线 V 梯度范数",
            only_norm="不缩放，匹配缩放组的 V 梯度范数", relative="缩放并匹配基线 V 的相对更新范数",
            longer="原值，双倍步数", longer_scaled="缩放，双倍步数",
            decay="原值，V 权重衰减 0.05", decay_scaled="缩放，V 权重衰减 0.05",
            freeze="原值，固定读取器", freeze_scaled="缩放，固定读取器")
CONTRASTS = {
    "gradient": ("匹配梯度范数足以复现对应组的逐题正误", [("baseline", "matched"), ("promote", "only_norm")]),
    "lr": ("逐步匹配 V 的相对更新范数后逐题正误相同", [("baseline", "relative")]),
    "speed": ("两组训练预算加倍后逐题差异消失", [("longer", "longer_scaled")]),
    "regularization": ("两组 V 衰减均设为 0.05 后逐题差异消失", [("decay", "decay_scaled")]),
    "interference": ("评测时移除干扰词元的贡献后逐题差异消失", [("clean", "clean_scaled")]),
    "compensation": ("固定初始读取器后逐题差异消失", [("freeze", "freeze_scaled")]),
    "variation": ("同分布新留出集上每个种子的答对数差保持不变", [("fresh", "fresh_scaled")]),
}


def trial(config, seed):
    import torch
    from pytorch_bridge.probe import digest
    rng = torch.Generator().manual_seed(seed)

    def normal(*shape):
        return torch.randn(*shape, dtype=torch.float64, generator=rng)

    # 第一个词元提供标签信号，第二个词元为独立干扰。所有臂共享生成后的同一份数据。
    x = normal(config["train"] + config["test"], 2, 3)
    y = (x[:, 0, 0] + .35 * x[:, 0, 1] > 0).double()
    attention = torch.tensor([.6, .4], dtype=torch.float64)
    inputs = attention @ x
    cut = config["train"]
    start_v, start_head = normal(3, 3) / 3, normal(3) / 3
    result = dict(seed=seed, weights=digest([("V", start_v), ("head", start_head)]),
                  data=digest([("X", x), ("y", y)]), labels=y[cut:].int().tolist(), arms={})
    extra = normal(config["test"], 2, 3)
    result.update(extra_data=digest([("X", extra)]),
                  extra_labels=(extra[:, 0, 0] + .35 * extra[:, 0, 1] > 0).int().tolist())
    base_norms = []
    for name in ARMS:
        scaled = name in ("promote", "matched", "relative") or name.endswith("_scaled")
        scale = config["scale"] if scaled else 1.
        v, head = [t.clone().requires_grad_() for t in (start_v, start_head)]
        frozen = name.startswith("freeze")
        head.requires_grad_(not frozen)
        decay = .05 if name.startswith("decay") else 0.
        groups = [dict(params=[v], weight_decay=decay)]
        if not frozen:
            groups.append(dict(params=[head]))
        opt = torch.optim.SGD(groups, lr=config["lr"])
        history = []
        for i in range(config["steps"] * (2 if name.startswith("longer") else 1)):
            opt.zero_grad()
            logits = inputs[:cut] @ (scale * v) @ head
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y[:cut])
            loss.backward()
            norm = v.grad.norm().item()
            if name == "baseline":
                base_norms.append(norm)
            if name in ("matched", "only_norm"):
                want = base_norms[i] if name == "matched" else result["arms"]["promote"]["history"][i]["gradient"]
                require(norm > 0, "梯度为零，不能匹配方向")
                v.grad.mul_(want / norm)
                require(abs(v.grad.norm().item() - want) <= 1e-12, "梯度匹配误差超限")
            before = v.detach().clone()
            if name == "relative":
                require(norm > 0 and before.norm().item() > 0, "无法匹配零梯度或零权重")
                want = result["arms"]["baseline"]["history"][i]["relative"]
                opt.param_groups[0]["lr"] = want * before.norm().item() / norm
            opt.step()
            relative = ((v.detach() - before).norm() / before.norm()).item()
            if name == "relative":
                require(abs(relative - want) <= 1e-12, "相对更新匹配误差超限")
            if frozen:
                require(torch.equal(head, start_head), "读取器未保持固定")
            history.append(dict(step=i, loss=loss.item(), gradient=norm, applied=v.grad.norm().item(),
                                rate=opt.param_groups[0]["lr"], relative=relative, update=(v.detach() - before).norm().item(),
                                head_gradient=None if frozen else head.grad.norm().item()))
        out = inputs[cut:] @ (scale * v) @ head
        require(bool(torch.isfinite(out).all()), "测试输出包含非有限值")
        result["arms"][name] = dict(scale=scale, logits=out.detach().tolist(), history=history,
                                    final_state=digest([("V", v), ("head", head)]), frozen=frozen, decay=decay)
        if name in ("baseline", "promote"):
            result["arms"][name].update(clean=(.6 * x[cut:, 0] @ (scale * v) @ head).detach().tolist(),
                                       fresh=((attention @ extra) @ (scale * v) @ head).detach().tolist())
    return result


def summarize(records, config):
    raw = {k: [] for k in ARMS}
    aux = {k: [] for k in ("clean", "clean_scaled", "fresh", "fresh_scaled")}
    rows = []
    for record in records:
        counts = {}
        for labels in ("labels", "extra_labels"):
            require(all(type(y) is int and y in (0, 1) for y in record[labels]), "必须是二值标签")
        require(record["arms"].keys() == ARMS.keys(), "实验臂不全或含计划外实验")
        for k, by_seed in raw.items():
            data = record["arms"][k]
            require(len(data["logits"]) == len(record["labels"]) == config["test"]
                    and len(data["history"]) == config["steps"] * (2 if k.startswith("longer") else 1),
                    "样本或预算不符")
            scaled = k in ("promote", "matched", "relative") or k.endswith("_scaled")
            require(data["scale"] == (config["scale"] if scaled else 1.) and
                    data["decay"] == (.05 if k.startswith("decay") else 0.) and data["frozen"] == k.startswith("freeze"),
                    "实际训练条件偏离计划")
            for field in (("logits", "clean", "fresh") if k in ("baseline", "promote") else ("logits",)):
                require(all(type(x) in (int, float) and isfinite(x) for x in data[field]), "实验输出无效")
            for i, item in enumerate(data["history"]):
                require(type(item["step"]) is int and item["step"] == i, "训练步骤顺序不符")
                require(all(type(item[t]) in (int, float) and isfinite(item[t]) and item[t] >= 0
                            for t in ("gradient", "applied", "relative", "loss", "rate", "update")),
                        "训练历史缺少有效数值")
                require((item["head_gradient"] is None) == data["frozen"]
                        and (k == "relative" or item["rate"] == config["lr"])
                        and (k in ("matched", "only_norm") or item["applied"] == item["gradient"]),
                        "读取器、学习率或梯度与计划不符")
                if k in ("matched", "only_norm", "relative"):
                    ref = record["arms"]["promote" if k == "only_norm" else "baseline"]["history"][i]
                    diff = (item["relative"] - ref["relative"] if k == "relative"
                            else item["applied"] - ref["gradient"])
                    require(abs(diff) <= 1e-12, "逐步匹配不成立")
            if k in ("baseline", "promote"):
                for test in ("clean", "fresh"):
                    key = test + ("_scaled" if k == "promote" else "")
                    labels = record["extra_labels" if test == "fresh" else "labels"]
                    require(len(data[test]) == len(labels) == config["test"], "对照评测样本不完整")
                    values = [int((x >= 0) == y) for x, y in zip(data[test], labels)]
                    aux[key].extend(values)
                    counts[key] = sum(values)
            scores = [int((x >= 0) == y) for x, y in zip(data["logits"], record["labels"])]
            by_seed.extend(scores)
            counts[k] = sum(scores)
        rows.append(dict(seed=record["seed"], counts=counts))
    require([r["seed"] for r in rows] == config["seeds"], "种子或顺序不同")
    # 把独立训练种子作为单位。题目、精度和更新步数不能增加训练重复数。
    a, b = [[r["counts"][k] for r in rows] for k in ("baseline", "promote")]
    signs = paired([int(x > y) for x, y in zip(a, b)], [int(y > x) for x, y in zip(a, b)])
    # 新留出集的题目不同，不把它与原留出集当成相同外生条件下的逐题配对。
    contest = distinguish({**raw, "clean": aux["clean"], "clean_scaled": aux["clean_scaled"]}, [])
    raw.update(aux)
    comparisons = {}
    for key, (prediction, pairs) in CONTRASTS.items():
        if key == "variation":
            different = []
            for r in rows:
                c = r["counts"]
                original = c["promote"] - c["baseline"]
                fresh = c["fresh_scaled"] - c["fresh"]
                if original != fresh:
                    different.append(dict(seed=r["seed"], original=original, fresh=fresh))
        else:
            different = [dict(seed=rows[i // config["test"]]["seed"], index=i % config["test"],
                              pair=[a, b], observed=[x, y]) for a, b in pairs
                         for i, (x, y) in enumerate(zip(raw[a], raw[b])) if x != y]
        comparisons[key] = dict(prediction=prediction, pairs=pairs, violations=different,
                                verdict="有反例" if different else "所测样本未反驳")
    return dict(per_seed=rows, comparisons=comparisons, improved=signs["improved"], worsened=signs["worsened"], ties=signs["ties"],
                paired_p=signs["paired_p"], paired_p_exact=signs["paired_p_exact"], assumption=signs["assumption"],
                total={k: sum(v) for k, v in raw.items()}, competition=contest)


def validate(config):
    require(set(config) == {"seeds", "train", "test", "steps", "lr", "scale"}
            and isinstance(config["seeds"], list) and len(config["seeds"]) > 1
            and all(type(s) is int and 0 <= s < 2**32 for s in config["seeds"])
            and len(set(config["seeds"])) == len(config["seeds"])
            and all(type(config[k]) is int and config[k] > 0 for k in ("train", "test", "steps"))
            and all(type(config[k]) in (int, float) for k in ("scale", "lr"))
            and 0 < config["scale"] < 1 and config["lr"] > 0, "训练设计参数无效")
    identity(config)


def outcome(folder):
    plan = load(folder / "plan.json")
    validate(plan["config"])
    require(plan["arms"] == ARMS and identity(plan["contrasts"]) == identity(CONTRASTS)
            and plan["extra_evaluation"] == ["clean 移除干扰项", "fresh 新留出集"]
            and plan["prediction"] == PREDICTION, "对照臂、预期或假设与当前检验定义不一致")
    records = load(folder / "raw.json")
    require(identity(records) == identity(load(folder / "repeat.json")), "相同种子同进程重跑不一致")
    result = summarize(records, plan["config"])
    result.update(prediction=plan["prediction"], violations=result["comparisons"]["gradient"]["violations"],
                  raw_sha256=identity(records), repeated=True)
    return result


def manifest(folder):
    return {p.name: sha(p.read_bytes()) for p in folder.iterdir() if p.name != "manifest.json"}


def replay(folder, expected):
    require(not folder.is_symlink() and all(p.is_file() and not p.is_symlink() for p in folder.iterdir()),
            "对照实验只接受普通文件")
    saved = folder / "manifest.json"
    require(sha(saved.read_bytes()) == expected and load(saved) == manifest(folder), "对照清单或外部摘要不符")
    result = outcome(folder)
    require(identity(result) == identity(load(folder / "result.json")), "对照结论与逐题重算不同")
    require(sha(saved.read_bytes()) == expected and load(saved) == manifest(folder), "复核期间对照材料改变")
    print("存档复算一致，未重新训练。", len(result["per_seed"]), "个种子，",
          len(result["comparisons"]), "项预测。", UNIDENTIFIED)
    return 0


def run(path):
    import torch
    config = load(path)
    validate(config)
    torch.set_num_threads(1)
    dest = RUNS / "research" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    dest.mkdir(parents=True)
    print("V 对照实验", dest)
    plan = dict(config=config, source=sha(Path(__file__).read_bytes()), torch=str(torch.__version__),
                arms=ARMS, contrasts=CONTRASTS, extra_evaluation=["clean 移除干扰项", "fresh 新留出集"],
                prediction=PREDICTION)
    write_json(dest / "plan.json", plan)
    for key in ("raw", "repeat"):
        write_json(dest / (key + ".json"), [trial(config, s) for s in config["seeds"]])
    result = outcome(dest)
    contest = result["competition"]
    violations = result["violations"]
    write_json(dest / "result.json", result)
    answer = ("匹配 V 梯度范数仍有不同逐题正误，给定种子下 1e-12 容差的预测被反例推翻。"
              if violations else "给定种子下未反驳该强假设，未证明唯一机制。")
    save(dest, 1, "norm", "机制解释", plan["prediction"], [
        "缩放 V 的作用能否仅由 V 梯度范数解释？", "未生成训练过程的 Lean 证明",
        ["配对初值、全批 SGD、固定训练步数、二词元合成二分类", plan],
        "未证明模型实现等价", "无", result["per_seed"], "同进程 CPU fp64 重建优化器、模型和数据后逐项相同",
        dict(status=UNIDENTIFIED, p=result["paired_p"], p_exact=result["paired_p_exact"], assumption=result["assumption"]),
        list(dict.fromkeys(p for s in contest["compatible"] for p in s)), violations,
        config, ["改变 V 也会改变梯度方向、读取器更新和激活。各臂只作为观测，未假定纯路径阻断。"],
        "匹配完整更新向量，同时恢复读取器轨迹", answer])
    for i, key in enumerate(list(CONTRASTS)[1:], 2):
        comp = result["comparisons"][key]
        label, follow, measure = TESTS[key]
        save(dest, i, key, "机制解释", comp["prediction"], [
            f"{label}能否解释缩放 V 后的差异？", "逐项等值预测，未做训练过程的 Lean 证明",
            ["配对初始化、全批 SGD、二词元合成二分类", plan], "未证明模型实现等价", "无",
            dict(per_seed=result["per_seed"], compared=comp["pairs"], raw_sha256=result["raw_sha256"]),
            "同进程 CPU fp64 重建优化器、模型和数据后逐项相同", dict(status=UNIDENTIFIED,
                reason="干预可同时改变多条路径。反例只针对明示的强预测。"),
            list(TESTS), comp["violations"], config,
            ["训练预算、衰减和冻结的影响均不能直接等同于单一机制。"],
            dict(design=follow, measure=measure), comp["verdict"] + "。因果机制尚不可识别。"])
    write_json(dest / "manifest.json", manifest(dest))
    print(result["total"], answer, UNIDENTIFIED)
    print("对照清单 SHA256", sha((dest / "manifest.json").read_bytes()))
    return 0
