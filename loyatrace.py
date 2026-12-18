"""LoyaTrace 的本地命令行入口。模型依赖按需导入。"""
import argparse
from importlib.util import find_spec
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import subprocess
import sys

from verify import ROOT, Rejected, load, registration_lock
from pytorch_bridge.diagnose import BoundConflict


def cli():
    p = argparse.ArgumentParser(description=__doc__, epilog="0 完成  1 未通过  2 参数错误  3 已验证反例  4 待复核")
    p.add_argument("--version", action="version", version="LoyaTrace " + (ROOT / "VERSION").read_text().strip())
    sub = p.add_subparsers(dest="action", required=True)

    def command(name, text):
        return sub.add_parser(name, help=text, description=text)

    init = command("init", "创建登记表和可选示例")
    init.add_argument("--lean", help="首次初始化选择已安装的 Lean 版本")
    init.add_argument("--demo", action="store_true")
    init.add_argument("--config", type=Path, help="另存一份可编辑的 JSON 或 YAML 实验配置")
    command("doctor", "查看解释器、Lean 版本和可用设备")
    deps = command("deps", "核对 Llama 适配器测试版本，显式指定 --install 后才调用 pip")
    deps.add_argument("--install", action="store_true", help="在本次命令使用的 Python 中安装依赖，不替换 PyTorch")
    for k, help_text in (("new", "创建课题"), ("draft", "核验草稿"), ("pin", "固定命题及环境"),
                         ("lock", "为旧课题补记原版环境"), ("prove", "重验证明，或在指定 Lean 版本中试编译"),
                         ("migrate", "保留原课题并将双版本检查通过的副本登记为新课题")):
        c = command(k, help_text)
        c.add_argument("name")
        if k == "prove":
            g = c.add_mutually_exclusive_group()
            g.add_argument("--original-env", action="store_true", help="使用课题锁定环境，默认行为")
            g.add_argument("--lean", metavar="X.Y.Z", help="独立试验，不覆盖原记录")
        if k == "migrate":
            c.add_argument("--lean", required=True)
            c.add_argument("--as", dest="new_name", help="新课题名，默认附加版本号")
        if k == "pin":
            c.add_argument("--replaces")
            c.add_argument("--source", action="store_true", help="登记候选表来源")
    command("status", "检查登记与最近的证明存档").add_argument("names", nargs="*")
    table = command("table", "核验有限候选表")
    table.add_argument("file")
    table.add_argument("--source")
    if sys.argv[1:2] in (["run"], ["reproduce"]):
        from pytorch_bridge.check import parser, request_from, run
        repeat = sys.argv[1] == "reproduce"
        args = parser(repeat).parse_args(sys.argv[2:])
        if repeat:
            from pytorch_bridge.compare import compare
            from pytorch_bridge.history import replay
            original = vars(args).pop("original").resolve()
            replay(original, verbose=False)
            return compare(original, run(request_from(args)))
        run(request_from(args))
        return 0
    command("run", "执行实验，用 run --help 查看模型与设备参数")
    command("reproduce", "用本机配置另跑一轮并逐题对照")
    for k, description in (("audit", "只读复算历史实验，--current 会另查当前输入和环境"),
                           ("report", "显示已核对的实验报告")):
        c = command(k, description)
        c.add_argument("folder", type=Path)
        c.add_argument("--trusted-sha256")
        if k == "audit":
            c.add_argument("--current", action="store_true")
            c.add_argument("--checkpoint", type=Path)
            c.add_argument("--data", type=Path)
    compare = command("compare", "对照两次独立运行及预先登记的数值标准")
    compare.add_argument("original", type=Path)
    compare.add_argument("repeat", type=Path)
    review = command("review", "生成逐条审查材料或核对外部意见")
    source = review.add_mutually_exclusive_group(required=True)
    source.add_argument("--from-run", type=Path)
    source.add_argument("--packet", type=Path, help="已有逐条审查目录，含 spec.json 和 submission.json")
    source.add_argument("--spec", type=Path)
    review.add_argument("--register", action="store_true")
    review.add_argument("--submission", type=Path)
    review.add_argument("--before", type=int)
    review.add_argument("--after", type=int)
    review.add_argument("--quote")
    review.add_argument("--answers", type=Path, help="按编号填写的多条原句和推导，配合 --from-run")
    review.add_argument("--receipt-sha256", help="由独立渠道取得的实验 SHA256SUMS 指纹")
    review.add_argument("--model-report", type=Path, help="与执行收据一致的模型核对目录")
    review.add_argument("--model-sha256", help="独立取得的模型核对 manifest.json 摘要")
    review.add_argument("--opinion", type=Path)
    review.add_argument("--trusted-sha256")
    command("hash", "计算指定文件的 SHA256，审查者应独立传递指纹").add_argument("file", type=Path)
    all_checks = command("check", "冻结登记并重跑全套检查")
    from check_all import worker_count
    all_checks.add_argument("--workers", type=worker_count, default=4, help="最大并发任务数，默认 4")
    all_checks.add_argument("--pytorch", action="store_true")
    all_checks.add_argument("--torchlean", action="store_true", help="额外核验真实因果掩码的正例和负例")
    all_checks.add_argument("--experiment", type=Path, help="以此配置运行并严格复核 PyTorch")
    archive = command("archive", "只归档指定课题或实验")
    archive.add_argument("target", help="登记课题名或实验目录")
    archive.add_argument("--level", choices=["light", "full", "offline"], default="light")
    inspect = command("inspect", "读取 ZIP 归档并核对全部文件")
    inspect.add_argument("file", type=Path)
    inspect.add_argument("--trusted-sha256")
    offline = command("recheck-offline", "用可信离线包中的 Lean 重验无外部依赖的课题，会执行归档代码")
    offline.add_argument("file", type=Path)
    offline.add_argument("--trusted-sha256", required=True, help="独立取得的整个 ZIP 的 SHA256")
    model = command("model", "运行可信本地模型工厂，固定或核对计算图与训练语义")
    model.add_argument("factory", type=Path, help="本地可信 Python 文件，会运行 build()")
    model.add_argument("source", nargs="?", type=Path, help="model inspect/verify 工厂.py 或 model replay 报告目录")
    mode = model.add_mutually_exclusive_group()
    mode.add_argument("--lock", type=Path, help="新建契约，不覆盖旧文件")
    mode.add_argument("--against", type=Path, help="独立核对过的契约文件")
    model.add_argument("--sha256")
    model.add_argument("--spec", type=Path, help="通用模型的独立数学规范，复核时自动执行 Lean")
    model.add_argument("--attention", type=Path, help="解码器逐层权重函数与缩放规范")
    model.add_argument("--requires", type=Path, help="结论所需的矩阵性质清单")
    model.add_argument("--threads", type=worker_count, default=1)
    model.add_argument("--lean", action="store_true")
    model.add_argument("--bridge", type=Path)
    model.add_argument("--receipt-sha256")
    controls = command("controls", "运行合成 V 缩放、梯度范数匹配与交叉对照，按种子重复")
    controls.add_argument("plan", type=Path, help="计划 JSON 或 replay")
    controls.add_argument("folder", nargs="?", type=Path)
    controls.add_argument("--sha256")
    challenge = command("challenge", "检查因果图、候选解释和可区分的干预")
    challenge.add_argument("plan", type=Path)
    args = p.parse_args()
    k = args.action
    if k == "model":
        action = str(args.factory) if args.source else None
        args.inspection, args.once = action == "inspect", action == "verify"
        if action == "replay":
            if not args.sha256 or any((args.lock, args.against, args.bridge, args.receipt_sha256,
                                      args.lean, args.attention, args.spec, args.requires, args.threads != 1)):
                p.error("model replay 报告目录 只接收 --sha256 清单摘要")
            from tools.model_replay import replay
            return replay(args.source, args.sha256)
        if args.source:
            if action not in ("inspect", "verify") or args.lock or args.against:
                p.error("请选择 model inspect 工厂.py 或 model verify 工厂.py，固定与复核仍用 model 工厂.py")
            args.factory = args.source
        elif not (args.lock or args.against):
            p.error("请用 model inspect、verify、replay 或给出 --lock / --against")
        if args.inspection and (args.lean or args.bridge):
            p.error("inspect 只盘点结构，证明或实验关联请用 verify")
        if args.spec and args.attention or args.against and (args.spec or args.attention or args.requires):
            p.error("独立数学规范和解码器规范不能混用，复核时只读取已固定的规范及依赖")
        if bool(args.against) != bool(args.sha256) or args.lock and (args.lean or args.bridge):
            p.error("核对时须同时给出 --against 和 --sha256，固定时不运行证明或关联合约")
        if args.receipt_sha256 and not args.bridge:
            p.error("外部收据须配合 --bridge")
        from tools.model_audit import run
        return run(args)
    if k == "controls":
        if str(args.plan) == "replay":
            if not (args.folder and args.sha256):
                p.error("controls replay 需要存档目录及 --sha256 独立指纹")
            from tools.controls import replay
            return replay(args.folder, args.sha256)
        if args.folder or args.sha256:
            p.error("运行对照时只接收计划文件")
        from tools.controls import run
        return run(args.plan)
    if k == "challenge":
        from tools.causal import run
        return run(args.plan)
    if k == "deps":
        if args.install:
            if not find_spec("torch"):
                p.error("请先为本机安装适用的 PyTorch，历史复核无需安装")
            print("安装到", sys.executable, flush=True)
            code = subprocess.run([sys.executable, "-m", "pip", "install", "-r",
                                   str(ROOT / "requirements-llama.txt")]).returncode
            if code:
                return 1
        return int(not llama_dependencies())
    if k == "doctor":
        print("Python", sys.version, sys.executable)
        print("项目默认 Lean", (ROOT / "lean-toolchain").read_text().strip())
        home = Path(os.getenv("ELAN_HOME", Path.home() / ".elan"))
        print("已安装", *(x.name for x in (home / "toolchains").glob("*")))
        if find_spec("torch"):
            import torch
            print("PyTorch", torch.__version__, "CPU 可用", "CUDA",
                  torch.cuda.get_device_name() if torch.cuda.is_available() else "不可用")
        else:
            print("未安装 PyTorch，仍可使用证明和历史复算")
        print("YAML 配置", "已安装" if find_spec("yaml") else "未安装 PyYAML")
        llama_dependencies()
    elif k == "init":
        if args.config and (args.config.exists() or args.config.suffix not in (".json", ".yaml", ".yml")):
            p.error("配置文件已存在或格式不支持")
        code = launch("init.py", *(["--demo"] if args.demo else []), *(["--lean", args.lean] if args.lean else []))
        if not code and args.config:
            name = "demo.json" if args.config.suffix == ".json" else "demo.yaml"
            with args.config.open("xb") as f:
                f.write((ROOT / "examples" / name).read_bytes())
            print("已创建", args.config)
        return code
    elif k == "lock":
        from tools.lean_versions import lock
        lock(args.name)
    elif k in ("prove", "migrate") and args.lean:
        from tools.lean_versions import compatibility
        new = None
        if k == "migrate":
            new = args.new_name or args.name + "_v" + args.lean.replace(".", "_").replace("-", "_")
        compatibility(args.name, args.lean, new)
    elif k in ("new", "draft", "pin", "prove"):
        more = ["--replaces", args.replaces] if getattr(args, "replaces", None) else []
        if k == "pin" and args.source:
            more.append("--source")
        return launch("verify.py", "check" if k == "prove" else k, args.name, *more)
    elif k == "status":
        return launch("verify.py", "status", *args.names)
    elif k == "table":
        extra = ["--source", args.source] if args.source else []
        code = launch("verify.py", "table", args.file, *extra)
        return 3 if code == 2 else code
    elif k in ("audit", "report"):
        from pytorch_bridge.history import replay
        folder = args.folder.resolve()
        replay(folder, args.trusted_sha256)
        if k == "report":
            print((folder / "报告.md").read_text(encoding="utf8"))
        elif args.current:
            try:
                from pytorch_bridge.check import audit
                audit(folder, dict(checkpoint=args.checkpoint, data=args.data))
            except (Rejected, ValueError, OSError, ImportError, RuntimeError, subprocess.SubprocessError) as err:
                raise Rejected(f"历史复算已完成，当前环境或本地输入核对失败。{err}") from err
        elif args.checkpoint or args.data:
            p.error("重新关联输入需要 --current")
    elif k == "compare":
        from pytorch_bridge.compare import compare
        return compare(args.original.resolve(), args.repeat.resolve())
    elif k == "review":
        from tools.quick_review import from_run, submit
        if bool(args.model_report) != bool(args.model_sha256) or args.register and args.model_report:
            p.error("引用模型须同时给出 --model-report 和 --model-sha256，登记时不接收")
        model = (args.model_report, args.model_sha256) if args.model_report else None
        if args.from_run:
            if args.opinion or args.trusted_sha256 or args.submission or args.register:
                p.error("从运行记录生成材料后，再用 --packet 核对意见")
            return from_run(args.from_run.resolve(), args.before, args.after, args.quote,
                            answers=args.answers, receipt=args.receipt_sha256, model=model)
        if args.before is not None or args.after is not None or args.quote is not None or args.answers:
            p.error("原句和读数只能用于 --from-run")
        if bool(args.opinion) != bool(args.trusted_sha256):
            p.error("外部意见与独立取得的指纹须一起提供")
        if args.packet:
            if args.submission or args.register:
                p.error("--packet 只读取指定审查目录")
            return submit(load(args.packet / "spec.json"), load(args.packet / "submission.json"),
                          args.opinion, args.trusted_sha256, receipt=args.receipt_sha256, model=model)
        if args.register and not args.submission and not args.opinion and not args.receipt_sha256:
            from tools.claim_spec import registered
            from tools.review import identity
            spec = load(args.spec)
            registered(spec, create=True)
            print("清单已固定，题意仍需审查", identity(spec))
        elif args.submission and not args.register:
            return submit(load(args.spec), load(args.submission), args.opinion, args.trusted_sha256,
                          receipt=args.receipt_sha256, model=model)
        else:
            p.error("指定 --spec 后请选择 --register 或 --submission")
    elif k == "hash":
        from tools.archive import file_hash
        print(file_hash(args.file))
    elif k == "check":
        from check_all import main
        with registration_lock():
            return main(True, sys.executable if args.pytorch or args.experiment else None,
                        experiment=args.experiment, torchlean=args.torchlean, workers=args.workers)
    elif k == "recheck-offline":
        from tools.archive import recheck_offline
        recheck_offline(args.file, args.trusted_sha256)
    elif k in ("archive", "inspect"):
        from tools.archive import archive, inspect
        if k == "archive":
            archive(args.target, args.level)
        else:
            inspect(args.file, args.trusted_sha256)
    return 0


def llama_dependencies():
    from pytorch_bridge.diagnose import LLAMA_TRANSFORMERS
    exact = True
    for line in (ROOT / "requirements-llama.txt").read_text(encoding="utf8").splitlines():
        if not line or line.startswith("#"):
            continue
        pkg, expected = line.split("==")
        try:
            actual = version(pkg)
        except PackageNotFoundError:
            actual = "未安装"
        allowed = LLAMA_TRANSFORMERS if pkg == "transformers" else (expected,)
        print(pkg, actual, "测试版本", " / ".join(allowed))
        exact = exact and actual in allowed
    if not exact:
        print("可用 deps --install 安装测试版本。Llama 推理严格检查 transformers，历史复算不需要这些依赖。")
    return exact


def launch(*args):
    return subprocess.run([sys.executable, "-B", "-X", "utf8", *args], cwd=ROOT).returncode


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    sys.stderr.reconfigure(encoding="utf8")
    try:
        sys.exit(cli())
    except BoundConflict as err:
        sys.exit(f"未通过　证据冲突，须核对对象、前提、实现与容差。{err}")
    except (Rejected, ValueError, OSError, KeyError, subprocess.SubprocessError, ImportError, RuntimeError) as err:
        sys.exit(f"未通过　{err}")
