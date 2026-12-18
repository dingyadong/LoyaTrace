"""只加载本机安装的适配器。运行设备必须在启动子进程之前确定。"""
import hashlib
import importlib
from importlib.metadata import version
import os
from pathlib import Path
import platform
import subprocess
import sys

import torch

from verify import ROOT, identifier
from .diagnose import check
from .dependencies import local_sources

HERE = Path(__file__).resolve().parent
SHARED = ("__init__", "check", "dependencies", "diagnose", "evidence", "intervene", "probe", "runtime", "worker", "history")


def adapter(name):
    if name == "demo":
        from . import adapter as demo
        return demo
    path = HERE / "adapters" / (identifier(name) + ".py")
    check(path.is_file() and path.resolve().parent == HERE / "adapters", f"未知本地适配器 {name}")
    try:
        return importlib.import_module("pytorch_bridge.adapters." + name)
    except ImportError as err:
        hint = "请用 deps 核对版本，或执行 deps --install。" if name == "llama" else "请核对适配器依赖。"
        raise ImportError(f"无法加载 {name}。{err}。{hint}") from err


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dependency_files(module, plan):
    code = [HERE / (name + ".py") for name in SHARED]
    code.extend(local_sources(Path(module.__file__)))
    code.extend(local_sources(HERE / "worker.py"))
    code.append(ROOT / "VERSION")
    if "claims_spec" in plan:
        code += [ROOT / "tools/quick_review.py", ROOT / "tools/claim_spec.py", ROOT / "tools/review.py",
                 ROOT / plan["claims_spec"]["source"]]
    else:
        code.append(ROOT / module.QUESTION)
    if plan["adapter"] == "llama":
        code.append(ROOT / "requirements-llama.txt")
    paths = {p.resolve().relative_to(ROOT).as_posix(): p for p in code}
    check(not any(k in ("checkpoint", "data") or k.startswith("asset/") for k in paths), "源码占用保留输入名")
    inputs = [Path(p).resolve() for p in module.sources(plan)]
    check(inputs[:2] == [Path(plan[k]).resolve() for k in ("checkpoint", "data")],
          "适配器须依次声明权重、输入和额外依赖")
    paths.update(checkpoint=inputs[0], data=inputs[1])
    for i, p in enumerate(inputs[2:]):
        paths[f"asset/{i}/{p.name}"] = p
    return paths


def operating_system():
    if sys.platform != "win32":
        return platform.platform()
    # platform.platform() 在 Windows 上尝试运行 ver。无控制台时可能改报
    # kernel32 的版本。直接记录进程所见版本和内核库版本，始终分别比较两者。
    v = sys.getwindowsversion()
    kernel = ".".join(map(str, v.platform_version))
    return f"Windows-{v.major}.{v.minor}.{v.build}-SP{v.service_pack_major} kernel32-{kernel}"


def configure_device(request, dtypes, packages=()):
    device, threads = request.get("device", "cpu"), request.get("threads", 1)
    seed = request.get("seed", 0)
    check(type(seed) is int and 0 <= seed < 2**63, "随机种子无效")
    check(type(threads) is int and threads > 0, "线程数必须为正整数")
    check(device in ("auto", "cpu", "cuda"), "设备只支持 cpu、cuda、auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    env = dict(device=device, python=sys.version, os=operating_system(), arch=platform.machine(),
               cpu=platform.processor(), torch=str(torch.__version__), threads=torch.get_num_threads(),
               deterministic=torch.are_deterministic_algorithms_enabled(), seed=seed,
               packages={p: version(p) for p in ("numpy", *packages)})
    check(env["threads"] == threads and env["deterministic"], "线程数或确定性设置未生效")
    if device == "cuda":
        check(torch.cuda.is_available() and torch.version.cuda, "请求 CUDA，但当前解释器没有可用 CUDA 设备")
        check(os.environ.get("CUBLAS_WORKSPACE_CONFIG") in (":4096:8", ":16:8"), "缺少确定性 cuBLAS 配置")
        if "bf16" in dtypes:
            check(torch.cuda.is_bf16_supported(including_emulation=False), "显卡不支持原生 bf16")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                         text=True, timeout=15).splitlines()
        check(driver and len(set(driver)) == 1, "无法确认 NVIDIA 驱动版本")
        env.update(gpu=torch.cuda.get_device_name(), device_index=torch.cuda.current_device(),
                   capability=list(torch.cuda.get_device_capability()),
                   driver=driver[0], cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                   tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32,
                   workspace=os.environ["CUBLAS_WORKSPACE_CONFIG"])
    torch.manual_seed(seed)
    return env


def locate(request, overrides=None):
    paths = {}
    for key in ("checkpoint", "data"):
        value = (overrides or {}).get(key) or request[key]
        paths[key] = str((ROOT / value).resolve())
    return paths
