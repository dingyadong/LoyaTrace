"""在独立 Lake 目录构建 TorchLean 的 Lean 模块。正式检查只读本地依赖。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
LOCK = "torchlean.lock.json"
PACKAGE = "loyatrace_torchlean"


def workspace(files):
    version = files["lean-toolchain"].decode().strip()
    if not re.fullmatch(r"leanprover/lean4:v\d+\.\d+\.\d+(?:-rc\d+)?", version):
        raise ValueError("需要固定 Lean 版本")
    base = ROOT if version == "leanprover/lean4:v4.36.0" else ROOT / "environments" / version.split(":v")[1]
    return base / ".lake/torchlean"


def lockfile(files):
    lock = json.loads(files[LOCK])
    if set(lock) != {"TorchLean", "FloatLib", "modules"} or not all(
            re.fullmatch("[0-9a-f]{40}", lock[name]) for name in ("TorchLean", "FloatLib")):
        raise ValueError("TorchLean 和 FloatLib 必须固定到完整提交号")
    modules = lock["modules"]
    if not modules or not all(re.fullmatch(r"TorchLean(\.[A-Za-z][A-Za-z0-9_]*)+", m) for m in modules):
        raise ValueError("只允许明确列出的 TorchLean 子模块")
    return lock


def checkout(name, rev, work):
    folder = work / name
    if folder.exists():
        return  # 已有目录只检查，不切换版本或覆盖编辑
    # 下载中断时不留下占用正式目录名的半成品。
    with tempfile.TemporaryDirectory(dir=work) as temp:
        repo = Path(temp) / name
        repo.mkdir()

        def git(*args):
            subprocess.run(["git", *args], cwd=repo, check=True)

        git("init", "-q")
        git("config", "core.autocrlf", "false")
        git("config", "core.longpaths", "true")
        git("remote", "add", "origin", f"https://github.com/lean-dojo/{name}.git")
        tls = ["-c", "http.sslBackend=openssl"] if os.name == "nt" else []
        git(*tls, "-c", "http.version=HTTP/1.1", "fetch", "--depth=1", "--no-tags", "origin", rev)
        git("checkout", "--detach", rev)
        repo.rename(folder)


def check_sources(files, lock):
    work = workspace(files)
    shared = {p["name"]: p["rev"] for p in json.loads(files["lake-manifest.json"])["packages"]}
    for name in ("TorchLean", "FloatLib"):
        folder = work / name
        if not (folder / ".git").is_dir():
            raise ValueError(f"缺少 {name}，请先运行 python torchlean_deps.py")
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=folder, timeout=30)
        if head.decode().strip() != lock[name]:
            raise ValueError(f"{name} 提交不符，要求 {lock[name]}")
        if subprocess.check_output(["git", "status", "--porcelain", "-uall"], cwd=folder, timeout=30):
            raise ValueError(f"{name} 源码有本地改动")
        if (folder / "lean-toolchain").read_bytes().strip() != files["lean-toolchain"].strip():
            raise ValueError(f"{name} 要求的 Lean 版本不一致")
        deps = json.loads((folder / "lake-manifest.json").read_bytes())["packages"]
        pins = {p["name"]: p["rev"] for p in deps}
        if not shared.items() <= pins.items():
            raise ValueError(f"{name} 与研究项目的数学库版本不一致")
        if name == "TorchLean" and pins.get("floatlib") != lock["FloatLib"]:
            raise ValueError("FloatLib 版本与 TorchLean 的依赖清单不符")


def artifacts(files, lock):
    lib = workspace(files) / ".lake/build/lib/lean"
    # 包括 Lean 按需加载的私有声明和解释执行所用的 IR 与签名文件。缺失、新增、修改均会改变清单。
    result = {LOCK: hashlib.sha256(files[LOCK]).hexdigest()}
    suffixes = {".olean", ".server", ".private", ".ir", ".dll", ".so", ".dylib"}
    for path in lib.rglob("*"):
        if path.suffix in suffixes or path.name.endswith(".ir.sig"):
            result[path.relative_to(lib).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    for name in result:
        if name.endswith(".ir") and name + ".sig" not in result:
            raise ValueError(f"缺少 Lean 解释器需要的 {name}.sig，请重新构建依赖")
    for mod in lock["modules"]:
        if mod.replace(".", "/") + ".olean" not in result:
            raise ValueError(f"缺少 {mod} 的编译产物")
    return result


def checked_library(files, log=None):
    lock = lockfile(files)
    check_sources(files, lock)
    receipt_path = workspace(files) / "artifacts.json"
    if not receipt_path.is_file():
        raise ValueError("缺少 TorchLean 构建记录，请先运行 python torchlean_deps.py")
    receipt = receipt_path.read_bytes()
    if artifacts(files, lock) != json.loads(receipt):
        raise ValueError("TorchLean 或 FloatLib 的编译产物或版本锁与构建记录不一致，请核对源码后重跑 python torchlean_deps.py")
    if log:
        for name in ("TorchLean", "FloatLib"):
            log.write(f"{name} {lock[name]}\n")
        log.write(f"构建清单 SHA256 {hashlib.sha256(receipt).hexdigest()}\n")
    return workspace(files) / ".lake/build/lib/lean"


def setup(version=None):
    from verify import environment, write_json
    base = ROOT
    if version:
        if not re.fullmatch(r"\d+\.\d+\.\d+(?:-rc\d+)?", version):
            raise ValueError("无效的 Lean 版本")
        base = ROOT / "environments" / version
    files = {"lean-toolchain": f"leanprover/lean4:v{version}\n".encode() if version else
             (ROOT / "lean-toolchain").read_bytes(), "lake-manifest.json": (base / "lake-manifest.json").read_bytes()}
    work = workspace(files)
    lean, env, version = environment({**files, "Spec.lean": b"import Mathlib"}, sys.stdout)
    if not subprocess.check_output([str(lean), "--version"], env=env).decode().startswith(
            f"Lean (version {version},"):
        raise ValueError("Lean 版本与项目不一致")
    files[LOCK] = (base / LOCK).read_bytes()
    lock = lockfile(files)
    work.mkdir(parents=True, exist_ok=True)
    for name in ("TorchLean", "FloatLib"):
        checkout(name, lock[name], work)
    check_sources(files, lock)
    # 只借用已有数学库的编译目录，不在共享目录执行 lake update。
    config = f"""name = "{PACKAGE}"

[leanOptions]
autoImplicit = false
relaxedAutoImplicit = false
pp.unicode.fun = true

[[lean_lib]]
name = "FloatLib"
srcDir = "FloatLib"

[[lean_lib]]
name = "TorchLean"
srcDir = "TorchLean"
"""
    for i, lib in enumerate(env.pop("LEAN_PATH").split(os.pathsep)[1:]):
        dep = work / f"deps{i}"
        dep.mkdir(exist_ok=True)
        path = json.dumps(Path(lib).as_posix(), ensure_ascii=False)
        (dep / "lakefile.toml").write_text(f'name = "{dep.name}"\nleanLibDir = {path}\n', encoding="utf-8")
        config += f'[[require]]\nname = "{dep.name}"\npath = "{dep.name}"\n'
    (work / "lakefile.toml").write_text(config, encoding="utf-8")
    lake = lean.with_name("lake" + lean.suffix)
    env.setdefault("LEAN_NUM_THREADS", "6")
    targets = ["+" + m + ":olean" for m in lock["modules"]]
    subprocess.run([str(lake), "--no-ansi", "--update", "--fail-fast", "--rehash", "build", *targets],
                   cwd=work, env=env, check=True)
    check_sources(files, lock)
    write_json(work / "artifacts.json", artifacts(files, lock))
    print("已构建并记录", *lock["modules"])


if __name__ == "__main__":
    from verify import Rejected
    try:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--lean")
        setup(parser.parse_args().lean)
    except (OSError, ValueError, Rejected, subprocess.SubprocessError) as exc:
        sys.exit(f"TorchLean 准备失败　{exc}")
