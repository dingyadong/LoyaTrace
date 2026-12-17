"""按白名单打包单个课题或运行记录，不自动解压或执行归档代码。"""
from datetime import datetime
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile, ZIP_DEFLATED, ZIP_STORED

from check_all import formal_record
from verify import ROOT, RUNS, Rejected, decode, environment, fingerprint, identifier, load, package_directory
from verify import COMMON, SPEC, certify, hashes, manifest, metadata, registry, require, snapshot, write_json


def stream_hash(stream):
    h = sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(block)
    return h.hexdigest()


def file_hash(path):
    with path.open("rb") as stream:
        return stream_hash(stream)


def tree(path, prefix):
    for file in sorted(path.rglob("*")):
        if file.is_file():
            require(file.resolve().is_relative_to(path.resolve()), f"文件指向目录外 {file}")
            yield prefix + "/" + file.relative_to(path).as_posix(), file


def package_sources(folder, prefix, offline):
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=folder).decode().split("\0")
    for name in filter(None, tracked):
        path = folder / name
        require(path.resolve().is_relative_to(folder.resolve()) and path.is_file(), f"依赖文件无效 {path}")
        yield f"{prefix}/{name}", path
    if offline:
        yield from tree(folder / ".lake/build/lib/lean", prefix + "/.lake/build/lib/lean")


def study_files(name, level):
    files = snapshot(identifier(name))
    pin = registry().get(name)
    require(pin == fingerprint(files), "当前课题未登记或命题已变化")
    runs = sorted((RUNS / "check" / name).glob("*/"))
    require(runs, "请先正式重验课题")
    folder = runs[-1]
    formal_record(folder, name, pin)
    for f in (*files, "check.log", "result.json", "报告.md", "SHA256SUMS"):
        yield "proof/" + f, folder / f
    if level != "light":
        lean, env, version = environment(files, StringIO())
        actual = subprocess.check_output([str(lean), "--version"], env=env).decode().strip()
        require(actual == load(folder / "result.json")["audit"]["version"], "正式记录与本地 Lean 构建不同")
        offline = level == "offline"
        if b"Mathlib" in files["Spec.lean"] or "torchlean.lock.json" in files:
            for pkg in decode(files["lake-manifest.json"])["packages"]:
                key = pkg["name"]
                yield from package_sources(package_directory(files) / key, f"packages/{key}", offline)
        if "torchlean.lock.json" in files:
            from torchlean_deps import workspace
            base = workspace(files)
            for key in ("TorchLean", "FloatLib"):
                yield from package_sources(base / key, "torchlean/" + key, False)
            if offline:
                yield "torchlean/artifacts.json", base / "artifacts.json"
                yield from tree(base / ".lake/build/lib/lean", "torchlean/.lake/build/lib/lean")
        if offline:
            path = lean.parent.parent
            require((path / "lib/lean").is_dir() and (path / "bin").is_dir(), "需要独立的 Lean 工具链目录")
            for key in ("bin", "lib", "include", "share"):
                yield from tree(path / key, "lean/" + key)
            for f in path.glob("LICENSE*"):
                yield "lean/" + f.name, f
    formal_record(folder, name, pin)


def bridge_files(folder, level):
    from pytorch_bridge.history import replay
    plan, _ = replay(folder, verbose=False)
    if "schema" not in plan:
        allowed = {"plan.json", "request.json", "result.json", "报告.md", "SHA256SUMS"}
        allowed.update(f"raw-{d}.json" for d in plan["dtypes"])
        allowed.update(tag + ext for tag in [*plan["bindings"], "model"] for ext in (".log", ".exit.json"))
        require(allowed == {p.name for p in folder.iterdir()} and all(p.is_file() for p in folder.iterdir()),
                "旧版目录含未声明的文件")
    yield from tree(folder, "experiment/" + folder.name)
    if level != "light":
        require(level == "full", "模型完整包可选 full，offline 只用于 Lean 工具链")
        from pytorch_bridge.check import audit
        from pytorch_bridge.runtime import adapter, dependency_files, locate
        audit(folder)
        live = dict(plan, **locate(load(folder / "request.json")))
        for key, path in dependency_files(adapter(plan["adapter"]), live).items():
            if key in ("checkpoint", "data") or key.startswith("asset/"):
                require(file_hash(path) == plan["inputs"]["files"][key], "输入文件变化")
                yield "assets/" + ("data/" if key == "data" else "model/") + path.name, path
    replay(folder, verbose=False)


def archive(target, level):
    path = Path(target).resolve()
    members = bridge_files(path, level) if path.is_dir() else study_files(target, level)
    dest = RUNS / "archives" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    dest.mkdir(parents=True)
    staged = dest / "unfinished.zip"
    manifest = {}
    with ZipFile(staged, "x", compression=ZIP_STORED if level == "offline" else ZIP_DEFLATED) as bundle:
        for name, file in members:
            require(name not in manifest, f"归档文件重名 {name}")
            manifest[name] = file_hash(file)
            bundle.write(file, name)
        bundle.writestr("archive.json", json.dumps(dict(level=level, files=manifest), sort_keys=True))
    inspect(staged)
    final = dest / "LoyaTrace.zip"
    staged.rename(final)
    print("本地归档", final)
    return final


def inspect(file, trusted=None):
    actual = file_hash(file)
    require(trusted is None or actual == trusted.lower(), "归档与外部指纹不符")
    try:
        with ZipFile(file) as bundle:
            index = decode(bundle.read("archive.json"))
            files = index["files"]
            require(files and sorted(bundle.namelist()) == sorted([*files, "archive.json"]), "归档清单不一致")
            for name, expected in files.items():
                require(not PurePosixPath(name).is_absolute() and ".." not in PurePosixPath(name).parts
                        and "\\" not in name and ":" not in name, "无效归档路径")
                with bundle.open(name) as stream:
                    require(stream_hash(stream) == expected, f"归档文件不符 {name}")
    except BadZipFile as err:
        raise Rejected(f"归档损坏 {err}") from err
    print("清单一致", len(files), "个文件", "SHA256", actual)
    print("仅检查归档完整性，不执行其中的程序。")
    return index


def recheck_offline(file, trusted):
    """显式信任整包后在空目录重编译。独立重验不写入研究登记表。"""
    require(trusted, "执行归档程序需要独立取得的整包 SHA256")
    index = inspect(file, trusted)
    require(index["level"] == "offline" and "proof/result.json" in index["files"], "需要课题的 offline 归档")
    require(all(k.startswith(("proof/", "lean/")) for k in index["files"]),
            "含外部依赖的课题须另行恢复 Git 版本并用 prove --original-env 复核")
    dest = RUNS / "offline" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    dest.mkdir(parents=True)
    print("离线重验", dest, flush=True)
    status = dict(archive_sha256=trusted.lower(), status="未通过")
    try:
        with TemporaryDirectory(dir=dest) as tmp:
            base = Path(tmp)
            with ZipFile(file) as bundle:
                for key, expected in index["files"].items():
                    path = base / key
                    require(path.resolve().is_relative_to(base) and not path.exists(), "归档路径有冲突")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(bundle.read(key))
                    require(file_hash(path) == expected, f"解包期间内容改变 {key}")
            proof = base / "proof"
            files = {k: (proof / k).read_bytes() for k in (*COMMON, *SPEC, "Proof.lean")}
            record = load(proof / "result.json")
            require(b"Mathlib" not in files["Spec.lean"] and not (proof / "torchlean.lock.json").exists(),
                    "外部依赖须另行核对版本")
            require(record["status"] == "通过" and record["pin"] == fingerprint(files)
                    and record["sha256"] == hashes(files)
                    and manifest(proof, hashes(files)) == (proof / "SHA256SUMS").read_bytes(),
                    "正式证明归档与原命题或清单不符")
            lean = base / "lean/bin" / ("lean.exe" if os.name == "nt" else "lean")
            require(lean.is_file(), "归档缺少本平台的 Lean")
            compiler = file_hash(lean)
            require("编译器 SHA256 " + compiler in (proof / "check.log").read_text(encoding="utf8").splitlines(),
                    "归档编译器与正式检查记录不符")
            if os.name != "nt":
                lean.chmod(0o700)
            previous = os.environ.get("RESEARCH_LEAN")
            os.environ["RESEARCH_LEAN"] = str(lean)
            try:
                with (dest / "check.log").open("w", encoding="utf8") as log:
                    audit = certify(files, metadata(files["study.json"]), base, log)
            finally:
                if previous is None:
                    del os.environ["RESEARCH_LEAN"]
                else:
                    os.environ["RESEARCH_LEAN"] = previous
            require(audit == record["audit"], "离线重验与原内核报告不同")
            status.update(name=record["name"], pin=record["pin"], compiler_sha256=compiler, audit=audit)
        status["status"] = "离线重验与原内核报告一致"
    except (Rejected, OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        status["error"] = str(exc)
        raise
    finally:
        write_json(dest / "result.json", status)
    print(status["status"], dest / "result.json")
