"""在干净目录检查已登记的 Lean 研究。只使用 Python 标准库。"""
import argparse
from contextlib import contextmanager
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
STUDIES = ROOT / "studies"
REGISTRY = ROOT / "registry.json"
SOURCES = ROOT / "sources.json"
RUNS = ROOT / "runs"
COMMON = ("lean-toolchain", "lake-manifest.json", "Framework.lean", "Audit.lean", "verify.py")
SPEC = ("study.json", "Spec.lean")
KINDS = {"Under": "条件定理，含前提实例", "Refute": "存在反例", "Prop": "命题"}


class Rejected(Exception):
    """结论不能登记为通过，原因会进入复核记录。"""


def require(condition, reason):
    if not condition:
        raise Rejected(reason)


def unique(pairs):
    result = {}
    for key, val in pairs:
        require(key not in result, "JSON 键重复 " + key)
        result[key] = val
    return result


def decode(data):
    return json.loads(data.decode("utf-8-sig"), object_pairs_hook=unique)


def load(path):
    return decode(path.read_bytes())


def write_json(path, obj):
    # 新生成的同一份 JSON 在 Windows 和 Linux 必须逐字节一致。
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def identifier(name):
    require(isinstance(name, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name),
            "标识符用英文字母开头，仅含字母、数字和下划线")
    return name


def metadata(blob):
    obj = decode(blob)
    require(isinstance(obj, dict) and set(obj) == {"title", "scope", "goals"},
            "study.json 必须含 title、scope、goals 三项")
    goals = obj["goals"]
    require(isinstance(goals, dict) and goals, "命题清单不能为空")
    for name in goals:
        identifier(name)
    for value in [obj["title"], obj["scope"], *goals.values()]:
        require(isinstance(value, str) and value.strip(), "标题、范围和各命题说明不能为空")
    return obj


def sha(data):
    return hashlib.sha256(data).hexdigest()


def hashes(blobs):
    return {name: sha(data) for name, data in blobs.items()}


def manifest(folder, inputs):
    digests = inputs.copy()
    for name in ("result.json", "报告.md", "check.log"):
        digests[name] = sha((folder / name).read_bytes())
    return "".join(f"{digest}  {name}\n" for name, digest in sorted(digests.items())).encode()


ENV_FILES = ("lean-toolchain", "lake-manifest.json", "torchlean.lock.json")


def locked_inputs(files):
    return {key: files[key].decode("utf-8") for key in ENV_FILES if key in files}


def save_environment(folder, files):
    # 锁里的原始字节已逐项进入 fingerprint。迁移必须另建课题。
    path = folder / "environment.lock.json"
    if not path.exists():
        with path.open("x", encoding="utf-8") as out:
            json.dump(locked_inputs(files), out, indent=2, ensure_ascii=False)


def snapshot(name, table=None, source=None):
    files = {f: (ROOT / f).read_bytes() for f in COMMON}
    if table is not None:
        from table_model import build
        files["input.json"] = table.read_bytes()
        files["table_model.py"] = (ROOT / "table_model.py").read_bytes()
        model = None
        if source is not None:
            study = source_snapshot(source)
            pin = fingerprint(study)
            require(registry(SOURCES).get(source) == pin, f"{source} 未登记来源或来源指纹不符")
            files.update({f: study[f] for f in ENV_FILES if f in study})
            files["Source.lean"] = study["Source.lean"]
            info = metadata(study["study.json"])
            info["scope"] = f"来源课题 {source}，含 Source.lean 的来源登记值为 {pin}。{info['scope']}"
            model = (study["Spec.lean"].decode() + "\n" + files["Source.lean"].decode(),
                     study["Proof.lean"].decode(), info)
        files.update(build(decode(files["input.json"]), model))
    else:
        folder = STUDIES / identifier(name)
        for f in (*SPEC, "Proof.lean"):
            files[f] = (folder / f).read_bytes()
    # 常规课题不加载模型库。实际导入由 Audit 从编译产物再次核对。
    if re.search(rb"(?m)^[ \t]*import[ \t]+TorchLean\.", files["Spec.lean"]):
        files["torchlean_deps.py"] = (ROOT / "torchlean_deps.py").read_bytes()
        files.setdefault("torchlean.lock.json", b"")
    if table is None and (folder / "environment.lock.json").exists():
        locks = load(folder / "environment.lock.json")
        require(set(locks) == set(locked_inputs(files)) and all(isinstance(v, str) for v in locks.values()),
                "课题环境锁与依赖集合不一致")
        files.update({f: data.encode("utf-8") for f, data in locks.items()})
    elif files.get("torchlean.lock.json") == b"":
        files["torchlean.lock.json"] = (ROOT / "torchlean.lock.json").read_bytes()
    return files


def source_snapshot(name):
    files = snapshot(name)
    require(registry().get(name) == fingerprint(files), f"来源课题 {name} 未登记或命题指纹不符")
    files["Source.lean"] = (STUDIES / name / "Source.lean").read_bytes()
    return files


def fingerprint(files):
    # 固定问题、基础定义、版本和中文范围。证明允许反复修改，每个版本都必须重验。
    items = {f: files[f] for f in ("lean-toolchain", "lake-manifest.json", "Framework.lean", *SPEC)}
    for f in ("Source.lean", "torchlean.lock.json"):
        if f in files:
            items[f] = files[f]
    return sha(json.dumps(hashes(items), sort_keys=True).encode())


def registry(path=REGISTRY):
    table = load(path)
    require(isinstance(table, dict), f"{path.name} 结构有误")
    for key, val in table.items():
        identifier(key)
        require(isinstance(val, str) and re.fullmatch("[a-f0-9]{64}", val), "无效指纹 " + key)
    return table


@contextmanager
def registration_lock():
    """让 pin 串行读写。全套复核可选同一把锁，进程退出时系统自动释放。"""
    RUNS.mkdir(exist_ok=True)
    with (RUNS / ".registration.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            waiting = False
            while True:
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except PermissionError:
                    if not waiting:
                        print("正在等待登记或全套复核结束。草稿检查可继续使用。", flush=True)
                        waiting = True
                    time.sleep(1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


@registration_lock()
def pin(name, replaces, source=False):
    files = source_snapshot(name) if source else snapshot(name)
    info = metadata(files["study.json"])
    path = SOURCES if source else REGISTRY
    table = registry(path)
    kind = "来源" if source else "命题"
    old, new = table.get(name), fingerprint(files)
    require(old != new, f"该{kind}版本已经登记")
    require(old == replaces, f"变更{kind}需要显式给出 --replaces {old}。请先审查范围和原命题差异。")
    if not source:
        save_environment(STUDIES / name, files)
        require(snapshot(name) == files, "登记期间课题或环境已变化")
    table[name] = new
    tmp = path.with_suffix(".tmp")
    write_json(tmp, table)
    tmp.replace(path)
    print(f"已登记{kind} {name}  {info['title']}  {new}，尚未验证新版本。")


def package_directory(files):
    version = files["lean-toolchain"].decode().strip().split(":v")[-1]
    base = ROOT if version == "4.36.0" else ROOT / "environments" / version
    return Path(os.getenv("RESEARCH_PACKAGES", base / ".lake/packages")).resolve()


def environment(files, log):
    version = files["lean-toolchain"].decode().strip()
    require(re.fullmatch(r"leanprover/lean4:v[0-9]+\.[0-9]+\.[0-9]+(?:-rc[0-9]+)?", version),
            "需要固定的 Lean 版本")
    toolchain = version.replace("/", "--").replace(":", "---")
    home = Path(os.getenv("ELAN_HOME", Path.home() / ".elan"))
    lean = Path(os.getenv("RESEARCH_LEAN", home / "toolchains" / toolchain / "bin" /
                          ("lean.exe" if os.name == "nt" else "lean"))).resolve()
    require(lean.is_file(), f"要求 {version}。未找到 {lean}，可运行 elan toolchain install {version} 或设置 RESEARCH_LEAN。首次初始化可用 init --lean 版本号")
    env = os.environ.copy()
    env["LEAN_SYSROOT"] = str(lean.parent.parent)
    env["PATH"] = str(lean.parent) + os.pathsep + env["PATH"]
    libs = []
    if b"Mathlib" in files["Spec.lean"] or "torchlean.lock.json" in files:
        packages = package_directory(files)
        log.write(f"数学库目录 {packages}\n")
        for pkg in decode(files["lake-manifest.json"])["packages"]:
            require(re.fullmatch(r"[A-Za-z0-9_-]+", pkg["name"]) and re.fullmatch("[0-9a-f]{40}", pkg["rev"]),
                    "数学库依赖名称或版本无效")
            folder = packages / pkg["name"]
            require((folder / ".git").exists(), f"未找到带版本信息的数学库依赖 {folder}")
            rev = subprocess.run(["git", "-C", str(folder), "rev-parse", "HEAD"],
                                 text=True, capture_output=True, check=True, timeout=30).stdout.strip()
            require(rev == pkg["rev"], f"{folder.name} 版本不符 {rev}，要求 {pkg['rev']}")
            dirty = subprocess.check_output(["git", "-C", str(folder), "status", "--porcelain", "-uall"], timeout=30)
            require(not dirty, f"{folder.name} 有未登记的源码改动")
            log.write(f"{folder.name} {rev}\n")
            lib = folder / ".lake/build/lib/lean"
            if lib.is_dir():
                libs.append(str(lib))
    if "torchlean.lock.json" in files:
        from torchlean_deps import checked_library
        libs.append(str(checked_library(files, log)))
    env["LEAN_PATH"] = os.pathsep.join(["."] + libs)
    return lean, env, version.split(":v")[1]


# 这段启动代码由核验进程在加载时保存，编译期间不从工作目录再次导入。
# 只限制编译进程派生子进程，不能隔离同账号的任意文件或网络访问。
COMPILER_GUARD = """
import ctypes as c, os, sys, subprocess
if sys.platform == 'win32':
    from ctypes import wintypes as w
    class Limits(c.Structure):
        _fields_ = [('process', c.c_int64), ('job', c.c_int64), ('flags', w.DWORD),
                    ('min', c.c_size_t), ('max', c.c_size_t), ('active', w.DWORD),
                    ('affinity', c.c_size_t), ('priority', w.DWORD), ('scheduling', w.DWORD)]
    api = c.WinDLL('kernel32', use_last_error=True)
    api.CreateJobObjectW.restype = w.HANDLE
    job = w.HANDLE(api.CreateJobObjectW(None, None))
    # 仅启动器和一个 Lean，禁止脱离作业。启动器退出时终止作业内剩余进程。
    class Extended(c.Structure):
        _fields_ = [('basic', Limits), ('io', c.c_uint64 * 6), ('memory', c.c_size_t * 4)]
    cap = Extended(basic=Limits(flags=0x2008, active=2))
    if (not job or not api.SetInformationJobObject(job, 9, c.byref(cap), c.sizeof(cap))
            or not api.AssignProcessToJobObject(job, w.HANDLE(-1))):
        raise c.WinError(c.get_last_error())
    sys.exit(subprocess.call(sys.argv[1:]))
if sys.platform.startswith('linux'):
    import errno
    lib = c.CDLL('libseccomp.so.2')
    lib.seccomp_init.restype = c.c_void_p
    ctx = c.c_void_p(lib.seccomp_init(0x7fff0000))
    if not ctx: raise OSError('seccomp_init failed')
    class Filter(c.Structure):
        _fields_ = [('arg', c.c_uint), ('op', c.c_int), ('mask', c.c_uint64), ('value', c.c_uint64)]
    for name in (b'fork', b'vfork', b'clone3', b'clone'):
        nr = lib.seccomp_syscall_resolve_name(name)
        if nr < 0: continue
        # 允许普通线程。clone3 返回 ENOSYS 让 libc 改用参数可检查的 clone。
        cond = [Filter(0, 7, 0x10000, 0)] if name == b'clone' else []
        action = 0x50000 | (errno.ENOSYS if name == b'clone3' else errno.EPERM)
        if lib.seccomp_rule_add(ctx, action, nr, len(cond), *cond): raise OSError('seccomp rule failed')
    if lib.seccomp_load(ctx): raise OSError('seccomp_load failed')
    os.execv(sys.argv[1], sys.argv[1:])
"""


def confirm_version(version, expected):
    require(version.startswith(f"Lean (version {expected},"), f"Lean 版本不匹配，要求 {expected}，实际 {version}")


def certify(files, info, directory, log):
    lean, env, expected = environment(files, log)

    def run(*args, cwd=directory, source=None, compile_module=False):
        log.write(f"\n> {lean} {' '.join(args)}\n")
        log.flush()
        cmd = [str(lean), *args]
        if compile_module and sys.platform.startswith(("win32", "linux")):
            cmd = [sys.executable, "-I", "-S", "-c", COMPILER_GUARD, *cmd]
        proc = subprocess.run(cmd, cwd=cwd, env=env, input=source,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=360)
        output = proc.stdout.decode("utf-8", errors="replace")
        log.write(output)
        if proc.returncode:
            raise Rejected(f"Lean 退出码 {proc.returncode}\n{output.strip()}")
        return output.strip()

    log.write(f"编译器 SHA256 {sha(lean.read_bytes())}\n")
    version = run("--version")
    confirm_version(version, expected)
    inputs = {f: files[f] for f in ("Framework.lean", "Spec.lean", "Proof.lean", "decision.txt") if f in files}
    log.write(f"审计器 stdin SHA256 {sha(files['Audit.lean'])}，编译平台 {sys.platform}\n")
    for f, data in inputs.items():
        (directory / f).write_bytes(data)
    for name in ("Framework", "Spec", "Proof"):
        out, index = name + ".olean", name + ".ilean"
        # include_str 按源文件所在目录读取，命令行需明确给出该目录。
        run("-E", "hasSorry", "-o", out, "-i", index, "./" + name + ".lean", compile_module=True)
        require(not os.path.lexists(directory / "Audit.lean"), "编译期间文件改变 Audit.lean")
        for filename, blob in inputs.items():
            require((directory / filename).read_bytes() == blob, f"编译期间文件改变 {filename}")
        inputs[out] = (directory / out).read_bytes()
        inputs[index] = (directory / index).read_bytes()
    # 审计只从可信的库路径加载依赖。本地产物由 Audit 显式读取。
    _, _, libs = env["LEAN_PATH"].partition(os.pathsep)
    if libs:
        env["LEAN_PATH"] = libs
    else:
        del env["LEAN_PATH"]
    modules = []
    if "torchlean.lock.json" in files:
        modules = decode(files["torchlean.lock.json"])["modules"]
    # 仅复制进程内已保存的编译产物。审计器从 stdin 读取，不执行可写目录中的同名文件。
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        artifacts = {k: v for k, v in inputs.items() if k.endswith((".olean", ".ilean"))}
        for k, v in artifacts.items():
            (work / k).write_bytes(v)
        output = run("-DwarningAsError=true", "--stdin", "--run", "Audit.lean", *modules, *info["goals"],
                     cwd=work, source=files["Audit.lean"])
        require(set(p.name for p in work.iterdir()) == artifacts.keys() and
                all((work / k).read_bytes() == v for k, v in artifacts.items()), "内核重验期间产物改变")
        require(not os.path.lexists(directory / "Audit.lean") and
                all((directory / k).read_bytes() == v for k, v in inputs.items()), "内核重验期间编译目录改变")
    result = json.loads(output, object_pairs_hook=unique)
    require(isinstance(result, dict) and isinstance(result.get("goals"), list) and
            all(isinstance(g, dict) and isinstance(g.get("explicit"), str) and g["explicit"].strip()
                and "⋯" not in g["explicit"] and "⋯" not in g.get("statement", "⋯") for g in result["goals"]),
            "内核报告缺少完整公式")
    require([g["id"] for g in result["goals"]] == list(info["goals"]), "内核报告未覆盖全部命题")
    result["version"] = version
    return result


def literal(value):
    # 题名和条件按原文显示。反斜杠和竖线一起转义，避免表格错列。
    line = re.sub(r"([\\`*_\[\]<>|~#&$^+=:])", r"\\\1", " ".join(value.splitlines()))
    # 两道题可能只差一个空格，普通 HTML 会折叠连续空格。
    return re.sub(r" (?= )", "&#160;", line)


def markdown(record, info):
    text = [f"# {record['name']}　{record['status']}", "",
            f"{record['time']} · [完整输出](check.log) · [机器记录](result.json) · [文件指纹](SHA256SUMS)", ""]
    if record["status"] != "拒绝":
        text += ["本页只给出所列形式命题的检查状态。题意待独立复核，未由此核验任何 PyTorch 实验。", ""]
    if "compiler_guard" in record:
        text += ["编译子进程限制　" + record["compiler_guard"] + "。同账号文件系统未隔离。", ""]
    if info:
        text += [f"## {literal(info['title'])}", "", "**适用范围**　" + literal(info["scope"]), "",
                 "[原始题目与说明](study.json)", ""]
    if "torchlean.lock.json" in record.get("sha256", {}):
        text += ["[TorchLean 和 FloatLib 的版本与准入模块](torchlean.lock.json) · "
                 "[依赖检查程序](torchlean_deps.py)", ""]
    if record["status"] == "拒绝":
        text.extend("    " + line for line in record["reason"].splitlines())
    else:
        r = record["audit"]
        if "input.json" in record["sha256"]:
            text += ["[原始候选表](input.json) · [决定文件](decision.txt)", ""]
        if "Source.lean" in record["sha256"]:
            text += ["[候选的生成规则与覆盖证明](Source.lean)", ""]
        text += [f"内核重验了 {r['replayed']} 个本地声明。执行用的 {len(r['runtimeOnly'])} 个副本未进入证明环境。", "",
                 "| 形式命题 | 中文索引，需与下方公式核对 | 最外层形式 | 依赖公理 |",
                 "|---|---|---|---|"]
        for g in r["goals"]:
            desc = literal(info["goals"][g["id"]])
            text.append(f"| Goal.{g['id']} | {desc} | {KINDS[g['kind']]} | "
                        f"{', '.join(g['axioms']) or '无'} |")
        text += ["", "## 实际证明的命题", "",
                 "请逐条核对变量类型、量词顺序和前提。Lean 从内核重验过的定义打印公式，"
                 "下方同时显示运算符实际调用的常量、类型和实例。完整定义见 [Spec.lean](Spec.lean)，"
                 "`Under` 和 `Refute` 见 [Framework.lean](Framework.lean)。"]
        for g in r["goals"]:
            text += ["", f"### Goal.{g['id']}", ""]
            text.extend("    " + line for line in g["statement"].splitlines())
            text += ["", "显式参数与运算实例（请核对自定义加法、除法等）", ""]
            text.extend("    " + line for line in g["explicit"].splitlines())
        text += ["", "[查看证明](Proof.lean)", "",
                 "这里只检查 Lean 命题。中文释义、建模与实物的对应、外部数据来源须另行核对。", "", r["version"]]
    return "\n".join(text) + "\n"


def verify(name, expected, draft=False, table=None, source=None):
    now = datetime.datetime.now().astimezone()
    mode = "table" if table is not None else ("draft" if draft else "check")
    dest = RUNS / mode / identifier(name) / now.strftime("%Y%m%d-%H%M%S-%f")
    dest.mkdir(parents=True)
    record = {"name": name, "time": now.isoformat(), "status": "拒绝", "pin": expected}
    info = None
    start = time.monotonic()
    print(f"正在检查 {name}　{dest.relative_to(ROOT)}", flush=True)
    with (dest / "check.log").open("w", encoding="utf-8") as log:
        try:
            files = snapshot(name, table, source)
            record["sha256"] = hashes(files)
            for f, blob in files.items():
                (dest / f).write_bytes(blob)
            info = metadata(files["study.json"])
            if table is not None:
                require("decision" in info["goals"], "候选表缺少决定命题")
                require(files.get("decision.txt") in (b"accept", b"reject"), "决定文件缺失或内容无效")
            actual = fingerprint(files)
            if mode == "check":
                require(actual == expected, f"命题指纹不符。登记值 {expected}，现在为 {actual}")
            with tempfile.TemporaryDirectory(dir=dest) as tmp:
                audit = certify(files, info, Path(tmp), log)
            require(files == snapshot(name, table, source), "检查期间源文件改变")
            require(all((dest / f).read_bytes() == data for f, data in files.items()),
                    "检查期间存档副本改变")
            if mode == "check":
                require(expected == registry().get(name), "检查期间登记信息改变")
            status = "草稿通过" if draft else "通过"
            if table is not None:
                status = "已验证拒绝依据" if files["decision.txt"] == b"reject" else "候选表已核验"
                for desc in info["goals"].values():
                    print(desc)
            record.update(status=status, audit=audit,
                          compiler_guard={"win32": "Windows 作业对象", "linux": "Linux seccomp"}.get(
                              sys.platform, "当前平台未启用"))
            print(f"{name}　{record['status']}　{len(audit['goals'])} 条命题，"
                  f"{audit['replayed']} 个声明", flush=True)
        except (Rejected, OSError, ValueError, subprocess.SubprocessError) as exc:
            reason = str(exc)
            if isinstance(exc, subprocess.TimeoutExpired) and exc.output:
                log.write(exc.output.decode("utf-8", errors="replace"))
            record["reason"] = reason
            log.write(f"\n拒绝　{reason}\n")
            print(f"{name}　拒绝　{reason[:1500]}\n原始记录 {dest / 'check.log'}", flush=True)
    record["seconds"] = round(time.monotonic() - start, 2)
    write_json(dest / "result.json", record)
    (dest / "报告.md").write_text(markdown(record, info), encoding="utf-8")
    (dest / "SHA256SUMS").write_bytes(manifest(dest, record.get("sha256", {})))
    return {"拒绝": 1, "已验证拒绝依据": 2}.get(record["status"], 0)


def current(name, expected):
    # 仅用于查历史。发布结论必须用 check 重跑。
    folders = sorted((RUNS / "check" / name).glob("*/"), reverse=True)
    if not folders:
        return "未运行"
    folder = folders[0]
    receipt = folder / "result.json"
    if not receipt.exists():
        return "检查未完成"
    files = snapshot(name)
    try:
        saved = {f: sha((folder / f).read_bytes()) for f in files}
        if manifest(folder, saved) != (folder / "SHA256SUMS").read_bytes():
            return "存档不一致"
    except FileNotFoundError:
        return "存档不一致，文件缺失"
    r = load(receipt)
    if r.get("name") != name or r.get("sha256") != saved:
        return "存档不一致"
    if r.get("pin") != expected or saved != hashes(files):
        return "记录已过期"
    if "torchlean.lock.json" in files and r["status"] == "通过":
        from torchlean_deps import checked_library
        try:
            checked_library(files)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            return f"依赖检查失败 {exc}"
    return r["status"]


def create(name):
    folder = STUDIES / identifier(name)
    folder.mkdir(parents=True)
    write_json(folder / "study.json", {
        "title": "填写要核查的研究问题", "scope": "填写模型、适用范围、未覆盖的情况",
        "goals": {"main": "填写待证明的精确结论"}})
    (folder / "Spec.lean").write_text(
        "import Framework\n\n-- 用真实问题替换此示例。\n"
        "def Goal.main : Prop := Under (fun n : Nat => 0 < n) (fun n => n < n + n)\n",
        encoding="utf-8")
    (folder / "Proof.lean").write_text(
        "import Spec\n\ntheorem Answer.main : Goal.main := by\n"
        "  -- 先给出满足前提的例子，再证明一般情形。\n  done\n", encoding="utf-8")
    print(f"已创建草稿 {folder}，未登记。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    query = sub.add_parser("table", help="从候选表生成命题和证明，检查后报告结果")
    query.add_argument("file", type=Path)
    query.add_argument("--source", metavar="课题名", help="同时核验已登记课题、候选覆盖、名称和逐行输出")
    for cmd, help_text in (("new", "新建草稿"), ("draft", "检查草稿，不签发正式结果"),
                           ("pin", "固定命题与范围，不能代替验证")):
        p = sub.add_parser(cmd, help=help_text)
        p.add_argument("name")
        if cmd == "pin":
            p.add_argument("--source", action="store_true", help="单独固定本课题及 Source.lean 的联合指纹")
            p.add_argument("--replaces", help="有意更改研究问题时，给出原 64 位指纹")
    for cmd, doc in (("check", "从源码重验，默认全部已登记课题"), ("status", "核对上次记录是否过期")):
        sub.add_parser(cmd, help=doc).add_argument("names", nargs="*")
    args = parser.parse_args()
    if args.cmd == "new":
        create(args.name)
    elif args.cmd == "pin":
        pin(args.name, args.replaces, args.source)
    elif args.cmd == "draft":
        return verify(args.name, None, draft=True)
    elif args.cmd == "table":
        return verify("Finite", None, table=args.file, source=args.source)
    else:
        table = registry()
        names = args.names or list(table)
        require(names and len(names) == len(set(names)), "检查列表为空或重复")
        ok = True
        for name in names:
            require(name in table, f"未登记课题 {name}，请先以 draft 试验")
            if args.cmd == "check":
                ok = (verify(name, table[name]) == 0) and ok
            else:
                state = current(name, table[name])
                print(f"{name}　{state}　{table[name]}")
                ok = ok and state == "通过"
        return int(not ok)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    try:
        sys.exit(main())
    except (Rejected, OSError, ValueError) as err:
        sys.exit(f"未通过　{err}")
