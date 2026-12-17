"""在单独目录重验原版和目标版。兼容性报告永远不替代正式 check。"""
from datetime import datetime
from pathlib import Path
import re
import subprocess
import tempfile

from verify import (ROOT, RUNS, STUDIES, SPEC, Rejected, certify, fingerprint, hashes, identifier,
                    locked_inputs, metadata, pin, registration_lock, registry, require,
                    save_environment, sha, snapshot, verify, write_json)


def original(name):
    files = snapshot(name)
    require(registry().get(name) == fingerprint(files), "原命题、依赖或登记版本不符")
    return files


@registration_lock()
def lock(name):
    files = original(name)
    save_environment(STUDIES / name, files)
    require(original(name) == files, "课题环境锁不一致")
    print("课题环境已核对", name, files["lean-toolchain"].decode().strip())


def target_environment(files, version):
    require(re.fullmatch(r"\d+\.\d+\.\d+(?:-rc\d+)?", version), "请指定固定 Lean 版本，例如 4.37.0")
    path = ROOT / "environments" / version
    candidate = files.copy()
    candidate["lean-toolchain"] = f"leanprover/lean4:v{version}\n".encode()
    if b"Mathlib" in files["Spec.lean"] or "torchlean.lock.json" in files:
        for key in locked_inputs(files):
            if key != "lean-toolchain":
                require((path / key).is_file(), f"目标版需要独立依赖锁 {path / key}")
                candidate[key] = (path / key).read_bytes()
    return candidate


def compatibility(name, version, new_name=None):
    source = original(name)
    dest = RUNS / "migration" / name / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    dest.mkdir(parents=True)
    print("版本核验", dest, flush=True)
    result = dict(study=name, original_pin=fingerprint(source), requested=version,
                  status="未通过", equivalence="跨版本语义等价性未获证明，仍需独立审核")
    try:
        target = target_environment(source, version)
        for side, files in (("original", source), ("candidate", target)):
            folder = dest / side
            folder.mkdir()
            for key, data in files.items():
                (folder / key).write_bytes(data)
            with tempfile.TemporaryDirectory(dir=folder) as tmp, (folder / "check.log").open("w", encoding="utf8") as log:
                audit = certify(files, metadata(files["study.json"]), Path(tmp), log)
            require(all((folder / k).read_bytes() == v for k, v in files.items()), "核验期间副本有变动")
            result[side] = dict(pin=fingerprint(files), inputs=hashes(files), audit=audit)
        before, after = result["original"]["audit"], result["candidate"]["audit"]
        require(before["goals"] == after["goals"] and before["axioms"] == after["axioms"],
                "公式、目标或依赖公理不同，禁止直接迁移")
        require(source == original(name), "原始研究发生变化")
        result["status"] = "两版内核重验通过，显示的目标及公理一致"
        if new_name:
            require(fingerprint(source) != fingerprint(target), "同一命题环境无需迁移")
            path = STUDIES / identifier(new_name)
            require(new_name not in registry(), "目标课题已登记")
            path.mkdir()
            for f in (*SPEC, "Proof.lean"):
                (path / f).write_bytes(source[f])
            save_environment(path, target)
            require(snapshot(new_name) == target, "迁移副本与目标环境不一致")
            pin(new_name, None)
            require(original(new_name) == target, "登记后的迁移副本已变动")
            require(verify(new_name, fingerprint(target)) == 0, "新课题正式复核未通过")
            result["new_study"] = new_name
    except (Rejected, OSError, ValueError, subprocess.SubprocessError) as err:
        result.update(status="未通过", error=str(err))
        raise
    finally:
        write_json(dest / "result.json", result)
        files = sorted(f for f in dest.rglob("*") if f.is_file())
        (dest / "SHA256SUMS").write_text("".join(
            f"{sha(f.read_bytes())}  {f.relative_to(dest).as_posix()}\n" for f in files), encoding="utf8")
    print(result["status"], result["equivalence"])
