"""v0.02 的跨环境检查。测试用例只改各自创建的副本，不改用户登记或实验。"""
from datetime import datetime
from importlib.util import find_spec
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
from unittest.mock import patch
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pytorch_bridge.compare import paired
from pytorch_bridge.diagnose import bounds, choice, correct
from pytorch_bridge.evidence import seal
from pytorch_bridge.history import replay
from tools.archive import file_hash, inspect
from tools.claim_judge import predict
from tools.lean_versions import target_environment
from torchlean_deps import artifacts, workspace
from verify import COMMON, RUNS, Rejected, load, sha, write_json

BASE = RUNS / "tests" / datetime.now().strftime("%Y%m%d-%H%M%S-%f") / "portable"


def project(name):
    dest = BASE / name
    dest.mkdir(parents=True)
    for key in (*COMMON, "init.py", "check_all.py", "loyatrace.py", "VERSION", "requirements-llama.txt", "table_model.py",
                "examples/demo.json", "examples/demo.yaml", "examples/table.json"):
        (dest / key).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / key, dest / key)
    for key in ("tools", "pytorch_bridge", "pytorch_bridge/adapters"):
        (dest / key).mkdir()
        for f in (ROOT / key).iterdir():
            if f.suffix in (".py", ".json"):
                shutil.copyfile(f, dest / key / f.name)
    command(dest, "init", "--demo", "--config", "case.json")
    return dest


def command(folder, *args, code=0):
    proc = subprocess.run([sys.executable, "-B", "-X", "utf8", "loyatrace.py", *map(str, args)],
                          cwd=folder, capture_output=True, encoding="utf8", timeout=180)
    output = proc.stdout + proc.stderr
    with (folder / "console.log").open("a", encoding="utf8") as log:
        log.write(f"{args} exit {proc.returncode}\n{output}\n")
    if proc.returncode != code or "Traceback" in output:
        raise AssertionError(f"{args} exit {proc.returncode}, expected {code}\n{output}")
    return output


class Portable(unittest.TestCase):
    def test_study_keeps_its_environment(self):
        dest = project("locked")
        lock = dest / "studies/Demo/environment.lock.json"
        old = load(lock)
        (dest / "lean-toolchain").write_bytes(b"leanprover/lean4:v4.99.999\n")
        (dest / "lake-manifest.json").write_bytes(b"{}")
        command(dest, "lock", "Demo")
        self.assertEqual(load(lock), old)
        write_json(lock, dict(old, **{"lean-toolchain": "leanprover/lean4:v4.99.999\n"}))
        self.assertIn("原命题", command(dest, "lock", "Demo", code=1))
        self.assertIn("命题指纹不符", command(dest, "prove", "Demo", code=1))

    def test_version_needs_its_own_dependencies(self):
        files = {"lean-toolchain": b"leanprover/lean4:v4.36.0", "Spec.lean": b"import Mathlib",
                 "lake-manifest.json": b"{}"}
        with self.assertRaisesRegex(Rejected, "独立依赖锁"):
            target_environment(files, "4.99.999")
        with self.assertRaisesRegex(Rejected, "固定 Lean 版本"):
            target_environment(files, "../4.37")
        other = target_environment(dict(files, **{"Spec.lean": b"import Framework"}), "4.37.0")
        self.assertNotEqual(workspace(files), workspace(other))
        self.assertEqual(files["lean-toolchain"], b"leanprover/lean4:v4.36.0")

    def test_torchlean_ir_signatures(self):
        work = BASE / "compiler"
        lib = work / ".lake/build/lib/lean"
        lib.mkdir(parents=True)
        lock = {"modules": ["Example"]}
        files = {"torchlean.lock.json": b"{}"}
        (lib / "Example.olean").write_bytes(b"object")
        (lib / "Example.ir").write_bytes(b"code")
        sig = lib / "Example.ir.sig"
        with patch("torchlean_deps.workspace", return_value=work):
            sig.write_bytes(b"signature")
            receipt = artifacts(files, lock)
            self.assertEqual(receipt[sig.name], sha(sig.read_bytes()))
            sig.write_bytes(b"modified")
            self.assertNotEqual(receipt, artifacts(files, lock))
            sig.unlink()
            with self.assertRaisesRegex(ValueError, "Example.ir.sig"):
                artifacts(files, lock)

    def test_cli_exit_codes(self):
        dest = project("codes")
        command(dest, "bad_option", code=2)
        command(dest, "init", "--config", "case.json", code=2)
        table = load(dest / "examples/table.json")
        table["待查"]["乙"] = 0
        write_json(dest / "counter.json", table)
        self.assertIn("已验证拒绝依据", command(dest, "table", "counter.json", code=3))

    def test_archive_external_digest_and_member_hash(self):
        BASE.mkdir(parents=True, exist_ok=True)
        path = BASE / "test.zip"
        with ZipFile(path, "x") as z:
            z.writestr("archive.json", '{"level":"light","files":{"x":"bad"}}')
            z.writestr("x", "untrusted")
        with self.assertRaisesRegex(Rejected, "外部指纹"):
            inspect(path, "0" * 64)
        with self.assertRaisesRegex(Rejected, "归档文件不符"):
            inspect(path, file_hash(path))

    def test_offline_requires_trusted_compiler_package(self):
        dest = project("offline")
        path = dest / "light.zip"
        with ZipFile(path, "x") as z:
            z.writestr("archive.json", '{"level":"light","files":{"x":"' + sha(b"test") + '"}}')
            z.writestr("x", "test")
        command(dest, "recheck-offline", path, code=2)
        self.assertIn("外部指纹", command(dest, "recheck-offline", path, "--trusted-sha256", "0" * 64, code=1))
        self.assertIn("offline 归档", command(dest, "recheck-offline", path, "--trusted-sha256", file_hash(path), code=1))
        self.assertFalse((dest / "runs/offline").exists())

    def test_decision_flip_even_within_numeric_tolerance(self):
        arm = dict(logit=[1., 1.000001], weight=.5, delta_context=.2)
        a = dict(id="A", visible=[0, 1], label=0, logit=arm["logit"], weights=[.5, .5], scores=[0., 0.],
                 keys=[[1], [1]], query_vector=[0], residual=[0], attention=[0], promote=arm, erase=arm)
        b = dict(a, logit=[1.000001, 1.])
        d = dict(weight=.5, gap_sufficient=False, diagnosis="相同")
        result = paired(a, b, d, d, dict(required=.8))
        self.assertLess(result["max_error"], 2e-5)
        self.assertEqual(set(result["changed"]), {"choices", "correct"})
        self.assertEqual(choice([1., 1., 0.]), 0)
        with self.assertRaisesRegex(ValueError, "标签"):
            correct([1., 2.], 2)

    def test_causal_visibility_and_rotated_dot_product(self):
        row = dict(visible=[0, 1], scores=[0., 0.], weights=[.5, .5], keys=[[0.], [0.]],
                   query_vector=[1.], input_ids=[4, 5, 6])
        site = dict(scoring="softmax", task="next_token", target=0, query=1, required=.8, head_dim=1)
        self.assertEqual(bounds(row, site, "fp32")["score_abs_error_normalized"], 0)
        with self.assertRaisesRegex(ValueError, "因果掩码"):
            bounds(dict(row, visible=[0, 2]), site, "fp32")
        with self.assertRaisesRegex(ValueError, "点积"):
            bounds(dict(row, keys=[[1.], [1.]]), site, "fp32")

    def test_close_bound_is_not_certified(self):
        rule = dict(metric="bounds.min_lower", op=">", value=.8, atol=0)
        self.assertIn("待核实", predict(rule, {"bounds.min_lower": .800001}, 2e-5))


if find_spec("torch") and find_spec("numpy"):
    class ModelRecords(unittest.TestCase):
        @classmethod
        def setUpClass(cls):
            dest = project("model")
            print("实验测试副本", dest, flush=True)
            command(dest, "run", "case.json", "--threads", "2", "--seed", "19", "--dtypes", "fp32")
            cls.root = dest
            cls.run_dir = next((dest / "runs/bridge").iterdir())

        def clone(self):
            copy = BASE / self._testMethodName
            shutil.copytree(self.run_dir, copy)
            return copy

        def test_different_adapter_and_new_root_do_not_expire_run(self):
            moved = BASE / "relocated"
            shutil.copytree(self.root, moved)
            (moved / "pytorch_bridge/adapters/llama.py").write_bytes(b"raise AssertionError()")
            folder = moved / self.run_dir.relative_to(self.root)
            command(moved, "audit", folder, "--current")
            with (moved / "pytorch_bridge/adapter.py").open("ab") as f:
                f.write(b"\n# source changed\n")
            self.assertIn("过期", command(moved, "audit", folder, "--current", code=1))
            command(moved, "audit", folder, "--trusted-sha256", sha((self.run_dir / "SHA256SUMS").read_bytes()))

        def test_repeat_cannot_reuse_or_change_plan(self):
            self.assertIn("同一轮", command(self.root, "compare", self.run_dir, self.clone(), code=1))
            command(self.root, "reproduce", self.run_dir, "case.json", "--seed", "19", "--threads", "2",
                    "--dtypes", "fp32")
            self.assertIn("随机种子", command(self.root, "reproduce", self.run_dir, "case.json",
                            "--seed", "18", "--threads", "2", "--dtypes", "fp32", code=1))

        def test_automatic_form_never_self_approves(self):
            output = command(self.root, "review", "--from-run", self.run_dir, code=4)
            self.assertIn("复算答对数 2 → 0", output)
            packet = sorted((self.root / "runs/claims").glob("*/blank.json"))[-1]
            self.assertEqual(load(packet.parent / "result.json")["exit"], 4)
            self.assertIn("退出码 4", (packet.parent / "报告.md").read_text(encoding="utf8"))
            decisions = load(packet)["claims"]["score"]["decisions"]
            self.assertTrue(all(not d["decision"] and not d["reason"] for d in decisions.values()))
            command(self.root, "review", "--packet", packet.parent, "--opinion", packet, "--trusted-sha256",
                    file_hash(packet), code=4)
            self.assertIn("复算 0", command(self.root, "review", "--from-run", self.run_dir, "--before", "2",
                                           "--after", "2", code=1))

        def test_claims_cannot_add_an_unbound_conclusion(self):
            command(self.root, "review", "--from-run", self.run_dir, code=4)
            packet = sorted((self.root / "runs/claims").glob("*/blank.json"))[-1].parent
            sub = load(packet / "submission.json")
            sub["text"] += "\n该干预一定适用于所有模型。"
            dest = self.root / "extra.json"
            write_json(dest, sub)
            command(self.root, "review", "--spec", packet / "spec.json", "--submission", dest, code=1)
            output = load(sorted((self.root / "runs/claims").glob("*/result.json"))[-1])
            self.assertTrue(output["unbound"])
            self.assertFalse(output["claims"][0]["citable"])

        def test_receipt_must_match_independent_reference(self):
            with self.assertRaisesRegex(ValueError, "外部收据指纹"):
                replay(self.run_dir, "0" * 64)

        def test_resealed_fake_input_fails(self):
            folder = self.clone()
            raw = folder / "raw-fp32.json"
            write_json(raw, dict(load(raw), inputs_sha256="a" * 64))
            (folder / "SHA256SUMS").write_bytes(seal(folder))
            with self.assertRaisesRegex(ValueError, "张量指纹"):
                replay(folder)

        def test_resealed_device_change_fails(self):
            folder = self.clone()
            raw = folder / "raw-fp32.json"
            write_json(raw, dict(load(raw), device="cuda"))
            (folder / "SHA256SUMS").write_bytes(seal(folder))
            with self.assertRaisesRegex(ValueError, "执行设备"):
                replay(folder)

        def test_resealed_extra_file_fails(self):
            folder = self.clone()
            (folder / "private.txt").write_bytes(b"do not include")
            (folder / "SHA256SUMS").write_bytes(seal(folder))
            with self.assertRaisesRegex(ValueError, "多余"):
                replay(folder)

        def test_resealed_projection_error_fails(self):
            folder = self.clone()
            path = folder / "raw-fp32.json"
            raw = load(path)
            raw["rows"][0]["context_abs_error"] = .00003
            write_json(path, raw)
            (folder / "SHA256SUMS").write_bytes(seal(folder))
            with self.assertRaisesRegex(ValueError, "重建误差"):
                replay(folder)

        def test_cpu_only_has_no_silent_cuda_substitute(self):
            from pytorch_bridge.runtime import configure_device
            with patch("torch.cuda.is_available", return_value=False):
                self.assertEqual(configure_device({"device": "auto"}, ["fp32"])["device"], "cpu")
                with self.assertRaisesRegex(ValueError, "CUDA"):
                    configure_device({"device": "cuda"}, ["fp32"])

        def test_wrong_weights_and_wrong_adapter_rejected(self):
            weights = self.root / "work/demo/model.json"
            changed = self.root / "copy.json"
            changed.write_bytes(weights.read_bytes() + b"\n")
            self.assertIn("checkpoint_sha256", command(self.root, "audit", self.run_dir, "--current",
                                         "--checkpoint", changed, code=1))
            self.assertIn("标识符", command(self.root, "run", "--adapter", "../other", code=1))

        if find_spec("yaml"):
            def test_yaml_duplicate_key(self):
                from pytorch_bridge.check import read_config
                src = self.root / "examples/demo.yaml"
                self.assertEqual(read_config(src), load(self.root / "case.json"))
                path = self.root / "duplicate.yaml"
                path.write_bytes(src.read_bytes() + b"\nthreads: 5\n")
                with self.assertRaisesRegex(ValueError, "重复键"):
                    read_config(path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
