"""T01–T12。全部材料放在临时项目，测试意见只用于验证程序分支。"""
from copy import deepcopy
from importlib.util import find_spec
import shutil
import subprocess
import sys
import unittest

from tests.test_v002 import command, project
from pytorch_bridge.evidence import digest, seal
from verify import load, sha, write_json


GOAL = "Demo.Goal.main"


def proof_ref(root):
    folder = sorted((root / "runs/check/Demo").iterdir())[-1]
    return dict(report=(folder / "报告.md").relative_to(root).as_posix(),
                receipt_sha256=sha((folder / "SHA256SUMS").read_bytes()))


def fixture(root, mixed=False):
    domain = "自然数" if not mixed else "本例两个输入的答对数"
    q = dict(question="自然数右加零有何变化？", domain=domain, quantifiers="所有自然数",
             premises=["计数为自然数"], conclusion="右加零不改变数值",
             bindings={"Demo": dict(pin=load(root / "registry.json")["Demo"], goals=["main"])})
    if mixed:
        q.update(scoring="cosine", question="答对数是否增加？若第二组为零，两组合计是否等于第一组？")
        q["premises"].extend(load(root / "pytorch_bridge/question.json")["premises"])
        q["conclusion"] += "。另核对这两条输入的实际计数。"
    source = root / "question.json"
    write_json(source, q)
    spec = dict(source="question.json", source_sha256=sha(source.read_bytes()), claims=[])
    sub = dict(frame={k: q[k] for k in ("quantifiers", "premises", "domain")},
               answers=[], proof_origin="指定正式存档", proofs={"Demo": proof_ref(root)})
    items = [("math", "每个自然数右加零等于自身。")]
    if mixed:
        # 由隔离项目在模型运行前从实际权重、样本和配置取得条件。演示预测特意与结果相反。
        config = load(root / "case.json")
        config.pop("predict")
        config["dtypes"] = ["fp32", "fp64"]
        write_json(root / "case.json", config)
        setup = ("from pytorch_bridge.check import prepare,parser,request_from;"
                 "from tools.claim_spec import experiment;from verify import write_json,ROOT;"
                 "write_json(ROOT/'conditions.json',experiment(prepare(request_from(parser().parse_args(['case.json'])))))")
        subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", setup], cwd=root, check=True, timeout=120)
        sub["conditions"] = spec["experiment"] = load(root / "conditions.json")
        items += [("experiment", "这两个样本的答对数从 2 变成 0。"),
                  ("joint", "指定份额后答对数为零，因此两组答对数之和等于原答对数。")]
    sub["text"] = "\n".join(line for _, line in items)
    for i, (kind, line) in enumerate(items, 1):
        goals = [] if kind == "experiment" else [GOAL]
        metrics = {} if kind == "math" else {"baseline.correct": 0, "promote.correct": 0}
        step = dict(target=line, uses=[*goals, *metrics])
        common = dict(kind=kind, id=kind, scope=domain, goals=goals)
        claim = dict(**common, question=line, witness={g: "无此要求" for g in goals}, metrics=metrics, steps=[step])
        answer = dict(**common, line=i, quote=line, steps=[dict(step, argument="测试材料，按指定证据代入。")])
        if metrics:
            claim["prediction"] = dict(metric="promote.correct", op=">", value="baseline.correct", atol=0)
            answer["values"] = {d: {"baseline.correct": 2, "promote.correct": 0} for d in config["dtypes"]}
            answer["prediction"] = {d: "未获支持" for d in config["dtypes"]}
        spec["claims"].append(claim)
        sub["answers"].append(answer)
    write_json(root / "spec.json", spec)
    sub["spec_sha256"] = digest(spec)
    command(root, "review", "--spec", "spec.json", "--register")
    if mixed:
        command(root, "run", "case.json", "--claims-spec", "spec.json")
        folder = next((root / "runs/bridge").iterdir())
        result = load(folder / "result.json")
        sub.update(execution="复算旧记录", proofs=result["proofs"],
                   experiment=dict(kind="bridge", directory=folder.relative_to(root).as_posix(),
                                   receipt_sha256=sha((folder / "SHA256SUMS").read_bytes()),
                                   timing="预定判据", plan_sha256=result["plan_sha256"]))
    return sub


def review(root, sub, expected, note=None):
    write_json(root / "answer.json", sub)
    extra = []
    if note:
        test_note = root / "TEST_ONLY.json"
        write_json(test_note, note)
        extra = ["--opinion", test_note, "--trusted-sha256", sha(test_note.read_bytes())]
    command(root, "review", "--spec", "spec.json", "--submission", "answer.json", *extra, code=expected)
    folder = sorted((root / "runs/claims").glob("*/result.json"))[-1].parent
    result = load(folder / "result.json")
    md = (folder / "报告.md").read_text(encoding="utf8")
    if result["exit"] != expected or f"退出码 {expected}" not in md:
        raise AssertionError(md)
    return result, md, folder


def opinion_fixture(root, sub, expected=4):
    _, _, folder = review(root, sub, expected)
    note = load(folder / "blank.json")
    for item in note["claims"].values():
        item["reviewer"] = "TEST ONLY，隔离测试夹具，无真实独立意见"
        for field, d in item["decisions"].items():
            d.update(decision="一致", reason=f"测试分支 {field}，禁止作为研究证据")
    return note


class MathClaim(unittest.TestCase):
    def test_T01_math_only(self):
        folder = project("math_claim")
        command(folder, "prove", "Demo")
        sub = fixture(folder)
        result, _, _ = review(folder, sub, 0, opinion_fixture(folder, sub))
        self.assertTrue(result["claims"][0]["citable"])
        self.assertEqual(result["claims"][0]["execution"], "不适用")
        self.assertFalse((folder / "runs/bridge").exists())


if find_spec("torch") and find_spec("numpy"):
    class Claims(unittest.TestCase):
        @classmethod
        def setUpClass(cls):
            cls.root = project("joint_claims")
            print("逐条核验隔离副本", cls.root, flush=True)
            command(cls.root, "prove", "Demo")
            cls.older = proof_ref(cls.root)
            cls.original = fixture(cls.root, True)
            cls.note = opinion_fixture(cls.root, cls.original)

        def setUp(self):
            self.sub = deepcopy(self.original)

        def check(self, code, *reasons, note=None):
            result, md, _ = review(self.root, self.sub, code, note)
            for reason in reasons:
                self.assertIn(reason, md)
            return result

        def test_T02_joint_trace(self):
            result, md, dest = review(self.root, self.sub, 0, self.note)
            self.assertIn("TEST ONLY", md)
            self.assertIn("禁止作为研究证据", md)
            self.assertIn("禁止作为研究证据", (dest / "claim-003.md").read_text(encoding="utf8"))
            self.assertIn("TEST ONLY", result["claims"][2]["opinion"]["reviewer"])
            self.assertTrue(all(row["citable"] for row in result["claims"]))
            joint = result["claims"][2]
            self.assertEqual(joint["formulas"][GOAL]["receipt_sha256"],
                             result["execution"]["proofs"]["Demo"]["receipt_sha256"])
            self.assertEqual(joint["metrics"]["fp32"]["promote.correct"]["recomputed"], 0)
            self.assertEqual(result["execution"]["timing"], "预定判据")

        def test_mechanism_not_authorized_by_agreement_on_counts(self):
            self.sub["answers"][1]["steps"][0]["argument"] = "唯一原因是减少特征干扰"
            note = opinion_fixture(self.root, self.sub)
            result, _, folder = review(self.root, self.sub, 4, note)
            self.assertFalse(result["claims"][1]["citable"])
            self.assertEqual(result["claims"][1]["review"], "独立意见一致")
            self.assertTrue(result["claims"][0]["citable"])
            self.assertTrue(any("因果机制尚不可识别" in v["reason"] for v in result["claims"][1]["issues"]))
            self.assertEqual(len(load(folder / "claim-002.json")["sections"]), 14)
            self.assertTrue(result["research"]["competition"]["witness"])

        def test_T03_unanswered_unbound_and_missing_step(self):
            self.sub["answers"].pop()
            self.sub["text"] = self.sub["text"].rsplit("\n", 1)[0]
            self.sub["answers"][1]["steps"][0]["uses"] = []
            result = self.check(4, "未覆盖", "第 1 步缺少依据")
            self.assertIn("已证", result["claims"][0]["proof"])
            self.sub["text"] += "\n以上结论适用于任意数据。"
            self.check(1, "未绑定依据")

        def test_T04_frame(self):
            self.sub["frame"]["premises"].append("额外假设所求结论为真")
            self.sub["frame"]["quantifiers"] = "某个自然数"
            self.check(1, "量词不符", "必要前提不符")

        def test_T05_another_proof_or_scoring(self):
            self.sub["proofs"]["Demo"] = self.older
            self.sub["answers"][2]["goals"] = ["Demo.Goal.other"]
            self.sub["conditions"]["site"]["scoring"] = "softmax"
            self.check(1, "跨轮引用", "目标命题不符", "打分与登记条件不符")

        def test_T06_summary_or_failed_process(self):
            self.sub["experiment"] = dict(kind="summary")
            self.check(4, "只有摘要")
            folder = self.root / "runs/bridge/20000101-000006-000000"
            folder.mkdir()
            with (folder / "model.log").open("wb") as f:
                proc = subprocess.run([sys.executable, "-c", "print('PASS');raise SystemExit(7)"], stdout=f)
            write_json(folder / "model.exit.json", {"exit": proc.returncode})
            self.sub["experiment"] = dict(kind="bridge", directory=folder.relative_to(self.root).as_posix())
            self.check(1, "退出码 7")
            self.assertEqual((folder / "model.log").read_text().strip(), "PASS")

        def test_T07_resealed_rows_and_receipts(self):
            for i, (case, message) in enumerate((("sample", "标签或样本数"), ("missing", "归档文件有缺失或多余"),
                                                 ("dtype", "精度、干预位置或预先固定的样本清单不一致"),
                                                 ("tensor", "张量指纹"), ("log", "model.log"))):
                with self.subTest(case=case):
                    ref = self.sub["experiment"]
                    folder = self.root / f"runs/bridge/20000101-000007-{i:06}"
                    shutil.copytree(self.root / self.original["experiment"]["directory"], folder)
                    raw = folder / "raw-fp32.json"
                    if case == "missing":
                        raw.unlink()
                    elif case == "log":
                        (folder / "model.log").write_bytes(b"PASS\n")
                    else:
                        data = load(raw)
                        if case == "sample":
                            data["rows"].pop()
                        elif case == "dtype":
                            data["dtype"] = "fp64"
                        else:
                            data["inputs_sha256"] = "a" * 64
                        write_json(raw, data)
                    receipt = seal(folder)
                    (folder / "SHA256SUMS").write_bytes(receipt)
                    ref.update(directory=folder.relative_to(self.root).as_posix(), receipt_sha256=sha(receipt))
                    self.check(1, message)

        def test_T08_opposite_prediction_and_wrong_number(self):
            row = self.check(0, note=self.note)["claims"][1]
            self.assertEqual(row["prediction"]["fp32"], "未获支持")
            self.sub["answers"][1]["values"]["fp32"]["promote.correct"] = 1
            result = self.check(1, "复算 0")
            self.assertIn("执行成功", result["claims"][1]["execution"])

        def test_T09_mixed_conclusions(self):
            self.sub["answers"][2]["scope"] = "所有未来模型"
            self.sub["answers"][2]["values"]["fp32"]["promote.correct"] = 2
            partial = opinion_fixture(self.root, self.sub, expected=1)
            del partial['claims']['joint']
            result = self.check(1, "适用范围不符", "复算 0", note=partial)
            self.assertEqual([r["citable"] for r in result["claims"]], [True, True, False])

        def test_T10_two_independent_errors(self):
            del self.sub["experiment"]
            self.sub["answers"][2]["scope"] = "所有未见过的样本"
            self.check(1, "缺少实验执行依据", "适用范围不符")

        def test_T11_blank_and_stale_opinion(self):
            _, _, folder = review(self.root, self.sub, 4)
            self.check(4, "空表", note=load(folder / "blank.json"))
            new = "这两个样本以后都答对。"
            self.sub["text"] = self.sub["text"].replace(self.sub["answers"][1]["quote"], new)
            self.sub["answers"][1]["quote"] = new
            self.check(1, "意见无效", note=self.note)

        def test_T12_older_data_and_no_model_run(self):
            self.sub["execution"] = "重新运行了原模型"
            self.check(1, "不能声称本轮重跑原模型")
            self.sub["experiment"] = dict(kind="analysis")
            self.check(1, "对历史数据做新计算")
            folder = self.root / "runs/full/isolated"
            folder.mkdir(parents=True)
            (folder / "summary.md").write_text("本轮未指定 --pytorch，不包含 PyTorch 实验。", encoding="utf8")
            self.sub["experiment"] = dict(kind="full", directory=folder.relative_to(self.root).as_posix())
            self.check(1, "本轮未执行实验")
