"""在独立副本里调用 CLI 或直接编译出错的题表，负例须因指定原因失败。"""
import datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from table_model import build
from verify import COMMON, Rejected, certify, metadata

OUT = ROOT / "runs/tests/gate" / datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
GOOD = "theorem Answer.main : Goal.main := by unfold Goal.main; decide\n"
SPEC = "import Framework\ndef Goal.main : Prop := 2 + 2 = 4\n"


class Gate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        OUT.mkdir(parents=True)
        for file in (*COMMON, "table_model.py"):
            shutil.copyfile(ROOT / file, OUT / file)
        print(f"检查副本和原始日志 {OUT}", flush=True)

    def cli(self, *args, ok=True, contains=""):
        r = subprocess.run([sys.executable, "verify.py", *args], cwd=OUT, encoding="utf-8",
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
        with (OUT / "suite.log").open("a", encoding="utf-8") as log:
            log.write(f"{self.id()}  {' '.join(args)}  exit={r.returncode}\n{r.stdout}\n")
        self.assertEqual(r.returncode, 0 if ok else 1, r.stdout)
        self.assertNotIn("Traceback", r.stdout)
        self.assertIn(contains, r.stdout)
        return r.stdout

    def case(self, body, spec=SPEC):
        self.name = self._testMethodName
        self.cli("new", self.name)
        self.folder = OUT / "studies" / self.name
        self.proof = self.folder / "Proof.lean"
        self.spec = self.folder / "Spec.lean"
        self.proof.write_text("import Spec\n" + body, encoding="utf-8")
        self.spec.write_text(spec, encoding="utf-8")
        self.cli("pin", self.name)

    def setUp(self):
        (OUT / "registry.json").write_text("{}", encoding="utf-8")

    def reject(self, why):
        self.cli("check", self.name, ok=False, contains=why)
        self.cli("status", self.name, ok=False, contains="拒绝")

    def test_fresh(self):
        self.case(GOOD)
        self.cli("check", contains="1 条命题")
        self.cli("status", contains="通过")
        self.proof.write_text("import Spec\ntheorem Answer.main : Goal.main := by done\n", encoding="utf-8")
        self.cli("status", ok=False, contains="已过期")
        (self.folder / "Proof.olean").write_bytes(b"stale")
        self.reject("unsolved goals")

    def test_evidence_integrity(self):
        self.case(GOOD)
        self.cli("check", self.name, contains="1 条命题")
        saved = next((OUT / "runs/check" / self.name).iterdir())
        for filename in ("Proof.lean", "Spec.lean", "check.log", "报告.md", "result.json", "SHA256SUMS"):
            path = saved / filename
            original = path.read_bytes()
            with self.subTest(file=filename):
                try:
                    path.write_bytes(original + b" ")
                    self.cli("status", self.name, ok=False, contains="存档不一致")
                finally:
                    path.write_bytes(original)
        report = saved / "报告.md"
        report.rename(saved / "missing.md")
        try:
            self.cli("status", self.name, ok=False, contains="存档不一致")
        finally:
            (saved / "missing.md").rename(report)
        self.cli("status", self.name, contains="通过")

    def test_rewritten_saved_proof(self):
        self.case('#eval IO.FS.writeFile "../Proof.lean" "altered"\n' + GOOD)
        self.cli("check", self.name, ok=False, contains="检查期间存档副本改变")
        self.cli("status", self.name, ok=False, contains="存档不一致")

    def test_statement_changed(self):
        self.case(GOOD)
        self.spec.write_text("import Framework\ndef Goal.main : Prop := True\n", encoding="utf-8")
        self.reject("命题指纹不符")
        self.cli("pin", self.name, ok=False, contains="--replaces")
        self.cli("draft", self.name, contains="草稿通过")
        self.cli("status", self.name, ok=False, contains="拒绝")

    def test_quantifier_weakened(self):
        self.case(GOOD, "import Framework\ndef Goal.main : Prop := ∀ n : Nat, n > 0\n")
        self.spec.write_text("import Framework\ndef Goal.main : Prop := ∃ n : Nat, n > 0\n")
        self.proof.write_text("import Spec\ntheorem Answer.main : Goal.main := ⟨1, by decide⟩\n")
        self.reject("命题指纹不符")

    def test_circular_proof(self):
        self.case("theorem Answer.main : Goal.main := Answer.main\n")
        self.reject("Lean 退出码")

    def test_forged_log_weak_statement(self):
        self.case('#eval IO.println "PASS"\ntheorem Answer.main : True := True.intro\n')
        self.reject("statement mismatch")

    def test_rendered_goal(self):
        self.case("theorem Answer.main : Goal.main := by intro n hn; exact hn\n",
                  "import Framework\n"
                  'local notation "positive" n => (0 < n → 0 < n)\n'
                  "def Goal.main : Prop := ∀ n : Nat, positive n\n")
        self.cli("check", self.name, contains="1 条命题")
        saved = next((OUT / "runs/check" / self.name).iterdir())
        record = json.loads((saved / "result.json").read_text(encoding="utf-8"))
        goal = record["audit"]["goals"][0]
        self.assertIn("statement", goal)
        self.assertNotIn("positive", goal["statement"])
        self.assertEqual(goal["statement"].count("(0 : Nat) < n"), 2)
        self.assertIn("→", goal["statement"])
        self.assertIn(goal["statement"], (saved / "报告.md").read_text(encoding="utf-8"))

    def test_rendered_numeric_domains(self):
        self.case(GOOD, "import Framework\n"
                  "def Goal.main : Prop := (0 : Nat) - 1 = 0 ∧ (0 : Int) - 1 ≠ 0\n")
        self.cli("check", self.name, contains="1 条命题")
        saved = next((OUT / "runs/check" / self.name).iterdir())
        report = (saved / "报告.md").read_text(encoding="utf-8")
        self.assertIn("(0 : Nat)", report)
        self.assertIn("(0 : Int)", report)

    def test_report_conditions(self):
        self.case("theorem Answer.main : Goal.main := by\n"
                  "  refine ⟨⟨1, by decide⟩, ?_⟩\n  intro n hn\n  omega\n",
                  "import Framework\ndef Goal.main : Prop := "
                  "Under (fun n : Nat => 0 < n) (fun n => n < n + n)\n")
        data = {"title": "自然数 *n* 加倍", "scope": "自然数。\r\n\n<!-- 只看正数",
                "goals": {"main": "对任意 n，<!-- 当 0 < n 时，--> n < n + n。"}}
        (self.folder / "study.json").write_text(json.dumps(data), encoding="utf-8")
        self.cli("draft", self.name, contains="草稿通过")
        saved = next((OUT / "runs/draft" / self.name).iterdir())
        report = (saved / "报告.md").read_text(encoding="utf-8")
        self.assertIn(r"自然数 \*n\* 加倍", report)
        self.assertIn(r"\<!-- 只看正数", report)
        self.assertIn(r"\<!-- 当 0 \< n 时，--\>", report)
        self.assertIn("Under (fun (n : Nat) => (0 : Nat) < n)", report)
        self.assertEqual(json.loads((saved / "study.json").read_bytes()), data)

    def test_report_error(self):
        self.case(GOOD)
        key = json.dumps("字段名\n~~~\n## 下一行")
        (self.folder / "study.json").write_text("{"+key+":0,"+key+":1}", encoding="utf-8")
        self.reject("JSON 键重复")
        saved = next((OUT / "runs/check" / self.name).iterdir())
        report = (saved / "报告.md").read_text(encoding="utf-8")
        self.assertIn("    JSON 键重复 字段名\n    ~~~\n    ## 下一行", report)

    def test_rendered_scopes(self):
        self.case("""theorem Answer.main : Goal.main := by
  refine ⟨?_, ⟨fun x => ⟨x, rfl⟩, ?_⟩, ?_⟩
  · intro same
    have h := (same False True False).mpr (fun hf => hf.elim)
    exact h.mp (fun _ => True.intro)
  · rintro ⟨y, hy⟩
    have h := (hy true).trans (hy false).symm
    cases h
  · intro same
    exact ((same False False True).mp (.inr True.intro)).1
""", """import Framework
def Goal.main : Prop :=
  (¬ (∀ P A B : Prop, (P → A ↔ B) ↔ (P → (A ↔ B)))) ∧
  ((∀ x : Bool, ∃ y : Bool, x = y) ∧ ¬ (∃ y : Bool, ∀ x : Bool, x = y)) ∧
  (¬ (∀ P Q R : Prop, (P ∧ Q ∨ R) ↔ (P ∧ (Q ∨ R))))
""")
        self.cli("check", self.name, contains="1 条命题")
        saved = next((OUT / "runs/check" / self.name).iterdir())
        report = " ".join((saved / "报告.md").read_text(encoding="utf-8").split())
        self.assertIn("¬(∀ (P A B : Prop), ((P → A) ↔ B) ↔ (P → (A ↔ B)))", report)
        self.assertIn("(∀ (x : Bool), ∃ (y : Bool), x = y) ∧ ¬(∃ (y : Bool), ∀ (x : Bool), x = y)", report)
        self.assertIn("((P ∧ Q) ∨ R) ↔ (P ∧ (Q ∨ R))", report)

    def test_rewritten_auditor(self):
        self.case('#eval IO.FS.writeFile "Audit.lean" "altered"\n' + GOOD)
        self.reject("编译期间文件改变 Audit.lean")

    def test_rewritten_declaration_index(self):
        self.case('#eval IO.FS.writeFile "Spec.ilean" "altered"\n' + GOOD)
        self.reject("编译期间文件改变 Spec.ilean")

    def test_rewritten_spec(self):
        self.case('#eval IO.FS.writeFile "Spec.lean" "altered"\n' + GOOD)
        self.reject("编译期间文件改变 Spec.lean")

    def test_extra_import(self):
        self.case('import Std\n' + GOOD)
        self.reject("Proof must import only Spec")

    def test_definition_instead_of_theorem(self):
        self.case("set_option linter.defProp false\n" + GOOD.replace("theorem", "def"))
        self.reject("expected theorem Answer.main")

    def test_extra_hypothesis(self):
        self.case("theorem Answer.main (h : Goal.main) : Goal.main := h\n")
        self.reject("statement mismatch")

    def test_hidden_axiom(self):
        self.case("namespace Gap\naxiom magic : False\nend Gap\n"
                  "theorem Answer.main : Goal.main := Gap.magic.elim\n")
        self.reject("local axiom: Gap.magic")

    def test_unused_axiom(self):
        self.case(GOOD, SPEC + "axiom unused : True\n")
        self.reject("local axiom: unused")

    def test_sorry(self):
        self.case("theorem Answer.main : Goal.main := by sorry\n")
        self.reject("uses `sorry`")

    def test_unsafe(self):
        self.case("unsafe def unsupported : Nat := 0\n" + GOOD)
        self.reject("unsafe or partial declaration")

    def test_recursive(self):
        self.case(GOOD, "import Framework\n"
                  "def count : Nat → Nat\n  | 0 => 0\n  | n+1 => count n + 1\n"
                  "def Goal.main : Prop := count 4 = 4\n")
        self.cli("check", self.name, contains="1 条命题")

    def test_sorry_without_warning(self):
        self.case("set_option warn.sorry false\ntheorem hidden : False := by sorry\n" + GOOD)
        self.reject("unapproved axiom: sorryAx")

    def test_native_decide(self):
        self.case("theorem Answer.main : Goal.main := by unfold Goal.main; native_decide\n")
        self.reject("axiom")

    def test_missing_answer(self):
        self.case("theorem other : Goal.main := by unfold Goal.main; decide\n")
        self.reject("coverage mismatch")

    def test_undeclared_goal(self):
        self.case(GOOD, SPEC + "def Goal.hidden : Prop := False\n")
        self.reject("coverage mismatch")

    def test_nested_goal(self):
        self.case(GOOD, SPEC + "def Goal.main.extra : Prop := False\n")
        self.reject("coverage mismatch")

    def test_nested_goal_type_alias(self):
        self.case(GOOD, SPEC + "abbrev Claim := Prop\n"
                  "def Goal.main.extra : Claim := False\n")
        self.reject("coverage mismatch")

    def test_predicate_alias_in_proof(self):
        self.case(GOOD + "abbrev Constraint := Nat → Prop\n"
                  "def Goal.later.strict : Constraint := fun n => n < n\n")
        self.reject("Goal belongs in Spec")

    def test_dependent_goal_alias(self):
        self.case(GOOD, SPEC + "abbrev ClaimAt (_ : Nat) := Prop\n"
                  "private def Goal.other.extra (x : Nat) : ClaimAt x := x ≠ x\n")
        self.reject("coverage mismatch")

    def test_registered_goal_type_alias(self):
        self.case(GOOD, "import Framework\nabbrev Claim := Prop\n"
                  "def Goal.main : Claim := 2 + 2 = 4\n")
        self.cli("check", self.name, contains="1 条命题")

    def test_open_predicate_not_closed(self):
        self.case("theorem Answer.main : ∀ x, Goal.main x := fun _ => rfl\n",
                  "import Framework\nabbrev Constraint := Nat → Prop\n"
                  "def Goal.main : Constraint := fun x => x = x\n")
        self.reject("goal must be a closed proposition")

    def test_unfolded_answer_type(self):
        self.case("theorem Answer.main : 2 + 2 = 4 := by decide\n")
        self.reject("statement mismatch")

    def test_nested_opaque_answer(self):
        self.case(GOOD + "opaque Answer.other.copy : Goal.main := Answer.main\n")
        self.reject("coverage mismatch")

    def test_nested_opaque_alias_answer(self):
        self.case(GOOD + "opaque Answer.other.copy : Goal.main := Answer.main\n",
                  "import Framework\nabbrev Claim := Prop\n"
                  "def Goal.main : Claim := 2 + 2 = 4\n")
        self.reject("coverage mismatch")

    def test_private_goal(self):
        self.case(GOOD, SPEC + "private def Goal.extra : Prop := False\n")
        self.reject("coverage mismatch")

    def test_underscore_goal(self):
        self.case(GOOD, SPEC + "def Goal._extra : Prop := False\n")
        self.reject("coverage mismatch")

    def test_underscore_nested_goal(self):
        self.case(GOOD, SPEC + "private def Goal.main._extra (x : Nat) : Prop := x ≠ x\n")
        self.reject("coverage mismatch")

    def test_underscore_answer(self):
        self.case(GOOD + "theorem Answer._copy : Goal.main := Answer.main\n")
        self.reject("coverage mismatch")

    def test_explicit_proof_name(self):
        self.case("private theorem Answer.main._proof_1_1 : Goal.main := by unfold Goal.main; decide\n"
                  "theorem Answer.main : Goal.main := Answer.main._proof_1_1\n")
        self.reject("coverage mismatch")

    def test_generated_proof_name(self):
        self.case("theorem Answer.main : Goal.main := by unfold Goal.main; decide +kernel\n")
        self.cli("check", self.name, contains="1 条命题")

    def test_underscore_goal_in_proof(self):
        self.case(GOOD + "def Goal._other.later : Prop := False\n")
        self.reject("Goal belongs in Spec")

    def test_proof_in_goal_namespace(self):
        self.case(GOOD + "theorem Goal.main.extra : Goal.main := Answer.main\n")
        self.reject("Goal belongs in Spec")

    def test_nested_answer(self):
        self.case(GOOD + "theorem Answer.other.duplicate : Goal.main := Answer.main\n")
        self.reject("coverage mismatch")

    def test_nested_goal_in_proof(self):
        self.case(GOOD + "def Goal.extra.eq_1 (_ : Nat) : Prop := False\n")
        self.reject("Goal belongs in Spec")

    def test_automatic_equations(self):
        self.case("theorem Answer.main : Goal.main := by simp [Goal.main]\n")
        self.cli("check", self.name, contains="1 条命题")

    def test_pattern_matching_goal(self):
        self.case("theorem Answer.main : Goal.main := by intro b; cases b <;> rfl\n",
                  "import Framework\ndef Goal.main : Prop := ∀ b : Bool, "
                  "(match b with | true => true | false => false) = b\n")
        self.cli("check", self.name, contains="1 条命题")

    def test_nested_match_and_where(self):
        self.case("theorem Answer.main : Goal.main := by intro n; exact aux n\nwhere\n"
                  "  aux : ∀ n : Nat, n = n\n    | 0 => rfl\n    | _+1 => rfl\n",
                  "import Framework\ndef Goal.main : Prop := ∀ n : Nat, n = n\n")
        self.cli("check", self.name, contains="1 条命题")

    def test_answer_match(self):
        self.case("theorem Answer.main : Goal.main := fun b => match b with | true => rfl | false => rfl\n",
                  "import Framework\ndef Goal.main : Prop := ∀ b : Bool, b = b\n")
        self.cli("check", self.name, contains="1 条命题")

    def test_explicit_matcher_name(self):
        self.case(GOOD + "theorem Answer.main.match_1_1 : Goal.main := Answer.main\n")
        self.reject("coverage mismatch")

    def test_linter_is_logged(self):
        self.case("theorem Answer.main : Goal.main := by simp [Goal.main, Nat.add_zero]\n")
        self.cli("check", self.name)
        log = next((OUT / "runs/check" / self.name).glob("*/check.log")).read_text(encoding="utf8")
        self.assertIn("unused", log)
        self.assertIn("--stdin --run Audit.lean", log)

    def test_explicit_operator_instances(self):
        self.case("theorem Answer.main : Goal.main := by constructor <;> rfl\n",
                  "import Framework\nlocal instance fakePlus : Add Nat := ⟨fun _ _ => 7⟩\n"
                  "local instance fakeDiv : Div Nat := ⟨fun _ _ => 9⟩\n"
                  "def Goal.main : Prop := (1 : Nat) + 2 = 7 ∧ (6 : Nat) / 2 = 9\n")
        self.cli("check", self.name)
        report = next((OUT / "runs/check" / self.name).glob("*/报告.md")).read_text(encoding="utf8")
        for name in ("fakePlus", "fakeDiv", "HAdd.hAdd", "HDiv.hDiv"):
            self.assertIn(name, report)

    def test_large_goal(self):
        expr = " + ".join(["(1 : Nat)"] * 82)
        self.case("theorem Answer.main : Goal.main := by rfl\n",
                  "import Framework\ndef Goal.main : Prop := " + expr + " = " + expr + "\n")
        self.cli("check", self.name)
        rec = json.loads(next((OUT / "runs/check" / self.name).glob("*/result.json")).read_bytes())
        g = rec["audit"]["goals"][0]
        self.assertNotIn("⋯", g["statement"] + g["explicit"])
        self.assertEqual(g["explicit"].count("HAdd.hAdd"), 162)

    @unittest.skipUnless(sys.platform.startswith(("linux", "win32")), "须有编译进程限制")
    def test_compiler_no_children(self):
        # 只请求执行无副作用的版本查询，不启动任何后台脚本。
        self.case('#eval do\n  let _ ← IO.Process.output {cmd := "lean", args := #["--version"]}\n'
                  '  pure ()\n' + GOOD)
        self.reject("Lean 退出码")

    def test_goal_in_proof(self):
        self.case(GOOD + "def Goal.extra : Prop := False\n")
        self.reject("Goal belongs in Spec")

    def test_scope_changed(self):
        self.case(GOOD)
        info = self.folder / "study.json"
        data = json.loads(info.read_text(encoding="utf-8"))
        data["scope"] = "改成更广的解释"
        info.write_text(json.dumps(data), encoding="utf-8")
        self.reject("命题指纹不符")

    def test_source_changed(self):
        self.case(GOOD)
        (OUT / "sources.json").write_text("{}", encoding="utf-8")
        source = self.folder / "Source.lean"
        source.write_text("def Source.columns := [1]\n", encoding="utf-8")
        self.cli("pin", self.name, "--source")
        source.write_text("def Source.columns := [2]\n", encoding="utf-8")
        args = ("table", str(ROOT / "examples/table.json"), "--source", self.name)
        self.cli(*args, ok=False, contains="来源指纹不符")
        self.cli("pin", self.name, "--source", ok=False, contains="--replaces")
        self.spec.write_text(SPEC + "\n", encoding="utf-8")
        self.cli(*args, ok=False, contains="命题指纹不符")

    def reject_table(self, name, files):
        # 直接编译注入错误的快照，避免重新翻译覆盖故意写错的决定文件。
        folder = OUT / "tables" / name
        folder.mkdir(parents=True)
        inputs = {f: (OUT / f).read_bytes() for f in COMMON}
        inputs.update(files)
        (folder / "study.json").write_bytes(files["study.json"])
        with (folder / "check.log").open("w", encoding="utf-8") as log:
            with self.assertRaisesRegex(Rejected, "is false") as failure:
                certify(inputs, metadata(files["study.json"]), folder, log)
        return str(failure.exception)

    def test_wrong_column(self):
        # 仅让翻译器拿错前两列的编号。题名清单、候选行和输入问题都保持原样。
        class Swapped(list):
            def index(self, q):
                return (1, 0, 2)[super().index(q)]

        for name, known, query, rows in [
            ("WrongQuery", {}, "甲", {"u": [0, 1, 3]}),
            ("WrongKnown", {"甲": 1}, "丙", {"u": [0, 1, 3], "v": [1, 0, 4]}),
        ]:
            with self.subTest(name=name):
                files = build({"标题": name, "题目": Swapped(["甲", "乙", "丙"]),
                               "候选": rows, "已知": known, "待查": {query: None}})
                self.assertEqual(files["decision.txt"], b"accept")
                self.assertIn("columnNames", self.reject_table(name, files))

    def test_ignored_zero(self):
        # 只在逐题判断时把 0 当成没填。即使另一题已经导致整表被拒，也须发现遗漏。
        class SkipZero(dict):
            def items(self):
                return ((q, None if a == 0 else a) for q, a in super().items())

        for name, other in [("MissedZero", None), ("MaskedZero", 2)]:
            with self.subTest(name=name):
                files = build({"标题": name, "题目": ["甲", "乙"], "候选": {"u": [1, 1]},
                               "已知": {}, "待查": SkipZero({"甲": 0, "乙": other})})
                self.assertEqual(files["decision.txt"], b"reject" if other is not None else b"accept")
                self.assertIn("requested", self.reject_table(name, files))

    def test_flipped_decision_file(self):
        for name, claim, wrong in [("FalseAccept", 0, b"accept"), ("FalseReject", None, b"reject")]:
            with self.subTest(name=name):
                files = build({"标题": name, "题目": ["甲"], "候选": {"u": [1]},
                               "已知": {}, "待查": {"甲": claim}})
                self.assertNotEqual(files["decision.txt"], wrong)
                files["decision.txt"] = wrong
                self.assertIn("invalid.isEmpty", self.reject_table(name, files))

    def test_wrong_claim_in_witness(self):
        # 0 和 1 都有反例。只把逐题环节的主张改成 1，拒绝决定和反例编号均不变。
        class WrongClaim(dict):
            def items(self):
                return [("甲", 1)]

        files = build({"标题": "反驳了另一个数", "题目": ["甲"], "已知": {},
                       "候选": {"u": [0], "v": [1]}, "待查": WrongClaim({"甲": 0})})
        self.assertEqual(files["decision.txt"], b"reject")
        self.assertIn("proposed[0] = some 1", self.reject_table("WrongClaim", files))

    def test_swapped_proposals(self):
        class Swapped(dict):
            def values(self):
                return reversed(super().values())

        files = build({"标题": "调换两项指定答案", "题目": ["甲", "乙"], "已知": {},
                       "候选": {"u": [0, 0], "v": [1, 1]}, "待查": Swapped({"甲": 0, "乙": 1})})
        self.assertEqual(files["decision.txt"], b"reject")
        self.assertIn("columnNames", self.reject_table("SwappedProposals", files))

    def test_missing_query(self):
        class OnlyFirst(dict):
            def items(self):
                return list(super().items())[:1]

        files = build({"标题": "漏答最后一项", "题目": ["甲", "乙"], "已知": {},
                       "候选": {"u": [0, 0], "v": [1, 0]}, "待查": OnlyFirst({"甲": None, "乙": None})})
        self.assertEqual(files["decision.txt"], b"accept")
        self.assertIn("List.range 2", self.reject_table("MissingQuery", files))

    def test_false_arithmetic(self):
        self.case(GOOD, SPEC.replace("= 4", "= 5"))
        self.reject("is false")

    def test_empty_premise(self):
        self.case("theorem Answer.main : Goal.main := by\n"
                  "  refine ⟨⟨0, ?_⟩, fun _ h => h.elim⟩\n  done\n",
                  "import Framework\ndef Goal.main : Prop := "
                  "Under (fun _ : Nat => False) (fun _ => False)\n")
        self.reject("unsolved goals")

    def test_duplicate_json(self):
        self.case(GOOD)
        (self.folder / "study.json").write_text('{"title":"A","title":"B"}', encoding="utf-8")
        self.reject("JSON 键重复")

    def test_empty_registry(self):
        self.cli("check", ok=False, contains="检查列表为空")

    def test_empty_goals(self):
        self.case(GOOD)
        (self.folder / "study.json").write_text(json.dumps(
            dict(title="A", scope="B", goals={})), encoding="utf-8")
        self.reject("命题清单不能为空")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    unittest.main(verbosity=2)
