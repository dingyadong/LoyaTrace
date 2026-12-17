"""把有限候选表翻译成封闭的 Lean 问题，按题名复核已知条件和待查列。"""
import json


PROOF_HEADER = """

/-- 带着原编号逐行筛选，与对每个编号单独取行筛选，得到同一列编号。 -/
theorem scan {α : Type} {n : Nat} (v : Vector α n) (p : α → Bool) :
    (List.finRange n).filter (fun i => p v[i]) =
    (((List.finRange n).zip v.toList).filter (fun z => p z.2)).map Prod.fst := by
  have hz : (List.finRange n).zip v.toList = (List.finRange n).map (fun i => (i, v[i])) := by
    apply List.ext_getElem
    · simp
    · intro i hi hj
      simp
  rw [hz, List.filter_map, List.map_map]
  simp [Function.comp_def]

/-- 逐行检查覆盖每个合法编号，包括取值重复的行。 -/
theorem every {α : Type} {n : Nat} (v : Vector α n) (p : α → Prop)
    (h : ∀ r ∈ v.toList, p r) : ∀ i : Fin n, p v[i] :=
  fun i => h _ (Vector.mem_toList_iff.mpr (Vector.getElem_mem i.isLt))
"""


def validate(condition, reason):
    if not condition:
        raise ValueError(reason)


def number(x):
    return type(x) is int and x >= 0


def lean_answer(value):
    return "none" if value is None else f"some {value}"


def build(data, model=None):
    fields = {"标题", "题目", "候选", "已知", "待查"}
    validate(isinstance(data, dict) and set(data) == fields, "候选表需要标题、题目、候选、已知、待查")
    title, qs = data["标题"], data["题目"]
    models, seen, queries = data["候选"], data["已知"], data["待查"]
    validate(isinstance(qs, list) and qs and all(isinstance(q, str) for q in qs)
             and len(set(qs)) == len(qs), "题目必须是非空、无重名的字符串列表")
    validate(isinstance(models, dict) and models and isinstance(seen, dict)
             and isinstance(queries, dict) and queries, "候选与待查不能为空，已知允许空字典")
    names, answers = list(models), list(models.values())
    for name in [title, *qs, *names]:
        validate(isinstance(name, str) and name.strip() and name.isprintable(), "名称需要可打印的文字")
    for name, row in models.items():
        validate(isinstance(row, list) and len(row) == len(qs) and all(map(number, row)),
                 f"候选 {name} 必须为每道题给出非负整数答案")
    validate(all(q in qs and number(a) for q, a in seen.items()), "已知题目或答案无效")
    validate(all(q in qs and (a is None or number(a)) for q, a in queries.items()),
             "待查答案请填非负整数或 null")
    n, m = len(answers), len(qs)
    obs = [(qs.index(q), a) for q, a in seen.items()]
    cols = [qs.index(q) for q in queries]
    active = [i for i, row in enumerate(answers) if all(row[j] == a for j, a in obs)]
    vector = ",\n  ".join("#v" + str(row) for row in answers)
    indices = ", ".join(f"⟨{j}, by decide⟩" for j in cols)
    proposals = ", ".join(lean_answer(a) for a in queries.values())
    # 按题名从输入另取预期答案，避免用正在核对的列号或答案序列回填。
    known = ", ".join(f"(some {json.dumps(q, ensure_ascii=False)}, {a})" for q, a in seen.items())
    asked = ", ".join(f"(some {json.dumps(q, ensure_ascii=False)}, {lean_answer(queries[q])})"
                      for q in queries)
    spec_start, proof_start = "import Framework", "import Spec"
    goals = {}
    scope = "只检查输入表中列出的候选。相容性与唯一性均相对于这张表。题目与候选的顺序见 input.json。"
    if model is not None:
        spec_start, proof_start, parent = model
        goals.update(parent["goals"])
        scope = (parent["scope"] + " 本次另核对候选表是否覆盖该来源中的所有候选及其逐题输出。"
                 "已知答案是查询条件，不保证观测本身正确。题序和行序见 input.json。")
    source = [f"""{spec_start}

set_option maxRecDepth 4096

def rows : Vector (Vector Nat {m}) {n} := #v[
  {vector}]
def columnNames : List String := {json.dumps(qs, ensure_ascii=False)}
def observed : List (Nat × Nat) := {obs}
def requested : Vector (Fin {m}) {len(cols)} := #v[{indices}]
def proposed : Vector (Option Nat) {len(cols)} := #v[{proposals}]
def matchesRow (r : Vector Nat {m}) : Bool :=
  observed.all fun p => r[p.1]? == some p.2
def fit (i : Fin {n}) : Bool := matchesRow rows[i]
"""]
    proof = [proof_start + PROOF_HEADER]

    def add(key, description, statement, steps=None):
        validate(key not in goals, f"题表与来源课题的命题重名 {key}")
        goals[key] = description
        source.append(f"def Goal.{key} : Prop := {statement}\n")
        if steps is None:
            steps = f"unfold Goal.{key}\n  decide +kernel"
        proof.append(f"theorem Answer.{key} : Goal.{key} := by\n  {steps}\n")

    add("lookup", "按列号取回已知题名和待查题名，连同各自的答案逐项核对输入顺序。",
        f"""(observed.map fun p => (columnNames[p.1]?, p.2)) = [{known}] ∧
    (requested.toList.map fun j => columnNames[j.val]?).zip proposed.toList = [{asked}]""")
    add("remaining", f"有 {len(active)} 个候选符合全部已知答案，按输入顺序从零编号为 {active}。",
        f"(List.finRange {n}).filter fit = {active}",
        "unfold Goal.remaining fit\n  rw [scan]\n  decide +kernel")
    first_query = len(goals)
    if not active:
        add("empty", "没有相容候选。无法由这张表支持任何待查答案。",
            f"∀ i : Fin {n}, fit i = false",
            "exact every rows (fun r => matchesRow r = false) (by decide +kernel)")
    else:
        for idx, (q, proposal) in enumerate(queries.items()):
            j, first = cols[idx], active[0]
            col = f"requested[{idx}]"
            value = answers[first][j]
            other = next((i for i in active if answers[i][j] != value), None)
            key = f"query{idx}"
            if other is None:
                add(key, f"「{q}」在候选内唯一确定为 {value}。",
                    f"Under (fun i : Fin {n} => fit i = true) (fun i => rows[i][{col}] = {value})",
                    f"refine ⟨⟨{first}, by decide +kernel⟩, ?_⟩\n  "
                    f"exact every rows (fun r => matchesRow r = true → r[{col}] = {value}) (by decide +kernel)")
            else:
                second = answers[other][j]
                add(key, f"「{q}」不能唯一确定。候选 {first}（{names[first]}）给 {value}，"
                    f"候选 {other}（{names[other]}）给 {second}。",
                    f"fit {first} = true ∧ fit {other} = true ∧ "
                    f"rows[{first}][{col}] = {value} ∧ rows[{other}][{col}] = {second} ∧ "
                    f"rows[{first}][{col}] ≠ rows[{other}][{col}]")
            if proposal is not None and (other is not None or proposal != value):
                bad = first if proposal != value else other
                add(f"refute{idx}", f"拒绝主张「{q} 必为 {proposal}」。反例为候选 {bad}（{names[bad]}）。",
                    f"fit {bad} = true ∧ proposed[{idx}] = some {proposal} ∧ rows[{bad}][{col}] ≠ {proposal}")
    # 只取本表实际列出的回答和反例命题，排除来源课题里的同类名称。
    results = list(goals)[first_query:]
    answered = [int(key[5:]) for key in results if key.startswith("query")]
    refuted = [int(key[6:]) for key in results if key.startswith("refute")]
    decision = b"reject" if "empty" in results or refuted else b"accept"
    add("decision", "核对回答和反例的命题编号及决定文件。至少有一行相容且所有指定答案均无反例才接受。",
        f"""
    let invalid := (List.finRange {len(cols)}).filter fun i =>
      proposed[i].any fun a => rows.toList.any fun r => matchesRow r && r[requested[i]] != a
    (if rows.toList.any matchesRow then List.range {len(cols)} else []) = {answered} ∧
    invalid.map Fin.val = {refuted} ∧
      (if rows.toList.any matchesRow && invalid.isEmpty then "accept" else "reject") =
        (include_str "decision.txt")""")
    if model is not None:
        source.append(f"def rowNames : List String := {json.dumps(names, ensure_ascii=False)}\n")
        add("sourceCover", "来源列举覆盖每个允许的候选。",
            "∀ r : Source.Candidate, r ∈ Source.candidates", "exact Source.complete")
        add("sourceNames", "题名、候选名及两者的顺序均与来源相同。",
            "columnNames = Source.columns ∧ rowNames = Source.candidates.map Source.label")
        add("sourceData", "每个答案和每行的相容判定都与按来源求值后对照已知条件的结果一致。",
            """(rows.toList.map fun v => (v.toList, matchesRow v)) =
    (Source.candidates.map fun r =>
      let out := Source.values r
      (out, observed.all fun p => out[p.1]? == some p.2))""")
    info = {"title": title, "scope": scope, "goals": goals}
    return {"Spec.lean": "\n".join(source).encode(), "Proof.lean": "\n".join(proof).encode(),
            "study.json": json.dumps(info, ensure_ascii=False, indent=2).encode(),
            "decision.txt": decision}
