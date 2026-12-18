import Lean
import Lean.Replay

/- 单独启动。基础环境含标准库、数学库及按课题锁定的模型库模块。三个本地模块均从编译产物
   读取声明，依次交还内核重验，不运行待审模块里的审计程序。 -/
open Lean

private def requireOk (ok : Bool) (msg : String) : IO Unit :=
  unless ok do throw <| IO.userError msg

private def readLocal (mod : Name) : IO ModuleData := do
  let (data, _) ← readModuleData s!"{mod}.olean"
  requireOk (!data.isModule) s!"{mod}: use ordinary imports without the module command"
  requireOk (!data.constants.isEmpty) s!"{mod}: empty module"
  return data

private def runtimeOnly (c : ConstantInfo) : Bool := c.isUnsafe || c.isPartial

private def replayLocal (env : Kernel.Environment) (data : ModuleData) :
    IO Kernel.Environment := do
  let mut decls : Std.HashMap Name ConstantInfo := {}
  for c in data.constants do
    -- 结构递归自动生成可执行副本。只重放对应的安全定义。
    -- 副本从未加入验算环境，任何使用它的证明都无法通过内核。
    if runtimeOnly c then
      let orig := c.name.getPrefix
      let auxiliary := (Compiler.isUnsafeRecName? c.name).isSome || c.name == .str orig "_impl"
      requireOk (auxiliary && data.constants.any (fun d => d.name == orig && !runtimeOnly d))
        s!"unsafe or partial declaration: {c.name}"
      continue
    if c matches .axiomInfo _ then throw <| IO.userError s!"local axiom: {c.name}"
    requireOk (!decls.contains c.name && (env.find? c.name).isNone)
      s!"duplicate declaration: {c.name}"
    decls := decls.insert c.name c
  return ← env.replay decls

/-- 沿实际类型和证明项追溯，包括未被主定理使用的辅助定义。 -/
private def dependencies (env : Kernel.Environment) (roots : Array Name) :
    IO (Array String) := do
  let mut seen : Std.HashSet Name := {}
  let mut todo := roots
  let mut found := #[]
  repeat
    let some n := todo.back? | break
    todo := todo.pop
    if seen.contains n then continue
    seen := seen.insert n
    let some c := env.find? n | throw <| IO.userError s!"missing dependency: {n}"
    if c matches .axiomInfo _ then
      requireOk (#[`propext, `Classical.choice, `Quot.sound].contains n)
        s!"unapproved axiom: {n}"
      found := found.push n.toString
    for dep in c.getUsedConstantsAsSet do
      unless seen.contains dep do todo := todo.push dep
  return found.qsort (· < ·)

private def checkedExpr (r : Except Kernel.Exception Expr) : IO Expr := do
  match r with
  | .ok e => return e
  | .error err => throw <| IO.userError (← err.toMessageData {} |>.toString)

private def isPropSort (env : Environment) (type : Expr) : IO Bool := do
  return (← checkedExpr (Kernel.whnf env {} type)).isProp

/-- 类型别名可能把参数或最终的 Prop 藏起来。每引入一个参数就在相应的
    局部上下文里继续展开，不能去掉量词后留下没有绑定的变量。 -/
private def returnsProp (env : Environment) (type : Expr) : IO Bool := do
  let mut ctx : LocalContext := {}
  let mut t := type
  repeat
    let reduced ← checkedExpr (Kernel.whnf env ctx t)
    let .forallE n domain body bi := reduced | return reduced.isProp
    let x : FVarId := ⟨.num .anonymous ctx.numIndices⟩
    ctx := ctx.mkLocalDecl x n domain bi
    t := body.instantiate1 (mkFVar x)

/-- 下划线开头的名字也能由作者直接声明。用编译器记录的定义位置
    区分显式命名的证明和自动生成的辅助证明。 -/
private def named (env : Environment) (mod : ModuleData) (index : Server.Ilean)
    (ns : Name) : IO (Array Name) :=
  mod.constants.filterMapM fun c => do
    let n := privateToUserName c.name
    unless ns.isPrefixOf n do return none
    if n.getPrefix == ns then return some c.name
    let ref := Lsp.RefIdent.const index.module.toString c.name.toString
    let location := (index.references.get? ref).bind (·.definition?)
    -- where 的声明位置属于外层声明。match 合成的辅助项没有独立定义位置。
    -- 两类声明仍全部重放、追溯公理。用户另写同名定理有独立位置，仍须计入。
    let owner := c.name.getPrefix
    let hasOwner := mod.constants.any (·.name == owner)
    let nested := (location.bind (·.parentDecl?)) == some owner.toString
    let matcher := match c.name with
      | .str _ s => location.isNone && s.startsWith "match_" &&
        ((s.drop 6).toString.splitOn "_").all (·.toNat?.isSome)
      | _ => false
    if hasOwner && (nested || matcher) then return none
    let explicit := location.isSome
    if explicit || (ns == `Answer && !n.isInternal) then
      let sort ← checkedExpr (Kernel.check env {} c.type)
      if ← isPropSort env sort then return some c.name
    return if ← returnsProp env c.type then some c.name else none

/-- 按 Lean 的语法树突出逻辑符号的结合范围，普通算式仍由 Lean 排版。 -/
private def scopeParens (term : Syntax) : Syntax :=
  let binary := #[``Parser.Term.arrow, `«term_↔_», `«term_∧_», `«term_∨_»]
  term.rewriteBottomUp fun parent =>
    if binary.contains parent.getKind || parent.isOfKind `«term¬_» then
      parent.modifyArgs fun args => args.map fun child =>
        if binary.contains child.getKind || child.isOfKind ``Parser.Term.forall ||
            child.isOfKind `«term∃_,_» then
          (Unhygienic.run `(($(⟨child⟩)))).raw
        else child
    else parent

/-- 从已重验的定义打印命题，不使用课题自行登记的简写或中文说明。 -/
private def statement (env : Environment) (value : Expr) (expanded := false) : IO String := do
  let opts := ({} : Options).setBool `pp.funBinderTypes true
  let opts := (opts.setBool `pp.numericTypes true).setBool `pp.natLit false
  let opts := ((opts.setBool `pp.deepTerms true).setBool `pp.proofs true).set `pp.maxSteps (1000000 : Nat)
  let opts := opts.setBool `pp.all expanded
  let render : MetaM Format := PrettyPrinter.ppUsing value fun e => do
    return ⟨scopeParens (← PrettyPrinter.delab e).raw⟩
  let (fmt, _) ← ((withOptions (fun _ => opts) render).run' {} {}).toIO
    { fileName := "<statement>", fileMap := default } { env := env }
  let text := fmt.pretty 100
  requireOk (!text.contains "⋯") "formula truncated by Lean; split the statement for review"
  return text

def main (args : List String) : IO Unit := do
  initSearchPath (← getBuildDir)
  let base ← readLocal `Framework
  let spec ← readLocal `Spec
  let proof ← readLocal `Proof
  -- 命题名不含点。模型库须逐个模块授权，不能通过相似的前缀导入其他模块。
  let (modules, args) := args.span (·.startsWith "TorchLean.")
  let allowed := modules.map String.toName
  requireOk (allowed.isEmpty || spec.imports.any fun d => allowed.contains d.module)
    "Spec must import an approved TorchLean module"
  let mut imports := #[]
  for d in base.imports ++ spec.imports do
    if d.module == `Framework then continue
    requireOk (#[`Init, `Std, `Mathlib].any (·.isPrefixOf d.module) || allowed.contains d.module)
      s!"unapproved import: {d.module}"
    imports := imports.push d
  requireOk (spec.imports.any (·.module == `Framework)) "Spec must import Framework"
  requireOk (proof.imports.any (·.module == `Spec) &&
    proof.imports.all fun d => d.module == `Spec || d.module == `Init)
    "Proof must import only Spec"
  -- 公式排版需要库的记号。只加载上面核准的依赖，三个本地模块仍只重验声明。
  unsafe enableInitializersExecution
  let env ← importModules imports {} 0 (loadExts := true)
  let model ← replayLocal (← replayLocal env.toKernelEnv base) spec
  let checked ← replayLocal model proof
  let specEnv := Environment.ofKernelEnv model
  let proofEnv := Environment.ofKernelEnv checked
  let specIndex ← Server.Ilean.load "Spec.ilean"
  let proofIndex ← Server.Ilean.load "Proof.ilean"
  requireOk (specIndex.module == `Spec && proofIndex.module == `Proof) "wrong declaration index"
  let goals ← named specEnv spec specIndex `Goal
  let answers ← named proofEnv proof proofIndex `Answer
  requireOk ((← named specEnv spec specIndex `Answer).isEmpty &&
    (← named proofEnv proof proofIndex `Goal).isEmpty)
    "Goal belongs in Spec and Answer belongs in Proof"
  requireOk (!args.isEmpty && goals.size == args.length && answers.size == args.length)
    s!"coverage mismatch: expected {args}, goals {goals}, answers {answers}"
  let decls := base.constants ++ spec.constants ++ proof.constants
  let all := (decls.filter fun c => !runtimeOnly c).map (·.name)
  let axioms ← dependencies checked all
  let mut results := #[]
  for id in args do
    let g := Name.str `Goal id
    let a := Name.str `Answer id
    requireOk (goals.contains g && answers.contains a) s!"missing goal or answer: {id}"
    let some (.defnInfo goal) := model.find? g | throw <| IO.userError s!"expected def {g}"
    requireOk ((← isPropSort specEnv goal.type) && goal.levelParams.isEmpty)
      s!"goal must be a closed proposition: {g}"
    let some (.thmInfo ans) := checked.find? a | throw <| IO.userError s!"expected theorem {a}"
    requireOk (ans.type.consumeMData == mkConst g && ans.levelParams.isEmpty)
      s!"statement mismatch: {a} must have type exactly {g}"
    let head := goal.value.consumeMData.getAppFn
    let kind := if head.isConstOf `Under then "Under" else
      if head.isConstOf `Refute then "Refute" else "Prop"
    results := results.push <| Json.mkObj [("id", toJson id), ("kind", toJson kind),
      ("statement", toJson (← statement specEnv goal.value)),
      ("explicit", toJson (← statement specEnv goal.value true)),
      ("axioms", toJson (← dependencies checked #[a]))]
  IO.println <| Json.compress <| Json.mkObj [
    ("runtimeOnly", toJson ((decls.filter runtimeOnly).map (·.name.toString))),
    ("replayed", toJson all.size), ("axioms", toJson axioms), ("goals", toJson results)]
