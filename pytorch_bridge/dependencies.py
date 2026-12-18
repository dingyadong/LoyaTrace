"""解析适配器的本地 Python 导入，遗漏的运行时依赖会阻止签发实验记录。"""
import ast
from pathlib import Path
import sys
import tokenize

from verify import ROOT
from .diagnose import check


def local_sources(entry, root=ROOT):
    files = set()
    pending = [Path(entry)]
    while pending:
        path = pending.pop()
        if path in files:
            continue
        check(path.resolve() == path and path.is_relative_to(root), f"本地源码路径越界或链接 {path}")
        files.add(path)
        for parent in path.parents:
            if parent == root:
                break
            init = parent / "__init__.py"
            if init.is_file() and init not in files:
                pending.append(init)
        with tokenize.open(path) as src:
            tree = ast.parse(src.read(), str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [root.joinpath(*a.name.split(".")) for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = path.parents[node.level - 1] if node.level else root
                package = base.joinpath(*(node.module or "").split("."))
                names = [package, *(package / a.name for a in node.names if a.name != "*")]
            else:
                continue
            for name in names:
                if name == root:
                    continue
                check(name.is_relative_to(root), f"相对导入越界 {name}")
                for p in (name.with_suffix(".py"), name / "__init__.py"):
                    if p.is_file() and p not in files:
                        pending.append(p)
    return files


def check_imports(plan):
    registered = plan["inputs"]["files"]
    for module in tuple(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if not name or not name.endswith(".py"):
            continue
        # torch.ops 等虚拟模块提供相对占位名，并不对应磁盘上的源码。
        if not Path(name).is_absolute() and not Path(name).is_file():
            continue
        path = Path(name).absolute()
        if not path.is_relative_to(ROOT):
            continue
        rel = path.relative_to(ROOT)
        if path.is_relative_to(sys.prefix) and "site-packages" in rel.parts:
            continue
        check(rel.as_posix() in registered, f"未登记的运行时源码 {rel}，请改为静态导入")
