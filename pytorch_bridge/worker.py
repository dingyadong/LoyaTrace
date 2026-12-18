"""独立进程只负责采集，父进程另行还原权重与输入。"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify import load, write_json
from pytorch_bridge.diagnose import check
from pytorch_bridge.dependencies import check_imports
from pytorch_bridge.evidence import digest
from pytorch_bridge.runtime import adapter, configure_device, locate


def main(folder):
    plan = load(folder / "plan.json")
    request = load(folder / "request.json")
    check(digest(request) == plan["request_sha256"], "请求与运行计划不符")
    module = adapter(plan["adapter"])
    actual = configure_device(request, plan["dtypes"], getattr(module, "PACKAGES", ()))
    check(actual == plan["environment"], "子进程的实际设备、环境与计划不符")
    print("environment", digest(actual), flush=True)
    for dtype in plan["dtypes"]:
        raw = module.measure(dict(plan, **locate(request)), dtype)
        check_imports(plan)
        check(raw["device"] == actual["device"], "实测张量设备与运行计划不符")
        write_json(folder / f"raw-{dtype}.json", raw)
        print(dtype, len(raw["rows"]), raw["state_sha256"], raw["inputs_sha256"], digest(raw), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
