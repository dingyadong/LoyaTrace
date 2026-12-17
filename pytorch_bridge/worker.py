"""独立进程采集每组原始数据。汇总和验收由父进程另做。"""
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify import load, write_json
from pytorch_bridge.adapter import measure
from pytorch_bridge.evidence import digest


def main(folder):
    plan = load(folder / "plan.json")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print("CPU", sys.version, torch.__version__, "threads", torch.get_num_threads(), flush=True)
    for dtype in plan["dtypes"]:
        raw = measure(plan, dtype)
        write_json(folder / f"raw-{dtype}.json", raw)
        print(dtype, len(raw["rows"]), raw["state_sha256"], raw["inputs_sha256"], digest(raw), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
