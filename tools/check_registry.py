"""检查本地登记的命题和候选来源是否仍与源码一致。"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify import SOURCES, fingerprint, registry, require, snapshot, source_snapshot


def main():
    pins = registry()
    require(pins, "未登记课题")
    for table, read in ((pins, snapshot), (registry(SOURCES), source_snapshot)):
        for name, pin in table.items():
            require(fingerprint(read(name)) == pin, f"{name} 登记指纹与源码不同")
            print(name, pin)


if __name__ == "__main__":
    main()
