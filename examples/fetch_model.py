"""下载固定修订的 SmolLM2-135M 示例。只保存通过 SHA256 核对的三个文件。"""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

BASE = "https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/93efa2f097d58c2a74874c7e644dbc9b0cee75a2/"
FILES = {
    "config.json": "1d556eab73b69c7f11f64c557a2f9c6f440bd4c6b89bb2584a6b498c92603843",
    "tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    "model.safetensors": "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1",
}


def main():
    dest = Path(__file__).resolve().parents[1] / "work/SmolLM2-135M"
    dest.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        path = dest / name
        fresh = not path.exists()
        staged = path.with_suffix(path.suffix + ".part") if fresh else path
        if fresh:
            print("下载", name, flush=True)
            with urlopen(BASE + name, timeout=180) as response, staged.open("wb") as out:
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    out.write(block)
        h = sha256()
        with staged.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(block)
        if h.hexdigest() != expected:
            raise SystemExit(f"文件指纹不符，已停止 {staged}")
        if fresh:
            staged.rename(path)
        print(name, h.hexdigest())


if __name__ == "__main__":
    main()
