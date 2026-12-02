"""Fetch the pinned public Qwen3-1.7B checkpoint and check asset integrity."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess

MODEL = "Qwen/Qwen3-1.7B"
REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
CHECKPOINT = Path(__file__).resolve().parent / "assets" / "Qwen3-1.7B"
NAMES = {"config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json",
         "merges.txt", "vocab.json", "model.safetensors.index.json", "LICENSE",
         "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"}


def fetch(entry):
    path = CHECKPOINT / entry["path"]
    def valid(file):
        if not file.exists() or file.stat().st_size != entry["size"]:
            return False
        with file.open("rb") as source:
            if entry.get("lfs"):
                return hashlib.file_digest(source, "sha256").hexdigest() == entry["lfs"]["oid"]
            digest = hashlib.sha1(f"blob {entry['size']}\0".encode() + source.read()).hexdigest()
            return digest == entry["oid"]
    if valid(path):
        return
    temp = path.with_suffix(path.suffix + ".part")
    url = f"https://huggingface.co/{MODEL}/resolve/{REV}/{entry['path']}?download=true"
    subprocess.run(["curl", "-fsSL", "--retry", "4", "--retry-all-errors", "-C", "-",
                    "-o", str(temp), url], check=True)
    if not valid(temp):
        raise ValueError(f"Size or digest mismatch for {path.name}")
    temp.replace(path)
    print(f"Verified {path.name} ({entry['size']:,} bytes)", flush=True)


if __name__ == "__main__":
    CHECKPOINT.mkdir(parents=True, exist_ok=True)
    entries = json.loads(subprocess.check_output(
        ["curl", "-fsSL", f"https://huggingface.co/api/models/{MODEL}/tree/{REV}?expand=true"]))
    required = [e for e in entries if e["path"] in NAMES]
    if len(required) != len(NAMES):
        raise ValueError("Incomplete checkpoint listing")
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, required))
