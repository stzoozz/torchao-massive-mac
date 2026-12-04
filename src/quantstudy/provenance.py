"""Hash the checkpoint files read by the MLX Qwen3 loader without importing MLX."""
import hashlib


def file_digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def checkpoint_files(checkpoint):
    weights = sorted(checkpoint.glob("model*.safetensors"))
    if not weights:
        raise ValueError(f"No model weights found in {checkpoint}")
    return {p.name: file_digest(p) for p in [checkpoint / "config.json", *weights]}


def tokenizer_files(checkpoint):
    names = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
             "added_tokens.json", "special_tokens_map.json", "chat_template.jinja")
    return {name: file_digest(checkpoint / name) for name in names if (checkpoint / name).is_file()}
