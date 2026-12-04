"""Read per-request measurements and locate pilot runs alongside other studies."""

import json

from quantstudy.data.records import raw_jsonl


def pilot_run_dirs(results_dir):
    return sorted(
        path for path in results_dir.iterdir()
        if path.is_dir() and path.name.startswith(("mlx-", "torch-"))
    )


def load_run(directory):
    summary = json.loads((directory / "summary.json").read_text())
    rows = raw_jsonl(directory / "requests.jsonl")
    if len(rows) != summary["samples"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Incomplete run or duplicate ID")
    return summary, rows
