"""Verify every saved run against the pinned task data and every local recovery artifact."""
import hashlib
import json

from quantstudy.data.records import raw_jsonl
from quantstudy.evaluation.protocol import percentile, scored
from quantstudy.evaluation.runs import load_run, pilot_run_dirs
from quantstudy.paths import ASSETS, DATA, RESULTS
from quantstudy.workload import stable_order


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_inference(directory, ordered, gold):
    report, rows = load_run(directory)
    ids = [r["id"] for r in rows]
    expected = ordered[report["offset"]:report["offset"] + report["samples"]]
    if ids != expected or hashlib.sha256("\n".join(ids).encode()).hexdigest() != report["panel_sha256"]:
        raise ValueError(f"Unexpected panel in {directory}")
    for row in rows:
        record = gold[row["id"]]
        if (row["text"], row["gold_intent"], row["gold_slots"]) != (record["text"],record["intent"],record["slots"]):
            raise ValueError(f"Altered label in {directory} on {row['id']}")
        if scored(record,row["output"]) != (row["exact"],row["intent_correct"],row["schema_valid"]):
            raise ValueError(f"Scoring mismatch in {directory} on {row['id']}")
        if row["input_tokens"] < 1 or not 0 < row["output_tokens"] <= report["max_new_tokens"] or row["latency_ms"] <= 0:
            raise ValueError(f"Invalid request measurements in {directory}")
    for field in ("exact", "schema_valid", "intent_correct", "output_tokens"):
        if sum(r[field] for r in rows) != report[field]:
            raise ValueError(f"{field} mismatch in {directory}")
    if report['p95_ms'] != percentile([r['latency_ms'] for r in rows],95):
        raise ValueError(f"P95 mismatch in {directory}")
    if report.get("blocks"):
        arm = directory.name.split("-")[1]
        block_root = directory.parent / "confirmation-blocks" / report["backend"]
        combined = []
        for index in range(report["blocks"]):
            source = block_root / f"block{index}-{arm}"
            check_inference(source, ordered, gold)
            combined.extend(raw_jsonl(source / "requests.jsonl"))
        if rows != combined:
            raise ValueError(f"Merged confirmation rows disagree with blocks in {directory}")
    if report.get("overlay"):
        artifact = ASSETS / f"{report['backend']}-recovery48"/report["overlay"]
        if digest(artifact) != report["overlay_sha256"]:
            raise ValueError(f"Evaluated artifact mismatch in {directory}")
    return len(rows)


def main():
    output = RESULTS
    reference = json.loads((output / "data_manifest.json").read_text())
    ids = set()
    for rel, stats in reference["staged_partition_stats"].items():
        records = raw_jsonl(DATA.parent / rel)
        split_ids = {r["id"] for r in records}
        if len(records) != stats["rows"] or len(records) != len(split_ids) or (split_ids & ids):
            raise ValueError(f"Bad staged data for {rel}")
        ids.update(split_ids)
    gold = {r["id"]:r for r in raw_jsonl(DATA/"validation.jsonl")}
    ordered = stable_order(gold,"local-m4/work-dev/v1")
    train = {r["id"] for r in raw_jsonl(DATA/"train.jsonl")}
    runs = {directory.name: check_inference(directory, ordered, gold) for directory in pilot_run_dirs(output)}
    recoveries = []
    for p in output.glob("*-recovery-training.json"):
        backend = p.name.split("-")[0]
        s = json.loads(p.read_text())
        examples = s.get("examples", s.get("training_records_in_order"))
        example_ids = [e['id'] for e in examples]
        if len(set(example_ids)) != len(example_ids) or not set(example_ids).issubset(train) or set(example_ids) & set(gold):
            raise ValueError(f"Bad recovery training input in {p}")
        if {a["arm"] for a in s["arms"]} != {"control","qat"}:
            raise ValueError(f"Missing treatment or control in {p}")
        for a in s["arms"]:
            artifact = ASSETS / f"{backend}-recovery48"/a["overlay"]
            if digest(artifact) != a["overlay_sha256"]:
                raise ValueError(f"Overlay hash mismatch for {artifact}")
        recoveries.append(backend)
    mask = output / "torch-sensitivity.json"
    if mask.exists():
        s=json.loads(mask.read_text())
        if not set(s['training_ids']).issubset(train) or len(set(s['keep_groups']))!=8 or len(s['rankings'])!=56:
            raise ValueError("Invalid calibration")
    fixed_checks = []
    for p in sorted(output.glob("*-fixed32.json")):
        s = json.loads(p.read_text())
        b = s["blocks"]
        if len(b) != 2 or not b[0]:
            raise ValueError(f"Missing timing blocks in {p}")
        original_ids = [r["id"] for r in b[0]]
        if (original_ids != [r["id"] for r in reversed(b[1])]
                or len(set(original_ids)) != len(original_ids)
                or any(r['generated_tokens'] != 32 or r['ms'] <= 0 for block in b for r in block)):
            raise ValueError(f"Invalid 32-token timing blocks in {p}")
        for pct in (50, 95):
            if [percentile([r["ms"] for r in block], pct) for block in b] != s[f"block_p{pct}_ms"]:
                raise ValueError(f"Incorrect P{pct} in {p}")
        fixed_checks.append(p.name)
    print(json.dumps({"verified_inference_runs":runs, "verified_overlay_pairs":sorted(recoveries),
                      "verified_fixed_length_timings": fixed_checks,
                      "unique_records_in_semantic_runs":len({r['id'] for name in runs for r in raw_jsonl(output/name/'requests.jsonl')})},indent=2))


if __name__=="__main__":
    main()
