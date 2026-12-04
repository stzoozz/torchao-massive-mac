"""Run and verify extended paired accuracy screens on new developer-visible examples."""
import argparse
import fcntl
import json
import subprocess
import sys
import time
from contextlib import contextmanager

import numpy as np

from quantstudy.analysis.compare import slot_stats
from quantstudy.data.records import raw_jsonl, write_text
from quantstudy.evaluation.protocol import MAX_TOKENS, Prompt, scored
from quantstudy.evaluation.runs import load_run
from quantstudy.paths import ASSETS, RESULTS, ROOT
from quantstudy.studies.design import ORIGINAL, OUT, STUDIES
from quantstudy.validation.precision import (
    check_fields,
    digest,
    expected_layout,
    id_digest,
    read,
)
from quantstudy.workload import PRECISION_INFERENCE_PATH, stable_order

EXTRA = OUT / "extra"
STARTS = {"massive-strong": 288, "snips-adapted": 32}
N_OVERLAP, N_FRESH, BATCH = 16, 192, 8


def recipes(study):
    arms = STUDIES[study][0]
    if study == "snips-adapted":
        return {"original-bf16": STUDIES["snips"][0]["original-bf16"], **arms}
    return arms


def quality(rows):
    with_slots = [r for r in rows if r["gold_slots"]]
    return {
        "samples": len(rows), "exact": sum(r["exact"] for r in rows),
        "intent_correct": sum(r["intent_correct"] for r in rows),
        "schema_valid": sum(r["schema_valid"] for r in rows), "eos": sum(r["reached_eos"] for r in rows),
        "with_slots": len(with_slots), "exact_with_slots": sum(r["exact"] for r in with_slots),
        "input_tokens": sum(r["input_tokens"] for r in rows), "output_tokens": sum(r["output_tokens"] for r in rows),
    }


class Screen:
    def __init__(self, study):
        self.study = study
        self.data = ASSETS / study.split("-")[0] / "work"
        records = raw_jsonl(self.data/"validation.jsonl")
        self.gold = {r["id"]:r for r in records}
        if len(records) != len(self.gold):
            raise ValueError(f"Duplicate ID in {self.data}")
        self.seed = STUDIES[study][1]
        self.offset = STARTS[study]
        self.n = N_OVERLAP + N_FRESH
        ordered = stable_order(self.gold, self.seed)
        self.panel = ordered[self.offset:self.offset+self.n]
        if len(self.panel) != self.n:
            raise ValueError("The predeclared extended evaluation panel exceeds the data split")
        self.ontology = read(self.data/"ontology.json")
        self.prompt = Prompt(ORIGINAL,self.ontology)
        self.lengths = {i:len(self.prompt.encode(self.gold[i]["text"])) for i in self.panel}
        stop = read(ORIGINAL/"generation_config.json")["eos_token_id"]
        self.stops = {stop} if isinstance(stop,int) else set(stop)
        self.shared = {"backend":"mlx", "inference_path":PRECISION_INFERENCE_PATH,
                       "seed":self.seed, "max_new_tokens":MAX_TOKENS,
                       "tokenizer_files_sha256":{name:digest(ORIGINAL/name) for name in
                                                ("tokenizer.json","tokenizer_config.json","generation_config.json")},
                       "data_sha256":digest(self.data/"validation.jsonl"), "ontology_sha256":digest(self.data/"ontology.json")}

    def verified(self, arm, rehash=False):
        checkpoint,mode,overlay = recipes(self.study)[arm]
        folder = EXTRA/self.study/arm
        report, rows = load_run(folder)
        record_name = "massive-bf16-lora768" if checkpoint==ORIGINAL else checkpoint.name
        fit = read(RESULTS / f"{record_name}-training.json")
        key = "source_weights_sha256" if checkpoint==ORIGINAL else "model_sha256"
        weights = fit[key]
        expected_hashes = {**weights,"config.json":digest(checkpoint/"config.json")}
        layout_fields = expected_layout(checkpoint,mode,expected_hashes)
        want = {**self.shared,"measurement":"batched quality screen","batch_size":BATCH,"offset":self.offset,
                "samples":self.n,"mode":mode,"checkpoint":checkpoint.name,"panel_sha256":id_digest(self.panel),
                "weight_bytes":layout_fields["weight_bytes"], "packed_bit_counts":layout_fields["packed_bit_counts"],
                "overlay_sha256":digest(overlay) if overlay else None}
        if "precision_mask_sha256" in layout_fields:
            want["precision_mask_sha256"] = layout_fields["precision_mask_sha256"]
        check_fields(report,want,folder)
        if rehash and {p.name:digest(p) for p in checkpoint.glob("model*.safetensors")} != weights:
            raise ValueError(f"On-disk weights differ from their fit-stage digest in {checkpoint.name}")
        check_fields(report,{"checkpoint_files_sha256":expected_hashes},folder)
        if [r["id"] for r in rows] != self.panel:
            raise ValueError(f"Unpaired or reordered rows in {folder}")
        for r in rows:
            ident = r["id"]
            gold = self.gold[ident]
            tokens = r["generated_ids"]
            if (not tokens or len(tokens)>MAX_TOKENS or any(t in self.stops for t in tokens[:-1])
                    or (tokens[-1] not in self.stops and len(tokens) != MAX_TOKENS)):
                raise ValueError(f"Invalid recorded stopping condition in {folder}/{ident}")
            output = self.prompt.tokenizer.decode(tokens,skip_special_tokens=True)
            exact, intent, valid = scored(gold,output)
            check_fields(r,{"text":gold["text"],"gold_intent":gold["intent"],"gold_slots":gold["slots"],
                            "output":output,"input_tokens":self.lengths[ident],"output_tokens":len(tokens),
                            "reached_eos":tokens[-1] in self.stops,"exact":exact,"intent_correct":intent,"schema_valid":valid},
                         f"{folder}/{ident}")
        check_fields(report,quality(rows),folder)
        if checkpoint != ORIGINAL:
            fit_ids = {r["id"] for r in fit["training_records"]}
            if set(self.panel) & fit_ids or fit["train_dataset_sha256"] != digest(self.data/"train.jsonl"):
                raise ValueError(f"Invalid adaptation training partition for {checkpoint.name}")
        return report, rows

    def overlap(self,arm,batched,rows):
        timed = "snips" if self.study=="snips-adapted" and arm=="original-bf16" else self.study
        _, seed, start, blocks, size = STUDIES[timed]
        if seed != self.seed:
            raise ValueError("Batched and scalar seed mismatch")
        meta = {k:batched[k] for k in ("backend","inference_path","mode","checkpoint","checkpoint_files_sha256","overlay_sha256",
                                       "data_sha256","ontology_sha256","tokenizer_files_sha256","max_new_tokens",
                                       "weight_bytes","packed_bit_counts","seed")}
        if "precision_mask_sha256" in batched:
            meta["precision_mask_sha256"] = batched["precision_mask_sha256"]
        scalar = {}
        for block in range(blocks):
            at = start + block*size
            if at >= self.offset+N_OVERLAP or at+size <= self.offset:
                continue
            folder=OUT/timed/"blocks"/f"{block}-{arm}"
            if not (folder/"summary.json").is_file():
                return None
            summary, serial_rows = load_run(folder)
            check_fields(summary,{**meta,"offset":at,"samples":size,"split":"validation"},folder)
            want_ids = stable_order(self.gold,self.seed)[at:at+size]
            if [r["id"] for r in serial_rows]!=want_ids or summary["panel_sha256"]!=id_digest(want_ids):
                raise ValueError(f"Unexpected scalar validation IDs at {folder}")
            for r in serial_rows:
                gold = self.gold[r["id"]]
                eq, intent, valid = scored(gold,r["output"])
                check_fields(r, {"text":gold["text"], "gold_intent":gold["intent"], "gold_slots":gold["slots"],
                                 "input_tokens":len(self.prompt.encode(gold["text"])),
                                 "exact":eq,"intent_correct":intent,"schema_valid":valid}, folder)
                scalar[r["id"]]=r
        if not set(self.panel[:N_OVERLAP]).issubset(scalar):
            raise ValueError("Timed and batched panels do not match the overlap design")
        pairs=[(scalar[r["id"]],r) for r in rows[:N_OVERLAP]]
        changed=[{"id": x["id"],"scalar_exact": x["exact"],"batch_exact": y["exact"]}
                 for x,y in pairs if x["output"]!=y["output"]]
        return {"scalar_study":timed,"samples":len(pairs),"same_output_bytes":len(pairs)-len(changed),
                "same_strict_score":sum(x["exact"]==y["exact"] for x,y in pairs),
                "scalar_exact":sum(x["exact"] for x,y in pairs),"batched_exact":sum(y["exact"] for x,y in pairs),
                "byte_mismatches":changed}


@contextmanager
def arm_lock(folder):
    folder.parent.mkdir(parents=True,exist_ok=True)
    with folder.open("a") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another process is evaluating {folder.stem}") from None
        yield


def run(study, names=None):
    screen = Screen(study)
    arms = recipes(study)
    if names and set(names)-arms.keys():
        raise ValueError("Unrecognized arm for this study")
    for name, (checkpoint, mode, overlay) in arms.items():
        if names and name not in names:
            continue
        out = EXTRA/study/name
        with arm_lock(ROOT/".cache"/"extended-locks"/f"{study}-{name}.lock"):
            if (out/"summary.json").is_file():
                screen.verified(name)
                continue
            if out.exists():
                backup=ROOT/".cache"/"interrupted-extended"
                backup.mkdir(parents=True,exist_ok=True)
                out.rename(backup/f"{study}-{name}-{time.time_ns()}")
            cmd = [
                sys.executable, "-u", "-m", "quantstudy.evaluation.batch",
                "--checkpoint", str(checkpoint), "--mode", mode, "--tokenizer", str(ORIGINAL),
                "--data", str(screen.data), "--seed", screen.seed, "--offset", str(screen.offset),
                "--count", str(screen.n), "--batch", str(BATCH), "--out", str(out),
            ]
            if overlay:
                cmd.extend(["--overlay", str(overlay)])
            print(f"{study} extended quality arm {name}", flush=True)
            subprocess.run(cmd, check=True)
            screen.verified(name)


def paired(reference, candidate, a, b):
    if [r["id"] for r in a] != [r["id"] for r in b] or len(a)!=N_FRESH:
        raise ValueError("Paired quality estimates require the registered fresh evaluation IDs")
    delta=np.array([int(y["exact"])-int(x["exact"]) for x,y in zip(a,b)])
    rng=np.random.default_rng(17)
    selected=rng.integers(len(delta),size=(4000,len(delta)))
    estimates=100*delta[selected].mean(axis=1)
    return {"reference":reference,"candidate":candidate,"paired_samples":len(delta),
            "reference_exact":sum(x["exact"] for x in a),"candidate_exact":sum(x["exact"] for x in b),
            "regained":int((delta==1).sum()),"lost":int((delta==-1).sum()),
            "accuracy_change_pp":float(100*delta.mean()),
            "accuracy_change_95pct_pp":np.quantile(estimates,[.025,.975],method="inverted_cdf").tolist()}


def summarize(study,partial):
    screen=Screen(study)
    observations={}
    arms={}
    for name in recipes(study):
        folder=EXTRA/study/name
        if not (folder/"summary.json").exists():
            if partial:
                continue
            raise ValueError(f"Missing extended observations for {study}/{name}")
        meta,rows=screen.verified(name,rehash=not partial)
        overlap=screen.overlap(name,meta,rows)
        if overlap is None and not partial:
            raise ValueError(f"Missing matching serial anchor for {study}/{name}")
        fresh=rows[N_OVERLAP:]
        observations[name]=fresh
        stats=quality(fresh)
        arms[name]={"overlap":overlap,"fresh":{**stats,"strict_accuracy":stats["exact"]/len(fresh),
                    "slot_metrics":slot_stats(fresh)},"weight_bytes":meta["weight_bytes"],
                    "checkpoint":meta["checkpoint"],"checkpoint_files_sha256":meta["checkpoint_files_sha256"],
                    "overlay_sha256":meta["overlay_sha256"],"packed_bit_counts":meta["packed_bit_counts"],
                    "precision_mask_sha256":meta.get("precision_mask_sha256")}
    pairs=[("adapted-bf16",name) for name in arms if name not in ("original-bf16","adapted-bf16")]
    pairs.extend([("original-bf16","adapted-bf16"),("original-bf16","adapted-w4"),
                  ("adapted-w4","adapted-w4-qat"),("adapted-w4-control","adapted-w4-qat"),
                  ("adapted-w4","adapted-w4-control")])
    return {"seed":screen.seed,"overlap_offset":screen.offset,"overlap_ids":screen.panel[:N_OVERLAP],
            "fresh_offset":screen.offset+N_OVERLAP,"fresh_ids":screen.panel[N_OVERLAP:],
            "complete":len(arms)==len(recipes(study)) and all(s["overlap"] is not None for s in arms.values()),
            "arms":arms,"comparisons":[paired(a,b,observations[a],observations[b]) for a,b in pairs if a in arms and b in arms]}


def render(payload):
    title="Interim extended accuracy screen" if payload["interim"] else "Extended accuracy screen"
    lines=[f"# {title}","",payload["scope"],"",payload["uncertainty"],""]
    for study,result in payload["studies"].items():
        lines.extend([f"## {study}","","| Arm | Strict correct | With gold slots | Intent | Valid schema | Mean output tokens | Same output on scalar overlap | Same strict score on scalar overlap |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for name,r in result["arms"].items():
            s,o=r["fresh"],r["overlap"]
            text=f"{o['same_output_bytes']}/{o['samples']}" if o else "Pending"
            correct=f"{o['same_strict_score']}/{o['samples']}" if o else "Pending"
            n=s["samples"]
            lines.append(f"| {name} | {s['exact']}/{n} | {s['exact_with_slots']}/{s['with_slots']} | {s['intent_correct']}/{n} | {s['schema_valid']}/{n} | {s['output_tokens']/n:.1f} | {text} | {correct} |")
        lines.extend(["","| Reference → candidate | Paired N | Accuracy change, pp [95%] | Regained / lost |","|---|---:|---:|---:|"])
        for r in result["comparisons"]:
            lo,hi=r["accuracy_change_95pct_pp"]
            lines.append(f"| {r['reference']} → {r['candidate']} | {r['paired_samples']} | {r['accuracy_change_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}] | {r['regained']} / {r['lost']} |")
        lines.append("")
    return "\n".join(lines)


def report(partial):
    payload={"interim":partial,"inference_path":PRECISION_INFERENCE_PATH,
             "scope":"Batch-eight free generation on 192 fresh Work-dev requests per dataset. The separate 16-request overlap checks decoded UTF-8 output equality and strict-score agreement against batch-one inference with identical checkpoint and precision. Batch-dependent outputs can differ. Read latency only from the separate timed, single-request study.",
             "uncertainty":"Pointwise 95% percentile intervals from 4,000 paired request bootstrap resamples (seed 17) on the fresh panel. The 16 overlap requests are excluded from these estimates.",
             "studies":{name:summarize(name,partial) for name in STARTS}}
    EXTRA.mkdir(parents=True,exist_ok=True)
    dest=EXTRA/("summary.partial.json" if partial else "summary.json")
    if dest.exists():
        prev=read(dest)["studies"]
        for name,study in prev.items():
            now=payload["studies"][name]["arms"]
            for arm,entry in study["arms"].items():
                if arm not in now or (entry["overlap"] is not None and now[arm]["overlap"] is None):
                    raise ValueError(f"Existing {dest.name} has more verified evidence for {name}/{arm}")
    write_text(dest,json.dumps(payload,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    write_text(dest.with_suffix(".md"),render(payload))
    print(dest)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--run",choices=STARTS)
    action.add_argument("--report",action="store_true")
    parser.add_argument("--arms",nargs="+",help="Run just these named arms in their registered order")
    parser.add_argument("--partial",action="store_true",help="Report available verified arms; keep final evidence separate")
    args=parser.parse_args()
    if args.partial and not args.report:
        parser.error("--partial requires --report")
    if args.arms and not args.run:
        parser.error("--arms requires --run")
    if args.run:
        run(args.run, args.arms)
    else:
        report(args.partial)


if __name__=="__main__":
    main()
