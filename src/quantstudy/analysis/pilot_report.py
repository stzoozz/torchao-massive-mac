"""Build readable measurements and paired diagnostics from complete local runs."""
import json
from statistics import mean

from quantstudy.analysis.compare import compare
from quantstudy.analysis.outputs import analyze
from quantstudy.evaluation.runs import load_run, pilot_run_dirs
from quantstudy.paths import RESULTS, ROOT


def generate():
    dirs = pilot_run_dirs(RESULTS)
    runs = {d.name:load_run(d)[0] for d in dirs}
    diagnostic = {d.name:analyze(d) for d in dirs}
    for d in dirs:
        (d/"format_diagnostics.json").write_text(json.dumps(diagnostic[d.name],indent=2)+"\n")
    lines = ["# Apple M4 measurements", "",
             "Batch and concurrency are one. Real request latency includes prompt formatting, tokenization, prefill, decode to EOS or 192 tokens, and text decoding. GB is decimal. Peak active Metal allocation is available for MLX. The exploratory panel uses four warm-ups and one measured pass per arm. Confirmation rotates arm order across four 24-request blocks, each with four separate warm-ups per arm.", ""]
    for panel in ("dev64", "confirm96", "confirm72", "confirm48", "confirm24"):
        names = [f"{b}-{m}-{panel}" for b in ("torch","mlx")
                 for m in ("bf16","int4","int4-mlp","sensitive","control","qat")]
        names = [n for n in names if n in runs]
        if panel not in {"dev64", "confirm96"}:
            names = [name for name in names if not any(
                name.removesuffix(panel) + f"confirm{size}" in runs
                for size in (48, 72, 96) if size > int(panel.removeprefix("confirm"))
            )]
        if not names:
            continue
        n = runs[names[0]]["samples"]
        label = {"dev64":"exploratory", "confirm96":"confirmation"}.get(panel, "preliminary confirmation")
        lines += [f"## {n} {label} Work-dev requests",""]
        if label == "preliminary confirmation":
            lines += ["This is a prefix of the planned 96 requests. All four arms finished these requests. The remaining rotations are incomplete.",""]
        lines += [
                  "| Run | Strict exact | Valid schema | Correct intent¹ | Packed linears | Model GB | Metal peak GB | P50 ms | P95 ms | Mean output tokens |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for name in names:
            s = runs[name]
            assert s["samples"]==n
            d = diagnostic[name]
            peak = f'{s["peak_device_bytes"]/1e9:.2f}' if s["peak_device_bytes"] is not None else "—"
            lines += [f'| [{name}](../results/{name}/summary.json) | {s["exact"]}/{n} | {s["schema_valid"]}/{n} | '
                      f'{d["intent_correct_ignoring_schema"]}/{n} | {s["packed_linear_count"]} | {s["weight_bytes"]/1e9:.3f} | '
                      f'{peak} | {s["p50_ms"]:.0f} | {s["p95_ms"]:.0f} | {s["output_tokens"]/n:.1f} |']
        lines += ["","¹ Diagnostic intent accuracy reads the label independently of whether the slots field has a valid shape. The strict score requires correct intent and every slot in a valid JSON schema.","",
                  "| Paired comparison | Regained | Lost | Difference, pp | Paired bootstrap 95% interval, pp | P95 speed ratio² | Paired request 95% interval for ratio |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        comparisons = {}
        for name in names:
            b,m = name.split("-",1)[0],name.split("-",1)[1].removesuffix("-"+panel)
            if m=="bf16": continue
            refs = ["bf16"] if m not in {"control","qat"} else ["bf16","int4"] + (["control"] if m=="qat" else [])
            for ref in refs:
                other = f"{b}-{ref}-{panel}"
                if other not in names: continue
                c = compare(RESULTS/other, RESULTS/name)
                comparisons[other+"__"+name] = c
                lo,hi = c["paired_bootstrap_95pct_pp"]
                slo,shi = c["paired_request_bootstrap_p95_speedup_95pct"]
                lines += [f'| {b} {ref} → {m} | {c["regained"]} | {c["lost"]} | {c["joint_accuracy_change_pp"]:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {c["p95_speedup"]:.2f}× | [{slo:.2f}, {shi:.2f}] |']
        (RESULTS/f"paired-{panel}.json").write_text(json.dumps(comparisons,indent=2,ensure_ascii=False)+"\n")
        lines += ["","² Reference P95 divided by candidate P95. Values above one indicate lower candidate latency. Intervals describe request-sampling uncertainty on this machine. The timing bootstrap pairs requests within each observed block and does not capture repeat-run, power-state or device variance. When no strict outcomes change, the accuracy bootstrap gives a degenerate interval and cannot establish population equivalence.",""]
    fixed = sorted(RESULTS.glob("*-fixed32.json"))
    if fixed:
        lines+=["## Fixed 32-token timing diagnostic","",
                "Each run repeats the same tokenized prompts twice, in forward and reverse order. An unreachable EOS ID forces equal generation lengths. Each timing cell reports one block median in milliseconds, excluding tokenization and text decoding.","",
                "| Backend | Precision | Requests per block | Forward | Reverse |","|---|---|---:|---:|---:|"]
        for p in fixed:
            r=json.loads(p.read_text())
            a,b=r["block_p50_ms"]
            lines += [f'| {r["backend"]} | {r["mode"]} | {len(r["blocks"][0])} | {a:.0f} | {b:.0f} |']
        lines.append("")
    training = sorted(RESULTS.glob("*-recovery-training.json"))
    if training:
        lines+=["## Recovery budget","",
                "Both arms optimize answer-token cross-entropy on the same training utterances. The control updates the final MLP output projection in BF16 and packs it afterward. QAT uses a packed INT4 forward and a straight-through gradient on that projection. The remaining 195 decoder projections stay frozen and packed.","",
                "| Backend | Steps per arm | Examples | Task tokens per arm | Supervised tokens per arm | Trainable parameters |","|---|---:|---:|---:|---:|---:|"]
        for p in training:
            r=json.loads(p.read_text()); arm=r["arms"][0]
            lines += [f'| [{p.name.split("-")[0]}](../results/{p.name}) | {len(arm["answer_cross_entropy_before_each_update"])} | {len(r.get("examples",r.get("training_records_in_order")))} | {r["student_nonpadding_task_tokens_per_arm"]:,} | {r["supervised_answer_tokens_per_arm"]:,} | {arm["trainable_parameters"]:,} |']
        lines+=["", "| Backend | Training forward | First pass answer CE | Second pass answer CE | Train and export, seconds |", "|---|---|---:|---:|---:|"]
        for p in training:
            r=json.loads(p.read_text())
            for arm in r["arms"]:
                losses=arm["answer_cross_entropy_before_each_update"]
                half=len(losses)//2
                assert half==len(r.get("examples",r.get("training_records_in_order")))
                lines += [f'| {p.name.split("-")[0]} | {arm["arm"]} | {mean(losses[:half]):.3f} | {mean(losses[half:]):.3f} | {arm["train_and_export_seconds"]:.1f} |']
        lines.append("")
    (ROOT / "docs" / "RESULTS.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    generate()
