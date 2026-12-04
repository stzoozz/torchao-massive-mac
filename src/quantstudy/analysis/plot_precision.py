"""Draw device measurements and optional held-out quality from the verified study summaries."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from quantstudy.paths import RESULTS

STUDY_DIR = RESULTS / "precision-study"
TITLES = {
    "massive": "MASSIVE · 768-example adaptation",
    "massive-strong": "MASSIVE · 6,144-example adaptation",
    "snips": "SNIPS · released checkpoint",
    "snips-adapted": "SNIPS · 1,536-example adaptation",
}
# Group related treatments; color is redundant with each row's label.
LABELS = {
    "original-bf16": ("Original BF16", "original"), "original-w8": ("Original · W8", "original"),
    "original-w4": ("Original · W4", "original"), "adapted-bf16": ("Adapted BF16", "adapted"),
    "adapted-w8": ("W8", "ptq"), "adapted-w6": ("W6", "ptq"), "adapted-w4": ("W4", "ptq"),
    "adapted-mixed": ("W8 attention / W4 MLP", "ptq"),
    "adapted-selected": ("W4 / 8 groups in W8", "ptq"),
    "adapted-w4-control": ("W4 + dense recovery", "recovery"),
    "adapted-w4-qat": ("W4 + QAT", "recovery"),
    "adapted-w4-emb8": ("W4 + 8-bit embedding", "embedding"),
    "adapted-w4-emb4": ("W4 + 4-bit embedding", "embedding"),
}
PALETTE = {"original":"#596471", "adapted":"#284b74", "ptq":"#147575",
           "recovery":"#805279", "embedding":"#a36119"}


def names_and_positions(arms):
    unknown = set(arms) - LABELS.keys()
    if unknown:
        raise ValueError(f"Add explicit labels for these arms: {sorted(unknown)}")
    names = [name for name in LABELS if name in arms]
    y, splits, pos = [], [], 0
    for i, name in enumerate(names):
        if i and LABELS[name][1] != LABELS[names[i - 1]][1]:
            splits.append(pos - .33)
            pos += .32
        y.append(pos)
        pos += 1
    return names, y, splits


def canvas(arms, headings, title, subtitle, note):
    names, y, splits = names_and_positions(arms)
    height = max(4.2, 2.7 + .38 * (y[-1] + 1))
    fig, axes = plt.subplots(1, len(headings), figsize=(10.2, height), sharey=True)
    fig.subplots_adjust(left=.228, right=.982, bottom=.83 / height, top=1 - 1.3 / height, wspace=.23)
    fig.text(.024, 1 - .24 / height, title, size=15, weight="bold", color="#172b3b", va="top")
    fig.text(.025, 1 - .65 / height, subtitle, size=9, color="#425366", va="top")
    fig.text(.025, .13 / height, note, size=8.1, color="#46515c", va="bottom")
    for ax, heading in zip(axes, headings):
        ax.set_title(heading, fontsize=10.5, loc="left", pad=11, color="#172b3b", weight="semibold")
        ax.set_ylim(y[-1] + .55, -.55)
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set_color("#b8c2cb")
        ax.tick_params(axis="both", labelsize=9, length=0, pad=5)
        ax.grid(axis="x", color="#e5eaed", linewidth=.65, zorder=0)
        ax.set_axisbelow(True)
        for split in splits:
            ax.axhline(split, color="#e5eaed", linewidth=.6, zorder=0)
    axes[0].set_yticks(y, [LABELS[name][0] for name in names], color="#253541", fontsize=9.1)
    return fig, axes, names, y


def point(ax, x, y, name, text):
    ax.scatter(x, y, s=37, color=PALETTE[LABELS[name][1]], linewidth=.5, edgecolor="white", zorder=3)
    ax.annotate(text, (x, y), xytext=(5.5,0), textcoords="offset points", ha="left", va="center",
                fontsize=8.35, color="#21333f", annotation_clip=False)


def paired_rows(study, preview):
    groups = defaultdict(dict)
    for name, arm in study["arms"].items():
        panel = tuple(arm["panel_ids"])
        if len(panel) != arm["samples"] or len(set(panel)) != len(panel):
            raise ValueError("Mismatched or duplicate timed request IDs")
        groups[panel][name] = arm
    if not groups:
        return {}
    if (not study["complete"] or len(groups) != 1) and not preview:
        raise ValueError("A final chart requires every timed arm on the same complete panel")
    # A preview displays only arms with an identical request list; never mix prefixes.
    return max(groups.values(), key=lambda group: (len(group), next(iter(group.values()))["samples"]))


def timed_figure(study_name, study, preview):
    arms = paired_rows(study, preview)
    if not arms:
        return None
    n = next(iter(arms.values()))["samples"]
    partial = "Interim · " if preview else ""
    note = ("W is decoder weight precision. The tied embedding/output head stays BF16 unless its precision is shown.\n"
            "Model size counts tensor bytes (decimal GB). P95 measures warm, end-to-end generation on the same requests.")
    fig, axes, names, ypos = canvas(arms, ("Model size (GB)", "Request P95 (s)", "Strict accuracy (%)"),
                                     f"Qwen3-1.7B on Apple M4 | {TITLES[study_name]}",
                                     f"{partial}MLX · batch one · {n} matched requests · accuracy labels are exact matches / requests",
                                     note)
    max_latency = max(arm["p95_ms"] / 1000 for arm in arms.values())
    max_size = max(arm["weight_bytes"] / 1e9 for arm in arms.values())
    axes[0].set_xlim(0, max_size * 1.31)
    axes[1].set_xlim(0, max_latency * 1.34)
    for ax in axes[:2]:
        ax.xaxis.set_major_locator(MaxNLocator(4))
    axes[2].set_xlim(0, 126)
    axes[2].set_xticks([0, 25, 50, 75, 100])
    for name, y in zip(names, ypos):
        arm = arms[name]
        weight, latency = arm["weight_bytes"] / 1e9, arm["p95_ms"] / 1000
        point(axes[0], weight, y, name, f"{weight:.2f}")
        point(axes[1], latency, y, name, f"{latency:.2f}")
        point(axes[2], 100*arm["exact"]/n, y, name, f"{arm['exact']}/{n}")
    return fig


def quality_figure(study_name, study, preview):
    arms = study["arms"]
    if not arms:
        return None
    if not preview and not study["complete"]:
        raise ValueError("A final quality chart requires complete held-out observations")
    fresh = study["fresh_ids"]
    n = len(fresh)
    if len(set(fresh)) != n or set(fresh) & set(study["overlap_ids"]):
        raise ValueError("Fresh and overlap IDs must be distinct")
    for arm in arms.values():
        if arm["fresh"]["samples"] != n:
            raise ValueError("Arms have unequal fresh-panel sizes")
    ref = "adapted-bf16"
    deltas = {}
    for pair in study["comparisons"]:
        if pair["paired_samples"] != n:
            raise ValueError("A paired quality comparison must cover the fresh panel")
        a, b = pair["reference"], pair["candidate"]
        delta, (lo, hi) = pair["accuracy_change_pp"], pair["accuracy_change_95pct_pp"]
        if a == ref:
            deltas[b] = (delta, lo, hi)
        elif b == ref:
            deltas[a] = (-delta, -hi, -lo)
    partial = "Interim · " if preview else ""
    fig, axes, names, ypos = canvas(arms, ("Strict accuracy (%)", "Difference from adapted BF16 (pp)"),
                                     f"Fresh-panel accuracy | {TITLES[study_name]}",
                                     f"{partial}Apple M4 · MLX · batch eight · {n} fresh requests",
                                     f"Difference intervals are paired 95% bootstrap intervals. The {len(study['overlap_ids'])} scalar-overlap requests are excluded.\n"
                                     "This separate panel measures accuracy only.")
    axes[0].set_xlim(0, 117)
    axes[0].set_xticks([0, 25, 50, 75, 100])
    axes[1].axvline(0, lw=1, color="#87939b", zorder=1)
    for name, y in zip(names, ypos):
        correct = arms[name]["fresh"]["exact"]
        point(axes[0], 100*correct/n, y, name, f"{correct}/{n}")
        color = PALETTE[LABELS[name][1]]
        if name == ref:
            axes[1].plot(0, y, marker="D", color=color, markersize=4)
        elif name in deltas:
            delta, lo, hi = deltas[name]
            axes[1].hlines(y, lo, hi, color=color, linewidth=1.4, zorder=2)
            axes[1].plot(delta, y, marker="o", color=color, markersize=5)
    axes[1].xaxis.set_major_locator(MaxNLocator(6))
    axes[1].margins(x=.09)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=STUDY_DIR / "summary.json",
                        help="Verified scalar timing and quality summary from quantstudy.analysis.precision_report")
    parser.add_argument("--quality-summary", type=Path,
                        help="Optional fresh-panel accuracy summary from quantstudy.studies.extended_quality")
    parser.add_argument("--outdir", type=Path, default=STUDY_DIR / "figures")
    parser.add_argument("--study", choices=tuple(TITLES), action="append", help="Repeatable; default is all available")
    parser.add_argument("--format", choices=("png","pdf","svg"), default="png")
    parser.add_argument("--preview", action="store_true", help="Allow an explicitly labeled preview from verified partial summaries")
    args = parser.parse_args()
    sources = [(args.summary, "timed", timed_figure)]
    if args.quality_summary:
        sources.append((args.quality_summary, "fresh-quality", quality_figure))
    generated = 0
    for source, suffix, draw in sources:
        data = json.loads(source.read_text())
        if data["interim"] and not args.preview:
            parser.error("Use --preview with an interim summary")
        for study in args.study or data["studies"]:
            if study not in data["studies"]:
                if suffix == "timed":
                    parser.error(f"Missing requested study {study} in {source}")
                continue
            fig = draw(study, data["studies"][study], data["interim"])
            if fig is None:
                continue
            args.outdir.mkdir(parents=True, exist_ok=True)
            kind = suffix + ("-preview" if data["interim"] else "")
            dest = args.outdir / f"{study}-{kind}.{args.format}"
            fig.savefig(dest, dpi=200, facecolor="white")
            plt.close(fig)
            print(dest)
            generated += 1
    if not generated:
        parser.error("No completed matching observations to plot")


if __name__ == "__main__":
    main()
