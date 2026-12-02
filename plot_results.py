"""Plot paired pilot measurements. Requires Matplotlib in the plotting environment."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
LABELS = [("bf16","BF16"),("int4","INT4 PTQ"),("int4-mlp","INT4, MLP only"),
          ("sensitive","INT4, 8 groups BF16"),("control","Recovery, then INT4"),("qat","INT4 QAT")]
COLORS = {"torch":"#8b4134","mlx":"#006c80"}


def draw(panel):
    labels = [(arm,name) for arm,name in LABELS if any(
        (ROOT / f"results/{backend}-{arm}-{panel}/summary.json").exists() for backend in COLORS)]
    if not labels:
        return
    fig,axes = plt.subplots(1,2,figsize=(9,3+len(labels)*.29),sharey=True)
    for backend,color in COLORS.items():
        for i,(arm,_) in enumerate(labels):
            path=ROOT/f"results/{backend}-{arm}-{panel}/summary.json"
            if not path.exists(): continue
            s=json.loads(path.read_text())
            y=i+(.14 if backend=="torch" else -.14)
            for ax,x in zip(axes,[s["exact"]/s["samples"]*100,s["p95_ms"]/1000]):
                ax.scatter(x,y,c=color,s=44,zorder=3)
    axes[0].set_yticks(range(len(labels)),[v for _,v in labels])
    axes[0].invert_yaxis()
    for ax,title in zip(axes,["Whole-instruction exact match (%)","Request latency, P95 (s)"]):
        ax.set_title(title,loc="left",fontsize=11)
        ax.set_xlim(left=0)
        ax.xaxis.grid(True,color="#e2e6e7")
        ax.set_axisbelow(True)
        for side in ("top","right","left"): ax.spines[side].set_visible(False)
        ax.tick_params(axis="y",length=0)
    fig.subplots_adjust(left=.26,right=.98,top=.78,bottom=.22,wspace=.18)
    n=64 if panel=="dev64" else 96
    fig.text(.02,.95,f"Qwen3-1.7B on the Apple M4 · {n} paired requests",weight="bold",size=14)
    handles=[Line2D([],[],color=c,marker="o",linestyle="None",label=("torchao / MPS" if k=="torch" else "MLX / Metal")) for k,c in COLORS.items() if list((ROOT/"results").glob(f"{k}-*-{panel}/summary.json"))]
    fig.legend(handles=handles,loc="lower left",bbox_to_anchor=(.26,.02),ncol=2,frameon=False)
    fig.savefig(ROOT/f"results/{panel}-comparison.png",dpi=180,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw("dev64")
    draw("confirm96")
