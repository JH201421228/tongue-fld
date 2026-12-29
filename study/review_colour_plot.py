"""Plot the repeated refits separately from the single-split brightness test."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

root = Path("reports/review")
with (root / "colour-intervals.csv").open() as f:
    stats = {r["first"]: r for r in csv.DictReader(f) if not r["second"]}
with Path("reports/extension/repeat-metrics.csv").open() as f:
    fixed = {
        r["model"]: float(r["auroc"]) for r in csv.DictReader(f) if r["arm"] == "cpu"
    }

navy, teal, rust = "#173957", "#00766f", "#a1421e"
plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.size": 9.6,
        "text.color": navy,
        "xtick.color": navy,
        "ytick.color": navy,
        "axes.labelcolor": navy,
        "axes.edgecolor": "#94a6b4",
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.spines.right": False,
    }
)
fig, axes = plt.subplots(2, 1, figsize=(7.4, 3.94), height_ratios=[4, 3], sharex=True)
fig.subplots_adjust(left=0.285, right=0.88, top=0.895, bottom=0.151, hspace=0.55)
for i, (ax, title, items) in enumerate(
    zip(
        axes,
        [
            "A   Models refitted in ten repetitions",
            "B   Test brightness changed in repetition 1",
        ],
        [
            [
                ("clinical", "Clinical only"),
                ("clinical_image", "Original colour"),
                ("grey", "Greyscale"),
                ("balanced", "Equalised channels"),
            ],
            [
                ("original", "Original brightness"),
                ("dark", "20% darker"),
                ("bright", "20% brighter"),
            ],
        ],
    )
):
    ax.text(
        -0.454, 1.09, title, transform=ax.transAxes, fontsize=10.2, fontweight="bold"
    )
    ax.text(
        1.025, 1.09, "AUROC", transform=ax.transAxes, fontsize=9.3, fontweight="bold"
    )
    ax.set_yticks(range(len(items)), [label for _, label in items])
    ax.set_ylim(len(items) - 0.48, -0.52)
    ax.set_xlim(0.835, 0.927)
    ax.set_xticks([0.84, 0.86, 0.88, 0.90, 0.92])
    ax.tick_params(axis="y", length=0, pad=8)
    ax.grid(axis="x", color="#dbe4e8", lw=0.7)
    ax.set_axisbelow(True)
    for j, (key, _) in enumerate(items):
        x = float(stats[key]["estimate"]) if not i else fixed[key]
        c = navy if key == "clinical" else (teal if not i else rust)
        if not i:
            ax.hlines(
                j, float(stats[key]["lower"]), float(stats[key]["upper"]), lw=2, color=c
            )
        ax.plot(x, j, "o" if not i else "D", ms=5.5, mec="white", mew=0.65, color=c)
        ax.text(
            1.025,
            j,
            f"{x:.4f}",
            transform=ax.get_yaxis_transform(),
            va="center",
            color=c,
        )
axes[1].xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
axes[1].set_xlabel("AUROC", labelpad=2)
fig.savefig(root / "colour-controls.pdf", metadata={"CreationDate": None})
plt.close(fig)
