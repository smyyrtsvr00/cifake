"""Create English figures from the existing CIFAKE results. No training required."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"
OUT = RESULTS / "figures"
INK, GRAY = "#132d44", "#465e73"
BLUE, ORANGE = "#1765a3", "#b64809"
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": GRAY,
                     "xtick.color": GRAY, "ytick.color": GRAY, "xtick.major.size": 0,
                     "ytick.major.size": 0, "axes.titleweight": "bold"})


def read(filename):
    with (RESULTS / filename).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(fig, filename):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / filename, dpi=280, facecolor="white")
    plt.close(fig)
    print(OUT / filename)


def test_results():
    models = ["CNN-RGB", "CNN-Laplacian", "FFT+LinearSVM"]
    conditions = ["original", "jpeg75", "jpeg50", "blur0.5", "blur1.5"]
    labels = ["Original", "JPEG 75", "JPEG 50", "Blur σ = 0.5", "Blur σ = 1.5"]
    scores = {(r["model"], r["condition"]): r for r in read("metrics.csv")}
    missing = [(m, c) for m in models for c in conditions if (m, c) not in scores]
    if missing:
        raise ValueError(f"Missing rows in metrics.csv: {missing}")
    sizes = {int(scores[m, c]["n"]) for m in models for c in conditions}
    if len(sizes) != 1:
        raise ValueError("The test set sizes do not match.")
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.65))
    fig.subplots_adjust(left=.124, right=.98, top=.755, bottom=.085, hspace=.65, wspace=.45)
    fig.text(.025, .93, "CIFAKE test results by image condition", fontsize=20, weight="bold")
    fig.text(.025, .874, f"Each condition uses the same {sizes.pop():,} images. FAKE is the positive class. All scores are percentages.", color=GRAY)
    cmap = LinearSegmentedColormap.from_list("scale", ["#f5f8fc","#dce9f0","#89c8cc","#237c89","#123b59"])
    fields = [("accuracy","Accuracy"), ("f1","F1-score"), ("precision","Precision"), ("recall","Recall")]
    for ax, (field, title) in zip(axes.flat, fields):
        values = np.array([[float(scores[m,c][field])*100 for m in models] for c in conditions])
        ax.imshow(values, cmap=cmap, aspect="auto", vmin=0, vmax=100)
        ax.set_title(title, loc="left", pad=12, fontsize=14)
        ax.set_xticks(range(3), ["CNN-RGB", "CNN-Laplacian", "FFT + SVM"], fontsize=10)
        ax.xaxis.tick_top()
        ax.set_yticks(range(5), labels, fontsize=10)
        for i,j in np.ndindex(values.shape):
            v = values[i,j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v>=69 else INK,
                    weight="bold" if v == values[i].max() else "normal")
        for edge in [.5,1.5,2.5,3.5]:
            ax.axhline(edge, color="white", lw=1.3)
        for edge in [.5,1.5]:
            ax.axvline(edge, color="white", lw=1.3)
        ax.spines[:].set_visible(False)
    fig.text(.025, .025, "Darker cells indicate higher scores. Bold values mark the highest score in each row.", color=GRAY, fontsize=10)
    save(fig, "cifake_test.png")


def learning_curves():
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.65))
    fig.subplots_adjust(left=.08, right=.975, top=.77, bottom=.10, wspace=.19, hspace=.44)
    fig.text(.03, .93, "CNN training and validation on CIFAKE", fontsize=20, weight="bold")
    fig.text(.03, .875, "The vertical line marks the saved epoch with the lowest validation loss.", color=GRAY)
    for j, (mode, name) in enumerate([("rgb","CNN-RGB"), ("laplacian","CNN-Laplacian")]):
        rows = read(f"history_{mode}.csv")
        epochs = [int(r["epoch"]) for r in rows]
        best = min(rows, key=lambda r: float(r["val_loss"]))
        saved = int(best["epoch"])
        for i, metric in enumerate(["acc", "loss"]):
            ax = axes[i,j]
            scale = 100 if i==0 else 1
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dae4eb")
            ax.spines[:].set_visible(False)
            ax.axvline(saved, color=GRAY, lw=1.25, ls=":")
            for split, color, marker in [("train",BLUE,"o"),("val",ORANGE,"s")]:
                y = [float(r[split+"_"+metric])*scale for r in rows]
                ax.plot(epochs, y, marker=marker, color=color, lw=2, ms=4,
                        label="Training" if split=="train" else "Validation")
            ax.scatter(saved, float(best["val_"+metric])*scale, s=95, edgecolors=ORANGE,
                       facecolors="white", lw=2.3, zorder=5)
            ax.set_xticks(epochs, epochs, fontsize=9)
            ax.set_xlim(.75, epochs[-1]+.25)
            ax.set_ylabel("Accuracy (%)" if i==0 else "Binary cross-entropy")
            if i==0:
                ax.set_title(f"{name}   /   Epoch {saved}", loc="left", fontsize=13, pad=10)
                ax.set_ylim(78,100)
                ax.set_yticks([80,85,90,95,100])
            else:
                ax.set_xlabel("Epoch", labelpad=7)
                ax.set_ylim(0,.46)
                ax.set_yticks([0,.1,.2,.3,.4])
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="upper right",
               bbox_to_anchor=(.985,.92), frameon=False, ncol=2)
    save(fig, "cifake_training.png")


if __name__ == "__main__":
    test_results()
    learning_curves()
