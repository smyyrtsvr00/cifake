"""Rapor için görseller -> results/figures/*.png

Kullanım: python src/make_figures.py
robustness.png, results/metrics.csv içindeki TÜM modelleri çizer; Sinan CNN
sonuçlarını ekledikten sonra tekrar çalıştırınca karşılaştırma grafiği güncellenir.
"""
import csv
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import RESULTS_CSV  # noqa: E402
from fft_features import extract_fft_features, log_magnitude_spectrum  # noqa: E402
from preprocessing import (PROCESSED_DIR, PROJECT_ROOT, TEST_CONDITIONS,  # noqa: E402
                           laplacian, load_split)

FIG_DIR = PROJECT_ROOT / "results" / "figures"
REAL_C, FAKE_C = "#257de0", "#f47230"              # sınıf renkleri (sabit)
MODEL_ORDER = ["FFT+LinearSVM", "CNN-RGB", "CNN-Laplacian"]
MODEL_COLORS = ["#257de0", "#f47230", "#00b894"]   # model sırası sabit, renk modele bağlı
TEXT, GRID = "#191919", "#e5e5e5"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#999999", "axes.labelcolor": TEXT,
    "xtick.color": "#666666", "ytick.color": "#666666", "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / name)
    plt.close(fig)
    print("  ", FIG_DIR / name)


def lap_display(L):
    """Laplacian çıktısını gösterim için gri, [0,1] büyüklük haritasına çevirir."""
    m = np.abs(L).mean(axis=-1)
    return np.clip(m / (np.percentile(m, 99) + 1e-8), 0, 1)


def fig_samples(X, y):
    rng = np.random.default_rng(0)
    idx = np.concatenate([rng.choice(np.where(y == c)[0], 4, replace=False) for c in (0, 1)])
    L = laplacian(X[idx])
    fig, axes = plt.subplots(2, 8, figsize=(12, 3.4))
    for j, i in enumerate(idx):
        axes[0, j].imshow(X[i])
        axes[1, j].imshow(lap_display(L[j]), cmap="gray")
        axes[0, j].set_title("REAL" if y[i] == 0 else "FAKE", color=TEXT, fontsize=9)
    for a in axes.ravel():
        a.axis("off")
    axes[0, 0].text(-6, 16, "RGB", rotation=90, va="center", ha="right")
    axes[1, 0].text(-6, 16, "Laplacian", rotation=90, va="center", ha="right")
    fig.suptitle("Sample images and 3×3 Laplacian filter (|output|)", color=TEXT)
    save(fig, "samples_laplacian.png")


def fig_spectra(X, y):
    S = log_magnitude_spectrum(X)
    mr, mf = S[y == 0].mean(0), S[y == 1].mean(0)
    diff = mf - mr
    vmin, vmax = min(mr.min(), mf.min()), max(mr.max(), mf.max())
    lim = np.abs(diff).max()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for a, img, t in [(axes[0], mr, "REAL average"), (axes[1], mf, "FAKE average")]:
        im = a.imshow(img, cmap="Blues", vmin=vmin, vmax=vmax)
        a.set_title(t, color=TEXT)
    fig.colorbar(im, ax=axes[:2], shrink=0.8, label="log(1+|F|)")
    im = axes[2].imshow(diff, cmap="RdBu_r", vmin=-lim, vmax=lim)
    axes[2].set_title("Difference (FAKE − REAL)", color=TEXT)
    fig.colorbar(im, ax=axes[2], shrink=0.8)
    for a in axes:
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle("Mean FFT magnitude spectrum (training set, centered)", color=TEXT)
    save(fig, "fft_mean_spectra.png")


def fig_radial(X, y):
    F = extract_fft_features(X)
    r = np.arange(F.shape[1])
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for c, name, col in [(0, "REAL", REAL_C), (1, "FAKE", FAKE_C)]:
        m, s = F[y == c].mean(0), F[y == c].std(0)
        ax.fill_between(r, m - s, m + s, color=col, alpha=0.15, linewidth=0)
        ax.plot(r, m, color=col, lw=2, label=name)
    ax.set_xlabel("Frequency radius (distance from center)")
    ax.set_ylabel("Mean log(1+|F|)")
    ax.set_title("Radial FFT profile (mean ± 1 std)", color=TEXT)
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
    ax.legend(frameon=False)
    save(fig, "fft_radial_profile.png")


def load_metrics():
    with open(RESULTS_CSV) as f:
        return list(csv.DictReader(f))


def fig_confusion(rows, model):
    r = next(x for x in rows if x["model"] == model and x["condition"] == "original")
    cm = np.array([[int(r["tn"]), int(r["fp"])], [int(r["fn"]), int(r["tp"])]])
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.imshow(cm, cmap="Blues", vmin=0)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=12,
                    color="white" if cm[i, j] > cm.max() * 0.6 else TEXT)
    ax.set_xticks([0, 1], ["REAL", "FAKE"]); ax.set_yticks([0, 1], ["REAL", "FAKE"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"{model} – original test\nacc={float(r['accuracy']):.3f}", color=TEXT)
    ax.spines[:].set_visible(False)
    save(fig, f"confusion_{model.replace('+', '_')}.png")


def fig_robustness(rows):
    conds = list(TEST_CONDITIONS)
    models = [m for m in MODEL_ORDER if any(r["model"] == m for r in rows)]
    models += sorted({r["model"] for r in rows} - set(models))
    n = len(models)
    w = 0.8 / n
    x = np.arange(len(conds))
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for k, m in enumerate(models):
        acc = [float(next((r["accuracy"] for r in rows if r["model"] == m and r["condition"] == c), "nan"))
               for c in conds]
        col = MODEL_COLORS[MODEL_ORDER.index(m)] if m in MODEL_ORDER else "#6a4ce2"
        bars = ax.bar(x + (k - (n - 1) / 2) * w, acc, w * 0.92, color=col, label=m)
        for b, v in zip(bars, acc):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center",
                    fontsize=8, color=TEXT)
    ax.axhline(0.5, color="#666666", lw=1, ls="--")
    ax.set_xticks(x, ["Original", "JPEG q75", "JPEG q50", "Blur σ=0.5", "Blur σ=1.5"])
    ax.set_ylim(0, 1.05); ax.set_ylabel("Accuracy")
    ax.set_title("Robustness to degradation (no retraining; dashed line = chance, 0.5)", color=TEXT)
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
    if n >= 2:
        ax.legend(frameon=False, ncol=n, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    save(fig, "robustness_accuracy.png")


def fig_degraded_examples():
    X0, y0 = load_split("test")
    i = int(np.where(y0 == 0)[0][0]); j = int(np.where(y0 == 1)[0][0])
    labels = ["Original", "JPEG q75", "JPEG q50", "Blur σ=0.5", "Blur σ=1.5"]
    fig, axes = plt.subplots(2, 5, figsize=(9, 4))
    for k, fname in enumerate(TEST_CONDITIONS.values()):
        X, _ = load_split(fname)
        for row, idx in enumerate((i, j)):
            axes[row, k].imshow(X[idx]); axes[row, k].axis("off")
        axes[0, k].set_title(labels[k], fontsize=9, color=TEXT)
    axes[0, 0].text(-6, 16, "REAL", rotation=90, va="center", ha="right")
    axes[1, 0].text(-6, 16, "FAKE", rotation=90, va="center", ha="right")
    fig.suptitle("Examples of degraded test images", color=TEXT)
    save(fig, "degraded_examples.png")


def fig_svm_predictions():
    path = PROJECT_ROOT / "models" / "fft_svm.joblib"
    if not path.exists():
        return
    model = joblib.load(path)["model"]
    X, y = load_split("test")
    pred = model.predict(extract_fft_features(X))
    score = model.decision_function(extract_fft_features(X))
    rng = np.random.default_rng(1)
    ok = rng.choice(np.where(pred == y)[0], 6, replace=False)
    bad = rng.choice(np.where(pred != y)[0], 6, replace=False)
    name = {0: "REAL", 1: "FAKE"}
    fig, axes = plt.subplots(2, 6, figsize=(11, 4.4))
    for row, idxs in enumerate((ok, bad)):
        for k, i in enumerate(idxs):
            a = axes[row, k]
            a.imshow(X[i]); a.axis("off")
            a.set_title(f"true {name[y[i]]}\npredicted {name[pred[i]]} ({score[i]:+.2f})",
                        fontsize=8, color=TEXT)
    axes[0, 0].text(-6, 16, "Correct", rotation=90, va="center", ha="right")
    axes[1, 0].text(-6, 16, "Incorrect", rotation=90, va="center", ha="right")
    fig.suptitle("FFT+SVM correct and incorrect predictions (parentheses: SVM margin, >0 → FAKE)",
                 color=TEXT)
    save(fig, "svm_predictions.png")


def fig_cnn_predictions():
    """CNN-RGB örnekleri; skorlar evaluate_cnn.py çıktısından okunur."""
    path = RESULTS_CSV.parent / "cnn_predictions.csv"
    if not path.exists():
        return
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with np.load(PROCESSED_DIR / TEST_CONDITIONS["original"]) as d:
        X, y, names = d["X"], d["y"], d["names"]
    if [r["filename"] for r in rows] != names.tolist():
        raise ValueError("cnn_predictions.csv test setiyle eşleşmiyor; evaluate_cnn.py'yi çalıştırın.")
    score = np.array([float(r["rgb_fake_score"]) for r in rows])
    pred = (score >= 0.5).astype(int)
    rng = np.random.default_rng(1)
    name = {0: "REAL", 1: "FAKE"}
    fig, axes = plt.subplots(2, 6, figsize=(11, 4.4))
    for row, match in enumerate((pred == y, pred != y)):
        # Her satırda 3 REAL ve 3 FAKE, rastgele seçilir.
        idxs = np.concatenate([rng.choice(np.where(match & (y == c))[0], 3, replace=False)
                               for c in (0, 1)])
        for k, i in enumerate(idxs):
            a = axes[row, k]
            a.imshow(X[i]); a.axis("off")
            a.set_title(f"true {name[y[i]]}\npredicted {name[pred[i]]} ({score[i]:.3f})",
                        fontsize=8, color=TEXT)
    axes[0, 0].text(-6, 16, "Correct", rotation=90, va="center", ha="right")
    axes[1, 0].text(-6, 16, "Incorrect", rotation=90, va="center", ha="right")
    fig.suptitle("CNN-RGB correct and incorrect predictions (parentheses: FAKE score, ≥0.5 → FAKE)",
                 color=TEXT)
    save(fig, "cnn_rgb_predictions.png")


def main():
    X, y = load_split("train")
    print("Görseller oluşturuluyor:")
    fig_samples(X, y)
    fig_spectra(X, y)
    fig_radial(X, y)
    fig_degraded_examples()
    fig_svm_predictions()
    fig_cnn_predictions()
    if RESULTS_CSV.exists():
        rows = load_metrics()
        for m in {r["model"] for r in rows}:
            fig_confusion(rows, m)
        fig_robustness(rows)


if __name__ == "__main__":
    main()
