"""Classify the images in samples/inputs with all three models. No dataset required.

Run: python src/classify_samples.py
Output: samples/outputs/predictions.csv and predictions.png
"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from app import Classifier, read_image
from fft_features import log_magnitude_spectrum
from preprocessing import PROJECT_ROOT, laplacian

INPUTS = PROJECT_ROOT / "samples" / "inputs"
OUTPUTS = PROJECT_ROOT / "samples" / "outputs"


def classify_samples():
    """Return (file name, true label, image, result) for every sample."""
    classifier = Classifier()
    samples = []
    for path in sorted(INPUTS.glob("*.png")):
        image = read_image(path.read_bytes())
        # The true label is the last part of the name, e.g. 01_REAL.png.
        samples.append((path.name, path.stem.split("_")[-1], image, classifier.analyze(image)))
    if not samples:
        raise FileNotFoundError(f"No PNG images in {INPUTS}")
    return samples


def plot(samples):
    """Show each model input with its prediction. Red titles mark mistakes."""
    fig, axes = plt.subplots(3, len(samples), figsize=(2 * len(samples), 7), squeeze=False)
    for j, (name, truth, image, result) in enumerate(samples):
        views = [image, np.abs(laplacian(image)).mean(axis=2),
                 log_magnitude_spectrum(image[None])[0]]
        for i, model in enumerate(["CNN-RGB", "CNN-Laplacian", "FFT + SVM"]):
            ax = axes[i, j]
            ax.imshow(views[i], cmap="gray")
            ax.set_xticks([])
            ax.set_yticks([])
            label, score = result["labels"][i], result["scores"][i]
            title = f"{label} ({score:+.2f})" if i == 2 else f"{label} ({score:.3f})"
            if i == 0:
                title = f"{name}\n\n{title}"
            ax.set_title(title, fontsize=9, color="black" if label == truth else "#c00000")
            if j == 0:
                ax.set_ylabel(model)
    fig.suptitle("Sample predictions (CNN: FAKE score, SVM: signed margin; red = incorrect)")
    fig.tight_layout()
    return fig


def main():
    samples = classify_samples()
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    with (OUTPUTS / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["filename", "true_label", "cnn_rgb", "cnn_rgb_fake_score",
                         "cnn_laplacian", "cnn_laplacian_fake_score", "svm", "svm_margin"])
        for name, truth, _, result in samples:
            row = [name, truth]
            for label, score in zip(result["labels"], result["scores"]):
                row += [label, f"{score:.4f}"]
            writer.writerow(row)
            print(row)
    plot(samples).savefig(OUTPUTS / "predictions.png", dpi=150)
    print(f"Saved results to {OUTPUTS}")


if __name__ == "__main__":
    main()
