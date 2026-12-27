"""Evaluate the two saved CIFAKE models. Run: python src/evaluate_cnn.py"""
import csv
import time

import numpy as np
import torch

from cnn_model import CNNModel
from evaluate import RESULTS_CSV, compute_metrics, print_table, save_metrics
from preprocessing import PROJECT_ROOT, PROCESSED_DIR, TEST_CONDITIONS
from train_cnn import BATCH_SIZE, prepare_images

MODELS = {"rgb": "CNN-RGB", "laplacian": "CNN-Laplacian"}


def load_model(mode):
    path = PROJECT_ROOT / "models" / f"cnn_{mode}.pt"
    model = CNNModel()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()  # Disable dropout for testing.
    return model


def training_seconds(mode):
    path = PROJECT_ROOT / "results" / f"history_{mode}.csv"
    with path.open(newline="", encoding="utf-8") as file:
        history = list(csv.DictReader(file))
    # elapsed_s is cumulative. Include the epochs spent on early stopping.
    return float(history[-1]["elapsed_s"])


@torch.inference_mode()
def predict(model, images, mode):
    # Use exactly the same input transformation as in training.
    inputs = prepare_images(images, mode)
    scores = []
    for batch in inputs.split(BATCH_SIZE):
        scores.append(torch.sigmoid(model(batch)))
    return torch.cat(scores).numpy().reshape(-1)


def main():
    models = {mode: load_model(mode) for mode in MODELS}
    durations = {mode: training_seconds(mode) for mode in MODELS}
    rows = []
    reference_names = reference_labels = None
    original_scores = {}

    print("Device: CPU | REAL = 0 | FAKE = 1", flush=True)
    for condition, filename in TEST_CONDITIONS.items():
        with np.load(PROCESSED_DIR / filename, allow_pickle=False) as data:
            images, labels, names = data["X"], data["y"], data["names"]

        # Every condition must use the same images and labels in the same order.
        if images.shape != (len(labels), 32, 32, 3) or names.shape != labels.shape:
            raise ValueError(f"Unexpected dataset shape in {filename}")
        if reference_names is None:
            reference_names, reference_labels = names, labels
            if len(labels) == 0 or not np.isin(labels, [0, 1]).all():
                raise ValueError("Expected binary test labels.")
            # Warm up each model outside of the timed measurements.
            for mode, model in models.items():
                predict(model, images[:BATCH_SIZE], mode)
        if not (np.array_equal(names, reference_names) and
                np.array_equal(labels, reference_labels)):
            raise ValueError(f"Test names or labels do not match in {filename}")

        for mode, name in MODELS.items():
            print(f"Testing {name} / {condition} ({len(labels)} images)", flush=True)
            # Time preprocessing + prediction, excluding file I/O and metrics.
            start = time.perf_counter()
            scores = predict(models[mode], images, mode)
            predictions = (scores >= 0.5).astype(np.int64)
            seconds = time.perf_counter() - start
            if scores.shape != labels.shape or not np.isfinite(scores).all():
                raise ValueError(f"Invalid output for {name} / {condition}")
            rows.append(compute_metrics(labels, predictions, name, condition,
                                        train_time_s=durations[mode], infer_time_s=seconds))
            if condition == "original":
                original_scores[mode] = scores

    # Save scores separately to inspect correct and incorrect examples later.
    output = RESULTS_CSV.parent / "cnn_predictions.csv"
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["filename", "label", "rgb_fake_score", "laplacian_fake_score"])
        writer.writerows(zip(reference_names, reference_labels,
                             original_scores["rgb"], original_scores["laplacian"]))

    # The shared helper replaces matching CNN rows while preserving SVM rows.
    save_metrics(rows)
    print_table(rows)
    print(f"Saved {len(rows)} CNN results to {RESULTS_CSV}")
    print(f"Original test scores: {output}")


if __name__ == "__main__":
    main()
