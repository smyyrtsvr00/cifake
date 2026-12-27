"""CIFAKE: train the same CNN on RGB or Laplacian images.

Run from the project folder:
    python src/train_cnn.py rgb --check
    python src/train_cnn.py rgb
    python src/train_cnn.py laplacian
"""
import argparse
import csv
import math
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from cnn_model import CNNModel
from preprocessing import PROJECT_ROOT, laplacian, load_split

SEED = 42
BATCH_SIZE = 64
LEARNING_RATE = 0.001
MAX_EPOCHS = 20
PATIENCE = 4


def prepare_images(images, mode):
    # Both inputs start as RGB uint8. laplacian() already divides by 255.
    if mode == "laplacian":
        images = laplacian(images)
    else:
        images = images.astype(np.float32) / 255.0

    # (N, height, width, channels) -> (N, channels, height, width)
    return torch.from_numpy(images).permute(0, 3, 1, 2).contiguous()


def make_loader(split, mode, check):
    images, labels = load_split(split)
    if check:
        images, labels = images[:BATCH_SIZE], labels[:BATCH_SIZE]
    inputs = prepare_images(images, mode)
    targets = torch.from_numpy(labels).float()
    dataset = TensorDataset(inputs, targets)
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=(split == "train"))


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    # Passing an optimizer enables learning. Validation only measures performance.
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = 0

    with torch.set_grad_enabled(training):
        for step, (images, labels) in enumerate(loader, start=1):
            images = images.to(device)
            labels = labels.to(device)
            if training:
                optimizer.zero_grad()

            logits = model(images)
            loss = loss_fn(logits, labels)

            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * len(labels)
            # A logit >= 0 means sigmoid(logit) >= 0.5, i.e. FAKE.
            correct += ((logits >= 0) == labels).sum().item()

            if training and (step == 1 or step % 100 == 0):
                print(f"  Training batch {step}/{len(loader)}", flush=True)

    n = len(loader.dataset)
    return total_loss / n, correct / n


def train(mode, check):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = "CNN-RGB" if mode == "rgb" else "CNN-Laplacian"
    print(f"{name} | Device: {device} | Check only: {check}", flush=True)

    start = time.perf_counter()
    train_loader = make_loader("train", mode, check)
    val_loader = make_loader("val", mode, check)
    print(f"Train: {len(train_loader.dataset)} | Validation: {len(val_loader.dataset)}")

    model = CNNModel().to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    model_path = PROJECT_ROOT / "models" / f"cnn_{mode}.pt"
    log_path = PROJECT_ROOT / "results" / f"history_{mode}.csv"
    if not check:
        model_path.parent.mkdir(exist_ok=True)
        log_path.parent.mkdir(exist_ok=True)

    best_loss = float("inf")
    best_epoch = 0
    epochs = 1 if check else MAX_EPOCHS
    for epoch in range(1, epochs + 1):
        print(f"Epoch {epoch}/{epochs}", flush=True)
        train_loss, train_acc = run_epoch(model, train_loader, loss_fn, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, loss_fn, device)
        if not (math.isfinite(train_loss) and math.isfinite(val_loss)):
            raise ValueError("Loss is not finite. Check the input values and learning rate.")
        elapsed = time.perf_counter() - start
        print(f"  Train loss: {train_loss:.4f} | Train accuracy: {train_acc:.2%}")
        print(f"  Val loss: {val_loss:.4f} | Val accuracy: {val_acc:.2%} | {elapsed:.1f}s",
              flush=True)

        if check:
            print("Check passed. No files saved.")
            return

        # Save weights from the epoch with the lowest validation loss.
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            torch.save(model.state_dict(), model_path)
            print(f"  Saved best model: {model_path.name}")

        with log_path.open("w" if epoch == 1 else "a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            if epoch == 1:
                writer.writerow(["epoch", "train_loss", "train_acc", "val_loss",
                                 "val_acc", "best_epoch", "elapsed_s"])
            writer.writerow([epoch, train_loss, train_acc, val_loss, val_acc, best_epoch, elapsed])

        if epoch - best_epoch >= PATIENCE:
            print("Early stopping: validation loss did not improve for 4 epochs.")
            break

    print(f"Best epoch: {best_epoch} | Best validation loss: {best_loss:.4f}")
    print(f"Model: {model_path}")
    print(f"History: {log_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["rgb", "laplacian"])
    parser.add_argument("--check", action="store_true",
                        help="Try one training and validation batch without saving files.")
    args = parser.parse_args()
    train(args.mode, args.check)
