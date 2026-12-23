"""CIFAKE'ten dengeli train/val/test alt kümelerini ve bozulmuş test setlerini üretir.

Kullanım:
    python src/prepare_data.py            # varsayılan: 20k / 5k / 5k
    python src/prepare_data.py --train 40000 --val 10000 --test 10000

Girdi:  data/raw/train/{REAL,FAKE}, data/raw/test/{REAL,FAKE}
Çıktı:  data/processed/{train,val,test,test_jpeg75,test_jpeg50,test_blur05,test_blur15}.npz
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocessing import LABELS, PROCESSED_DIR, PROJECT_ROOT, degrade_batch  # noqa: E402

RAW_DIR = PROJECT_ROOT / "data" / "raw"
EXTS = {".jpg", ".jpeg", ".png"}


def list_files(split_dir: Path, cls: str):
    files = sorted(p for p in (split_dir / cls).iterdir() if p.suffix.lower() in EXTS)
    if not files:
        raise FileNotFoundError(f"Görüntü bulunamadı: {split_dir / cls}")
    return files


def load_images(paths):
    return np.stack([np.array(Image.open(p).convert("RGB")) for p in paths]).astype(np.uint8)


def build(paths_by_cls, rng):
    paths, labels = [], []
    for cls, ps in paths_by_cls.items():
        paths += ps
        labels += [LABELS[cls]] * len(ps)
    order = rng.permutation(len(paths))
    paths = [paths[i] for i in order]
    y = np.array(labels, dtype=np.int64)[order]
    X = load_images(paths)
    names = np.array([f"{p.parent.name}/{p.name}" for p in paths])
    return X, y, names


def save(name, X, y, names):
    np.savez_compressed(PROCESSED_DIR / f"{name}.npz", X=X, y=y, names=names)
    print(f"  {name:12s} X={X.shape} REAL={int((y == 0).sum())} FAKE={int((y == 1).sum())}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=20000)
    ap.add_argument("--val", type=int, default=5000)
    ap.add_argument("--test", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    n_tr, n_va, n_te = args.train // 2, args.val // 2, args.test // 2

    train_sel, val_sel, test_sel = {}, {}, {}
    for cls in LABELS:
        tr_files = list_files(RAW_DIR / "train", cls)
        te_files = list_files(RAW_DIR / "test", cls)
        assert n_tr + n_va <= len(tr_files), f"{cls}: train klasöründe yeterli görüntü yok"
        assert n_te <= len(te_files), f"{cls}: test klasöründe yeterli görüntü yok"
        idx = rng.permutation(len(tr_files))
        train_sel[cls] = [tr_files[i] for i in idx[:n_tr]]
        val_sel[cls] = [tr_files[i] for i in idx[n_tr:n_tr + n_va]]   # train ile çakışmaz
        idx = rng.permutation(len(te_files))
        test_sel[cls] = [te_files[i] for i in idx[:n_te]]

    print("Alt kümeler oluşturuluyor...")
    for name, sel in [("train", train_sel), ("val", val_sel), ("test", test_sel)]:
        X, y, names = build(sel, rng)
        save(name, X, y, names)
        if name == "test":
            X_test, y_test, names_test = X, y, names

    print("Bozulmuş test setleri oluşturuluyor...")
    for name, kind, param in [("test_jpeg75", "jpeg", 75), ("test_jpeg50", "jpeg", 50),
                              ("test_blur05", "blur", 0.5), ("test_blur15", "blur", 1.5)]:
        save(name, degrade_batch(X_test, kind, param), y_test, names_test)

    meta = {"seed": args.seed, "train": args.train, "val": args.val, "test": args.test,
            "labels": LABELS, "source": "CIFAKE (Bird & Lotfi, arXiv:2303.14126)",
            "val_from": "original train folder (disjoint from train)",
            "test_from": "original test folder"}
    (PROCESSED_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    print("Bitti ->", PROCESSED_DIR)


if __name__ == "__main__":
    main()
