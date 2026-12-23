"""FFT radyal profil + Linear SVM baseline.

- StandardScaler yalnızca train verisine fit edilir (Pipeline içinde).
- C, validation setine göre seçilir; final model yalnızca train ile eğitilir.
- Orijinal + 4 bozulmuş test setinde (yeniden eğitim yok) değerlendirilir.

Kullanım: python src/train_svm.py
"""
import sys
import time
from pathlib import Path

import joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import compute_metrics, print_table, save_metrics  # noqa: E402
from fft_features import extract_fft_features  # noqa: E402
from preprocessing import PROJECT_ROOT, TEST_CONDITIONS, load_split  # noqa: E402

MODEL_NAME = "FFT+LinearSVM"
C_GRID = [0.001, 0.01, 0.1, 1, 10, 100]


def make_model(C):
    return make_pipeline(StandardScaler(), LinearSVC(C=C, max_iter=20000, random_state=42))


def main():
    X_tr, y_tr = load_split("train")
    X_va, y_va = load_split("val")
    t0 = time.perf_counter()
    F_tr = extract_fft_features(X_tr)
    feat_time = time.perf_counter() - t0
    F_va = extract_fft_features(X_va)
    print(f"Özellik boyutu: {F_tr.shape[1]}  (train özellik çıkarımı {feat_time:.2f}s)")

    print("C seçimi (validation accuracy):")
    best_C, best_acc = None, -1
    for C in C_GRID:
        acc = make_model(C).fit(F_tr, y_tr).score(F_va, y_va)
        print(f"  C={C:<6} val_acc={acc:.4f}")
        if acc > best_acc:
            best_C, best_acc = C, acc
    print(f"Seçilen C={best_C} (val_acc={best_acc:.4f})")

    model = make_model(best_C)
    t0 = time.perf_counter()
    model.fit(F_tr, y_tr)
    train_time = time.perf_counter() - t0 + feat_time

    rows = []
    for cond, fname in TEST_CONDITIONS.items():
        X_te, y_te = load_split(fname)
        t0 = time.perf_counter()
        y_pred = model.predict(extract_fft_features(X_te))   # özellik çıkarımı dahil
        infer_time = time.perf_counter() - t0
        rows.append(compute_metrics(y_te, y_pred, MODEL_NAME, cond, train_time, infer_time))

    print_table(rows)
    save_metrics(rows)
    (PROJECT_ROOT / "models").mkdir(exist_ok=True)
    joblib.dump({"model": model, "C": best_C}, PROJECT_ROOT / "models" / "fft_svm.joblib")
    print("Kaydedildi: results/metrics.csv, models/fft_svm.joblib")


if __name__ == "__main__":
    main()
