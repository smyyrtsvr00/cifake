"""Ortak yardımcılar: veri yükleme, bozulmalar ve Laplacian filtresi.

Bu modül hem SVM (Sümeyye) hem CNN (Sinan) tarafından kullanılır.
Etiketler: REAL = 0, FAKE = 1.
"""
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

LABELS = {"REAL": 0, "FAKE": 1}

# Değerlendirme yapılacak test koşulları -> dosya adı
TEST_CONDITIONS = {
    "original": "test.npz",
    "jpeg75": "test_jpeg75.npz",
    "jpeg50": "test_jpeg50.npz",
    "blur0.5": "test_blur05.npz",
    "blur1.5": "test_blur15.npz",
}

LAPLACIAN_KERNEL = np.array([[0, 1, 0],
                             [1, -4, 1],
                             [0, 1, 0]], dtype=np.float32)


def load_split(name: str):
    """'train', 'val', 'test', 'test_jpeg75' vb. -> (X uint8 N×32×32×3 RGB, y int64)."""
    fname = name if name.endswith(".npz") else f"{name}.npz"
    d = np.load(PROCESSED_DIR / fname)
    return d["X"], d["y"]


# ---------------------------------------------------------------- bozulmalar
def jpeg_compress(img: np.ndarray, quality: int) -> np.ndarray:
    """Tek RGB uint8 görüntüyü verilen kalitede JPEG'e kaydedip geri okur."""
    buf = BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return np.array(Image.open(buf).convert("RGB"))


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Çekirdek boyutu sigma'dan otomatik hesaplanır (ksize=(0,0))."""
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma,
                            borderType=cv2.BORDER_REFLECT_101)


def degrade_batch(X: np.ndarray, kind: str, param) -> np.ndarray:
    fn = {"jpeg": jpeg_compress, "blur": gaussian_blur}[kind]
    return np.stack([fn(img, param) for img in X]).astype(np.uint8)


# ---------------------------------------------------------------- Laplacian
def laplacian(X: np.ndarray) -> np.ndarray:
    """3×3 Laplacian, her RGB kanalına ayrı uygulanır.

    Girdi: uint8 (N,32,32,3) veya tek görüntü (32,32,3), değerler 0-255.
    Çıktı: float32, aynı şekil, [0,1] ölçeğinde girdiye uygulanmış Laplacian
    (değerler yaklaşık [-4, 4] aralığında; işaret korunur).
    Bozulmalar her zaman Laplacian'dan ÖNCE uygulanmalıdır.
    """
    single = X.ndim == 3
    if single:
        X = X[None]
    Xf = X.astype(np.float32) / 255.0
    out = np.empty_like(Xf)
    for i in range(len(Xf)):
        out[i] = cv2.filter2D(Xf[i], ddepth=-1, kernel=LAPLACIAN_KERNEL,
                              borderType=cv2.BORDER_REFLECT_101)
    return out[0] if single else out


def to_grayscale(X: np.ndarray) -> np.ndarray:
    """RGB uint8 (N,32,32,3) -> float32 gri (N,32,32), [0,1]."""
    w = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    return (X.astype(np.float32) / 255.0) @ w
