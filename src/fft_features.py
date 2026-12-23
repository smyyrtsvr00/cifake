"""FFT genlik spektrumundan radyal profil özellikleri.

Adımlar: gri tonlama -> 2B FFT -> fftshift -> log(1+|F|) -> her yarıçap halkasının ortalaması.
32×32 görüntüde merkez (16,16); yarıçap 0..23 (köşeler dahil) -> 24 özellik.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocessing import to_grayscale  # noqa: E402


def log_magnitude_spectrum(X: np.ndarray) -> np.ndarray:
    """RGB uint8 (N,H,W,3) -> merkezlenmiş log genlik spektrumu (N,H,W)."""
    gray = to_grayscale(X)
    F = np.fft.fftshift(np.fft.fft2(gray, axes=(1, 2)), axes=(1, 2))
    return np.log1p(np.abs(F)).astype(np.float32)


def _radius_map(h: int, w: int) -> np.ndarray:
    yy, xx = np.indices((h, w))
    return np.round(np.hypot(yy - h // 2, xx - w // 2)).astype(np.int64)


def radial_profile(spec: np.ndarray) -> np.ndarray:
    """(N,H,W) spektrum -> (N,R) azimutal ortalama, R = max yarıçap + 1."""
    n, h, w = spec.shape
    r = _radius_map(h, w).ravel()
    counts = np.bincount(r)
    flat = spec.reshape(n, -1)
    sums = np.stack([np.bincount(r, weights=row, minlength=len(counts)) for row in flat])
    return (sums / counts).astype(np.float32)


def extract_fft_features(X: np.ndarray) -> np.ndarray:
    return radial_profile(log_magnitude_spectrum(X))
