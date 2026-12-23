# AI-Generated Image Detection Using CNN and Frequency-Domain Analysis

Sinan Kalender · Sümeyye Yurtsever 

Bu proje gerçek fotoğrafları ve yapay zekâ ile üretilmiş görüntüleri (REAL / FAKE) ayırt etmeyi amaçlıyor. Üç yaklaşımı karşılaştırıyoruz:

1. CNN, orijinal RGB görüntülerle
2. CNN, Laplacian filtresinden geçmiş görüntülerle
3. FFT radyal profil + Linear SVM (baseline)

Her model ayrıca JPEG sıkıştırma ve Gaussian blur uygulanmış test görüntülerinde, yeniden eğitilmeden değerlendirilir.

---

## Kurulum

Test edilen ortam: macOS 26.6, Apple M4 Pro, Python 3.11.15. SVM kısmı için GPU gerekmez.

```bash
cd cifake-project
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Ana kütüphane sürümleri: numpy 2.4.6, scikit-learn 1.9.1, opencv-python 5.1.0, torch 2.16.0, Pillow, matplotlib. Tam liste `requirements.txt` dosyasında.

## Veri seti

Veri seti CIFAKE (Bird & Lotfi, arXiv:2303.14126). 32×32 RGB, 120.000 görüntü.
Kaggle sayfası: https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images

1. kaggle.com/settings sayfasında "Create Legacy API Key"e bas. İnen `kaggle.json` dosyasını `~/.kaggle/` klasörüne taşı ve izinlerini `chmod 600` ile ayarla.
2. Veriyi indir:

```bash
kaggle datasets download -d birdy654/cifake-real-and-ai-generated-synthetic-images -p data/raw --unzip
```

## Çalıştırma

```bash
python src/prepare_data.py     # setleri ve bozulmuş testleri üretir -> data/processed/  (~1 dk)
python src/train_svm.py        # FFT+SVM eğitimi ve değerlendirmesi -> results/metrics.csv
python src/make_figures.py     # görseller -> results/figures/
```

`prepare_data.py` deterministik çalışır: dosyaları sıralayıp sabit `seed=42` kullanır. Herkes aynı komutu çalıştırınca birebir aynı setleri elde eder. Bu yüzden `.npz` dosyalarını paylaşmaya gerek yok.

## Veri bölümlemesi

| Set | Kaynak | REAL | FAKE |
|---|---|---|---|
| train | orijinal train klasörü | 10.000 | 10.000 |
| val | orijinal train klasörü (train ile çakışmaz) | 2.500 | 2.500 |
| test | orijinal test klasörü | 2.500 | 2.500 |

Bozulmuş test setleri aynı 5.000 test görüntüsünün kopyalarıdır, sıralamaları da aynıdır: `test_jpeg75`, `test_jpeg50`, `test_blur05` (σ=0.5), `test_blur15` (σ=1.5).

Etiketler: **REAL = 0, FAKE = 1**. FAKE pozitif sınıftır, yani precision ve recall FAKE için hesaplanır.

## Proje yapısı

```
src/
  preprocessing.py   load_split(), laplacian(), jpeg_compress(), gaussian_blur(), TEST_CONDITIONS
  prepare_data.py    dengeli alt kümeler + bozulmuş test setleri
  fft_features.py    gri -> FFT -> log genlik -> radyal profil (24 özellik)
  train_svm.py       StandardScaler + LinearSVC, C val setinde seçilir
  evaluate.py        ortak metrikler -> results/metrics.csv
  make_figures.py    rapor görselleri
data/processed/      *.npz (X: uint8 N×32×32×3 RGB, y: int64, names: dosya adı)
models/              fft_svm.joblib
results/             metrics.csv, figures/
```

## FFT + Linear SVM sonuçları

FFT özellikleri yalnızca train setinden çıkarıldı. Validation setinde seçilen C = 0.01 (val acc 0.794).

| Koşul | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Orijinal | 0.791 | 0.805 | 0.768 | 0.786 |
| JPEG q75 | 0.792 | 0.806 | 0.770 | 0.787 |
| JPEG q50 | 0.625 | 0.575 | 0.959 | 0.719 |
| Blur σ=0.5 | 0.521 | 0.908 | 0.048 | 0.091 |
| Blur σ=1.5 | 0.497 | 0.495 | 0.285 | 0.362 |

Eğitim süresi (özellik çıkarımı dahil) 0.44 s. Çıkarım süresi görüntü başına yaklaşık 0.013 ms.

İlk gözlemler:
- FAKE görüntülerin yüksek frekanslarda biraz daha fazla enerjisi var (`fft_mean_spectra.png`, `fft_radial_profile.png`). SVM bu farkı kullanıyor.
- JPEG q75 sonucu neredeyse hiç değiştirmiyor. Bunun olası nedeni CIFAKE dosyalarının zaten JPEG olması.
- JPEG q50, sıkıştırma artefaktlarıyla yüksek frekansları artırıyor. Model bu yüzden çoğu görüntüye FAKE diyor (recall 0.96, precision 0.57).
- Blur yüksek frekansları sildiği için model hemen her şeye REAL diyor ve şans seviyesine düşüyor. Tek başına frekans özelliklerinin kırılgan olduğunu gösteriyor.

---

## Sinan için: CNN kısmı

Hazır olanlar: veri setleri, bozulmuş testler, Laplacian fonksiyonu, ortak değerlendirme kodu ve SVM sonuçları. Senin yapacağın:

### 1. Veriyi üret
Yukarıdaki *Kurulum*, *Veri seti* ve `python src/prepare_data.py` adımlarını uygula. Colab'da da aynı komutlar çalışır.

### 2. Veriyi yükle ve ön işle
```python
import sys; sys.path.insert(0, "src")
from preprocessing import load_split, laplacian, TEST_CONDITIONS

X_tr, y_tr = load_split("train")      # uint8 (20000, 32, 32, 3), RGB
X_va, y_va = load_split("val")

# CNN-RGB:       X.astype("float32") / 255.0
# CNN-Laplacian: laplacian(X)  -> float32, aynı şekil, ~[-4, 4]
# PyTorch için kanalları öne al: np.transpose(X, (0, 3, 1, 2))
```
- Bozulmuş testleri yeniden üretme. `TEST_CONDITIONS` içindeki dosyaları kullan. Laplacian modeli için bunlara da `laplacian()` uygula; sıra önce bozulma, sonra Laplacian.
- Normalizasyon istatistikleri (ortalama, std) kullanacaksan yalnızca train setinden hesapla.
- İki CNN aynı mimari, aynı seed ve aynı eğitim ayarlarıyla eğitilmeli. Öneri formunda yazan: 3 konvolüsyon bloğu, pooling, dropout, BCE kaybı, Adam, val loss'a göre early stopping.

### 3. Sonuçları aynı tabloya yaz
```python
from evaluate import compute_metrics, save_metrics, print_table

rows = []
for cond, fname in TEST_CONDITIONS.items():
    X_te, y_te = load_split(fname)
    # ... tahmin et, süreyi ölç (t0 = time.perf_counter())
    y_pred = (probs >= 0.5).astype(int)          # 1 = FAKE
    rows.append(compute_metrics(y_te, y_pred, "CNN-RGB", cond,
                                train_time_s=train_time, infer_time_s=infer_time))
save_metrics(rows)   # results/metrics.csv'ye ekler, SVM satırlarını silmez
```
Model adları tam olarak **`CNN-RGB`** ve **`CNN-Laplacian`** olmalı. Grafik renkleri ve sıralaması bu adlara bağlı.

### 4. Görselleri güncelle
```bash
python src/make_figures.py
```
Üç modelin karşılaştırma grafiği (`robustness_accuracy.png`) ve her modelin confusion matrix'i otomatik oluşur.

### 5. Kaydet
Modelleri `models/cnn_rgb.pt` ve `models/cnn_laplacian.pt` olarak kaydet. Sınıflandırma scripti ve demo bu dosyaları kullanacak.
