# AI-Generated Image Detection Using CNN and Frequency-Domain Analysis

Sinan Kalender · Sümeyye Yurtsever 

Bu proje gerçek fotoğrafları ve yapay zekâ ile üretilmiş görüntüleri (REAL / FAKE) ayırt etmeyi amaçlıyor. Üç yaklaşımı karşılaştırıyoruz:

1. CNN, orijinal RGB görüntülerle
2. CNN, Laplacian filtresinden geçmiş görüntülerle
3. FFT radyal profil + Linear SVM (baseline)

Her model ayrıca JPEG sıkıştırma ve Gaussian blur uygulanmış test görüntülerinde, yeniden eğitilmeden değerlendirilir.

---

## Kurulum

Test edilen ortamlar:
- FFT + SVM ve demo: macOS 26.6, Apple M4 Pro, Python 3.11.15
- CNN eğitimi ve değerlendirmesi: Windows, Intel Core i5 (CPU)

GPU gerekmez. `train_cnn.py`, CUDA destekli bir GPU bulursa onu kullanır.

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

Eğitilmiş modeller `models/` klasöründe hazır gelir. Yalnızca demoyu denemek için eğitim adımlarına gerek yok.

### Demo

```bash
python src/app.py                        # web arayüzünü tarayıcıda açar (durdurmak için Ctrl+C)
python src/app.py "path/to/image.jpg"    # tek görüntüyü terminalde sınıflandırır
```

Arayüz üç modelin tahminini yan yana gösterir; JPEG ve blur koşulları da seçilebilir. JPG, PNG ve WebP kabul eder (en fazla 12 MB). Yüklenen görüntüler 32×32 piksele küçültülür. Hazır test örneklerinin görünmesi için önce `prepare_data.py` çalıştırılmalıdır; kendi görselini yüklemek için veri seti gerekmez.

### Örnek girdi ve çıktılar

```bash
python src/classify_samples.py     # samples/inputs -> samples/outputs (veri seti gerekmez)
```

`samples/inputs/` içinde test setinden 8 görüntü var; gerçek etiket dosya adında yazar. Her sınıftan, test sırasına göre CNN-RGB'nin doğru bildiği ilk 3 ve yanlış bildiği ilk 1 görüntü seçildi. Bu yüzden bu 8 görüntüdeki başarı oranı test accuracy'sini temsil etmez. Üç modelin tahminleri `samples/outputs/predictions.csv` ve `predictions.png` dosyalarındadır.

Aynı örnekleri ve kayıtlı test sonuçlarını gösteren notebook: `notebooks/demo.ipynb`. Çıktıları içinde kayıtlıdır. Yeniden çalıştırmak için `pip install notebook` ve ardından `jupyter notebook notebooks/demo.ipynb`.

### Deneyleri baştan üretme

```bash
python src/prepare_data.py          # setleri ve bozulmuş testleri üretir -> data/processed/  (~1 dk)
python src/train_svm.py             # FFT+SVM eğitimi ve değerlendirmesi -> results/metrics.csv
python src/train_cnn.py rgb         # CNN-RGB eğitimi -> models/cnn_rgb.pt
python src/train_cnn.py laplacian   # CNN-Laplacian eğitimi -> models/cnn_laplacian.pt
python src/evaluate_cnn.py          # iki CNN'i 5 koşulda test eder -> results/metrics.csv
python src/make_figures.py          # örnek, spektrum, confusion matrix ve dayanıklılık görselleri
python src/report_figures.py        # eğitim eğrileri ve sonuç tablosu görselleri
```

Eğitim komutları `models/` içindeki kayıtlı modellerin üzerine yazar. Kaydetmeden kısa bir deneme için: `python src/train_cnn.py rgb --check`.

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
  cnn_model.py       3 konvolüsyon bloklu CNN mimarisi
  train_cnn.py       CNN eğitimi (rgb / laplacian), early stopping
  evaluate_cnn.py    iki CNN'in 5 test koşulunda değerlendirilmesi
  evaluate.py        ortak metrikler -> results/metrics.csv
  make_figures.py    örnek, spektrum, confusion matrix ve dayanıklılık görselleri
  report_figures.py  eğitim eğrileri ve sonuç tablosu görselleri
  app.py             web arayüzü ve komut satırı sınıflandırıcısı
  classify_samples.py  samples/inputs görüntülerini üç modelle sınıflandırır
notebooks/           demo.ipynb
samples/             inputs/ (örnek görüntüler), outputs/ (tahminler)
data/processed/      *.npz (X: uint8 N×32×32×3 RGB, y: int64, names: dosya adı)
models/              fft_svm.joblib, cnn_rgb.pt, cnn_laplacian.pt
results/             metrics.csv, history_*.csv, cnn_predictions.csv, figures/
```

## Model karşılaştırması

Aynı 5.000 test görüntüsünde accuracy (yeniden eğitim yok):

| Koşul | CNN-RGB | CNN-Laplacian | FFT + SVM |
|---|---|---|---|
| Orijinal | **0.930** | 0.918 | 0.791 |
| JPEG q75 | **0.930** | 0.918 | 0.792 |
| JPEG q50 | **0.885** | 0.827 | 0.625 |
| Blur σ=0.5 | **0.820** | 0.707 | 0.521 |
| Blur σ=1.5 | **0.649** | 0.552 | 0.497 |

![Modellerin test koşullarına göre sonuçları](results/figures/cifake_test.png)

## CNN sonuçları

İki CNN aynı mimariyi ve ayarları kullanır: 3 konvolüsyon bloğu (32, 64, 128 filtre), max pooling, 128 birimlik katman, %50 dropout. Eğitim: BCE kaybı, Adam (lr 0.001), batch 64, en fazla 20 epoch, val loss 4 epoch iyileşmezse early stopping.

**CNN-RGB** (kaydedilen epoch 12, val acc 0.935)

| Koşul | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Orijinal | 0.930 | 0.929 | 0.932 | 0.931 |
| JPEG q75 | 0.930 | 0.930 | 0.931 | 0.930 |
| JPEG q50 | 0.885 | 0.833 | 0.963 | 0.894 |
| Blur σ=0.5 | 0.820 | 0.978 | 0.654 | 0.784 |
| Blur σ=1.5 | 0.649 | 0.843 | 0.367 | 0.512 |

**CNN-Laplacian** (kaydedilen epoch 7, val acc 0.919)

| Koşul | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Orijinal | 0.918 | 0.914 | 0.922 | 0.918 |
| JPEG q75 | 0.918 | 0.914 | 0.922 | 0.918 |
| JPEG q50 | 0.827 | 0.753 | 0.972 | 0.849 |
| Blur σ=0.5 | 0.707 | 0.981 | 0.422 | 0.590 |
| Blur σ=1.5 | 0.552 | 0.530 | 0.930 | 0.675 |

Eğitim süresi CNN-RGB için 309.59 s, CNN-Laplacian için 210.42 s (validation ve early stopping epoch'ları dahil). Orijinal test setinde çıkarım süresi görüntü başına sırasıyla 0.337 ms ve 0.325 ms. SVM farklı bir bilgisayarda ölçüldüğü için süreler doğrudan karşılaştırılamaz.

Gözlemler:
- CNN-RGB beş koşulun hepsinde en yüksek accuracy'ye sahip. Laplacian filtresi accuracy'yi artırmadı.
- JPEG q50'de iki CNN de daha çok görüntüye FAKE diyor: recall artıyor, precision düşüyor.
- Blur σ=1.5'te hatalar farklılaşıyor. CNN-RGB, FAKE görüntülerin çoğunu kaçırıyor (recall 0.367). CNN-Laplacian ise 2.500 gerçek görüntünün 2.064'üne FAKE diyor. F1 değerinin daha yüksek olması bu yüzden yanıltıcı.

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
