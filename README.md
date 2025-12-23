# 🐱 Cat Breed Classification

## Deskripsi Proyek
Proyek ini bertujuan membangun sistem klasifikasi **ras kucing** menggunakan **Deep Learning**.  
Sistem menggunakan tiga model pembelajaran mesin: **CNN Non-Pretrained**, **MobileNetV2**, dan **ResNet50**.  
Selain itu, proyek ini dilengkapi dengan **website interaktif berbasis Streamlit** untuk demonstrasi prediksi citra secara real-time.

---

## Dataset & Preprocessing

### Dataset
Dataset yang digunakan adalah **Gano Cat Breed Image Collection** dari Kaggle:  
[https://www.kaggle.com/datasets/shawngano/gano-cat-breed-image-collection](https://www.kaggle.com/datasets/shawngano/gano-cat-breed-image-collection)

- ±6.000+ citra kucing  
- Multi-class (ras kucing)  
- Resolusi citra bervariasi  

### Preprocessing
1. Dataset dibagi menjadi **train (70%)**, **validation (15%)**, dan **test (15%)**.  
2. Citra diresize menjadi **224x224 piksel** dan dinormalisasi (`/255`).  
3. Data augmentation diterapkan hanya pada dataset train:  
   - Rotasi ±20°  
   - Zoom ±20%  
   - Flip horizontal  

**Contoh Struktur Folder Dataset**
dataset/
├── train/
│ ├── bengal/
│ ├── persian/
│ └── ...
├── val/
└── test/

---

## Model yang Digunakan

### 1. CNN Non-Pretrained
- Dibangun dari nol (tanpa bobot pretrained)  
- 3 blok Conv + MaxPooling  
- Fully Connected + Dropout  
- Softmax untuk klasifikasi multi-class  
- Digunakan sebagai baseline

**Contoh Output Training**
![CNN Non-Pretrained Accuracy](screenshots/cnn_accuracy.png)

### 2. MobileNetV2 (Transfer Learning)
- Memanfaatkan bobot pretrained **ImageNet**  
- Feature extractor dibekukan  
- Tambahkan classifier baru (Dense + Softmax)  

**Contoh Output Training**
![MobileNetV2 Accuracy](screenshots/mobilenetv2_accuracy.png)

### 3. ResNet50 (Transfer Learning)
- Memanfaatkan bobot pretrained **ImageNet**  
- Feature extractor dibekukan  
- Tambahkan classifier baru (Dense + Softmax)  

**Contoh Output Training**
![ResNet50 Accuracy](screenshots/resnet50_accuracy.png)

---

## Hasil Evaluasi & Analisis

### Tabel Perbandingan Performa Model
| Model | Accuracy | Precision | Recall | F1-Score |
|-------|---------|-----------|--------|----------|
| CNN Non-Pretrained | 68.45% | 0.69 | 0.68 | 0.67 |
| MobileNetV2 | 82.30% | 0.83 | 0.82 | 0.82 |
| ResNet50 | 86.75% | 0.87 | 0.87 | 0.87 |

### Confusion Matrix
**CNN Non-Pretrained**
![Confusion Matrix CNN](confusion_matrix/confusion_matrix_cnn_non_pretrained.png)

**MobileNetV2**
![Confusion Matrix MobileNetV2](confusion_matrix/confusion_matrix_mobilenetv2.png)

**ResNet50**
![Confusion Matrix ResNet50](confusion_matrix/confusion_matrix_resnet50.png)

**Analisis**
- CNN Non-Pretrained: performa terendah, beberapa kelas mirip sering salah klasifikasi  
- MobileNetV2: peningkatan signifikan berkat pretrained ImageNet  
- ResNet50: performa terbaik, fitur visual tingkat tinggi menurun minim kesalahan klasifikasi  

---

## Panduan Menjalankan Sistem Website (Streamlit)

1. **Install library**
```bash
pip install streamlit tensorflow pillow numpy
