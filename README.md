# 🛠️ SORUS Teknoloji — Yapay Zeka Tabanlı Arıza Tahmin Sistemi

Uzaktan yönetilen IoT cihazları (OXİ Akıllı Elektronik Dezenfektan, Endüstriyel IoT Kontrol Kartı, Uzaktan Yönetim Modülü, Akıllı Sensör Ünitesi) için sensör verilerinden yola çıkarak **arıza riskini önceden tahmin eden**, sonuçları interaktif bir Streamlit dashboard'unda gösteren uçtan uca bir makine öğrenmesi projesi.

> SORUS Teknoloji bünyesinde staj kapsamında geliştirilmiştir.

## ✨ Özellikler

- Sentetik IoT sensör veri seti üretimi (sıcaklık, nem, güç tüketimi, titreşim, hata sayısı, cihaz yaşı vb.)
- Keşifsel veri analizi (EDA) ve öznitelik mühendisliği (yaş grubu, sıcaklık kategorisi, güç sapma oranı, bileşik bakım risk skoru vb.)
- Random Forest, XGBoost ve CatBoost modelleri; Recall/F1 odaklı değerlendirme (final model: **CatBoost**)
- 4 sayfalı profesyonel Streamlit dashboard:
  - 📊 **Genel Bakış** — filo geneli KPI'lar, risk dağılımı, öncelikli aksiyon listesi
  - 📟 **Tekil Cihaz Analizi** — manuel sensör girişiyle anlık risk gauge'ı ve alarm
  - 🗂️ **Filo Yönetimi** — filtrelenebilir cihaz listesi, cihaz bazında gauge
  - 🧠 **Model Performansı** — öznitelik önem düzeyleri, kullanılan tüm öznitelikler
- **%80 risk eşiğinde** görsel alarm sistemi

## 📂 Proje Yapısı

```
sorus-ariza-tahmin-sistemi/
├── notebook/
│   └── SORUS_Ariza_Tahmin_Sistemi_Colab.ipynb   # Uçtan uca pipeline (veri → model → dashboard dosyaları)
├── app/
│   ├── streamlit_app.py                         # Dashboard
│   └── sorus_pm_lib.py                          # Ortak öznitelik mühendisliği / tahmin fonksiyonları
├── requirements.txt
└── .gitignore
```

`data/` klasörü (model + veri dosyaları) repo'ya dahil değildir; notebook çalıştırıldığında otomatik üretilir (bkz. `.gitignore`).

## 🚀 Kurulum ve Çalıştırma

### 1. Depoyu klonla
```bash
git clone https://github.com/<kullanici-adin>/sorus-ariza-tahmin-sistemi.git
cd sorus-ariza-tahmin-sistemi
```

### 2. Sanal ortam oluştur ve bağımlılıkları kur
```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Modeli ve veriyi üret
`notebook/SORUS_Ariza_Tahmin_Sistemi_Colab.ipynb` dosyasını Jupyter/Colab'da baştan sona çalıştır. Bu adım `app/` altında kullanılan `data/` klasörünü (özellik veri seti + eğitilmiş modeller) üretir.

### 4. Dashboard'u başlat
```bash
cd app
streamlit run streamlit_app.py
```
Tarayıcıda `http://localhost:8501` otomatik açılır.

## 🧠 Kullanılan Model

| Model | Durum |
|---|---|
| Logistic Regression | Denendi |
| Random Forest | Denendi |
| XGBoost | Denendi |
| **CatBoost** | ✅ Final model (Recall/AUC dengesi en iyi) |

## 📊 Alarm Mantığı

- **%80 ve üzeri** → 🔴 ALARM (saha teknisyeni yönlendirilmeli)
- **%40 – %80** → 🟡 İZLE (yakın takip)
- **%40 altı** → 🟢 NORMAL

## ⚠️ Not

Bu proje bir demo/staj sistemidir; sentetik veriyle eğitilmiştir ve gerçek üretim/bakım kararları için doğrudan kullanılmamalıdır.

## 📄 Lisans

Bu proje eğitim/staj amaçlı geliştirilmiştir.
