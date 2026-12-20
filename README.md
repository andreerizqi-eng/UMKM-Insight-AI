# UMKM Insight AI

**UMKM Insight AI** adalah aplikasi dashboard *Business Intelligence* dan *Predictive Analytics* berbasis web yang dirancang untuk membantu pelaku Usaha Mikro, Kecil, dan Menengah (UMKM) di Indonesia mengambil keputusan bisnis berbasis data tanpa perlu keahlian pemrograman.

## Fitur Utama

* **Auto-Detect Data Loader & Validasi Kualitas Data:** Mendukung unggahan file CSV (pemisah `,` maupun `;`) dan Excel (`.xlsx`), lengkap dengan deteksi duplikasi, laporan *missing values*, dan pemetaan kolom interaktif (*interactive column mapping*).
* **Dashboard & Analitik Produk:** Visualisasi interaktif KPI utama (Total Pendapatan, Transaksi, Unit Terjual, AOV), tren pendapatan (harian/mingguan/bulanan), distribusi metode pembayaran, sebaran provinsi, serta klasifikasi performa produk (*Best*, *Moderate*, dan *Low Seller*).
* **Sales Forecasting (Machine Learning):** Peramalan pendapatan 7, 14, hingga 30 hari ke depan menggunakan *time-based split* (80/20) yang membandingkan **Moving Average**, **Random Forest Regressor**, dan **XGBoost Regressor** berdasarkan metrik MAE, RMSE, dan WAPE.
* **Anomaly Detection (Unsupervised AI):** Identifikasi otomatis transaksi bernilai ekstrem menggunakan **Isolation Forest** dengan *disclaimer* kontekstual (pesanan grosir/promo bukan selalu indikasi kecurangan).
* **Customer Segmentation (RFM + K-Means):** Pengelompokan pelanggan (*High Value*, *Loyal*, *Potential*, *At Risk / Low*) menggunakan **K-Means Clustering** dan evaluasi **Silhouette Score**.
* **Graceful Degradation:** Sistem otomatis menonaktifkan modul yang kolom kuncinya tidak tersedia (misalnya modul RFM jika `customer_id` tidak ada) tanpa menyebabkan aplikasi *crash*.
* **Deterministic Business Insights & Export Laporan:** Menghasilkan rekomendasi bisnis berbahasa Indonesia yang deterministik (bebas halusinasi angka) serta fitur unduh laporan ringkasan ke format **PDF** (`ReportLab`) dan data bersih ke **CSV**.

## Tech Stack

* **Bahasa & Framework:** Python 3.12, Streamlit
* **Pengolahan Data:** Pandas, NumPy, OpenPyXL
* **Machine Learning:** Scikit-Learn (`RandomForestRegressor`, `IsolationForest`, `KMeans`, `StandardScaler`), XGBoost
* **Visualisasi & Laporan:** Plotly, ReportLab

## Struktur Proyek

```text
umkm-insight-ai/
├── .streamlit/
│   └── config.toml
├── data/
│   └── all_months_clean.csv
├── modules/
│   ├── data_loader.py
│   ├── data_preprocessing.py
│   ├── sales_analysis.py
│   ├── forecasting_model.py
│   ├── anomaly_model.py
│   ├── rfm_model.py
│   ├── insight_generator.py
│   └── report_generator.py
├── app.py
└── requirements.txt
