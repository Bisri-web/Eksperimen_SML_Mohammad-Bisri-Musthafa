# Eksperimen SML – Mohammad Bisri Musthafa

Proyek end-to-end **Telco Customer Churn**: eksperimen dataset, preprocessing,
training model, REST API prediksi, monitoring & logging, serta CI otomatis.

## Dataset
Telco Customer Churn (Kaggle):
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

File `WA_Fn-UseC_-Telco-Customer-Churn.csv` tersedia di:
`Telco-Customer-Churn/WA_Fn-UseC_-Telco-Customer-Churn.csv`

## Struktur repositori
```
.github/workflows/
  preprocessing.yml              # CI preprocessing (validasi + artifact)
  ci.yml                         # CI training model + test suite
preprocessing/
  Eksperimen_Mohammad-Bisri-Musthafa.ipynb
  automate_Mohammad-Bisri-Musthafa.py
  Telco-Customer-Churn_preprocessing/
training/
  pipeline.py                    # logika training & evaluasi model
  train_Mohammad-Bisri-Musthafa.py
serving/
  app.py                         # REST API prediksi (FastAPI)
  monitoring.py                  # JSON logging + drift monitor
artifacts/                       # model, preprocessor, metrik, statistik referensi
tests/                           # unit test preprocessing, training, serving
requirements.txt
```

## 1. Eksperimen & Preprocessing

Buka `preprocessing/Eksperimen_Mohammad-Bisri-Musthafa.ipynb` di Google Colab atau Jupyter.
Jika file CSV belum tersedia pada lokasi default, notebook akan meminta unggahan file.

Menjalankan preprocessing otomatis secara lokal:
```bash
pip install -r requirements.txt
python preprocessing/automate_Mohammad-Bisri-Musthafa.py
```

Atau tentukan lokasi input dan output:
```bash
python preprocessing/automate_Mohammad-Bisri-Musthafa.py \
  --input path/to/data.csv \
  --output preprocessing/Telco-Customer-Churn_preprocessing
```

Pembagian data stratified 80:20 (`random_state=42`). Imputer, scaler, dan encoder
di-fit hanya pada data training untuk menghindari data leakage.

## 2. Training Model Machine Learning

```bash
python training/train_Mohammad-Bisri-Musthafa.py \
  --input preprocessing/Telco-Customer-Churn_preprocessing \
  --artifacts artifacts
```

Pipeline membandingkan 3 kandidat model (Logistic Regression, Random Forest,
Gradient Boosting), mengevaluasi accuracy/precision/recall/F1/ROC-AUC pada data test,
lalu memilih model terbaik berdasarkan **ROC-AUC**. Setiap percobaan dicatat ke
**MLflow** (`sqlite:///mlflow.db`, dapat diubah lewat `--tracking-uri` atau env
`MLFLOW_TRACKING_URI`; gunakan `--skip-mlflow` untuk melewatinya).

Output di folder `artifacts/`:
- `model.joblib` – model terbaik
- `preprocessor.joblib` – preprocessor hasil fit data training
- `metrics.json` – metrik semua model + model terbaik + MLflow run id
- `reference_stats.json` – statistik referensi fitur untuk monitoring drift

Melihat dashboard eksperimen MLflow:
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## 3. Sistem Monitoring dan Logging

Menjalankan REST API prediksi:
```bash
uvicorn serving.app:app --host 0.0.0.0 --port 8000
```

Endpoint:
- `GET /health` – status layanan dan model
- `POST /predict` – prediksi churn dari fitur mentah pelanggan
- `GET /metrics` – metrik Prometheus

Contoh prediksi:
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "No",
    "MultipleLines": "No phone service",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85,
    "TotalCharges": 29.85
  }'
```

**Logging:** setiap request, prediksi, error, dan peringatan drift dicatat dalam format
JSON terstruktur ke `stdout` dan file rotasi `logs/app.log` (termasuk `request_id`,
`churn_label`, `churn_probability`, `latency_ms`, `drift_score`).

**Monitoring (Prometheus):**
- `telco_churn_predictions_total{predicted_class="Yes|No"}`
- `telco_churn_prediction_errors_total`
- `telco_churn_prediction_latency_seconds` (histogram)
- `telco_churn_feature_drift_score`
- `telco_churn_feature_drift_detected`

**Drift monitoring:** input baru dibandingkan dengan statistik fitur training
(`reference_stats.json`). Fitur dengan |z-score| > 4 dianggap menyimpang; bila rata-rata
proporsi fitur menyimpang pada jendela 50 prediksi terakhir >= 0.2, drift ditandai
terdeteksi dan dicatat sebagai log level `WARNING`.

## 4. Testing

```bash
python -m pytest -v
```
Mencakup test preprocessing, training pipeline, endpoint API, metrik Prometheus,
structured logging, dan drift monitor.

## 5. GitHub Actions (CI)

- `.github/workflows/preprocessing.yml` – berjalan saat push ke `main` (path terkait)
  atau manual (`workflow_dispatch`): instal dependensi, jalankan preprocessing,
  validasi output, unggah artifact `telco-customer-churn-preprocessed`.
- `.github/workflows/ci.yml` – berjalan saat push/PR ke `main` atau manual:
  install dependensi, preprocessing, training model + pencatatan MLflow, validasi
  artefak, menjalankan `pytest`, lalu mengunggah artifact `telco-churn-model-artifacts`
  (`artifacts/` dan database MLflow).
