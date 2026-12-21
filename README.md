# Eksperimen SML – Mohammad Bisri Musthafa

## Dataset
Telco Customer Churn (Kaggle):
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

Unduh file `WA_Fn-UseC_-Telco-Customer-Churn.csv`, lalu letakkan pada:
`Telco-Customer-Churn/WA_Fn-UseC_-Telco-Customer-Churn.csv`

## Menjalankan notebook
Buka `preprocessing/Eksperimen_Mohammad-Bisri-Musthafa.ipynb` di Google Colab atau Jupyter.
Jika file CSV belum tersedia pada lokasi default, notebook akan meminta unggahan file.

## Menjalankan preprocessing otomatis secara lokal
```bash
pip install -r requirements.txt
python preprocessing/automate_Mohammad-Bisri-Musthafa.py
```

Atau tentukan lokasi input dan output:
```bash
python preprocessing/automate_Mohammad-Bisri-Musthafa.py --input path/to/data.csv --output preprocessing/Telco-Customer-Churn_preprocessing
```

## GitHub Actions
Workflow `.github/workflows/preprocessing.yml` berjalan ketika ada push pada file terkait di branch `main` atau saat dijalankan manual melalui `workflow_dispatch`.
Hasil preprocessing diunggah sebagai Actions artifact dengan nama `telco-customer-churn-preprocessed`.

## Catatan penting
- Dataset CSV mentah belum disertakan dalam paket ini. Unduh dari Kaggle dan tambahkan ke folder `Telco-Customer-Churn` sebelum menjalankan notebook atau workflow.
- Notebook dan script menggunakan pembagian data stratified 80:20 dengan random state 42.
- Imputer, scaler, dan encoder di-fit hanya pada data training.
- Jangan menuliskan angka hasil EDA atau hasil preprocessing sebelum notebook benar-benar dijalankan.
