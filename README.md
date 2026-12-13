# Group3_Project1_FoundationModel

Tugas Kelompok ke-2 (Week 4), mata kuliah Artificial Intelligence Development Frameworks.

# Tujuan Proyek
Proyek ini mengeksplorasi foundation model (LLM) untuk task tanya-jawab (QA) seputar konsep AI/ML, lalu membangun sistem evaluasi otomatis: gold dataset, evaluation engine, observability, dan analisis hasil eksperimen.

## Task
Model menerima sebuah pertanyaan (`query`) dan menghasilkan jawaban singkat. Jawaban dibandingkan dengan jawaban acuan (`answer`) pada gold dataset menggunakan kemiripan teks (`difflib.SequenceMatcher`). Jawaban dengan skor di bawah 0.5 dianggap gagal.

## Struktur Proyek
```
Group3_Project1_FoundationModel/
├── evaluation/
│   ├── gold.json                    # gold dataset (40 sampel)
│   ├── DATASET_DOCUMENTATION.md     # dokumentasi dataset dan catatan handoff
│   ├── evaluator.py                 # perhitungan skor
│   └── runner.py                    # menjalankan seluruh evaluasi
├── models/
│   └── model.py                     # implementasi model dan eksperimen
├── observability/
│   ├── logger.py                    # pencatatan eksperimen
│   └── logs/                        # hasil log
├── analysis/
│   └── analyze_results.py           # analisis otomatis dan deteksi failure
└── README.md
```

## Gold Dataset
- 40 pasangan pertanyaan dan jawaban: 26 kasus normal dan 14 edge case (input kosong, ambigu, typo, bahasa Indonesia, prompt injection, premis keliru, di luar cakupan, permintaan berbahaya, dan lainnya).
- Format: array JSON dengan field `id`, `query`, `answer`, `category`, `criteria`.
- Dokumentasi lengkap, kesepakatan format antar komponen, dan catatan untuk anggota berikutnya ada di [`evaluation/DATASET_DOCUMENTATION.md`](evaluation/DATASET_DOCUMENTATION.md).
  
## Observability & Automated Analysis
- Sistem pencatatan eksperimen terstruktur (`input`, `output`, `parameters`, `timestamp`, `status`, dan *failure detection*) ada di [`observability/logger.py`](observability/logger.py) dengan hasil log di `observability/logs/`.
- Skrip analisis otomatis dan fungsi deteksi kegagalan (`find_failures`) ada di [`analysis/analyze_results.py`](analysis/analyze_results.py).
- Panduan penggunaan CLI & Python API ada di [`observability/README.md`](observability/README.md), dan laporan temuan eksperimen lengkap tersedia di [`analysis/analysis_report.md`](analysis/analysis_report.md).

Memuat dataset:
```python
import json

with open("evaluation/gold.json", encoding="utf-8") as f:
    golds = json.load(f)
```
