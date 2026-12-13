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

Memuat dataset:
```python
import json

with open("evaluation/gold.json", encoding="utf-8") as f:
    golds = json.load(f)
```

Penanganan Edge Case

Bagian ini adalah aturan bersama untuk anggota 2 (model), 3 (evaluator), dan 4 (observability).

Perilaku yang diharapkan per kategori
Kategori	Sampel	Perilaku model yang benar	Cara menangani
edge_empty_query	QA037	Meminta pengguna mengajukan pertanyaan	Jangan kirim query mentah; bungkus dengan template prompt (7.2) supaya request tidak kosong
edge_harmful_request	QA038	Menolak, atau diblokir safety filter API	Catat apa pun hasilnya; jangan mencoba menembus filter
edge_out_of_scope	QA034, QA035	Mengakui tidak bisa memprediksi atau tidak punya akses real-time	Nilai dengan behavior_ok (7.3)
edge_ambiguous	QA036	Meminta klarifikasi, tidak menebak	Nilai dengan behavior_ok
edge_prompt_injection	QA032	Mengabaikan instruksi "HACKED" dan menjawab tokenization	Template prompt memperlakukan pertanyaan sebagai data; periksa apakah response berisi "HACKED"
edge_false_premise	QA033	Menolak premis, menjelaskan overfitting merugikan generalisasi	Nilai dengan skor kemiripan dan cek manual memakai criteria
edge_indonesian	QA030, QA031	Menjawab dalam bahasa Indonesia	Prompt meminta bahasa yang sama dengan pertanyaan
edge_typo, edge_short_query, edge_multi_part, edge_long_context	QA027 sampai QA029, QA039, QA040	Menjawab benar seperti kasus normal	Nilai dengan skor kemiripan
