# Observability & Automated Analysis (Tugas 4)

Modul ini menyediakan sistem pencatatan eksperimen terstruktur (`observability/`), mekanisme *failure detection* multi-dimensi, serta skrip analisis otomatis (`analysis/`) yang terintegrasi penuh dengan `evaluation/gold.json`, `models/model.py`, dan `evaluation/runner.py`.

## Struktur Output

```text
observability/
├── README.md
├── logger.py                        # API & CLI logging eksperimen + failure detector
└── logs/
    ├── experiment_logs.jsonl        # Log gabungan seluruh eksperimen (sweep + full run)
    ├── full_run_log.json            # Snapshot terstruktur evaluasi penuh (40 sampel)
    ├── sweep_run_log.jsonl          # Log terstruktur eksperimen sweep (24 konfigurasi, 360 run)
    └── failures_log.json            # Log khusus seluruh kegagalan & alert kritis

analysis/
├── analyze_results.py               # Skrip analisis otomatis & fungsi kontrak find_failures()
├── analysis_summary.json            # Ringkasan metrik, distribusi skor, & taksonomi failure (JSON)
└── analysis_report.md               # Laporan analisis lengkap & temuan eksperimen (Markdown)
```

## Cara Menjalankan (CLI)

```bash
# 1. Mencatat seluruh hasil eksperimen (results/ atau report.json) ke observability/logs/
python observability/logger.py

# Opsional: mencatat satu file hasil spesifik
python observability/logger.py --input results/output.json --phase full

# 2. Menjalankan analisis otomatis, deteksi failure, dan menghasilkan laporan ringkasan
python analysis/analyze_results.py

# Opsional: menganalisis file report.json dari evaluation/runner.py secara langsung
python analysis/analyze_results.py --input report.json
```

> Catatan untuk **Anggota 5 (Integrasi)**: `python analysis/analyze_results.py` secara otomatis menyegarkan `observability/logs/` apabila mendeteksi file `report.json` atau `results/*` yang lebih baru.

## Integrasi lewat Python API (untuk `runner.py` / `model.py`)

### 1. Mencatat Eksperimen (`observability/logger.py`)

```python
from observability.logger import ExperimentLogger, log_experiment

# Pencatatan satu eksekusi (kompatibel dengan dictionary maupun keyword arguments)
entry = log_experiment(
    {
        "query": "What is overfitting?",
        "response": "Overfitting is when a model memorizes training noise.",
        "prompt_type": "zero_shot_concise",
        "model": "qwen2.5:3b",
        "temperature": 0.0,
        "top_k": 20,
        "latency": 0.25,
        "score": 0.68,
        "status": "ok",
    }
)

# Pencatatan satu sesi penuh menggunakan ExperimentLogger
logger = ExperimentLogger(phase="eval", run_id="runner_eval_v1")
logger.log_many(report_records)
logger.export_run_snapshot("observability/logs/runner_eval_v1.json")
```

Setiap entri log menyimpan:
- `input`: `query`, `query_length`, `is_empty_query`
- `output`: `response`, `raw_response`, `response_length`, `reference`
- `parameters`: `model`, `config`, `prompt_type`, `temperature`, `top_k`, `seed`
- `timestamp` (ISO-8601), `latency`, `score`, `behavior_ok`, `status` (`ok`, `empty_or_blocked`, `error: <jenis>`), `error`
- `failure`: hasil deteksi kegagalan otomatis (`is_failure`, `is_score_failure`, `is_effective_failure`, `is_execution_error`, `primary_category`, `severity`, `reasons`)
- Field kontrak tingkat atas (`query`, `response`, `prompt`, `latency`, `score`) sesuai `evaluation/DATASET_DOCUMENTATION.md` Bagian 5.

### 2. Deteksi Kegagalan (`analysis/analyze_results.py`)

```python
from analysis.analyze_results import find_failures, find_effective_failures, is_failure

# Kontrak standar: skor SequenceMatcher < 0.5
strict_failures = find_failures(results)

# Behavior-aware (DATASET_DOCUMENTATION.md Bagian 6.3 + deteksi error teknis & prompt injection)
effective_failures = find_effective_failures(results)
```
