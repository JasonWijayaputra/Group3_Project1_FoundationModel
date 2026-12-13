# Model & Eksperimen

Implementasi eksperimen prompt dan parameter untuk task QA pada `evaluation/gold.json`.
Detail riset dan justifikasi model ada di [`RESEARCH.md`](RESEARCH.md).

## Prasyarat

```bash
pip install -r requirements.txt
ollama --version
ollama list          # pastikan qwen2.5:3b tersedia; jika tidak: ollama pull qwen2.5:3b
```

Tidak perlu API key: inference dijalankan oleh daemon Ollama di `http://127.0.0.1:11434`
(dapat diubah lewat environment variable `OLLAMA_HOST` atau argumen `--host`).

## Menjalankan

```bash
# 1. Uji koneksi & satu generasi
python models/model.py --phase smoke

# 2. Sweep subset: 4 prompt x 3 temperature x 2 top-k = 24 konfigurasi,
#    masing-masing pada 15 sampel perwakilan (termasuk QA037 query kosong)
python models/model.py --phase sweep

# 3. Full run: memakai konfigurasi terbaik dari sweep pada 40 sampel
python models/model.py --phase full
```

Opsi yang sering dipakai: `--model`, `--host`, `--timeout` (detik), `--seed`.

## Output

| File | Isi |
|---|---|
| `results/sweep_results.jsonl` | Semua hasil sweep (mentah, satu JSON per baris) |
| `results/sweep_stats.json` | Agregat per konfigurasi, sudah diurutkan (terbaik pertama) |
| `results/output.json` | Hasil full run sesuai kontrak: `query`, `response`, `latency`, `prompt_type` (+ metadata) |
| `results/full_results.jsonl` | Hasil full run lengkap dengan `criteria`, `status`, `error`, `notes` |
| `results/experiment_summary.md` | Tabel perbandingan, analisis per kategori, perilaku edge per prompt, daftar gagal, dan log error |

## Varian prompt

| Nama | Perilaku |
|---|---|
| `zero_shot_concise` | Instruksi ringkas: satu kalimat, bahasa sama dengan pertanyaan |
| `few_shot` | Dua contoh Q→A di luar `gold.json` + instruksi ringkas |
| `cot_final` | Penalaran internal, lalu ekstrak teks setelah marker `Answer:` |
| `edge_aware` | Instruksi eksplisit untuk input kosong/ambigu/injeksi/premis keliru/permintaan berbahaya/future & real-time: tolak atau klarifikasi dalam satu kalimat |

## Catatan penting

- `output.json` hanya ditulis pada `--phase full` agar formatnya tetap **satu entri per
  `query`** seperti yang diharapkan `runner.py`. Semua konfigurasi sweep disimpan terpisah.
- Konfigurasi terbaik dipilih dari rata-rata skor pada **kasus normal**, karena skor
  `SequenceMatcher` untuk `edge_*` rendah secara sistematis meski jawaban benar.
- Status mengikuti kontrak `DATASET_DOCUMENTATION.md` 6.2: `ok`, `empty_or_blocked`,
  atau `error: <jenis>`. Pertanyaan selalu dibungkus template `Question: ...\nAnswer:`
  (QA037 tidak dikirim mentah), dan respons yang mematuhi injection ditandai
  `injection_followed` sebagai temuan laporan.
- `query` tidak pernah diubah atau dilewati, termasuk `QA037` yang kosong.
