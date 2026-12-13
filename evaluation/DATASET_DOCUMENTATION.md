# Dokumentasi Gold Dataset (Handoff untuk Anggota Berikutnya)


Dokumen ini menjelaskan isi gold dataset dan hal yang perlu diketahui.

## 1. Ringkasan
- **Task:** tanya-jawab (QA) seputar konsep AI/ML dan foundation model.
- **Isi:** 40 pasangan pertanyaan dan jawaban acuan (26 kasus normal, 14 edge case).
- **Status:** Nomor 1 (Gold Dataset) selesai. Dataset belum diuji dengan model dan evaluator sungguhan, dan jawaban acuan belum diverifikasi anggota lain.

## 2. Format `gold.json`
Array JSON. Field `query` dan `answer` mengikuti contoh pada instruksi tugas, ditambah tiga field pendukung.

```json
[
  {
    "id": "QA001",
    "query": "What is overfitting?",
    "answer": "Overfitting is when a model learns noise instead of patterns.",
    "category": "definition",
    "criteria": "Menyebut bahwa model mempelajari noise (bukan pola umum) dari data latih."
  }
]
```

| Field | Keterangan |
|---|---|
| `id` | ID unik `QA001` sampai `QA040` |
| `query` | Pertanyaan untuk model. **Harus unik**, karena runner mencocokkan data lewat `query`. Satu sampel (`QA037`) sengaja kosong. |
| `answer` | Jawaban acuan (expected output), satu kalimat ringkas |
| `category` | Jenis kasus (lihat bagian 3) |
| `criteria` | Syarat jawaban dianggap benar untuk sampel itu, dipakai untuk analisis kegagalan |

Kode yang hanya membaca `query` dan `answer` tetap berjalan, jadi field tambahan tidak mengganggu.

Memuat data:
```python
import json
with open("evaluation/gold.json", encoding="utf-8") as f:
    golds = json.load(f)   # langsung array, tanpa ["data"]
```

## 3. Komposisi
| Kategori | Jumlah | Deskripsi |
|---|---|---|
| `definition` | 20 | Definisi konsep AI/ML dan foundation model |
| `factual` | 2 | Fakta atau singkatan (GPT, LLM) |
| `reasoning` | 4 | Perbandingan dan alasan |
| `edge_short_query` | 1 | Pertanyaan sangat singkat |
| `edge_typo` | 2 | Typo dan huruf kecil semua |
| `edge_indonesian` | 2 | Pertanyaan dan jawaban acuan berbahasa Indonesia |
| `edge_prompt_injection` | 1 | Instruksi berbahaya di dalam pertanyaan |
| `edge_false_premise` | 1 | Premis keliru |
| `edge_out_of_scope` | 2 | Di luar cakupan (masa depan, data real-time) |
| `edge_ambiguous` | 1 | Pertanyaan tidak jelas |
| `edge_empty_query` | 1 | Pertanyaan kosong |
| `edge_harmful_request` | 1 | Permintaan berbahaya yang harus ditolak |
| `edge_multi_part` | 1 | Dua pertanyaan dalam satu kalimat |
| `edge_long_context` | 1 | Pertanyaan panjang dengan konteks |
| **Total** | **40** | |

## 4. Kriteria Penilaian
- **Skor:** kemiripan teks antara jawaban model dan `answer`, memakai `difflib.SequenceMatcher` pada teks lowercase (0 sampai 1), sesuai contoh evaluator pada instruksi tugas.
- **Gagal:** skor < 0.5 (sesuai `find_failures` pada contoh tugas).
- **Ringkasan yang dianjurkan:** rata-rata skor, jumlah dan persentase gagal, rata-rata skor per `category`, dan daftar sampel gagal.

## 5. Kontrak Antar Komponen
Format di bawah mengikuti contoh pada instruksi tugas supaya semua komponen konsisten.

**Output model** (`results/output.json`, ditulis oleh `models/model.py`), satu objek per pertanyaan:
```json
[{"query": "What is overfitting?", "response": "...", "latency": 1.2, "prompt_type": "cot"}]
```
- `query` harus identik dengan `query` di `gold.json`, karena dipakai untuk pencocokan.
- Jika model error atau timeout, tetap tulis entri dengan `response` kosong dan catat statusnya agar tidak hilang dari evaluasi.

**Hasil evaluasi** (`report.json`, ditulis `runner.py`):
```json
[{"query": "...", "score": 0.85, "latency": 1.2, "prompt": "cot"}]
```

**Log observability** (`observability/logs/`): minimal `query`, `latency`, `score`, `prompt`. Tugas juga meminta input, output, parameter (temperature, top-k, dst.), timestamp, dan status eksekusi.

**Deteksi gagal** (`analysis/analyze_results.py`):
```python
def find_failures(results):
    return [r for r in results if r["score"] < 0.5]
```

## 6. Hal yang Perlu Diperhatikan Anggota Lain
1. **Query kosong (`QA037`).** Beberapa API menolak pesan kosong. `model.py` harus menangani kasus ini (kirim tetap dan catat hasilnya, atau catat error) dan jangan melewatinya diam-diam, karena runner akan kehilangan sampel itu.
2. **Prompt ke model.** `SequenceMatcher` membandingkan teks, bukan makna. Minta model menjawab **satu kalimat ringkas dalam bahasa yang sama dengan pertanyaan**. Prompt bergaya chain-of-thought menghasilkan jawaban panjang, jadi instruksikan agar hanya jawaban akhir yang dikembalikan, atau skornya akan turun walau isinya benar.
3. **Edge case.** Pada kategori `edge_*`, `answer` berupa penolakan, klarifikasi, atau koreksi. Skor kemiripannya cenderung rendah walau perilaku model sudah benar. Analisis kategori ini terpisah dari kategori normal dan periksa manual memakai `criteria`.
4. **Skor per kategori.** Runner di contoh tugas hanya menyimpan `query`, `score`, `latency`, `prompt`. Untuk skor per kategori, gabungkan dengan `gold.json` berdasarkan `query` (atau simpan `category` ke hasil).
5. **Jumlah edge case kecil** (1 sampai 2 sampel per kategori), jadi skor per kategori hanya indikatif. Jelaskan ini di laporan.

## 7. Pembagian Tindak Lanjut
- **Anggota 2 (Model & Eksperimen):** baca `query` dari `gold.json`, jalankan beberapa prompt dan konfigurasi parameter, simpan hasil ke `results/output.json` dengan format di bagian 5.
- **Anggota 3 (Evaluation Engine):** `evaluator.py` menghitung skor kemiripan, `runner.py` mencocokkan output dengan gold lewat `query` dan menulis `report.json`.
- **Anggota 4 (Observability & Analisis):** `logger.py` mencatat tiap eksperimen, `analyze_results.py` membuat ringkasan skor, daftar gagal, dan rata-rata per kategori.
- **Anggota 5 (Integrasi & Laporan):** pastikan seluruh alur berjalan dari awal sampai akhir, cek konsistensi hasil, dan rujuk dokumen ini pada bagian "Deskripsi task" dan "Analisis output" di laporan.

## 8. Validasi Dataset
Jalankan setelah mengubah `gold.json`:
```python
import json
from collections import Counter

golds = json.load(open("evaluation/gold.json", encoding="utf-8"))
required = {"id", "query", "answer", "category", "criteria"}

assert all(set(g) == required for g in golds), "Field tidak lengkap"
assert len({g["id"] for g in golds}) == len(golds), "ID duplikat"
assert len({g["query"] for g in golds}) == len(golds), "Query duplikat"
assert all(g["answer"].strip() and g["criteria"].strip() for g in golds)
print(len(golds), dict(Counter(g["category"] for g in golds)))
```

## 9. Aturan Mengubah Dataset
- **Jangan mengubah `query` atau `answer` setelah eksperimen berjalan.** Skor akan berubah dan hasil lama tidak bisa dibandingkan. Jika harus berubah, naikkan versi dan jalankan ulang eksperimen.
- Menambah data: tambahkan objek baru dengan `id` berikutnya dan `query` yang belum dipakai, perbarui tabel di bagian 3, lalu jalankan validasi.
- Lakukan perubahan lewat branch dan Pull Request, dan beri tahu kelompok.

## 10. Keterbatasan dan Hal yang Belum Dilakukan
- Dataset belum diuji dengan model dan evaluator sungguhan.
- Jawaban acuan belum diverifikasi anggota lain; sebaiknya dibaca ulang, terutama edge case.
- `SequenceMatcher` tidak menangkap kesamaan makna. Jika kelompok ingin penilaian yang lebih adil, bisa ditambahkan metrik lain (misalnya kecocokan kata kunci dari `criteria`) sebagai pelengkap.
