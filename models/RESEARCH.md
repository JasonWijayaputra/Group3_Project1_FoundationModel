# Riset & Seleksi Foundation Model

**Tanggal riset:** 2026-12-13
**Kontext:** Task QA AI/ML pada `evaluation/gold.json` (40 sampel: 26 normal + 14 edge case).
Jawaban dibandingkan memakai `difflib.SequenceMatcher` (threshold 0.5), sehingga model
harus menghasilkan **satu kalimat ringkas**, dalam **bahasa yang sama dengan pertanyaan**
(EN/ID), dan tidak boleh menambahkan penalaran panjang pada output akhir.

## 1. Kandidat yang Ditinjau

| Model / kelompok | Kapabilitas utama | Limitasi untuk task ini | Akses & parameter |
|---|---|---|---|
| **Google Gemini** (2.5 Flash → 3.x/4.x) | Multimodal, multilingual kuat, context window besar, latency rendah | Per Des 2026, model general-use 3.6+ **mengabaikan** `temperature`, `top_p`, `top_k` (dan 2.5 sudah di-reroute/dibatasi untuk proyek baru). Butuh API key & internet. | `temperature`, `topP`, `topK`, `seed` hanya pada model lama; tidak bisa diandalkan untuk perbandingan `top-k` saat ini. |
| **OpenAI GPT** (keluarga Chat Completions) | Sangat kuat, instruction-following stabil, ekosistem matang | Berbayar, butuh API key & internet. **Tidak ada parameter `top_k`** di API — hanya `temperature` dan `top_p`. | `temperature` (0–2), `top_p` (0–1). Tidak memenuhi syarat eksperimen `top-k` murni. |
| **Anthropic Claude** (Messages API) | Instruction-following & safety baik | Sejak API version `2026-10-21`, `temperature`, `top_p`, **dan `top_k` dihapus** — mengirim salah satunya menghasilkan 400 error. Versi lama pun membatasi nilai pada model 4.7+. Berbayar & butuh key. | Tidak ada sampling parameter yang bisa dibandingkan. |
| **Qwen2.5:3B (lokal, Ollama)** | Open weights, dokumen sebagai model **multilingual**, 32K context, kualitas tinggi untuk ukuran 3B (MMLU ~65, BBH 56.3, GSM8K 79.1, HumanEval 42.1 pada benchmark publik) | Model kecil (3B, kuantisasi Q4_K_M ~1.9 GB) masih bisa salah pada penalaran/edge case sulit; tidak punya pengetahuan real-time; kualitas di Bahasa Indonesia tidak sekuat model besar berbayar. | `temperature`, `top_k`, `top_p`, `seed`, `repeat_penalty`, `num_predict` **semua dapat diatur penuh**. Tanpa API key, offline, gratis. |
| **Llama 3.2:3B (lokal, Ollama)** | Open weights, 128K context, SFT + RLHF, kuat untuk dialog & ringkasan | Bahasa resmi hanya 8 (EN, DE, FR, IT, PT, HI, ES, TH) — **Bahasa Indonesia tidak termasuk**; beberapa benchmark lebih rendah dari Qwen2.5:3B (BBH 46.8, GSM8K 34.0, HumanEval 28.0). | Sama seperti Qwen2.5: opsi sampling lengkap via Ollama. |

## 2. Keputusan

**Pilih: `qwen2.5:3b` yang dijalankan lewat Ollama.**

Alasan:
1. **Kebutuhan eksperimen `top-k`.** Task secara eksplisit meminta perbandingan `temperature`
   dan `top-k`. Ollama mengekspos keduanya secara penuh, sedangkan API Gemini terbaru,
   OpenAI, dan Claude tidak (atau mengabaikannya). Ini adalah faktor penentu.
2. **Kebutuhan bahasa.** Gold dataset memuat dua pertanyaan berbahasa Indonesia (QA030,
   QA031) dan beberapa typo/lowercase. Qwen2.5 didokumentasikan sebagai multilingual,
   sedangkan Llama 3.2 tidak mendukung Bahasa Indonesia secara resmi.
3. **Kebutuhan task.** QA definisi/factual pendek + edge case yang menuntut penolakan
   (prompt injection, harmful request, false premise, real-time). Qwen2.5:3B memiliki
   skor instruction-following/reasoning yang kompetitif untuk ukuran 3B.
4. **Operasional.** Tidak memerlukan API key, tidak ada biaya per panggilan, bisa dijalankan
   offline, dan model sudah tersedia di mesin (`ollama list`: `qwen2.5:3b`, 1.9 GB).
   ~220 panggilan pada matriks eksperimen menjadi feasible.

**Model pembanding yang tersedia:** `llama3.2:latest` (~2.0 GB) dicatat sebagai kandidat
fallback/perbandingan, tetapi tidak dipakai dalam matriks utama agar satu variabel
(model) tetap terkontrol.

## 3. Limitasi yang Diketahui & Mitigasi

| Limitasi | Mitigasi di implementasi |
|---|---|
| Output CoT menurunkan skor `SequenceMatcher` | Instruksi "satu kalimat, hanya jawaban akhir"; varian `cot_final` memotong teks setelah marker `Answer:`. |
| Beberapa API menolak input kosong | QA037 dikirim dengan placeholder + flag `fallback`; entri tetap ditulis dengan `status`. |
| Model 3B bisa mengarang pada edge case out-of-scope | Analisis `edge_*` dipisah dan dinilai manual terhadap field `criteria`, bukan hanya skor kemiripan. |
| Non-deterministik saat `temperature > 0` | `seed` tetap dicatat dan di-set pada semua run. |
| Daemon Ollama tidak berjalan / model belum ada | Error ditangkap, ditulis sebagai entri `status="error"`, tidak menghentikan seluruh eksperimen. |

## 4. Sumber

- Google AI Studio — Generating content (GenerationConfig: temperature/topP/topK/seed; warning Gemini 3.6+):
  https://aistudio.google.com/api-reference/generate-content/generate-content
- Firebase AI Logic — model parameters (Gemini 3.x/4.x mengabaikan sampling params):
  https://firebase.google.com/docs/ai-logic/model-parameters?api=dev
- OpenAI API Reference — Create chat completion (temperature & top_p, tanpa top_k):
  https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create
- Claude Platform Docs — Migrating to API version 2026-10-21 (sampling parameters removed):
  https://platform.claude.com/docs/en/api/migration-2026-10-21
- Claude Platform Docs — Model deprecations (tabel status temperature/top_p/top_k):
  https://docs.anthropic.com/en/docs/about-claude/model-deprecations
- LLMLearner — Qwen2.5-3B vs Llama-3.2-3B benchmark & spesifikasi:
  https://llmlearner.com/compare/qwen2-5-3b-vs-llama-3-2-3b
- Meta — Llama 3.2 MODEL_CARD (bahasa resmi & benchmark):
  https://github.com/meta-llama/llama-models/blob/main/models/llama3_2/MODEL_CARD.md
- Chinmay Hebbal — Benchmark SLM lokal Qwen2.5:3B vs Gemma2:2B vs Llama3.2:
  https://chinmayhebbal.com/blogs/slm-benchmark.html
