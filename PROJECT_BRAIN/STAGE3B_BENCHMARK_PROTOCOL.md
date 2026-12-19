# Protokol Benchmark, Kriteria Kelulusan, dan Checklist Manual — Tahap 3B (Deep SORT Anonim)

Tanggal persiapan: 8 Desember 2026  
Status Tahap 3A: **FINAL / PASS** (implementasi & 30/30 automated regression tests pada `.venv` utama dan `work/openvino-bench-venv`).  
Status Tahap 3B: **NOT TESTED** — disiapkan dan menunggu ACC pengguna sebelum eksekusi pengujian webcam fisik.

---

## 1. Variabel Terkunci (Tidak Diubah Selama Tahap 3B)
- **Model detektor**: `models/yolov8n-face-lindevs.onnx` (SHA-256 `8d0bfb0c...c414`), `input_size = 640`, `conf = 0.4`, `nms_iou = 0.45`.
- **Kamera**: permintaan `1920 × 1080`, 30 FPS; Decoupled Preview + MJPEG (target 20 FPS).
- **Tracker anonim**: `deep-sort-realtime 1.3.2` mode **`spatial_temporal`** (Kalman Filter + IoU, `max_age = 15`, `n_init = 3`, `nn_budget = 30`, `max_iou_distance = 0.7`), **tanpa deskriptor wajah dan tanpa pencocokan identitas**.
- **Backend & environment**:
  - Default resmi & fallback: **`ONNX Runtime CPU 2t FP32`** (`intra_op = 2, inter_op = 1`).
  - Akselerasi opsional: **`OpenVINO GPU FP32`** (`GPU.0`, `FP32`, dijalankan melalui server terisolasi `work/openvino-bench-venv`).
  - Environment `.venv` utama (`029b056b...df3`) tidak diubah.

---

## 2. Rangkaian 5 Pengujian Tahap 3B

### Uji 1 — Regresi Mode Monitoring (Live Webcam)
- **Tujuan**: memastikan integrasi Deep SORT tidak menyebabkan regresi pada mode `monitoring`.
- **Protokol**: 1 sesi `monitoring`, durasi **70 detik** (10 detik warmup + 60 detik jendela ukur) pada backend default `onnxruntime_cpu`. Unduh **CSV v2** (`/api/benchmark.csv?schema=v2`).
- **Pemeriksaan**: `detection_ms == 0`, `tracking_ms == 0`, `face_count` kosong, `Track aktif = —`, preview backend & browser tetap lancar (~15–20 FPS, 0 gap >300 ms).

### Uji 2 — Benchmark Pipeline Lab Aktif pada `ONNX Runtime CPU 2t FP32` (Live Webcam)
- **Tujuan**: mengukur performa penuh (deteksi + tracking anonim aktif dengan objek nyata di depan kamera) pada baseline CPU 2t FP32.
- **Protokol**: minimal **2–3 putaran** (disarankan 3 putaran selang-seling dengan Uji 3: `CPU R1 -> GPU R1 -> CPU R2 -> GPU R2 -> CPU R3 -> GPU R3`), masing-masing **70–90 detik** (10 detik warmup + 60 detik jendela ukur), jeda ~30 detik antar putaran. Posisikan wajah/objek di depan kamera agar tracker benar-benar memproses track aktif (bukan hanya frame kosong). Unduh **CSV v2** tiap putaran + catat **Preview browser FPS** dari dashboard.

### Uji 3 — Benchmark Pipeline Lab Aktif pada `OpenVINO GPU FP32` (Live Webcam)
- **Tujuan**: mengukur performa penuh (deteksi + tracking anonim aktif) pada backend opsional OpenVINO GPU FP32.
- **Protokol**: identik dan selang-seling dengan Uji 2 (10 detik warmup + 60 detik jendela ukur, objek aktif di depan kamera). Unduh **CSV v2** tiap putaran + catat **Preview browser FPS** dan status `fallback_active`.

### Uji 4 — Evaluasi Kontinuitas, Duplikasi, Oklusi, Expiry & Overhead Aktif (Sekuens Sintetis Ground Truth)
- **Tujuan**: mengukur akurasi perilaku tracker secara deterministik dan mengukur overhead `tracking_ms` pada skenario objek sintetis aktif (1, 2, dan 3 objek bergerak, bukan frame kosong).
- **Skrip siap pakai**: `scripts/eval_stage3b_synthetic_tracks.py` (dijalankan setelah ACC Tahap 3B pada `work/openvino-bench-venv` dan/atau `.venv`).
- **Skenario**:
  - `S1_single_steady`: 1 objek bergerak stabil (60 frame).
  - `S2_multi_parallel_3`: 3 objek bergerak paralel (60 frame).
  - `S3_brief_occlusion_5f`: oklusi singkat 5 frame (`< max_age = 15`).
  - `S4_long_expiry_20f`: objek hilang 20 frame (`> max_age = 15`), wajib *expire* dan mendapat ID baru saat muncul lagi.
  - `S5_crossing_stress`: 2 objek bersilangan (mencatat keterbatasan *ID switch* spasial-temporal secara jujur).
  - `S6_session_reset`: verifikasi `reset()` memutus seluruh state lama.
- **Output**: `PROJECT_BRAIN/benchmarks/stage3b/{stage3b_synthetic_raw.csv, stage3b_synthetic_summary.json}`.

### Uji 5 — Evaluasi Reset Sesi, Pergantian Mode, dan Penghentian Kamera (Live Webcam)
- **Tujuan**: memastikan ID track bersifat sementara per sesi dan resource kamera dilepas bersih.
- **Protokol**:
  1. Jalankan `lab_active` hingga `Track aktif >= 1` dan catat nilai `Sesi observasi` + `track_id` di panel Observasi.
  2. Ganti mode ke `monitoring` → pastikan `Track aktif = —`, `Tracking terakhir (ms) = —`, `observasi` bersih.
  3. Ganti kembali ke `lab_active` → pastikan `Sesi observasi` **berubah** (ID sesi baru) dan tidak ada track lama yang terbawa.
  4. Klik **Hentikan** → pastikan `State = stopped`, lampu indikator webcam mati, dan tidak ada error/fallback tak terduga.

---

## 3. Metrik Evaluasi Wajib
Semua laporan Tahap 3B wajib mencantumkan:
1. **Preview backend FPS** (dari CSV v2, 0 gap >300 ms) dan **Preview browser FPS** (dari dashboard/screenshot).
2. **AI throughput (FPS)** dihitung dari `delta(ai_inference_count) / delta(timestamp)` pada jendela 60 detik pasca-10 detik warmup.
3. **Detection latency** mean dan P95 (unik per inferensi).
4. **Tracking latency** mean dan P95 (pada frame dengan objek aktif, baik sintetis maupun live).
5. **CPU proses (%)** mean dan **RAM proses (MiB)** mean.
6. **Kontinuitas track objek anonim**, **track loss**, dan **duplicate track** (dari sekuens sintetis GT + observasi live).
7. **Status fallback** (`fallback_active = False`) dan **pelepasan resource** (kamera `stopped`, lampu mati, `close()` bersih).

---

## 4. Kriteria Kelulusan Tahap 3B
| # | Kriteria | Target Kelulusan |
|---|---|---|
| K1 | Regresi Mode Monitoring | `detection_ms = 0`, `tracking_ms = 0`, preview ≥ 15 FPS, 0 gap >300 ms |
| K2 | Kelancaran Preview Lab Aktif | Preview backend ≥ 15 FPS, 0 gap >300 ms pada CPU 2t & GPU FP32 |
| K3 | Overhead Tracking Aktif | `tracking_ms` P95 ≤ 10 ms pada skenario objek aktif (sintetis & live) |
| K4 | Performa Pipeline CPU & GPU | Tidak ada degradasi ekstrem AI FPS vs baseline Tahap 2B.2 (CPU ~5 FPS, GPU ~15 FPS) |
| K5 | Kontinuitas & Duplikasi Sintetis | `S1` & `S2` continuity ≥ 0,98; `0` duplicate track; `0` ID switch |
| K6 | Oklusi Singkat & Expiry Sintetis | `S3` (5 frame) ID tetap terjaga (`0` switch); `S4` (20 frame) *expire* bersih & ID baru |
| K7 | Isolasi Sesi & Pelepasan Resource | `Sesi observasi` berubah pasca ganti mode/stop; `0` fallback tak terduga; kamera `stopped` & lampu mati |

*Catatan jujur: `S5_crossing_stress` adalah uji dokumentasi keterbatasan desain spasial-temporal (tanpa deskriptor wajah), bukan gerbang kegagalan bila terjadi ID switch saat lintasan bersilangan.*

---

## 5. Checklist Manual Sederhana (Untuk Pengguna Saat Eksekusi Tahap 3B)
Buka `http://127.0.0.1:8765` dan tekan **Ctrl+F5** (Hard Refresh) sebelum mulai:

- [ ] **0. Cek awal**: pastikan `State = stopped`, `Backend aktual = onnxruntime_cpu`, `models.deep_sort = READY`, dan kolom `Tracking terakhir (ms)` serta `Sesi observasi` terlihat di panel Status engine.
- [ ] **1. Monitoring (70 dtk)**: pilih `Monitoring`, klik **Mulai kamera**, tunggu ~70 dtk, pastikan `Deteksi terakhir = —`, `Tracking terakhir = —`, `Track aktif = —`. Klik **CSV v2** untuk unduh.
- [ ] **2. CPU 2t FP32 — Lab Aktif (70–90 dtk)**: ubah ke `Lab aktif` -> klik **Terapkan mode**. Pastikan 1 wajah terlihat di kamera (track aktif = 1). Catat `Preview browser (FPS)` & `Tracking terakhir (ms)`. Unduh **CSV v2**. Klik **Hentikan**.
- [ ] **3. OpenVINO GPU FP32 — Lab Aktif (70–90 dtk)**: saat kamera `stopped`, pilih `OpenVINO GPU · FP32` -> klik **Terapkan backend** (tunggu ~2 dtk). Klik **Mulai kamera**, masuk `Lab aktif`, pastikan track aktif = 1 dan `Status fallback = Tidak`. Catat `Preview browser (FPS)` & `Tracking terakhir (ms)`. Unduh **CSV v2**.
- [ ] **4. Ulangi selang-seling** (R2 & R3 untuk CPU 2t dan GPU FP32 jika melakukan 3 putaran penuh; jeda ~30 dtk antar sesi).
- [ ] **5. Cek reset sesi & stop**: saat `Lab aktif` berjalan, catat `Sesi observasi` → pindah ke `Monitoring` → kembali ke `Lab aktif` → pastikan `Sesi observasi` berubah → klik **Hentikan** dan pastikan lampu webcam mati.
- [ ] **6. Kembalikan ke default**: pilih `ONNX Runtime CPU · 2t FP32` -> klik **Terapkan backend**, pastikan `State = stopped`.
