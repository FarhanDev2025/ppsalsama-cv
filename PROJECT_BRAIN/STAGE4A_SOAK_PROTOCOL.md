# Protokol, Kriteria Kelulusan, dan Checklist Manual — Tahap 4A (Soak Test 15 Menit)

Tanggal persiapan: 8 Desember 2026  
Status Tahap 1–3: **`FINAL / PASS` dalam cakupan laboratorium teruji** (`D037`).  
Status Tahap 4A: **DISIAPKAN — `NOT TESTED` (Menunggu ACC sebelum eksekusi soak test)**.

---

## 1. Audit Keterbatasan Ring Buffer & Solusi Pencatatan Tanpa Kehilangan Data
- **Temuan audit (`cv_lab/engine.py`)**: `Engine.metrics` menggunakan `deque(maxlen=1800)`. Pada laju preview aktual **`~15,92 FPS`**, ring buffer `1.800` sampel hanya menampung **`~113 detik`** (~1,88 menit; atau ~90 detik pada 20 FPS).
- **Dampak pada soak test 15–30 menit**: sesi 15 menit (900 dtk) menghasilkan **`~14.400` baris** (~8× kapasitas ring buffer); mengunduh `/api/benchmark.csv` sekali di akhir sesi akan kehilangan **~87% data awal**.
- **Solusi tanpa mengubah runtime server (`scripts/record_soak_telemetry.py`)**:
  - Skrip lokal terpisah melakukan polling `GET http://127.0.0.1:8765/api/benchmark.csv?schema=v2` setiap **30 detik** (~480 baris baru/poll; **margin keamanan 3×** di bawah batas wrap 90–113 detik).
  - Melakukan deduplikasi ketat berdasarkan `timestamp` ISO-8601, mendeteksi potensi *buffer wrap* secara otomatis, dan menulis langsung ke file CSV v2 lokal (`PROJECT_BRAIN/benchmarks/stage4a/soak_<skenario>_<waktu>.csv`) dengan `flush()` + `fsync()`, disertai log snapshot `/api/status` (`*_status.jsonl`).
  - **Kompatibilitas & privasi**: CSV v1 (18 kolom) dan CSV v2 (26 kolom) pada server tetap 100% utuh; **tidak ada frame, foto, video, deskriptor wajah, atau identitas** yang disimpan; tidak ada beban I/O disk tambahan pada thread kamera server.
- **Penganalisis otomatis (`scripts/analyze_stage4a_soak.py`)**: menghitung seluruh metrik wajib secara deterministik pada jendela 900 detik pasca-10 detik warmup.

---

## 2. Variabel Terkunci (Tidak Diubah Selama Tahap 4A)
- Model: `models/yolov8n-face-lindevs.onnx` (`SHA-256: 8d0bfb0c...c414`), `input_size = 640`, `conf = 0.4`, `nms_iou = 0.45`, kamera `1920 × 1080`, Decoupled Preview + MJPEG.
- Tracker: `deep-sort-realtime 1.3.2` mode **`spatial_temporal`** (`max_age=15, n_init=3, nn_budget=30, max_iou_distance=0.7`), tanpa deskriptor wajah/identitas.
- Default & fallback: **`ONNX Runtime CPU 2t FP32`**; opsional: **`OpenVINO GPU FP32`** (`work/openvino-bench-venv`). `.venv` utama (`029b056b...df3`) tidak diubah.

---

## 3. Rancangan 3 Skenario Soak Test (15 Menit per Skenario) + Uji Sintetis Aktif
Gunakan **jeda istirahat ~2 menit** antar skenario agar kondisi termal/RAM kembali stabil.

1. **Skenario 1 — Monitoring 15 Menit (`monitoring_15m`)**
   - Webcam area kosong, mode `monitoring`, backend default `onnxruntime_cpu`.
   - Durasi perekaman: **920 detik** (10 dtk warmup + 900 dtk jendela ukur + 10 dtk margin).
   - Perintah recorder (PowerShell):
     `& .venv\Scripts\python.exe scripts\record_soak_telemetry.py --scenario monitoring_15m --duration 920 --interval 30`

2. **Skenario 2 — Lab Aktif `ONNX Runtime CPU 2t FP32` 15 Menit (`cpu_15m`)**
   - Webcam area kosong, mode `lab_active`, backend `onnxruntime_cpu`.
   - Durasi perekaman: **920 detik** (10 dtk warmup + 900 dtk jendela ukur + 10 dtk margin).
   - Perintah recorder:
     `& .venv\Scripts\python.exe scripts\record_soak_telemetry.py --scenario cpu_15m --duration 920 --interval 30`

3. **Skenario 3 — Lab Aktif `OpenVINO GPU FP32` 15 Menit (`gpu_15m`)**
   - Webcam area kosong, mode `lab_active`, backend `openvino_gpu_fp32` (ganti backend saat kamera `stopped`).
   - Durasi perekaman: **920 detik** (10 dtk warmup + 900 dtk jendela ukur + 10 dtk margin).
   - Perintah recorder:
     `& .venv\Scripts\python.exe scripts\record_soak_telemetry.py --scenario gpu_15m --duration 920 --interval 30`

4. **Pelengkap Evaluasi Tracking Aktif (Offline Sintetis)**:
   - Mempertahankan dan/atau menjalankan ulang uji integrasi pipeline `Engine` objek sintetis aktif (`scripts/eval_stage3b_pipeline_synthetic.py`, 1–3 objek aktif, oklusi, expiry, reset sesi) agar performa tracking aktif tetap terverifikasi secara terpisah dari area kosong webcam.

---

## 4. Kriteria Kelulusan Terukur Tahap 4A (Ditetapkan Sebelum Benchmark)
| Kode | Kriteria | Target Kelulusan |
|---|---|---|
| **S1** | Kelengkapan Data Tanpa Kehilangan | `wrap_warnings == 0`, durasi jendela ukur ≥ 895 s, `non_finite == 0`, `strictly_increasing == True`, `max_sum_err == 0,0` |
| **S2** | Regresi Monitoring 15 Menit | `detection_ms = 0`, `tracking_ms = 0`, `Δai_inference_count = 0`, preview ≥ 15 FPS |
| **S3** | Kestabilan Preview 15 Menit | Preview backend ≥ 15 FPS pada seluruh 3 skenario; rasio gap >300 ms sangat rendah (**≤ 0,05%** total frame / ≤ 7 kejadian per 14.400 frame, tanpa hang permanen) |
| **S4** | Kestabilan Throughput AI (Counter) | CPU 2t mean ≥ 4,5 AI FPS (konsisten dgn baseline ~5 FPS); GPU FP32 mean ≥ 13,0 AI FPS (konsisten dgn baseline ~15 FPS) |
| **S5** | Latensi Deteksi & Tracking | `detection_ms` & `tracking_ms` stabil tanpa degradasi progresif; tracking aktif sintetis P95 ≤ 10 ms |
| **S6** | Kestabilan Memori (Anti-Leak) | Perubahan RAM rata-rata 60 dtk awal vs 60 dtk akhir **`|ΔRAM| ≤ 50 MiB`** dan laju drift linear **`≤ +2,0 MiB/menit`** |
| **S7** | Keandalan Runtime & Fallback | `fallback_active = False` 100% pada CPU & GPU; **`0` error** di `/api/status` & log perangkat |
| **S8** | Penghentian Kamera & Pelepasan Resource | Setiap skenario berakhir bersih di `State = stopped`, lampu webcam mati, dan backend kembali ke `onnxruntime_cpu` 2t FP32 |

---

## 5. Checklist Manual Sederhana (Saat Pelaksanaan Setelah ACC)
1. Buka `http://127.0.0.1:8765` dan tekan **Ctrl+F5**. Pastikan `State = stopped`, `Backend = onnxruntime_cpu`, `models.deep_sort = READY`.
2. **Skenario 1 (`monitoring_15m`)**: pilih `Monitoring` → klik **Mulai kamera** → jalankan recorder `monitoring_15m` → tunggu 15 menit selesai (catat `Preview browser FPS` pada menit ke-2, ke-8, ke-14) → klik **Hentikan** (pastikan lampu kamera mati) → jeda ~2 menit.
3. **Skenario 2 (`cpu_15m`)**: pilih `Lab aktif` → klik **Mulai kamera** → jalankan recorder `cpu_15m` → tunggu 15 menit selesai (catat `Preview browser FPS` pada menit ke-2, ke-8, ke-14) → klik **Hentikan** → jeda ~2 menit.
4. **Skenario 3 (`gpu_15m`)**: saat `stopped`, ganti backend ke `OpenVINO GPU · FP32` → klik **Terapkan backend** → klik **Mulai kamera** (`Lab aktif`) → jalankan recorder `gpu_15m` → tunggu 15 menit selesai (catat `Preview browser FPS` & `Status fallback = Tidak` pada menit ke-2, ke-8, ke-14) → klik **Hentikan**.
5. **Penutupan**: kembalikan backend ke `ONNX Runtime CPU · 2t FP32`, pastikan `State = stopped`, lalu jalankan `scripts/analyze_stage4a_soak.py` pada ketiga CSV untuk audit independen.
