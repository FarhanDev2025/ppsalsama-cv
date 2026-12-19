# Checkpoint Final Tahap 3 — Laboratorium Computer Vision Anonim

Tanggal finalisasi: 8 Desember 2026  
Keputusan terkait: `D037` (ACC Final Tahap 3 dalam cakupan teruji)  
Status Tahap 1 s.d. Tahap 3: **`FINAL / PASS` dalam cakupan laboratorium teruji** (tidak mencakup registrasi biometrik, pengenalan identitas/ArcFace, maupun presensi).

---

## 1. Konfigurasi Resmi Terkunci
| Komponen | Konfigurasi Terkunci | Status |
|---|---|---|
| Detektor wajah | `models/yolov8n-face-lindevs.onnx` (`SHA-256: 8d0bfb0c3383c5bd7a78dd24ef79a21e2aa456619b6ab5e53867092d1c7dc414`) | **READY / LOCKED** |
| Parameter detektor | `input_size = 640`, `conf = 0.4`, `nms_iou = 0.45` | **LOCKED** (belum dikalibrasi lapangan) |
| Backend default & fallback | **`ONNX Runtime CPU 2 threads FP32`** (`intra_op = 2, inter_op = 1`, `CPUExecutionProvider`) | **DEFAULT RESMI** |
| Backend akselerasi opsional | **`OpenVINO GPU FP32`** (`['GPU.0']`, `FP32`, `work/openvino-bench-venv`) | **OPSIONAL TERVERIFIKASI** |
| Kamera & preview | Permintaan `1920 × 1080`, 30 FPS; Decoupled Preview + MJPEG (`/api/preview.mjpg`, target 20 FPS) | **FINAL / PASS** |
| Dual-Mode Processing | `monitoring` (0% inferensi & 0% tracking) vs `lab_active` (async latest-frame AI worker) | **FINAL / PASS** |
| Tracker anonim | `deep-sort-realtime 1.3.2` (MIT), mode **`spatial_temporal`** (`max_age=15, n_init=3, nn_budget=30, max_iou_distance=0.7`) | **FINAL / PASS (cakupan teruji)** |
| Ekstraksi biometrik / ArcFace / Presensi | **TIDAK DIIMPLEMENTASIKAN** (`face_descriptors_used = false`, `identity_matching = false`) | **OUT OF SCOPE** |
| Environment utama `.venv` | `pip freeze` SHA-256: `029b056b58c8c4b7f63daffda9b1a4cc52019ae5cb748e8b756f5fa668735df3` | **UTUH** |
| Environment OpenVINO terisolasi | `work/openvino-bench-venv` (`openvino 2026.5.0`, terpisah dari `.venv` utama) | **TERISOLASI** |

---

## 2. Ringkasan Perkembangan Proyek (Tahap 1 → Tahap 3)

| Tahap | Cakupan Utama | Hasil Kunci | Status |
|---|---|---|---|
| **Tahap 1 + Optimasi 1 (`PERF-002`)** | Telemetry deteksi (18 kolom CSV v1), Decoupled Preview + MJPEG, Dual-Mode Processing | Monitoring **15,98 FPS** backend / **17,2 FPS** browser; Lab aktif **15,97 FPS** backend / **16,3 FPS** browser (5,05× vs baseline, 0 gap >300 ms); hemat **−64,11% CPU** & **−20,57% RAM** saat Monitoring | **FINAL / PASS** (performa preview & fungsi kamera) |
| **Tahap 2A (`PERF-001`)** | Benchmark CPU threading offline (3 putaran) & live webcam simetris 3-vs-3 (`2t` vs `4t`) | **`2 threads`** ditetapkan resmi: mean unik **189,00 ms**, P95 **256,56 ms**, est. **5,07 AI FPS**, CPU **244,47%** (hemat −42,29% CPU & 1,68× lebih efisien vs 4t) | **FINAL / PASS** (benchmark & pemilihan konfigurasi) |
| **Tahap 2B (`PERF-003`)** | Investigasi OpenVINO FP16 vs FP32 (`2B.1`) + integrasi opsional `OpenVINO GPU FP32` & CSV v2 (`2B.2`) + live 3-vs-3 | GPU FP32 mencapai **15,29 AI FPS (2,98×)**, mean **51,74 ms (−73,37%)**, CPU **154,31% (−39,70%)**, RAM **303,30 MiB (+99,68 MiB)**, `0` fallback | **FINAL / PASS** (benchmark performa runtime) |
| **Evaluasi `DET-001`** | Lapis 1 (30 negatif sintetis 1080p) + Lapis 2A (150 gambar terstratifikasi `WIDER FACE val`, 604 GT valid, `seed=20261208`) | **7/7 gerbang PASS**: Lapis 1 `0` FP; Lapis 2A (`IoU ≥ 0,50`) Precision **96,43%**, Recall **75,99%**, F1 **85,00%**, Mean IoU **81,60%**; konsistensi CPU vs GPU **100%** count match, Mean Box IoU **0,999999** | **FINAL / PASS** (cakupan lab Lapis 1 + Lapis 2A) |
| **Tahap 3A** | Integrasi Deep SORT anonim `spatial_temporal` (tanpa deskriptor wajah), penolakan model klasifikasi 1000 kelas, `tracker_details`, isolasi sesi `(generation, session)`, `close()` | **30/30** → kini **32/32 automated tests PASS** pada `.venv` utama & `work/openvino-bench-venv` | **FINAL / PASS** (implementasi & regresi otomatis) |
| **Tahap 3B** | Evaluasi offline tracker sintetis GT (`6/6`), integrasi pipeline `Engine` sintetis aktif (`9/9`), benchmark live 3-vs-3 area kosong + retest Monitoring `(14)` & CPU `(15)` + 5 screenshot lifecycle | Tracker sintetis P95 **1,3877 ms** (`6/6 PASS`); Pipeline `Engine` aktif P95 **4,3781 ms** (`9/9 PASS`); Live CPU **5,17 AI FPS** / GPU **15,75 AI FPS** (3,05×), `0` fallback; Retest Monitoring `(14)` **15,94 FPS** (`86,38 s`, `0` gap); Retest CPU `(15)` **15,92 FPS** (`0` gap, `max dt = 86,93 ms`) | **FINAL / PASS** (cakupan laboratorium teruji) |

---

## 3. Batasan Ilmiah yang Dicatat Permanen
1. **Mode tracking spasial-temporal**: `AnonymousTracker` menggunakan Kalman Filter + IoU tanpa ekstraksi deskriptor wajah dan tanpa pencocokan identitas. Pada video nyata dengan lintasan bersilangan non-linear atau oklusi > `max_age = 15` frame, *ID switch* dapat terjadi.
2. **Tracking aktif pada webcam nyata masih `NOT TESTED`**: seluruh benchmark webcam Tahap 3B (`lab-telemetry-v2 (8)–(13)` dan `(15)`) dijalankan pada area kosong (`face_count = 0`). Tidak ada klaim performa atau akurasi tracking wajah aktif di lapangan dari benchmark area kosong maupun uji sintetis.
3. **Catatan historis gangguan preview `351,219 ms`**: terekam pada CPU R3 (`lab-telemetry-v2 (12).csv`, baris 1007; berkorelasi dengan `read_ms = 241,053 ms`, `processing_ms = 49,309 ms`, dan `rss_mb` −33,8 MiB sementara `tracking_ms = 0,075 ms`). Retest `(15)` mencatat `0` gap >300 ms, namun bukti historis tetap dipertahankan dan penyebab pasti tingkat driver/OS tidak diklaim tanpa diagnostik tambahan.
4. **Keterbatasan detektor (`DET-001`)**: Recall turun ke ~71,7–71,9% pada oklusi/pose ekstrem dan multi-wajah padat (`input=640`, `conf=0.4`), dan dataset `WIDER FACE val` bukan rekaman ruangan pesantren.
5. **Batas ruang lingkup**: tidak ada validasi presensi, tidak ada pengenalan identitas/ArcFace, tidak ada koneksi PostgreSQL 18, dan tidak ada pengiriman data ke layanan eksternal.

---

## 4. Direktori Bukti & Checksum Utama
- **Automated test reports (JUnit XML)**:
  - `PROJECT_BRAIN/stage3b-pipeline-tests.xml` (`.venv` utama: **32 passed, 0 failed**)
  - `PROJECT_BRAIN/stage3b-pipeline-ov-venv-tests.xml` (`work/openvino-bench-venv`: **32 passed, 0 failed**)
  - Histori sebelumnya: `opt1-tests.xml`, `stage2a-4t-tests.xml`, `stage2a-2t-sym-tests.xml`, `stage2b2-tests.xml`, `stage2b2-ov-venv-tests.xml`, `stage3a-tests.xml`, `stage3a-ov-venv-tests.xml`.
- **Benchmarks & evaluasi tersimpan di `PROJECT_BRAIN/benchmarks/`**:
  - `stage2a/`: `stage2a_raw.csv`, `stage2a_summary.json`, `baseline_2threads_backup.json`, `candidate_4threads_checkpoint.json`
  - `stage2b/` & `stage2b1/`: benchmark OpenVINO terisolasi & investigasi FP16 vs FP32
  - `stage2b2/`: `backup_before_stage2b2/`, `ov_venv_before.txt`, `ov_venv_after.txt`
  - `det001_layer1/`: `det001_layer1_raw.csv`, `det001_layer1_summary.json` (30 negatif sintetis)
  - `det001_layer2a/`: `sample_manifest.json`, `det001_layer2a_raw.csv`, `det001_layer2a_summary.json` (150 `WIDER FACE val`)
  - `stage3a/`: `backup_before_stage3a/`
  - `stage3b/`: `stage3b_synthetic_raw.csv` (`6d7b99ec...53e1a`), `stage3b_synthetic_summary.json` (`7519cc03...41a8f`), `eval.log`
  - `stage3b_pipeline/`: `stage3b_pipeline_summary.json` (`84356708...bb80a`), `stage3b_pipeline_tracks_raw.csv` (`99826558...ab0c61`), `stage3b_pipeline_telemetry_v2.csv` (`ef946e48...1cd3b`), `eval.log`
- **Bukti live webcam di `C:\Users\MAHTUM\Downloads\` (utuh, read-only)**:
  - Tahap 1 / Opt 1 / 2A: `lab-telemetry (2).csv` s.d. `(14).csv`
  - Tahap 2B.2: `lab-telemetry-v2.csv` s.d. `(6).csv`
  - Tahap 3B & Retest: `lab-telemetry-v2 (7).csv` s.d. `(15).csv`
- **Screenshot lifecycle Tahap 3B**: `C:\Users\MAHTUM\OneDrive\Pictures\Screenshots\Screenshot 2026-12-08 {201051,201154,201251,201451,201517}.png`.

---

## 5. Rancangan Tahap 4 — Stabilitas, Soak Test, & Ketahanan Laboratorium Anonim (**BELUM DIMULAI — Menunggu ACC**)
Dalam ruang lingkup laboratorium lokal anonim (tanpa biometrik/ArcFace/presensi):
1. **Tahap 4A — Soak Test Jangka Menengah (15–30 menit) & Pemantauan Drift Resource**:
   - Uji stabilitas memori (`rss_mb` slope / kebocoran RAM), kestabilan `preview_fps`, `ai_fps`, `detection_ms`, `tracking_ms`, dan jumlah gap >300 ms pada `ONNX Runtime CPU 2t FP32` serta `OpenVINO GPU FP32`.
   - Verifikasi tidak ada pertumbuhan memori tak terkendali pada `deque(maxlen=1800)`, buffer MJPEG, maupun state Kalman tracker.
2. **Tahap 4B — Uji Ketahanan & Pemulihan Gangguan (Fault Injection / Lifecycle Stress)**:
   - Uji otomatis & terkendali untuk: start/stop berulang (10+ siklus), perpindahan mode cepat berulang, perpindahan backend berulang (CPU ↔ GPU), simulasi putus/timeout kamera (`stop_pending` & recovery), dan pelepasan resource bersih saat shutdown.
3. **Tahap 4C — Uji Tracking Aktif Terkendali pada Webcam (Opsional dengan ACC Pengguna)**:
   - Skenario singkat anonim di depan kamera (1 objek bergerak perlahan, keluar-masuk frame untuk uji expiry nyata, dan oklusi singkat dengan objek non-wajah seperti tangan/buku) tanpa menyimpan foto/video/descriptor, khusus untuk menutup item `NOT TESTED` pada tracking aktif webcam.
4. **Tahap 4D — Audit Final Dokumentasi & Paket Serah-Terima Source-Only**:
   - Verifikasi kelengkapan `THIRD_PARTY_NOTICES.md`, `API_CONTRACT.md`, `MODEL_SOURCES.md`, dan kesiapan artefak penelitian tanpa bobot model maupun data pribadi di Git.
