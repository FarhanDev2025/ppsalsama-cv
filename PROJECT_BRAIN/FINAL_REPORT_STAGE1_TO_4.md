# Laporan Akhir Proyek — Laboratorium Computer Vision Anonim (Tahap 1 s.d. Tahap 4)

Tanggal finalisasi: 9 Desember 2026  
Versi deliverable: `0.2.0` (source-only handover)  
Ruang lingkup: Laboratorium lokal anonim — kamera USB `1920 × 1080`, deteksi wajah `YOLOv8n-face` (`input 640`, `conf 0.4`, `nms_iou 0.45`), pelacakan anonim `Deep SORT` mode `spatial_temporal` (Kalman Filter + IoU, tanpa deskriptor wajah dan tanpa pencocokan identitas), kualitas gambar deskriptif, API lokal (`127.0.0.1:8765`), serta rangkaian evaluasi performa & ketahanan.

---

## 1. Ringkasan Eksekutif & Status Setiap Tahap
Seluruh pengembangan dilaksanakan secara bertahap dengan disiplin: satu tahap → uji terukur → perbaiki → catat bukti → ACC pengguna sebelum lanjut. Tidak ada manipulasi hasil atau pelonggaran ambang kelulusan.

| Tahap | Fokus Utama | Hasil Aktual Terverifikasi | Status Resmi |
|---|---|---|---|
| **Tahap 1 + Optimasi 1 (`PERF-002`)** | Telemetry deteksi 18 kolom (`CSV v1`), Decoupled Preview + MJPEG, Dual-Mode Processing | Monitoring **15,98 FPS** backend / **17,2 FPS** browser; Lab aktif **15,97 FPS** backend / **16,3 FPS** browser (5,05× vs baseline, `0` gap >300 ms); Dual-Mode hemat **−64,11% CPU** & **−20,57% RAM** | **`FINAL / PASS`** (performa preview & fungsi kamera) |
| **Tahap 2A (`PERF-001`)** | Benchmark CPU threading offline (3 putaran) & live simetris 3-vs-3 (`2t` vs `4t`) | Default resmi ditetapkan **`ONNX Runtime CPU 2 threads FP32`** (`intra_op=2, inter_op=1`): mean unik **189,00 ms**, P95 **256,56 ms**, est. **5,07 AI FPS**, CPU **244,47%** (hemat −42,29% CPU & 1,68× lebih efisien vs 4t) | **`FINAL / PASS`** (benchmark & pemilihan konfigurasi) |
| **Tahap 2B (`PERF-003`)** | Investigasi OpenVINO FP16 vs FP32 (`2B.1`) + integrasi opsional `OpenVINO GPU FP32` & `CSV v2` (`2B.2`) + live 3-vs-3 | `OpenVINO GPU FP32` (`['GPU.0']`, `FP32`, `work/openvino-bench-venv`) mencapai **15,29 AI FPS (2,98×)**, mean **51,74 ms (−73,37%)**, CPU **154,31% (−39,70%)**, RAM **303,30 MiB (+99,68 MiB)**, `0` fallback | **`FINAL / PASS`** (benchmark performa runtime) |
| **Evaluasi `DET-001`** | Lapis 1 (30 negatif sintetis 1080p) + Lapis 2A (150 `WIDER FACE val`, 604 GT valid, `seed=20261208`) | **7/7 gerbang PASS**: Lapis 1 `0` FP; Lapis 2A (`IoU ≥ 0,50`) Precision **96,43%**, Recall **75,99%**, F1 **85,00%**, Mean IoU **81,60%**; konsistensi CPU vs GPU **100%** count match, Mean Box IoU **0,999999**, `max|Δconf|=2e-6` | **`FINAL / PASS`** (cakupan laboratorium Lapis 1 + 2A) |
| **Tahap 3 (3A & 3B, `CV-002`)** | Integrasi `Deep SORT` anonim `spatial_temporal` (tanpa deskriptor wajah), evaluasi tracker sintetis (`6/6`), integrasi pipeline `Engine` sintetis aktif (`9/9`), benchmark live 3-vs-3 + retest `(14)` & `(15)` | Tracker sintetis **6/6 PASS** (`P95 = 1,3877 ms`); Pipeline `Engine` aktif **9/9 PASS** (`P95 = 4,3781 ms`); Live CPU **5,17 AI FPS** vs GPU **15,75 AI FPS** (3,05×, `0` fallback); Retest Monitoring `(14)` **15,94 FPS** (`86,38 s`, `0` gap) & CPU `(15)` **15,92 FPS** (`0` gap, `max dt = 86,93 ms`) | **`FINAL / PASS`** (cakupan laboratorium teruji) |
| **Tahap 4A (`SOAK-001`)** | Soak test 3×15 menit lossless (`monitoring_15m`, `cpu_15m`, `gpu_15m`; **44.164 baris**, `0` buffer wrap, `0` error, `0` fallback) | **6/8 kriteria `PASS` penuh** (`S1,S2,S3,S5,S7,S8`). `gpu_15m`: **15,88 AI FPS** (`0` gap, datar mnt 1→15, PASS S4). **`S4` `FAIL` pada `cpu_15m`** (`3,4524 < 4,5 AI FPS` meski datar mnt 1→15). **`S6` deviasi ketat `|ΔRAM| > 50 MiB`** ke arah penurunan pada Monitoring (`−94,78 MiB`) & GPU (`−62,54 MiB`) — **0 memory leak** | **`FINAL / PARTIAL`** (diterima objektif tanpa ubah target) |
| **Tahap 4B** | Uji ketahanan & pemulihan gangguan (`R1`–`R6`): 10× start/stop, 10× mode switch, 3×2 switch nyata CPU↔GPU + `409`, fault injection kamera/GPU/tracker, shutdown `lifespan` | **6/6 kriteria `R1`–`R6` `PASS`**, **40/40 automated regression tests `PASS`** pada `.venv` utama & `work/openvino-bench-venv` | **`FINAL / PASS`** (cakupan otomatis & simulasi) |
| **Tahap 4C** | Validasi tracking anonim aktif live pada webcam (`cpu_4c` vs `gpu_4c`, objek uji sintetis nonbiometrik `face_count = 1`) | Overhead tracking aktif live **`≤ 10 ms` (`C4 PASS`)**: CPU P95 **`4,91 ms`** (`n=485`) & GPU P95 **`5,50 ms`** (`n=1.621`), `0` duplikasi, `0` gap, `0` fallback. **GPU (`13,67 AI FPS`, 4,25× CPU, CPU −31,1%)**: track `"1"` utuh **89,30 dtk** (`0` ID switch) + 2 expiry bersih (`"2"`, `"3"`). **CPU (`3,21 AI FPS`)**: gerak memicu *ID switching* (`C2` terbatas). `C6` **`PARTIAL`** (tanpa mode-switch di dalam sesi 4C) | **`FINAL / PARTIAL`** (diterima objektif dengan keterbatasan `C2` CPU & `C6`) |
| **Tahap 4D** | Audit final kode, lisensi, regresi 40/40 pada kedua venv, laporan akhir, panduan operasional, checkpoint final, dan paket ZIP source-only | Seluruh audit & paket serah-terima selesai terverifikasi | **`FINAL / PASS`** |

---

## 2. Konfigurasi Resmi & Lingkungan Perangkat Keras/Lunak
- **Perangkat pengujian**: `Intel(R) Core(TM) i3-N305` (8c/8t), iGPU `Intel(R) UHD Graphics` (driver `31.0.101.5081`), RAM 7,68 GB, Windows 10/11 (`10.0.26300`), Python `3.11.9`.
- **Model terkunci**: `models/yolov8n-face-lindevs.onnx` (`SHA-256: 8d0bfb0c3383c5bd7a78dd24ef79a21e2aa456619b6ab5e53867092d1c7dc414`), static FP32 `[1,3,640,640] → [1,5,8400]`, `conf = 0.4`, `nms_iou = 0.45`.
- **Runtime resmi & opsional**:
  - Default & fallback: **`ONNX Runtime CPU 2 threads FP32`** (`intra_op=2, inter_op=1`, `.venv` utama — `pip freeze` SHA-256 `029b056b58c8c4b7f63daffda9b1a4cc52019ae5cb748e8b756f5fa668735df3`).
  - Akselerasi opsional terverifikasi: **`OpenVINO GPU FP32`** (`openvino 2026.5.0`, terisolasi di `work/openvino-bench-venv`).
- **Tracker anonim**: `deep-sort-realtime 1.3.2` (MIT), mode **`spatial_temporal`** (`max_age=15, n_init=3, nn_budget=30, max_iou_distance=0.7`), `face_descriptors_used = false`, `identity_matching = false`.
- **Lisensi tercatat**: metadata ONNX bobot mencantumkan **AGPL-3.0** (`licenses/Ultralytics-AGPL-3.0.txt`), sedangkan repositori penerbit mencantumkan **MIT** (`licenses/Lindevs-MIT.txt`); keduanya didokumentasikan terpisah pada `THIRD_PARTY_NOTICES.md`. Paket ZIP source-only **tidak memuat bobot model**.

---

## 3. Indeks Checksum Bukti Utama (Tahap 1–4)
| Artefak / Kategori | Lokasi | SHA-256 |
|---|---|---|
| Model YOLOv8n-face | `models/yolov8n-face-lindevs.onnx` | `8d0bfb0c3383c5bd7a78dd24ef79a21e2aa456619b6ab5e53867092d1c7dc414` |
| Freeze `.venv` utama | (terverifikasi dinamis) | `029b056b58c8c4b7f63daffda9b1a4cc52019ae5cb748e8b756f5fa668735df3` |
| Tahap 3B tracker sintetis CSV | `PROJECT_BRAIN/benchmarks/stage3b/stage3b_synthetic_raw.csv` | `6d7b99ec6b47a2f32db36a5e255413950b974cc9337d5788b44acfc386d53e1a` |
| Tahap 3B tracker sintetis JSON | `PROJECT_BRAIN/benchmarks/stage3b/stage3b_synthetic_summary.json` | `7519cc03f5382a922b0085159fe4013dc1746b4e721af89f935e631937e41a8f` |
| Tahap 3B pipeline sintetis JSON | `PROJECT_BRAIN/benchmarks/stage3b_pipeline/stage3b_pipeline_summary.json` | `84356708363ea4414d5ef1bdadfb2e77ab72040eb1207a9be8356d8b2f2bb80a` |
| Tahap 4A soak Monitoring 15m | `PROJECT_BRAIN/benchmarks/stage4a/soak_monitoring_15m_20261209_031627.csv` | `da2aab3ed5b551b3f98497bd6f1bcc945aa774a82a23986e1f92eacd5101c173` |
| Tahap 4A soak CPU 15m | `PROJECT_BRAIN/benchmarks/stage4a/soak_cpu_15m_20261209_041934.csv` | `20128bf39e39b90e868a22561481ad1529d5f545eb8cf7b32346f24839c2d12d` |
| Tahap 4A soak GPU 15m | `PROJECT_BRAIN/benchmarks/stage4a/soak_gpu_15m_20261209_044246.csv` | `19718f32cd78084a15fe7ad47c26e0af79084164185d9b3e3f89590e6c8011e1` |
| Tahap 4B resilience JSON | `PROJECT_BRAIN/benchmarks/stage4b/stage4b_resilience_summary.json` | `e38c61554cc48f81f984e0f6fd270839cd30bbe2cb10353e8abebc8aadb7d660` |
| Tahap 4C live CPU aktif CSV | `PROJECT_BRAIN/benchmarks/stage4c/stage4c_cpu_4c_20261209_052047.csv` | `29b1127553706e00ca0533657d7449fe63ff0fb5693a8455d1d24899409efc05` |
| Tahap 4C live GPU aktif CSV | `PROJECT_BRAIN/benchmarks/stage4c/stage4c_gpu_4c_20261209_053004.csv` | `107f723ed1740b96305f81ad402876a4a7d93469dddaecc5747a0ed080797adb` |

---

## 4. Keterbatasan Penelitian yang Dipertahankan Secara Eksplisit
1. **Ruang lingkup anonim**: tidak ada implementasi ArcFace, pengenalan identitas, gallery embedding, registrasi biometrik, presensi pendidikan, maupun koneksi PostgreSQL 18.
2. **Domain evaluasi deteksi (`DET-001`)**: evaluasi positif menggunakan 150 gambar `WIDER FACE val` (bukan rekaman ruangan pesantren), dengan keterbatasan Recall ~71,7–71,9% pada oklusi/pose ekstrem dan multi-wajah padat.
3. **Keterbatasan tracking spasial-temporal**: tanpa deskriptor wajah, *ID switching* dapat terjadi saat pergerakan pada AI FPS rendah (terbukti pada `cpu_4c` `3,21 AI FPS`, sedangkan pada `gpu_4c` `13,67 AI FPS` track bertahan 89,30 dtk dengan `0` ID switch) atau pada persilangan non-linear multi-orang nyata. Uji multi-orang nyata di lapangan masih `NOT TESTED`.
4. **Throughput CPU berkelanjutan (`SOAK-001`)**: pada soak 15 menit, `cpu_15m` berjalan datar stabil namun pada `3,4524 AI FPS` (< target `4,5 FPS`), sementara `gpu_15m` konsisten `15,8807 AI FPS` (4,60×).
5. **Catatan historis & pengujian parsial**: gangguan preview historis `351,219 ms` pada Tahap 3B CPU R3 `(12)` dipertahankan; uji fisik start/stop berulang webcam (4B) dan mode-switch di dalam sesi 4C (`C6`) dicatat apa adanya tanpa dipaksakan PASS.
