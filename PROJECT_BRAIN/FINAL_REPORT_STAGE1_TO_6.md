# Laporan Akhir Audit & Finalisasi — Laboratorium Computer Vision Anonim (Tahap 1 s.d. Tahap 6)

Tanggal audit penelitian (Tahap 1–6): **8–9 Desember 2026**  
Tanggal finalisasi & koreksi dokumentasi (`D060`): **18 Desember 2026**  
Versi arsip rilis: **`0.3.1`** *(metadata paket Python internal & FastAPI OpenAPI tetap `0.2.0` tanpa mengubah kode produksi sejak `D051`)*

---

## 1. Ringkasan Eksekutif & Batas Ruang Lingkup Penelitian
Sistem yang diselesaikan dan diaudit adalah **Laboratorium Computer Vision Anonim Lokal** (`127.0.0.1:8765`, satu proses/worker) untuk akuisisi kamera USB (`1920 × 1080`), deteksi wajah anonim `YOLOv8n-face` (`input = 640`, `conf = 0,4`, `nms_iou = 0,45`), pelacakan anonim `Deep SORT` mode `spatial_temporal` (`max_age = 15, n_init = 3, nn_budget = 30, max_iou_distance = 0,7`), kualitas gambar deskriptif (`thresholds: "NOT CALIBRATED"`), API & dashboard lokal, serta validasi teknis terisolasi komponen lanjutan (`ArcFace` `w600k_mbf.onnx` & *facial landmark* `landmarks-regression-retail-0009`).

**Catatan konvensi satuan & ruang lingkup**:
- Kolom `rss_mb` pada CSV telemetry v1/v2 serta laporan memori proses menggunakan **binary MiB** (`psutil.Process().memory_info().rss / 1024²`). CPU proses adalah metrik `psutil` yang dapat melebihi `100%` pada multi-core (`8` logical processors pada `Intel Core i3-N305`).
- Proyek ini **bukan** modul presensi siap pakai dan **tidak** melakukan pengenalan identitas personal, registrasi biometrik, gallery embedding, maupun koneksi ke PostgreSQL 18.
- Simulasi skala piksel pada kanvas `1920 × 1080` (`Q5E-3`) **bukan** pengukuran jarak fisik kamera USB nyata.
- Ukuran input tensor model (`48 × 48` landmark, `112 × 112` ArcFace, `640 × 640` YOLOv8) **bukan** ambang kualitas gambar tervalidasi.

---

## 2. Tabel Kelulusan Seluruh Tahap (`Tahap 1` s.d. `Tahap 6`, `D001–D060`)

| Tahap / Kode | Ruang Lingkup Uji | Bukti & Ringkasan Hasil Aktual Terverifikasi | Status Resmi |
|---|---|---|---|
| **Tahap 1 + Optimasi 1 (`PERF-002`)** | Telemetry 18 kolom (`CSV v1`), Decoupled Preview + MJPEG, Dual-Mode | Monitoring **15,98 FPS** backend / **17,2 FPS** browser; Lab aktif **15,97 FPS** backend / **16,3 FPS** browser (`5,05×`, `0` gap >300 ms); Dual-Mode hemat **−64,11% CPU** & **−20,57% RAM** | **`FINAL / PASS`** |
| **Tahap 2A (`PERF-001`)** | CPU threading offline & live simetris 3-vs-3 (`2t` vs `4t`) | Default resmi **`ONNX Runtime CPU 2t FP32`** (`intra_op=2, inter_op=1`): mean unik **189,00 ms**, P95 **256,56 ms**, est. **5,0671 AI FPS**, preview **15,9258 FPS**, CPU **244,47%** (hemat −42,29% CPU & 1,68× efisien vs `4t`) | **`FINAL / PASS`** |
| **Tahap 2B (`PERF-003`)** | Investigasi OpenVINO FP16 vs FP32 (`2B.1`) + integrasi opsional `OpenVINO GPU FP32` & `CSV v2` (`2B.2`) + live 3-vs-3 | `OpenVINO GPU FP32` (`['GPU.0']`, `work/openvino-bench-venv`) mencapai **15,2896 AI FPS (2,98×)**, `det_uniq` mean **51,74 ms (−73,37%)**, P95 **68,00 ms**, CPU **154,31% (−39,70%)**, RAM **303,30 MiB (+99,68 MiB)**, `0` fallback | **`FINAL / PASS`** |
| **Evaluasi `DET-001`** | Lapis 1 (`30` negatif sintetis `1080p`) + Lapis 2A (`150` `WIDER FACE val`, `604` GT valid, `seed=20261208`) | **7/7 gerbang PASS**: Lapis 1 `0` FP; Lapis 2A (`IoU ≥ 0,50`) Precision **96,43%**, Recall **75,99%**, F1 **85,00%**, Mean IoU **81,60%**; CPU vs GPU **100%** count match, Mean Box IoU **0,999999** | **`FINAL / PASS`** *(cakupan lab)* |
| **Tahap 3 (3A & 3B, `CV-002`)** | Deep SORT anonim `spatial_temporal`, tracker sintetis (`6/6`), pipeline `Engine` aktif (`9/9`), live 3-vs-3 + retest `(14)/(15)` | Tracker sintetis **6/6 PASS** (`P95 = 1,3877 ms`); Engine aktif **9/9 PASS** (`P95 = 4,3781 ms`); Live CPU **5,1664** vs GPU **15,7477 AI FPS**; Retest `(14)` **15,94 FPS** (`0` gap) & `(15)` **15,92 FPS** (`0` gap). *(Catatan historis 1 gap `351,219 ms` pada CPU R3 `(12)` dipertahankan.)* | **`FINAL / PASS`** *(cakupan teruji)* |
| **Tahap 4A (`SOAK-001`)** | Soak test 3×15 menit lossless (`monitoring_15m`, `cpu_15m`, `gpu_15m`; `44.164` baris, `0` wrap) | **6/8 PASS**: `gpu_15m` **15,8807 AI FPS** (`det_uniq 50,48 ms`, CPU `177,61%`, RAM `231,45 MiB`, `0` gap). **`S4 FAIL` pada `cpu_15m`** (`3,4524 < 4,5 AI FPS`; `det_uniq 288,50 ms`, CPU `287,83%`, RAM `193,36 MiB`, `1` gap `423,48 ms`). **`S6` deviasi `\|ΔRAM\| > 50 MiB`** ke arah penurunan pada Monitoring (`−94,78 MiB`, mean `148,26 MiB`) & GPU (`−62,54 MiB`), `0` memory leak | **`FINAL / PARTIAL`** *(termasuk **`FAIL`** target `S4` CPU)* |
| **Tahap 4B** | Ketahanan & pemulihan gangguan (`R1`–`R6`): 10× start/stop, 10× mode switch, 3×2 CPU↔GPU + `409`, fault injection, shutdown `lifespan` | **6/6 `R1`–`R6` PASS**, 40/40 regresi PASS pada kedua venv. *(Uji fisik start/stop webcam berulang: **`NOT TESTED / NOT RUN`**.)* | **`FINAL / PASS`** *(otomatis & simulasi)* |
| **Tahap 4C** | Tracking aktif live webcam (`cpu_4c` vs `gpu_4c`, objek sintetis nonbiometrik `face_count=1`) | P95 tracking aktif `4,9076 ms` (CPU) & `5,4968 ms` (GPU), `0` duplikasi, `0` gap. GPU **13,6737 AI FPS** track `"1"` utuh **89,30 dtk** (`0` switch). **CPU `3,2147 AI FPS`** memicu *ID switching* (`C2` terbatas); `C6` **`PARTIAL`** | **`FINAL / PARTIAL`** |
| **Tahap 4D** | Audit final Tahap 1–4, regresi 40/40, laporan v0.2.0 & ZIP source-only | Seluruh artefak & serah-terima v0.2.0 selesai | **`FINAL / PASS`** |
| **Tahap 5A** | Uji sukarela live 1 wajah peneliti (`V1`–`V6` CPU vs GPU, anonim tanpa pencocokan identitas) | GPU **14,2967 AI FPS (4,42×)**, `det_active 54,25 ms`, CPU `195,01%` (−34,18%), `0` gap, P95 `5,0615 ms`, V6 reset PASS. Keterbatasan: CPU **3,2356 AI FPS** (`det_active 295,89 ms`, CPU `296,28%`), 1 gap `379,039 ms`, transisi ID saat *re-entry* (`"3"→"6"` CPU, `"2"→"3"` GPU), `V4` oklusi tanpa event marker | **`FINAL / PARTIAL`** |
| **Tahap 5B (`D049`)** | Audit & benchmark terisolasi ArcFace `w600k_mbf.onnx` (`[1,3,112,112]→[1,512]`, `ORT CPU` vs `OV GPU`) | **5/6 gerbang PASS**: CPU mean **`21,4686 ms`** (P95 `31,9127 ms`), GPU mean **`7,1143 ms`** (P95 `8,4344 ms`, **3,02×**, −66,86%), cosine `1,000000`. **`A5 FAIL`**: co-residency **dual-GPU (`YOLOv8` + `w600k_mbf` di `GPU.0`) memicu crash `0xC0000005`** | **`FINAL / PARTIAL`** *(termasuk **`FAIL`** dual-GPU)* |
| **Tahap 5B.1 (`D050`)** | Co-residency hybrid offline (`Pola A` `dual_runtime_hybrid` vs `Pola B` `single_runtime_hetero_hybrid`) | **Pola B (`YOLOv8 GPU + w600k_mbf CPU 2t` dalam 1 `ov.Core`) `3/3 PASS`** (`65,8057 ms` / P95 `71,129 ms`, CPU `128,46%`, peak RSS mean `279,49 → after_close 180,66 MiB`). Pola A sensitif urutan import DLL | **`FINAL / PASS`** *(terisolasi)* |
| **Tahap 5B.2 (`D051–D052`)** | Panel validasi 3 komponen (`GET /api/validation-summary`) & self-test terisolasi (`POST /api/arcface/isolated-test`) | Pengujian manual dashboard PASS (`CPU mean 25,1598 ms` / P95 `35,7638 ms` / load RSS `72,27 MiB` vs `GPU mean 6,9169 ms` / P95 `7,5563 ms` / load RSS `296,92 MiB`, **3,64×**, −72,51%, `0` fallback); `42/42` automated tests PASS | **`FINAL / PASS`** *(inferensi terisolasi)* |
| **Tahap 5C (`D054`)** | Validasi terisolasi *facial landmark* `landmarks-regression-retail-0009` (`[1,3,48,48]→[1,10,1,1]`, Apache-2.0) | **6/6 `L1`–`L6` PASS**: CPU `0,9618 ms` (P95 `1,6310 ms`) lebih cepat drpd GPU `1,3830 ms` (P95 `2,6308 ms`); `30/30` crop frontal `S2` valid secara anatomis & affine `112×112` (tanpa ke ArcFace); Pola B co-residency `YOLOv8 GPU + Landmark CPU` **`3/3 PASS`** (`35,218 ms`, `+15,08 MiB` di atas YOLOv8) | **`FINAL / PASS`** *(terisolasi)* |
| **Tahap 5D (`D056`)** | Investigasi keterbatasan tracking anonim (Bagian A offline GT `T5D-1`–`T5D-6`; Bagian B live ditunda) | Bagian A **6/6 `K5D-1`–`K5D-6` PASS**: `4/4` oklusi `3–14` frame jaga ID `"1"`, memetakan ambang *re-entry* `Δx=200 px`, *flicker* ID burn `n_init=3`, asimetri `max_age=15` (`1,5 s` CPU vs GPU), `5/5` persilangan 2–3 objek GT (`P95 = 1,9967 ms`). **Bagian B live *event-marked*: `NOT TESTED / NOT RUN`** | Bagian A **`FINAL / PASS`**; Bagian B **`NOT TESTED`** |
| **Tahap 5E (`D058`)** | Evaluasi kualitas gambar & skala piksel (Bagian A offline 30 `S2`, `540` inferensi; Bagian B fisik 1–3 m ditunda) | Bagian A: `K5E-1/2/3/5/6 PASS`, `K5E-4 PARTIAL` (blur `100%→80%` di `L=2,66`, gain `B=49,73..162,49` `100%`, kanvas `1080p` `140–300 px` `100%`, `90 px` `93,33%`, `60 px` `76,67%`, `36 px` `6,67%`). **Bagian B jarak fisik webcam `1–3 m`: `NOT TESTED / NOT RUN`** | **`FINAL / PARTIAL`** |
| **Tahap 6 (`D059`)** | Finalisasi laboratorium v0.3.0 & audit Tahap 1–6 | Laporan Tahap 1–6, `42/42` automated tests PASS di kedua venv, ZIP `v0.3.0` | **`FINAL / PASS`** |
| **Koreksi `D060` (`v0.3.1`)** | Audit konsistensi dokumen-kode, koreksi diskrépansi (angka `5B` vs `5B.2`, README, Blueprint, Hardware, Progress, Checklist, hash penuh 64-char), regresi & validasi sistem non-kamera, paket `v0.3.1` | Seluruh inkonsistensi teridentifikasi dikoreksi; uji otomatis + validasi modul/konfigurasi/API/dokumen/kemasan **`PASS`**; uji kamera fisik ditandai **`NOT RUN`** (+ checklist manual); paket `v0.3.1` terverifikasi | **`FINAL / PASS`** *(cakupan non-kamera; uji kamera **`NOT RUN`**)* |

**Daftar item berstatus `NOT TESTED` / `NOT RUN` (di luar deliverable saat ini)**:
- Pengujian webcam fisik berulang start/stop (Bagian fisik 4B), *mode switch* di dalam sesi 4C (`C6`), uji *live event-marked* oklusi/re-entry (5D Bagian B), pengukuran jarak fisik nyata `1 m / 2 m / 3 m` kamera USB 1080p (5E Bagian B), uji multi-orang nyata di ruangan pesantren (`5/10/15/20` orang), validasi *NME* piksel & pose ekstrem *facial landmark*, serta seluruh rantai pengenalan identitas biometrik (`ArcFace` FAR/FRR, gallery embedding, registrasi biometrik, presensi, PostgreSQL 18).

---

## 3. Rekap Teknis Lima Area Komponen
1. **`YOLOv8n-face` (`models/yolov8n-face-lindevs.onnx`)**: terverifikasi provenance/SHA-256 (`8d0bfb0c...c414`), `DET-001` 7/7 PASS (`0` FP negatif, F1 `85,00%` `WIDER FACE val`), soak 15m GPU `15,8807 AI FPS` (`0` gap) vs CPU `3,4524 AI FPS`, konsistensi box CPU vs GPU (`IoU 0,999999`), serta kurva sensitivitas kualitas offline `Q5E-1..3` (`thresholds` tetap `"NOT CALIBRATED"`).
2. **`Deep SORT` Anonim (`deep-sort-realtime 1.3.2`, `spatial_temporal`)**: terintegrasi aktif di `cv_lab/`, ID sementara per `observation.session`, `0` deskriptor wajah/identitas, P95 latency `< 5,5 ms` di semua skenario uji, lulus `6/6` sintetis & `9/9` pipeline & `T5D-1..T5D-6` (`P95 = 1,9967 ms`). Keterbatasan *tentative ID burn* (`n_init=3`), *re-entry* cepat (`Δx ≥ 200 px`), dan asimetri `max_age=15` (GPU `~1,05 s` vs CPU `~4,63 s`) terpetakan secara kuantitatif tanpa mengubah parameter produksi.
3. **`ArcFace` (`w600k_mbf.onnx` — Di Luar `cv_lab/` Live Camera)**: terbukti inferensi terisolasi pada dua pengujian terpisah:
   - **Benchmark subproses Tahap 5B (`stage5b_arcface_summary.json`, 150 sampel/backend)**: `ORT CPU 2t FP32` mean **`21,4686 ms`** (`P95 31,9127 ms`) vs `OpenVINO GPU FP32` mean **`7,1143 ms`** (`P95 8,4344 ms`, **`3,02×`**, −66,86%), output `[1,512]` finite & konsisten (`cosine = 1,0`).
   - **Uji mandiri manual dashboard Tahap 5B.2 (`manual_dashboard_arcface_results.json`, `POST /api/arcface/isolated-test`)**: `onnxruntime_cpu` mean **`25,1598 ms`** (`P95 35,7638 ms`, load RSS `72,27 MiB`) vs `openvino_gpu_fp32` mean **`6,9169 ms`** (`P95 7,5563 ms`, load RSS `296,92 MiB`, **`3,64×`**, −72,51%).
   Belum terintegrasi ke pipeline kamera (`arcface = "NOT IMPLEMENTED"`) dan belum ada uji FAR/FRR atau tata kelola data biometrik UU PDP.
4. **`Facial Landmark` (`landmarks-regression-retail-0009` — Terisolasi)**: model Apache-2.0 ringan (`[1,3,48,48]→[1,10,1,1]`), inferensi tercepat pada **CPU 2t FP32** (`0,9618 ms` mean / P95 `1,6310 ms`, vs GPU `1,3830 ms` / P95 `2,6308 ms`), lulus `30/30` urutan anatomis frontal & affine `112×112` pada `S2` (tanpa diteruskan ke ArcFace), belum dipasang ke `cv_lab/` maupun diuji pada pose ekstrem.
5. **Kompatibilitas Hybrid (`5B`, `5B.1`, `5C`) & Kualitas Citra (`5E`)**: memuat dua model pada `OpenVINO GPU FP32` sekaligus memicu crash **`0xC0000005`** (`5B`); mencampur dua runtime (`ORT + OpenVINO`) sensitif DLL (`Pola A`). Konfigurasi **`single_runtime_hetero_hybrid` (Pola B: `YOLOv8 GPU FP32` + model ringan `CPU 2t FP32` dalam 1 `ov.Core`)** terbukti stabil **`3/3 PASS`** baik bersama `w600k_mbf` (`65,8057 ms`, peak `279,49 MiB`) maupun `landmarks-regression-retail-0009` (`35,218 ms`, `+15,08 MiB`, peak `315,95 MiB`).

---

## 4. Pemisahan Kemampuan: Terintegrasi vs Terisolasi vs Belum Diimplementasikan

### A. Terintegrasi & Berfungsi di Sistem Live (`cv_lab/`)
- Kontrol kamera USB (`1920 × 1080` target), start/stop aman dengan proteksi `stop_pending` (`HTTP 409`), single-worker loopback `127.0.0.1:8765`, CSRF session token `X-Lab-Token`.
- Dual-Mode Processing (`monitoring` 0% AI/tracking vs `lab_active` asinkron latest-frame) dan Decoupled Preview (`GET /api/preview.jpg` & `GET /api/preview.mjpg`).
- Pemilihan backend runtime (`ONNX Runtime CPU 2t FP32` default & fallback eksplisit; `OpenVINO GPU FP32` opsional di `work/openvino-bench-venv`) dengan proteksi tolak ganti backend saat kamera `running` (`409`).
- Deteksi wajah anonim `YOLOv8n-face`, tracking anonim `Deep SORT spatial_temporal` (reset otomatis saat ganti mode/backend/stop/error), serta pengukuran deskriptif kualitas citra `quality()` (`thresholds = "NOT CALIBRATED"`).
- Telemetry JSON (`GET /api/status`), export `GET /api/benchmark.csv` (`v1` 18 kolom & `v2` 26 kolom), panel validasi tiga komponen (`GET /api/validation-summary`), serta UI kontrol pada `cv_lab/static/index.html`.

### B. Pengujian Teknis Terisolasi (Di Luar Pipeline Kamera Live)
- Self-test ArcFace berbasis subproses (`POST /api/arcface/isolated-test`) hanya untuk tensor sintetis `[1,3,112,112]` nonbiometrik saat kamera `stopped`.
- Evaluasi standalone & Pola B `w600k_mbf.onnx`, `landmarks-regression-retail-0009`, tracking offline GT (`T5D-1..T5D-6`), serta kualitas citra offline (`Q5E-1..Q5E-3`) via skrip di `scripts/`.

### C. Belum Diimplementasikan (`NOT IMPLEMENTED` / `NOT TESTED` / `NOT RUN`)
- Pengenalan identitas wajah / pencocokan nama atau ID santri permanen (`person_id` tidak ada).
- Registrasi biometrik 5 pose, gallery embedding, pencocokan vektor wajah, maupun evaluasi FAR/FRR/ROC ArcFace.
- Integrasi *facial landmark* atau `ArcFace` ke pipeline kamera langsung `cv_lab/`.
- Kalibrasi ambang penerimaan kualitas produksi (`thresholds` tetap `"NOT CALIBRATED"`), deteksi head-pose/oklusi eksplisit, serta pengukuran jarak fisik kamera USB `1–3 m` (5E Bagian B).
- Uji *live event-marked* (5D Bagian B), uji multi-orang lapangan pesantren (`5/10/15/20`), modul presensi pendidikan, dan koneksi database PostgreSQL 18.

---

## 5. Indeks Checksum SHA-256 Penuh Bukti Utama (`D001–D060`)

| Kategori / Artefak | Lokasi | Ukuran (B) | SHA-256 Penuh (64 hex) |
|---|---|---:|---|
| Model `YOLOv8n-face` | `models/yolov8n-face-lindevs.onnx` | `12.250.955` | `8d0bfb0c3383c5bd7a78dd24ef79a21e2aa456619b6ab5e53867092d1c7dc414` |
| Freeze `.venv` utama (`pip check` bersih) | *(lingkungan lokal)* | — | `029b056b58c8c4b7f63daffda9b1a4cc52019ae5cb748e8b756f5fa668735df3` |
| `w600k_mbf.onnx` *(eksternal `work/`)* | `work/eval_models/arcface/w600k_mbf.onnx` | `13.616.099` | `9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f` |
| `landmarks-regression-retail-0009.xml` *(eksternal)* | `work/eval_models/landmark/landmarks-regression-retail-0009.xml` | `51.883` | `4664b6785c1454c25483d008a6a542bd95aec4f7d6269106b351b31999979600` |
| `landmarks-regression-retail-0009.bin` *(eksternal)* | `work/eval_models/landmark/landmarks-regression-retail-0009.bin` | `762.464` | `0700711ab6d1a738cc16fafda2b040de8e9e0cc8b13430ee3ddd6abbe8c81969` |
| `DET-001` Lapis 1 | `PROJECT_BRAIN/benchmarks/det001_layer1/det001_layer1_summary.json` | `5.658` | `62175aec191f76b40e5d5273d6f81f69e702fb6e993ddc17cba39cc2559deaae` |
| `DET-001` Lapis 2A | `PROJECT_BRAIN/benchmarks/det001_layer2a/det001_layer2a_summary.json` | `11.598` | `396aa732c861b88805a9b4aed0d623e2d84b60e9ba75defdd298fa08cd0da9bc` |
| Tahap 3B tracker sintetis CSV | `PROJECT_BRAIN/benchmarks/stage3b/stage3b_synthetic_raw.csv` | `10.557` | `6d7b99ec6b47a2f32db36a5e255413950b974cc9337d5788b44acfc386d53e1a` |
| Tahap 3B tracker sintetis JSON | `PROJECT_BRAIN/benchmarks/stage3b/stage3b_synthetic_summary.json` | `4.277` | `7519cc03f5382a922b0085159fe4013dc1746b4e721af89f935e631937e41a8f` |
| Tahap 3B pipeline sintetis JSON | `PROJECT_BRAIN/benchmarks/stage3b_pipeline/stage3b_pipeline_summary.json` | `4.821` | `84356708363ea4414d5ef1bdadfb2e77ab72040eb1207a9be8356d8b2f2bb80a` |
| Tahap 4A Soak Monitoring 15m | `PROJECT_BRAIN/benchmarks/stage4a/soak_monitoring_15m_20261209_031627.csv` | `2.208.410` | `da2aab3ed5b551b3f98497bd6f1bcc945aa774a82a23986e1f92eacd5101c173` |
| Tahap 4A Soak CPU 15m | `PROJECT_BRAIN/benchmarks/stage4a/soak_cpu_15m_20261209_041934.csv` | `4.209.778` | `20128bf39e39b90e868a22561481ad1529d5f545eb8cf7b32346f24839c2d12d` |
| Tahap 4A Soak GPU 15m | `PROJECT_BRAIN/benchmarks/stage4a/soak_gpu_15m_20261209_044246.csv` | `4.318.544` | `19718f32cd78084a15fe7ad47c26e0af79084164185d9b3e3f89590e6c8011e1` |
| Tahap 4B Resilience JSON | `PROJECT_BRAIN/benchmarks/stage4b/stage4b_resilience_summary.json` | `3.534` | `e38c61554cc48f81f984e0f6fd270839cd30bbe2cb10353e8abebc8aadb7d660` |
| Tahap 4C Live CPU CSV | `PROJECT_BRAIN/benchmarks/stage4c/stage4c_cpu_4c_20261209_052047.csv` | `853.265` | `29b1127553706e00ca0533657d7449fe63ff0fb5693a8455d1d24899409efc05` |
| Tahap 4C Live GPU CSV | `PROJECT_BRAIN/benchmarks/stage4c/stage4c_gpu_4c_20261209_053004.csv` | `648.545` | `107f723ed1740b96305f81ad402876a4a7d93469dddaecc5747a0ed080797adb` |
| Tahap 5A Live CPU JSON | `PROJECT_BRAIN/benchmarks/stage5a/stage5a_cpu_summary.json` | `3.984` | `e52dfed33a131eb19d042d3b93c19b5d8a046493fa05f832240208e7670dc605` |
| Tahap 5A Live GPU JSON | `PROJECT_BRAIN/benchmarks/stage5a/stage5a_gpu_summary.json` | `3.645` | `9dd6cd1987d3793a8606abb151397d3bc2849a06abcc49247a0d72f3727d41c6` |
| Tahap 5B ArcFace JSON | `PROJECT_BRAIN/benchmarks/stage5b/stage5b_arcface_summary.json` | `3.399` | `2a8ae579d7187b4d8ef8843c4513de7f39a87690886af490f33dbda8adf108d2` |
| Tahap 5B.1 Hybrid JSON | `PROJECT_BRAIN/benchmarks/stage5b1/stage5b1_hybrid_summary.json` | `8.048` | `b11669534db6bcae221623b0cdc54aba134c733af551dd6884c19a0a07a2e6f3` |
| Tahap 5B.2 Dashboard Manual JSON | `PROJECT_BRAIN/benchmarks/stage5b2/manual_dashboard_arcface_results.json` | `1.832` | `e0de041ebcef50c2a3a35c4e3790b736bb95855440e098ef0f909d5b507922ee` |
| Tahap 5C Landmark JSON | `PROJECT_BRAIN/benchmarks/stage5c/stage5c_landmark_summary.json` | `3.956` | `11da76e596006405d2161615db6e77bea84aff62f7f3581699f02afa6682b7b6` |
| Tahap 5D Tracking JSON | `PROJECT_BRAIN/benchmarks/stage5d/stage5d_summary.json` | `11.325` | `0ccee499f640ffff56bfdc31077ec826596667cc1fd6941d20f695385f521f78` |
| Tahap 5E Quality JSON | `PROJECT_BRAIN/benchmarks/stage5e/stage5e_summary.json` | `14.288` | `bf4c0bf73d228705f7fd896be0a7fe35b36aed0302fd34c90cdd7ab4f43185a6` |

---

## 6. Verifikasi Regresi & Kepatuhan Lisensi (`D060`)
- **Automated regression tests (`D060`)**:
  - `.venv` utama: Run #1 mencatat `41/42` (`1` kegagalan *timing* sesaat `13,392 ms > 10,0 ms` pada `test_stage3b_engine_pipeline_multi_object_occlusion_and_expiry`); Run #2 lulus **`42 passed, 0 failed` (`33,18 s`)** ([`stage6-d060-tests.xml`](file:///C:/Users/MAHTUM/Documents/Codex/2026-12-08/files-pasted-by-the-user-master/outputs/Pesantren_AI_Computer_Vision/PROJECT_BRAIN/stage6-d060-tests.xml)).
  - `work/openvino-bench-venv`: **`42 passed, 0 failed` (`50,39 s`)** ([`stage6-d060-ov-venv-tests.xml`](file:///C:/Users/MAHTUM/Documents/Codex/2026-12-08/files-pasted-by-the-user-master/outputs/Pesantren_AI_Computer_Vision/PROJECT_BRAIN/stage6-d060-ov-venv-tests.xml)).
  - Validasi tambahan `D060`: `pip check` bersih pada kedua venv (`No broken requirements found.`), `.venv` freeze SHA-256 tetap `029b056b58c8c4b7f63daffda9b1a4cc52019ae5cb748e8b756f5fa668735df3`, import `5/5` modul `cv_lab`, validasi konfigurasi/API (`12` path cocok `openapi.json`), integritas `4/4` model SHA-256, konsistensi `19/19` dokumen, serta `node --check` script inline HTML (`exit 0`). Uji fisik kamera **`NOT RUN`**.
- **Lisensi**: bobot `YOLOv8n-face` berlisensi **AGPL-3.0** (berbeda dari **MIT** repositori penerbit), `w600k_mbf.onnx` berlisensi *Non-Commercial Research Only*, dan `landmarks-regression-retail-0009` berlisensi **Apache-2.0**. Ketiganya tidak disertakan dalam paket ZIP *source-only*; rincian tercatat di `THIRD_PARTY_NOTICES.md` dan `PROJECT_BRAIN/MODEL_SOURCES.md`.
