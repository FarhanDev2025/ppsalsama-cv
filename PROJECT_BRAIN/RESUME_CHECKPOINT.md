# Resume checkpoint terkini — serah-terima Antigravity
Tanggal: 8 Desember 2026. Versi source 0.2.0 (Tahap 1 in-progress / PARTIAL). Baca AGENTS.md kemudian ANTIGRAVITY_HANDOFF.md.

## Kondisi terbaru
- Audit baseline PASS: `.venv` `pip check` bersih, SHA-256 `models/yolov8n-face-lindevs.onnx` cocok (`8d0bfb0c3383c5bd7a78dd24ef79a21e2aa456619b6ab5e53867092d1c7dc414`), baseline pytest 14 passed / 1 warning.
- **Optimasi 1 (Decoupled Preview & MJPEG) — FINAL / PASS (ACC Pengguna untuk Performa Preview & Fungsi Kamera)**:
  - Kode (`cv_lab/engine.py`, `cv_lab/api.py`, `cv_lab/static/index.html`): **IMPLEMENTED**, automated tests (`PROJECT_BRAIN/opt1-tests.xml`): **18 passed, 1 warning**, `node --check`: **PASS**. Tidak ada perubahan kode, model, resolusi (1080p), input (640), atau threshold.
  - Bukti fisik final tervalidasi independen (pasca Hard Refresh, 28 checklist manual selesai):
    - **Monitoring** (`lab-telemetry (6).csv`, SHA-256 `c7719088...1263`, 936 baris, 58,502 s): **15,9824 FPS** backend (+226,07% / 3,26× vs baseline), **17,2 FPS** browser (screenshot), CPU mean **101,69%**, RAM mean **145,11 MiB**, `detection_ms=0`, `tracking_ms=0`.
    - **Lab aktif** (`lab-telemetry (7).csv`, SHA-256 `c91ce66d...4bab`, 1.530 baris, 95,748 s): **15,9690 FPS** backend (+404,76% / 5,05× vs baseline, 0 gap >300 ms), **16,3 FPS** browser & **3,2 FPS** AI (screenshot), `detection_ms` mean **283,73 ms**, CPU mean **283,34%**, RAM mean **182,68 MiB**, `face_count`: `1` (1.435), `0` (95).
    - **Efisiensi Dual-Mode**: Monitoring menghemat **−64,11% CPU** dan **−20,57% RAM** dibanding Lab aktif pada kelancaran preview setara.
  - `PERF-002`: **FINAL / PASS** (cakupan performa preview & fungsi kamera). Kamera terverifikasi `state=stopped`.
- **Status Tahap 1 — `PARTIAL` (`DET-001` tetap terbuka)**:
  - Telemetry `face_count` & 6 parameter detektor + performa preview/kamera **PASS**.
  - `DET-001` tetap **TERBUKA**: distribusi `face_count` bukan metrik akurasi AI; evaluasi deteksi (false positive/negative terstruktur, multi-orang, ground truth) belum tersedia.
- **Tahap 2A — `FINAL / PASS` (ACC Final Pengguna — Cakupan Benchmark & Pemilihan Konfigurasi)**:
  - Konfigurasi resmi ditetapkan: **`intra_op_num_threads = 2`**, **`inter_op_num_threads = 1`**, `CPUExecutionProvider`, `yolov8n-face-lindevs.onnx`, input `640`, threshold `0.4`/`0.45`, resolusi `1920 × 1080`, Decoupled Preview + MJPEG. Server lokal aktif di PID `13764` (`state = "stopped"`, `threads = 2`).
  - Bukti simetris 3-vs-3 (`(12)–(14)` 2t vs `(9)–(11)` 4t, jendela 70 detik pasca-warmup): `2t` mencapai mean inferensi unik **189,00 ms**, P95 **256,56 ms**, est. AI **5,0671 FPS**, preview **15,9258 FPS** (0 gap >300 ms), CPU **244,47%** (hemat ~42,29% CPU & 1,68× lebih efisien vs 4t). `PERF-001` difinalisasi.
  - Keterbatasan tetap dicatat: estimasi inferensi unik dari perubahan `detection_ms`, tidak semua putaran individual ≥ 5 FPS (R2 4,95 / R3 4,91 FPS), pengujian berurutan bukan selang-seling, dan **`DET-001` tetap terbuka** (akurasi deteksi belum tervalidasi).
- **Tahap 2B — `FINAL / PASS` (ACC Final Pengguna — Cakupan Benchmark Performa Runtime)**:
  - Default resmi & fallback: **`ONNX Runtime CPU 2 threads FP32`**.
  - Backend akselerasi opsional terverifikasi: **`OpenVINO GPU FP32`** (`15,29 AI FPS` / `2,98×`, mean `51,74 ms`, P95 `68,00 ms`, CPU `154,31%` / `−39,70%`, RAM `303,30 MiB` / `+99,68 MiB`, preview `15,84 FPS`, `0` gap >300 ms, `0` fallback).
  - `.venv` utama (`029b056b...df3`) dan `work/openvino-bench-venv` dipertahankan terpisah. Kamera terverifikasi `state = "stopped"`, server lokal pada default `onnxruntime_cpu`. `PERF-003` **FINAL / PASS**.
- **Evaluasi `DET-001` — `FINAL / PASS` (ACC Final Pengguna — Cakupan Laboratorium Lapis 1 + Lapis 2A)**:
  - **7/7 gerbang kelulusan PASS**: Lapis 1 (30 gambar negatif sintetis 1080p, `0` FP) + Lapis 2A (150 gambar `WIDER FACE val`, 604 GT valid, `seed=20261208`) → `IoU ≥ 0,50`: **Precision `96,43%`**, **Recall `75,99%`**, **F1 `85,00%`**, **Mean IoU `81,60%`**; konsistensi CPU 2t FP32 vs OpenVINO GPU FP32 `100%` count match, Mean Box IoU `0,999999`, `max|Δconf| = 2e-6`.
  - Keterbatasan Recall pada oklusi/pose (`71,68%`) dan multi-wajah (`71,94%`) dicatat jujur; tidak ada klaim akurasi produksi atau presensi.
- **Tahap 3 (Tahap 3A & Tahap 3B) — `FINAL / PASS` dalam Cakupan Laboratorium Teruji (ACC Final Pengguna `D037`)**:
  - **Ringkasan bukti**: **32/32 automated regression tests PASS** pada `.venv` utama & `work/openvino-bench-venv`; **6/6 tracker sintetis PASS** (`P95 = 1,3877 ms`); **9/9 integrasi pipeline `Engine` sintetis aktif PASS** (`P95 = 4,3781 ms`); live 3-vs-3 CPU (`5,17 AI FPS`) vs GPU (`15,75 AI FPS`, 3,05×, `0` fallback); retest `(14)` Monitoring (`86,38 s`, `15,94 FPS`, `0` gap, `0` AI/tracking) & `(15)` CPU (`83,88 s`, `15,92 FPS`, `0` gap, `max dt = 86,93 ms`); 5 screenshot lifecycle (`201051`–`201517`).
  - **Konfigurasi terkunci**: default & fallback **`ONNX Runtime CPU 2 threads FP32`**, akselerasi opsional **`OpenVINO GPU FP32`**, tracker **`spatial_temporal`** tanpa deskriptor wajah/identitas.
  - **Batasan permanen**: tracking aktif pada webcam nyata tetap **`NOT TESTED`**, catatan historis gap preview `351,219 ms` pada `(12)` dipertahankan, dan tidak ada klaim presensi atau akurasi lapangan.
  - **Checkpoint final lengkap & rancangan Tahap 4**: tersimpan pada `PROJECT_BRAIN/STAGE3_FINAL_CHECKPOINT.md`.
- **Tahap 4A (Soak Test 3×15 Menit) — Final `PARTIAL` (ACC Pengguna `D041`, 6/8 Kriteria `PASS` Penuh; 44.164 Sampel Lossless Dipertahankan)**:
  - `S1, S2, S3, S5, S7, S8` **PASS**; `S4` `FAIL` pada CPU 15m (`3,4524 < 4,5 AI FPS`, GPU 15m **PASS** `15,8807 AI FPS` / 4,60×); `S6` deviasi ketat `|ΔRAM| > 50 MiB` ke arah penurunan pada Monitoring (`−94,78 MiB`) & GPU (`−62,54 MiB`), CPU (`−11,45 MiB`) PASS penuh (**0 indikasi memory leak**).
- **Tahap 4B (Uji Ketahanan & Pemulihan Gangguan) — `FINAL / PASS` Cakupan Otomatis & Simulasi (ACC Pengguna `D042`, `6/6 R1–R6 PASS`, `40/40` Automated Tests `PASS` di kedua venv; Uji Fisik Start/Stop Webcam tetap dicatat `NOT TESTED`)**.
- **Tahap 4C (Validasi Tracking Anonim Terkendali) — `FINAL / PARTIAL` (ACC Pengguna `D044`)**: `C1, C3, C4, C5 PASS` (tracking aktif live P95 `4,91 ms` CPU & `5,50 ms` GPU; GPU track `"1"` utuh `89,30 s` dengan `0` ID switch); keterbatasan `C2` CPU (*ID switching* pada `3,21 AI FPS`) & `C6 PARTIAL` dipertahankan jujur.
- **Tahap 4D (Audit Final & Serah-Terima) — `FINAL / PASS` (`D044`)**:
  - Final regression: **40/40 PASS** pada `.venv` utama (`stage4d-final-tests.xml`, 33,57 s) dan **40/40 PASS** pada `work/openvino-bench-venv` (`stage4d-final-ov-venv-tests.xml`, 38,80 s); `node --check` PASS; `pip check` bersih di kedua venv.
  - Dokumen final selesai: `PROJECT_BRAIN/FINAL_REPORT_STAGE1_TO_4.md`, `PROJECT_BRAIN/OPERATIONS_AND_HANDOVER_GUIDE.md`, `PROJECT_BRAIN/FINAL_PROJECT_CHECKPOINT.md`.
  - Paket ZIP source-only teraudit: `outputs/Pesantren_AI_Computer_Vision_source_only_v0.2.0_final.zip` (bebas `.venv`, `.onnx`, media, dataset, & data pribadi).
- **Tahap 5A (Validasi CV Lanjutan Sukarela) — `FINAL / PARTIAL` (ACC Pengguna `D047`)**:
  - **Keunggulan GPU (`gpu_5a` vs `cpu_5a`)**: **4,42× throughput AI** (`14,30` vs `3,24 AI FPS`), **−81,66% latensi deteksi** (`54,25` vs `295,89 ms`), **−34,18% CPU** (`195,0%` vs `296,3%`), `0` gap preview, `0` fallback, `0` error, tracking aktif P95 `5,06 ms` (CPU `4,15 ms`), `0` duplikasi, reset mode `V6` PASS penuh pada keduanya.
  - **Keterbatasan objektif dicatat permanen**: throughput CPU rendah (`3,24 AI FPS`), 1 gap preview `379,04 ms` pada `cpu_5a`, kehilangan track setelah kemunculan kembali objek (`"3"→"6"` CPU, `"2"→"3"` GPU), keterbatasan verifikasi oklusi singkat (`V4` tanpa penanda event terpisah), serta cakupan 1 orang sukarela tanpa klaim pengenalan identitas/presensi (**ArcFace tetap `NOT IMPLEMENTED`**).
- **Tahap 5B.2 (`FINAL / PASS` Cakupan Inferensi Terisolasi — ACC Pengguna `D052`)**:
  - **Bukti manual dashboard (`manual_dashboard_arcface_results.json`)**: `ORT CPU 2t` (`25,1598 ms` mean, `35,7638 ms` P95, compile `96,734 ms`, RAM `72,27 MiB`) vs `OpenVINO GPU FP32` (`6,9169 ms` mean, `7,5563 ms` P95, compile `5.213,845 ms`, RAM `296,92 MiB`) → **GPU `3,64×` lebih cepat (−72,51% latensi)**, keduanya `[1,512]` finite, SHA-256 cocok, `FP32`, `0` fallback.
  - **Status dipertahankan**: Tahap 5B tetap **`PARTIAL`** (`D049`, crash dual-GPU `0xC0000005`), Pola B **`single_runtime_hetero_hybrid`** kandidat rekomendasi (`D050`/`D051`), 42/42 automated tests PASS di kedua venv.
  - **Audit kesenjangan akhir 3 komponen**: tersimpan pada `PROJECT_BRAIN/FINAL_THREE_COMPONENT_GAP_AUDIT.md` (YOLOv8, Deep SORT, ArcFace tanpa mengulang benchmark lama; pengenalan identitas & presensi tetap `NOT IMPLEMENTED / NOT TESTED`).
- **Tahap Aktif Berjalan (`D062` — 18 Desember 2026) — Standalone CV Lab 7 Menu ACC; Tahap 1 Fisik `CAM-008` Siap Direkam**:
  - **Keputusan Arsitektur (`D062`)**: Rancangan **Standalone Computer Vision Laboratory** 7 menu di `Pesantren_AI_Computer_Vision` (`127.0.0.1:8765`, HTML/CSS/JS modular, `/api/lab/*`, SQLite lokal terisolasi tanpa foto/embedding) mendapat **ACC penuh**. Seluruh komponen aplikasi utama (`port 8000`, React `port 5173`, Flutter, PostgreSQL utama, RBAC utama) dilarang diubah. Implementasi kode web baru **ditahan** hingga **Tahap 1 validasi kamera fisik (`CAM-008` → `CAM-012`)** tuntas bertahap dengan ACC pengguna.
  - **Penyesuaian Prioritas (`D061-P15`)**: persiapan `CAM-007A` (`cam007a_a1`) dibatalkan bersih sebelum merekam tanpa menghapus artefak; `CAM-007A`, `CAM-007B`, investigasi mendalam `PREVIEW-001`, serta optimasi non-blocking dipindahkan ke [`POST_UAS_BACKLOG.md`](POST_UAS_BACKLOG.md). **`CAM-007` tetap `FINAL / PARTIAL`**.
  - **Audit Kesiapan UAS**: [`UAS_READINESS_CHECKLIST.md`](UAS_READINESS_CHECKLIST.md) mencatat **13 prioritas wajib** pada skor terukur **`38,46%`** (`3 PASS`: YOLOv8, ArcFace terisolasi, Dual-Mode; `4 PARTIAL`: Deep SORT fisik tertunda, integrasi app eksternal di luar `cv_lab`, E2E live, rehearsal demo; `6 NOT RUN/NOT IMPLEMENTED`: `CAM-008..012` + QR/ID & HITL di luar `cv_lab`).
  - **Tahap Aktif Saat Ini (`D066–D068` — Penyelesaian Verifikasi Wajah Otomatis, Dual-Mode Jadwal KBM, & Riwayat CPU/GPU, `60/60 PASS`; Menunggu Uji Manual Final)**:
    - **Rekap `CAM-001` s.d. `CAM-012` (`12/12 terlaksana`, bukan `12/12 PASS`)**: `CAM-001..006` & `CAM-010` `PASS`; `CAM-008` `PASS (Subjek Utama) / PARTIAL (1-Subjek)`; `CAM-007`, `CAM-009`, `CAM-011`, `CAM-012` berstatus `FINAL / PARTIAL` (`PU-10`).
    - **Finalisasi `D065` (`FINAL / PASS`)**: konfirmasi pengujian manual pengguna **`90/90 PASS`** (`D063–D065 = 209/209`), automated regression **`52/52 PASS`** di kedua env, 1 listener `127.0.0.1:8765`, kamera `stopped`, serta `UJI-001` (`5/5` pose `PASS`) & penghapusan `UJI-002` terverifikasi utuh.
    - **Pengenalan Wajah Lokal & `D066–D068`**: `FaceRecognizer` (`w600k_mbf.onnx` + `landmarks-regression-retail-0009` murni di CPU 2t FP32) teruji live (`SIM-001` `0,78`, non-terdaftar `Unknown 0,08`) & tersambung ke Menu 5 (`source="FACE"`, `POST /api/lab/kbm/sessions/{id}/auto-verify-face`, tombol + polling 2 dtk), Menu 6 Dual-Mode evaluasi jadwal (`08.00–09.30` / istirahat `09.30–10.00` / `10.00–11.30`, `lab_mode_events`), dan Menu 7 (`GET /api/lab/test-history` merangkum `CAM-001..012` & benchmark CPU vs GPU aktual). Skor kesiapan UAS [`UAS_READINESS_CHECKLIST.md`](UAS_READINESS_CHECKLIST.md) tersinkron dinamis di `dashboard_summary()`: **`65,38%`** (`4 PASS, 9 PARTIAL, 0 NOT IMPLEMENTED` dalam ruang lingkup lokal; belum ada modul *liveness / anti-spoofing* & belum tersambung `PostgreSQL 18` utama).
    - **Pengujian `D066–D068`**: `node --check cv_lab/static/app.js` exit `0`; `pip check` bersih; **`work/openvino-bench-venv` `60/60 PASS`** (`55,27 s`); **`.venv` utama `60/60 PASS`** (`39,79 s`). Menunggu uji manual akhir Menu 5 (`auto-verify-face`), Menu 6 (`D067`), & Menu 7 (`D068`).
- **Tahap Sebelumnya (`D060`) — Koreksi Dokumentasi & Finalisasi `v0.3.1` (`FINAL / PASS` Non-Kamera)**:
  - Seluruh ketidaksesuaian dokumentasi (`FINAL_REPORT_STAGE1_TO_6.md` angka ArcFace `5B` & hash 64-hex penuh, `README.md`, `OPERATIONS_AND_HANDOVER_GUIDE.md`, `FINAL_PROJECT_CHECKPOINT.md`, `API_CONTRACT.md`, dan 6 dokumen historis fase awal) disinkronkan dengan implementasi aktual `cv_lab/` dan bukti JSON tanpa mengubah kode, model, atau dependency.
  - **Validasi Regresi `D060`**: `.venv` utama **`42/42 PASS`** (`33,18 s` di `stage6-d060-tests.xml`; Run #1 mencatat 1 jitter sesaat `13,392 ms > 10 ms`), `work/openvino-bench-venv` **`42/42 PASS`** (`50,39 s` di `stage6-d060-ov-venv-tests.xml`), `pip check` bersih, import/config/API (`12` path)/model (`4/4`)/doc (`19/19`)/`node --check` `PASS`; uji kamera **`NOT RUN`**.
  - **Paket Serah-Terima Terbaru (`v0.3.1`)**: `outputs/Pesantren_AI_Computer_Vision_source_only_v0.3.1_final.zip` (beserta `.sha256`, mempertahankan `v0.3.0` & paket historis).
  - Status lingkungan: server `127.0.0.1:8765` **offline** (tidak dinyalakan paksa), kamera **`stopped`**, default `onnxruntime_cpu` (`2t`), `tracker_mode = "spatial_temporal"`, `thresholds = "NOT CALIBRATED"`, `.venv` (`029b056b...df3`) & `YOLOv8` (`8d0bfb0c...c414`) utuh, `arcface = "NOT IMPLEMENTED"`. Menunggu ACC pengguna sebelum `D061`.
- **Tahap Sebelumnya (`D059`) — Tahap 6 Audit Akhir & Finalisasi `v0.3.0`**:
  - **Finalisasi Tahap 5E**: ditetapkan resmi **`FINAL / PARTIAL`** (Bagian A offline deterministik selesai; Bagian B jarak fisik `1–3 m` **`NOT TESTED`**; `thresholds` tetap `"NOT CALIBRATED"`).
  - **Laporan Akhir & Checkpoint Lengkap**: [`PROJECT_BRAIN/FINAL_REPORT_STAGE1_TO_6.md`](PROJECT_BRAIN/FINAL_REPORT_STAGE1_TO_6.md), [`PROJECT_BRAIN/FINAL_PROJECT_CHECKPOINT.md`](PROJECT_BRAIN/FINAL_PROJECT_CHECKPOINT.md), [`PROJECT_BRAIN/OPERATIONS_AND_HANDOVER_GUIDE.md`](PROJECT_BRAIN/OPERATIONS_AND_HANDOVER_GUIDE.md), [`PROJECT_BRAIN/API_CONTRACT.md`](PROJECT_BRAIN/API_CONTRACT.md), `THIRD_PARTY_NOTICES.md`, dan `README.md` diperbarui.
  - **Final Regression Tests & Paket Serah-Terima**: **`42/42 PASS`** pada `.venv` utama (`34,70 s`) dan `work/openvino-bench-venv` (`47,63 s`), `node --check` exit `0`, `pip check` bersih; paket *source-only* terbaru `outputs/Pesantren_AI_Computer_Vision_source_only_v0.3.0_final.zip` dibuat di luar direktori proyek tanpa bobot, dataset, `.png/.jpg`, venv, atau data pribadi.
  - Server lokal (`127.0.0.1:8765`, PID `11808`): **`state = "stopped"`**, **`actual_backend = "onnxruntime_cpu"`**, `threads = 2`, `tracker_mode = "spatial_temporal"`, `.venv` (`029b056b...df3`) & `YOLOv8` (`8d0bfb0c...c414`) utuh, `arcface = "NOT IMPLEMENTED"`.
- **Tahap Sebelumnya (`D058`) — Tahap 5E Bagian A: Evaluasi Kualitas Gambar & Simulasi Skala Piksel Offline (`FINAL / PARTIAL` Pasca-`D059`)**:
  - Dieksekusi lewat `scripts/eval_stage5e_quality_offline.py` (`540` inferensi pada 30 sampel nonpersonal `S2`, bukti & grafik PNG di `PROJECT_BRAIN/benchmarks/stage5e/`):
    - `Q5E-1` (`laplacian_variance`): `100%` hingga `σ=2,0` (`L=11,09`), mulai turun `σ=3,5` (`96,67%`, `L=4,68`) s.d. `σ=7,0` (`80,0%`, `L=2,66`).
    - `Q5E-2` (`brightness_mean`): `100%` di `B=49,73..162,49`, mulai miss di `B=24,67` (`96,67%`, `dark=32,2%`) dan jenuh `sat=36,3%` di `B=187,38`.
    - `Q5E-3` (simulasi skala `1920×1080`, **bukan** jarak fisik): `140–300 px` `100%` (`100% ≥ 112 px`), `90 px` `93,33%` (`3,33% ≥ 112 px`), `60 px` `76,67%`, `36 px` `6,67%`.
  - Gerbang `K5E-1/2/3/5/6 PASS`, `K5E-4 PARTIAL` (Bagian B fisik `1–3 m` ditunda/`NOT TESTED`); **`thresholds` produksi tetap `"NOT CALIBRATED"`** dan Deep SORT tetap `15/3/30/0,7`.
  - Server lokal (`127.0.0.1:8765`, PID `11808`): **`state = "stopped"`**, **`actual_backend = "onnxruntime_cpu"`**, `threads = 2`, `.venv` utama (`029b056b...df3`) & `yolov8n-face-lindevs.onnx` (`8d0bfb0c...c414`) utuh, `arcface = "NOT IMPLEMENTED"`.
- **Tahap Sebelumnya (`D057` & `D056`)**: Tahap 5D Bagian A `FINAL / PASS` (`6/6`), Bagian B *live event-marked* `NOT TESTED`; rancangan 5E di `STAGE5E_QUALITY_DISTANCE_DESIGN.md`.
- **Tahap Sebelumnya (`D056`) — Tahap 5D Bagian A: Evaluasi Tracking Anonim Offline GT (`FINAL / PASS`; Bagian B Live `NOT TESTED`)**:
  - **6/6 Gerbang `K5D-1`–`K5D-6` `PASS`** (`scripts/eval_stage5d_tracking.py`, bukti di `PROJECT_BRAIN/benchmarks/stage5d/`):
    - `T5D-1` oklusi `3–14` frame: `4/4` menjaga ID `"1"` pada frame re-appear pertama (`113` entri event log ber-timestamp).
    - `T5D-2`/`T5D-3`/`T5D-4`: terpetakan ambang putus Kalman/IoU *re-entry* `Δx = 200 px` (`gap=5`), pembakaran `1–2` ID *tentative* akibat *flicker* `n_init=3`, serta asimetri `1,5–2,0 dtk` (`CPU 3,24 Hz` bertahan `"1"`, `GPU 14,30 Hz` habis ke `"2"`).
    - `T5D-5` persilangan 2–3 objek GT (`5/5` skenario): `100%` continuity, `0` ID switch, `0` loss, `0` duplikasi, `tracking_ms` mean `1,216 ms` / **P95 `1,9967 ms`**.
    - `T5D-6` perbandingan parameter offline (*read-only*): efek `n_init=2` & `max_age=45` terukur; **parameter produksi `cv_lab/` (`max_age=15, n_init=3, max_iou_distance=0.7`) tetap tidak diubah**.
  - **42/42 automated tests PASS** pada `.venv` utama (`34,76 s`) & `work/openvino-bench-venv` (`44,26 s`, `--basetemp` workspace); Bagian B live *event-marked* ditunda; kamera **`stopped`**, `actual_backend = "onnxruntime_cpu"`, `threads = 2`, `tracker_mode = "spatial_temporal"`, `arcface = "NOT IMPLEMENTED"`, `.venv` (`029b056b...df3`) & `YOLOv8` (`8d0bfb0c...c414`) utuh.
- **Tahap Sebelumnya (`D055`) — Rancangan Tahap 5D (`STAGE5D_TRACKING_DESIGN.md`)**:
- **Tahap Sebelumnya — Tahap 5C: Validasi Teknis Facial Landmark Terisolasi (`FINAL / PASS` Cakupan Terisolasi, `D054`)**:
  - Model terverifikasi di luar Git (`work/eval_models/landmark/`): **`landmarks-regression-retail-0009` (OpenVINO OMZ `2022.1/models_bin/3/.../FP32/`, lisensi Apache-2.0)**; `.xml` `51.883` B (`4664b678...9979600`), `.bin` `762.464` B (`0700711a...bbe8c81969`). Kontrak terukur: BGR `float32 [1,3,48,48]` → `[1,10,1,1]`.
  - **6/6 Gerbang `L1`–`L6` `PASS`** via `scripts/benchmark_stage5c_landmark.py` (`work/openvino-bench-venv`, bukti di `PROJECT_BRAIN/benchmarks/stage5c/`):
    - Standalone: **CPU 2t FP32** mean `0,9618 ms` / P95 `1,631 ms` (peak RSS `86,91 MiB`) vs **GPU FP32** mean `1,383 ms` / P95 `2,6308 ms` (peak RSS `182,31 MiB`), deviasi numerik CPU/GPU `MAE = 1,0e-7`.
    - Geometris **30 crop nonpersonal `S2_single_frontal_clean`**: **`30/30` (`100%`)** koordinat `[0,1]`, urutan anatomis frontal, dan transformasi *affine* `112×112` non-degeneratif (tanpa menyimpan crop/template dan tanpa dihubungkan ke ArcFace).
    - Co-residency Pola B (`YOLOv8 GPU FP32` + `Landmark CPU 2t FP32` dalam 1 `ov.Core`): **`3/3 PASS`** (`0` crash, total `35,218 ms`, landmark P95 `5,4065 ms`, `+15,08 MiB` di atas YOLOv8, `sys_avail_after_min = 837,6 MiB`).
  - Batasan terbuka: validasi pose non-frontal/oklusi berat pada landmark dan penyambungan ke pipeline ArcFace/biometrik/presensi tetap **`NOT IMPLEMENTED / NOT TESTED`** (menunggu keputusan/ACC tahap berikutnya). Server lokal (`127.0.0.1:8765`, PID `11808`): **`state = "stopped"`**, **`actual_backend = "onnxruntime_cpu"`**, `threads = 2`, `.venv` utama (`029b056b...df3`) & `yolov8n-face-lindevs.onnx` (`8d0bfb0c...c414`) utuh.
- Kamera sebelumnya telah digunakan pengguna (1920x1080) dengan konfirmasi visual satu wajah; belum ada validasi tracking webcam fisik (Tahap 3B `NOT TESTED`).
- Tidak ada implementasi registrasi biometrik/ArcFace identifikasi/presensi.

## Runtime
Workspace: C:/Users/MAHTUM/Documents/Codex/2026-12-08/files-pasted-by-the-user-master/outputs/Pesantren_AI_Computer_Vision.
Gunakan `.venv/Scripts/python.exe` dalam proyek.
Server lokal `127.0.0.1:8765` direstart setelah patch Tahap 1 (kamera tetap `stopped`, tidak dinyalakan otomatis) agar pengguna dapat menguji Tahap 1 di browser. Menutup tab tidak menghentikan kamera. Jangan start server kedua.
Tidak ada perubahan aplikasi utama Antigravity/database.

## Tahap berikut
- Selesaikan gerbang manual **Tahap 1** bersama pengguna, catat temuan di `TEST_RESULTS.md` dan `RESUME_CHECKPOINT.md`.
- Setelah Tahap 1 lulus penuh, baru lanjut ke **Tahap 2 — benchmark terkontrol** -> **Tahap 3 — tracking anonim Deep SORT** -> **Tahap 4 — stabilitas**.
- Yang belum diuji tetap NOT TESTED. Jangan menyatakan seluruh master prompt selesai.

## Keterbatasan
Belum ada uji manual webcam Tahap 1, kalibrasi threshold, ground truth akurasi, evaluasi kelompok, head pose/occlusion/distance, benchmark OpenVINO atau soak test panjang.
Driver camera read dapat memblokir; guard `stop_pending` tersedia. Preview browser sampai 5 Hz. Baca `BUG_TRACKER.md` dan `TEST_RESULTS.md`.

