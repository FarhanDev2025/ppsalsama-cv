# Pesantren AI Computer Vision — Laboratorium Lokal v0.3.1 (Kode Paket `0.2.0`)
Tanggal finalisasi D060: **18 Desember 2026** (`Asia/Jakarta`).

Untuk melanjutkan lewat Antigravity, baca **`AGENTS.md`**, **`PROJECT_BRAIN/FINAL_PROJECT_CHECKPOINT.md`**, **`PROJECT_BRAIN/FINAL_REPORT_STAGE1_TO_6.md`**, dan **`PROJECT_BRAIN/RESUME_CHECKPOINT.md`**. Pengembangan wajib bertahap: satu tahap, diuji, diperbaiki, dan dicatat sebelum lanjut.

## Ruang Lingkup & Pemisahan Komponen
- **Sudah terintegrasi & teruji di laboratorium lokal (`cv_lab/`)**: akuisisi kamera USB (`1920 × 1080` target), Dual-Mode Processing (`monitoring` 0% AI/tracking vs `lab_active`), Decoupled Preview (`GET /api/preview.jpg` & `GET /api/preview.mjpg` target `20.0 FPS`, terukur `~15,9 FPS`), deteksi wajah anonim `YOLOv8n-face`, tracking anonim `Deep SORT` mode **`spatial_temporal`** (Kalman Filter + IoU, tanpa deskriptor wajah), kualitas citra deskriptif (`thresholds: "NOT CALIBRATED"`), API & dashboard lokal (`127.0.0.1:8765`), pemilihan backend (`onnxruntime_cpu 2t FP32` default & `openvino_gpu_fp32` opsional di `work/openvino-bench-venv`), ekspor `CSV v1`/`v2`, panel validasi 3 komponen, serta self-test ArcFace terisolasi (`POST /api/arcface/isolated-test`).
- **Sudah dievaluasi terisolasi di luar pipeline kamera (`work/eval_models/`, `scripts/`)**: inferensi sintetis `ArcFace` (`w600k_mbf.onnx`), *facial landmark* 5-titik (`landmarks-regression-retail-0009`), dan kompatibilitas resource Pola B (`YOLOv8 GPU FP32 + model ringan CPU 2t FP32` dalam satu `ov.Core`).
- **Belum diimplementasikan (`NOT IMPLEMENTED` / `NOT TESTED`)**: pengenalan identitas personal, registrasi biometrik 5 pose, gallery embedding, evaluasi FAR/FRR, penyambungan `landmark` + `ArcFace` ke kamera langsung, kalibrasi threshold kualitas (`thresholds: "NOT CALIBRATED"`), pengukuran jarak fisik webcam `1–3 m` (Tahap 5E Bagian B), uji *live event-marked* oklusi/re-entry (Tahap 5D Bagian B), uji multi-orang ruangan pesantren, presensi pendidikan, serta koneksi PostgreSQL 18. Ini **bukan modul presensi siap pakai**.

---

## Jalankan di Laptop
Dari folder proyek (`Python 3.11–3.13`, teruji pada `Python 3.11.9`):
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]" --constraint constraints-tested.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m uvicorn cv_lab.api:app --host 127.0.0.1 --port 8765
```
Buka `http://127.0.0.1:8765`. Untuk uji GPU opsional (tanpa mengubah `.venv` utama), jalankan server dari environment terisolasi `work/openvino-bench-venv` sesuai [`PROJECT_BRAIN/OPERATIONS_AND_HANDOVER_GUIDE.md`](PROJECT_BRAIN/OPERATIONS_AND_HANDOVER_GUIDE.md). Jika `%TEMP%\pytest-of-*` terkena batas ACL Windows (`ENV-005`), tambahkan `--basetemp=..\..\work\pytest_tmp_main`. Jangan menutup tab browser begitu saja saat kamera aktif; klik **Hentikan** sebelum menutup tab.

---

## Model & Lisensi
- **Model produksi (`models/yolov8n-face-lindevs.onnx`)**: release `1.0.1`, SHA-256 `8d0bfb0c3383c5bd7a78dd24ef79a21e2aa456619b6ab5e53867092d1c7dc414`, dimuat otomatis lewat `models/detector.json` (`input = 640`, `conf = 0.4`, `nms_iou = 0.45`, `threshold_validation = "NOT CALIBRATED"`).
  - Pada ekstraksi paket ZIP *source-only* di komputer baru, unduh bobot ke `models/` menggunakan:
    ```powershell
    .\.venv\Scripts\python.exe scripts/install_detector.py
    ```
  - Perhatikan [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md): metadata ONNX bobot mencantumkan **AGPL-3.0**, berbeda dari **MIT** repositori penerbit.
- **Tracker anonim (`AnonymousTracker`)**: menggunakan `deep-sort-realtime 1.3.2` (MIT) pada mode default **`spatial_temporal`** (`max_age=15, n_init=3, nn_budget=30, max_iou_distance=0.7`) tanpa memerlukan bobot ONNX eksternal. Opsi manifest-gated generik (`CV_TRACKER_MANIFEST`, contoh `models/tracker.example.json`) menolak model klasifikasi 1.000 kelas maupun deskriptor biometrik wajah.
- **Model uji terisolasi (eksternal di `work/eval_models/`, di luar Git & ZIP)**: `w600k_mbf.onnx` (*Non-Commercial Research Only*) dan `landmarks-regression-retail-0009` (**Apache-2.0**). Keduanya tidak otomatis terpasang di pipeline live kamera.

---

## Pengukuran & Batasan Utama
- Resolusi kamera target `1920 × 1080` @ `30 FPS`; resolusi frame aktual dicatat dari capture.
- Decoupled preview: `GET /api/preview.jpg` serta streaming `GET /api/preview.mjpg` (target `20.0 FPS`, backend terukur `~15,9 FPS`); AI worker memproses latest-frame secara asinkron.
- Kolom `rss_mb` di CSV v1/v2 merekam RSS proses (`psutil`) dalam **binary MiB** (`bytes / 1024²`). CPU proses adalah CPU per-proses (dapat melebihi `100%` pada CPU multi-core).
- CSV ring buffer di memori menyimpan maksimal `1.800` sampel terakhir (gunakan `scripts/record_soak_telemetry.py` untuk perekaman tanpa batas durasi panjang).
- Simulasi skala piksel `Q5E-3` pada kanvas `1080p` **bukan** pengukuran jarak fisik lensa kamera nyata, dan ukuran input model (`48 / 112 / 640 px`) **bukan** ambang kualitas gambar tervalidasi.
- Track ID hanya berlaku sementara pada namespace `observation.session` dan tidak menjamin identitas tetap saat keluar/masuk frame (`Tahap 5D`).
- API hanya mengikat `127.0.0.1:8765` (satu proses/worker, tanpa `--reload` saat kamera aktif, tanpa koneksi database utama).

Lihat [`PROJECT_BRAIN/FINAL_REPORT_STAGE1_TO_6.md`](PROJECT_BRAIN/FINAL_REPORT_STAGE1_TO_6.md), [`PROJECT_BRAIN/TEST_RESULTS.md`](PROJECT_BRAIN/TEST_RESULTS.md), [`PROJECT_BRAIN/BUG_TRACKER.md`](PROJECT_BRAIN/BUG_TRACKER.md), dan [`PROJECT_BRAIN/RESUME_CHECKPOINT.md`](PROJECT_BRAIN/RESUME_CHECKPOINT.md) untuk bukti lengkap.
