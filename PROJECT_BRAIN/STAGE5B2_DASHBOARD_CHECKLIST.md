# Checklist Pengujian Manual Dashboard — Tahap 5B.2 (Tanpa Menyalakan Kamera Wajib)

Tanggal penyusunan: 9 Desember 2026  
Keputusan terkait: `D051` (Finalisasi Validasi Teknis Tiga Model & Pengujian Mandiri ArcFace Terisolasi)  
Ruang lingkup: Verifikasi UI panel validasi teknis tiga komponen (`MODEL VERIFIED`, `LIVE TESTED`, `INTEGRATED`) dan pengujian mandiri ArcFace terisolasi (tensor sintetis nonbiometrik, tanpa registrasi biometrik, pencocokan identitas, maupun presensi).

---

## 1. Persiapan Browser
1. Pastikan server lokal `http://127.0.0.1:8765` aktif (`State = stopped`, `Backend aktual = onnxruntime_cpu`, `threads = 2`).
2. Buka `http://127.0.0.1:8765` dan tekan **Ctrl+F5** (*Hard Refresh*) agar UI terbaru dimuat.

---

## 2. Checklist Panel Validasi Teknis Tiga Komponen
- [ ] **1. Bagian "Validasi teknis tiga komponen"** terlihat jelas di bawah "Preview kamera / Status engine".
- [ ] **2. Kartu `YOLOv8n-face`** menampilkan lencana:
  - `MODEL VERIFIED: YA`
  - `LIVE TESTED: YA`
  - `INTEGRATED: YA`
  - Serta metrik aktual (`DET-001` F1, AI FPS & deteksi CPU vs GPU, RAM soak 15m) dan daftar batasan (Recall oklusi/multi-wajah, tanpa 5-point landmarks, soak CPU 3,45 FPS).
- [ ] **3. Kartu `Deep SORT Anonim`** menampilkan lencana:
  - `MODEL VERIFIED: YA`
  - `LIVE TESTED: YA`
  - `INTEGRATED: YA`
  - Serta metrik aktual (`tracking_ms` P95 sintetis & live `4,15–5,06 ms`) dan batasan (`spatial_temporal` tanpa deskriptor wajah, *ID switching* pada CPU rendah, multi-orang lapangan `NOT TESTED`).
- [ ] **4. Kartu `ArcFace MobileFaceNet (w600k_mbf.onnx · Terisolasi)`** menampilkan pembedaan status tegas:
  - `MODEL VERIFIED: YA` (hijau)
  - **`LIVE TESTED: BELUM`** (merah/terpisah jelas)
  - **`INTEGRATED: BELUM`** (merah/terpisah jelas)
  - Serta metrik terisolasi (`21,47 ms` CPU vs `7,11 ms` GPU, cosine `1,0`) dan batasan (*Non-Commercial Research Only*, belum ada 5-point alignment, belum ada pengenalan identitas/presensi).
- [ ] **5. Detail "Kandidat rekomendasi & batasan perangkat keras (D049/D050/D051)"** dapat dibuka dan menampilkan **`single_runtime_hetero_hybrid (Pola B)`** (`65,81 ms` / `15,20 FPS`, CPU `128,46%`, peak `279,5 → 180,7 MiB`) bersama catatan crash dual-GPU `0xC0000005` (`D049`) dan sensitivitas DLL Pola A (`D050`).

---

## 3. Checklist Pengujian Mandiri ArcFace Terisolasi (Kamera Tetap `stopped`)
- [ ] **6. Uji pada `ONNX Runtime CPU · 2t FP32`**:
  - Pastikan `State` di panel Status engine tetap **`stopped`**.
  - Pada dropdown "Pengujian mandiri ArcFace terisolasi", pilih **`ONNX Runtime CPU · 2t FP32`**, lalu klik **`Uji Mandiri ArcFace (Sintetis)`**.
  - Pastikan muncul hasil JSON dengan `"status": "PASS"`, `"actual_backend": "onnxruntime_cpu"`, `"actual_precision": "FP32"`, `"sha256_matches_w600k_mbf": true`, `"output_shape": [1, 512]`, `"integrated_into_camera_pipeline": false`, `"biometric_data_used": false`, `"identity_matching": false`.
  - Pastikan **`State` kamera tetap `stopped`** dan `Komponen model` (`models.arcface`) tetap **`NOT IMPLEMENTED — outside delivered scope`**.
- [ ] **7. Uji pada `OpenVINO GPU · FP32`**:
  - Pilih **`OpenVINO GPU · FP32`**, lalu klik **`Uji Mandiri ArcFace (Sintetis)`**.
  - Jika server berjalan dari `work/openvino-bench-venv`, pastikan `"actual_backend": "openvino_gpu_fp32"`, `"execution_device": "['GPU.0']"`, `"actual_precision": "FP32"`, `"fallback_active": false`, dan `"status": "PASS"`.
  - *(Jika server dijalankan dari `.venv` utama tanpa OpenVINO, pastikan `"fallback_active": true` dan `"actual_backend": "onnxruntime_cpu"` secara eksplisit).*
  - Pastikan **`State` kamera tetap `stopped`**.
