# Final Project Checkpoint — Pesantren AI Computer Vision Lab (v0.3.1)

Tanggal audit Tahap 1–6: **8–9 Desember 2026**  
Tanggal finalisasi & koreksi dokumentasi (`D060`): **18 Desember 2026**  
Versi arsip rilis: **`0.3.1`** *(metadata paket Python internal `pesantren-cv-lab` & FastAPI OpenAPI tetap `0.2.0` tanpa mengubah kode produksi)*

---

## 1. Status Akhir Setiap Tahap (`Tahap 1` s.d. `D060`)
| Tahap / Komponen | Status Akhir | Ringkasan Bukti |
|---|---|---|
| **Tahap 1 + Optimasi 1 (`PERF-002`)** | **`FINAL / PASS`** | 18-col CSV v1, Decoupled Preview + MJPEG, Dual-Mode (−64,11% CPU & −20,57% RAM saat Monitoring) |
| **Tahap 2A (`PERF-001`)** | **`FINAL / PASS`** | Default resmi `ONNX Runtime CPU 2 threads FP32` (`189,00 ms`, `5,0671 AI FPS`, 1,68× efisien vs 4t) |
| **Tahap 2B (`PERF-003`)** | **`FINAL / PASS`** | Akselerasi opsional `OpenVINO GPU FP32` (`15,2896 AI FPS` / 2,98×, `det_uniq 51,74 ms`, `0` fallback, venv terisolasi) |
| **Evaluasi `DET-001`** | **`FINAL / PASS`** | 7/7 gerbang PASS: Lapis 1 `0` FP (`30` negatif); Lapis 2A (`150` `WIDER FACE val`) P `96,43%`, R `75,99%`, F1 `85,00%`, IoU `81,60%` |
| **Tahap 3 (3A & 3B, `CV-002`)** | **`FINAL / PASS`** | Deep SORT anonim `spatial_temporal`: 6/6 sintetis (`P95 1,3877 ms`), 9/9 Engine aktif (`P95 4,3781 ms`), live + retest `(14)/(15)` *(gap historis `351,219 ms` dipertahankan)* |
| **Tahap 4A (`SOAK-001`)** | **`FINAL / PARTIAL`** | 6/8 PASS (44.164 baris lossless, `gpu_15m 15,8807 AI FPS`); **`S4 FAIL`** CPU `3,4524 < 4,5 AI FPS`; `S6` penurunan RAM >50 MiB (`0` memory leak) |
| **Tahap 4B** | **`FINAL / PASS`** *(otomatis)* | 6/6 `R1`–`R6` PASS *(uji fisik start/stop kamera berulang: `NOT TESTED / NOT RUN`)* |
| **Tahap 4C** | **`FINAL / PARTIAL`** | P95 tracking aktif `4,9076 ms` (CPU) & `5,4968 ms` (GPU), GPU track `"1"` `89,30 s` (`0` switch); `C2` CPU *ID switching* & `C6 PARTIAL` |
| **Tahap 4D** | **`FINAL / PASS`** | Audit & arsip historis `v0.2.0` dipertahankan |
| **Tahap 5A** | **`FINAL / PARTIAL`** | Uji sukarela live 1 wajah (`V1`–`V6`): GPU `14,2967 AI FPS (4,42×)`, CPU `3,2356 AI FPS`, 1 gap `379,039 ms`, transisi ID *re-entry*, `V4` tanpa event marker |
| **Tahap 5B (`D049`)** | **`FINAL / PARTIAL`** | ArcFace `w600k_mbf.onnx` standalone CPU `21,4686 ms` vs GPU `7,1143 ms` (`3,02×`), cosine `1,0`; **`A5 FAIL` crash `0xC0000005` pada dual-GPU** |
| **Tahap 5B.1 & 5B.2 (`D050–D052`)** | **`FINAL / PASS`** *(terisolasi)* | Pola B (`YOLOv8 GPU + MBF CPU 2t`) `3/3 PASS` (`65,8057 ms`); panel 3 komponen + dashboard self-test CPU `25,1598 ms` vs GPU `6,9169 ms` (`3,64×`) |
| **Tahap 5C (`D054`)** | **`FINAL / PASS`** *(terisolasi)* | `landmarks-regression-retail-0009` (Apache-2.0): CPU `0,9618 ms` (`P95 1,6310 ms`), `30/30` anatomis & affine `112×112`, Pola B `3/3 PASS` (`35,218 ms`) |
| **Tahap 5D (`D056`)** | Bag. A **`FINAL / PASS`**; Bag. B **`NOT TESTED`** | Bagian A `6/6` (`T5D-1..6`, `P95 1,9967 ms`, 113 event); parameter Deep SORT produksi tetap `15/3/30/0,7`; Bagian B *live event-marked* `NOT TESTED` |
| **Tahap 5E (`D058`)** | **`FINAL / PARTIAL`** | Bagian A (`540` inferensi): blur `100%→80%`, gain `B=49,73..162,49 100%`, simulasi skala `1080p` `140–300 px 100%`, `90 px 93,33%`, `60 px 76,67%`, `36 px 6,67%`; **Bagian B jarak fisik `1–3 m` `NOT TESTED`**; `thresholds` tetap `NOT CALIBRATED` |
| **Tahap 6 (`D059`)** | **`FINAL / PASS`** | Finalisasi laboratorium `v0.3.0`, `42/42` test PASS pada kedua venv |
| **Koreksi `D060` (`v0.3.1`)** | **`FINAL / PASS`** *(non-kamera)* | Sinkronisasi seluruh dokumentasi (`README`, `FINAL_REPORT_STAGE1_TO_6`, `OPERATIONS_AND_HANDOVER_GUIDE`, `MASTER_BLUEPRINT`, `HARDWARE_SPECIFICATION`, `PROGRESS_TRACKER`, `DEVELOPMENT_ROADMAP`, `TEST_CHECKLIST`, `ANTIGRAVITY_HANDOFF`), `42/42` test & validasi penuh PASS; uji kamera manual ditandai **`NOT RUN`**; arsip **`v0.3.1`** dibuat tanpa menimpa `v0.3.0` |

---

## 2. Integritas Konfigurasi, Model, Dependency, & Runtime Akhir
- **Model produksi**: `models/yolov8n-face-lindevs.onnx` — `SHA-256: 8d0bfb0c3383c5bd7a78dd24ef79a21e2aa456619b6ab5e53867092d1c7dc414` (AGPL-3.0; dikecualikan dari ZIP *source-only*).
- **Model evaluasi terisolasi (eksternal di `work/eval_models/`, di luar Git & ZIP)**:
  - `w600k_mbf.onnx` — `SHA-256: 9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f` (*Non-Commercial Research Only*).
  - `landmarks-regression-retail-0009.xml` / `.bin` — `SHA-256: 4664b6785c1454c25483d008a6a542bd95aec4f7d6269106b351b31999979600` / `0700711ab6d1a738cc16fafda2b040de8e9e0cc8b13430ee3ddd6abbe8c81969` (**Apache License 2.0**).
- **Environment `.venv` utama**: `pip check` bersih, `pip freeze` `SHA-256: 029b056b58c8c4b7f63daffda9b1a4cc52019ae5cb748e8b756f5fa668735df3`.
- **Environment OpenVINO terisolasi**: `work/openvino-bench-venv`, `pip check` bersih.
- **Konfigurasi runtime**: server lokal `127.0.0.1:8765` tidak dinyalakan otomatis (**offline** pasca restart sistem; kamera tidak diaktifkan, konfigurasi startup tetap default `onnxruntime_cpu 2t FP32`, `tracker = "spatial_temporal"`, `thresholds = "NOT CALIBRATED"`, `arcface = "NOT IMPLEMENTED — outside delivered scope"`).

---

## 3. Dokumen Utama & Paket Serah-Terima Terbaru
- Laporan Akhir Audit Lengkap (Tahap 1–6 & `D060`): `PROJECT_BRAIN/FINAL_REPORT_STAGE1_TO_6.md`
- Panduan Instalasi, Operasional, Troubleshooting, & Uji Manual: `PROJECT_BRAIN/OPERATIONS_AND_HANDOVER_GUIDE.md`
- Kontrak API, Lisensi, & Sumber Model: `PROJECT_BRAIN/API_CONTRACT.md`, `THIRD_PARTY_NOTICES.md`, `PROJECT_BRAIN/MODEL_SOURCES.md`
- **Paket ZIP *source-only* terbaru (`v0.3.1`, tanpa `.venv`, `work/`, `.onnx`, `.bin`, `.download`, dataset/gambar `.png/.jpg`, maupun data pribadi)**:
  `C:\Users\MAHTUM\Documents\Codex\2026-12-08\files-pasted-by-the-user-master\outputs\Pesantren_AI_Computer_Vision_source_only_v0.3.1_final.zip`
  *(Paket historis `v0.1`, `v0.2`, `v0.2.0_final`, dan `v0.3.0_final` tetap dipertahankan utuh di `outputs/`.)*
