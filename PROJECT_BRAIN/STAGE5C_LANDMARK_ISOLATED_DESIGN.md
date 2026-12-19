# Rancangan Tahap 5C — Kajian & Validasi Teknis Facial Landmark Terisolasi

Tanggal penyusunan: 9 Desember 2026  
Keputusan terkait: `D053` (ACC `D052` & Persiapan Rancangan Tahap 5C)  
Status pelaksanaan: **RANCANGAN — `NOT TESTED` (Belum mengunduh bobot baru dan belum mengeksekusi benchmark; menunggu ACC pengguna)**

---

## 1. Tujuan & Batas Ruang Lingkup
Mengkaji dan memvalidasi secara **terisolasi** kemampuan model *facial landmark* ringan dalam menghasilkan 5 titik koordinat geometris wajah (`mata_kiri, mata_kanan, hidung, mulut_kiri, mulut_kanan`) yang dibutuhkan sebagai prasyarat teknis *alignment* `112 × 112` tanpa mengubah `YOLOv8n-face` (`[1,5,8400]`), `Deep SORT` (`spatial_temporal`), maupun `.venv` utama.

**Larangan mutlak**:
- **Tidak** menghubungkan titik landmark ke `ArcFace`, pencocokan identitas, gallery embedding, registrasi biometrik, atau presensi.
- **Tidak** menggunakan foto pribadi pengguna/santri.
- **Tidak** mengganti `YOLOv8n-face` secara sepihak maupun menyalakan kamera secara otomatis.

---

## 2. Audit Kandidat Model Facial Landmark Ringan

| Kandidat | Sumber Resmi | Lisensi | Ukuran & SHA-256 (Audit Awal) | Kontrak Input → Output | Kesesuaian Arsitektur (`YOLOv8` + Pola B) |
|---|---|---|---|---|---|
| **`landmarks-regression-retail-0009` (FP32 IR)** — **Kandidat Utama** | OpenVINO Open Model Zoo (`storage.openvinotoolkit.org/.../2022.1/models_bin/.../FP32/`) | **Apache License 2.0** (permisif) | Sangat ringan (<1 MB)<br>`.xml` SHA-256: `8ede1c8a...70ac1`<br>`.bin` SHA-256: `71199e8d...03955` | Input `0`: `float32 [1, 3, 48, 48]` BGR (crop wajah)<br>Output: `float32 [1, 10, 1, 1]` = 5 pasang `(x, y)` ter-normalisasi `[0, 1]` | **SANGAT SESUAI** — murni *crop-level regressor* untuk crop `YOLOv8n-face` dan berjalan langsung di `OpenVINO` (sesuai Pola B `D050`), tanpa mengganti detektor utama. |
| `det_500m.onnx` (SCRFD-500M, *sudah diaudit read-only di `buffalo_sc.zip`*) | `deepinsight/insightface` `v0.7` (`buffalo_sc.zip`) | **Non-Commercial Research Only** | `2.524.817` byte (`2,41 MiB`)<br>SHA-256 terukur: `5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a` | `input.1 float32 [1, 3, '?', '?']` → 9 head (`score [12800/3200/800,1]`, `bbox [,4]`, **`kps [,10]`**) | Kurang cocok sebagai pelengkap karena model ini **detektor penuh**, bukan *crop regressor* ringan; berisiko tumpang tindih dengan `YOLOv8n-face`. |
| `face_detection_yunet_2023mar.onnx` | `opencv/opencv_zoo` | **MIT** *(dilatih di WIDER FACE)* | ~233 KB<br>SHA-256: `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` | `float32 [1, 3, 640, 640]` → head multi-stride (`[N, 15]` via `FaceDetectorYN`: bbox + 5 landmark + skor) | Juga merupakan **detektor penuh**; hanya relevan sebagai pembanding geometri sekunder bila dibutuhkan, bukan pengganti `YOLOv8`. |

- **Keputusan kandidat rancangan**: memilih **`landmarks-regression-retail-0009` (FP32, Apache-2.0)** sebagai **kandidat utama Tahap 5C** yang akan diunduh ke `work/eval_models/landmark/` (di luar Git) setelah ACC pengguna.

---

## 3. Rancangan Pengujian Terisolasi (`work/openvino-bench-venv`, Subproses Bersih)

### A. Data Uji Nonpersonal (Tanpa Foto Pribadi & Tanpa Identitas)
1. **Tensor sintetis nonbiometrik (`[1, 3, 48, 48]` FP32, `seed = 20261209`)**: untuk mengukur latensi inferensi terisolasi, *compile time*, CPU, RAM, dan pelepasan resource tanpa bias I/O gambar.
2. **Crop wajah nonpersonal beranotasi dari dataset validasi lokal yang sudah ada (`work/eval_datasets/widerface_val/`, `WIDER FACE val`, CC BY-NC-ND 4.0)**:
   - Mengambil **30 crop ground-truth wajah tunggal frontal** dari manifest `S2_single_frontal_clean` (`DET-001` Lapis 2A, `seed = 20261208`) yang **bebas identitas personal**.
   - Digunakan murni untuk mengevaluasi **validitas titik koordinat geometris** (bukan klasifikasi/identifikasi).

### B. Skenario Pengujian Terukur
1. **Tahap 5C.1 — Audit & Benchmark Standalone `landmarks-regression-retail-0009`**:
   - Subproses bersih pada `OpenVINO CPU 2t FP32` (`ov_cpu_2t_fp32`) dan (bila didukung pada layer model `48×48`) `OpenVINO GPU FP32` (`ov_gpu_fp32`, `f32`, tanpa silent FP16). *(Catatan: apabila GPU OpenCL menolak input sekecil `48×48` atau lebih lambat dari CPU karena overhead kernel launch, hal tersebut dicatat jujur sebagai temuan.)*
   - **3 putaran × (10 warmup + 50 iterasi) = 150 sampel/perangkat**: ukur `compile_ms`, `warmup_ms`, latensi mean/median/P95/max, CPU (%), RAM RSS (`before_load`, `after_load`, `peak`, `after_close`), dan konsistensi koordinat CPU vs GPU (`MAE_norm` & `max_abs_diff_norm`).
2. **Tahap 5C.2 — Evaluasi Konsistensi Geometris pada 30 Crop Nonpersonal (`S2_single_frontal_clean`)**:
   - Memeriksa pada 30 crop wajah frontal teranotasi nonpersonal:
     - **Keterbatasan rentang & finiteness**: 100% koordinat finite dan berada di dalam `[0,0, 1,0]`.
     - **Urutan anatomis geometris wajah frontal**: `x_mata_kiri < x_mata_kanan`, `y_mata < y_hidung < y_mulut`, dan `x_mulut_kiri < x_mulut_kanan`.
     - **Uji transformasi *similarity alignment* `112 × 112` (hanya transformasi geometris, TIDAK diteruskan ke ArcFace)**: memverifikasi rasio keberhasilan `cv2.estimateAffinePartial2D` / `warpAffine` non-degeneratif (determinan > 0, tidak kolinear).
3. **Tahap 5C.3 — Uji Co-Residency Pola B (`YOLOv8 GPU FP32` + `landmarks-regression-retail-0009` dalam 1 `ov.Core`)**:
   - Dengan syarat RAM bebas sistem ≥ `500 MiB`, verifikasi bahwa `YOLOv8n-face` (`GPU FP32`) + `landmarks-regression-retail-0009` (`CPU 2t FP32`) dapat dimuat bersama di satu `ov.Core` tanpa crash `0xC0000005`, tanpa konflik DLL, dan melepas RAM saat penutupan.

---

## 4. Kriteria Kelulusan Terukur Tahap 5C (`L1`–`L6`)
| Kode | Kriteria | Target Kelulusan |
|---|---|---|
| **L1** | Provenance, Lisensi, & SHA-256 | Sumber resmi OpenVINO Model Zoo, lisensi **Apache-2.0**, SHA-256 `.xml` & `.bin` cocok 100% di luar Git |
| **L2** | Kontrak Tensor & Finiteness | Input `[1,3,48,48]` → Output `[1,10,1,1]`, 100% finite dan ter-normalisasi dalam `[0, 1]` pada 30 crop uji |
| **L3** | Validitas Geometri & Transformasi Alignment | ≥ `90%` (≥ `27/30`) crop frontal memenuhi urutan anatomis 5 titik (`mata`, `hidung`, `mulut`) dan `100%` menghasilkan transformasi affine non-degeneratif (`112×112`, tanpa meneruskan ke ArcFace) |
| **L4** | Performa Standalone (`CPU 2t FP32` / `GPU FP32`) | Latensi P95 landmark per wajah **`≤ 5,0 ms`** pada perangkat terbaik (atau dicatat terukur objektif), pelepasan resource `after_close` bersih |
| **L5** | Co-Residency Pola B (`YOLOv8 GPU` + `Landmark CPU`) | 3/3 putaran PASS tanpa crash (`0` crash), RAM bebas pasca-uji aman (`≥ 350 MiB`) |
| **L6** | Isolasi Baseline & Kepatuhan Ruang Lingkup | `cv_lab/`, `.venv` utama (`029b056b...df3`), model `YOLOv8`/`Deep SORT`, dan kamera (`stopped`) 100% tidak berubah; **tidak ada pencocokan identitas, biometrik, atau presensi** |

---

## 5. Batasan Ilmiah yang Dinyatakan Eksplisit Sebelum Pengujian
1. **Tanpa *ground-truth* koordinat landmark beranotasi piksel**: `WIDER FACE val` menyediakan bounding box wajah, bukan anotasi piksel 5-titik resmi, sehingga evaluasi Tahap 5C memverifikasi **konsistensi geometris-anatomis relatif dan keterbentukan transformasi alignment**, **bukan** galat piksel *Normalized Mean Error (NME)* terhadap label landmark manual.
2. **Evaluasi frontal terlebih dahulu**: skenario `S2_single_frontal_clean` menguji wajah frontal; ketahanan landmark pada pose ekstrem (*yaw/pitch* besar) atau oklusi berat belum diuji pada tahap ini.
3. **Bukan klaim pengenalan identitas**: keberhasilan memperoleh 5 titik koordinat dan transformasi geometris `112 × 112` **tidak** membuktikan akurasi `ArcFace` (`FAR/FRR`) maupun validitas sistem presensi.
4. **Hanya inferensi OpenVINO IR**: `landmarks-regression-retail-0009` berbentuk OpenVINO IR (`.xml/.bin`) yang menargetkan OpenVINO Runtime (lingkungan terisolasi `work/openvino-bench-venv`), bukan `.venv` utama.
