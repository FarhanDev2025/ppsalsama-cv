# Rancangan Tahap 5B — Validasi Teknis ArcFace Terisolasi (Read-Only Audit & Desain)

Tanggal penyusunan: 9 Desember 2026  
Keputusan terkait: `D048` (ACC `D047` & Revisi Roadmap — Prioritas Tahap 5B ArcFace Terisolasi)  
Status pelaksanaan: **BELUM DIMULAI — `NOT TESTED` (Menunggu ACC pengguna sebelum unduh model & eksekusi benchmark terisolasi)**

---

## 1. Audit Kesiapan Perangkat & Lingkungan
- **Hardware**: `Intel(R) Core(TM) i3-N305` (8c/8t), `Intel(R) UHD Graphics` (`31.0.101.5081`), RAM total `7,68 GiB` (`8,25 GB`), **RAM bebas saat audit `1,00 GB` (`87,9%` terpakai)**, disk `C:` bebas `35,03 GB`.
- **Environment terisolasi**: `work/openvino-bench-venv` sudah memiliki `OpenVINO 2026.5.0` (`DEVICES = ['CPU', 'GPU']`), `onnxruntime`, `numpy`, `opencv-python`, `psutil` — **tidak perlu memasang dependency baru** dan **`.venv` utama (`029b056b...df3`) tetap 100% utuh**.
- **Server lokal**: `127.0.0.1:8765` (`PID 20920`) tetap **`state = "stopped"`**, `actual_backend = "onnxruntime_cpu"`, `threads = 2`, `arcface = NOT IMPLEMENTED — outside delivered scope`.

---

## 2. Audit Kandidat Model ArcFace Ringan
| Kandidat | Sumber Resmi | Ukuran File | Lisensi Bobot | Kontrak Tensor | Kelayakan di `i3-N305` (7,68 GiB RAM) |
|---|---|---:|---|---|---|
| **`w600k_mbf.onnx` (MobileFaceNet, dari `buffalo_sc.zip` v0.7)** — **Rekomendasi Utama** | `https://github.com/deepinsight/insightface/releases/tag/v0.7` | **~13,6 MB** (`buffalo_sc.zip` ~16 MB) | **Non-Commercial Research Only** (kode InsightFace MIT; bobot WebFace600K non-komersial) | Input: `float32 [1, 3, 112, 112]` RGB `(x-127.5)/128.0` → Output: `float32 [1, 512]` | **LAYAK** — ukuran paling ringan, aman untuk sisa RAM ~1,0 GB & co-residency bersama `YOLOv8n-face` |
| `w600k_r50.onnx` (ResNet50, `buffalo_l.zip` v0.7) | `https://github.com/deepinsight/insightface/releases/tag/v0.7` | ~166 MB | Non-Commercial Research Only | `float32 [1, 3, 112, 112]` → `float32 [1, 512]` | **RISIKO RAM TINGGI** — 12× lebih besar, berisiko menekan RAM saat co-residency GPU |
| `arcfaceresnet100-8.onnx` (ONNX Model Zoo) | `https://github.com/onnx/models` | ~249 MB | Apache-2.0 (repo ONNX Model Zoo) | `float32 [1, 3, 112, 112]` → `float32 [1, 512]` | **TIDAK LAYAK** — terlalu berat (~249 MB, opset lama 8) untuk `i3-N305` |

- **Penyimpanan & SHA-256**: setelah ACC, `buffalo_sc.zip` diunduh dari rilis resmi GitHub `deepinsight/insightface` ke lokasi **di luar Git** (`work/eval_models/arcface/`), lalu hanya `w600k_mbf.onnx` yang diekstrak, dihitung **SHA-256 aktualnya**, dan diverifikasi kontrak tensor mentahnya secara programatis (tidak mengubah `models/` dan tidak masuk paket source-only).

---

## 3. Rancangan Pengujian Inferensi Terisolasi Tahap 5B
- **Ruang lingkup ketat**: **HANYA** verifikasi pemuatan model, kontrak tensor, performa komputasi, konsistensi numerik CPU vs GPU, dan pelepasan resource menggunakan **tensor sintetis nonbiometrik deterministik (`seed = 20261209`, shape `[1, 3, 112, 112]`, `float32`)**.
- **Larangan tegas**: **TIDAK ada** registrasi biometrik, gallery, pencocokan identitas, foto/video orang, integrasi ke server `cv_lab/`, maupun klaim presensi.
- **Protokol subproses terisolasi** (`scripts/benchmark_arcface_isolated.py`, dijalankan pada `work/openvino-bench-venv`, subproses bersih terpisah per konfigurasi & putaran seperti Tahap 2B.1):
  1. **Konfigurasi 1 — `ort_cpu_2t_fp32`**: `ONNX Runtime CPUExecutionProvider`, `intra_op=2, inter_op=1`, FP32.
  2. **Konfigurasi 2 — `ov_gpu_fp32`**: `OpenVINO Runtime`, device `GPU` (`['GPU.0']`), **`INFERENCE_PRECISION_HINT = f32`** (terverifikasi `<Type: 'float32'>`, tanpa silent FP16!).
  3. **Putaran & sampel**: **3 putaran × (10 warmup + 50 iterasi pengukuran) = 150 sampel/konfigurasi**, disertai pengukuran:
     - *Cold* & *warm* startup/compile time (ms)
     - Latensi inferensi mean, median, P95, max (ms)
     - CPU proses (%)
     - **RAM RSS terisolasi (MiB)**: `before_load`, `after_load`, `peak_during_run`, dan `after_close` (verifikasi pelepasan resource)
     - **Konsistensi numerik CPU FP32 vs GPU FP32**: *cosine similarity* antar-vektor `[1, 512]` pada input sintetis identik, `max_abs_diff`, `MAE`, serta verifikasi finite & non-zero L2 norm (`> 1e-6`).
  4. **Uji Co-Residency RAM (1 subproses terpisah)**: memuat `models/yolov8n-face-lindevs.onnx` + `w600k_mbf.onnx` bersama pada `OpenVINO GPU FP32` (dan pada `ORT CPU 2t`) untuk mengukur total RSS gabungan dan memastikan masih aman di bawah batas RAM 7,68 GiB.

---

## 4. Kriteria Kelulusan Terukur Tahap 5B (`A1`–`A6`)
| Kode | Kriteria | Target Kelulusan |
|---|---|---|
| **A1** | Provenance, Lisensi, & Integritas | Sumber resmi GitHub `deepinsight/insightface` v0.7, ukuran file terverifikasi (~13,6 MB), lisensi *Non-Commercial Research Only* terdokumentasi, SHA-256 tercatat |
| **A2** | Kontrak Tensor & Validitas Numerik | Input `[1, 3, 112, 112]` FP32 → Output `[1, 512]` FP32; 100% finite, L2 norm > `1e-6` |
| **A3** | Kompatibilitas Dual Backend | Berjalan sukses pada `ORT CPU 2t FP32` maupun `OpenVINO GPU FP32` (`['GPU.0']`, `<Type: 'float32'>` tanpa silent FP16) |
| **A4** | Konsistensi Numerik CPU vs GPU | Cosine similarity vektor keluaran CPU FP32 vs GPU FP32 **`≥ 0,9999`** dan `max_abs_diff ≤ 1e-3` pada input identik |
| **A5** | Performa & Keamanan RAM (`i3-N305`) | Latensi P95 terukur stabil, pelepasan resource `close()` bersih tanpa crash, dan uji co-residency `YOLOv8 + w600k_mbf` menyisakan RAM sistem aman (tidak OOM) |
| **A6** | Isolasi Baseline & Batas Klaim | `.venv` utama (`029b056b...df3`), kode `cv_lab/`, konfigurasi YOLOv8/Deep SORT, dan kamera (`stopped`) 100% tidak berubah; **tidak ada klaim pengenalan identitas atau presensi** |

---

## 5. Batas Klaim Ilmiah Wajib
Lulusnya `A1`–`A6` hanya membuktikan **kelayakan teknis pemuatan & inferensi terisolasi `w600k_mbf.onnx` pada perangkat `i3-N305`**. Status pengenalan identitas (`FAR/FRR`, *5-point alignment*, pencocokan wajah nyata, presensi) tetap **`NOT TESTED` / `NOT IMPLEMENTED`**.
