# Protokol & Checklist Manual — Tahap 5A (Validasi Tracking Anonim Sukarela — Wajah Peneliti)

Tanggal persiapan: 9 Desember 2026  
Dasar checkpoint: `D044` (Tahap 1–4D selesai; seluruh kode, model, konfigurasi, parameter tracker, dan dependency dipertahankan utuh).  
Status pelaksanaan fisik Tahap 5A: **`NOT TESTED` (Menunggu ACC / eksekusi manual peneliti; kamera tetap `stopped`)**.

---

## 1. Batasan Etika & Privasi Wajib
- Pengujian dilakukan secara **sukarela menggunakan wajah peneliti sendiri** (1 orang) khusus untuk mengevaluasi **deteksi wajah (`YOLOv8n-face`) dan pelacakan anonim (`Deep SORT spatial_temporal`)**.
- **Tanpa pencocokan identitas**: tidak ada ArcFace, tidak ada ekstraksi embedding biometrik, tidak ada gallery, dan tidak ada presensi.
- **Tanpa penyimpanan media**: recorder hanya menyimpan telemetry numerik (`CSV v2`, 26 kolom) dan metadata track anonim sementara (`obs.jsonl`: `session`, `face_count`, `track_count`, `track_ids`, `detection_ms`, `tracking_ms`) — **0 foto, 0 video, 0 crop wajah, 0 identitas**.

---

## 2. Variabel Terkunci
- Detektor: `models/yolov8n-face-lindevs.onnx` (`SHA-256: 8d0bfb0c...c414`), `input_size = 640`, `conf = 0.4`, `nms_iou = 0.45`, kamera `1920 × 1080`.
- Tracker: `deep-sort-realtime 1.3.2`, mode **`spatial_temporal`** (`max_age=15, n_init=3, nn_budget=30, max_iou_distance=0.7`).
- Perbandingan backend: **`ONNX Runtime CPU 2t FP32`** (default) vs **`OpenVINO GPU FP32`** (opsional terverifikasi).

---

## 3. Enam Skenario Uji Sukarela (`V1`–`V6`) — ~2 Menit per Backend
| Skenario | Langkah Peneliti di Depan Webcam | Fokus Evaluasi |
|---|---|---|
| **V1 — Diam Frontal (15–20 dtk)** | Duduk tenang menghadap kamera (jarak ~60–80 cm). | Konfirmasi `Wajah = 1`, `Track aktif = 1`, kestabilan ID awal. |
| **V2 — Pergerakan Alami (25–30 dtk)** | Geser kepala/badan perlahan ke kiri → kanan → tengah, lalu sedikit maju–mundur. | Kontinuitas track & kejadian *ID switching* (CPU vs GPU). |
| **V3 — Variasi Pose Ringan (15–20 dtk)** | Menoleh ringan kiri/kanan (~20–30°) dan menunduk/menengadah ringan. | Ketahanan deteksi `YOLOv8n-face` & kontinuitas track pada pose alami. |
| **V4 — Oklusi Singkat (~0,5–0,8 dtk)** | Tutup sebagian/seluruh wajah singkat dengan tangan/kertas < 1 detik, lalu buka kembali. | Pemertahanan `track_id` di bawah `max_age = 15` frame. |
| **V5 — Keluar Frame / Expiry (≥ 6 dtk)** | Keluar dari frame kamera selama 6–7 detik hingga `Track aktif = 0`, lalu masuk kembali 8–10 detik. | Expiry bersih (`Track aktif = 0`) & pembentukan `track_id` baru. |
| **V6 — Reset Mode & Stop** | Pindah ke `Monitoring` (5–6 dtk) → kembali ke `Lab aktif` (5–8 dtk, cek `Sesi observasi` berubah) → klik **Hentikan**. | Isolasi sesi (`0` AI/tracking saat Monitoring, `session` baru) & lampu webcam mati. |

---

## 4. Metrik Evaluasi Wajib
1. **Kontinuitas track & jumlah *ID switching*** (dari timeline 4 Hz `obs.jsonl`), serta **duplikasi (`max_track_count`)**.
2. **Preview backend FPS**, **Preview browser FPS** (catatan manual), dan **gap preview >300 ms**.
3. **AI throughput (FPS)** berbasis counter `Δai_inference_count`.
4. **Detection latency** mean/P95 dan **Tracking latency aktif** (`face_count ≥ 1`) mean/P95 (target `≤ 10 ms`).
5. **CPU proses (%)**, **RAM proses (MiB)**, **fallback (`False`)**, dan **error (`0`)**.

---

## 5. Checklist Pengujian Manual (Setelah ACC Mulai)
1. Pastikan server lokal `http://127.0.0.1:8765` aktif (`State = stopped`, `Backend = onnxruntime_cpu`, `models.yolov8 = READY`, `models.deep_sort = READY`) dan recorder `scripts/record_stage4c_tracks.py` menampilkan `RECORDER_READY`.
2. **Sesi 1 — CPU (`cpu_5a`)**: buka `http://127.0.0.1:8765` (Ctrl+F5) → pastikan `Mode = lab_active`, `Backend = onnxruntime_cpu` → klik **Mulai kamera** → jalankan urutan **V1 → V2 → V3 → V4 → V5 → V6** → klik **Hentikan** (lampu mati).
3. **Sesi 2 — GPU (`gpu_5a`)**: setelah analisis CPU selesai, beralih ke `OpenVINO GPU · FP32` (`Status fallback = Tidak`) → nyalakan recorder `gpu_5a` → klik **Mulai kamera** → ulangi urutan **V1 → V2 → V3 → V4 → V5 → V6** dengan pencahayaan & jarak yang sama → klik **Hentikan**.
4. Kembalikan backend ke **`ONNX Runtime CPU · 2t FP32`** dan pastikan `State = stopped`.
