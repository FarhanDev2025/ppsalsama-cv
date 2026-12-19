# Audit Teknis Terpisah — Arsitektur, Lisensi, & Kompatibilitas ArcFace

Tanggal audit: 9 Desember 2026  
Jenis audit: **Read-Only / Teoretis & Arsitektural** (tanpa instalasi bobot, tanpa perubahan kode, tanpa implementasi pengenalan identitas).  
Status implementasi aktual pada proyek ini: **`NOT IMPLEMENTED — outside delivered scope`**.  
**Peringatan ilmiah**: ArcFace **belum dipasang dan belum diuji**; dokumen ini **tidak mengklaim** keberhasilan pengenalan identitas ataupun validitas presensi.

---

## 1. Status Komponen Saat Ini
- `/api/status` melaporkan `"arcface": "NOT IMPLEMENTED — outside delivered scope"`.
- Tidak ada bobot ArcFace ONNX di folder `models/`, tidak ada ekstraksi embedding 512-dim, tidak ada database/gallery vektor biometrik, dan tidak ada endpoint registrasi atau pencocokan identitas pada `cv_lab/`.

---

## 2. Audit Arsitektur & Celah Integrasi Pipeline
1. **Kontrak input/output standar ArcFace ONNX** (mis. keluarga InsightFace `w600k_r50.onnx` / `w600k_mbf.onnx` / MobileFaceNet):
   - Input: citra wajah **ter-align (`5-point similarity transform`)** berukuran **`112 × 112`**, RGB, NCHW, FP32, normalisasi `(pixel - 127.5) / 128.0`.
   - Output: vektor fitur `float32 [1, 512]` (dinormalisasi L2 untuk perbandingan *cosine similarity*).
2. **Temuan Celah Arsitektur Kritis terhadap Detektor Terkunci**:
   - Detektor terkunci saat ini (`models/yolov8n-face-lindevs.onnx`) mengeluarkan tensor `[1, 5, 8400]` — hanya **4 koordinat bounding box + 1 skor kelas `face`**, **TANPA 5-point facial landmarks** (mata kiri, mata kanan, hidung, sudut mulut kiri, sudut mulut kanan).
   - Menjalankan ArcFace pada crop bounding box mentah tanpa *5-point alignment* diketahui menurunkan akurasi pemisahan identitas secara signifikan, terutama saat rotasi kepala (*roll/yaw*).
   - **Implikasi teknis**: bila di masa depan penelitian melangkah ke tahap identifikasi (di luar ruang lingkup deliverable laboratorium anonim saat ini), diperlukan salah satu dari: (a) modul *lightweight 5-point landmark alignment* terpisah pasca-deteksi, atau (b) evaluasi detektor wajah yang menyediakan 5 landmark dengan audit lisensi dan benchmark ulang terpisah.
3. **Alur integrasi teoretis (bila pernah diimplementasikan di masa depan)**:
   - `YOLOv8n-face` → `Deep SORT spatial_temporal` (ephemeral `track_id`) → *5-point alignment* → `ArcFace` hanya pada frame berkualitas baik per `track_id` (bukan setiap frame preview) agar beban komputasi terkendali.

---

## 3. Audit Lisensi & Kepatuhan Privasi
| Komponen | Lisensi Kode | Lisensi Bobot / Data | Catatan Kepatuhan |
|---|---|---|---|
| `InsightFace` (ArcFace) | MIT (repositori kode) | **Non-Commercial Research Only** (bobot `buffalo_l` / `buffalo_s` / `w600k_*` berbasis WebFace600K / MS1MV3) | **Tidak boleh** langsung dipakai untuk deployment komersial/produksi tanpa lisensi khusus atau pelatihan ulang pada dataset berlisensi sesuai. |
| `YOLOv8n-face` Lindevs | MIT (repo penerbit) | Metadata ONNX **AGPL-3.0** (Ultralytics 8.3.27) | Sudah dicatat pada `THIRD_PARTY_NOTICES.md`; kewajiban distribusi AGPL berlaku jika sistem didistribusikan bersama bobot. |
| Privasi Biometrik (UU PDP) | — | Data biometrik spesifik | Embedding wajah untuk pengenalan individu nyata merupakan data pribadi spesifik; memerlukan persetujuan eksplisit, tata kelola retensi/penghapusan, dan kontrol keamanan terpisah (bukan bagian dari lab anonim ini). |

---

## 4. Audit Kompatibilitas Perangkat Keras & Runtime (`i3-N305` + `Intel UHD Graphics` + 7,68 GB RAM)
- **Kompatibilitas format**: model ArcFace ONNX static FP32 `[1,3,112,112]` secara teknis kompatibel dengan `ONNX Runtime CPU` maupun `OpenVINO GPU FP32` (tidak memerlukan PyTorch/CUDA).
- **Kendala RAM perangkat (7,68 GB total, sisa tipikal ~0,7–1,0 GB)**:
  - Pipeline `YOLOv8n-face` + `Deep SORT` pada `OpenVINO GPU FP32` saat ini mengonsumsi ~`230–370 MiB` RAM proses.
  - Varian berat seperti **`w600k_r50.onnx` (ResNet50, ~166 MB file)** berpotensi menambah `~250–400 MiB` RAM runtime dan berisiko menekan sisa RAM sistem pada perangkat 7,68 GB.
  - Varian ringan seperti **`MobileFaceNet / w600k_mbf.onnx` (~13 MB file)** jauh lebih realistis dari sisi memori dan latensi pada kelas `Intel Core i3-N305`.
- **Performa & akurasi ArcFace**: **`NOT TESTED`** (belum ada pengujian latensi, RAM aktual, FAR/FRR, maupun pengenalan identitas pada perangkat ini).
