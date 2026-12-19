# Audit Kesenjangan & Roadmap Pekerjaan Berikutnya (Pasca-Checkpoint `D047`)

Tanggal: 9 Desember 2026  
Dasar: Finalisasi **Tahap 5A (`FINAL / PARTIAL`, `D047`)** — seluruh bukti Tahap 1 s.d. Tahap 5A dipertahankan utuh dan **tidak perlu diulang**.  
Status implementasi tahap berikutnya: **BELUM DIMULAI — Menunggu ACC Pengguna sebelum perubahan kode**.

---

## 1. Audit Pekerjaan yang Masih Diperlukan (Dipisahkan per Komponen)

### A. `YOLOv8n-face` (Detektor Wajah Anonim)
- **Sudah terbukti memadai (tidak perlu diulang)**:
  - Provenance, SHA-256 (`8d0bfb0c...c414`), startup warmup, 0 FP pada 30 negatif sintetis (`DET-001` Lapis 1), Precision `96,43%` / Recall `75,99%` / F1 `85,00%` / Mean IoU `81,60%` pada 150 `WIDER FACE val` (`DET-001` Lapis 2A), konsistensi numerik CPU vs GPU (`100%` count match, Box IoU `0,999999`), serta performa runtime CPU 2t & OpenVINO GPU FP32 (hingga soak 15 menit).
- **Yang masih diperlukan (belum teruji / terbuka)**:
  1. **Kalibrasi deskriptor kualitas gambar** (`laplacian_variance`, kecerahan, ukuran wajah minimum) berbasis data beranotasi agar status `thresholds: "NOT CALIBRATED"` dapat diganti dengan rekomendasi empiris terukur (bukan tebakan).
  2. **Evaluasi jarak fisik & pencahayaan ruangan nyata** (mis. 1 m, 2 m, 3 m; cahaya redup vs terang) secara anonim (tanpa identitas) untuk melengkapi keterbatasan Recall pada wajah kecil & oklusi (`~71,7%`).
  3. *(Catatan arsitektur terkait ArcFace)*: `yolov8n-face-lindevs.onnx` hanya mengeluarkan `[1,5,8400]` tanpa 5-point facial landmarks.

### B. `Deep SORT` (`deep-sort-realtime 1.3.2`, Mode `spatial_temporal`)
- **Sudah terbukti memadai (tidak perlu diulang)**:
  - 40/40 automated regression tests di kedua venv, 6/6 tracker sintetis GT (`P95 = 1,39 ms`), 9/9 pipeline `Engine` sintetis aktif (`P95 = 4,38 ms`), tracking aktif live objek sintetis (4C) & wajah sukarela 1 orang (5A: GPU `14,30 AI FPS` / `4,42×`, `0` gap, `0` duplikasi, P95 `5,06 ms`, reset mode `V6` PASS penuh).
- **Yang masih diperlukan (belum teruji / terbuka)**:
  1. **Verifikasi oklusi singkat bertanda waktu (*event-marked*) pada webcam nyata**: pada Tahap 5A, oklusi singkat (`V4`) tidak dipisahkan penanda waktunya dari segmen `V1`–`V4` 86–87 dtk, sehingga perlu tombol/penanda event anotasi waktu ringan (*marker*) pada skrip recorder (bukan kode produksi) untuk memverifikasi oklusi singkat secara presisi.
  2. **Investigasi kehilangan track setelah kemunculan kembali objek**: pada 5A, setelah kemunculan kembali sempat terjadi transisi track sementara (`"3" → "6"` pada CPU, `"2" → "3"` pada GPU) saat objek masih bergerak/berubah posisi — perlu observasi terukur apakah disebabkan jeda deteksi saat wajah miring/memasuki frame.
  3. **Evaluasi multi-objek nyata (2–3 objek/sukarelawan anonim)**: memverifikasi perilaku *ID switching* pada lintasan bersilangan nyata (di luar 1 objek tunggal).

### C. Kajian Teknis `ArcFace` (Terpisah — `NOT IMPLEMENTED — outside delivered scope`)
- **Status saat ini**: belum ada bobot ArcFace terpasang, belum ada ekstraksi embedding, belum ada gallery, **tidak ada klaim pengenalan identitas atau presensi**.
- **Yang masih diperlukan (tetap sebagai kajian teknis / keputusan penelitian terpisah sebelum implementasi apa pun)**:
  1. **Keputusan tata kelola & privasi (UU PDP)**: persetujuan tertulis subjek uji, kebijakan retensi/penghapusan vektor biometrik, dan pemisahan tegas dari laboratorium anonim saat ini.
  2. **Keputusan lisensi bobot**: bobot InsightFace pre-trained berlisensi *Non-Commercial Research Only* — perlu verifikasi kepatuhan untuk konteks penelitian akademik vs deployment pesantren.
  3. **Desain 5-point landmark alignment `112 × 112`**: memilih apakah menambah modul landmark ringan terpisah (mis. 5-point ONNX) di atas `YOLOv8n-face` tanpa merusak kontrak detektor saat ini.
  4. **Benchmark terisolasi `MobileFaceNet` (`w600k_mbf` ~13 MB) pada `i3-N305` (RAM 7,68 GB)**: hanya bila dan setelah keputusan privasi/lisensi memperoleh ACC terpisah.

---

## 2. Roadmap Pekerjaan Berikutnya (Direvisi `D048` — Prioritas ArcFace Terisolasi; Tanpa Mengulang Tahap 1–5A)

| Tahap | Fokus Spesifik (Inkremental) | Ruang Lingkup & Kriteria Selesai |
|---|---|---|
| **Tahap 5B** *(Prioritas Utama — Menunggu ACC Eksekusi)* | **Validasi Teknis ArcFace Terisolasi (`w600k_mbf.onnx`)** | Audit provenance/lisensi/SHA-256/kontrak `[1,3,112,112]→[1,512]`, benchmark subproses terisolasi `ORT CPU 2t FP32` vs `OpenVINO GPU FP32` (startup, warmup, mean/P95, CPU, RAM, pelepasan resource, konsistensi numerik, co-residency RAM bersama `YOLOv8`) di `work/openvino-bench-venv`. Tanpa registrasi biometrik, tanpa pencocokan identitas, tanpa presensi (`PROJECT_BRAIN/STAGE5B_ARCFACE_ISOLATED_DESIGN.md`). |
| **Tahap 5C** *(Lab Anonim)* | **Uji Oklusi Bertanda Waktu (*Event-Marked*), Re-Entry, & Multi-Objek Anonim (2–3 Objek)** | Menambah penanda waktu event (`mark_occlusion`, `mark_reentry`) pada skrip recorder saja (tanpa ubah `cv_lab/`), menguji oklusi singkat terukur & 2–3 objek anonim pada GPU FP32 vs CPU 2t. |
| **Tahap 5D** *(Lab Anonim)* | **Kalibrasi Deskriptor Kualitas Gambar & Jarak Fisik Anonim** | Mengukur distribusi `laplacian_variance`, kecerahan, dan ukuran bounding box pada jarak 1 m / 2 m / 3 m (tetap tanpa menyimpan foto/identitas) untuk menetapkan ambang kualitas terkalibrasi berbasis data. |

---

## 3. Aturan Transisi
- Tidak ada perubahan kode, model, konfigurasi, maupun dependency yang dilakukan pada checkpoint `D047` ini.
- Kamera tetap **`stopped`**, backend default tetap **`ONNX Runtime CPU 2t FP32`**, dan seluruh bukti Tahap 1–5A dipertahankan utuh.
- Menunggu **ACC pengguna** untuk memilih tahap berikutnya (mis. **Tahap 5B**, **Tahap 5C**, atau berhenti pada cakupan laboratorium anonim saat ini).
