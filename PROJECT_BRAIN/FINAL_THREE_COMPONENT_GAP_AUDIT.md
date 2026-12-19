# Audit Kesenjangan Akhir Tiga Komponen (Checkpoint `D052`)

Tanggal: 9 Desember 2026  
Dasar: Finalisasi **Tahap 5B.2 (`FINAL / PASS` pada cakupan pengujian inferensi terisolasi)**, mempertahankan **Tahap 5B (`PARTIAL`, crash dual-GPU `0xC0000005`)**, **Tahap 5B.1 (`single_runtime_hetero_hybrid` Pola B `3/3 PASS`)**, dan seluruh bukti **Tahap 1–5A** tanpa mengulang benchmark yang sudah selesai.

---

## 1. Peta Status & Kesenjangan per Komponen

| Komponen | `MODEL VERIFIED` | `LIVE TESTED` | `INTEGRATED` | Apa yang Sudah Terbukti | Kesenjangan Tersisa (Belum Diuji / Terbuka) |
|---|---|---|---|---|---|
| **`YOLOv8n-face`** (`yolov8n-face-lindevs.onnx`) | **YA** | **YA** | **YA** | Provenance/SHA-256 (`8d0bfb0c...c414`), `DET-001` 7/7 PASS (Lapis 1 `0` FP; Lapis 2A F1 `85,00%`), soak 15m GPU `15,88 AI FPS` (`0` gap), live 4C/5A (`54,3 ms` GPU vs `295,9 ms` CPU, GPU `4,42×`) | 1. Deskriptor kualitas (`laplacian_variance`, kecerahan, ukuran) belum dikalibrasi (`NOT CALIBRATED`).<br>2. Jarak fisik (1–3 m) & multi-wajah ruangan pesantren belum diuji.<br>3. Tidak mengeluarkan *5-point facial landmarks*.<br>4. Soak CPU 15m `3,45 < 4,5 AI FPS`. |
| **`Deep SORT` Anonim** (`deep-sort-realtime 1.3.2`, `spatial_temporal`) | **YA** | **YA** | **YA** | 6/6 sintetis GT (`P95 = 1,39 ms`), 9/9 pipeline `Engine` aktif (`P95 = 4,38 ms`), live 4C/5A (`P95 = 4,15–5,50 ms`, `0` duplikasi, track `"1"` utuh `86,5–89,3 s` di GPU, reset `V6` PASS) | 1. Oklusi singkat bertanda waktu (*event-marked*) belum terpisah dari segmen kontinu.<br>2. Kehilangan track sementara pasca *re-entry* (`"3"→"6"` CPU, `"2"→"3"` GPU).<br>3. *ID switching* pada CPU FPS rendah (`3,21 AI FPS`, 4C).<br>4. Multi-orang nyata (2–3+ orang bersilangan) di ruangan pesantren **`NOT TESTED`**. |
| **`ArcFace`** (`w600k_mbf.onnx`, MobileFaceNet) | **YA** | **BELUM** (`False`) | **BELUM** (`False`) | Provenance `buffalo_sc.zip` (`9cc6e4a7...9eb4f`), `[1,3,112,112]→[1,512]` FP32, dashboard terisolasi PASS (`GPU 6,92 ms` vs `CPU 25,16 ms`, **3,64×**, −72,51%), konsistensi `cosine = 1,0`, **Pola B `single_runtime_hetero_hybrid`** `3/3 PASS` (`65,81 ms`, CPU `128,5%`) | 1. Dual-GPU `0xC0000005` crash (`D049`); Pola A DLL sensitif urutan import (`D050`).<br>2. **Belum ada *5-point landmark alignment* `112×112`**. <br>3. **Belum ada evaluasi FAR/FRR/threshold pencocokan**. <br>4. **Belum terintegrasi** ke `cv_lab/` (`NOT IMPLEMENTED`); tidak ada registrasi biometrik/presensi; lisensi bobot *Non-Commercial Research Only*; tata kelola UU PDP belum ditetapkan. |

---

## 2. Rekomendasi Langkah Berikutnya (Tanpa Mengulang Tahap 1–5B.2)
Pilih salah satu jalur sesuai prioritas penelitian Anda (semua menunggu ACC terpisah sebelum eksekusi):

1. **Jalur A — Penyempurnaan Laboratorium Anonim (Tahap 5C/5D, Paling Siap & Bebas Risiko Biometrik)**:
   - Melakukan uji **oklusi singkat bertanda waktu** & **2–3 objek/sukarelawan anonim** pada `OpenVINO GPU FP32` + kalibrasi deskriptor kualitas gambar pada jarak 1 m / 2 m / 3 m (tanpa menyimpan foto, embedding, atau identitas).
2. **Jalur B — Audit & Desain *5-Point Facial Alignment* Terisolasi (Prasyarat Teknis Sebelum Identifikasi)**:
   - Mengaudit model landmark ringan 5-titik (mis. `det_500m.onnx` dari arsip `buffalo_sc.zip` yang sudah ada, atau estimator 5-point ringan lain) dan menguji rantai terisolasi `YOLOv8/deteksi → 5-point alignment → w600k_mbf.onnx` dengan **Pola B (`single_runtime_hetero_hybrid` dalam 1 `ov.Core`)** agar *constraint* alignment terpecahkan sebelum memutuskan eksperimen FAR/FRR.
3. **Jalur C — Penutupan Riset Laboratorium Lokal Saat Ini**:
   - Apabila tujuan penelitian tahap ini berhenti pada validasi laboratorium CV lokal anonim + studi kelayakan inferensi terisolasi 3 komponen, seluruh artefak, dashboard, 42/42 automated tests, dan laporan telah lengkap dan siap digunakan.
