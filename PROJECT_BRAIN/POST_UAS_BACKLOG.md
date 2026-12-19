# Post-UAS Backlog — Pekerjaan Ditunda Setelah UAS (21 Desember 2026)

> [!NOTE]
> Daftar di bawah menampung seluruh penelitian, audit mendalam, dan optimasi non-blocking yang **ditunda sementara** agar tim berfokus penuh pada kelengkapan fungsional UAS (**Senin, 21 Desember 2026**). Seluruh bukti mentah, hasil pengujian negatif, status **`CAM-007 FINAL / PARTIAL`** (termasuk `K7-4 PARTIAL` / sub-kriteria gap `FAIL`), serta protokol yang sudah disusun tetap dipertahankan utuh tanpa modifikasi.

---

## 1. Item Penelitian & Audit yang Ditunda

| ID | Pekerjaan Ditunda | Referensi / Bukti Saat Ini | Alasan Penundaan |
|---|---|---|---|
| **PU-01** | **`CAM-007A` — Pengaruh Pantulan Cahaya pada Permukaan Plastik** | [D061_CAM007A_REFLECTION_PROTOCOL.md](D061_CAM007A_REFLECTION_PROTOCOL.md) *(persiapan `cam007a_a1` dibatalkan sebelum merekam tanpa menghapus dokumen)* | Studi kausal komparatif `3+3` kondisi pantulan cahaya tidak menghambat demonstrasi fungsi kamera utama UAS |
| **PU-02** | **`CAM-007B` & Investigasi Mendalam `PREVIEW-001`** | [D061_CAM007B_LATENCY_MEMORY_AUDIT_PLAN.md](D061_CAM007B_LATENCY_MEMORY_AUDIT_PLAN.md), [`PREVIEW-001`](BUG_TRACKER.md) (`R3`: gap `615,644 ms`, `proc 558,4946 ms`, `det 695,9051 ms`, `+38,95 MiB`) | Stall sesaat tunggal (`0,1%` dari `2.878` frame `CAM-007`) tidak menghentikan kamera, deteksi tetap `100%`; audit OS/allocator dijalankan pasca-UAS |
| **PU-03** | **Optimasi Pencahayaan Lanjutan & Kalibrasi Threshold Kualitas** | `quality_thresholds = "NOT CALIBRATED"`, [FINAL_REPORT_STAGE1_TO_6.md](FINAL_REPORT_STAGE1_TO_6.md) (`QUAL-001`) | `cv_lab` berfungsi deskriptif tanpa memblokir aliran preview, deteksi, dan tracking anonim |
| **PU-04** | **Audit Lanjutan `MON-001` (`CPU 403,2%` Burst Monitoring)** | [`MON-001`](BUG_TRACKER.md) (`row 986` `d061_cam001_003_monitoring.csv`) | Preview tetap stabil (`15,842 FPS`, `0` gap `> 500 ms`); non-blocking |
| **PU-05** | **Benchmark & Optimasi Throughput Jangka Panjang (`SOAK-001`) / `CV-002`** | [`SOAK-001`](BUG_TRACKER.md) (`CPU 15m 3,45 AI FPS`), [`CV-002`](BUG_TRACKER.md), [D061_TRACKING_JITTER_REPORT.md](D061_TRACKING_JITTER_REPORT.md) *(jika belum tuntas pasca `CAM-008..012`)* | Backend opsional `OpenVINO GPU FP32` tersedia (`~14–16 AI FPS`), dan soak test tidak menghambat demonstrasi fungsi UAS |
| **PU-06** | **Integrasi Pipeline Lanjutan (`Stage 5C` Landmark / `Pola B` Hybrid)** | [`LANDMARK-001`](BUG_TRACKER.md), [`ARCFACE-001`](BUG_TRACKER.md) | Di luar cakupan demonstrasi CV anonim UAS (ArcFace tetap uji inferensi terisolasi; tidak ada pencocokan identitas wajah) |
| **PU-07** | **Evaluasi Ulang `CAM-008` Skenario Satu Subjek Murni** | [`d061_cam008_tracking_stability_20261218_164943.*`](benchmarks/d061/d061_cam008_tracking_stability_20261218_164943.csv), [`DECISION_LOG.md`](DECISION_LOG.md) (`D062-C8`) | Subjek utama `PASS & ACC` (`167/167` pada `track_id="2"`, `0` switch/loss), namun terdeteksi objek wajah kecil latar (`66,3×77,0 px`) sehingga kepatuhan skenario satu subjek berstatus `PARTIAL`; diulang setelah UAS tanpa objek latar |
| **PU-08** | **Evaluasi Ulang `CAM-009` dengan Jendela Lebih Panjang (`60 dtk`)** | [`d061_cam009_occlusion_20261218_175606.*`](benchmarks/d061/d061_cam009_occlusion_20261218_175606.csv), [`DECISION_LOG.md`](DECISION_LOG.md) (`D062-C10`) | `CAM-009` difinalisasi `FINAL / PARTIAL` (`KO-1/4/5 PASS`, `KO-2/3 PARTIAL`): oklusi #1 (`1,756 s`) terekam penuh mempertahankan `track_id="1"`, sedangkan pemulihan oklusi #2 (`track_ids=["2"]`) teramati di luar jendela `45 s`; diulang pasca-UAS dengan durasi `60 s` agar kedua siklus oklusi terekam utuh |
| **PU-09** | **Audit Penurunan AI Throughput pada `CAM-010` vs `CAM-008/009`** | [`d061_cam010_reentry_20261218_180222.csv`](benchmarks/d061/d061_cam010_reentry_20261218_180222.csv), [`DECISION_LOG.md`](DECISION_LOG.md) (`D062-C11`) | `CAM-010` mencatat `3,3135 AI FPS` (`det mean 292,8577 ms`) lebih rendah dibanding `CAM-008` (`5,1232 AI FPS`, `190,1906 ms`) & `CAM-009` (`4,9546 AI FPS`, `194,4478 ms`); akar penyebab belum ditetapkan tanpa bukti diagnostik dan ditunda pasca-UAS |
| **PU-10** | **Konfirmasi Visual Lampu Indikator (`KS-7`/`KR12-7`), Audit CPU `+3 s` Teardown (`CAM-012`), & Uji Memori Jangka Panjang** | [`d061_cam011_stop_cycles_20261218_181035_meta.json`](benchmarks/d061/d061_cam011_stop_cycles_20261218_181035_meta.json), [`d061_cam012_resource_release_20261218_181935_meta.json`](benchmarks/d061/d061_cam012_resource_release_20261218_181935_meta.json), [`DECISION_LOG.md`](DECISION_LOG.md) (`D062-C12F`) | Melengkapi konfirmasi visual lampu indikator kamera mati pasca-stop (`KR12-7`/`KS-7`), mengaudit CPU `+3 dtk` pasca-stop (`17,7–20,8% > 5%` sebelum *post-settle* `1,03%`), serta menjalankan uji memori siklus lebih panjang (tidak mengklaim bebas *memory leak* mutlak hanya dari 3 siklus) |

---

## 2. Catatan Pemeliharaan Bukti
- **`CAM-007` tetap berstatus resmi `FINAL / PARTIAL`** dan **tidak** dinaikkan ke `PASS`.
- Seluruh 9 berkas mentah `CAM-007` (`R1–R3`), 4 grafik `CAM-007`, serta seluruh entri [`BUG_TRACKER.md`](BUG_TRACKER.md) dipertahankan utuh hingga dikerjakan kembali sesudah UAS.
