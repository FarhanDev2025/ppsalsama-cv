# Roadmap dan Batas Penerimaan (`D060`, `v0.3.1` — 18 Desember 2026)
> [!NOTE]
> **Status Aktual (`D060`)**: Sebagian besar fase infrastruktur lab pada peta awal di bawah (Fase 1, 2/1080p, 3/DET-001, 4/`spatial_temporal`, 10/Dual-Mode, 11/API+Dashboard, 12/CPU vs OpenVINO GPU, serta studi terisolasi ArcFace 5B & Landmark 5C) telah dilaksanakan dan tercatat pada **`PROJECT_BRAIN/FINAL_REPORT_STAGE1_TO_6.md`**. Fase biometrik (Fase 5/ArcFace presensi, 6/5-pose, 8/pipeline live terintegrasi, 9/multi-face recognition) tetap **`NOT IMPLEMENTED`**.

## Peta Awal Tahapan Proyek (Historis Pra-Tahap 2)
Update serah-terima: lihat ANTIGRAVITY_HANDOFF.md untuk urutan berikutnya dan checkpoint terbaru. Fase2: preview fisik1920x1080 telah dijalankan pengguna, reconnect/soak belum lulus penuh. Fase3: bobot nyata dan smoke berhasil; pengguna mengonfirmasi kotak hijau pada wajahnya; akurasi belum diukur. Tabel berikut merupakan pemetaan awal, bukan alasan mengulang pekerjaan yang sudah tercatat berhasil.
Fase asli dipertahankan agar tidak menyesatkan tentang cakupan.

| Fase | Pekerjaan | Kriteria penerimaan | Status |
|---|---|---|---|
| 0 | Audit lingkungan | Audit Python/workspace terdokumentasi; hardware terverifikasi | PARTIAL — audit CIM dibatasi |
| 1 | Struktur dan environment | Paket terisolasi dapat diimpor dan dependency konsisten | IMPLEMENTED — hasil test di TEST_RESULTS |
| 2 | Kamera USB | Start/stop/reconnect dan 1080p diuji fisik | PARTIAL — fake capture diuji; USB NOT TESTED |
| 3 | YOLOv8-face | Bobot sah dan inference nyata + ground truth | PARTIAL — adapter tersedia; bobot NOT TESTED |
| 4 | Deep SORT | ID asosiasi dan descriptor nyata stabil | PARTIAL — algoritme sintetis; descriptor nyata NOT TESTED |
| 5 | ArcFace | Pengenalan identitas | NOT IMPLEMENTED — batas ruang lingkup bantuan |
| 6 | Registrasi lima pose | Semua pose memenuhi syarat sebelum selesai | NOT IMPLEMENTED — registrasi biometrik tidak disertakan |
| 7 | Kualitas wajah | Kualitas dan pose terkalibrasi | PARTIAL — ukuran deskriptif; pose/oklusi NOT IMPLEMENTED |
| 8 | Pipeline tiga model | YOLO + Deep SORT + ArcFace berjalan | NOT IMPLEMENTED — hanya adapter deteksi/tracking anonim |
| 9 | Multi-face recognition | Pengenalan identitas multi-orang | NOT IMPLEMENTED — batas ruang lingkup bantuan |
| 10 | Dual mode | Monitoring tanpa inference; transisi bersih | PARTIAL — mode laboratorium, bukan presensi aktif |
| 11 | API dan antarmuka | Kontrak dan UI diuji di browser | PARTIAL — API tersedia; browser manual NOT TESTED |
| 12 | Optimasi hardware | Perbandingan CPU/OpenVINO terukur | NOT TESTED — baseline CPU saja |
| 13 | Uji menyeluruh | Skenario fisik, soak, multi-orang lulus | PARTIAL — automated sintetis saja |
| 14 | Dokumentasi dan integrasi | Paket siap untuk lingkup yang disepakati | PARTIAL — paket lab; bukan integrasi presensi final |

Langkah berikut untuk komponen yang diperbolehkan: audit webcam fisik, review dan penyediaan model deteksi/appearance yang kompatibel, uji akurasi deteksi anonim dengan anotasi, benchmark terkontrol, kemudian isolasi driver/asynchronous processing berdasarkan bukti. Tidak ada langkah otomatis untuk membuat gallery identitas atau presensi biometrik.

