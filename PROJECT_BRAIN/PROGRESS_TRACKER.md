# Progress Tracker — Progres Aktif `D061` (**Prioritas UAS 21 Des 2026**: `CAM-001..006 PASS & ACC`; `CAM-007 FINAL / PARTIAL`; Kesiapan `38,46%`; `CAM-008` Siap Direkam — 18 Desember 2026)
> [!NOTE]
> **Fokus Sementara UAS (Senin, 21 Des 2026)**: `CAM-007A` (`task-2069` dibatalkan sebelum merekam), `CAM-007B`, investigasi mendalam `PREVIEW-001`, serta optimasi/benchmark non-blocking ditunda ke [`POST_UAS_BACKLOG.md`](POST_UAS_BACKLOG.md) dengan **`CAM-007` tetap `FINAL / PARTIAL`**. Audit 13 fungsi wajib di [`UAS_READINESS_CHECKLIST.md`](UAS_READINESS_CHECKLIST.md) mencatat kesiapan **`38,46%`** (`3 PASS, 4 PARTIAL, 6 NOT RUN / NOT IMPLEMENTED`). **`CAM-008` (`cam008_tracking_stability`)** disiapkan (`--warmup 10 --duration 45`, `RECORDER_READY`, kamera **`stopped`**) menunggu eksekusi manual.

> [!IMPORTANT]
> **Status Terkini (`D060`)**: Seluruh evaluasi Tahap 1–6 telah selesai diaudit pada **`PROJECT_BRAIN/FINAL_REPORT_STAGE1_TO_6.md`** & **`PROJECT_BRAIN/FINAL_PROJECT_CHECKPOINT.md`** (`42/42` automated tests PASS, `DET-001` F1 `85,00%`, `OpenVINO GPU FP32` terverifikasi, `Deep SORT spatial_temporal` live 1-orang & offline GT PASS, `ArcFace` & `Facial Landmark` lulus inferensi terisolasi). Item yang masih **`NOT TESTED / NOT RUN`**: uji fisik jarak `1–3 m` (5E Bag. B), *live event-marked* (5D Bag. B), multi-orang lapangan, start/stop kamera 10× fisik, serta seluruh fitur biometrik/presensi (`NOT IMPLEMENTED`).

## Arsip Checkpoint Awal (`0.1` / `0.2`, Historis)
## Update 0.2
Fase 3: bobot face-specific, hash, kontrak tensor, real-weight smoke dan integrasi startup API selesai. Uji akurasi dan webcam model masih NOT TESTED, fase belum lulus penuh. Fase 11: auto-load detektor dan panel konfigurasi tersedia. Fase 13: 14 automated tests PASS. Fase lainnya mengikuti batasan pada tabel awal di bawah.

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

Status global: PARTIAL, belum memenuhi Definition of Done master prompt. Tidak ada klaim 100% atau kelulusan webcam/model nyata. Detail bukti per pengujian berada di TEST_RESULTS.md dan automated-tests.xml.

