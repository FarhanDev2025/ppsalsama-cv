# Checklist Penerimaan (`D060`, `v0.3.1` — 18 Desember 2026)
> [!NOTE]
> **Rekonsiliasi Status Pengujian (`D060`)**: Pada daftar manual di bawah, **#2 (`1920×1080`)**, **#5 (`DET-001` F1 `85,00%` + live 1 peserta)**, **#7 (Monitoring vs Lab aktif)**, **#8 (Soak 3×15 menit lossless)**, dan **#9 (UI/API/CSV v1 & v2)** telah memiliki bukti aktual terukur (`TEST_RESULTS.md`). Sementara itu, **#3 (start/stop kamera fisik 10×)**, **#4 (cabut/pasang USB)**, **#6 (jarak fisik nyata `1–3 m` 5E Bag. B & oklusi bertanda waktu 5D Bag. B)**, serta **#10 (uji kelompok 5–20 orang)** tetap **`NOT TESTED / NOT RUN`** pada siklus `D060`.

## Arsip Checklist Awal
## Automated (input sintetis; bukan evaluasi model nyata)
- Letterbox dan inverse coordinates; NMS duplikat.
- Penolakan format model/output tidak sesuai.
- Checksum/provenance gate.
- Kualitas deskriptif tanpa klaim pose atau jarak.
- Monitoring tidak memanggil detektor.
- Start ganda ditolak; stop melepas capture.
- Transisi mode membuang observasi lama.
- Disconnect/reconnect melalui fake capture.
- Exception inferensi melepas capture.
- Token/origin/host/API validation dan ekspor CSV.
- Algoritme Deep SORT nyata dengan kotak dan fitur sintetis.
## Manual laptop — semuanya NOT TESTED sampai ada bukti
1. scripts/audit.ps1; catat hardware tanpa serial atau data pribadi.
2. Jalankan UI, pilih indeks webcam; cek frame aktual 1080p.
3. Start/stop 10 kali; cek kamera dapat dipakai aplikasi lain sesudah stop.
4. Cabut USB lalu pasang lagi; state reconnect dan observasi tidak stale.
5. Uji model berprovenance pada peserta sukarela sesuai ruang lingkup; catat deteksi gagal dan false positives.
6. Uji cahaya normal/kurang, pose, variasi jarak, oklusi, gerakan. Hanya deteksi/tracking anonim.
7. Bandingkan monitoring/lab_active pada durasi dan kondisi sama, minimal warmup dicatat terpisah.
8. Uji 30–60 menit untuk tren RAM dan stabilitas. CSV buffer hanya 1.800 frame, ekspor berkala bila perlu.
9. Periksa UI responsif dan pesan kesalahan pada browser nyata.
10. Uji kelompok 5/10/15/20 belum dilakukan; jangan mengklaim kelayakan dari hasil satu orang.
Evaluasi deteksi membutuhkan bounding-box ground truth dan IoU matching, tracking memerlukan anotasi lintasan. Precision/recall/F1 belum dihitung. FAR/FRR pengenalan identitas tidak berlaku untuk paket anonim.

