# Serah-terima Antigravity (`D060`, `v0.3.1` — 18 Desember 2026)
> [!IMPORTANT]
> **Superseded untuk Status Runtime/Bukti Terbaru**: Dokumen ini merupakan catatan serah-terima awal **Tahap 0.2 (`14` tests)** sebelum Tahap 1–6 dieksekusi. Untuk status final aktual (**`42/42` automated tests**, `DET-001`, `OpenVINO GPU FP32`, `Deep SORT spatial_temporal`, soak 15m, uji terisolasi ArcFace & Facial Landmark, evaluasi 5D/5E, serta paket `v0.3.1`), baca **`PROJECT_BRAIN/FINAL_PROJECT_CHECKPOINT.md`**, **`PROJECT_BRAIN/FINAL_REPORT_STAGE1_TO_6.md`**, dan **`PROJECT_BRAIN/RESUME_CHECKPOINT.md`**.

## Catatan Awal 8 Desember 2026 (Historis)
Versi source: 0.2.0. Instruksi pengguna: lanjutkan secara bertahap, dicoba satu per satu, jangan membangun ulang sekaligus.

## Lokasi yang dibuka sebagai workspace
C:/Users/MAHTUM/Documents/Codex/2026-12-08/files-pasted-by-the-user-master/outputs/Pesantren_AI_Computer_Vision

Buka folder tersebut, bukan folder aplikasi pesantren utama. Folder ini sudah memiliki source, .venv pengguna, model lokal, tests, dan PROJECT_BRAIN.
Jika hanya memakai ZIP v0.2, .venv dan bobot tidak disertakan. Gunakan scripts/install_detector.py setelah menyiapkan environment. Pada komputer saat ini tidak perlu unduh ulang.

## Status yang benar-benar diketahui
- Kamera telah digunakan pengguna; frame telemetry1920x1080. Identitas perangkat USB dan FPS sensor belum diverifikasi melalui audit perangkat.
- Pengguna mengonfirmasi kotak hijau hanya muncul pada wajahnya. Ini konfirmasi visual satu peserta, bukan validasi akurasi multi-orang.
- Detektor nyata YOLOv8n-face Lindevs release1.0.1, input640, CPU ONNX Runtime2 threads, confidence.4 dan NMS IoU.45. Threshold belum dikalibrasi.
- SHA-256: 8d0bfb0c3383c5bd7a78dd24ef79a21e2aa456619b6ab5e53867092d1c7dc414.
- Auto-load models/detector.json saat startup. READY berarti checksum/kontrak/warmup berhasil; tidak berarti accuracy PASS.
- Deep SORT library dan adapter tersedia; model appearance generik ONNX belum dipasang. tracking_ms nol pada uji nyata. Tidak ada ArcFace atau gallery identitas.
- Monitoring tanpa inferensi dengan throttle5 Hz. Browser preview hingga5 Hz terpisah dari status1 Hz, bukan streaming30 FPS.
- API localhost:8765. Terakhir diketahui server berjalan di latar belakang; kamera dapat tetap berjalan setelah tab ditutup. Periksa status aktual, jangan mengandalkan PID/status lama.

## Bukti uji
1. Automated:14 passed,1 warning in6.69s. File detector-tests.xml; suite tests/test_lab.py dan tests/test_detector_model.py. Mencakup input sintetis, real-weight blank inference, dan API; bukan semua uji fisik.
2. Smoke screenshot pengguna:1 deteksi confidence.877256, blank0. Dua puluh pengulangan mean146.317ms, p95151.596ms. Bukti detector-smoke.json. Ini bukan benchmark webcam/akurasi.
3. Monitoring nyata:655 sampel/131.259s,4.9825FPS, CPU proses mean65.121%, RAM mean145.919MiB.
4. Lab aktif nyata:824 sampel/148.831s,5.5298FPS, deteksi mean165.309ms/p95229.479ms, loop mean180.740ms. CPU proses mean241.441%, RAM mean192.181MiB; deteksi91.46% waktu loop. Tidak ada gap>500ms.
5. CPU proses psutil dapat melebihi100%; angka241% bukan241% seluruh CPU. Detection_ms termasuk dalam processing_ms: jangan dijumlahkan dua kali.
6. Telemetry tidak memuat face_count/ground truth atau FPS browser; konfirmasi visual pengguna disimpan sebagai laporan pengguna terpisah.

Sumber CSV asli (jangan diubah): C:/Users/MAHTUM/Downloads/lab-telemetry.csv dan C:/Users/MAHTUM/Downloads/lab-telemetry (1).csv.
Lihat TEST_RESULTS.md untuk SHA-256, definisi dan batas interpretasi.

## Tugas pertama: audit lanjutan, jangan langsung optimasi
A. Baca AGENTS.md dan semua checkpoint.
B. Periksa status API dan dependency. Verifikasi model ada dan checksum cocok.
C. Jalankan suite pada .venv yang ada. Jika perlu fixture temp, gunakan direktori scratch khusus dan baru; pytest --basetemp dapat mengosongkan target, jangan arahkan ke folder data.
D. Laporkan ringkas baseline yang masih berjalan dan satu tahap yang akan dikerjakan. Jangan meminta ulang informasi yang sudah ada di dokumen.

## Tahap berikutnya dengan gerbang penerimaan
### Tahap1 — lengkapi bukti deteksi
Perubahan kecil: tambahkan face_count dan parameter detektor yang dibutuhkan ke telemetry tanpa menyimpan foto/identitas. Pertahankan kompatibilitas kolom/API atau dokumentasikan perubahan.
Automated: nilai mode monitoring dibedakan dari hasil deteksi nol; hitungan wajah sesuai observasi; ekspor CSV valid.
Manual: pengguna mencoba wajah depan/menoleh dan keluar frame. Rekam false positive/negative yang terlihat tanpa mengklaim akurasi.
Gerbang: tests lulus dan hasil manual tercatat sebelum menyebut tahap selesai.

### Tahap2 — benchmark terkontrol
Benchmark CPU/thread/runtime dengan model yang sama, input640 dan threshold tetap; warmup dan pengulangan dicatat. Ukur latensi, CPU, RAM, dan perilaku deteksi. Jangan membandingkan FPS monitoring yang di-throttle sebagai throughput AI maksimum.
Pilih satu perubahan berdasarkan hasil. Jangan sekaligus mengganti backend, resolusi, threshold, dan threading.
Gerbang: bukti sebelum/sesudah, uji regresi dan uji pengguna; jangan mengklaim lebih cepat tanpa angka terukur. OpenVINO belum diuji dan tidak wajib diadopsi jika tidak bermanfaat.

### Tahap3 — tracking anonim Deep SORT
Hanya setelah deteksi baseline cukup stabil. Audit source/lisensi/checksum model fitur appearance generik yang sesuai kontrak adapter. Ini bukan ArcFace dan bukan pengganti ArcFace penelitian; fungsinya asosiasi track sementara.
Uji bobot, lalu satu orang, kehilangan track sementara, keluar/masuk frame, reset sesi. ID track boleh berubah setelah expiry; jangan menganggapnya identitas peserta.
Gerbang: test nyata dan sintetis dipisahkan, error terlihat jelas, monitoring tidak melakukan inference.

### Tahap4 — stabilitas
Uji stop/start, cabut/pasang USB dan durasi panjang dengan pengguna. Driver dapat memblokir read; stop_pending sudah ada, subprocess isolation belum. Terapkan perbaikan hanya berdasarkan masalah yang direproduksi.

Jangan sekaligus mengerjakan tahap1–4. Jika bukti manual belum tersedia, tandai NOT TESTED dan jangan mengklaim siap penelitian penuh.

## Perintah CMD dari folder proyek
```cmd
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m uvicorn cv_lab.api:app --host 127.0.0.1 --port 8765
```
Perintah server hanya jika belum ada proses yang berjalan pada port8765. Untuk PowerShell gunakan .\.venv\Scripts\python.exe; path berspasi dapat dipanggil dengan &.

## Peta source
- cv_lab/vision.py: checksum/provenance gate, letterbox/NMS, detektor ONNX, kualitas deskriptif, adapter Deep SORT.
- cv_lab/engine.py: lifecycle kamera, mode, telemetry bounded buffer, rendering bounding box.
- cv_lab/api.py: REST, session token, localhost guards, startup model load.
- cv_lab/static/index.html: UI preview/status.
- models/detector.json: konfigurasi bobot aktual; contoh tracker belum aktif.
- scripts/install_detector.py: installer bobot pinned checksum; tidak menimpa model berbeda.
- tests/: automated regression dan real model smoke.
- licenses/ dan THIRD_PARTY_NOTICES.md: provenance lisensi.

## Scope yang tidak selesai
Registrasi biometrik lima pose, ArcFace identifikasi, draft presensi identitas dan database tidak diimplementasikan dalam paket bantuan ini. Head-pose otomatis, oklusi dan jarak fisik juga belum tersedia. Jangan menyebut ketiganya sudah terintegrasi atau membuat klaim siap pakai.

