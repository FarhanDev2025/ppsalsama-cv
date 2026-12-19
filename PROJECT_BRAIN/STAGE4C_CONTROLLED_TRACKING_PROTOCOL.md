# Protokol & Checklist Manual — Tahap 4C (Validasi Tracking Anonim Terkendali pada Webcam)

Tanggal persiapan: 9 Desember 2026  
Status Tahap 4B: **`FINAL / PASS`** dalam cakupan otomatis & simulasi (`6/6 R1–R6 PASS`, `40/40` regression tests PASS di kedua environment; uji fisik start/stop webcam tetap dicatat `NOT TESTED`).  
Status Tahap 4C: **DISIAPKAN — `NOT TESTED` (Menunggu ACC sebelum pengujian fisik; Tahap 4D belum dimulai)**.

---

## 1. Pemilihan Objek Uji Nonbiometrik Terkendali
- **Prinsip privasi wajib**: **tidak menggunakan foto pribadi pengguna/santri**, tidak menyimpan foto, video, deskriptor wajah, maupun identitas apa pun.
- **Kesesuaian dengan detektor terkunci**: karena detektor terkunci adalah `YOLOv8n-face` (`conf = 0.4`, kelas tunggal `face`), bentuk geometris polos tidak akan terdeteksi (`0` FP pada `DET-001` Lapis 1). Gunakan **objek uji nonbiometrik generik** seperti:
  - Kepala manekin/patung polos, **atau**
  - Cetakan/tampilan gambar **ilustrasi/render wajah sintetis anonim generik** (bukan individu nyata) pada kertas/layar sekunder.
- Sebelum memulai timer uji, arahkan objek uji di depan webcam (jarak ~50–80 cm, pencahayaan merata) dan pastikan dashboard menampilkan **`Wajah = 1`** dan **`Track aktif = 1`**.

---

## 2. Variabel Terkunci (Tidak Diubah Selama Tahap 4C)
- Detektor: `models/yolov8n-face-lindevs.onnx` (`SHA-256: 8d0bfb0c...c414`), `input_size = 640`, `conf = 0.4`, `nms_iou = 0.45`.
- Kamera: `1920 × 1080`, Decoupled Preview + MJPEG.
- Tracker: `deep-sort-realtime 1.3.2`, mode **`spatial_temporal`** (`max_age = 15`, `n_init = 3`, `nn_budget = 30`, `max_iou_distance = 0.7`), tanpa deskriptor wajah dan tanpa pencocokan identitas.
- Backend dibandingkan secara identik: **`ONNX Runtime CPU 2t FP32`** (default) vs **`OpenVINO GPU FP32`** (akselerasi opsional).

---

## 3. Enam Skenario Uji Terkendali (`T1`–`T6`) — Dilakukan 1× pada CPU 2t & 1× pada GPU FP32 (~90–120 dtk/sesi)

| Skenario | Prosedur Singkat di Depan Kamera | Perilaku yang Diamati |
|---|---|---|
| **T1 — Kontinuitas Diam** | Tahan objek uji diam di tengah frame selama **15–20 detik**. | Track terkonfirmasi (setelah 3 deteksi), `Track aktif = 1`, `track_id` tetap sama. |
| **T2 — Pergerakan Terkendali** | Gerakkan objek perlahan dari kiri → kanan → kiri, lalu sedikit mendekat/menjauh selama **25–30 detik**. | Kotak deteksi & label `track <id>` mengikuti mulus; catat bila terjadi *ID switch* atau *track loss*. |
| **T3 — Oklusi Singkat** | Tutup objek uji dengan kertas/buku selama **~0,5–0,8 detik** (`< max_age = 15` frame: ~2–4 frame di CPU, ~8–12 frame di GPU), lalu buka kembali. | Amati apakah `track_id` tetap sama setelah oklusi berakhir. |
| **T4 — Expiry Track** | Tutup penuh atau keluarkan objek uji dari frame selama **6 detik** (`> max_age = 15` frame pada CPU maupun GPU), lalu tampilkan kembali. | Saat keluar, `Track aktif` turun ke `0`; saat masuk kembali, terbentuk `track_id` **baru** (berbeda dari sebelumnya). |
| **T5 — Cek Duplikasi** | Amati sepanjang `T1`–`T4` (objek tunggal). | Pastikan `Track aktif` tidak melonjak menjadi `2` untuk 1 objek tunggal. |
| **T6 — Reset Sesi** | Catat `Sesi observasi` → pindah ke `Monitoring` (~5 dtk) → kembali ke `Lab aktif` → klik **Hentikan**. | Saat `Monitoring`: `Track aktif = —`, `Tracking terakhir = —`. Saat kembali `Lab aktif`: `Sesi observasi` **berubah** & tidak membawa track lama. Setelah stop: `State = stopped`, lampu mati. |

---

## 4. Perbandingan Performa CPU 2t vs OpenVINO GPU FP32 (Dengan Objek Aktif)
Pada akhir masing-masing sesi (`cpu_active_4c` dan `gpu_active_4c`, ~90–120 detik, dengan perekaman CSV v2 tanpa media/biometrik), bandingkan:
- **Preview backend FPS** & **Preview browser FPS** (catatan manual).
- **AI throughput (FPS)** dari `Δai_inference_count`.
- **Detection latency** mean & P95 (unik).
- **Tracking latency** mean & P95 **pada baris dengan `face_count ≥ 1`** (mengisi data live aktif untuk melengkapi P95 sintetis `4,38 ms`).
- **CPU (%)**, **RAM (MiB)**, **gap >300 ms**, dan **status fallback (`False`)**.

---

## 5. Kriteria Kelulusan Terukur Tahap 4C (`C1`–`C6`)
| Kode | Kriteria | Target Kelulusan |
|---|---|---|
| **C1** | Deteksi & Konfirmasi Objek Uji | `face_count ≥ 1` terekam nyata pada CSV v2 dan `Track aktif = 1` terkonfirmasi |
| **C2** | Kontinuitas & Pergerakan (`T1`–`T2`) | Track mengikuti objek saat diam & bergerak perlahan tanpa duplikasi persisten (`T5`) |
| **C3** | Oklusi Singkat & Expiry (`T3`–`T4`) | Oklusi singkat (`< max_age`) mempertahankan track atau dicatat jujur bila terputus; jeda ≥ 6 dtk (`> max_age`) menghasilkan expiry (`Track aktif = 0`) dan ID baru |
| **C4** | Overhead Tracking Aktif Live | `tracking_ms` P95 pada frame aktif (`face_count ≥ 1`) **≤ 10 ms** pada CPU maupun GPU |
| **C5** | Performa & Stabilitas CPU vs GPU | Preview ≥ 15 FPS, `0` fallback, `0` error pada kedua backend |
| **C6** | Reset Sesi & Pelepasan Resource (`T6`) | `Sesi observasi` berubah pasca ganti mode/stop; kamera berhenti bersih (`stopped`, lampu mati) & kembali ke default CPU 2t |

---

## 6. Checklist Manual Mudah Dipahami (Untuk Pengguna Setelah ACC)
1. **Persiapan**: buka `http://127.0.0.1:8765`, tekan **Ctrl+F5**. Pastikan `State = stopped`, `Backend = onnxruntime_cpu`, `models.deep_sort = READY`. Siapkan objek uji nonbiometrik di depan kamera.
2. **Sesi 1 — CPU 2t FP32 (~2 menit)**:
   - Pilih `Lab aktif` → klik **Mulai kamera**.
   - Jalankan urutan: **T1 diam (15 dtk)** → **T2 gerak perlahan (25 dtk)** → **T3 tutup singkat ~0,5 dtk** → **T4 tutup/keluarkan 6 dtk lalu masukkan lagi**.
   - Catat: `Preview browser FPS`, `Tracking terakhir (ms)`, apakah `track_id` tetap saat T2/T3, apakah muncul ID baru saat T4, dan apakah pernah muncul duplikasi (`Track aktif > 1`).
   - Unduh **CSV v2** (atau gunakan recorder otomatis) → lakukan **T6** (pindah `Monitoring` → kembali `Lab aktif`, cek `Sesi observasi` berubah) → klik **Hentikan**.
3. **Sesi 2 — OpenVINO GPU FP32 (~2 menit)**:
   - Saat kamera `stopped`, pilih `OpenVINO GPU · FP32` → klik **Terapkan backend** (tunggu ~2–4 dtk, pastikan `Status fallback = Tidak`).
   - Klik **Mulai kamera** (`Lab aktif`) → ulangi urutan **T1 → T2 → T3 → T4** yang sama → catat observasi & `Preview browser FPS` → unduh **CSV v2** → klik **Hentikan**.
4. **Penutupan**: kembalikan backend ke **`ONNX Runtime CPU · 2t FP32`**, pastikan `State = stopped` dan lampu kamera mati.
