# UAS Readiness Checklist — Prioritas Penyelesaian Fungsional (Target Sebelum Senin, 21 Desember 2026)

> [!NOTE]
> Dokumen ini mengaudit kesiapan aktual **13 prioritas wajib UAS** per **18 Desember 2026** berdasarkan bukti kode dan pengujian nyata di repositori `Pesantren_AI_Computer_Vision` (`cv_lab/`), tanpa klaim fiktif dan dengan menjaga pemisahan tegas antara fitur CV anonim, uji terisolasi, serta alur aplikasi eksternal/QR/ID.

---

## 1. Status Kesiapan 13 Fungsi Wajib UAS

| No | Fungsi Wajib UAS | Status Aktual | Bobot | Bukti Fungsi Berjalan / Kesenjangan Aktual | Estimasi Sisa |
|---:|---|---|---:|---|---:|
| **1** | Validasi fungsi `YOLOv8` | **`PASS`** | `1,0` | `DET-001 FINAL/PASS` (`P=96,43%`, `R=75,99%`), `42/42` test, `CAM-004..006` (`1–3 m`) & `CAM-007` (`DR_ai 100%` target plastik) | `0 jam` *(selesai)* |
| **2** | Validasi tracking anonim `Deep SORT` | **`PARTIAL`** | `0,5` | `Stage 3 FINAL/PASS` (sintetis `P95=1,39 ms` & `Engine 4,38 ms`), `5D-A` `6/6 PASS`; uji fisik `D061` (`CAM-008..010`) belum dijalankan & catatan `ID switch` CPU `CV-002` masih terbuka | Tercakup di `4–6` |
| **3** | Validasi inferensi `ArcFace` terisolasi | **`PASS`** | `1,0` | `Stage 5B.2 FINAL/PASS`: panel dashboard `/api/validation-summary` + `POST /api/arcface/isolated-test` (CPU `25,16 ms`, GPU `6,92 ms`, `[1,512]` finite, non-biometrik) | `0 jam` *(selesai)* |
| **4** | **`CAM-008` — Stabilitas tracking** | **`PASS (Subjek Utama) / PARTIAL (1-Subjek)`** | `0,5` | `d061_cam008_tracking_stability_20261218_164943.*` (`45,09 dtk`, `232` AI unik, `15,97 FPS`, `trk P95 4,1054 ms`): subjek utama **`PASS & ACC`** (`167/167` utuh di `track_id="2"`, `0` switch/loss); kepatuhan 1-subjek `PARTIAL` akibat wajah kecil latar `66,3×77,0 px` (masuk [`POST_UAS_BACKLOG.md`](POST_UAS_BACKLOG.md) `PU-07`) | `0 jam` *(ACC D062-C8)* |
| **5** | **`CAM-009` — Oklusi** | **`FINAL / PARTIAL` (`ACC D062-C10`)** | `0,5` | `d061_cam009_occlusion_20261218_175606.*` (`45,01 dtk`, `15,9303 FPS`, `AI 4,9546 FPS`, `trk P95 2,3407 ms`, `0` error/fallback, `stopped`): **`KO-1, KO-4, KO-5 PASS`**, **`KO-2 & KO-3 PARTIAL`** (oklusi #1 `1,756 s` jaga `track_id="1"`; pemulihan oklusi #2 di luar jendela `45 s` -> masuk [`POST_UAS_BACKLOG.md`](POST_UAS_BACKLOG.md) `PU-08`) | `0 jam` *(final ACC)* |
| **6** | **`CAM-010` — *Re-entry*** | **`FINAL / PASS` (`ACC D062-C11`)** | `1,0` | `6/6 KR` PASS (`d061_cam010_reentry_20261218_180222.*`, `60,0573 dtk`, `15,9681 FPS`, `AI 3,3135 FPS`, `det 292,8577 ms`, `trk P95 3,0442 ms`, `0` dup/err/fb, `stopped`): 2 siklus *re-entry* `"1"→"2" (+0,562 s)→"3" (+0,531 s)`. Penurunan AI FPS masuk `PU-09` [`POST_UAS_BACKLOG.md`](POST_UAS_BACKLOG.md) | `0 jam` *(selesai ACC)* |
| **7** | **`CAM-011` — Penghentian kamera** | **`FINAL / PARTIAL` (`ACC D062-C12`)** | `0,5` | `d061_cam011_stop_cycles_20261218_181035.*` (`3` siklus *Start–Stop*, stop mean **`135,33 ms`**, `0` *ghost stream*, `0` err/fb, `stopped`): **`KS-1..KS-6 PASS`**, **`KS-7` belum dikonfirmasi visual eksplisit oleh pengguna** (lampu kamera diuji ulang pada `CAM-012`) | `0 jam` *(ACC D062-C12)* |
| **8** | **`CAM-012` — Pelepasan resource** | **`FINAL / PARTIAL` (`ACC D062-C12F`)** | `0,5` | `d061_cam012_resource_release_20261218_181935.*` (`3` siklus, `frozen=True/True`, `503/503`, `0` err/fb, *settle* `25` thr / `91,37 MiB` / `1,03%` CPU, `stopped`): `KR12-1..3,5,6,8 PASS`, **`KR12-4 PARTIAL`** (`+3 s CPU 17,7–20,8%`), **`KR12-7 PARTIAL`** (re-open sukses; lampu blm dikonfirmasi visual); tanpa klaim bebas *leak* mutlak (`PU-10` [`POST_UAS_BACKLOG.md`](POST_UAS_BACKLOG.md)) | `0 jam` *(final ACC)* |
| **9** | **Dual-Mode Processing** (`Monitoring` vs `Lab aktif`) | **`PASS`** | `1,0` | `Optimasi 1 FINAL/PASS`, `Stage 4A monitoring_15m` (`0` AI/trk, `-64% CPU`), `CAM-001..003 PASS & ACC`, & `D067` evaluasi jadwal otomatis (`08.00–09.30` / `09.30–10.00` istirahat / `10.00–11.30`) + log `lab_mode_events` | `0 jam` *(selesai)* |
| **10** | **Integrasi deteksi & tracking anonim dengan aplikasi** | **`PARTIAL`** | `0,5` | Di dalam `cv_lab/` Web Lab (`Menu 1–7`, `D063–D068`), seluruh API & UI mandiri berfungsi terintegrasi; **konektor ke aplikasi utama eksternal (`PostgreSQL 18` / port `8000`) tetap belum dihubungkan di repo ini** | `~2–3 jam` *(sesuai antarmuka aplikasi utama)* |
| **11** | **Alur presensi berbasis QR atau ID, Verifikasi Wajah Lokal, dan HITL** | **`PARTIAL` (Simulasi Lokal `cv_lab`)** | `0,5` | Menu 5 `D066` lengkap di SQLite lokal terisolasi (ID/QR, `source="FACE"` terhubung ke pengenalan wajah live `w600k_mbf.onnx` CPU 2t, notifikasi belum tercatat, koreksi HITL, audit *append-only*, kunci `FINALIZED`); belum ada modul *liveness/anti-spoofing* & belum terhubung PostgreSQL utama | `~1–2 jam` *(integrasi app utama & anti-spoofing pasca-UAS)* |
| **12** | **Pengujian end-to-end (UAS)** | **`PARTIAL`** | `0,5` | Pengenalan wajah live terkonfirmasi (`SIM-001` `0,78` vs foto non-terdaftar `Unknown 0,08`); regression tests PASS di kedua venv; menunggu uji manual terpadu Menu 5 (`auto-verify-face`), Menu 6 (`D067`), & Menu 7 (`D068`) | `~0,5–1 jam` |
| **13** | **Kesiapan demonstrasi UAS** | **`PARTIAL`** | `0,5` | Server CV tunggal (`127.0.0.1:8765`), Menu 1–7 seluruhnya **`IMPLEMENTED`** (`D063–D068`), serta evaluasi CPU vs GPU tersedia di Menu 7; *dry-run* demo & konfirmasi manual akhir masih berlangsung | `~0,5–1 jam` |

---

## 2. Persentase Kesiapan Terukur Saat Ini (`19 Desember 2026`)
- **Pada Finalisasi `D065` (Sebelum `D066`)**: **`4 PASS, 8 PARTIAL, 1 NOT IMPLEMENTED`** → **`8,0 / 13 = 61,54%`**.
- **Pasca-Implementasi `D066` + `D067` + `D068` (Menu 1–7 Aktif, Menunggu Uji Manual `D066–D068`)**:
  - **Ringkasan hitungan status (`13` item)**: **`4` `PASS` penuh (`30,77%`)**, **`9` `PARTIAL`**, **`0` `NOT IMPLEMENTED` dalam ruang lingkup *standalone* lokal** *(integrasi ke aplikasi utama `8000`/`PostgreSQL 18` & anti-spoofing lanjutan tetap `PARTIAL`/di luar repo `cv_lab/`)*.
  - **Skor Kesiapan Terbobot** (`PASS = 1,0`, `PARTIAL = 0,5`, `NOT IMPLEMENTED = 0,0`):
    $$\text{Kesiapan} = \frac{4(1{,}0) + 9(0{,}5) + 0(0{,}0)}{13} = \frac{8{,}5}{13} = \mathbf{65{,}38\%}$$
  - *(Seluruh `CAM-001..012`: `12/12` terlaksana, bukan `12/12 PASS`. Nilai kesiapan di `/api/lab/dashboard-summary` disinkronkan dinamis langsung dari tabel dokumen ini.)*

---

## 3. Daftar Bug & Risiko Operasional

### A. Bug Blocking (Menghambat Klaim Siap UAS jika Tidak Ditangani)
1. **Belum adanya bukti live `CAM-008` s.d. `CAM-012`**: stabilitas tracking, oklusi singkat, *re-entry*, stop resmi, dan pelepasan resource belum tervalidasi fisik dengan artefak `D061`.
2. **Kesenjangan Integrasi Aplikasi Utama & Alur QR/ID + HITL**: repositori `cv_lab/` baru menyediakan REST/MJPEG API laboratorium (`12` endpoint) tanpa endpoint QR/ID/presensi HITL dan belum diuji bersambung langsung ke aplikasi utama pengguna.
3. **Risiko `CV-002` pada CPU `~5 AI FPS` vs `OpenVINO GPU FP32` `~14–16 AI FPS`** (`BUG_TRACKER.md`): pada gerak cepat dengan backend CPU default (~200 ms jeda deteksi), `Deep SORT spatial_temporal` rentan memutus overlap IoU (*ID switching*), sehingga untuk demonstrasi gerak dinamis atau oklusi singkat disarankan mencatat perbandingan CPU vs opsi terverifikasi `OpenVINO GPU FP32` bila diizinkan ACC.

### B. Bug Non-Blocking (Didokumentasikan, Masuk `POST_UAS_BACKLOG.md`)
- **`PREVIEW-001`**: 1 jeda preview `615,644 ms` & `+38,95 MiB` RSS di `CAM-007 R3` (tidak menghentikan deteksi/kamera; audit `CAM-007B` ditunda pasca-UAS).
- **`MON-001`**: lonjakan sesaat CPU `403,2%` saat `monitoring` di `CAM-003` (tidak menyebabkan freeze/error).
- **`SOAK-001`**: throughput CPU soak 15 menit `3,45 AI FPS < 4,5` (non-blocking untuk demo singkat; opsi GPU `15,88 AI FPS` tersedia).
- **`ARCFACE-001`**: crash dual-GPU `0xC0000005` hanya muncul jika YOLOv8 & ArcFace dimuat bersamaan di 1 proses GPU (tidak terpicu karena ArcFace berjalan terisolasi di subproses terpisah via `POST /api/arcface/isolated-test`).
- **`QUAL-001` (`NOT CALIBRATED`)**, **`DET-001` keterbatasan Recall oklusi/multi-wajah**, **`DEP-001`** (warning `httpx`/`Starlette`).

---

## 4. Target Penyelesaian Sebelum Senin (`21 Desember 2026`)
| Hari / Target | Fokus Pekerjaan Wajib | Estimasi Total |
|---|---|---:|
| **Hari 1 (Jum'at 18 Des 2026 — Aktif)** | Eksekusi berurutan **`CAM-008` → `CAM-009` → `CAM-010` → `CAM-011` → `CAM-012`** (masing-masing ACC bertahap) | `~1,5 jam` |
| **Hari 2 (Sabtu 19 Des 2026)** | Audit & penyambungan antarmuka CV (`cv_lab` `/api/status` & stream) dengan aplikasi utama + alur **QR/ID + Human-in-the-Loop** (tanpa simpan embedding/identitas wajah) | `~3–5 jam` |
| **Hari 3 (Minggu 20 Des 2026)** | **Pengujian End-to-End penuh** + *Dry-Run* skenario demonstrasi UAS & *fallback* rencana cadangan | `~2 jam` |
| **Senin, 21 Des 2026** | **Demonstrasi UAS siap** *(seluruh item di [`POST_UAS_BACKLOG.md`](POST_UAS_BACKLOG.md) dikerjakan setelah UAS)* | — |
