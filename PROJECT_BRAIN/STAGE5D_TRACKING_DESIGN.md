# Rancangan & Checklist Pengujian Tahap 5D — Evaluasi & Investigasi Keterbatasan Tracking Anonim (`Deep SORT spatial_temporal`)

Tanggal penyusunan: 9 Desember 2026  
Keputusan terkait: `D055` (ACC `D054` & Rancangan Tahap 5D)  
Status pelaksanaan: **RANCANGAN & CHECKLIST — `NOT TESTED` (Menunggu ACC pengguna sebelum implementasi skrip evaluasi & eksekusi)**

---

## 1. Tujuan & Batas Ruang Lingkup
Menjawab keterbatasan pelacakan anonim (`Deep SORT` mode `spatial_temporal` pada `deep-sort-realtime 1.3.2`) yang ditemukan pada audit Tahap 5A (`D047` & `D052`) tanpa mengulang benchmark CPU/GPU, ArcFace, maupun facial landmark yang sudah selesai.

**Ketentuan wajib & batasan**:
1. Pertahankan `Deep SORT` pada mode **`spatial_temporal`** tanpa deskriptor wajah, tanpa `ArcFace`, tanpa template biometrik, dan tanpa pencocokan identitas/presensi.
2. Pertahankan seluruh model (`yolov8n-face-lindevs.onnx` `8d0bfb0c...c414`), `.venv` utama (`029b056b...df3`), konfigurasi server default (`onnxruntime_cpu 2t`), dan seluruh bukti `D001–D054`.
3. Jangan mengubah `cv_lab/` pada fase desain ini, dan jangan menyalakan kamera secara otomatis.

---

## 2. Audit Akar Masalah dari Bukti Tahap 5A (Read-Only Log Inspection)
Penelaahan langsung terhadap log `stage4c_cpu_5a_20261209_185621_obs.jsonl`, CSV `cpu_5a`, dan `stage4c_gpu_5a_20261209_190451_obs.jsonl` menjelaskan empat mekanisme teknis di balik temuan `V4`/`V5`:

1. **Pembakaran ID *Tentative* Saat *Re-Entry* Tidak Stabil (`n_init = 3`)**:
   - Teramati langsung pada `cpu_5a` (`ai = 305..312`, `t = 92,77–94,92 dtk`): saat objek muncul kembali selama 2 inferensi (`ai = 305, 306`, menciptakan ID *tentative* `"2"`) lalu kehilangan deteksi 3 siklus (`ai = 307..309`, `fc = 0`), `deep_sort_realtime` segera menghapus track `"2"` sebelum mencapai `n_init = 3`, sehingga saat stabil di `ai = 310..312` track meloncat menjadi **`"3"`**.
2. **Kehilangan Track Seketika Saat Gerak Cepat / Keluar Frame (`time_since_update == 0` & `max_iou_distance = 0,7`)**:
   - Teramati pada `cpu_5a` (`idx = 381`, `t = 102,75 dtk`, `ai = 337`): meskipun `face_count = 1` masih terdeteksi saat objek bergerak cepat ke tepi frame, pergeseran kotak melebihi gerbang Kalman/IoU (`IoU < 0,30`) memutus asosiasi dengan track `"3"`, menurunkan `track_ids` menjadi `[]` (karena [`AnonymousTracker.update()`](file:///C:/Users/MAHTUM/Documents/Codex/2026-12-08/files-pasted-by-the-user-master/outputs/Pesantren_AI_Computer_Vision/cv_lab/vision.py#L375-L377) menyaring `t.time_since_update == 0`), sekaligus memicu track *tentative* baru yang langsung gugur saat objek keluar (`"4"`, berujung `"6"` saat *re-entry* berikutnya di `t = 112,20 dtk`).
3. **Asimetri Kedaluwarsa *Frame-Count* vs *Wall-Clock* (`max_age = 15` AI updates)**:
   - Dengan `max_age = 15` tetap: pada **GPU (`14,30 AI FPS`)** track kedaluwarsa setelah **`~1,05 detik`**, sedangkan pada **CPU (`3,24 AI FPS`)** bertahan hingga **`~4,63 detik`**. Jeda singkat 1,5–2 detik sudah menghapus track di GPU, sementara di CPU belum kedaluwarsa.
4. **Ambiguitas Persilangan pada Mode *Spatial-Temporal***:
   - Karena `_NEUTRAL_EMBED = [1, 0, 0, 0]` dipakai untuk semua deteksi (`cosine_distance = 0,0` seragam), asosiasi saat lintasan 2–3 objek bersilangan bergantung sepenuhnya pada prediksi kecepatan linear Kalman + IoU (`max_iou_distance = 0,7`).

---

## 3. Rancangan Pengujian Tahap 5D

### Bagian A — Suite Uji Terkontrol Beranotasi Ground Truth (Offline Sintetis, Reproducible)
Dieksekusi oleh skrip terpisah `scripts/eval_stage5d_tracking.py` (setelah ACC) terhadap [`AnonymousTracker`](file:///C:/Users/MAHTUM/Documents/Codex/2026-12-08/files-pasted-by-the-user-master/outputs/Pesantren_AI_Computer_Vision/cv_lab/vision.py#L256-L387) dengan pencatatan **penanda waktu per kejadian** (`event_log` JSON/CSV per frame):

| ID Skenario | Kasus Uji Terkendali | Parameter / Kondisi | Metrik & Penanda Waktu yang Dicatat |
|---|---|---|---|
| **T5D-1** | **Oklusi Singkat Bertanda Waktu (*Event-Marked*)** | 1 objek bergerak stabil (`v = 6 px/frame`), mengalami oklusi berdurasi `3, 5, 10, 14` frame (`< max_age=15`) dengan marker eksplisit `OCCLUSION_START` & `OCCLUSION_END`. | `event_t_start`, `event_t_end`, `reacquire_delay_frames`, ID bertahan (0 switch), duplikasi. |
| **T5D-2** | **Investigasi Kehilangan Track Pasca *Re-Entry* (Pergeseran Spasial & Kecepatan)** | Objek menghilang `5` frame (`< max_age`) maupun `18` frame (`> max_age`), lalu muncul kembali dengan pergeseran horizontal `Δx ∈ {0, 60, 120, 200} px` dan arah kecepatan berlawanan. | Ambang `IoU` terhadap prediksi Kalman, kejadian ID lama hilang / terbakar, kejadian ID baru. |
| **T5D-3** | **Investigasi Loncatan ID Akibat *Detection Flicker* Re-Entry** | Reproduksi pola deteksi terputus `cpu_5a` (`1-1-0-0-0-1-1-1`) vs kontinu (`1-1-1-1`) saat masuk frame. | Jumlah ID *tentative* terbuang (`id_jump`), jumlah frame keterlambatan konfirmasi. |
| **T5D-4** | **Asimetri Expiry *Wall-Clock* vs *Frame-Count* (CPU `3,24 FPS` vs GPU `14,30 FPS`)** | Simulasi celah waktu nyata `{0,5 s, 1,0 s, 1,5 s, 2,0 s, 5,0 s}` disampel pada laju `3,24 Hz` (CPU) vs `14,30 Hz` (GPU) dengan `max_age = 15`. | Tabel selisih kelangsungan track antara CPU dan GPU untuk durasi hilang identik. |
| **T5D-5** | **Kontinuitas, Duplikasi, & Persilangan Lintasan 2 & 3 Objek dengan GT** | (a) 2 objek bersilangan diagonal (kecepatan sama & berbeda); (b) 3 objek bersilangan + oklusi parsial sesaat saat berpapasan. | Continuity (%), `ID_switches`, `track_loss`, `duplicate_tracks`, `tracking_ms` mean & P95, log setiap kejadian persilangan (`CROSSING_START..END`). |
| **T5D-6** | **Analisis Sensitivitas Parameter *(Offline Read-Only Comparison)*** | Membandingkan baseline terkunci (`max_age=15, n_init=3, max_iou_distance=0.7`) dengan variasi eksperimental offline (`n_init=2`, `max_iou_distance=0.8`, `max_age_gpu_equiv`) pada `T5D-1..T5D-5` **tanpa mengubah parameter server/produksi**. | Pengaruh kuantitatif terhadap continuity, ID switch, dan false-confirmation tanpa modifikasi `cv_lab/`. |

### Bagian B — Protokol Opsional Verifikasi Live *Event-Marked* (`record_stage5d_events.py`, Hanya Jika Diminta Setelah Bagian A)
Apabila setelah Bagian A masih diperlukan verifikasi webcam fisik anonim untuk menutup catatan `V4` Tahap 5A:
- Skrip recorder terminal ringan mencatat penanda waktu operator secara manual secara real-time bersamaan dengan polling `GET /api/status` (4 Hz) dan `GET /api/benchmark.csv?schema=v2` (15 dtk):
  - `[1]` `OCCLUSION_BRIEF_START` / `[2]` `OCCLUSION_BRIEF_END` (oklusi tangan/kertas 0,5–0,8 dtk)
  - `[3]` `EXIT_FRAME` / `[4]` `REENTRY_FRAME` (keluar dan kembali masuk frame)
  - `[5]` `CROSSING_START` / `[6]` `CROSSING_END` (2–3 objek nonbiometrik atau sukarelawan anonim bersilangan)
  - `[M]` `SWITCH_MONITORING` / `[Q]` berhenti sesudah kamera `stopped`.
- **Tidak** mengubah `cv_lab/`, **tidak** menyimpan foto/video/embedding/identitas, dan **tidak** menyalakan kamera secara otomatis.

---

## 4. Kriteria Kelulusan Terukur Tahap 5D (`K5D-1` s.d. `K5D-6`)
| Kode | Kriteria | Target Kelulusan |
|---|---|---|
| **K5D-1** | Penanda Waktu Oklusi Singkat | `100%` kejadian oklusi (`< max_age`) tercatat dengan timestamp mulai/selesai akurat; pada oklusi terpusat `< max_age` continuity ID `100%` (`0` duplikasi). |
| **K5D-2** | Pemetaan Akar Penyebab Kehilangan Track *Re-Entry* | Terukurnya batas `Δx`/IoU Kalman dan fenomena *tentative ID burn* beserta perbandingan asimetri waktu CPU (`3,24 Hz`) vs GPU (`14,30 Hz`). |
| **K5D-3** | Evaluasi 2 & 3 Objek Bersilangan GT | Continuity, `ID_switches`, `track_loss`, dan `duplicate_tracks` tercatat penuh dengan log kejadian persilangan (`0` duplikasi pada lintasan non-konflik). |
| **K5D-4** | Overhead Latency Mode `spatial_temporal` | `tracking_ms` P95 tetap `≤ 10,0 ms` untuk 1, 2, dan 3 objek aktif. |
| **K5D-5** | Isolasi & Konsistensi Baseline | `models/`, `.venv` utama (`029b056b...df3`), `cv_lab/` default (`max_age=15, n_init=3, max_iou_distance=0.7`), dan kamera (`stopped`) tidak berubah. |
| **K5D-6** | Kepatuhan Ruang Lingkup | Murni `spatial_temporal`; **0** deskriptor wajah, **0** integrasi `ArcFace`, **0** klaim identifikasi/presensi. |

---

## 5. Checklist Pengujian Sebelum Eksekusi (Harus Tercentang Saat ACC Eksekusi Diberikan)
- [ ] **C1 — Verifikasi Integritas Baseline**: `yolov8n-face-lindevs.onnx` SHA-256 (`8d0bfb0c...c414`), `.venv` utama freeze SHA-256 (`029b056b...df3`, `pip check` bersih), bukti `D001–D054` utuh.
- [ ] **C2 — Status Server & Kamera**: `GET http://127.0.0.1:8765/api/status` memastikan `state = "stopped"`, `actual_backend = "onnxruntime_cpu"`, `threads = 2`, `tracker_details.mode = "spatial_temporal"`.
- [ ] **C3 — Persetujuan Ruang Lingkup Eksekusi**: ACC pengguna menentukan apakah eksekusi Tahap 5D hanya **Bagian A (offline GT sintetis + analisis parameter read-only)** atau dilanjutkan **Bagian B (live event-marked webcam sukarela/objek anonim)**.
- [ ] **C4 — Persiapan Penyimpanan Bukti Terpisah**: direktori `PROJECT_BRAIN/benchmarks/stage5d/` disiapkan terpisah (CSV/JSONL/summary JSON/log) tanpa menimpa `stage3b/`, `stage4c/`, `stage5a/`, `stage5b/`, atau `stage5c/`.
- [ ] **C5 — Jaminan Privasi & Non-Biometrik**: dipastikan 0 penyimpanan frame, 0 crop wajah, 0 descriptor wajah, 0 template biometrik, dan `arcface = "NOT IMPLEMENTED"`.
- [ ] **C6 — Larangan Pengulangan Benchmark Lama**: dipastikan tidak menjalankan ulang soak test CPU/GPU, `DET-001`, benchmark ArcFace, ataupun benchmark facial landmark.
