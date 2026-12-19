# Rencana Audit Tambahan `CAM-007B` — Lonjakan Latensi Preview & Kenaikan Memori `R3` (**`DEFERRED / POST-UAS`**)

> [!IMPORTANT]
> Dokumen ini berstatus **`DEFERRED / POST-UAS`** (`D061`, 18 Desember 2026; lihat [`POST_UAS_BACKLOG.md`](POST_UAS_BACKLOG.md) item `PU-02`) bersama investigasi mendalam [`PREVIEW-001`](BUG_TRACKER.md). Temuan `R3` (`t_rel = 1,102 dtk`: preview gap `615,644 ms`, `processing_ms = 558,4946 ms`, `detection_ms = 695,9051 ms`, kenaikan `rss_mb = +38,95 MiB`, `read_ms = 3,94 ms`, `face_count = 1`) dan status `CAM-007 FINAL / PARTIAL` tetap dipertahankan utuh untuk dikerjakan setelah UAS (`21 Desember 2026`).

---

## 1. Tujuan & Pertanyaan Audit
Menjelaskan secara empiris (tanpa asumsi) mengapa kejadian `PREVIEW-001` muncul pada `R3` (`t ≈ 1,1 s` pasca-warmup) dan apakah kejadian tersebut bersifat:
1. Kejadian insidental beban/memori sistem operasi (misalnya alokasi memori Windows / working-set / jadwal CPU latar belakang) saat proses baru melewati warmup `10 detik`, atau
2. Fenomena periodik yang berulang saat awal sesi kamera `lab_active` / sesudah beberapa sesi berturut-turut dalam proses server yang sama.

---

## 2. Metode Pengukuran (Tanpa Mengubah Kode & Konfigurasi)
Karena kode `cv_lab/engine.py` tidak diubah, pengukuran audit memanfaatkan:
1. **Reproduksi pasif multi-siklus terkontrol (`3 siklus` × `60 dtk` ukur pasca-`10 dtk` warmup, `lab_active`, `ONNX Runtime CPU 2t FP32`, target uji statis / area konsisten)** melalui API publik & perekam eksternal (`record_d061_session.py` dengan skenario terpisah `cam007b_s1..s3` — **opsional** sampling status/memori OS *read-only*).
2. **Pemantauan proses OS eksternal secara *read-only*** (PowerShell / `psutil` pada PID proses server aktif saja tanpa memodifikasi proses): mencatat paralel dengan timestamp tiap `0,5 detik`:
   - `process.memory_info().rss` vs `private_bytes` / `peak_wset` / `num_page_faults` Windows (untuk melihat apakah lonjakan `+38,95 MiB` berkorelasi dengan lonjakan *hard/soft page fault* atau ekspansi *heap* Python/ONNX Runtime).
   - `system_cpu_percent` keseluruhan & ketersediaan RAM sistem saat lonjakan terjadi (untuk membedakan kontensi background OS vs beban internal proses `cv_lab`).
   - Status aktivitas GC / thread count proses server (`num_threads`).
3. **Verifikasi jendela pasca-reset & jeda antar-sesi**: mengamati apakah lonjakan serupa lebih sering muncul pada awal sesi (`t_rel < 5 s`) setelah sesi sebelumnya (misal akumulasi fragmentasi heap / *arena allocator* antar start-stop dalam 1 proses server vs proses baru).

---

## 3. Kriteria Evaluasi Sebelum Pelaksanaan (`EB-1` s.d. `EB-4`)

| ID | Kriteria Evaluasi Audit `CAM-007B` | Dasar Penilaian Objektif |
|---|---|---|
| **`EB-1`** | **Reproduktibilitas Kejadian** | Mencatat frekuensi terjadinya `preview gap > 300 ms` bersama `processing_ms > 100 ms` di seluruh `3` siklus (`0/3` = anomali sesaat tak terulang di siklus uji; `≥ 1/3` = pola dapat direproduksi beserta distribusi timestamp relatif `t_rel`). |
| **`EB-2`** | **Klasifikasi Korelasi Memori & *Page Fault*** | Menentukan secara kuantitatif apakah lonjakan `processing_ms` + `detection_ms` (bila terjadi lagi) selalu berbarengan dengan langkah kenaikan `rss_mb` (`≥ 20 MiB`), lonjakan *page fault* OS, dan kenaikan CPU total sistem (beban eksternal). |
| **`EB-3`** | **Penilaian Keparahan Operasional** | Memastikan ada/tidaknya dampak terhadap akurasi deteksi (`face_count`), `error`, `fallback`, kegagalan stop kamera, ataupun degradasi berkelanjutan setelah detik ke-5. |
| **`EB-4`** | **Kepatuhan Ruang Lingkup** | `0` modifikasi kode `cv_lab/`, `0` perubahan model/threshold/dependency, dan artefak disimpan terpisah (`d061_cam007b_*`) hingga evaluasi keputusan arsitektur/optimasi pada tahap tersendiri sesudah `D061`. |

---

## 4. Batasan Output Audit
- Apabila tidak ada satupun dari 3 putaran audit yang memunculkan kembali stall `> 300 ms`, laporan audit harus menyatakan secara jujur bahwa kejadian `R3` **belum berhasil direproduksi (`non-reproduced transient spike`)** dan tetap mempertahankan entri [`PREVIEW-001`](BUG_TRACKER.md) sebagai temuan terbuka tanpa mengklaim isu terselesaikan.
- Setiap perbaikan kode (misalnya mengunci `self.ai_frames` secara atomik bersama `self._ai_result` di `Engine._run()` baris `435`, atau preregulasi buffer/GC) hanya diusulkan sebagai **rekomendasi terpisah pasca-audit** dan tidak diterapkan selama `D061`.
