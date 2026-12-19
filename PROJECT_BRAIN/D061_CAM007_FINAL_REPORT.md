# Laporan Akhir `CAM-007` — Stabilitas Deteksi Anonim (**`FINAL / PARTIAL`**)

> [!NOTE]
> **Status Akhir**: **`FINAL / PARTIAL`**. Seluruh 3 putaran (`R1`, `R2`, `R3`) selesai diaudit dengan bukti mentah utuh (`0` modifikasi, `9/9` SHA-256 cocok), kamera terverifikasi **`stopped`**, `error = null`, dan tidak ada perubahan kode, model, threshold, tracker, ataupun dependency. Kriteria **`K7-1`**, **`K7-2`**, **`K7-3`**, **`K7-5`**, dan **`K7-6`** berstatus **`PASS`**, sementara sub-kriteria `0 gap > 300 ms` pada **`K7-4`** berstatus **`FAIL`** (akibat `1` jeda preview `615,644 ms > 300 ms` di `R3`) sehingga **`K7-4` berstatus `PARTIAL`** tanpa mengubah ambang kelulusan terkunci.

---

## 1. Manifest Sembilan Artefak Mentah & Verifikasi SHA-256

Seluruh berkas tersimpan di [`PROJECT_BRAIN/benchmarks/d061/`](benchmarks/d061) dengan `aborted_early = False` dan `wrap_warnings = 0`:

| Putaran / `session_id` | Jenis | Nama File | Ukuran | SHA-256 (64-hex Penuh Terverifikasi) |
|---|---|---|---|---|
| **`R1`** (`6736432a4b584e5bb6f4a34cc4662819`) | CSV v2 | `d061_cam007_r1_20261218_161046.csv` | `272.818 B` | `683e7e9eb15ad87cd6992e9729206de7a80d223bceaba5cfa16b8ba9310aefe2` |
| **`R1`** | Obs `4 Hz` | `d061_cam007_r1_20261218_161046_obs.jsonl` | `199.741 B` | `072c897bd1d4efab1cb2f4b986b18768a832571c25bc79b0aa669bbc4ddc0d92` |
| **`R1`** | Metadata | `d061_cam007_r1_20261218_161046_meta.json` | `1.150 B` | `d7648b5df1bd2653b5f9115ab67696ebe7841d7c901746b658a0cd479b91ef81` |
| **`R2`** (`6905ef7f0c47434e94d7f79896be3373`) | CSV v2 | `d061_cam007_r2_20261218_162053.csv` | `273.029 B` | `7e308ccfd424ce9f0dd283141e1c399f960dceae4380e17fc276d0267f9a447f` |
| **`R2`** | Obs `4 Hz` | `d061_cam007_r2_20261218_162053_obs.jsonl` | `194.646 B` | `8140ff338c6a13d7c3b26c8d8309bf9793fa4b6fb7cbdb812be196c93b95555f` |
| **`R2`** | Metadata | `d061_cam007_r2_20261218_162053_meta.json` | `1.150 B` | `5dcd2b45b96710c131fdf3d65d798da8a704f638ca00e49a1888f16dc410e2af` |
| **`R3`** (`dd021e10bd2e4009acbb6b2333251e08`) | CSV v2 | `d061_cam007_r3_20261218_162838.csv` | `270.130 B` | `f6aa36647aecc2546a9f1d0f2d4b453a72f48b38f8aa56ed5335b53f90111323` |
| **`R3`** | Obs `4 Hz` | `d061_cam007_r3_20261218_162838_obs.jsonl` | `192.673 B` | `a69b96483d801ee825c5f27207522e7d44dfa7bb89717a29900ebfa6fd90f768` |
| **`R3`** | Metadata | `d061_cam007_r3_20261218_162838_meta.json` | `1.150 B` | `f11ffc5eede16f8d9b59f36df00a9532a5979aab17a3a959cf09eead82404101` |

---

## 2. Verifikasi Kontinuitas Counter Inferensi AI & Ringkasan Kuantitas Data

Pemeriksaan step integer `ai_inference_count` pada seluruh 3 berkas CSV membuktikan **kontinuitas counter `100%` (`0` nomor inferensi terlewat)**:
- **`R1`**: `56 → 384` (`384 - 56 + 1 = 329` inferensi AI unik teramati, `0` lompatan integer).
- **`R2`**: `55 → 368` (`368 - 55 + 1 = 314` inferensi AI unik teramati, `0` lompatan integer).
- **`R3`**: `55 → 364` (`364 - 55 + 1 = 310` inferensi AI unik teramati, `0` lompatan integer).

**Total agregat terverifikasi (`R1 + R2 + R3`)**:
- **Total durasi pengukuran bersih**: **`180,272 detik`** (`60,1812 + 60,0860 + 60,0048 dtk`, pasca-`10,0 s` warmup tiap putaran).
- **Total sampel telemetry CSV**: **`2.878` baris** (`962 + 963 + 953`).
- **Total inferensi AI unik teramati**: **`953` inferensi** (`329 + 314 + 310`).
- **Total observasi status `4 Hz`**: **`669` observasi** (`225 + 223 + 221`).

---

## 3. Tabel Hasil Per Putaran & Pemisahan Statistik P95

> [!IMPORTANT]
> **Pembedaan Rata-Rata P95 Antarputaran vs P95 Gabungan**: Laporan ini **memisahkan** rata-rata nilai `P95` dari masing-masing putaran (`mean(P95_R1, P95_R2, P95_R3)`) terhadap `P95` yang dihitung pada himpunan gabungan seluruh sampel (`pooled 953` inferensi atau `2.878` baris preview). Selain itu, audit read-only `cv_lab/engine.py` (`baris 365–435`) menemukan bahwa saat pergantian hasil AI berlangsung bersamaan dengan encode preview (`row 10 → 11` di `R3`), sampel *first-seen* mencatat `detection_ms` dari snapshot lokal sebelumnya (`190,99 ms`), sedangkan sampel *last-seen* untuk `ai_inference_count = 59` mencatat nilai akhir **`695,9051 ms`**. Keduanya disajikan eksplisit di bawah ini.

### A. Perbandingan Per Putaran (`ONNX Runtime CPU 2t FP32`, `1920 × 1080`)

| Metrik | `R1` | `R2` | `R3` | Agregat / Gabungan |
|---|---:|---:|---:|---:|
| Durasi / CSV / AI Unik / Obs `4 Hz` | `60,1812 s` / `962` / `329` / `225` | `60,0860 s` / `963` / `314` / `223` | `60,0048 s` / `953` / `310` / `221` | **`180,272 s`** / **`2.878`** / **`953`** / **`669`** |
| **`DR_ai` (`face_count == 1`, AI unik)** | **`100,0%` (`329/329`)** | **`100,0%` (`314/314`)** | **`100,0%` (`310/310`)** | Mean **`100,0%`** (`Δ = 0,0 pp`) |
| `DR_csv` / `DR_obs` (sekunder) | `100,0%` / `100,0%` | `100,0%` / `100,0%` | `100,0%` / `100,0%` | `100,0%` / `100,0%` |
| *Missed streak* / *Extra FP* (`> 1`) | `0` / `0` | `0` / `0` | `0` / `0` | **`0` / `0`** |
| Preview FPS | `15,9684 FPS` | `16,0104 FPS` | `15,8654 FPS` | Mean `15,9481 FPS` (Min `15,8654`) |
| Max Preview Gap / Gap `> 300 ms` | `87,172 ms` / `0` | `98,528 ms` / `0` | **`615,644 ms`** / **`1`** | Total gap `> 300 ms` = **`1`** |
| AI Throughput FPS | `5,4502 FPS` | `5,2092 FPS` | `5,1496 FPS` | Mean `5,2697 FPS` |
| Detection `mean` (*first* / *last* ms) | `181,82` / `181,20` | `189,96` / `189,98` | `190,39` / `191,67` *(max `695,91`)* | — |
| CPU Mean / Max (%) | `279,31%` / `565,20%` | `270,16%` / `531,90%` | `275,32%` / `631,60%` | — |
| RAM Mean / Max (`rss_mb` MiB) | `170,29` / `178,46` | `171,51` / `176,06` | `209,35` / `217,89` | Step `+38,95 MiB` di `R3` |
| `Confidence` mean (`min–max`) | `0,8249` (`0,7983–0,8547`) | `0,8361` (`0,8272–0,8435`) | `0,8181` (`0,8053–0,8261`) | — |
| **`CV confidence`** | **`CV_round = 1,3627%`** | **`CV_round = 0,3759%`** | **`CV_round = 0,3940%`** | **`CV_inter_round = 1,0990%`** · **`CV_pooled = 1,2337%`** |
| Citra (`Brightness` / `Sat_max` / `Lap`) | `189,25` / `0,0683` / `43,72` | `138,71` / `0,0` / `77,40` | `139,11` / `0,0` / `66,39` | `dark_fraction = 0,0` di semua |
| BBox (`W × H px`, Area) & Track (`4 Hz`) | `88,6×103,4` (`0,44%`), `"5"→[]→"7"` | `68,3×77,7` (`0,26%`), `["1"]` | `67,6×79,5` (`0,26%`), `["4"]` | `0` error, `0` fallback |

### B. Pemisahan Rata-Rata `P95` Antarputaran vs `P95` Gabungan (`R1 + R2 + R3`)

| Metrik Latensi (`ms`) | `P95 R1` | `P95 R2` | `P95 R3` | **Rata-Rata `P95` Antarputaran** *(mean 3 `P95`)* | **`P95` Gabungan** *(pooled seluruh sampel)* |
|---|---:|---:|---:|---:|---:|
| `Detection latency` (*last-seen*, `n=953`) | `218,7076` | `221,8192` | `228,6207` | **`223,0492 ms`** | **`223,8514 ms`** |
| `Detection latency` (*first-seen*, `n=953`) | `219,2414` | `221,4056` | `229,6942` | **`223,4471 ms`** | **`224,0067 ms`** |
| `Tracking latency` (*last-seen*, `n=953`) | `2,1739` | `2,4124` | `2,3467` | **`2,3110 ms`** | **`2,2666 ms`** |
| `Tracking latency` (*first-seen*, `n=953`) | `2,1638` | `2,0673` | `2,1001` | **`2,1104 ms`** | **`2,1114 ms`** |
| Preview `processing_ms` (`n=2.878`) | `9,5777` | `9,9320` | `10,2220` | **`9,9106 ms`** | **`9,9828 ms`** |

---

## 4. Matriks Kelulusan Aktual (`K7-1` s.d. `K7-6` Terkunci)

| ID | Kriteria Terkunci | Hasil Aktual Terverifikasi | Status Resmi |
|---|---|---|---|
| **`K7-1`** | `DR_ai (face_count == 1)` `≥ 98,0%` tiap putaran & rata-rata 3× `≥ 99,0%` | `100,0%` pada `R1`, `R2`, `R3` · rata-rata **`100,0%`** (`953/953`) | **`PASS`** |
| **`K7-2`** | `0` kejadian *extra false positive* (`face_count > 1`) pada inferensi AI unik | **`0`** kejadian dari `953` inferensi AI unik (`R1–R3`) | **`PASS`** |
| **`K7-3`** | `0` *missed streak* berkelanjutan `> 2` inferensi AI (`max missed streak ≤ 2`) | `max_miss_streak = 0` di seluruh `R1–R3` | **`PASS`** |
| **`K7-4`** | **Gabungan 3 sub-syarat**: Preview `≥ 15,0 FPS` (`PASS`: `15,87–16,01 FPS`), Tracking `P95 ≤ 10,0 ms` (`PASS`: `2,07–2,41 ms`), dan **`0` gap `> 300 ms` per putaran** | Sub-kriteria **`0` gap `> 300 ms`** pada `R3` berstatus **`FAIL`** (`1` gap `615,644 ms` pada `t_rel = 1,102 s`) | **`PARTIAL`** *(sub-syarat gap **`FAIL`**)* |
| **`K7-5`** | `error = null`, `fallback_active = false`, `wrap_warnings = 0`, kamera kembali **`stopped`**, `0` penyimpanan biometrik/citra | Seluruh 5 syarat terverifikasi terpenuhi penuh (`state = "stopped"`) | **`PASS`** |
| **`K7-6`** | Selisih `DR_ai` antarputaran `≤ 2,0 pp` & **`CV_inter_round`** (`ddof=1`) `≤ 3,0%` | `ΔDR_ai = 0,0 pp` · **`CV_inter_round = 1,0990%`** (`CV_pooled = 1,2337%`) | **`PASS`** |
| **Keseluruhan** | Evaluasi **`CAM-007`** (Stabilitas Deteksi Anonim — Kondisi Terkendali) | `5/6` `PASS`, `1/6` `PARTIAL` (anomali `R3` & keterulangan `R1 vs R2/R3` dipertahankan) | **`FINAL / PARTIAL`** |

> **Batas Klaim Ilmiah**: `DR_ai = 100,0%` di sini mengukur kestabilan keluaran detektor terhadap **satu target gambar wajah berlapis plastik statis pada `1` skenario uji**, dan **bukan** merupakan akurasi model keseluruhan pada populasi santri maupun validasi sistem presensi.

---

## 5. Grafik Evaluasi `CAM-007` ([`plot_d061_cam007_summary.py`](../../scripts/plot_d061_cam007_summary.py))

1. **Perbandingan Performa Runtime** (`a4b5b3909d933eab11567e8b05bf73cf7219789751b8a536b2a0ed98368407ed`):
   ![Perbandingan Performa CAM-007](benchmarks/d061/plots/d061_cam007_perf_comparison.png)
2. **Confidence Deteksi & Kualitas Citra** (`8da1823975d90ad29f9a62383fe811ed6660fbf67524547904266619592332a9`):
   ![Confidence & Kualitas Citra CAM-007](benchmarks/d061/plots/d061_cam007_confidence_quality.png)
3. **Penggunaan CPU & RAM serta Trace Memori `R3`** (`e9cf9a9ae0b494f38d5cc48d235791ace18163b1c5311d8aab4a8ca49d7ff379`):
   ![CPU & RAM CAM-007](benchmarks/d061/plots/d061_cam007_cpu_ram.png)
4. **Evaluasi Preview Gap (`R1–R3` & Trace `R3`)** (`531ff45c30f45bb6b0ab5c82771a428f2732e20d114204b55e2e03b070ebf2d4`):
   ![Preview Gaps CAM-007](benchmarks/d061/plots/d061_cam007_preview_gaps.png)

---

## 6. Keterbatasan Eksperimen & Rencana Uji Lanjutan
1. **Keterbatasan keterulangan kondisi antarputaran (`R1` vs `R2`/`R3`)**: `R1` menunjukkan `brightness_mean = 189,25`, `saturated_fraction_max = 0,0683`, `laplacian = 43,72`, dan `bbox = 88,6 × 103,4 px`, sedangkan `R2` & `R3` konsisten satu sama lain (`brightness 138,71–139,11`, `sat_max = 0,0`, `laplacian 66,39–77,40`, `bbox 68,3×77,7` – `67,6×79,5 px`). Penempatan aktual pada `R2–R3` tidak disimpulkan berubah jarak fisiknya hanya dari ukuran bbox tanpa konfirmasi penguji, dan kedua perbedaan ini menjadi keterbatasan keterulangan.
2. **Anomali samping tracking `R1` & dugaan pantulan plastik**: track ID berpindah `"5" → [] → "7"` pada `t_rel = 49,000–49,266 s` saat penguji mengamati pantulan matahari pada plastik (dicatat sebagai hipotesis, belum terbukti; diuji terpisah dalam **`CAM-007A`**).
3. **Anomali stall preview & memori `R3` (`PREVIEW-001`)**: satu kejadian stall `615,644 ms` pada `t_rel = 1,102 s` (`processing_ms = 558,4946 ms`, `det_ms = 695,9051 ms`, `ΔRSS = +38,95 MiB`, `read_ms = 3,94 ms`, `face_count = 1`) dicatat pada `BUG_TRACKER.md` tanpa kesimpulan akar penyebab dan diaudit pada rencana **`CAM-007B`**.
4. **Cakupan sub-sampling `4 Hz` `_obs.jsonl`**: polling status berjalan pada `4 Hz` (`~250 ms`), lebih lambat dari laju AI CPU (`~5,2 Hz`), serta hanya menyimpan statistik dalam bbox (bukan full-frame).
