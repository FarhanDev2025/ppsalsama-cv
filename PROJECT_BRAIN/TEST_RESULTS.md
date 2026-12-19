# Hasil pengujian — 8–18 Desember 2026

## Eksekusi `D061.3` (`CAM-007` Putaran 1–3 — **`FINAL / PARTIAL`**, `9/9` SHA-256 Utuh, Kamera `stopped`, Siap ACC `CAM-007A`/`CAM-007B`)
- **Konfigurasi & isolasi sesi**: target uji gambar wajah berlapis plastik yang sama, kamera USB eksternal (`1920 × 1080 @ 30 FPS`), `mode = "lab_active"`, backend `onnxruntime_cpu` (`intra_op=2, inter_op=1, FP32`, `fallback = False`), protokol [`D061_CAM007_DETECTION_STABILITY_PROTOCOL.md`](D061_CAM007_DETECTION_STABILITY_PROTOCOL.md) (`warmup = 10,0 s`, `duration = 60,0 s`).
- **Arsip bukti bersih `R3` (`session_id = "dd021e10bd2e4009acbb6b2333251e08"`, `aborted_early = False`, `wrap_warnings = 0`)**:
  - CSV v2: `PROJECT_BRAIN/benchmarks/d061/d061_cam007_r3_20261218_162838.csv` (`270.130` B, `953` baris / **`60,0048 dtk`**; **SHA-256**: `f6aa36647aecc2546a9f1d0f2d4b453a72f48b38f8aa56ed5335b53f90111323`).
  - Observasi `4 Hz`: `PROJECT_BRAIN/benchmarks/d061/d061_cam007_r3_20261218_162838_obs.jsonl` (`192.673` B, `221` baris; **SHA-256**: `a69b96483d801ee825c5f27207522e7d44dfa7bb89717a29900ebfa6fd90f768`).
  - Metadata sesi: `PROJECT_BRAIN/benchmarks/d061/d061_cam007_r3_20261218_162838_meta.json` (`1.150` B, **SHA-256**: `f11ffc5eede16f8d9b59f36df00a9532a5979aab17a3a959cf09eead82404101`; `initial_cutoff_ts = 2026-12-18T09:24:51.399645+00:00`, `post_warmup_cutoff_ts = 2026-12-18T09:31:22.759428+00:00`).
- **Hasil `R3` (pembedaan `953` sampel telemetry CSV, `310` inferensi AI unik [`55 → 364`, `Δ = 309`], & `221` observasi `4 Hz`)**:
  - **`DR_ai (face_count == 1)`**: **`100,0%` (`310/310`)** | `DR_csv`: `100,0%` (`953/953`) | `DR_obs`: `100,0%` (`221/221`) | **`0`** *missed streak*, **`0`** `face_count > 1`.
  - **Confidence & `CV_round` (`221` obs)**: mean **`0,8181`**, median `0,8182`, min `0,8053`, P95 `0,8232`, max `0,8261`; **`CV_round = 0,3940%`** (`ddof=1`).
  - **Preview FPS**: **`15,8654 FPS`** (`max_gap = 615,644 ms`, **`1` gap `> 300 ms`**) | `processing_ms`: mean `7,5340`, median `6,5360`, P95 `10,2220`, **max `558,4946 ms`**.
  - **AI Throughput**: **`5,1496 AI FPS`** | **Detection latency (`n = 310`)**: mean `190,3879` (last-seen `191,6725`), P95 `229,6942` (last-seen `228,6207`), **max `695,9051 ms`** (`ai=59`, first-seen `272,1712 ms`).
  - **Tracking latency (`n = 310`)**: mean `1,1243`, P95 `2,1001`, max `4,4144 ms` (last-seen `7,7341 ms`, `≤ 10 ms`) | Track anonim: **`["4"]` utuh `221/221`** (`0` perubahan ID).
  - CPU mean **`275,32%`** (max `631,60%`) | RAM (`rss_mb`) mean **`209,35 MiB`** (max `217,89 MiB`, SD `4,62 MiB`) | `0` error, `0` fallback.
  - **Anomali jeda preview `R3` (`row = 9`, `t_rel_s = 1,102 s`)**: lonjakan `processing_ms = 558,4946 ms` menghasilkan jeda preview **`615,644 ms` (`> 300 ms`)** disertai kenaikan `rss_mb` `+38,95 MiB` (`172,13 → 211,08 MiB`) dan lonjakan `det_ms` `695,9051 ms` pada `ai = 59` (sementara `read_ms = 3,94 ms` normal dan `face_count = 1` tetap utuh).
  - **Kondisi citra `R3` (`221` obs)**: `brightness_mean = 139,11` (`137,22–140,93`), `saturated_fraction_max = 0,0`, `laplacian_variance = 66,39` (`54,36–80,95`), `face_width_px = 67,6 px` (`65–70`), `face_height_px = 79,5 px` (`77–81`, `0,26%` area) — konsisten dengan kondisi `R2`, berbeda dari `R1` (`88,6×103,4 px`, `br 189,25`).
- **Rekapitulasi Agregat `CAM-007` (`R1` + `R2` + `R3`: `2.878` CSV, `953` AI unik, `669` obs, `3` session ID unik)**:
  - **`K7-1` (`DR_ai` tiap putaran `≥ 98%`, mean `≥ 99%`)**: `R1 = 100%`, `R2 = 100%`, `R3 = 100%` (**mean `100,0%`**) → **`PASS`** *(hasil sesi statis target plastik, bukan akurasi populasi nyata)*.
  - **`K7-2` (`0` *extra FP* `face_count > 1`)**: **`0`** dari `953` inferensi AI unik → **`PASS`**.
  - **`K7-3` (`max missed streak ≤ 2`)**: **`0`** di seluruh `R1–R3` → **`PASS`**.
  - **`K7-4` (Preview `≥ 15 FPS`, `0` gap `> 300 ms` tiap putaran, trk `P95 ≤ 10 ms`)**: Preview mean `15,9481 FPS` (min `15,8654 FPS`), tracking `P95` pooled `2,1114 ms` / *last-seen* `2,2666 ms` (`≤ 10 ms`), namun sub-kriteria **`0` gap `> 300 ms` berstatus `FAIL`** akibat **`1` gap `615,644 ms`** di `R3` → **`PARTIAL`**.
  - **`K7-5` (`error=null`, `fallback=False`, `wrap=0`, `stopped`, `0` privasi)**: seluruh persyaratan terverifikasi terpenuhi (`state = "stopped"`, `0` error/fallback/wrap/privasi) → **`PASS`**.
  - **`K7-6` (`ΔDR_ai ≤ 2 pp` & `CV_inter_round ≤ 3,0%`)**: `ΔDR_ai = 0,0 pp`; rata-rata confidence per putaran `[0,824855, 0,836098, 0,818122]` memberi **`CV_inter_round = 1,0990%`** (`≤ 3,0%`; `CV_pooled = 1,2337%`) → **`PASS`**.
- **Finalisasi & Dokumen Lanjutan**: laporan konsolidasi penuh + 4 grafik PNG (`9/9` SHA-256 cocok, kontinuitas integer `ai_inference_count` `100%`, pemisahan mean `P95` antarputaran vs `P95` gabungan) tersimpan pada [`PROJECT_BRAIN/D061_CAM007_FINAL_REPORT.md`](D061_CAM007_FINAL_REPORT.md); entri anomali `R3` (`PREVIEW-001`) + audit read-only `cv_lab/engine.py` pada [`PROJECT_BRAIN/BUG_TRACKER.md`](BUG_TRACKER.md); protokol tambahan [`D061_CAM007A_REFLECTION_PROTOCOL.md`](D061_CAM007A_REFLECTION_PROTOCOL.md) dan [`D061_CAM007B_LATENCY_MEMORY_AUDIT_PLAN.md`](D061_CAM007B_LATENCY_MEMORY_AUDIT_PLAN.md) menunggu **ACC** pengguna sebelum eksekusi (`CAM-008` belum dimulai).

## Eksekusi `D061.3` (`CAM-007` Putaran 2 / `cam007_r2` — **`PASS & ACC` Putaran; Audit Kondisi `R1` vs `R2`; Persiapan `R3`**)
- **Konfigurasi**: target uji gambar wajah berlapis plastik, kamera USB eksternal (`1920 × 1080 @ 30 FPS`), `mode = "lab_active"`, backend `onnxruntime_cpu` (`intra_op=2, inter_op=1, FP32`, `fallback = False`), protokol [`D061_CAM007_DETECTION_STABILITY_PROTOCOL.md`](D061_CAM007_DETECTION_STABILITY_PROTOCOL.md) (`warmup = 10,0 s`, `duration = 60,0 s`), tanpa identifikasi biometrik/embedding/penyimpanan citra.
- **Arsip bukti bersih (`0` modifikasi, `session_id = "6905ef7f0c47434e94d7f79896be3373"`, `aborted_early = False`, `wrap_warnings = 0`)**:
  - CSV v2: `PROJECT_BRAIN/benchmarks/d061/d061_cam007_r2_20261218_162053.csv` (`273.029` B, `963` baris / **`60,0860 dtk`**; **SHA-256**: `7e308ccfd424ce9f0dd283141e1c399f960dceae4380e17fc276d0267f9a447f`).
  - Observasi `4 Hz`: `PROJECT_BRAIN/benchmarks/d061/d061_cam007_r2_20261218_162053_obs.jsonl` (`194.646` B, `223` baris; **SHA-256**: `8140ff338c6a13d7c3b26c8d8309bf9793fa4b6fb7cbdb812be196c93b95555f`).
  - Metadata sesi: `PROJECT_BRAIN/benchmarks/d061/d061_cam007_r2_20261218_162053_meta.json` (`1.150` B, **SHA-256**: `5dcd2b45b96710c131fdf3d65d798da8a704f638ca00e49a1888f16dc410e2af`; `initial_cutoff_ts = 2026-12-18T09:15:24.880602+00:00`, `post_warmup_cutoff_ts = 2026-12-18T09:22:58.764313+00:00`).
- **Pembedaan jumlah data**: **`963`** sampel telemetry CSV (`60,0860 dtk`), **`314`** inferensi AI unik (`ai_inference_count` `55 → 368`, `Δ = 313`), dan **`223`** observasi status `4 Hz`.
- **Hasil deteksi & performa `R2`**:
  - **`DR_ai (face_count == 1)` (`K7-1` per putaran)**: **`100,0%` (`314/314`)** | `DR_csv`: `100,0%` (`963/963`) | `DR_obs`: `100,0%` (`223/223`).
  - **Kehilangan deteksi & deteksi tambahan**: **`0`** *missed streak* (`max_miss_streak = 0`), **`0`** kejadian `face_count > 1` (`K7-2 PASS`, `K7-3 PASS`).
  - **Confidence & `CV_round` (`223` obs)**: mean **`0,8361`**, median `0,8363`, min `0,8272`, P95 `0,8409`, max `0,8435`; **`CV_round = 0,3759%`** (`ddof=1`).
  - **Evaluasi agregat `K7-1` mean (`≥ 99,0%`) dan `K7-6` (`ΔDR_ai` & `CV_inter_round`)**: tetap **`PENDING`** hingga `R3` selesai.
  - **Preview FPS**: **`16,0104 FPS`** (`max_gap = 98,5279 ms`, **`0` gap `> 300 ms`**) | `processing_ms`: mean `6,8559`, median `6,4972`, P95 `9,9320` (`3,7786–43,2046`) | **AI Throughput**: **`5,2092 AI FPS`**.
  - **Detection latency (`n = 314`, ms)**: min `143,3211`, **mean `189,9557`**, median `189,2496`, **P95 `221,4056`**, max `259,3025`.
  - **Tracking latency (`n = 314`, ms)**: min `0,5965`, **mean `1,1459`**, median `1,0068`, **P95 `2,0673`**, max `4,5783` (`≤ 10 ms`) | Track anonim: **`["1"]` utuh `223/223`** (`0` perubahan ID).
  - CPU mean **`270,16%`** (max `531,90%`) | RAM (`rss_mb`) mean **`171,51 MiB`** (max `176,06 MiB`, SD `1,32 MiB`) | **`0` error**, **`0` fallback**.
- **Audit perbedaan kondisi terukur `R1` vs `R2` (keterbatasan keterulangan kondisi eksperimen)**:
  - `Brightness mean`: **`189,25`** (`R1`) → **`138,71`** (`R2`).
  - `Saturated fraction` maksimum: **`0,0683`** (`R1`) → **`0,0`** (`R2`).
  - `Laplacian variance` mean: **`43,72`** (`R1`) → **`77,40`** (`R2`).
  - `Bounding box` mean (`1920×1080`): **`88,6 × 103,4 px`** (`0,44%` di `R1`) → **`68,3 × 77,7 px`** (`0,26%` di `R2`).
  - `CV confidence`: **`1,3627%`** (`R1`) → **`0,3759%`** (`R2`).
  - `Perubahan track ID teramati`: **`1`** (`"5" → [] → "7"` di `R1`) → **`0`** (`["1"]` utuh di `R2`).
  - `Detection rate` (`DR_ai`): tetap **`100%`** pada kedua putaran.
  - **Batasan penafsiran**: hubungan sebab-akibat tidak disimpulkan dari dua sesi ini tanpa pengujian pembanding terkontrol, dan **tidak disimpulkan bahwa jarak fisik berubah hanya dari ukuran bounding box** (kondisi penempatan aktual perlu dikonfirmasi kepada penguji). Perbedaan pencahayaan serta ukuran bounding box dicatat sebagai **keterbatasan keterulangan kondisi eksperimen**, sambil mempertahankan temuan anomali tracking `R1` dan rencana uji tambahan pantulan cahaya setelah `CAM-007` selesai.
- **Status `R2`**: **`PASS & ACC`** (kriteria per putaran). Kamera terverifikasi **`stopped`**; perekam **`cam007_r3`** disiapkan (`RECORDER_READY`).

## Eksekusi `D061.3` (`CAM-007` Putaran 1 / `cam007_r1` — **`PASS & ACC`**; Kondisi Aktual Plastik & Korelasi Anomali Samping; Persiapan **`R2`**)
- **Konfigurasi & kondisi aktual terlaporkan**: target uji berupa **gambar wajah yang dilapisi plastik** ditempatkan statis pada jarak fisik `1,50 meter`, kamera USB eksternal (`1920 × 1080 @ 30 FPS`), `mode = "lab_active"`, backend `onnxruntime_cpu` (`intra_op=2, inter_op=1, FP32`, `fallback = False`), protokol [`D061_CAM007_DETECTION_STABILITY_PROTOCOL.md`](D061_CAM007_DETECTION_STABILITY_PROTOCOL.md) (`warmup = 10,0 s`, `duration = 60,0 s`), tanpa identifikasi biometrik/embedding/penyimpanan citra. Penguji mengamati **pantulan cahaya matahari pada permukaan plastik** saat ID tracking sempat menghilang (`t ≈ 49,0 dtk`).
- **Arsip bukti bersih (`session_id = "6736432a4b584e5bb6f4a34cc4662819"`, `aborted_early = False`, `wrap_warnings = 0`)**:
  - CSV v2: `PROJECT_BRAIN/benchmarks/d061/d061_cam007_r1_20261218_161046.csv` (`272.818` B, `962` baris / **`60,1812 dtk`**; **SHA-256**: `683e7e9eb15ad87cd6992e9729206de7a80d223bceaba5cfa16b8ba9310aefe2`).
  - Observasi `4 Hz`: `PROJECT_BRAIN/benchmarks/d061/d061_cam007_r1_20261218_161046_obs.jsonl` (`199.741` B, `225` baris; **SHA-256**: `072c897bd1d4efab1cb2f4b986b18768a832571c25bc79b0aa669bbc4ddc0d92`).
  - Metadata sesi: `PROJECT_BRAIN/benchmarks/d061/d061_cam007_r1_20261218_161046_meta.json` (`1.150` B, **SHA-256**: `d7648b5df1bd2653b5f9115ab67696ebe7841d7c901746b658a0cd479b91ef81`; `initial_cutoff_ts = 2026-12-18T09:01:32.309305+00:00`, `post_warmup_cutoff_ts = 2026-12-18T09:14:04.064384+00:00`).
- **Hasil deteksi (berdasarkan `329` inferensi AI unik `ai_inference_count` `56 → 384`, `Δ = 328`)**:
  - **`DR_ai (face_count == 1)` (metrik utama `K7-1`)**: **`100,0%` (`329/329`)** | `DR_csv`: `100,0%` (`962/962`) | `DR_obs`: `100,0%` (`225/225`).
  - **Kehilangan deteksi & deteksi tambahan**: **`0`** *missed streak* (`max_miss_streak = 0`), **`0`** kejadian `face_count > 1` (*extra detection* `K7-2 PASS`).
  - **Confidence & `CV_round` (`225` obs)**: mean **`0,8249`**, median `0,8245`, min `0,7983`, P95 `0,8439`, max `0,8547`; **`CV_round = 1,3627%`** (`(s / mean) × 100%`, `ddof=1`).
- **Metrik performa & kondisi terukur**:
  - **Preview FPS**: **`15,9684 FPS`** (`max_gap = 87,172 ms`, **`0` gap `> 300 ms`**) | `processing_ms`: mean `6,5136`, median `6,0883`, P95 `9,5777` (`3,6243–26,7848`) | **AI Throughput**: **`5,4502 AI FPS`**.
  - **Detection latency (`n = 329`, ms)**: min `147,6931`, **mean `181,8242`**, median `176,4913`, **P95 `219,2414`**, max `376,0752`.
  - **Tracking latency (`n = 329`, ms)**: min `0,6187`, **mean `1,1436`**, median `0,9413`, **P95 `2,1638`**, max `3,2341` (`≤ 10 ms`).
  - CPU mean **`279,31%`** (max `565,20%`) | RAM (`rss_mb`) mean **`170,29 MiB`** (max `178,46 MiB`, SD `3,72 MiB`) | **`0` error**, **`0` fallback**.
  - Kondisi citra & bbox aktual (`225` obs): `face_width_px = 88,6 px` (`81–99`), `face_height_px = 103,4 px` (`94–123`, `0,44%` area `1080p`), `laplacian_variance = 43,72` (`24,58–62,93`), `brightness_mean = 189,25` (`174,41–199,68`), `dark_fraction = 0,0`, `saturated_fraction_max = 0,0683`.
- **Audit korelasi anomali tracking (`"5" → [] → "7"` pada `t_rel_s = 49,000–49,266 s`) & dugaan pantulan cahaya**:
  - **Dugaan penyebab (*hipotesis, bukan akar penyebab terbuktikan*)**: pantulan cahaya matahari pada permukaan plastik yang diamati langsung oleh penguji di sekitar momen hilangnya tracking sementara (`"5" → [] → "7"`).
  - **Hasil pemeriksaan korelasi metrik aktual `_obs.jsonl`**:
    - `laplacian_variance` turun tajam tepat saat anomali: dari `50,59` (`t=48,438 s`) → `35,58` (`t=48,719 s`) → **`24,73`** (`t=49,000 s`, `track_ids=[]`) → `33,41` (`t=49,266 s`, `track_ids=[]`), lalu pulih `45,18` (`t=49,547 s`, `track_ids=["7"]`).
    - Terdapat pergeseran rezim antara segmen pra-anomali (`183` obs: `brightness mean 191,11`, `saturated_fraction mean 0,02136`, bbox mean `87,45 × 101,86 px`) dan pasca-anomali (`40` obs: `brightness mean 180,96`, `saturated_fraction mean 0,00006`, bbox mean `93,70 × 110,58 px`).
    - Namun di dalam bounding box pada tepat `t=49,000–49,266 s`, `saturated_fraction` tercatat **`0,0`** dan `brightness` **`183,96–184,66`** (sedangkan puncak saturasi `0,0683` pada `t=25,094 s` tidak memutus track `"5"`), serta `detection_confidence` tetap stabil tinggi (`0,8073` & `0,8325`). Karena JSONL `4 Hz` hanya mencatat metrik di dalam crop bbox (bukan saturasi latar belakang ataupun koordinat pergeseran `(x,y)` frame ke frame), korelasi ini mendukung perlunya uji pembanding, namun belum membuktikan mekanisme tunggal secara kausal.
- **Status `R1`**: **`PASS & ACC`** (`K7-1`–`K7-5 PASS` untuk `R1`; `K7-6` menunggu `R2–R3`). Untuk `R2` & `R3`, gunakan target, posisi, jarak (`1,50 m`), dan pencahayaan sesetara mungkin (catat tiap perubahan kondisi); uji tambahan terkontrol **dengan vs tanpa pantulan cahaya** direncanakan **setelah `CAM-007` selesai**. Perekam **`cam007_r2`** disiapkan (`RECORDER_READY`).

## Eksekusi `D061.3` (`CAM-006` Jarak Fisik 3,00 Meter — **`PASS & ACC`**; Konsolidasi `1–3 m` & Protokol **`CAM-007`**)
- **Konfigurasi & subjek uji**: **Pengujian langsung menggunakan satu subjek manusia sukarela** untuk evaluasi deteksi wajah dan tracking anonim pada jarak fisik **`3,00 meter`** dari kamera USB eksternal (`1920 × 1080 @ 30 FPS`), `mode = "lab_active"`, backend `onnxruntime_cpu` (`2t FP32`, `fallback = False`), pencahayaan & posisi kamera konsisten dengan `CAM-004`/`CAM-005`, tanpa identifikasi biometrik/embedding/identitas.
- **Arsip bukti bersih (`0` kontaminasi `CAM-005`, durasi aktual `29,9633 dtk` pasca-5 dtk stabilisasi)**:
  - CSV v2: `PROJECT_BRAIN/benchmarks/d061/d061_cam006_3m_20261218_155745.csv` (`136.268` B, `481` baris / `29,9633 dtk`; **SHA-256**: `1eb11fd04f0671f6b29e2350421a8bd796d73740388a94d47a89695a08438a52`).
  - Observasi `4 Hz`: `PROJECT_BRAIN/benchmarks/d061/d061_cam006_3m_20261218_155745_obs.jsonl` (`98.703` B, `113` baris; **SHA-256**: `bf0e420f9a7a6965d2d310f0f40710490c8c6e7df51ea63fbddaecb797162f6d`).
  - Metadata sesi: `PROJECT_BRAIN/benchmarks/d061/d061_cam006_3m_20261218_155745_meta.json` (`1.149` B, **SHA-256**: `03a74bc61c3e6b362f9f01446a0bda1dad6ad83d0ba035a46604649bbe11cd2f`; `session_id = "92a07aaa158542c5a4a0be223cc7ff47"`, `warmup = 5,0 dtk`, `duration = 30,0 dtk`, `aborted_early = False`, `wrap_warnings = 0`).
- **Pembedaan jumlah data**: `481` sampel telemetry CSV (`29,9633 dtk`), `158` inferensi AI unik (`Δ counter = 157`: `29 → 186`), dan `113` observasi status `4 Hz`.
- **Metrik performa**:
  - Preview FPS: **`16,0196 FPS`** (`max_gap = 82,7479 ms`, **`0` gap `> 300 ms`**) | AI Throughput: **`5,2397 AI FPS`**
  - Detection latency (`ms`): min `150,9921`, **mean `187,6664`**, median `186,3371`, **P95 `221,7096`**, max `239,9396`
  - Tracking latency (`ms`): min `0,6722`, **mean `1,1647`**, median `0,9332`, **P95 `2,0869`**, max `6,9270` (`≤ 10 ms`)
  - Preview `processing_ms`: min `3,6839`, mean `6,7551`, median `6,4770`, P95 `9,8632`, max `12,8496`
  - CPU proses: mean **`269,94%`**, max `565,20%` | RAM (`rss_mb` binary MiB): mean **`172,18 MiB`**, max `233,61 MiB`, SD `7,97 MiB`
- **Metrik kualitas, bounding box, & tracking pada `3,00 m` (`481/481` CSV `face_count = 1`; `113/113` obs `quality_faces`)**:
  - Proporsi deteksi sesi tunggal: **`100,0%`** *(berlaku khusus untuk sesi tunggal ini, bukan akurasi keseluruhan model)* | Track ID: **`["3"]`** konsisten `113/113` (`0` ID switch & `0` duplikasi berdasarkan observasi `4 Hz` yang tersedia).
  - Ukuran kotak wajah (`1920×1080`): `face_width_px` **`124,9 px`** (`118–138`), `face_height_px` **`150,7 px`** (`138–169`, P95 `161,4`), `frame_area_ratio` **`0,91%`** (`0,79–1,12%`).
  - Ketajaman & pencahayaan: `laplacian_variance` mean **`70,61`** (`36,36–104,76`), `brightness_mean` **`104,34`** (`98,19–110,46`), `dark_fraction = 0,0`, `saturated_fraction = 0,0`, `detection_confidence` mean **`0,8397`** (`0,8008–0,8679`).
- **Konsolidasi `CAM-004`–`CAM-006` (`1–3 m`) & Protokol `CAM-007`**:
  - Laporan konsolidasi lengkap jendela `~30 dtk` setara (dengan pemisahan eksplisit observasi `4 Hz` `CAM-004` `76` obs `19,79 dtk` vs `CAM-005`/`006` `113` obs penuh), keterbatasan penelitian, referensi SHA-256 penuh, dan **5 grafik PNG** (`PROJECT_BRAIN/benchmarks/d061/plots/`) tersimpan pada [`PROJECT_BRAIN/D061_DISTANCE_CONSOLIDATION_1M_TO_3M.md`](D061_DISTANCE_CONSOLIDATION_1M_TO_3M.md).
  - Protokol pengujian stabilitas deteksi **`CAM-007`** (target uji sintetis atau manekin berstruktur wajah manusia, jarak terkendali `1,50 m`, `3 × (10 s warmup + 60 s pengukuran)`, definisi `DR_ai` / `DR_csv` / `DR_obs`, kriteria kelulusan `K7-1`–`K7-6`, isolasi sesi, dan format laporan) disusun di [`PROJECT_BRAIN/D061_CAM007_DETECTION_STABILITY_PROTOCOL.md`](D061_CAM007_DETECTION_STABILITY_PROTOCOL.md).
- **Status**: **`CAM-006 PASS & ACC`**. Kamera terverifikasi **`stopped`**, `error = null`; menunggu **ACC protokol `CAM-007`** sebelum eksekusi.

## Eksekusi `D061.3` (`CAM-005` Jarak Fisik 2,00 Meter — **`PASS & ACC`**; Audit Konsistensi `CAM-004` vs `CAM-005`; Persiapan **`CAM-006`**)
- **Konfigurasi & subjek uji**: **Pengujian langsung menggunakan satu subjek manusia sukarela** untuk evaluasi deteksi wajah dan tracking anonim pada jarak fisik **`2,00 meter`** dari kamera USB eksternal (`1920 × 1080 @ 30 FPS`), `mode = "lab_active"`, backend `onnxruntime_cpu` (`2t FP32`, `fallback = False`), pencahayaan & posisi kamera konsisten dengan `CAM-004`, tanpa identifikasi biometrik/embedding/identitas.
- **Arsip bukti bersih (`0` kontaminasi `CAM-004`/`monitoring`, durasi aktual `30,192 dtk` pasca-5 dtk stabilisasi)**:
  - CSV v2: `PROJECT_BRAIN/benchmarks/d061/d061_cam005_2m_20261218_155105.csv` (`137.235` B, `484` baris / `30,192 dtk`; **SHA-256**: `2f571a601b2b8b3f0e354c7d79aa4ebcde3fca0db77613f7d18a858a2471d6ac`).
  - Observasi `4 Hz`: `PROJECT_BRAIN/benchmarks/d061/d061_cam005_2m_20261218_155105_obs.jsonl` (`98.719` B, `113` baris; **SHA-256**: `92f674c91f95a04f3ee35bfb3343a8e0a7227557831acf58788c4198055b6be8`).
  - Metadata sesi: `PROJECT_BRAIN/benchmarks/d061/d061_cam005_2m_20261218_155105_meta.json` (`1.149` B, **SHA-256**: `488ce459cd3bb976183e460de76b0b7f824bf430a9ec207f77973ef70756da21`; `session_id = "966255d27e3d4a0f89c01958aa30efb6"`, `warmup = 5,0 dtk`, `duration = 30,0 dtk`, `wrap_warnings = 0`).
- **Pembedaan jumlah data**: `484` sampel telemetry CSV (`30,192 dtk`), `160` inferensi AI unik (`Δ counter = 159`), dan `113` observasi status `4 Hz`.
- **Metrik performa**:
  - Preview FPS: **`15,998 FPS`** (`max_gap = 83,017 ms`, **`0` gap `> 300 ms`**) | AI Throughput: **`5,2663 AI FPS`**
  - Detection latency (`ms`): min `147,50`, **mean `185,67`**, median `183,61`, **P95 `217,91`**, max `252,52`
  - Tracking latency (`ms`): min `0,60`, **mean `1,11`**, median `0,88`, **P95 `2,07`**, max `4,21` (`≤ 10 ms`)
  - Preview `processing_ms`: min `3,95`, mean `6,72`, median `6,18`, P95 `10,10`, max `13,85`
  - CPU proses: mean **`269,77%`**, max `531,90%` | RAM (`rss_mb` binary MiB): mean **`171,44 MiB`**, max `232,13 MiB`, SD `9,63 MiB`
- **Metrik kualitas, bounding box, & tracking pada `2,00 m` (`484/484` CSV `face_count = 1`; `113/113` obs `quality_faces`)**:
  - Proporsi deteksi sesi tunggal: **`100,0%`** *(berlaku khusus untuk sesi tunggal ini, bukan akurasi keseluruhan model)* | Track ID: **`["2"]`** konsisten `113/113` (`0` ID switch & `0` duplikasi berdasarkan observasi `4 Hz` yang tersedia).
  - Ukuran kotak wajah (`1920×1080`): `face_width_px` **`199,1 px`** (`184–209`), `face_height_px` **`254,6 px`** (`207–281`), `frame_area_ratio` **`2,45%`** (`2,01–2,76%`).
  - Ketajaman & pencahayaan: `laplacian_variance` mean **`47,57`** (`35,06–67,55`), `brightness_mean` **`122,48`** (`113,74–133,65`), `dark_fraction = 0,0`, `saturated_fraction = 0,0`, `detection_confidence` mean **`0,8490`** (`0,8317–0,8792`).
- **Audit konsistensi antarjarak (`CAM-004` `1,00 m` vs `CAM-005` `2,00 m`, jendela setara `30 dtk`)**:
  - *Perbandingan performa jendela setara `~30 dtk`* (`CAM-004` slice `[5,0..35,0 s]` = `481` baris CSV / `29,948 dtk` vs `CAM-005` penuh `484` baris CSV / `30,192 dtk`):
    - Preview FPS: `16,028` vs `15,998 FPS` (`max_gap` `88,0 ms` vs `83,017 ms`, `0` gap `>300 ms` pada keduanya)
    - AI unik & throughput: `153` unik (`Δ=152`, `5,0755 AI FPS`) vs `160` unik (`Δ=159`, `5,2663 AI FPS`)
    - Detection `mean / P95`: `193,05 / 258,43 ms` vs `185,67 / 217,91 ms`
    - Tracking `mean / P95`: `1,20 / 2,07 ms` vs `1,11 / 2,07 ms` | Preview `proc`: `6,74 / 9,83 ms` vs `6,72 / 10,10 ms`
    - CPU mean / RAM mean: `256,29% / 159,72 MiB` vs `269,77% / 171,44 MiB`
  - *Keterbatasan cakupan JSONL `CAM-004`*: observasi `4 Hz` `CAM-004` hanya mencakup `~19–20 dtk` akhir sesi (`76` obs) dari total `49,554 dtk` sesi penuh, sedangkan `CAM-005` mencakup penuh jendela `30,192 dtk` (`113` obs).
  - *Analisis ukuran bounding box & ketiadaan zoom/crop kode*: dari `1,00 m` ke `2,00 m`, `face_width_px × face_height_px` turun dari `250,0 × 313,8 px` (`3,78%` area) menjadi `199,1 × 254,6 px` (`2,45%` area) — rasio tinggi **`81,1%`** (vs proyeksi pinhole ideal `50%`). Verifikasi kode (`cv_lab/engine.py`) memastikan aplikasi **tidak** melakukan *software zoom* maupun *crop* sebelum *letterbox* `1920×1080 → 640×640`; perbedaan ini dapat dipengaruhi sudut lensa UVC/auto-framing hardware kamera USB, sedikit variasi posisi kepala/postur, maupun titik acuan pengukuran jarak. Karena baru tersedia satu sesi per jarak, hubungan sebab-akibat belum dapat disimpulkan (`CAM-006` `3,00 m` akan memberi titik ukur ketiga).
- **Status**: **`CAM-005 PASS & ACC`**. Kamera **`stopped`**, `error = null`; perekam **`CAM-006`** (`--scenario cam006_3m --warmup 5 --duration 30`) disiapkan.

## Eksekusi `D061.3` (`CAM-004` Jarak Fisik 1,00 Meter — **`PASS & ACC`**; Persiapan **`CAM-005`**)
- **Konfigurasi & subjek uji aktual (koreksi D061)**: **Pengujian langsung menggunakan satu subjek manusia sukarela** (wajah peneliti sendiri, bukan foto, poster, manekin, gambar sintetis, ataupun data santri) untuk evaluasi deteksi wajah dan tracking anonim pada jarak fisik **`1,00 meter`**, kamera USB eksternal (`1920 × 1080 @ 30 FPS`), `mode = "lab_active"`, backend `onnxruntime_cpu` (`2t FP32`, `fallback = False`), tanpa identifikasi biometrik/embedding/identitas.
- **Arsip bukti & alasan pemilihan sesi utama**:
  - Sesi awal `08:45:08Z–08:45:16Z` (`d061_cam004_1m_20261218_154058.csv` `46` baris, `_obs.jsonl` `11` baris, `_meta.json`) dihentikan `2,8 dtk` sesudah stabilisasi dan tetap disimpan utuh sebagai **jejak audit**.
  - Sesi penuh **`08:45:23Z`** (`d061_cam004_1m_session2_20261218_154553.csv`, **SHA-256**: `e7a13ee7360c7c7392c7567e30b18c6cb8f2b4b5e9a664515bfd5e4e8dcfa7ff`; `_obs.jsonl`, **SHA-256**: `96c95b4e30d9a87bf79e24b5996f702881dffc349518cfc488b0213ed04591f3`) dijadikan **hasil utama** karena kamera aktif penuh dan stabil pada jarak terukur `1,00 m`.
- **Pembedaan jenis jumlah data & perbandingan durasi aktual vs rencana**:
  - *Durasi rencana vs aktual*: protokol menargetkan `5,0 dtk` stabilisasi + `30,0 dtk` pengukuran; sesi penuh `08:45:23Z` berjalan **`49,554 dtk`** total (`44,523 dtk` pasca-5 dtk stabilisasi di CSV), sedangkan perekaman polling status `4 Hz` (`_obs.jsonl`) mencakup `~19–20 dtk` akhir sesi tersebut karena `task-1722` mulai memantau di tengah sesi berjalan.
  - *Jumlah sampel telemetry CSV*: **`801`** baris total / **`720`** baris pasca-5 dtk stabilisasi (terpisah penuh dari `monitoring`).
  - *Jumlah inferensi AI unik (`ai_inference_count`)*: **`240`** unik penuh (`Δ=239`) / **`225`** unik pasca-5 dtk (`Δ=224`).
  - *Jumlah observasi status (`4 Hz` JSONL)*: **`76`** baris (`quality_faces` + `track_ids`).
- **Metrik performa (jendela pasca-stabilisasi `5 dtk`: `720` sampel CSV, `44,523 dtk`, `225` inferensi AI unik)**:
  - Preview FPS: **`16,149 FPS`** (`max_gap = 97,516 ms`, **`0` gap `> 300 ms`**) | AI Throughput: **`5,0311 AI FPS`** (`Δ=224`; sesi penuh `801` baris: `4,8230 AI FPS`)
  - Detection latency (`ms`): min `148,05`, **mean `194,59`**, median `184,67`, **P95 `261,38`**, max `412,11`
  - Tracking latency (`ms`): min `0,68`, **mean `1,23`**, median `0,99`, **P95 `2,24`**, max `5,85` (`≤ 10 ms`)
  - Preview `processing_ms`: min `3,98`, mean `6,73`, median `6,06`, P95 `10,16`, max `24,13`
  - CPU proses: mean **`251,40%`**, max `531,90%` | RAM (`rss_mb` binary MiB): mean **`158,42 MiB`**, max `237,15 MiB`, SD `9,34 MiB` (sesi penuh `801` baris: mean `166,31 MiB`)
- **Metrik kualitas, bounding box, & tracking pada `1,00 m` (`801/801` CSV `face_count = 1`; `76/76` obs `quality_faces`)**:
  - Proporsi terdeteksi pada sesi ini: **`100,0%`** *(catatan ilmiah: bukan klaim akurasi keseluruhan model)* | Track ID: **`["1"]`** konsisten `76/76` (`0` ID switch, `0` duplikasi)
  - Ukuran kotak wajah (`1920×1080`): `face_width_px` **`250,0 px`** (`246–255`), `face_height_px` **`313,8 px`** (`306–321`), `frame_area_ratio` **`3,78%`** (`3,65–3,92%`)
  - Ketajaman & pencahayaan: `laplacian_variance` mean **`49,47`** (`44,68–53,04`), `brightness_mean` **`119,86`** (`118,15–121,85`), `dark_fraction = 0,0`, `saturated_fraction = 0,0`, `detection_confidence` mean **`0,8547`** (`0,8437–0,8860`).
- **Status**: **`CAM-004 PASS & ACC`**. Kamera kembali **`stopped`**, `error = null`; perekam `CAM-005` (`cam005_2m`) disiapkan.

## Eksekusi `D061.3` (`CAM-001` s.d. `CAM-003` **`PASS`**; Persiapan **`CAM-004`**)
- **Waktu & perangkat**: 18 Desember 2026, kamera USB eksternal (`1920 × 1080 @ 30 FPS`), server `127.0.0.1:8765` (`PID = 2276`, `mode = "monitoring"`, backend default terpasang `onnxruntime_cpu 2t FP32`).
- **Arsip bukti asli**: `PROJECT_BRAIN/benchmarks/d061/d061_cam001_003_monitoring.csv` (disalin identik dari `Downloads\lab-telemetry-v2 (20).csv`, `270.664` B, **SHA-256**: `5a0bbf9de8ddf622eb62f97cb52affd8b224a19a6574485b435f39bf82bbe87c`).
- **Verifikasi independen (`1.800` sampel, `26` kolom `CSV v2`)**:
  - Durasi: **`113,558 dtk`** | Resolusi: **`1920 × 1080`** (100% sampel) | Mode: **`monitoring`** (`0` inferensi AI)
  - Preview FPS (interval timestamp): **`15,842 FPS`** | Latency `processing_ms`: mean **`8,434 ms`**, P95 **`16,168 ms`**
  - Jeda antarsampel: max **`182,381 ms`**, jeda `> 500 ms`: **`0`**
  - CPU proses (`psutil`): mean **`92,211%`**, max **`403,200%`** (`row 986` pada `t = 62,506 dtk`, saat `processing_ms = 10,358 ms` dan `RAM = 171,53 MiB`; `73` sampel `> 200%` — lonjakan thread sesaat pada 8 logical cores tanpa mengganggu kelancaran preview)
  - RAM proses (`rss_mb` binary MiB): mean **`172,565 MiB`**, max **`177,023 MiB`**, SD **`2,022 MiB`**
- **Status skenario**: **`CAM-001 PASS`** (kamera USB eksternal aktif), **`CAM-002 PASS`** (`1920 × 1080`), **`CAM-003 PASS`** (telemetry stabil + konfirmasi visual browser pengguna). **`CAM-004`** (jarak 1 meter target uji nonpersonal) disiapkan beserta pemisahan telemetry via reset sesi `Engine.start()` & `scripts/record_d061_session.py`.

## Eksekusi `D060` — Koreksi Dokumentasi, Validasi Regresi Penuh, & Finalisasi `v0.3.1` (`FINAL / PASS` Cakupan Non-Kamera; Uji Kamera Fisik **`NOT RUN`**)
- **Waktu pelaksanaan**: 18 Desember 2026 (`2026-12-18`), tanpa mengubah arsitektur, model, parameter produksi (`max_age=15, n_init=3, max_iou_distance=0,7`, `thresholds: "NOT CALIBRATED"`), maupun dependency `.venv`/`work/openvino-bench-venv`.
- **Ketidaksesuaian yang diaudit & dikoreksi**:
  1. Memperbaiki angka latensi ArcFace `ORT CPU` Tahap 5B pada `FINAL_REPORT_STAGE1_TO_6.md` (`21,4686 ms` / GPU `7,1143 ms` [`3,02×`] pada benchmark subproses `5B`, dipisahkan tegas dari `25,1598 ms` / GPU `6,9169 ms` [`3,64×`] pada uji mandiri manual dashboard `5B.2`).
  2. Melengkapi seluruh 12 hash SHA-256 yang sebelumnya dipotong elipsis di tabel bukti `FINAL_REPORT_STAGE1_TO_6.md` menjadi 64 karakter penuh sesuai berkas aktual.
  3. Mengoreksi klaim usang pada `README.md` (menghapus instruksi wajib `CV_TRACKER_MANIFEST` MobileNetV2 & klaim salah *"OpenVINO belum diimplementasikan/diuji"*, menambahkan `--constraint constraints-tested.txt`, preview MJPEG `20 FPS`, `work/openvino-bench-venv`, & konvensi satuan **binary MiB** `rss_mb`).
  4. Menambahkan banner sinkronisasi `D060` pada 6 dokumen historis yang tertinggal di fase awal (`MASTER_BLUEPRINT.md`, `HARDWARE_SPECIFICATION.md`, `PROGRESS_TRACKER.md`, `DEVELOPMENT_ROADMAP.md`, `TEST_CHECKLIST.md`, `ANTIGRAVITY_HANDOFF.md`) tanpa menghapus jejak historisnya.
  5. Mencatat eksplisit perbedaan versi paket Python/OpenAPI internal (`0.2.0` dipertahankan tanpa ubah kode) terhadap versi arsip rilis dokumentasi `v0.3.1`.
- **Hasil Regresi & Validasi `D060`**:
  - **Automated tests `.venv` utama**: Run #1 mencatat `41 passed, 1 failed` (`test_stage3b_engine_pipeline_multi_object_occlusion_and_expiry`: `tracking_ms_active_p95 = 13,392 ms > 10,0 ms` akibat jitter CPU sesaat); Run #2 ulang tanpa ubah assertion menghasilkan **`42 passed, 0 failed` (`33,18 s`)** (`PROJECT_BRAIN/stage6-d060-tests.xml`).
  - **Automated tests `work/openvino-bench-venv`**: **`42 passed, 0 failed` (`50,39 s`)** (`PROJECT_BRAIN/stage6-d060-ov-venv-tests.xml`).
  - **Dependency consistency**: `pip check` bersih (`No broken requirements found.`) pada kedua venv; `.venv` freeze SHA-256 identik **`029b056b58c8c4b7f63daffda9b1a4cc52019ae5cb748e8b756f5fa668735df3`**.
  - **Module/Import, Config, API, Model, Doc, & JS syntax check**: import 5 modul `cv_lab` `PASS`; validasi `pyproject.toml`, `models/detector.json` (`NOT CALIBRATED`), `detector/tracker.example.json` `PASS`; `API_PATHS_COUNT = 12` cocok dengan `PROJECT_BRAIN/openapi.json`; `4/4` model SHA-256 cocok; `19/19` dokumen konsistensi hadir & lulus; `node --check` script inline `cv_lab/static/index.html` exit `0`.
  - **Uji fisik kamera**: **`NOT RUN`** sesuai instruksi (kamera tetap `stopped`; checklist manual disiapkan di `OPERATIONS_AND_HANDOVER_GUIDE.md`).

## Eksekusi Tahap 6 — Audit Akhir & Finalisasi Laboratorium Computer Vision (`D059`; **`FINAL / PASS`** dalam Ruang Lingkup Laboratorium Anonim `0.3.0`)
- **Finalisasi Tahap 5E**: ditetapkan resmi sebagai **`FINAL / PARTIAL`**, mempertahankan Bagian B pengukuran jarak fisik `1–3 m` webcam USB sebagai **`NOT TESTED`**, `thresholds` tetap **`"NOT CALIBRATED"`**, dan menyatakan eksplisit bahwa simulasi skala piksel (`Q5E-3`) ≠ jarak fisik serta ukuran input tensor model (`48/112/640 px`) ≠ ambang kualitas tervalidasi.
- **Audit keseluruhan (`D001–D059`) & laporan akhir**: disusun lengkap pada [`FINAL_REPORT_STAGE1_TO_6.md`](file:///C:/Users/MAHTUM/Documents/Codex/2026-12-08/files-pasted-by-the-user-master/outputs/Pesantren_AI_Computer_Vision/PROJECT_BRAIN/FINAL_REPORT_STAGE1_TO_6.md), [`FINAL_PROJECT_CHECKPOINT.md`](file:///C:/Users/MAHTUM/Documents/Codex/2026-12-08/files-pasted-by-the-user-master/outputs/Pesantren_AI_Computer_Vision/PROJECT_BRAIN/FINAL_PROJECT_CHECKPOINT.md), [`OPERATIONS_AND_HANDOVER_GUIDE.md`](file:///C:/Users/MAHTUM/Documents/Codex/2026-12-08/files-pasted-by-the-user-master/outputs/Pesantren_AI_Computer_Vision/PROJECT_BRAIN/OPERATIONS_AND_HANDOVER_GUIDE.md), [`API_CONTRACT.md`](file:///C:/Users/MAHTUM/Documents/Codex/2026-12-08/files-pasted-by-the-user-master/outputs/Pesantren_AI_Computer_Vision/PROJECT_BRAIN/API_CONTRACT.md), [`THIRD_PARTY_NOTICES.md`](file:///C:/Users/MAHTUM/Documents/Codex/2026-12-08/files-pasted-by-the-user-master/outputs/Pesantren_AI_Computer_Vision/THIRD_PARTY_NOTICES.md), [`BUG_TRACKER.md`](file:///C:/Users/MAHTUM/Documents/Codex/2026-12-08/files-pasted-by-the-user-master/outputs/Pesantren_AI_Computer_Vision/PROJECT_BRAIN/BUG_TRACKER.md), dan [`README.md`](file:///C:/Users/MAHTUM/Documents/Codex/2026-12-08/files-pasted-by-the-user-master/outputs/Pesantren_AI_Computer_Vision/README.md).
- **Final Automated Regression Tests & Validasi Teknis (`Tahap 6`)**:
  - `.venv` utama (`PROJECT_BRAIN/stage6-final-tests.xml`, `--basetemp=..\..\work\pytest_tmp_main`): **`42 passed, 0 failed`** (`34,70 s`).
  - `work/openvino-bench-venv` (`PROJECT_BRAIN/stage6-final-ov-venv-tests.xml`, `--basetemp=..\..\work\pytest_tmp_ov`): **`42 passed, 0 failed`** (`47,63 s`).
  - Inline JS `cv_lab/static/index.html` (`9.042` B): `node --check` exit **`0`**.
  - `pip check`: **`No broken requirements found.`** pada `.venv` utama & `work/openvino-bench-venv`; freeze `.venv` SHA-256 **`029b056b58c8c4b7f63daffda9b1a4cc52019ae5cb748e8b756f5fa668735df3`**; `yolov8n-face-lindevs.onnx` SHA-256 **`8d0bfb0c3383c5bd7a78dd24ef79a21e2aa456619b6ab5e53867092d1c7dc414`**.
- **Paket *source-only* terbaru**: `outputs/Pesantren_AI_Computer_Vision_source_only_v0.3.0_final.zip` (tanpa `.venv`, `work/`, `.onnx`, `.bin`, `.download`, gambar `.png/.jpg`, maupun data pribadi; diverifikasi `testzip() is None` dan dicatat checksum-nya pada file `.sha256` pendamping).
- **Runtime akhir**: `state = "stopped"`, `actual_backend = "onnxruntime_cpu"`, `threads = 2`, `tracker_mode = "spatial_temporal"`, `thresholds = "NOT CALIBRATED"`, `arcface = "NOT IMPLEMENTED — outside delivered scope"`.

## Eksekusi Tahap 5E Bagian A — Evaluasi Kualitas Gambar & Simulasi Skala Piksel Offline (`D058`; Difinalisasi **`FINAL / PARTIAL`** di `D059` dengan Bagian B **`NOT TESTED`**)
- **Waktu & konfigurasi**: 9 Desember 2026 (`2026-12-09T13:36:30Z`), skrip [`eval_stage5e_quality_offline.py`](file:///C:/Users/MAHTUM/Documents/Codex/2026-12-08/files-pasted-by-the-user-master/outputs/Pesantren_AI_Computer_Vision/scripts/eval_stage5e_quality_offline.py) terhadap [`quality()`](file:///C:/Users/MAHTUM/Documents/Codex/2026-12-08/files-pasted-by-the-user-master/outputs/Pesantren_AI_Computer_Vision/cv_lab/vision.py#L18-L42) + `YOLOv8n-face` (`ONNX Runtime CPU 2t FP32`, `input = 640`, `conf = 0,4`, `nms_iou = 0,45`; `thresholds` tetap **`"NOT CALIBRATED"`**) pada 30 sampel nonpersonal `S2_single_frontal_clean` (`seed = 20261209`, total `540` inferensi).
- **Ringkasan `Q5E-1` — Ketajaman (`laplacian_variance` vs blur Gaussian `σ`)**:
  - `σ = 0,0` (`L median = 160,17`, Q25 `93,61`–Q75 `351,51`): `100,0%` (`30/30`), conf `0,8542`, IoU `0,8636`
  - `σ = 1,0` (`L = 37,52`): `100,0%` (`30/30`), conf `0,8506` | `σ = 2,0` (`L = 11,09`): `100,0%` (`30/30`), conf `0,8403`
  - `σ = 3,5` (`L = 4,68`): `96,67%` (`29/30`), conf `0,8345` | `σ = 5,0` (`L = 3,28`): `90,0%` (`27/30`), conf `0,8264`
  - `σ = 7,0` (`L = 2,66`): **`80,0%` (`24/30`)**, conf `0,7933`, IoU `0,8348`.
- **Ringkasan `Q5E-2` — Pencahayaan (`brightness_mean` vs `gain`)**:
  - `gain = 0,20` (`B = 24,67`, `dark = 0,3220`, `sat = 0,0`): `96,67%` (`29/30`), conf `0,8531`
  - `gain = 0,40` (`B = 49,73`, `dark = 0,1197`): `100,0%` (`30/30`), conf `0,8489` | `gain = 0,70` (`B = 87,30`, `dark = 0,0496`): `100,0%`, conf `0,8526`
  - `gain = 1,00` (`B = 125,35`, `dark = 0,0283`, `sat = 0,0070`): `100,0%`, conf `0,8542`
  - `gain = 1,35` (`B = 162,49`, `sat = 0,1629`): `100,0%`, conf `0,8491` | `gain = 1,70` (`B = 187,38`, `sat = 0,3630`): `100,0%`, conf `0,8374`.
- **Ringkasan `Q5E-3` — Ukuran Bounding Box & Simulasi Skala Piksel `1920 × 1080` *(BUKAN Jarak Fisik Kamera USB)***:
  - `300 px` (~1 m dekat simulasi): `100,0%`, mean `225,4 × 299,7 px` (`3,269%` frame), conf `0,8637`, `100% ≥ 48 px`, `100% ≥ 112 px`
  - `220 px` (~1 m batas bawah): `100,0%`, mean `164,2 × 218,1 px` (`1,734%`), conf `0,8463`, `100% ≥ 48 px`, `100% ≥ 112 px`
  - `140 px` (~2 m simulasi): `100,0%`, mean `105,1 × 137,3 px` (`0,702%`), conf `0,8183`, `100% ≥ 48 px`, `100% ≥ 112 px`
  - `90 px` (~3 m simulasi): **`93,33%` (`28/30`)**, mean `69,0 × 90,1 px` (`0,303%`), conf `0,8016`, `93,33% ≥ 48 px`, namun hanya **`3,33% ≥ 112 px`**
  - `60 px` (> 3 m simulasi): **`76,67%` (`23/30`)**, mean `46,0 × 61,9 px` (`0,138%`), conf `0,7788`, **`0,0% ≥ 112 px`**
  - `36 px` (sub-48 px): **`6,67%` (`2/30`)**, mean `31,0 × 41,5 px` (`0,062%`), conf `0,5331`, `0% ≥ 48 px`.
- **Evaluasi Kriteria `K5E-1`–`K5E-6`**: **`K5E-1=PASS`**, **`K5E-2=PASS`**, **`K5E-3=PASS`**, **`K5E-4=PARTIAL`** *(skala piksel Bagian A PASS; jarak fisik 1–3 m Bagian B `NOT TESTED`)*, **`K5E-5=PASS`**, **`K5E-6=PASS`**.
- **Artifak & Checksum SHA-256 (`PROJECT_BRAIN/benchmarks/stage5e/`)**:
  - `stage5e_summary.json` (`14.288` B): `bf4c0bf73d228705f7fd896be0a7fe35b36aed0302fd34c90cdd7ab4f43185a6`
  - `stage5e_quality_raw.csv` (`88.259` B): `fab033be4c78c4525bc62863ef0e8c4841045353a1325c4aa11a9d6346730e74`
  - `stage5e_quality_curves.png` (`245.472` B): `0cf3dd2315d0c25c2ac088e66b785d57a1f02adc16c6867208a09201e0b135bd`
  - `q5e1_sharpness_curve.png` (`85.072` B): `0ebaae0064356ee5e4fdf4b0ced582668f9f7f59b3ceda0c6a3094ce48d55139`
  - `q5e2_lighting_curve.png` (`87.994` B): `1983b106c12f8dbdf75e9c7802f818f9a3384920d04a8a0af3c3e6571c5ace8e`
  - `q5e3_scale_distance_curve.png` (`82.016` B): `c7bad43f1ade4a1332c322d57817a00f649960391b4109ee84304415610bd505`
  - `eval.log` (`28.582` B): `d4d440fd7979880b69ba5686dfb0e1e8ee7e85c2b425c298632e3092171d8822`
- **Integritas & Keterbatasan**: `.venv` utama (`029b056b...df3`), `yolov8n-face-lindevs.onnx` (`8d0bfb0c...c414`), `cv_lab/` (`thresholds: "NOT CALIBRATED"` & Deep SORT `15/3/30/0,7`), serta server (`state=stopped`, `onnxruntime_cpu 2t`, `arcface="NOT IMPLEMENTED"`) 100% utuh. Keterbatasan: transformasi offline tidak mensimulasikan *motion blur*, *sensor read noise* kamera nyata, maupun *FoV* optik webcam fisik `1–3 m` (Bagian B ditunda).

## Persiapan & Rancangan Tahap 5E — Evaluasi Kualitas Gambar & Jarak Kamera (`D057`; Bagian A Selesai **`FINAL / PASS`** di `D058`; Bagian B Fisik **`NOT TESTED`**)
- **Keputusan ACC Tahap 5D Bagian A (`D056` → `D057`)**: ditetapkan **`FINAL / PASS` (`6/6` gerbang `K5D-1`–`K5D-6`)**, parameter Deep SORT produksi tetap **`max_age=15, n_init=3, nn_budget=30, max_iou_distance=0,7`** (hasil `T5D-6` disimpan murni sebagai rekomendasi penelitian), dan **Tahap 5D Bagian B (*live event-marked*) tetap berstatus `NOT TESTED`**.
- **Rancangan Tahap 5E (`PROJECT_BRAIN/STAGE5E_QUALITY_DISTANCE_DESIGN.md`)**:
  - **Bagian A (Offline Terkontrol Nonpersonal, `seed = 20261209`)**: evaluasi fungsi [`quality()`](file:///C:/Users/MAHTUM/Documents/Codex/2026-12-08/files-pasted-by-the-user-master/outputs/Pesantren_AI_Computer_Vision/cv_lab/vision.py#L18-L42) pada 30 sampel `S2_single_frontal_clean` untuk kurva ketajaman (`Q5E-1`, `laplacian_variance` vs 6 tingkat blur Gaussian), pencahayaan (`Q5E-2`, `brightness_mean` / `dark_fraction` / `saturated_fraction` vs 6 tingkat gain), serta skala ukuran bounding box jarak ekivalen `1 m, 2 m, 3 m` pada kanvas `1920 × 1080` (`Q5E-3`).
  - **Bagian B (Protokol Fisik Webcam 1080p Nonpersonal — Terpisah/Menunggu ACC)**: pengukuran aktual `1 m`, `2 m`, `3 m` × 2 kondisi cahaya (terang normal & redup) memakai **objek uji nonpersonal** (tanpa foto/video/biometrik/identitas) untuk memvalidasi *FoV* kamera USB nyata.
  - **Kriteria kelulusan (`K5E-1`–`K5E-6`)**: tersusun objektif, tanpa mengulang benchmark Tahap 1–5D sebelumnya, kamera tetap `stopped`.

## Eksekusi Tahap 5D Bagian A — Evaluasi & Investigasi Tracking Anonim Offline GT (`D056`; **`FINAL / PASS`** dalam Cakupan Sintetis Offline; Bagian B Live tetap **`NOT TESTED`**)
- **Waktu & ruang lingkup**: 9 Desember 2026 (`2026-12-09T13:26:51Z`), skrip `scripts/eval_stage5d_tracking.py` pada [`AnonymousTracker`](file:///C:/Users/MAHTUM/Documents/Codex/2026-12-08/files-pasted-by-the-user-master/outputs/Pesantren_AI_Computer_Vision/cv_lab/vision.py#L256-L387) (`mode = "spatial_temporal"`, `max_age = 15`, `n_init = 3`, `nn_budget = 30`, `max_iou_distance = 0.7`; **0** deskriptor wajah/ArcFace/identitas; konfigurasi produksi & kamera `stopped` tidak diubah).
- **Ringkasan hasil `T5D-1` s.d. `T5D-6`**:
  - **`T5D-1` — Oklusi Singkat Bertanda Waktu (`3, 5, 10, 14` frame `< max_age = 15`)**: **`4/4` (`100%`)** mempertahankan ID `"1"` tepat pada frame pertama kemunculan ulang (`frame 18, 20, 25, 29`), **`0` ID switch**, **`0` duplikasi**, `tracking_ms` P95 `1,0861–1,7645 ms`, dan seluruh kejadian tercatat eksplisit dengan penanda waktu di `stage5d_event_log.jsonl` (`113` entri event log).
  - **`T5D-2` — Investigasi *Re-Entry* (`gap ∈ {5, 18}`, `Δx ∈ {0, 60, 120, 200} px`, searah vs berbalik)**: pada `gap = 5` (`< max_age`), ID `"1"` bertahan hingga `Δx = 120 px` (`IoU vs last_visible = 0,0`, tertolong prediksi kecepatan Kalman + gerbang IoU/Mahalanobis) lalu putus di **`Δx = 200 px`** (`["1", "2"]`); pada `gap = 18` (`> max_age`), `7/7` menghasilkan ID baru `"2"`.
  - **`T5D-3` — *Detection Flicker* & Pembakaran ID *Tentative* (`n_init = 3`)**: `steady_entry` → ID `"1"` (`0` ID terbuang); reproduksi pola `cpu_5a` (`1-1-0-0-0-1-1-1`) → melompat ke **`"2"`** (`1` ID *tentative* terbuang); `double_flicker_drop` (`1-0-1-1-0-1-1-1`) → melompat ke **`"3"`** (`2` ID *tentative* terbuang). Mengonfirmasi akar penyebab loncatan ID `"1" → "3" → "6"` pada `cpu_5a`.
  - **`T5D-4` — Asimetri Expiry *Wall-Clock* (`3,24 Hz` CPU vs `14,30 Hz` GPU)**: pada jeda `0,5 s` dan `1,0 s`, keduanya mempertahankan `"1"`; pada **`1,5 s` (`5` CPU vs `21` GPU)** dan **`2,0 s` (`6` CPU vs `29` GPU)**, **CPU masih mempertahankan `"1"` sedangkan GPU sudah kedaluwarsa menjadi `"2"`**; pada `5,0 s` (`16` CPU vs `72` GPU) keduanya kedaluwarsa.
  - **`T5D-5` — Kontinuitas, Duplikasi, & Persilangan 2–3 Objek GT** (`cross_2obj_equal_vel`, `cross_2obj_diff_vel`, `cross_2obj_mid_occlusion`, `cross_3obj_star`, `parallel_3obj_clean`): **`5/5` (`100%`) continuity**, **`0` ID switch**, **`0` track loss**, **`0` duplikasi**; agregat latensi aktif mean **`1,216 ms`**, P95 **`1,9967 ms`** (`≤ 10,0 ms` **`PASS`**), max `5,5396 ms`.
  - **`T5D-6` — Perbandingan Sensitivitas Parameter Offline *(Read-Only, Tidak Mengubah Server)***: `n_init = 2` meniadakan loncatan ID pada uji *flicker* (`["1"]`); `max_age = 45` mempertahankan ID melewati jeda GPU `1,5 s` (`True`), keduanya tetap `100%` continuity / `0` switch pada `cross2` & `cross3`; `max_iou_distance = 0,8` tidak memberi perbaikan tambahan atas `0,7` pada uji `T5D-2`.
- **Gerbang Kelulusan `K5D-1`–`K5D-6`**: **`6/6 PASS`** (`K5D-1=PASS`, `K5D-2=PASS`, `K5D-3=PASS`, `K5D-4=PASS`, `K5D-5=PASS`, `K5D-6=PASS`).
- **Automated Regression Tests (`pytest --basetemp`)**: **`42/42 PASS`** pada `.venv` utama (`34,76 s`) dan **`42/42 PASS`** pada `work/openvino-bench-venv` (`44,26 s`); `pip check` bersih; tidak ada berkas `.js` eksternal terpisah. *(Catatan lingkungan: fixture `%TEMP%\pytest-of-MAHTUM` terkena Windows `WinError 5`, diatasi dengan flag `--basetemp` di dalam `work/` tanpa mengubah isi test maupun `cv_lab/`.)*
- **Artifak & Checksum SHA-256 (`PROJECT_BRAIN/benchmarks/stage5d/`)**:
  - `stage5d_summary.json` (`11.325` B): `0ccee499f640ffff56bfdc31077ec826596667cc1fd6941d20f695385f521f78`
  - `stage5d_raw.csv` (`73.139` B): `8af22ea7de0811ede78d0a6434e22fc2379742862e9cec14270150d9849881c1`
  - `stage5d_event_log.jsonl` (`23.299` B): `bccda7d57c95e3828d83537ffa8a4793f39f3fe862dadfff8cbe257a7066df9c`
  - `eval.log` (`22.656` B): `634901dc5eb9f6c3fab67160daf3c4a7e0ee70e2bf0b24d4dd287daedda15a57`
- **Keterbatasan objektif**: (1) uji `T5D-5` memakai trajektori linear halus bebas *NMS suppression* antar-kotak sehingga belum merepresentasikan oklusi total berkepanjangan dua wajah bertumpuk atau gerakan kepala non-linear ekstrem pada webcam nyata (Bagian B live *event-marked* ditunda); (2) menaikkan `max_age`/`n_init = 2` secara teoretis menambah risiko *ghost track* dan konfirmasi *false-positive* sesaat sehingga belum diterapkan ke `cv_lab/`.
- **Integritas baseline**: `.venv` utama (`029b056b58c8c4b7f63daffda9b1a4cc52019ae5cb748e8b756f5fa668735df3`), `yolov8n-face-lindevs.onnx` (`8d0bfb0c3383c5bd7a78dd24ef79a21e2aa456619b6ab5e53867092d1c7dc414`), parameter produksi (`max_age=15, n_init=3, max_iou_distance=0.7`), dan server `127.0.0.1:8765` (`state=stopped`, `actual_backend=onnxruntime_cpu`, `threads=2`) 100% utuh.

## Persiapan & Rancangan Tahap 5D — Evaluasi & Investigasi Keterbatasan Tracking Anonim (`D055`; Bagian A Selesai **`FINAL / PASS`** di `D056`; Bagian B Live Ditunda)
- **Status**: **AUDIT READ-ONLY & RANCANGAN SELESAI (`NOT TESTED`)**; tidak ada perubahan `cv_lab/`, model, dependency, maupun pengaktifan kamera. Seluruh bukti & checksum `D001–D054` dipertahankan utuh.
- **Temuan audit log Tahap 5A (read-only pada `stage4c_cpu_5a_20261209_185621_obs.jsonl`, CSV `cpu_5a`, & `stage4c_gpu_5a_20261209_190451_obs.jsonl`)**:
  1. *Tentative ID burn* (`n_init = 3`): teramati pada `cpu_5a` (`ai = 305..312`, `t = 92,77–94,92 dtk`), dua deteksi masuk menciptakan ID *tentative* `"2"`, lalu gugur saat 3 siklus tanpa deteksi (`fc = 0`), sehingga konfirmasi berikutnya melompat ke `"3"`.
  2. *Kehilangan track saat gerak cepat / keluar frame* (`time_since_update == 0` & `max_iou_distance = 0,7`): pada `cpu_5a` (`idx = 381`, `ai = 337`, `t = 102,75 dtk`), meski `face_count = 1` masih terdeteksi, pergeseran melebihi gerbang Kalman/IoU langsung memutus `track_ids` menjadi `[]` dan memicu ID *tentative* baru sebelum hilang ke `"6"` pada *re-entry* `t = 112,20 dtk`.
  3. *Asimetri expiry berbasis jumlah update*: `max_age = 15` berarti `~1,05 dtk` pada GPU (`14,30 AI FPS`) vs `~4,63 dtk` pada CPU (`3,24 AI FPS`).
- **Rancangan & Checklist Pra-Uji (`T5D-1` s.d. `T5D-6`, `K5D-1` s.d. `K5D-6`)**: tersimpan pada `PROJECT_BRAIN/STAGE5D_TRACKING_DESIGN.md` (oklusi bertanda waktu, investigasi *re-entry*, persilangan 2–3 objek sintetis GT, studi sensitivitas parameter read-only, serta protokol opsional live *event-marked*). Menunggu ACC sebelum eksekusi.

## Eksekusi Tahap 5C — Validasi Teknis Facial Landmark Terisolasi (`D054`; **`FINAL / PASS`** dalam Cakupan Terisolasi)
- **Waktu & lingkungan uji**: 9 Desember 2026 (`2026-12-09T13:17:57Z`), subproses bersih pada **`work/openvino-bench-venv`** (`seed = 20261209`, skrip `scripts/benchmark_stage5c_landmark.py`).
- **Model & bukti (`L1`)**: **`landmarks-regression-retail-0009`** (OpenVINO OMZ `2022.1/models_bin/3/.../FP32/`, lisensi **Apache License 2.0**, di luar Git pada `work/eval_models/landmark/`):
  - `.xml`: `51.883` B | SHA-256: `4664b6785c1454c25483d008a6a542bd95aec4f7d6269106b351b31999979600`
  - `.bin`: `762.464` B | SHA-256: `0700711ab6d1a738cc16fafda2b040de8e9e0cc8b13430ee3ddd6abbe8c81969`
  *(Catatan audit: dokumen rancangan awal `D053` mencantumkan prefix hash hasil penelusuran rilis OMZ lain; unduhan resmi aktual dari server OpenVINO `2022.1/models_bin/3` diverifikasi kontrak IR v11 `float32 [1,3,48,48] → float32 [1,10,1,1]` dan berlisensi Apache-2.0.)*
- **Tahap 5C.1 — Standalone (`3 × [10 warmup + 50 iterasi] = 150 sampel/perangkat`) & Konsistensi CPU vs GPU**:
  - **`ov_cpu_2t_fp32`** (`['CPU']`, `FP32`, `[1,10,1,1]`, `100%` finite): `compile_cold = 457,3 ms` (`compile_warm_mean = 128,389 ms`), `warmup_mean = 13,481 ms`, latensi **mean `0,9618 ms`**, **median `0,9821 ms`**, **P95 `1,631 ms`** (`≤ 5,0 ms` **`PASS`**), max `2,7387 ms`; RSS `39,23 → 83,11 → peak 86,91 → after_close 72,15 MiB`; `sys_avail_after_min = 921,0 MiB`.
  - **`ov_gpu_fp32`** (`['GPU.0']`, `FP32`, `[1,10,1,1]`, `100%` finite): `compile_cold = 7.581,774 ms` (`compile_warm_mean = 315,455 ms`), `warmup_mean = 17,278 ms`, latensi **mean `1,383 ms`**, **median `1,292 ms`**, **P95 `2,6308 ms`**, max `3,7957 ms`; RSS `39,28 → 138,96 → peak 182,31 → after_close 114,62 MiB`; `sys_avail_after_min = 804,9 MiB`.
  - **Konsistensi numerik CPU vs GPU** (10 tensor sintetis `[1,3,48,48]`, `seed=20261209`): `MAE_norm = 1,0e-7`, `max_abs_diff_norm = 3,6e-7`.
  - **Temuan arsitektural penting**: untuk crop sekecil `48×48`, **`CPU 2t FP32` lebih cepat (`0,9618 ms` vs `1,383 ms` GPU)**, kompilasi awal **16,6×** lebih cepat, dan hemat **95,4 MiB** peak RSS. *(Catatan pengukuran: `cpu_mean_pct` terukur `0,0%` pada standalone karena 50 iterasi total ~48 ms lebih singkat daripada interval tick `psutil.cpu_percent`.)*
- **Tahap 5C.2 — Evaluasi Konsistensi Geometris 30 Crop Nonpersonal (`S2_single_frontal_clean`, tanpa menyimpan crop/template/ArcFace)**:
  - `30/30` (`100,0%`) bentuk keluaran `[1,10,1,1]`, `30/30` finite, `30/30` berada pada `[0,0, 1,0]`.
  - `30/30` (`100,0%`) memenuhi seluruh urutan anatomis frontal (`eye_order_ok`, `mouth_order_ok`, `vertical_order_ok`).
  - `30/30` (`100,0%`) menghasilkan transformasi *similarity affine* `112 × 112` non-degeneratif (`cv2.estimateAffinePartial2D` + `warpAffine` di RAM, `det > 1e-4`), latensi crop mean `1,5006 ms` / P95 `2,2493 ms`, max deviasi CPU vs GPU pada 30 crop `1,8e-7`.
- **Tahap 5C.3 — Co-Residency Pola B (`YOLOv8` GPU FP32 + `landmarks-regression-retail-0009` CPU 2t FP32 dalam 1 `ov.Core`, `3 × [10 warmup + 30 siklus] = 90 siklus`)**:
  - **3/3 putaran `PASS` (`0` crash)**: `YOLOv8 ['GPU.0'] FP32` (`mean 31,8531 ms`, `P95 34,7941 ms`) + `Landmark ['CPU'] FP32` (`mean 3,3577 ms`, `P95 5,4065 ms`; sedikit naik saat berbagi 2 thread CPU/bus setelah dispatch GPU), **kombinasi total mean `35,218 ms` / P95 `40,0397 ms`**, CPU proses `65,4%`.
  - RSS `before = 39,27 → after_yolo = 241,72 → after_both = 256,80` (`+15,08 MiB` beban muat landmark) → `peak = 315,95 → after_close = 198,91 MiB`; `sys_avail_after_min = 837,6 MiB >= 350 MiB`.
- **Evaluasi gerbang `L1`–`L6`**: **`6/6 PASS`** (`L1=PASS`, `L2=PASS`, `L3=PASS`, `L4=PASS [P95 standalone CPU 1,631 ms]`, `L5=PASS`, `L6=PASS`).
- **Artifak & Checksum SHA-256** (`PROJECT_BRAIN/benchmarks/stage5c/`):
  - `stage5c_landmark_summary.json` (`3.956` B): `11da76e596006405d2161615db6e77bea84aff62f7f3581699f02afa6682b7b6`
  - `stage5c_landmark_raw.csv` (`1.539` B): `39e6184721694a3ac72c5c5781010636e24e5582aa32c916ffc72d076ea6ebbb`
  - `stage5c_geometry_30crops.csv` (`6.562` B): `1ac0f21d0b2e1ab891759d1b0461824f67940dc7bc9baa253d9a54a61dc7f139`
  - `eval.log` (`7.918` B): `6b6cf50e99bdcf32566be742b422be2190cba513b355a99ed93a0c213e6375b3`
- **Verifikasi integritas akhir**: `.venv` utama (`029b056b58c8c4b7f63daffda9b1a4cc52019ae5cb748e8b756f5fa668735df3`, `pip check` bersih), `yolov8n-face-lindevs.onnx` (`8d0bfb0c3383c5bd7a78dd24ef79a21e2aa456619b6ab5e53867092d1c7dc414`), `cv_lab/`, dan server (`http://127.0.0.1:8765/api/status`: `state=stopped`, `actual_backend=onnxruntime_cpu`, `threads=2`, `arcface="NOT IMPLEMENTED"`) 100% utuh.
- **Keterbatasan objektif**: (1) `WIDER FACE val` tidak memiliki anotasi piksel landmark resmi sehingga yang terbukti adalah konsistensi anatomis relatif (`30/30`) dan affine non-degeneratif, bukan *NME*; (2) cakupan crop frontal (`S2`), belum menguji pose ekstrem/oklusi berat; (3) pada co-residency Pola B `P95` landmark naik ke `5,4065 ms`; (4) **tidak membuktikan** pengenalan identitas, `FAR/FRR` ArcFace, atau presensi.

## Persiapan & Rancangan Tahap 5C — Validasi Teknis Facial Landmark Terisolasi (`D053`; Diperbarui Menjadi **`FINAL / PASS`** di `D054`)
- **Audit kandidat model landmark (read-only, tanpa ubah kode/dependency/server)**:
  - **Kandidat Utama**: **`landmarks-regression-retail-0009` (FP32 IR, OpenVINO Open Model Zoo v2022.1, lisensi Apache-2.0)** — murni *crop-level* 5-point regressor (`[1,3,48,48]` BGR → `[1,10,1,1]` 5 titik `[0,1]`), cocok melengkapi `YOLOv8n-face` tanpa mengganti detektor utama dan berjalan langsung pada `ov.Core` (Pola B `D050`); SHA-256 referensi `.xml` (`8ede1c8a...70ac1`) & `.bin` (`71199e8d...03955`).
  - **Pembanding teraudit (read-only)**: `det_500m.onnx` di dalam `buffalo_sc.zip` (`2.524.817` byte, `SHA-256 terukur 5e4447f5...4ea3a`, *Non-Commercial Research Only*, detektor penuh 9-head `[1,3,?,?]`) dan `face_detection_yunet_2023mar.onnx` (OpenCV Zoo, MIT, ~233 KB, `SHA-256 8f2383e4...52fa4`, detektor penuh 5-landmark).
- **Rancangan pengujian (`PROJECT_BRAIN/STAGE5C_LANDMARK_ISOLATED_DESIGN.md`)**: benchmark subproses terisolasi `landmarks-regression-retail-0009` pada `OpenVINO CPU 2t FP32` vs `GPU FP32` (150 sampel/perangkat), uji geometri & transformasi affine 5 titik pada 30 crop wajah frontal nonpersonal `WIDER FACE val` (`S2_single_frontal_clean`, tanpa meneruskan ke ArcFace/identitas), serta uji co-residency Pola B (`YOLOv8 GPU` + `Landmark CPU` dalam 1 `ov.Core`). Kriteria `L1`–`L6` & batasan ilmiah dicatat eksplisit; kamera tetap **`stopped`** menunggu ACC eksekusi.

## ACC Finalisasi Tahap 5B.2 (`FINAL / PASS` Cakupan Inferensi Terisolasi — `D052`) & Audit Kesenjangan Akhir Tiga Komponen
- **Bukti pengujian manual dashboard tersimpan (`PROJECT_BRAIN/benchmarks/stage5b2/manual_dashboard_arcface_results.json`)**:
  - **CPU (`onnxruntime_cpu`, `2t FP32`, `fallback = False`)**: compile **`96,734 ms`**, latensi mean **`25,1598 ms`**, P95 **`35,7638 ms`**, RAM setelah load **`72,27 MiB`**, output `[1, 512]` 100% finite, SHA-256 cocok.
  - **GPU (`openvino_gpu_fp32`, `FP32`, `fallback = False`)**: compile **`5.213,845 ms`**, latensi mean **`6,9169 ms`**, P95 **`7,5563 ms`**, RAM setelah load **`296,92 MiB`**, output `[1, 512]` 100% finite, SHA-256 cocok.
  - **Perbandingan aktual**: GPU **`3,64×` lebih cepat** dengan **penurunan latensi `72,51%`** (`25,1598 → 6,9169 ms`).
- **Status finalisasi**:
  - **Tahap 5B.2**: ditetapkan **`FINAL / PASS`** dalam cakupan validasi teknis dashboard & pengujian inferensi terisolasi (`42/42` automated tests PASS di kedua venv + pengujian manual CPU/GPU PASS).
  - **Tahap 5B (`D049`)**: status **`PARTIAL`** tetap dipertahankan bersama bukti crash dual-GPU `0xC0000005` dan sensitivitas DLL Pola A (`D050`), serta rekomendasi kandidat komputasi `single_runtime_hetero_hybrid` (Pola B).
- **Audit kesenjangan akhir ketiga komponen**: tersusun tanpa mengulang benchmark sebelumnya pada `PROJECT_BRAIN/FINAL_THREE_COMPONENT_GAP_AUDIT.md`. Pengenalan identitas, *5-point alignment*, registrasi biometrik, dan integrasi presensi tetap **`NOT IMPLEMENTED / NOT TESTED`**. Kamera tetap **`stopped`**, backend default **`onnxruntime_cpu` (`2t`)**, dan seluruh konfigurasi/dependency utama utuh.

## Finalisasi Validasi Teknis Tiga Model Tahap 5B.2 (`D051` — **`FINAL / PASS` Cakupan Validasi Teknis & Dashboard Terisolasi**; **42/42 Automated Tests `PASS`**)
- **Backup & integritas**: salinan rollback pra-ubah tersimpan di `PROJECT_BRAIN/benchmarks/stage5b2/backup_before_stage5b2/{api.py, index.html}`. Seluruh bukti Tahap 1–5B.1 (termasuk crash dual-GPU `0xC0000005` `D049` dan sensitivitas DLL Pola A `D050`) dipertahankan; benchmark sebelumnya tidak diulang. `.venv` utama (`029b056b...df3`) & `yolov8n-face-lindevs.onnx` (`8d0bfb0c...c414`) utuh.
- **Implementasi dashboard & endpoint terisolasi (`cv_lab/validation.py`, `cv_lab/api.py`, `cv_lab/static/index.html`)**:
  - `GET /api/validation-summary`: menyajikan pembedaan eksplisit **`MODEL_VERIFIED`**, **`LIVE_TESTED`**, dan **`INTEGRATED`** untuk `YOLOv8` (`True/True/True`), `Deep SORT` (`True/True/True`), dan `ArcFace w600k_mbf.onnx` (`True/False/False`), serta kandidat rekomendasi **`single_runtime_hetero_hybrid (Pola B)`**.
  - `POST /api/arcface/isolated-test` & tombol dashboard **`Uji Mandiri ArcFace (Sintetis)`**: menjalankan inferensi `[1,3,112,112] → [1,512]` FP32 di subproses terisolasi menggunakan tensor sintetis nonbiometrik (`seed = 20261209`), terpisah 100% dari pipeline kamera (`integrated_into_camera_pipeline = False`, `biometric_data_used = False`, `identity_matching = False`, kamera tetap `stopped`).
- **Automated regression tests (40 tes lama + 2 tes baru `tests/test_stage5b2_panel_and_arcface_isolated.py`)**:
  - `node --check` (`index.html`): **PASS** (exit code `0`).
  - **`.venv` utama (`PROJECT_BRAIN/stage5b2-tests.xml`)**: **42 passed, 0 failed in 43,88 s** (mencakup verifikasi real fallback eksplisit saat OpenVINO tidak ada & inferensi CPU `w600k_mbf.onnx` terisolasi).
  - **`work/openvino-bench-venv` (`PROJECT_BRAIN/stage5b2-ov-venv-tests.xml`)**: **42 passed, 0 failed in 53,37 s** (mencakup verifikasi nyata `OpenVINO GPU FP32` `['GPU.0']` tanpa fallback & `ORT CPU 2t` pada `w600k_mbf.onnx`).
- **Checklist manual dashboard**: tersimpan pada `PROJECT_BRAIN/STAGE5B2_DASHBOARD_CHECKLIST.md`. Status `ArcFace` pada pipeline kamera tetap **`NOT IMPLEMENTED`**; pengenalan identitas & presensi tetap **`NOT TESTED`**.

## Eksekusi Tahap 5B.1 — Validasi Resource Hybrid Terisolasi (`D050`: **Kedua Pola Hybrid `3/3 PASS` dengan Catatan Teknis Kritis Urutan DLL**, Tanpa Mengulangi Dual-GPU)
- **Perlindungan & integritas**: bukti `D049` (termasuk crash dual-GPU `0xC0000005`) dipertahankan utuh dan konfigurasi dual-GPU **tidak diulang**. Pemeriksaan RAM bebas terpenuhi sebelum tiap putaran (`955,5–1.064,8 MiB` ≥ ambang `500 MiB`). Model (`8d0bfb0c...c414`, `9cc6e4a7...9eb4f`), `.venv` utama (`029b056b...df3`), `cv_lab/`, dan kamera (`stopped`, `onnxruntime_cpu` `2t`) tidak berubah.
- **Temuan diagnostik urutan DLL Windows (`dual_runtime_hybrid`: `OpenVINO GPU` + `ORT CPU` dalam 1 proses)**:
  - Saat `openvino` di-import **sebelum** `onnxruntime`, seluruh inferensi dan `release` selesai hingga `[CRUMB] done`, tetapi proses mengalami *teardown crash* **`0xC0000005`** pada 3/3 putaran saat interpreter Python keluar (konflik *static destructor* C++ DLL). Juga sempat teramati 1× crash putaran-2 sebelumnya (`rc=3221225477`).
  - Saat `onnxruntime` di-import **sebelum** `openvino` (dan `single_runtime_hetero_hybrid` tanpa `onnxruntime`), kedua pola berjalan **3/3 putaran `PASS`** (90 siklus per pola) dengan pelepasan resource bersih dan sisa RAM sistem ≥ `816,9 MiB`.
- **Perbandingan Hasil Terukur (3 putaran × [10 warmup + 30 siklus] = 90 siklus/pola, tensor sintetis nonbiometrik di `work/openvino-bench-venv`)**:
  - **Pola A — `dual_runtime_hybrid` (`YOLOv8` OpenVINO GPU FP32 + `w600k_mbf` ORT CPU 2t FP32, ORT di-import dulu)**:
    - Status: **3/3 PASS** (`0` crash); `YOLOv8` GPU mean **`30,57 ms` / P95 `32,72 ms`**; `w600k_mbf` ORT CPU mean **`33,53 ms` / P95 `49,57 ms`**; siklus gabungan mean **`64,11 ms` / P95 `82,15 ms`** (`~15,60 FPS`).
    - Sumber daya: CPU mean **`166,48%`**; RSS `31,84 → 223,10 (YOLO) → 244,41 (both) → 262,23 (peak) → 204,26 MiB (after_close)`; sisa RAM min **`822,5 MiB`**.
    - Catatan risiko: sensitif terhadap urutan muat/teardown DLL `onnxruntime` + `openvino` di Windows.
  - **Pola B — `single_runtime_hetero_hybrid` (`YOLOv8` OpenVINO GPU FP32 + `w600k_mbf` OpenVINO CPU 2t FP32, 1 runtime `ov.Core`)**:
    - Status: **3/3 PASS** (`0` crash, bebas konflik dual-DLL); `YOLOv8` GPU mean **`29,97 ms` / P95 `31,66 ms`**; `w600k_mbf` OV CPU 2t mean **`35,83 ms` / P95 `40,68 ms`**; siklus gabungan mean **`65,81 ms` / P95 `71,13 ms`** (`~15,20 FPS`). *(Catatan: compile CPU putaran-2 sempat `5.815,5 ms` sebelum cached `301,8 ms` di putaran-3).*
    - Sumber daya: CPU mean **`128,46%`** (lebih hemat −22,8% CPU vs Pola A); RSS `31,86 → 207,54 (YOLO) → 265,64 (both) → 279,49 (peak) → 180,66 MiB (after_close)`; sisa RAM min **`816,9 MiB`**.
- **Artefak tersimpan**: `scripts/benchmark_stage5b1_hybrid.py`, `PROJECT_BRAIN/benchmarks/stage5b1/{stage5b1_hybrid_raw.csv (SHA-256 87ebda62...f06b), stage5b1_hybrid_summary.json (SHA-256 b1166953...a2e6f3), eval.log}`. **Pengenalan identitas, 5-point alignment, registrasi biometrik, dan presensi tetap `NOT IMPLEMENTED / NOT TESTED`.**

## Eksekusi Tahap 5B — Validasi Teknis ArcFace Terisolasi (`w600k_mbf.onnx`) — **`PARTIAL` (5/6 Gerbang `PASS`; `A5` `FAIL` pada Co-Residency GPU Ganda, `D049`)**
- **Provenance & Integritas (`A1 PASS`)**:
  - Sumber resmi: `https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip` (disimpan di luar Git pada `work/eval_models/arcface/`).
  - `buffalo_sc.zip`: `14.969.382` byte (`SHA-256: 57d31b56...7c72`), isi arsip: `det_500m.onnx` (2,52 MB) & `w600k_mbf.onnx` (13,62 MB).
  - **`w600k_mbf.onnx`** (diekstrak tunggal): `13.616.099` byte (`12,99 MiB`), **`SHA-256: 9cc6e4a7...9eb4f`**, lisensi bobot **Non-Commercial Research Only** (kode InsightFace MIT).
  - Kontrak tensor (`A2 PASS`): input `input.1` `float32 ['None', 3, 112, 112]` (di-reshape static `[1,3,112,112]` untuk OpenVINO GPU) → output `516` `float32 [1, 512]`; 100% finite, L2 norm `9,9159`.
- **Hasil Benchmark Subproses Terisolasi (3 putaran × [10 warmup + 50 iter] = 150 sampel/konfigurasi, `seed = 20261209`, tensor sintetis nonbiometrik di `work/openvino-bench-venv`)**:
  - **`ort_cpu_2t_fp32`** (`CPU`, `FP32`, `intra=2, inter=1`): compile cold `208,7 ms` / warm `276,2 ms`; warmup `206,6 ms`; latensi mean **`21,47 ms`**, median `18,57 ms`, P95 **`31,91 ms`** (`46,58 FPS`); CPU `209,31%`; RSS `31,95 → 73,74 (load) → 80,97 (peak) → 67,28 MiB (after_close)`.
  - **`ov_gpu_fp32`** (`['GPU.0']`, `f32` = `FP32`, `A3 PASS`): compile `1.120,2 ms` / warm `1.018,5 ms`; warmup `82,5 ms`; latensi mean **`7,11 ms`** (**3,02× lebih cepat**, **−66,86% latensi**), median `7,11 ms`, P95 **`8,43 ms`** (`140,56 FPS`); CPU **`16,76%`** (**−92,0%**); RSS `31,93 → 153,77 (load) → 161,30 (peak) → 127,02 MiB (after_close)`.
  - **Konsistensi numerik CPU FP32 vs GPU FP32 (`A4 PASS`)**: **`cosine_similarity = 1,00000000`**, **`max_abs_diff = 3,93e-6`**, **`MAE = 8,9e-7`**.
- **Uji Co-Residency RAM (`YOLOv8n-face` + `w600k_mbf.onnx` — `A5 FAIL` pada GPU Ganda)**:
  - **Co-residency CPU (`ORT CPU 2t`)**: **`PASS`** — `rss_peak = 122,43 MiB` → `after_close = 69,60 MiB` (sisa RAM `769,3 MiB`).
  - **Co-residency GPU (`OpenVINO GPU FP32` 2 model sekaligus)**: **`FAIL_SUBPROCESS_CRASH`** — terulang konsisten (2×) dengan exit code Windows **`3221225477` (`0xC0000005` Access Violation)** saat sisa RAM sistem `809,5–916,6 MiB`. Menunjukkan memuat dua model FP32 bersamaan pada `OpenVINO GPU` (`Intel UHD Graphics`) dalam satu proses tidak aman pada perangkat ini; pola arsitektur aman yang terindikasi adalah `YOLOv8` GPU + `w600k_mbf` CPU (atau keduanya CPU).
- **Artefak & Integritas (`A6 PASS`)**: `scripts/benchmark_arcface_isolated.py`, `PROJECT_BRAIN/benchmarks/stage5b/{stage5b_arcface_raw.csv (SHA-256 74dc7293...dd75), stage5b_arcface_summary.json (SHA-256 2a8ae579...108d2), eval.log}`. `.venv` utama (`029b056b...df3`), model YOLOv8 (`8d0bfb0c...c414`), dan server (`stopped`, `onnxruntime_cpu` 2t, `arcface = NOT IMPLEMENTED`) utuh. **Tidak ada registrasi biometrik, pencocokan identitas, maupun klaim presensi.**

## Audit Kesiapan & Rancangan Tahap 5B — Validasi Teknis ArcFace Terisolasi (`D048`; Eksekusi **`NOT TESTED`** — Menunggu ACC)
- **Revisi roadmap (`D048`)**: Validasi Teknis ArcFace Terisolasi diprioritaskan menjadi **Tahap 5B** (menggeser uji oklusi bertanda waktu/multi-objek ke 5C dan kalibrasi kualitas/jarak ke 5D).
- **Audit kandidat & kesiapan perangkat (read-only)**:
  - Perangkat: `Intel Core i3-N305` + `Intel UHD Graphics`, RAM bebas `1,00 GB` / `7,68 GiB` (`87,9%`), disk bebas `35,03 GB`; `work/openvino-bench-venv` siap (`OpenVINO 2026.5.0`, `['CPU', 'GPU']`, tanpa instalasi dependency baru).
  - Kandidat rekomendasi utama: **`w600k_mbf.onnx` (MobileFaceNet, ~13,6 MB)** dari rilis resmi `deepinsight/insightface` `v0.7` (`buffalo_sc.zip`), kontrak `[1,3,112,112]` FP32 → `[1,512]` FP32, lisensi bobot **Non-Commercial Research Only** (kode InsightFace MIT). Kandidat berat `w600k_r50.onnx` (~166 MB) & `arcfaceresnet100-8.onnx` (~249 MB) tidak direkomendasikan karena risiko tekanan RAM pada perangkat 7,68 GiB.
- **Rancangan uji terisolasi**: disusun lengkap pada `PROJECT_BRAIN/STAGE5B_ARCFACE_ISOLATED_DESIGN.md` (subproses terpisah `ORT CPU 2t FP32` vs `OpenVINO GPU FP32`, tensor sintetis nonbiometrik, startup/warmup/latensi mean & P95/CPU/RAM/pelepasan resource/konsistensi numerik/co-residency RAM bersama `YOLOv8`, kriteria `A1`–`A6`). **Tidak ada registrasi biometrik, pencocokan identitas, maupun presensi.** Kamera tetap **`stopped`**, ArcFace tetap **`NOT IMPLEMENTED`** menunggu ACC eksekusi Tahap 5B.

## Finalisasi Tahap 5A (`FINAL / PARTIAL` — ACC Pengguna `D047`) & Audit Roadmap Lanjutan
- **Keputusan ACC Final Tahap 5A (`D047`)**: ditetapkan **`FINAL / PARTIAL`** berdasarkan bukti aktual `D046` (`cpu_5a` & `gpu_5a`, wajah sukarela 1 peneliti, `0` foto/video/embedding/identitas disimpan; seluruh bukti, checksum, model `8d0bfb0c...c414`, dan `.venv` utama `029b056b...df3` dipertahankan utuh):
  - **Keunggulan terukur OpenVINO GPU FP32 (`gpu_5a` vs `cpu_5a`)**: **4,42× throughput AI** (`14,2967` vs `3,2356 AI FPS`), **penurunan latensi deteksi 81,66%** (`54,25` vs `295,89 ms`), **penghematan CPU 34,18%** (`195,01%` vs `296,28%`), `0` gap preview, `0` fallback, `0` error, tracking aktif P95 `5,06 ms` (CPU `4,15 ms`), `0` duplikasi, dan reset mode `V6` PASS penuh pada kedua backend.
  - **Keterbatasan objektif dicatat permanen**: throughput CPU berkelanjutan rendah (`3,24 AI FPS`), 1 gap preview `379,04 ms` pada `cpu_5a`, kehilangan track sementara setelah kemunculan kembali objek (`"3" → "6"` pada CPU, `"2" → "3"` pada GPU), keterbatasan verifikasi oklusi singkat (`V4` belum memiliki penanda waktu event terpisah pada rekaman 4 Hz), serta cakupan 1 orang sukarela (multi-orang ruangan pesantren `NOT TESTED`; **tidak ada klaim akurasi pengenalan identitas atau presensi**; ArcFace tetap `NOT IMPLEMENTED`).
- **Audit kesenjangan & roadmap berikutnya**: disusun terpisah pada `PROJECT_BRAIN/STAGE5_AUDIT_AND_ROADMAP.md` (memisahkan `YOLOv8`, `Deep SORT`, dan kajian teknis `ArcFace`, tanpa mengulang pengujian Tahap 1–5A yang sudah terbukti). Kamera tetap **`stopped`**, backend default **`onnxruntime_cpu` (`2t FP32`)**; menunggu ACC sebelum perubahan kode.

## Tahap 5A Sesi 2 — Pengujian Sukarela Wajah Peneliti pada `OpenVINO GPU FP32` (`gpu_5a`) & Perbandingan Lengkap `cpu_5a` vs `gpu_5a` (**V1–V6 Lengkap `PASS` pada Kedua Backend; ArcFace tetap `NOT IMPLEMENTED`**)
- **Artefak `gpu_5a` tersimpan** (tanpa foto/video/embedding/identitas):
  - CSV v2: `PROJECT_BRAIN/benchmarks/stage5a/stage4c_gpu_5a_20261209_190451.csv` (`2.186` baris, `137,17 s`, `SHA-256: 1377c5d5...3cb1`, `wrap_warnings = 0`)
  - Timeline anonim 4 Hz: `PROJECT_BRAIN/benchmarks/stage5a/stage4c_gpu_5a_20261209_190451_obs.jsonl` (`502` baris, `SHA-256: fc017c1c...be0e`)
  - Ringkasan: `PROJECT_BRAIN/benchmarks/stage5a/stage5a_gpu_summary.json`
- **Perbandingan Lengkap `cpu_5a` vs `gpu_5a` (Wajah Peneliti Sukarela `V1`–`V6`, `face_count = 1`, Tanpa Identitas)**:
  - **Preview backend FPS / Gap >300 ms**: CPU **`15,9410 FPS`** (`1` gap `379,04 ms`) vs GPU **`15,9286 FPS`** (**`0` gap**).
  - **AI Throughput (counter)**: CPU **`3,2356 AI FPS`** (`Δ=454`) vs GPU **`14,2967 AI FPS`** (**4,42×**, `Δ=1.860`).
  - **Detection aktif mean / P95**: CPU `295,89 / 332,01 ms` (`n=409`) vs GPU **`54,25 / 68,57 ms`** (`n=1.651`, **−81,66%**).
  - **Tracking aktif live mean / P95**: CPU **`1,9886 / 4,1510 ms`** vs GPU **`2,5004 / 5,0615 ms`** (keduanya `≤ 10 ms` **PASS**).
  - **CPU proses mean / RAM mean**: CPU `296,28% / 231,27 MiB` vs GPU **`195,01%` (−34,18%) / `261,45 MiB`** (+30,18 MiB).
  - **Kontinuitas `V1`–`V4` (Diam, gerak alami, pose ringan, oklusi singkat)**: CPU track `"1"` utuh **87,55 dtk** (`0` ID switch); GPU track `"1"` utuh **86,50 dtk** (`0` ID switch).
  - **Expiry `V5` & Duplikasi**: keduanya **`0` duplikasi** (`max_track_count = 1`) dan expiry bersih menghasilkan ID baru (CPU: `"3"`, `"6"`; GPU: `"2"`, `"3"`).
  - **Reset Mode `V6` (`lab_active -> monitoring -> lab_active -> stopped`)**: keduanya **PASS penuh** (`monitoring` 0% AI/tracking: CPU `208` baris, GPU `109` baris; `session` berubah total CPU `0eb3cb58 → 4e1f6fe0`, GPU `e6243c7e → 8fde1ab6`; `0` fallback; `0` error; kamera berhenti bersih).
- **Status runtime & batas klaim**: server `127.0.0.1:8765` dikembalikan ke default **`onnxruntime_cpu` (`2t`)**, **`state = "stopped"`**, **`arcface = NOT IMPLEMENTED — outside delivered scope`**. Hasil ini memvalidasi deteksi + tracking anonim sukarela 1 orang pada webcam nyata; **tidak mengklaim** akurasi multi-orang di ruangan pesantren, pengenalan identitas ArcFace, maupun validitas presensi.

## Tahap 5A Sesi 1 — Pengujian Sukarela Wajah Peneliti pada `ONNX Runtime CPU 2t FP32` (`cpu_5a` — **V1–V6 Lengkap; Menunggu Sesi GPU `gpu_5a`**)
- **Artefak tersimpan** (tanpa foto/video/embedding/identitas):
  - CSV v2: `PROJECT_BRAIN/benchmarks/stage5a/stage4c_cpu_5a_20261209_185621.csv` (`2.450` baris, `153,63 s`, `SHA-256: 6ee104f3...e391c`, `wrap_warnings = 0`)
  - Timeline anonim 4 Hz: `PROJECT_BRAIN/benchmarks/stage5a/stage4c_cpu_5a_20261209_185621_obs.jsonl` (`570` baris, `SHA-256: 9d7fcc89...c766`)
  - Ringkasan: `PROJECT_BRAIN/benchmarks/stage5a/stage5a_cpu_summary.json`
- **Performa live (`2.019` baris `face_count = 1` = `409` inferensi aktif + `208` baris `monitoring`)**:
  - Preview backend: **`15,9410 FPS`** (`1` gap `379,039 ms`) | AI throughput: **`3,2356 AI FPS`** (`Δ=454`) | `detection_ms` aktif mean `295,89 ms` / P95 `332,01 ms`.
  - **Tracking aktif live (`n = 409`)**: mean **`1,9886 ms`**, **P95 = `4,1510 ms`** (`≤ 10 ms` **PASS**; max `27,35 ms`).
  - CPU mean `296,28%`, RAM mean `231,27 MiB`, `fallback_active = False` 100%, `0` error, `final_state = stopped`.
- **Evaluasi perilaku track `V1`–`V6`**:
  - **V1–V4 (Diam, gerak alami, pose ringan, oklusi singkat)**: track **`"1"`** bertahan **87,55 detik penuh** (`t = 0,83 s → 88,38 s`) dengan **`0` ID switch** dan **`0` duplikasi** (`max_track_count = 1`).
  - **V5 (Expiry)**: jeda keluar frame `6,55 dtk` (`t = 88,38 s → 94,92 s`) menurunkan `Track aktif = 0` bersih dan menghasilkan ID baru **`"3"`** (serta `"6"` pasca jeda berikutnya).
  - **V6 (Reset mode & isolasi sesi — `PASS` penuh)**: pindah ke `monitoring` (`208` baris, ~12,9 dtk) mencatat **`0` deteksi & `0` tracking** (`monitoring_zero_ai_and_tracking = True`); kembali ke `lab_active` menghasilkan **`session` baru (`0eb3cb58` → `4e1f6fe0`)** dengan `0` track lama terbawa (`track_ids = []` pada frame pertama, lalu `"1"` baru setelah `n_init=3`), dan kamera berhenti bersih di `stopped`.

## Persiapan Tahap 5A — Validasi Computer Vision Lanjutan & Audit Teknis ArcFace (**Audit Kesiapan `PASS`**; Pengujian Sukarela Wajah Peneliti **`NOT TESTED`**; ArcFace **`NOT IMPLEMENTED`**)
- **Integritas baseline `D044`**: seluruh kode, model (`8d0bfb0c...c414`), `.venv` utama (`029b056b...df3`), dan bukti Tahap 1–4 dipertahankan utuh tanpa perubahan.
- **Audit kesiapan komponen**:
  - `YOLOv8n-face` (`ONNX Runtime CPU 2t FP32` default & `OpenVINO GPU FP32` opsional): **READY** (terverifikasi startup smoke test, `DET-001` 7/7 PASS, Tahap 4C aktif live).
  - `Deep SORT` (`deep-sort-realtime 1.3.2`, mode `spatial_temporal`, tanpa deskriptor wajah/identitas): **READY** (6/6 tracker sintetis, 9/9 pipeline aktif, Tahap 4C aktif live P95 `4,91–5,50 ms`, GPU stabil `89,30 dtk` dengan `0` ID switch).
  - `ArcFace`: **`NOT IMPLEMENTED — outside delivered scope`** (audit teknis arsitektur, lisensi, dan kompatibilitas disusun terpisah pada `PROJECT_BRAIN/ARCFACE_TECHNICAL_AUDIT.md`; temuan utama: detektor `yolov8n-face-lindevs.onnx` hanya menghasilkan bounding box `[1,5,8400]` tanpa 5-point landmarks untuk alignment `112×112`, bobot pre-trained InsightFace berlisensi *Non-Commercial Research Only*, dan belum pernah diuji pada perangkat ini).
- **Protokol & checklist manual Tahap 5A**: tersimpan pada `PROJECT_BRAIN/STAGE5A_VOLUNTARY_TRACKING_PROTOCOL.md` (6 skenario sukarela `V1`–`V6` pada wajah peneliti sendiri tanpa pencocokan identitas dan tanpa menyimpan foto/video/embedding/identitas, dibandingkan pada CPU 2t vs OpenVINO GPU FP32). Kamera tetap **`stopped`** menunggu ACC pengujian manual.

## Finalisasi Tahap 4C (`FINAL / PARTIAL`) & Pelaksanaan Tahap 4D — Audit Final dan Serah-Terima (`FINAL / PASS`, `D044`)
- **Finalisasi Tahap 4C**: diterima objektif dengan status **`FINAL / PARTIAL`** — mempertahankan `C1, C3, C4, C5 PASS` (`tracking_ms` aktif live P95 `4,91 ms` CPU & `5,50 ms` GPU; GPU track `"1"` utuh `89,30 s` dengan `0` ID switch), keterbatasan `C2` pada CPU (*ID switching* pada `3,21 AI FPS`), serta `C6 PARTIAL` (tanpa mode-switch di dalam sesi 4C).
- **Audit Final Tahap 4D**:
  - Struktur kode, lisensi (`THIRD_PARTY_NOTICES.md`, `licenses/Ultralytics-AGPL-3.0.txt`, `licenses/Lindevs-MIT.txt`), model (`SHA-256 8d0bfb0c...c414`), `.venv` utama (`SHA-256 029b056b...df3`, `pip check` bersih), `work/openvino-bench-venv` (`pip check` bersih), dan `node --check` (`index.html`): **PASS**.
  - **Final automated regression tests**:
    - `.venv` utama (`PROJECT_BRAIN/stage4d-final-tests.xml`): **40 passed, 0 failed** (33,57 s).
    - `work/openvino-bench-venv` (`PROJECT_BRAIN/stage4d-final-ov-venv-tests.xml`): **40 passed, 0 failed** (38,80 s).
  - **Dokumen serah-terima selesai**: `PROJECT_BRAIN/FINAL_REPORT_STAGE1_TO_4.md`, `PROJECT_BRAIN/OPERATIONS_AND_HANDOVER_GUIDE.md`, `PROJECT_BRAIN/FINAL_PROJECT_CHECKPOINT.md`, serta paket ZIP source-only teraudit di `outputs/Pesantren_AI_Computer_Vision_source_only_v0.2.0_final.zip` (tanpa `.venv`, tanpa `.onnx`, tanpa dataset/foto/video/identitas).
  - **Runtime akhir**: server `127.0.0.1:8765` **`state = "stopped"`**, **`actual_backend = "onnxruntime_cpu"`**, `threads = 2`, `fallback_active = False`.

## Tahap 4C Sesi 2 — Validasi Tracking Anonim Aktif pada Webcam (`OpenVINO GPU FP32`, `gpu_4c`) & Perbandingan CPU vs GPU (**`C1, C4, C5 PASS`**, **`C2, C3 PASS pada GPU / ID switch saat gerak pada CPU`**, **`C6 PARTIAL` tanpa mode-switch di dalam sesi 4C**)
- **Artefak `gpu_4c` tersimpan** (tanpa foto/video/deskriptor/identitas):
  - CSV v2: `PROJECT_BRAIN/benchmarks/stage4c/stage4c_gpu_4c_20261209_053004.csv` (`2.224` baris, `139,32 s`, `SHA-256: 107f723e...7adb`, `wrap_warnings = 0`)
  - Timeline observasi anonim 4 Hz: `PROJECT_BRAIN/benchmarks/stage4c/stage4c_gpu_4c_20261209_053004_obs.jsonl` (`507` baris, `SHA-256: 602d3102...3a86`)
  - Ringkasan analisis: `PROJECT_BRAIN/benchmarks/stage4c/stage4c_gpu_4c_summary.json`
- **Perbandingan Langsung `cpu_4c` vs `gpu_4c` pada Objek Uji Sintetis Nonbiometrik Aktif (`face_count = 1`)**:
  - **Preview backend FPS / Gap >300 ms**: CPU **`15,9460 FPS` (`0` gap)** vs GPU **`15,9562 FPS` (`0` gap)**.
  - **AI Throughput (counter)**: CPU **`3,2147 AI FPS`** (`Δ=605`) vs GPU **`13,6737 AI FPS`** (**4,25×**, `Δ=1.905`).
  - **Detection mean / P95 (unik)**: CPU `296,21 / 334,67 ms` vs GPU **`55,24 / 69,51 ms`** (**−81,35%**).
  - **Tracking aktif live mean / P95 (`face_count = 1`)**: CPU **`2,4049 / 4,9076 ms`** (`n=485`) vs GPU **`2,7222 / 5,4968 ms`** (`n=1.621`) — **keduanya `≤ 10 ms` (`C4 PASS`)**.
  - **CPU mean / RAM mean**: CPU `291,97% / 261,75 MiB` vs GPU **`201,20%` (−31,09%) / `261,37 MiB`** | Fallback: **`0`** keduanya | Error: **`0`** keduanya.
- **Kontras Kestabilan Tracking Anonim (`T1`–`T6`)**:
  - **GPU (`13,67 AI FPS`)**: track **`"1"`** bertahan **100% utuh selama 89,30 detik penuh** (`t = 0,0 s → 89,30 s`, mencakup diam `T1`, seluruh pergerakan `T2`, dan oklusi singkat `T3`) dengan **`0` ID switch** dan **`0` duplikasi** (`max_track_count = 1`). Dua jeda panjang (`5,23 s` & `11,31 s` `> max_age=15`) memicu expiry bersih (`Track aktif = 0`) diikuti tepat 2 ID baru (`"2"` & `"3"`).
  - **CPU (`3,21 AI FPS`)**: diam 20,5 dtk & 70 dtk stabil, `0` duplikasi, expiry ~7,3 dtk bersih (`"7"`), namun pergerakan `T2` memicu *ID switching* (`"1"` ↔ `"2","4","5","6"`) karena interval antar-deteksi ~311 ms menurunkan overlap IoU.
  - **T6 (Reset mode)**: sesi kamera unik (`ac6e2339` → `a212b3f0`), penghentian kamera bersih (`stopped`), dan pengembalian ke default `onnxruntime_cpu` (`2t`) terverifikasi; perpindahan mode `lab_active -> monitoring -> lab_active` tidak dilakukan di dalam sesi `cpu_4c`/`gpu_4c` (`monitoring_rows = 0`), namun sebelumnya telah terverifikasi pada Tahap 3B (5 screenshot) & Tahap 4B (`R2` 10 siklus).
- **Status runtime**: server `127.0.0.1:8765` dikembalikan ke default **`onnxruntime_cpu` (`2t`)**, **`state = "stopped"`**, `.venv` utama utuh. Menunggu ACC pengguna sebelum finalisasi Tahap 4C / lanjut ke Tahap 4D.

## Tahap 4C Sesi 1 — Validasi Tracking Anonim Aktif pada Webcam (`ONNX Runtime CPU 2t FP32`, `cpu_4c` — **Selesai; Menunggu Sesi GPU `gpu_4c`**)
- **Artefak tersimpan** (tanpa foto/video/deskriptor/identitas):
  - CSV v2: `PROJECT_BRAIN/benchmarks/stage4c/stage4c_cpu_4c_20261209_052047.csv` (`3.002` baris, `188,20 s`, `SHA-256: 29b11275...fc05`, `wrap_warnings = 0`)
  - Timeline observasi anonim 4 Hz: `PROJECT_BRAIN/benchmarks/stage4c/stage4c_cpu_4c_20261209_052047_obs.jsonl` (`697` baris, `SHA-256: 2f584213...d876`)
  - Ringkasan analisis: `PROJECT_BRAIN/benchmarks/stage4c/stage4c_cpu_4c_summary.json`
- **Performa live dengan objek aktif nyata (`face_count = 1` pada 2.417/3.002 baris = 485 inferensi aktif)**:
  - Preview backend: **`15,9460 FPS`**, **`0` gap >300 ms** | AI throughput: **`3,2147 AI FPS`** (`Δ=605`) | `detection_ms` mean `296,21 ms` / P95 `334,67 ms`.
  - **Overhead tracking aktif live (`485` sampel `face_count = 1`)**: mean **`2,4049 ms`**, **P95 = `4,9076 ms`** (**`≤ 10 ms` — `C4 PASS`**; max `35,76 ms`).
  - CPU mean `291,97%`, RAM mean `261,75 MiB`, `fallback_active = False` 100%, `0` error, `final_state = stopped`.
- **Analisis perilaku track (`T1`–`T6`)**:
  - **T1 (Diam)**: track `"1"` terkonfirmasi (`t = 1,39 s`) dan stabil penuh **20,5 detik** tanpa putus/switch.
  - **T2 (Gerak pada CPU ~3,21 AI FPS)**: terjadi *ID switching* berulang antar track sementara (`"1"` ↔ `"2"`/`"4"`/`"5"`/`"6"`) saat objek digerakkan karena interval antar-inferensi CPU panjang (~311 ms) menurunkan overlap IoU — keterbatasan objektif tracking spasial-temporal pada FPS rendah.
  - **T4 (Expiry)**: jeda `face_count = 0` selama ~7,3 detik (`t = 71,22 s → 78,53 s`) menurunkan `Track aktif = 0` bersih dan menghasilkan ID baru `"7"` saat muncul lagi; track `"11"` kemudian stabil penuh ~70 detik (`t = 118,08 s → 188,80 s`).
  - **T5 (Duplikasi)**: **`0` duplikasi** sepanjang 697 observasi (`max_track_count = 1`).
  - **T6 (Reset mode)**: pada sesi `cpu_4c` ini belum dilakukan perpindahan ke `monitoring` (`monitoring_rows = 0`, 1 sesi `ac6e2339`); kamera berhenti bersih di `stopped`.

## Finalisasi Tahap 4B (`FINAL / PASS` Cakupan Otomatis & Simulasi) & Persiapan Tahap 4C (Validasi Tracking Anonim Terkendali — `NOT TESTED`, Menunggu ACC)
- **ACC Final Tahap 4B (`D042`)**: ditetapkan **`FINAL / PASS`** dalam cakupan otomatis dan simulasi (**6/6 kriteria `R1`–`R6` PASS**, **40/40 automated regression tests PASS** pada `.venv` utama & `work/openvino-bench-venv`). Catatan keterbatasan pengujian fisik (start/stop fisik webcam berulang belum diuji) tetap dipertahankan.
- **Persiapan Tahap 4C (Tanpa Ubah Kode, Model, Konfigurasi, Parameter Tracker, atau Dependency)**:
  - Protokol, kriteria kelulusan (`C1`–`C6`), dan checklist manual sederhana tersimpan pada `PROJECT_BRAIN/STAGE4C_CONTROLLED_TRACKING_PROTOCOL.md`.
  - Mencakup 6 skenario terkendali dengan objek uji nonbiometrik generik (tanpa foto pribadi, tanpa menyimpan foto/video/deskriptor/identitas): `T1` kontinuitas diam, `T2` pergerakan perlahan, `T3` oklusi singkat (`< max_age=15`), `T4` expiry (`> max_age=15`), `T5` cek duplikasi, dan `T6` reset sesi, dibandingkan pada **`ONNX Runtime CPU 2t FP32`** vs **`OpenVINO GPU FP32`**.
  - Status Tahap 4C: **`NOT TESTED`** (menunggu ACC pengguna sebelum pengujian fisik; Tahap 4D belum dimulai).

## Finalisasi Tahap 4A (`PARTIAL` — 6/8 Kriteria `PASS` Penuh, ACC Pengguna) & Pelaksanaan Tahap 4B — Uji Ketahanan dan Pemulihan Gangguan (**6/6 `R1`–`R6` `PASS`**, **40/40 Automated Tests `PASS`**)
- **Finalisasi Tahap 4A (ACC Pengguna `D041`)**: diterima resmi dengan status **`PARTIAL`** (**6/8 kriteria `PASS` penuh**: `S1, S2, S3, S5, S7, S8`), seluruh **44.164 sampel** telemetry lossless dipertahankan, dengan catatan objektif kegagalan target throughput CPU (`3,4524 < 4,5 AI FPS` pada `S4`) dan deviasi ketat `|ΔRAM| > 50 MiB` ke arah penurunan pada Monitoring (`−94,78 MiB`) & GPU (`−62,54 MiB`) pada `S6` (0 indikasi memory leak; target kelulusan tidak diubah).
- **Pelaksanaan Tahap 4B (`scripts/eval_stage4b_resilience.py`, `tests/test_resilience_stage4b.py`) — 6/6 Gerbang `PASS` (Otomatis & Simulasi; Kamera Fisik Tidak Dibuka)**:
  - **R1 (Start/Stop 10 siklus)**: **`PASS`** — 10/10 siklus berakhir `stopped` bersih, `10` session unik, `0` thread yatim, `100%` capture released.
  - **R2 (Pergantian mode 10 siklus `monitoring ↔ lab_active`)**: **`PASS`** — `10` session `lab_active` unik, `0` pelanggaran Monitoring (`0` AI/tracking/deteksi), `0` kebocoran state/session lama.
  - **R3 (Pergantian backend 3 siklus bolak-balik = 6 switch `CPU ↔ OpenVINO GPU FP32`)**: **`PASS`** — dijalankan nyata pada `work/openvino-bench-venv`: 3/3 switch GPU aktif pada `['GPU.0'] / FP32 / fallback = False`, 3/3 switch CPU aktif pada `CPU / FP32 / fallback = False`, `POST /api/backend` saat kamera `running` ditolak `HTTP 409`, RSS konvergen stabil (GPU `354,9 → 366,0 → 366,1 MiB`, CPU `332,8 → 338,6 → 340,3 MiB`, akhir `304,3 MiB`).
  - **R4 (Simulasi gangguan kamera & pemulihan)**: **`PASS`** — `isOpened=False` (`reconnecting` + release + auto-recover `running`), putus `read()` tengah sesi (`reconnecting` + release + clear obs + auto-recover sesi baru), dan driver terblokir (`stop_pending` + `HTTP 409` pada stop & start kedua → unblock → pulih bersih).
  - **R5 (Simulasi kegagalan detektor GPU & tracker)**: **`PASS`** — runtime error pada GPU melepas kamera & memicu fallback eksplisit ke `onnxruntime_cpu` (`fallback_active = True`); runtime error pada tracker melepas kamera & mereset state tanpa deadlock.
  - **R6 (Shutdown bersih `lifespan` & regresi penuh)**: **`PASS`** — exit `lifespan` memanggil `engine.close()` melepas kamera, detektor, tracker, dan worker threads (`state = stopped`).
- **Automated regression tests (34 tes lama + 6 tes baru Tahap 4B)**:
  - **`.venv` utama (`PROJECT_BRAIN/stage4b-tests.xml`)**: **40 passed, 0 failed, 1 warning in 33,78 s**.
  - **`work/openvino-bench-venv` (`PROJECT_BRAIN/stage4b-ov-venv-tests.xml`)**: **40 passed, 0 failed, 1 warning in 43,72 s**.
- **Artefak & integritas**: `PROJECT_BRAIN/benchmarks/stage4b/{stage4b_resilience_summary.json (SHA-256 e38c6155...d660), eval.log}`; model (`8d0bfb0c...c414`) & `.venv` utama (`029b056b...df3`) utuh; server `127.0.0.1:8765` tetap `state = "stopped"`, `actual_backend = "onnxruntime_cpu"`, `threads = 2`. Tahap 4C belum dimulai menunggu ACC pengguna.

## Audit Final Tahap 4A — Soak Test 3×15 Menit (`PARTIAL` Secara Ketat terhadap S1–S8; Anti-Crash & Anti-Leak Terverifikasi) & Rancangan Tahap 4B
- **Integritas & keamanan terverifikasi**:
  - Server lokal `127.0.0.1:8765` (PID `15504`): **`state = "stopped"`**, **`actual_backend = "onnxruntime_cpu"`**, `threads = 2`, `fallback_active = False`, `tracker = spatial_temporal`.
  - Model `yolov8n-face-lindevs.onnx` utuh (`8d0bfb0c...c414`); `.venv` utama utuh (`029b056b...df3`, `pip check` bersih); seluruh 3 CSV mentah soak test utuh (`MON da2aab3e...1c173`, `CPU 20128bf3...d12d`, `GPU 19718f32...11e1`, total **44.164 baris** lossless, `0` buffer wrap).
- **Evaluasi objektif kriteria `S1`–`S8` (tanpa mengubah ambang kelulusan)**:
  - **S1 (Kelengkapan lossless)**: **`PASS`** (3/3 skenario `wrap_warnings = 0`, jendela `899,95–899,98 s ≥ 895 s`, `26` kolom, `0` non-finite, `max_sum_err = 0,0`).
  - **S2 (Regresi Monitoring 15m)**: **`PASS`** (`detection_ms = 0`, `tracking_ms = 0`, `Δai = 0`, preview `15,8625 FPS`).
  - **S3 (Kestabilan Preview 15m)**: **`PASS`** (`15,86–15,92 FPS`; `0` gap pada Monitoring & GPU, `1` gap = `0,0070%` ≤ `0,05%` pada CPU).
  - **S4 (Throughput AI)**: **`FAIL` pada CPU / `PASS` pada GPU** — `gpu_15m` **`15,8807 AI FPS`** (`≥ 13,0` **PASS**, 4,60× vs CPU, datar menit 1→15); `cpu_15m` **`3,4524 AI FPS`** (**`FAIL`** terhadap target `≥ 4,5 AI FPS`, meski datar stabil menit 1 `3,47` → menit 15 `3,46 FPS` tanpa degradasi progresif).
  - **S5 (Kestabilan Latensi)**: **`PASS`** (CPU ~288,5 ms & GPU ~50,5 ms datar tanpa drift 15 menit; tracking aktif sintetis P95 `4,3781 ms ≤ 10 ms`).
  - **S6 (Kestabilan Memori `|ΔRAM| ≤ 50 MiB` & `slope ≤ +2,0 MiB/mnt`)**: **`PARTIAL` secara ketat (`PASS` anti-leak; deviasi `|ΔRAM|` ke arah penurunan pada Monitoring & GPU)** — `cpu_15m` **PASS penuh** (`ΔRAM = −11,45 MiB`, slope `−1,39 MiB/mnt`); `monitoring_15m` **`FAIL` ketat `|ΔRAM|`** (`−94,78 MiB`, slope `−5,59 MiB/mnt`); `gpu_15m` **`FAIL` ketat `|ΔRAM|`** (`−62,54 MiB`, slope `−0,61 MiB/mnt`). Ketiganya menunjukkan **0 indikasi memory leak** (seluruh slope negatif / turun).
  - **S7 (Keandalan Runtime & Fallback)**: **`PASS`** (`0` fallback 100%, `0` error pada 96/96 snapshot `/api/status`).
  - **S8 (Penghentian Kamera & Return Default CPU 2t)**: **`PASS`** (`state = stopped`, `actual_backend = onnxruntime_cpu`, `threads = 2`).
- **Status akhir objektif Tahap 4A**: **`PARTIAL`** (6/8 kriteria `PASS` penuh; `S4` gagal pada CPU `3,45 < 4,5 FPS`; `S6` deviasi ketat `|ΔRAM| > 50 MiB` ke arah penurunan pada Monitoring & GPU, namun anti-leak & anti-crash terverifikasi pada ketiga skenario).
- **Rancangan Tahap 4B (Uji Ketahanan & Pemulihan Gangguan)**: disusun lengkap pada `PROJECT_BRAIN/STAGE4B_RESILIENCE_DESIGN.md` (`R1`–`R6`), berstatus **`NOT TESTED`** menunggu ACC pengguna.

## Tahap 4A Skenario 3 — Soak Test Lab Aktif `OpenVINO GPU FP32` 15 Menit (`gpu_15m` — **PASS Seluruh Kriteria Operasional GPU**) & Rekap 3×15 Menit Tahap 4A
- **Artefak tersimpan**:
  - CSV v2 lossless: `PROJECT_BRAIN/benchmarks/stage4a/soak_gpu_15m_20261209_044246.csv` (**14.734 baris**, `SHA-256: 19718f32...11e1`, `wrap_warnings = 0`, 32 poll)
  - Status JSONL: `PROJECT_BRAIN/benchmarks/stage4a/soak_gpu_15m_20261209_044246_status.jsonl` (`0` error di seluruh 32 snapshot)
  - Log & ringkasan: `PROJECT_BRAIN/benchmarks/stage4a/gpu_15m_recorder_20261209_044246.log`, `soak_gpu_15m_summary.json`
- **Hasil `gpu_15m` (jendela 900 s pasca-10 s warmup: `899,9580 s`, 14.319 baris; durasi total `925,9713 s`, area kosong `face_count = 0`)**:
  - **S1 (Kelengkapan lossless)**: **PASS** — 26 kolom valid, `0` non-finite, `strictly_increasing = True`, `max_sum_err = 0,0`, `1920 × 1080` 100%, `0` buffer wrap.
  - **S3 (Kestabilan Preview)**: **PASS** — **`15,9096 FPS`** (`P95 = 74,69 ms`, `max = 299,54 ms`), **`0` gap >300 ms** sepanjang 15 menit penuh.
  - **S4 (Throughput AI `≥ 13,0 FPS`)**: **PASS** — `Δai_inference_count = 14.292` (13.798 sampel unik; 494 inferensi selesai >1× per siklus preview) → **`15,8807 AI FPS`** (**4,60×** vs `cpu_15m` `3,4524 AI FPS`), datar stabil menit 1 (`15,70 FPS`) → menit 15 (`15,86 FPS`) tanpa *thermal throttling* maupun degradasi progresif.
  - **S5 (Latensi)**: **PASS** — `detection_ms` mean **`50,48 ms`** (−82,50% vs CPU 15m), P95 **`62,73 ms`** (−80,36%); `tracking_ms` (area kosong) mean **`0,2043 ms`**, P95 **`0,3726 ms`**.
  - **S6 (Anti-Leak Memori)**: **PASS (anti-leak)** — CPU mean **`177,61%`** (−38,29% vs CPU 15m `287,83%`); RAM mean **`231,45 MiB`** (P95 `264,73 MiB`), 60 dtk awal `277,31 MiB` → 60 dtk akhir `214,76 MiB` (**`ΔRAM = −62,54 MiB`**, slope **`−0,61 MiB/menit`** — turun/stabil, 0 indikasi leak; `|ΔRAM|` > 50 MiB ke arah penurunan).
  - **S7 (Keandalan Runtime)**: **PASS** — `fallback_active = False` 100%, `0` error pada seluruh 32 snapshot `/api/status`.
  - **S8 (Penghentian & Return Default)**: menunggu pengguna mengklik **Hentikan** dan mengembalikan backend ke `ONNX Runtime CPU 2t FP32`.
- **Rekapitulasi Tahap 4A (3×15 menit, 44.164 baris total, `0` buffer wrap, `0` error, `0` fallback)**:
  - `monitoring_15m`: `15,86 FPS`, `0` gap, `0` AI/tracking, CPU `94,50%`, RAM `148,26 MiB` (`−5,59 MiB/mnt`).
  - `cpu_15m`: `15,92 FPS`, `1` gap (`0,0070%`), **`3,45 AI FPS`** (datar 15 mnt, di bawah ambang S4 `4,5 FPS`), `det 288,5/319,5 ms`, CPU `287,83%`, RAM `193,36 MiB` (`−1,39 MiB/mnt`).
  - `gpu_15m`: `15,91 FPS`, **`0` gap**, **`15,88 AI FPS`** (4,60× vs CPU, PASS S4 `≥ 13,0 FPS`), `det 50,5/62,7 ms`, CPU `177,61%`, RAM `231,45 MiB` (`−0,61 MiB/mnt`).
  - **Catatan ilmiah**: seluruh 3 sesi soak 15 menit menggunakan area kosong (`face_count = 0`); tracking aktif terverifikasi terpisah via pipeline sintetis aktif (`P95 = 4,3781 ms`, 9/9 PASS). Menunggu penghentian kamera (`S8`) dan keputusan ACC finalisasi Tahap 4A dari pengguna sebelum Tahap 4B.

## Tahap 4A Skenario 2 — Soak Test Lab Aktif `ONNX Runtime CPU 2t FP32` 15 Menit (`cpu_15m` — **S1/S3/S5/S6/S7 `PASS`**, **S4 `FAIL` [`3,45 < 4,5 AI FPS`] meski stabil datar 15 menit**; Skenario 3 GPU `NOT TESTED`)
- **Artefak tersimpan**:
  - CSV v2 lossless: `PROJECT_BRAIN/benchmarks/stage4a/soak_cpu_15m_20261209_041934.csv` (**14.726 baris**, `SHA-256: 20128bf3...d12d`, `wrap_warnings = 0`, 32 poll)
  - Status JSONL: `PROJECT_BRAIN/benchmarks/stage4a/soak_cpu_15m_20261209_041934_status.jsonl` (`0` error di seluruh 32 snapshot)
  - Log & ringkasan: `PROJECT_BRAIN/benchmarks/stage4a/cpu_15m_recorder_20261209_041934.log`, `soak_cpu_15m_summary.json`
- **Hasil jendela ukur seragam 900 detik pasca-10 detik warmup (`899,9474 s`, 14.327 baris; durasi total `924,8824 s`, area kosong `face_count = 0`)**:
  - **S1 (Kelengkapan lossless)**: **PASS** — 26 kolom valid, `0` non-finite, `strictly_increasing = True`, `max_sum_err = 0,0`, `1920 × 1080` 100%, `0` buffer wrap.
  - **S3 (Kestabilan Preview)**: **PASS** — **`15,9187 FPS`** (`P95 = 69,151 ms`), hanya **1 gap >300 ms** (`423,477 ms`, rasio `0,0070%` ≤ batas `0,05%`).
  - **S4 (Throughput AI — `FAIL` terhadap ambang `≥ 4,5 AI FPS`)**: `Δai_inference_count = 3.107` (3.107/3.107 unik) → **`3,4524 AI FPS`** (`detection_ms` mean **`288,50 ms`**, P95 **`319,46 ms`**). Profil per menit sangat datar dari menit ke-1 hingga ke-15 (**menit 1: `3,47 FPS` / `287,7 ms` → menit 15: `3,46 FPS` / `288,4 ms`** — tidak ada degradasi progresif sepanjang 15 menit; profil serupa observasi Optimasi 1 `~283,7 ms` / `3,40 FPS`, kemungkinan terkait mode daya/baterai/PL1 sistem yang tidak terekam `psutil`).
  - **S5 (Kestabilan Latensi)**: **PASS kestabilan (tanpa drift progresif)** — `tracking_ms` (area kosong) mean **`0,1327 ms`**, P95 **`0,2335 ms`**; `detection_ms` datar ~288 ms selama 15 menit.
  - **S6 (Anti-Leak Memori)**: **PASS PENUH** — CPU mean `287,83%` (P95 `396,8%`); RAM mean **`193,36 MiB`** (P95 `225,23 MiB`), 60 dtk awal `195,26 MiB` → 60 dtk akhir `183,81 MiB` (**`ΔRAM = −11,45 MiB`**, `|ΔRAM| ≤ 50 MiB`, slope **`−1,39 MiB/menit`**).
  - **S7 (Keandalan Runtime)**: **PASS** — `fallback_active = False` 100%, `0` error pada seluruh 32 snapshot `/api/status`.
  - **S8 (Penghentian Kamera)**: menunggu pengguna mengklik **Hentikan** pada dashboard.
- **Status Tahap 4A**: **`PARTIAL`** — Skenario 1 (`monitoring_15m`) & Skenario 2 (`cpu_15m`) selesai; Skenario 3 (`gpu_15m`) **`NOT TESTED`** menunggu ACC pengguna.

## Tahap 4A Skenario 1 — Soak Test Monitoring 15 Menit (`monitoring_15m` — **PASS** dalam Cakupan Monitoring; Skenario CPU & GPU `NOT TESTED`)
- **Artefak tersimpan**:
  - CSV v2 lossless: `PROJECT_BRAIN/benchmarks/stage4a/soak_monitoring_15m_20261209_031627.csv` (**14.704 baris**, `SHA-256: da2aab3e...1c173`, `wrap_warnings = 0`, 32 poll)
  - Status JSONL: `PROJECT_BRAIN/benchmarks/stage4a/soak_monitoring_15m_20261209_031627_status.jsonl` (`0` error di seluruh 32 snapshot)
  - Log & ringkasan: `PROJECT_BRAIN/benchmarks/stage4a/monitoring_15m_recorder.log`, `soak_monitoring_15m_summary.json`
- **Hasil jendela ukur seragam 900 detik pasca-10 detik warmup (`899,9837 s`, 14.277 baris; durasi total `926,8104 s`)**:
  - Integritas (`S1`): **PASS** — 26 kolom valid, `0` non-finite, `strictly_increasing = True`, `max_sum_err = 0,0`, resolusi `1920 × 1080` 100%, `0` buffer wrap.
  - Regresi Monitoring (`S2`): **PASS** — `detection_ms = 0,0`, `tracking_ms = 0,0`, `Δai_inference_count = 0`, `face_count` kosong 14.704/14.704.
  - Kestabilan Preview (`S3`): **PASS** — preview backend **`15,8625 FPS`**, interval P95 **`66,993 ms`**, maks **`140,984 ms`**, **`0` gap >300 ms** sepanjang 15 menit penuh.
  - CPU & RAM (`S6` anti-leak): CPU mean **`94,50%`** (P95 `180,30%`); RAM mean **`148,26 MiB`** (P95 `225,66 MiB`), 60 dtk awal `223,76 MiB` → 60 dtk akhir `128,98 MiB` (**`ΔRAM = −94,78 MiB`**, laju drift linear **`−5,59 MiB/menit`** — turun/stabil, **0 indikasi memory leak**; dicatat jujur bahwa `|ΔRAM|` > 50 MiB terjadi ke arah penurunan akibat *working-set trimming* OS).
  - Keandalan (`S7`): **PASS** — `0` error pada seluruh 32 snapshot `/api/status`, `0` fallback.
  - Penghentian kamera (`S8`): menunggu pengguna mengklik **Hentikan** pada dashboard & mengirimkan catatan `Preview browser (FPS)`.
- **Status Tahap 4A**: **`PARTIAL`** — Skenario 1 (`monitoring_15m`) selesai; Skenario 2 (`cpu_15m`) dan Skenario 3 (`gpu_15m`) **`NOT TESTED`** menunggu ACC pengguna.

## Persiapan Tahap 4A — Soak Test 15 Menit & Pencatatan Telemetry Tanpa Kehilangan Data (**Persiapan `PASS`**; Pelaksanaan Soak Test **`NOT TESTED`** — Menunggu ACC)
- **Audit awal**: model `yolov8n-face-lindevs.onnx` (`SHA-256 8d0bfb0c...c414`) utuh, `.venv` utama (`029b056b...df3`) utuh dengan `pip check` bersih, kamera `state = "stopped"`, backend `onnxruntime_cpu` (`2t`), tracker `spatial_temporal`, dan 32 automated tests sebelumnya lulus utuh.
- **Audit ring buffer `1.800` sampel**: pada preview `~15,92 FPS`, `deque(maxlen=1800)` hanya menampung `~113 detik` (`~90 detik` pada 20 FPS). Sesi 15 menit menghasilkan `~14.400` baris (~8× kapasitas ring buffer), sehingga unduh akhir sesi saja akan kehilangan ~87% data.
- **Solusi pencatatan lossless (tanpa mengubah `cv_lab/` runtime, CSV v1, maupun CSV v2)**:
  - `scripts/record_soak_telemetry.py`: polling `/api/benchmark.csv?schema=v2` setiap 30 detik (margin 3× di bawah batas wrap 90–113 dtk), deduplikasi ketat berbasis `timestamp`, deteksi otomatis *buffer wrap*, append + `fsync()` ke CSV v2 lokal (26 kolom, tanpa foto/frame/video/deskriptor/identitas), dan log snapshot `/api/status` (`*_status.jsonl`).
  - `scripts/analyze_stage4a_soak.py`: penganalisis independen untuk jendela 900 s pasca-10 s warmup (preview FPS, AI FPS berbasis counter vs sampel unik, deteksi & tracking mean/P95, CPU/RAM mean & P95, `ΔRAM` 60 dtk awal vs akhir, laju drift linear `MiB/menit`, jumlah & durasi gap >300 ms, serta status fallback).
  - `PROJECT_BRAIN/STAGE4A_SOAK_PROTOCOL.md`: rancangan 3 skenario × 15 menit (`monitoring_15m`, `cpu_15m`, `gpu_15m`) + pelengkap sintetis aktif, 8 kriteria kelulusan terukur (`S1`–`S8`), dan checklist manual sederhana.
- **Verifikasi otomatis persiapan**:
  - `py_compile` skrip baru: **PASS**.
  - `.venv` utama (`PROJECT_BRAIN/stage4a-prep-tests.xml`): **34 passed, 0 failed** (14,12 s — 32 tes lama + 2 tes baru `tests/test_soak_recorder_stage4a.py` untuk verifikasi stitching lossless >1.800 baris & deteksi buffer wrap).
  - `work/openvino-bench-venv` (`PROJECT_BRAIN/stage4a-prep-ov-venv-tests.xml`): **34 passed, 0 failed** (16,66 s).
- **Status**: Pelaksanaan soak test 15 menit **`NOT TESTED`** (menunggu ACC pengguna); Tahap 4B belum dimulai; kamera tetap `stopped`.

## Finalisasi Tahap 3 (`FINAL / PASS` dalam Cakupan Teruji — ACC Final Pengguna `D037`)
- **Keputusan ACC Final**: **Tahap 3A** dan **Tahap 3B** (serta **Tahap 3 keseluruhan**) ditetapkan **`FINAL / PASS` dalam cakupan implementasi dan pengujian laboratorium yang telah terbukti**:
  - **32/32 automated regression tests PASS** pada `.venv` utama (`stage3b-pipeline-tests.xml`) dan **32/32 PASS** pada `work/openvino-bench-venv` (`stage3b-pipeline-ov-venv-tests.xml`).
  - **6/6 pengujian tracker sintetis PASS** (`stage3b_synthetic_summary.json`, `P95 = 1,3877 ms`) dan **9/9 pengujian integrasi pipeline `Engine` sintetis aktif PASS** (`stage3b_pipeline_summary.json`, `P95 = 4,3781 ms`).
  - **Live webcam & retest**: Monitoring penuh `(14)` (`86,38 s`, `15,94 FPS`, `0` gap, `0` AI/tracking) → K1 `PASS`; CPU 2t retest `(15)` (`83,88 s`, `15,92 FPS`, `0` gap, `max dt = 86,93 ms`, `5,36 AI FPS`) → K2 `PASS`; 3-vs-3 CPU (`5,17 AI FPS`) vs GPU (`15,75 AI FPS`, 3,05×, `0` fallback) → K4 `PASS`; 5 screenshot lifecycle (`201051`–`201517`) → K7 `PASS`.
  - **Konfigurasi resmi terkunci**: `ONNX Runtime CPU 2 threads FP32` sebagai default & fallback, `OpenVINO GPU FP32` sebagai akselerasi opsional terverifikasi; tracking tetap `spatial_temporal` tanpa deskriptor wajah/identitas.
- **Batasan ilmiah dicatat permanen**: tracking aktif pada webcam nyata tetap **`NOT TESTED`**; catatan historis gap preview `351,219 ms` pada CPU R3 `(12)` dipertahankan; tidak ada klaim presensi atau akurasi lapangan dari area kosong maupun uji sintetis.
- **Checkpoint final lengkap**: tersimpan pada `PROJECT_BRAIN/STAGE3_FINAL_CHECKPOINT.md` (termasuk rancangan Tahap 4 yang **belum dimulai** menunggu ACC pengguna).

## Evaluasi Retest Tahap 3B — Monitoring (`(14)`) & Kestabilan CPU (`(15)`) (**K1 `PASS`**, **K2 `PASS` dengan catatan historis 351,219 ms**, **K3 `PASS` sintetis aktif / webcam objek aktif `NOT TESTED`**)
- **Integritas & keamanan**: kedua CSV v2 di `Downloads` divalidasi secara read-only (**26 kolom valid**, `0` non-finite, timestamp strictly increasing, `read_ms + processing_ms == loop_ms` dengan `max_err = 0,0`, resolusi `1920 × 1080`, `fallback_active = False`). Seluruh bukti sebelumnya (termasuk gap preview `351,219 ms` pada `lab-telemetry-v2 (12).csv`) dipertahankan utuh. Server terverifikasi `state = "stopped"`, `actual_backend = "onnxruntime_cpu"`, `threads = 2`, `.venv` utama utuh (`029b056b...df3`).
- **`lab-telemetry-v2 (14).csv` — Retest Monitoring (`SHA-256 9dd2543b...eafa`)**:
  - 1.378 baris, durasi total **`86,3754 s`** (memenuhi penuh protokol ≥ 70 s); jendela 60 s pasca-10 s warmup (`59,9843 s`, 957 baris):
  - Preview backend: **`15,9375 FPS`** (`P95 = 67,572 ms`, `max = 136,323 ms`, **`0` gap >300 ms** sepanjang seluruh file).
  - `detection_ms = 0,0`, `tracking_ms = 0,0`, `Δai_inference_count = 0`, `face_count` kosong 1.378/1.378, CPU mean **`79,62%`**, RAM mean **`227,38 MiB`**.
  - **Evaluasi K1**: **`PASS`** penuh.
- **`lab-telemetry-v2 (15).csv` — Retest Kestabilan CPU 2t FP32 (`SHA-256 f375941b...5d3ac`)**:
  - 1.336 baris, durasi total **`83,8795 s`**, 100% `lab_active`, `fallback_active = False`, `face_count = 0` (area kosong); jendela 60 s pasca-10 s warmup (`59,9169 s`, 955 baris):
  - Preview backend: **`15,9221 FPS`** (`P95 = 68,471 ms`, **`max = 86,925 ms`**, **`0` gap >300 ms** sepanjang seluruh file).
  - AI throughput: `Δai_inference_count = 321` (321/321 sampel latensi unik) → **`5,3574 AI FPS`** | `detection_ms` mean **`185,82 ms`** / P95 **`221,06 ms`** | `tracking_ms` (area kosong) mean **`0,100 ms`** / P95 **`0,173 ms`** | CPU mean **`270,39%`** | RAM mean **`178,73 MiB`**.
  - **Evaluasi K2**: **`PASS` (dengan catatan historis)** — retest bebas gangguan (`0` gap >300 ms, maks `86,925 ms`), menunjukkan gangguan historis `351,219 ms` pada CPU R3 `(12)` bersifat insidental/intermiten (bukti tetap dipertahankan; penyebab pasti tingkat OS/driver tidak diklaim).
- **Evaluasi K3 & batasan objektif**:
  - Overhead tracking aktif **PASS** dalam cakupan sintetis: tracker standalone P95 **`1,3877 ms`** (`stage3b_synthetic_summary.json`) dan pipeline `Engine` end-to-end dengan 1–3 objek sintetis aktif P95 **`4,3781 ms`** (`stage3b_pipeline_summary.json`), keduanya jauh di bawah batas `≤ 10 ms`.
  - **Batasan objektif**: seluruh sesi benchmark webcam (`(8)`–`(13)` dan `(15)`) dilakukan pada **area kosong (`face_count = 0`)**, sehingga tracking aktif terhadap wajah nyata pada webcam fisik masih **`NOT TESTED`**.
- **Rekomendasi**: Tahap 3 siap dipertimbangkan untuk **`FINAL / PASS` dalam cakupan teruji** (implementasi + 32/32 automated tests + tracker & pipeline sintetis aktif + live webcam performa/monitoring/lifecycle/kestabilan) dengan catatan eksplisit bahwa tracking aktif wajah nyata di webcam tetap `NOT TESTED`. Menunggu ACC pengguna; Tahap 4 belum dimulai.

## Pengujian Tambahan Tahap 3B — Integrasi Pipeline Sintetis Aktif End-to-End pada `Engine` (**9/9 Gerbang `PASS`**, **32/32 Automated Tests `PASS`**; Tahap 3 tetap `PARTIAL`)
- **Lingkungan & integritas**: dijalankan offline end-to-end melalui `Engine` nyata (preview thread + async AI worker + `AnonymousTracker` mode `spatial_temporal` + endpoint `/api/benchmark.csv?schema=v2`) menggunakan frame generator & detektor sintetis deterministik (`scripts/eval_stage3b_pipeline_synthetic.py`, `tests/test_pipeline_stage3b_synthetic.py`). Tidak ada perubahan pada kode `cv_lab/`, model, threshold, input size, resolusi, parameter tracker, maupun dependency (`.venv` SHA-256 tetap `029b056b58c8c4b7f63daffda9b1a4cc52019ae5cb748e8b756f5fa668735df3`; kamera tetap `state = "stopped"`, backend default `onnxruntime_cpu`).
- **Artefak tersimpan**:
  - `PROJECT_BRAIN/benchmarks/stage3b_pipeline/stage3b_pipeline_summary.json` (SHA-256 `84356708...bb80a`)
  - `PROJECT_BRAIN/benchmarks/stage3b_pipeline/stage3b_pipeline_tracks_raw.csv` (SHA-256 `99826558...ab0c61`)
  - `PROJECT_BRAIN/benchmarks/stage3b_pipeline/stage3b_pipeline_telemetry_v2.csv` (SHA-256 `ef946e48...1cd3b`)
  - `PROJECT_BRAIN/benchmarks/stage3b_pipeline/eval.log`
  - `PROJECT_BRAIN/stage3b-pipeline-tests.xml` (`.venv` utama: **32 passed, 0 failed, 1 warning in 13,69 s**)
  - `PROJECT_BRAIN/stage3b-pipeline-ov-venv-tests.xml` (`work/openvino-bench-venv`: **32 passed, 0 failed, 1 warning in 14,99 s**)
- **Hasil per skenario end-to-end di dalam `Engine` (semua `cap_released = True`, `threads_stopped = True`)**:
  - **`P1_single_moving`** (50/50 frame, 1 objek): continuity **`1,0000`** (48/48), `0` ID switch, `0` track loss, `0` duplikasi; `tracking_ms` mean **`2,1630 ms`**, P95 **`3,5615 ms`**.
  - **`P2_two_moving`** (50/50 frame, 2 objek): continuity **`1,0000`** (96/96), `0` ID switch, `0` track loss, `0` duplikasi; `tracking_ms` mean **`2,6528 ms`**, P95 **`4,4132 ms`**.
  - **`P3_three_moving`** (50/50 frame, 3 objek): continuity **`1,0000`** (144/144), `0` ID switch, `0` track loss, `0` duplikasi; `tracking_ms` mean **`3,2888 ms`**, P95 **`4,9928 ms`**.
  - **`P4_occlusion_5f`** (40/40 frame, oklusi 5f `< max_age=15`): continuity **`1,0000`** (33/33), `0` ID switch, `0` track loss, `0` duplikasi; `tracking_ms` mean **`1,5514 ms`**, P95 **`2,6606 ms`**.
  - **`P5_expiry_20f`** (50/50 frame, jeda 20f `> max_age=15`): `expired_cleanly_at_gap_end = True`, `new_id_after_expiry = True`, `0` duplikasi; `tracking_ms` mean **`1,5763 ms`**, P95 **`2,5354 ms`**.
- **Overhead tracking aktif agregat di dalam pipeline `Engine` (215 frame objek aktif, 1–3 objek)**:
  - **`tracking_ms` mean = `2,3573 ms`**, median = **`2,2487 ms`**, **P95 = `4,3781 ms`** (`≤ 10 ms` **PASS**), max = `6,3702 ms`; RSS proses `63,84` → `115,72 MiB`.
- **Lifecycle, isolasi sesi & CSV v2**:
  - `lab_active -> monitoring -> lab_active`: pada `monitoring`, `observation = None`, `detection_ms = 0`, `tracking_ms = 0`, `face_count = None`, `detector_calls_delta = 0`; kembali ke `lab_active` menghasilkan sesi baru (`3100e43d...` → `b7528bdb...`) dengan `0` track lama terbawa.
  - `stop() -> start()` & `close()`: sesi baru (`b7528bdb...` → `a04686fd...`), worker & capture berhenti bersih, `final_close_released_all = True`.
  - `/api/benchmark.csv?schema=v2`: HTTP `200`, `26` kolom sesuai kontrak, `22` baris, `0` non-finite, memuat mode `lab_active` & `monitoring`.
- **Catatan koreksi redaksi gap `351,219 ms` pada CPU R3 (`lab-telemetry-v2 (12).csv`)**: lonjakan teramati bersamaan dengan `read_ms = 241,053 ms`, `processing_ms = 49,309 ms`, dan penurunan `rss_mb` −33,8 MiB sementara `tracking_ms` tetap `0,075 ms` (`ai_inference_count` tetap `333`); penyebab pasti di tingkat driver/OS **tidak diklaim** tanpa diagnostik tambahan.
- **Status K1–K7 aktual**: K3 (**PASS** untuk pipeline sintetis aktif `P95 = 4,38 ms` & offline tracker `P95 = 1,39 ms`; tracking aktif webcam nyata tetap **`NOT TESTED`**), K4 (**PASS** area kosong), K5 (**PASS**), K6 (**PASS**), K7 (**PASS**), K1 (**PARTIAL** — fungsi PASS, durasi live 63,66 s < 70 s), K2 (**PARTIAL** — GPU 0 gap jendela 60 s, CPU 1 gap 351,2 ms). **Tahap 3 tetap `PARTIAL`**; Tahap 4 belum dimulai.

## Audit Independen Akhir Tahap 3B — Benchmark Live Webcam Area Kosong + Bukti Lifecycle (`Tahap 3 tetap PARTIAL`)
- **Integritas & keamanan**: seluruh 7 file CSV v2 di `Downloads` (`lab-telemetry-v2 (7).csv` s.d. `(13).csv`) divalidasi secara read-only: **26 kolom valid**, **0 non-finite**, timestamp strictly increasing, `read_ms + processing_ms == loop_ms` (`max_err = 0.0`), seluruh frame **`1920 × 1080`**, `fallback_active = False` 100%, dan seluruh 6 sesi `lab_active` memiliki **`face_count = 0` 100%** (area kosong). Server terverifikasi `state = "stopped"`, `actual_backend = "onnxruntime_cpu"`, `threads = 2`, `.venv` utama utuh (`029b056b...df3`).
- **Uji 1 — Monitoring (`lab-telemetry-v2 (7).csv`, SHA-256 `47cd4d1c...68edb`)**: 1.019 baris, durasi total **63,6628 s** (jendela pasca-10 s warmup **53,6502 s**, 858 baris) → preview **15,9738 FPS** (`0` gap >300 ms, maks `123,864 ms`), `detection_ms = 0`, `tracking_ms = 0`, `face_count` kosong 1.019/1.019, CPU mean **76,89%**, RAM mean **133,96 MiB**. *Catatan protokol*: fungsi Monitoring 0% AI/tracking **PASS**, namun durasi total 63,66 s lebih pendek dari protokol 70 s (jendela ukur 53,65 s < 60 s).
- **Uji 2 & 3 — Perbandingan Simetris Selang-Seling 3-vs-3 (`lab_active`, jendela seragam 60 detik pasca-10 detik warmup, area kosong `face_count = 0`)**:
  - **CPU 2t FP32** (`(8)` `324cb9c7`, `(10)` `39c9c327`, `(12)` `0f66ad81`; pooled 2.858 baris, 179,8163 s):
    - Counter AI: **`Δai_inference_count = 929`** → **AI FPS = `5,1664`** (sampel latensi unik tercatat: **929 / 929** = 100%).
    - Preview backend: **`15,8773 FPS`** | **1 gap >300 ms** (`351,219 ms` pada CPU R3 baris 1007).
    - `detection_ms` (unik): mean **`192,39 ms`**, P95 **`241,53 ms`** | `tracking_ms` (unik, area kosong): mean **`0,109 ms`**, P95 **`0,217 ms`**.
    - CPU mean: **`261,03%`** | RAM mean: **`257,80 MiB`** | Fallback: **Tidak (`False`)**.
  - **OpenVINO GPU FP32** (`(9)` `517ae113`, `(11)` `39a3b5a5`, `(13)` `a4ad0b4d`; pooled 2.865 baris, 179,7721 s):
    - Counter AI: **`Δai_inference_count = 2.831`** → **AI FPS = `15,7477`** (**3,05×** vs CPU; sampel latensi unik tercatat: **2.814 / 2.831** = 99,40%; 17 inferensi selesai >1× dalam 1 siklus preview ~62,8 ms).
    - Preview backend: **`15,9202 FPS`** | **`0` gap >300 ms** dalam jendela 60 s *(1 gap di luar jendela pada fase warmup/ekor GPU R2)*.
    - `detection_ms` (unik): mean **`47,66 ms`** (**−75,23%**), P95 **`54,15 ms`** (**−77,58%**) | `tracking_ms` (unik, area kosong): mean **`0,133 ms`**, P95 **`0,242 ms`**.
    - CPU mean: **`165,32%`** (**−36,67%**) | RAM mean: **`372,42 MiB`** (**+114,61 MiB**) | Fallback: **Tidak (`False`)**.
- **Investigasi read-only gap preview `351,219 ms` (CPU R3 `lab-telemetry-v2 (12).csv`, baris 1007, `t = 63,457 s`)**:
  - `read_ms` melonjak dari ~`3,5 ms` → **`241,053 ms`**, `processing_ms` dari ~`5,3 ms` → **`49,309 ms`** (`loop_ms = 290,362 ms`), sementara `process_cpu_percent` turun ke `63,6%` dan `rss_mb` menyusut mendadak `260,87` → `227,07 MiB` (−33,8 MiB *working-set trim* OS). Pada saat yang sama `ai_inference_count` tetap `333` dan `tracking_ms = 0,075 ms`. Disimpulkan sebagai **stall driver USB `cap.read()` + OS memory trimming**, bukan disebabkan oleh Deep SORT.
- **Verifikasi screenshot lifecycle (`OneDrive/Pictures/Screenshots/Screenshot 2026-12-08 {201051, 201154, 201251, 201451, 201517}.png`)**:
  - Terkonfirmasi 3 `Sesi observasi` berbeda berturut-turut (`a5149fb14aef4f6dbe830e6858aa2aee` → `eac06c4228c24175b351c5b8cec583ae` → `6283910f31a149d7a0e033f037e13749`), perpindahan ke `monitoring` membersihkan observasi (`0` AI/tracking, preview browser `15,8 FPS`), dan penghentian kamera menghasilkan `State = stopped` serta kembali ke `onnxruntime_cpu` (`CPU / FP32`, `fallback = Tidak`).
- **Status kelulusan Tahap 3B (`PARTIAL`)**:
  - Evaluasi offline tracker sintetis GT (`stage3b_synthetic_summary.json`): **6/6 PASS** dipertahankan.
  - Benchmark live performa area kosong & lifecycle: **PASS untuk performa runtime & isolasi sesi**, dengan catatan durasi Monitoring 63,66 s (< 70 s protokol) dan 1 gap OS/USB 351,2 ms pada CPU R3.
  - **Belum terpenuhi (Tahap 3 tetap `PARTIAL`)**: (1) seluruh benchmark webcam dilakukan pada **area kosong** (`face_count = 0`), sehingga tracking aktif pada webcam nyata masih **`NOT TESTED`**; (2) pengujian integrasi pipeline `Engine` menggunakan objek sintetis aktif ber-ground-truth (untuk memverifikasi overhead tracking aktif + isolasi state antar-sesi di dalam `Engine` secara end-to-end) disiapkan rancangannya dan menunggu ACC sebelum perubahan kode/pengujian tambahan.

## Evaluasi Offline Tahap 3B — Sekuens Sintetis Ground Truth & Overhead Objek Aktif (**6/6 Gerbang Offline `PASS`**; Webcam Fisik Tahap 3B masih **`NOT TESTED`**)
- **Lingkungan & integritas**: dijalankan offline pada `.venv` utama (`scripts/eval_stage3b_synthetic_tracks.py`), kamera tidak dibuka (`state = "stopped"`), tidak ada perubahan konfigurasi/model/threshold/parameter tracker/dependency (`.venv` `pip freeze` SHA-256 tetap `029b056b58c8c4b7f63daffda9b1a4cc52019ae5cb748e8b756f5fa668735df3`).
- **Artefak tersimpan**:
  - `PROJECT_BRAIN/benchmarks/stage3b/stage3b_synthetic_raw.csv` (255 baris, SHA-256 `6d7b99ec...53e1a`)
  - `PROJECT_BRAIN/benchmarks/stage3b/stage3b_synthetic_summary.json` (SHA-256 `7519cc03...41a8f`)
  - `PROJECT_BRAIN/benchmarks/stage3b/eval.log`
- **Hasil per skenario (`AnonymousTracker`, mode `spatial_temporal`, `max_age=15, n_init=3, nn_budget=30, max_iou_distance=0.7`, tanpa deskriptor wajah/identitas)**:
  - **`S1_single_steady`** (60 frame, 1 objek): konfirmasi frame ke-3 (indeks `2`), continuity **`1,0000`** (58/58), `id_switches = 0`, `track_loss = 0`, `duplicate_tracks = 0`; `tracking_ms` mean **`0,4701 ms`**, P95 **`0,6194 ms`** (max 5,9459 ms).
  - **`S2_multi_parallel_3`** (60 frame, 3 objek paralel): `max_active_tracks = 3`, continuity **`1,0000`** (174/174), `id_switches = 0`, `track_loss = 0`, `duplicate_tracks = 0`; `tracking_ms` mean **`1,1512 ms`**, P95 **`1,9362 ms`** (max 2,5749 ms).
  - **`S3_brief_occlusion_5f`** (40 frame, oklusi 5 frame `< max_age=15`): continuity **`1,0000`** (33/33 frame terlihat), **`id_switches = 0`**, `track_loss = 0`, `duplicate_tracks = 0`; `tracking_ms` mean **`0,2867 ms`**, P95 **`0,3414 ms`**.
  - **`S4_long_expiry_20f`** (50 frame, jeda 20 frame `> max_age=15`): `expired_cleanly_at_gap_end = True`, `new_id_after_expiry = True` (`1` pergantian ID yang memang diharapkan + `2` frame re-konfirmasi `n_init=3`, `duplicate_tracks = 0`); `tracking_ms` mean **`0,2243 ms`**, P95 **`0,5048 ms`**.
  - **`S5_crossing_stress`** (45 frame, 2 objek bersilangan kecepatan konstan): continuity **`1,0000`** (86/86), `id_switches = 0`, `track_loss = 0`, `duplicate_tracks = 0`; `tracking_ms` mean **`0,7126 ms`**, P95 **`1,0904 ms`**. *(Catatan keterbatasan: lintasan linear kecepatan konstan ideal bagi Kalman Filter; perubahan arah mendadak saat tumpang tindih pada video nyata tetap berpotensi memicu ID switch tanpa deskriptor wajah.)*
  - **`S6_session_reset`**: `tracks_before_reset = 1` → `tracks_immediately_after_reset_frame1 = 0`, **`reset_clean = True`**.
- **Overhead tracking agregat pada frame objek aktif (230 frame dengan 1–3 objek, bukan frame kosong)**:
  - **`tracking_ms` mean = `0,6534 ms`**, median = **`0,4329 ms`**, **P95 = `1,3877 ms`** (gerbang `≤ 10 ms`: **PASS**), max = `5,9459 ms`.
  - RSS proses skrip terpisah: `37,74 MiB` (sebelum muat) → `74,35 MiB` (setelah muat) → `74,98 MiB` (setelah `close()`).
- **Gerbang offline (`G1`–`G6`)**: **6/6 PASS (`all_gates_pass = True`)**.
- **Status Tahap 3B**: **PARTIAL** — evaluasi offline sintetis GT **PASS**, sedangkan uji webcam fisik (Monitoring regresi, Lab aktif CPU 2t FP32 & OpenVINO GPU FP32, reset sesi & stop kamera live) tetap **`NOT TESTED`**. Tahap 4 belum dimulai.

## Finalisasi Tahap 3A (`FINAL / PASS`) & Persiapan Pengujian Tahap 3B (Tahap 3 Keseluruhan tetap `PARTIAL`; Tahap 3B `NOT TESTED`)
- **ACC Final Tahap 3A**: ditetapkan **`FINAL / PASS`** dalam cakupan implementasi dan *automated regression tests* (**30/30 PASS** pada `.venv` utama `stage3a-tests.xml` dan **30/30 PASS** pada `work/openvino-bench-venv` `stage3a-ov-venv-tests.xml`). Deep SORT dipertahankan pada mode **`spatial_temporal`** (Kalman Filter + IoU, tanpa deskriptor wajah dan tanpa pencocokan identitas). Tahap 3 keseluruhan tetap **`PARTIAL`** sampai Tahap 3B selesai.
- **Persiapan Tahap 3B (Tanpa Mengubah Model, Input, Threshold, Resolusi, Parameter Tracker, atau Dependency Utama)**:
  - **Dashboard (`cv_lab/static/index.html`)**: menambahkan tampilan `Tracking terakhir (ms)` (2 desimal, aktif saat `lab_active`) dan `Sesi observasi` untuk memantau overhead tracking dan reset sesi secara langsung. Verifikasi: `node --check` **PASS**, 30/30 pytest `.venv` **PASS** (11,01 s), hash `.venv` tetap utuh (`029b056b...df3`), dan terverifikasi tersaji pada `http://127.0.0.1:8765/`.
  - **Skrip evaluasi sintetis ground truth (`scripts/eval_stage3b_synthetic_tracks.py`)**: disiapkan (`py_compile` **PASS**, belum dijalankan untuk hasil Tahap 3B) mencakup 6 skenario deterministik (`S1_single_steady`, `S2_multi_parallel_3`, `S3_brief_occlusion_5f`, `S4_long_expiry_20f`, `S5_crossing_stress`, `S6_session_reset`) dan pengukuran `tracking_ms` mean/median/P95/max pada objek sintetis aktif (1–3 objek, bukan frame kosong) serta RSS.
  - **Protokol, kriteria kelulusan, dan checklist manual**: didokumentasikan pada `PROJECT_BRAIN/STAGE3B_BENCHMARK_PROTOCOL.md` (5 rangkaian uji, 7 metrik wajib, 7 kriteria kelulusan K1–K7, dan checklist manual sederhana).
  - **Status runtime**: server lokal `127.0.0.1:8765` (PID `17648`, `work/openvino-bench-venv`) siap dalam keadaan `state = "stopped"`, `actual_backend = "onnxruntime_cpu"`, `threads = 2`, `models.deep_sort = READY`. Pengujian webcam fisik Tahap 3B **`NOT TESTED`** dan menunggu ACC pengguna.

## Tahap 3A — Integrasi Deep SORT Anonim Spasial-Temporal & Automated Regression (`FINAL / PASS` atas ACC Pengguna; Tahap 3B Webcam `NOT TESTED`)
- **Backup & integritas baseline**: salinan rollback pra-ubah disimpan di `PROJECT_BRAIN/benchmarks/stage3a/backup_before_stage3a/{vision.py, engine.py, api.py, index.html}`. Konfigurasi terkunci tidak berubah: `yolov8n-face-lindevs.onnx` (SHA-256 `8d0bfb0c...c414`), input `640`, `conf = 0.4`, `nms_iou = 0.45`, kamera `1920 × 1080`, Dual-Mode, Decoupled Preview + MJPEG, default `ONNX Runtime CPU 2t FP32`, opsional `OpenVINO GPU FP32`. Hash `pip freeze` `.venv` utama tetap **100% identik** (`029b056b58c8c4b7f63daffda9b1a4cc52019ae5cb748e8b756f5fa668735df3`).
- **Audit model appearance generik & kepatuhan privasi**:
  - Model ONNX standar `mobilenetv2-12.onnx` (ONNX Model Zoo) mengeluarkan *logits* klasifikasi 1.000 kelas `[1, 1000]`, **bukan** vektor deskriptor fitur, sehingga **ditolak secara eksplisit** oleh kontrak `AnonymousTracker` (`output_contract == "feature_descriptor_vector"`, `non_biometric_only == True`, penolakan bentuk akhir `1000`).
  - Sesuai ketentuan ACC Bagian B.3, untuk *bounding box* wajah pada laboratorium ini, `AnonymousTracker` berjalan dalam mode **`spatial_temporal`** (`DeepSort(max_age=15, n_init=3, nn_budget=30, max_iou_distance=0.7, embedder=None)` dengan vektor netral konstan tanpa ekstraksi crop/deskriptor wajah dan tanpa pencocokan identitas). Mode `generic_appearance` hanya dibuka melalui manifest nonbiometrik tervalidasi untuk pengujian objek nonbiometrik.
- **Perubahan kode**:
  - `cv_lab/vision.py`: `AnonymousTracker` mendukung mode default `spatial_temporal` (Kalman Filter + IoU, warmup sintetis saat startup, `info`/`tracker_details`, `reset()`, `close()`) serta validasi ketat kontrak manifest untuk `generic_appearance` (menolak kepala klasifikasi 1000 kelas).
  - `cv_lab/engine.py`: auto-load `AnonymousTracker` pada `load_models()`, `models.deep_sort = READY — spatial-temporal Kalman/IoU; no face descriptors; field tracking NOT TESTED`, penambahan `tracker_details` pada `/api/status`, pembersihan `tracker.reset()` pada `stop()` & `set_mode()`, isolasi sesi ketat `(generation, session)` pada worker AI asinkron agar hasil sesi lama tidak bocor ke sesi baru, dan `engine.close()`.
  - `cv_lab/api.py`: shutdown `lifespan` memanggil `engine.close()` (menghentikan kamera serta melepas detektor dan tracker).
  - `cv_lab/static/index.html`: menambah kartu `Track aktif` dan panel `Konfigurasi tracker` (`tracker_details`).
  - `tests/test_tracker_stage3a.py`: **8 tes baru** (validasi manifest/SHA-256 & penolakan klasifikasi 1000 kelas, konfirmasi `n_init=3` / kontinuitas / tanpa duplikasi, oklusi singkat 5 frame, expiry pasca `max_age=15` & reset, Monitoring 0% tracking, isolasi sesi & reset pada perpindahan mode/stop, keamanan exception tracker melepas kamera & mereset tracker, serta `/api/status` `tracker_details` + `close()`).
- **Automated regression tests**:
  - **`.venv` utama (`PROJECT_BRAIN/stage3a-tests.xml`)**: **30 passed, 0 failed, 1 warning in 11,29s** (seluruh 22 tes lama utuh + 8 tes baru Tahap 3A).
  - **`work/openvino-bench-venv` (`PROJECT_BRAIN/stage3a-ov-venv-tests.xml`)**: **30 passed, 0 failed, 1 warning in 19,36s** (termasuk verifikasi live `openvino_gpu_fp32` + seluruh 8 tes Tahap 3A).
  - **JavaScript syntax check (`node --check`)**: **PASS** (exit code 0).
- **Pengukuran overhead sintetis & runtime server idle**:
  - Micro-overhead tracker sintetis (2 objek bergerak, 100 frame): **`tracker_ms_mean = 0,739 ms`**, **`P95 = 1,059 ms`**; RSS proses skrip bersih: `36,72 MiB` → `73,83 MiB` (setelah muat `numpy`/`scipy`/`deep_sort_realtime`) → `74,12 MiB` setelah `close()`.
  - Server lokal eksperimental terisolasi (`127.0.0.1:8765`, PID `17648`, `work/openvino-bench-venv`, kamera tidak dibuka): `state = "stopped"`, RSS idle **`160,97 MiB`**, `actual_backend = "onnxruntime_cpu"`, `threads = 2`, `models.deep_sort = READY — spatial-temporal Kalman/IoU; no face descriptors; field tracking NOT TESTED`, `tracker_details` terisi lengkap (`face_descriptors_used = false`, `identity_matching = false`, `startup_smoke_test = PASS`).
- **Status & keterbatasan**: Tahap 3A berstatus **`PARTIAL`** (seluruh automated tests & verifikasi server idle **`PASS`**; pengujian webcam fisik / multi-objek nyata Tahap 3B **`NOT TESTED`**). Karena asosiasi murni spasial-temporal (Kalman/IoU) tanpa deskriptor wajah, *ID switch* dapat terjadi saat lintasan dua objek bersilangan atau oklusi melebihi `max_age=15` frame — ini keterbatasan desain yang disengaja demi menjaga ruang lingkup nonbiometrik anonim. Menunggu ACC pengguna sebelum Tahap 3B.

## Finalisasi `DET-001` (`FINAL / PASS`) & Audit Read-Only Persiapan Tahap 3 (Deep SORT Anonim)
- **ACC Final `DET-001`**: ditetapkan **`FINAL / PASS`** dalam cakupan evaluasi laboratorium Lapis 1 + Lapis 2A (seluruh **7/7 gerbang kelulusan PASS**; tidak mengklaim akurasi produksi atau keberhasilan presensi):
  - Bukti Lapis 1 dipertahankan: 30 gambar negatif sintetis 1080p lintas 6 kategori (`0` FP pada CPU & GPU, `100%` count match, `allclose(1e-4) = 100%`).
  - Bukti Lapis 2A dipertahankan: 150 gambar `WIDER FACE val` terstratifikasi (`seed = 20261208`, 604 GT valid) pada konfigurasi terkunci (`YOLOv8n-face`, input `640`, `conf = 0.4`, `nms_iou = 0.45`): agregat `IoU ≥ 0,50` → **Precision `96,43%`**, **Recall `75,99%`**, **F1-score `85,00%`**, **Mean IoU `81,60%`** (Median `84,10%`); konsistensi CPU 2t FP32 vs OpenVINO GPU FP32 `100%` count match, Mean Box IoU `0,999999`, `max|Δconf| = 2e-6`.
  - Keterbatasan dicatat permanen: Recall menurun pada oklusi/pose ekstrem (`71,68%`) dan multi-wajah (`71,94%`), serta domain uji WIDER FACE `val` bukan rekaman ruangan pesantren.
- **Audit Read-Only Persiapan Tahap 3 (Tanpa Perubahan Kode/Dependency; Kamera `state = "stopped"`)**:
  - `deep-sort-realtime==1.3.2` (MIT) sudah terpasang di `.venv` utama maupun `work/openvino-bench-venv`.
  - Adapter `AnonymousTracker` sudah tersedia di `cv_lab/vision.py` (kontrak `MobileNetV2-ImageNet-features`, `RGB_NCHW_224_IMAGENET`, static `[1,3,224,224]` FP32 ONNX, `DeepSort(max_age=15, n_init=3, nn_budget=30, embedder=None)`) dan sudah terhubung asinkron di `_run_ai` (`cv_lab/engine.py`), namun bobot appearance generik ONNX (`CV-002`) belum dipasang (`deep_sort = NOT LOADED`).
  - Temuan audit untuk rancangan Tahap 3 (menunggu ACC sebelum implementasi): perlu audit provenance/lisensi/SHA-256 model appearance generik ONNX, penambahan `info` + startup warmup + `close()` pada `AnonymousTracker`, evaluasi sintetis & urutan frame nyata (kontinuitas, track loss, duplikasi/ID switch, expiry, reset sesi), serta pengukuran dampak `tracking_ms`, FPS, CPU, dan RAM.

## Evaluasi `DET-001` Lapis 2A — `WIDER FACE val` Terstratifikasi 150 Gambar (**Seluruh 7 Gerbang `PASS`**; Menunggu ACC Final `DET-001` sebelum Tahap 3)
- **Dataset & integritas**: **WIDER FACE Official Validation Split (`val`)** dari `CUHK-CSE/wider_face` (lisensi **CC BY-NC-ND 4.0**, disimpan lokal di luar Git pada `work/eval_datasets/widerface_val/`). SHA-256 `wider_face_split.zip`: `c7561e4f...8a8a5c`; `WIDER_val.zip`: `f9efbd09...58a17a`. 3.226 gambar diekstrak; **150 gambar unik** dipilih secara deterministik terstratifikasi (`seed = 20261208`, 5 skenario × 30 gambar; **604 wajah GT valid**, **3 anotasi `invalid=1`** diperlakukan sebagai *ignore region*, menghasilkan `0` *ignored detection*).
- **Konfigurasi terkunci**: `yolov8n-face-lindevs.onnx`, input `640`, `conf = 0.4`, `nms_iou = 0.45` (tanpa kalibrasi threshold, tanpa perubahan kode/server, `.venv` utama utuh `029b056b...df3`, kamera `state = "stopped"`).
- **Artefak tersimpan**: `scripts/eval_det001_layer2a.py`, `PROJECT_BRAIN/benchmarks/det001_layer2a/{sample_manifest.json, det001_layer2a_raw.csv, det001_layer2a_summary.json, eval.log}`.
- **Hasil Agregat 150 Gambar (604 GT valid; hasil CPU 2t FP32 dan OpenVINO GPU FP32 100% identik)**:
  - **`IoU ≥ 0,50`**: `TP = 459`, `FP = 17`, `FN = 145` (`ignored = 0`) → **Precision = `0,9643`**, **Recall = `0,7599`**, **F1 = `0,8500`**, **Mean IoU = `0,8160`**, **Median IoU = `0,8410`**.
  - **`IoU ≥ 0,75`**: `TP = 352`, `FP = 124`, `FN = 252` (`ignored = 0`) → **Precision = `0,7395`**, **Recall = `0,5828`**, **F1 = `0,6519`**, **Mean IoU = `0,8600`**, **Median IoU = `0,8656`**.
- **Hasil Per Skenario (`IoU ≥ 0,50`, identik pada CPU FP32 & GPU FP32)**:
  - `S2_single_frontal_clean` (30 GT): `TP=30, FP=0, FN=0` → **Precision `1,0000`, Recall `1,0000`, F1 `1,0000`, Mean IoU `0,8635`**, Median `0,8753`.
  - `S3_illumination_extreme` (98 GT): `TP=79, FP=5, FN=19` → **Precision `0,9405`, Recall `0,8061`, F1 `0,8681`, Mean IoU `0,8317`**, Median `0,8637`.
  - `S4_small_faces` (85 GT): `TP=69, FP=2, FN=16` → **Precision `0,9718`, Recall `0,8118`, F1 `0,8846`, Mean IoU `0,8240`**, Median `0,8516`.
  - `S5_occlusion_and_pose` (113 GT): `TP=81, FP=3, FN=32` → **Precision `0,9643`, Recall `0,7168`, F1 `0,8223`, Mean IoU `0,7950`**, Median `0,8147`.
  - `S6_multi_face` (278 GT): `TP=200, FP=7, FN=78` → **Precision `0,9662`, Recall `0,7194`, F1 `0,8247`, Mean IoU `0,8084`**, Median `0,8327`.
- **Konsistensi `ONNX Runtime CPU 2t FP32` vs `OpenVINO GPU FP32` pada 150 gambar nyata identik**:
  - `exact_face_count_match = 150/150 (100,0%)`; `ΔPrecision = 0,0`, `ΔRecall = 0,0`, `ΔF1 = 0,0`.
  - 476 pasangan kotak deteksi cocok: **Mean Box-to-Box IoU = `0,999999`** (min `0,999987`), **`max(|Δconf|) = 0,000002` (`2e-6`)**.
- **Seluruh 7 gerbang rekayasa Lapis 2A**: **PASS (`True`)**. Batas operasional terdokumentasi jujur: Recall menurun pada oklusi/pose ekstrem (`71,68%`) dan multi-wajah padat (`71,94%`) dengan `input=640` & `conf=0.4`, serta domain uji adalah WIDER FACE `val` (bukan ruangan pesantren langsung). Menunggu ACC pengguna untuk penutupan `DET-001` sebelum memulai Tahap 3 (Deep SORT).

## Finalisasi `DET-001` Lapis 1 (`FINAL / PASS`) & Persiapan Lapis 2A (`WIDER FACE val` — Menunggu ACC)
- **ACC Final `DET-001` Lapis 1**: ditetapkan **`FINAL / PASS`** dalam cakupan pengujian negatif sintetis (30 gambar deterministik 1080p lintas 6 kategori, `0` FP pada CPU FP32 maupun OpenVINO GPU FP32, konsistensi count `100%`, `allclose(1e-4) = 100%`, `max_prob_diff = 0,0`; `Precision`/`Recall`/`F1`/`IoU` tetap `UNDEFINED`). Tidak menyimpulkan akurasi deteksi positif; **`DET-001` tetap `OPEN`**.
- **Persiapan Lapis 2A (Audit & Rancangan — Belum Diunduh / Belum Dijalankan)**:
  - **Sumber dataset terpilih**: **WIDER FACE — Official Validation Split (`val`)** (CUHK, Yang et al., CVPR 2016; `http://shuoyang1213.me/WIDERFACE/`). Total split `val`: **3.226 gambar / 39.697 wajah beranotasi**; ukuran unduhan **~350 MB** (`WIDER_val.zip` ~346 MB + `wider_face_split.zip` ~3,5 MB); disimpan lokal di luar Git (`work/eval_datasets/widerface_val/`).
  - **Lisensi**: **CC BY-NC-ND 4.0** (penggunaan penelitian non-komersial, read-only lokal, tidak di-commit ke Git).
  - **Pemisahan dari data latih**: split `val` terpisah dari split `train` (12.880 gambar) yang dipakai melatih `yolov8n-face-lindevs.onnx`, dengan catatan jujur bahwa domain gambar sama dan split `val` berpotensi dipakai penerbit saat pemilihan checkpoint.
  - **Sampling terstratifikasi deterministik (`seed = 20261208`)**: **150 gambar** (5 skenario positif × 30 gambar unik: `S2_single_frontal_clean`, `S3_illumination_extreme`, `S4_small_faces`, `S5_occlusion_and_pose`, `S6_multi_face`; anotasi `invalid=1` dipisahkan).
  - **Metrik & gerbang ditetapkan sebelum uji**: TP/FP/FN, Precision, Recall, F1, Mean & Median IoU (`IoU ≥ 0,50` + sensitivitas `0,75`) per skenario, serta konsistensi CPU FP32 vs GPU FP32 (`exact count ≥ 99%`, `ΔP/R/F1 ≤ 0,005`, `box IoU ≥ 0,99`, `max|Δconf| ≤ 1e-3`). Menunggu ACC pengguna sebelum unduh & eksekusi Lapis 2A.

## Evaluasi `DET-001` Lapis 1 — Suite Negatif Sintetis Nonbiometrik (**Lapis 1 `PASS`**; `DET-001` tetap **`OPEN`**)
- **Lingkungan & variabel terkunci**: dijalankan pada `work/openvino-bench-venv` (`.venv` utama tetap utuh `029b056b...df3`, kamera `state = "stopped"`, server default `onnxruntime_cpu`). Model `yolov8n-face-lindevs.onnx`, input `640`, `conf = 0.4`, `nms_iou = 0.45`, resolusi `1920 × 1080`, `seed = 20261208`.
- **Artefak tersimpan**: `scripts/eval_det001_layer1.py`, `PROJECT_BRAIN/benchmarks/det001_layer1/{det001_layer1_raw.csv, det001_layer1_summary.json, eval.log}`.
- **Cakupan suite**: **30 gambar negatif deterministik** (semua ground truth = `0` wajah) lintas **6 kategori** (5 varian/kategori): `blank_solid`, `lighting_extremes`, `lighting_gradients`, `geometric_patterns` (termasuk oval warna kulit sebagai *stress test*), `background_textures_noise`, `contrast_variations`.
- **Hasil agregat (ONNX Runtime CPU 2t FP32 vs OpenVINO GPU FP32 pada input identik)**:
  - **Total False Positive**: CPU = **`0`**, GPU = **`0`** (`0,0%` gambar dengan FP; `0,0` FP/gambar).
  - **Konsistensi jumlah deteksi CPU vs GPU**: **`100,0%`** (30/30 identik).
  - **Konsistensi numerik tensor `[1,5,8400]`**: `allclose(rtol=1e-4, atol=1e-4) = 100,0%` (30/30), `max_abs_diff_coord = 0,010193 px`, **`max_abs_diff_prob = 0,0`** (lintas 252.000 anchor).
  - **Status per kategori**: seluruh 6/6 kategori **`PASS`**.
  - **Metrik tidak terdefinisi (dicatat eksplisit, bukan 100%)**: `Precision`, `Recall`, `F1-score`, dan `Mean IoU` = **`UNDEFINED`** karena seluruh ground truth kosong.
- **Status `DET-001`**: **TETAP TERBUKA (`OPEN`)** — Lapis 1 hanya memverifikasi kekebalan terhadap *false positive* sintetis dan konsistensi CPU vs GPU; evaluasi deteksi positif beranotasi (Lapis 2) belum dimulai dan menunggu ACC pengguna.

## Keputusan Final Tahap 2B (`FINAL / PASS`) & Persiapan Rancangan Evaluasi `DET-001` (Tanpa Perubahan Kode)
- **ACC Final Tahap 2B & `PERF-003`**: ditetapkan **`FINAL / PASS`** dalam cakupan benchmark performa runtime live (`lab-telemetry-v2.csv` s.d. `(6).csv`, 3-vs-3 selang-seling, jendela 60 detik pasca-10 detik warmup).
- **Konfigurasi resmi terkunci**:
  - Default resmi & fallback: **`ONNX Runtime CPU 2 threads FP32`** (`intra_op=2`, `inter_op=1`).
  - Backend akselerasi opsional terverifikasi: **`OpenVINO GPU FP32`** (`['GPU.0']`, `15,2896 AI FPS` / `2,98×`, mean `51,74 ms`, CPU `154,31%` / `−39,70%`, RAM `303,30 MiB` / `+99,68 MiB`, `0` fallback).
  - Environment `.venv` utama (`029b056b...df3`) dan `work/openvino-bench-venv` dipertahankan terpisah. Model `yolov8n-face-lindevs.onnx`, input `640`, threshold `0.4`/`0.45`, dan kamera `1920 × 1080` tidak diubah. Kamera diverifikasi `state = "stopped"`, server dikembalikan ke default resmi `onnxruntime_cpu`.
- **Persiapan `DET-001`**: rancangan evaluasi kualitas deteksi anonim disusun tanpa perubahan kode dan tanpa data hasil fiktif (mencakup ground truth jumlah & bounding box, variasi pencahayaan/ukuran/oklusi/area kosong, TP/FP/FN, Precision/Recall/F1/IoU, serta konsistensi keluaran CPU FP32 vs GPU FP32 pada input identik). Menunggu ACC pengguna sebelum implementasi skrip evaluasi atau eksperimen. **Tahap 3 (Deep SORT) ditahan sampai `DET-001` selesai & ACC.**

## Finalisasi Benchmark Live Tahap 2B.2 — Interleaved 3-vs-3 `ONNX Runtime CPU 2t FP32` vs `OpenVINO GPU FP32` (`PASS` untuk performa runtime; `DET-001` tetap OPEN)
- **Lingkungan & integritas**: seluruh 7 file CSV v2 (`lab-telemetry-v2.csv` s.d. `(6).csv`) dijalankan pada server eksperimental terisolasi `work/openvino-bench-venv` (`.venv` utama tetap utuh `029b056b...df3`, kamera terverifikasi `state = "stopped"`). Validasi independen seluruh 7 file: **26 kolom valid**, **0 non-finite**, timestamp strictly increasing, `read_ms + processing_ms == loop_ms` (`max_err = 0.0`), seluruh frame `1920 × 1080`, `fallback_active = False` 100%, `0` gap preview >300 ms.
- **Monitoring CPU (`lab-telemetry-v2.csv`, SHA-256 `eedeac2b...02345`, 1.098 baris, 68,88 s)**: jendela 58,84 s pasca-10 s warmup → preview **15,8744 FPS** (0 gap >300 ms), CPU mean **68,21%**, RAM mean **186,70 MiB**, `detection_ms = 0`, `tracking_ms = 0`.
- **Perbandingan Simetris Selang-Seling 3-vs-3 Putaran (jendela seragam 60 detik setelah 10 detik warmup, urutan `CPU R1 -> GPU R1 -> GPU R2 -> CPU R2 -> CPU R3 -> GPU R3`)**:
  - **CPU 2t FP32** (`(1), (4), (5)`, pooled n=2.859 baris, 179,785 s, `sum delta ai_inference_count = 921`):
    - R1 `(1)` `ac035975...31801`: AI **4,9515 FPS** (297), `det_uniq` mean 200,91 / P95 324,49 ms, CPU 241,61%, RAM 181,76 MiB.
    - R2 `(4)` `ce2826a6...a0f0f`: AI **5,1592 FPS** (309), `det_uniq` mean 193,00 / P95 234,08 ms, CPU 263,06%, RAM 245,16 MiB.
    - R3 `(5)` `9baf1ed2...47204`: AI **5,2579 FPS** (315), `det_uniq` mean 189,33 / P95 225,31 ms, CPU 262,99%, RAM 183,74 MiB.
    - **Pooled CPU**: AI **5,1228 FPS** | preview **15,8857 FPS** (0 gap >300 ms) | `det_uniq` mean **194,30 ms** / P95 **245,75 ms** (`det_row` mean 201,25 / P95 275,33 ms) | CPU **255,91%** | RAM **203,62 MiB** | efisiensi **2,002 AI FPS/core**.
  - **OpenVINO GPU FP32** (`(2), (3), (6)`, pooled n=2.852 baris, 179,860 s, `sum delta ai_inference_count = 2.750`, `['GPU.0']`, `FP32`, `fallback = False`):
    - R1 `(2)` `8002be0f...5336d`: AI **14,3414 FPS** (860), `det_uniq` mean 57,35 / P95 118,62 ms, CPU 144,13%, RAM 335,06 MiB.
    - R2 `(3)` `cf1d5a51...e44ad`: AI **15,6803 FPS** (940), `det_uniq` mean 48,99 / P95 56,25 ms, CPU 161,58%, RAM 262,99 MiB.
    - R3 `(6)` `9887a165...5faa5`: AI **15,8475 FPS** (950), `det_uniq` mean 49,52 / P95 58,94 ms, CPU 157,12%, RAM 312,12 MiB.
    - **Pooled GPU**: AI **15,2896 FPS** (**2,98×**, +198,46%) | preview **15,8401 FPS** (0 gap >300 ms) | `det_uniq` mean **51,74 ms** (**−73,37%**) / P95 **68,00 ms** (**−72,33%**) (`det_row` mean 54,46 / P95 93,07 ms) | CPU **154,31%** (**−39,70%** / −101,60 pp) | RAM **303,30 MiB** (**+99,68 MiB**) | efisiensi **9,908 AI FPS/core** (**4,95×**).
- **Keterbatasan & batas klaim**: seluruh 6 sesi `lab_active` memiliki `face_count = 0` (uji performa latar konsisten); ini memvalidasi **performa runtime live**, bukan akurasi deteksi wajah (`DET-001` tetap terbuka).

## Persiapan Server Eksperimental Terisolasi (ACC Pilihan 1 — `work/openvino-bench-venv`) — **PASS (Siap Uji Manual; Webcam Live `NOT TESTED`)**
- **Perlindungan `.venv` utama**: dependency minimum (`fastapi 0.165.2`, `uvicorn 0.56.0`, `deep-sort-realtime 1.3.2`, `pytest 9.2.0`, `httpx 0.29.0`) dipasang hanya di `work/openvino-bench-venv`. `pip check` bersih (`No broken requirements found`). Hash `pip freeze` `.venv` utama terverifikasi **100% identik** (`029b056b58c8c4b7f63daffda9b1a4cc52019ae5cb748e8b756f5fa668735df3`). Daftar sebelum/sesudah disimpan di `PROJECT_BRAIN/benchmarks/stage2b2/{ov_venv_before.txt, ov_venv_after.txt, ov_server_install.log}`.
- **Automated regression tests di `work/openvino-bench-venv` (`PROJECT_BRAIN/stage2b2-ov-venv-tests.xml`)**: **22 passed, 1 warning in 22.91s** (exit code 0); `node --check`: **PASS** (exit code 0). Mencakup verifikasi live switch `openvino_gpu_fp32` (`GPU.0`, `FP32`, `fallback_active=False`), seluruh 5 skenario fallback, CSV v1 & v2 + counter `ai_inference_count`, Monitoring 0% AI, start/stop, dan pelepasan resource.
- **Validasi server eksperimental live (`127.0.0.1:8765`, PID tunggal `13832`, kamera tidak dinyalakan)**:
  - Default startup: `state=stopped`, `actual_backend=onnxruntime_cpu`, `execution_device=CPU`, `actual_precision=FP32`, `threads=2`, `fallback_active=False`.
  - Uji `POST /api/backend` → `openvino_gpu_fp32`: `actual_backend=openvino_gpu_fp32`, `execution_device=['GPU.0']`, `actual_precision=FP32`, `fallback_active=False`, `compile_ms=1919.9 ms`.
  - Uji `POST /api/backend` → `onnxruntime_cpu`: kembali ke baseline default, `state=stopped`.
- **Status**: Siap untuk benchmark webcam live terstruktur (3 putaran selang-seling CPU vs GPU, 90 s/putaran, 10 s warmup, jeda 30 s, CSV v2) setelah ACC pengguna. `DET-001` tetap terbuka; Tahap 3 belum dimulai; GPU belum ditetapkan permanen.

## Tahap 2B.2 — Integrasi Eksperimental Opsional `OpenVINO GPU FP32` (`PARTIAL`: automated & isolated smoke PASS; uji webcam live `NOT TESTED`)
- **Backup & integritas**: salinan rollback pra-ubah disimpan di `PROJECT_BRAIN/benchmarks/stage2b2/backup_before_stage2b2/`. `.venv` utama tidak diubah sama sekali (`pip freeze` SHA-256 tetap `029b056b...df3`); model `yolov8n-face-lindevs.onnx` (SHA-256 `8d0bfb0c...c414`), input `640`, threshold `0.4`/`0.45`, resolusi `1080p`, Dual-Mode, dan target preview `20 FPS` tetap terkunci.
- **Perubahan kode**: `cv_lab/vision.py` (backend opsional `onnxruntime_cpu` default & `openvino_gpu_fp32` lazy-load, verifikasi presisi FP32 tanpa silent FP16, verifikasi device GPU, RAM guard ≥350 MiB, `close()` pelepas resource, fallback eksplisit ke `onnxruntime_cpu`), `cv_lab/engine.py` (`set_backend`, pelepasan runtime lama sebelum load baru, fallback pada error inferensi GPU, telemetry v2 + `ai_inference_count`), `cv_lab/api.py` (`POST /api/backend`, `GET /api/benchmark.csv?schema=v1|v2`), `cv_lab/static/index.html` (selector backend, status fallback & device/presisi aktual, tautan CSV v1 & v2).
- **Automated regression tests di `.venv` utama (`PROJECT_BRAIN/stage2b2-tests.xml`)**: **22 passed, 1 warning in 11.34s** (exit code 0) — seluruh **18 tes lama** lulus utuh tanpa melemahkan assertion + **4 suite tes baru** (`test_default_backend_is_onnxruntime_cpu_and_invalid_rejected`, `test_openvino_fallback_all_failure_modes` [OpenVINO tidak ada, RAM kurang, GPU tidak terdeteksi, compile gagal, silent FP16 ditolak], `test_api_backend_switch_and_versioned_csv_v2`, `test_runtime_gpu_inference_error_releases_camera_and_falls_back`). `node --check` pada `index.html`: **PASS** (exit code 0).
- **Real OpenVINO GPU FP32 integration smoke di `work/openvino-bench-venv`**: **PASS** — `FaceDetector('models/detector.json', backend='openvino_gpu_fp32')` aktif nyata pada `execution_device = ['GPU.0']`, `actual_precision = FP32`, `fallback_active = False`, `compile_ms = 2745.1 ms`, `blank_dets = 0`, `rss_loaded = 275.31 MiB` → `rss_after_close = 211.13 MiB` (−64,18 MiB dilepas saat `close()`).
- **Catatan dependency untuk uji webcam live**: `.venv` utama sengaja **belum** dipasang `openvino` sesuai aturan Bagian C (mengajukan ACC sebelum mengubah dependency utama). Jika dijalankan dari `.venv` utama saat ini, memilih `openvino_gpu_fp32` akan secara eksplisit fallback ke `onnxruntime_cpu`. Pengujian webcam live `OpenVINO GPU FP32` menunggu ACC Anda untuk memilih antara memasang `openvino==2026.5.0` ke `.venv` utama atau menjalankan server uji dari venv terisolasi.
- **Status**: `PARTIAL` (uji webcam live `NOT TESTED`, `DET-001` tetap terbuka, Tahap 3 belum dimulai, belum finalisasi runtime).

## Tahap 2B.1 — Verifikasi OpenVINO GPU FP32 vs FP16 & Investigasi `PERF-003` (`PASS` untuk verifikasi terisolasi; Tahap 2B tetap `PARTIAL`, server utama BELUM diubah)
- **Isolasi & integritas**: dijalankan di `work/openvino-bench-venv` dengan **subproses bersih terpisah** per `(konfigurasi, putaran)` agar `rss_mb` tidak tercampur antar-runtime. Kamera terverifikasi `state = "stopped"`, `.venv` utama tidak berubah (`SHA-256 029b056b...df3`), model dibaca read-only (`SHA-256 8d0bfb0c...c414`).
- **Artefak tersimpan terpisah** (`PROJECT_BRAIN/benchmarks/stage2b1/`): `scripts/benchmark_openvino_gpu_precision.py`, `stage2b1_raw.csv` (450 baris), `stage2b1_summary.json`, `stage2b1_numeric_investigation.json`, `benchmark.log`.
- **Investigasi `PERF-003` (channel koordinat `0..3` vs probabilitas `4`, input sintetis deterministik 1920×1080)**:
  - **`ov_gpu_f16` (`<Type: 'float16'>`)**: selisih maksimum **`28,641548`** terkonfirmasi berasal dari **channel koordinat (`h`, anchor #6516: ref `85,0790` vs `56,4375`)** pada anchor *background* (`prob = 0.0`). Namun drift tetap luas: koordinat MAE `0,3076 px` / P95 `1,260 px` / P99 `3,747 px` (`6,55%` elemen >1 px), probabilitas MAE `0,000100` / max `0,002661` (anchor #2303: `0,078577` vs `0,081238`); `allclose(1e-3) = False`.
  - **`ov_gpu_f32` (`<Type: 'float32'>`, terverifikasi tanpa fallback ke FP16)**: **`overall_max_abs_error = 0,000977`**, **`overall_mae = 0,000012`**, **`allclose(1e-4) = True` & `allclose(1e-3) = True`** di seluruh tensor! Channel koordinat MAE `0,000015 px` / max `0,000977 px` (`0%` >0,1 px); channel probabilitas MAE `0,0` / max `~1e-6` (`0,076648` vs `0,076649`). *Catatan: konsistensi sintetis bukan validasi akurasi wajah.*
- **Perbandingan performa & RAM terisolasi (3 putaran × 50 iterasi = 150 sampel/konfigurasi; 0 error)**:
  - **`ort_cpu_2t` (Ref FP32)**: compile cold 335,9 / warm 208,6 ms | `total_ms` mean **137,26** / med 130,20 / P95 **170,67** / std 29,29 (`inf` 130,42 ms) → **7,29 FPS** | CPU proses 183,4% (sistem 56,1%) | efisiensi 3,97 FPS/core | **RSS terisolasi 143,75 MiB**.
  - **`ov_gpu_f16` (`GPU.0` FP16)**: compile cold 3.157,9 (cached dari 2B; cold awal 16.840,4 ms) / warm 2.054,5 ms | `total_ms` mean **26,50** / med 26,06 / P95 **32,99** / std 3,44 (`inf` 19,15 ms) → **37,73 FPS** (5,18×) | CPU proses 102,3% (sistem 50,3%) | efisiensi 36,88 FPS/core | **RSS terisolasi 255,99 MiB** (+112,2 MiB).
  - **`ov_gpu_f32` (`GPU.0` FP32 — Kandidat Terbaik)**: compile cold **16.923,7 ms** / warm **2.261,7 ms** | `total_ms` mean **37,21** / med 36,54 / P95 **41,71** / std **2,44** (`inf` **30,14 ms**) → **26,88 FPS** (**3,69×** vs `ort_cpu_2t`) | CPU proses **101,0%** (sistem 48,2%, hemat −82,4 pp) | efisiensi **26,62 FPS/core** (6,70×) | **RSS terisolasi 297,48 MiB** (+153,7 MiB, maks 314,0 MiB; sisa RAM sistem stabil 0,75–1,04 GB).
- **Status**: Kandidat rekomendasi = **`OpenVINO GPU FP32`**, namun **belum diintegrasikan ke server** menunggu ACC pengguna. `DET-001` tetap terbuka; Tahap 3 belum dimulai.

## Tahap 2B — Benchmark Runtime OpenVINO Terisolasi (`PASS` untuk benchmark offline terisolasi; server utama BELUM diubah)
- **Isolasi & perlindungan baseline**:
  - Venv terpisah dibuat di `work/openvino-bench-venv` (di luar `.venv` utama); hash `pip freeze` `.venv` utama sebelum dan sesudah identik (`029b056b58c8c4b7f63daffda9b1a4cc52019ae5cb748e8b756f5fa668735df3`). Kamera tetap `state = "stopped"`, server resmi tetap `ONNX Runtime CPUExecutionProvider` `2 threads`.
  - Paket terpasang di venv terisolasi (`PROJECT_BRAIN/benchmarks/stage2b/requirements-stage2b.txt`): `openvino 2026.5.0`, `onnxruntime 1.32.0`, `opencv-python 5.1.0.95`, `numpy 2.4.6`, `psutil 7.2.2`, `protobuf 7.36.2`. Perangkat OpenVINO terdeteksi: `['CPU', 'GPU']`.
  - Model dibaca *read-only*: `models/yolov8n-face-lindevs.onnx` (SHA-256 terverifikasi `8d0bfb0c...c414`). Input sintetis nonbiometrik sama dengan Tahap 2A (`1920 × 1080`, `seed = 20261208`).
  - Artefak tersimpan di `PROJECT_BRAIN/benchmarks/stage2b/`: `stage2b_raw.csv` (600 baris), `stage2b_summary.json`, `requirements-stage2b.txt`, `install.log`, `benchmark.log`, skrip `scripts/benchmark_openvino.py`.
- **Hasil agregat 3 putaran berurutan tervariasi (10 warmup + 50 iterasi = 150 sampel/konfigurasi; 0 error)**:
  - **`ort_cpu_2t` (Referensi resmi — FP32, `intra=2, inter=1`)**: compile mean 77,7 ms | `total_ms` mean **140,78** / med 136,61 / P95 **182,51** / std 25,69 (`inf` 133,43 ms) → **7,10 FPS** | CPU proses 190,1% (sistem 58,8%) | Efisiensi **3,74 FPS/core** | `max_abs_diff = 0.0` (`allclose_1e4 = True`).
  - **`ov_cpu_2t` (OpenVINO CPU — `float32`, 2 threads)**: compile mean 491,4 ms | `total_ms` mean **162,18** / med 158,60 / P95 **201,10** / std 28,04 (`inf` 155,61 ms) → **6,17 FPS** (−13,2% lebih lambat vs `ort_cpu_2t`) | CPU proses 184,0% (sistem 60,6%) | Efisiensi **3,35 FPS/core** | `max_abs_diff = 0.002319` (`allclose_1e4 = True`).
  - **`ov_cpu_4t` (OpenVINO CPU — `float32`, 4 threads)**: compile mean 374,1 ms | `total_ms` mean **105,86** / med 100,78 / P95 **135,48** / std 24,04 (`inf` 98,17 ms) → **9,45 FPS** (+33,0% vs `ort_cpu_2t`) | CPU proses 328,6% (sistem 74,4%) | Efisiensi **2,88 FPS/core** | `max_abs_diff = 0.002319` (`allclose_1e4 = True`).
  - **`ov_gpu` (OpenVINO `GPU.0` Intel UHD — default `float16`)**: *cold first compile* probe **16.840,4 ms (~16,8 s)**, compile ulang ter-cache mean **724,4 ms** | `total_ms` mean **25,58** / med 25,25 / P95 **29,14** / std **1,90** (`inf` **18,95 ms**) → **39,09 FPS** (**5,50×** vs `ort_cpu_2t`) | CPU proses **105,9%** (sistem 49,1%) | Efisiensi **36,90 FPS/core** (**9,88×** vs `ort_cpu_2t`) | RAM sistem tersedia stabil ~0,75 GB | **Peringatan konsistensi numerik**: `max_abs_diff = 28.64`, `allclose_1e4 = False`, `allclose_1e3 = False` pada tensor mentah `[1,5,8400]` (presisi `float16` default GPU; `detections_count = 0` sama pada frame noise sintetis, bukan bukti akurasi wajah).
- **Catatan RAM proses (`rss_mb`)**: seluruh konfigurasi berjalan dalam 1 proses benchmark yang memuat `onnxruntime` + `openvino` sekaligus (`rss_mb` 322–373 MiB); ini bukan RSS server terpisah.
- **Kesimpulan sementara (menunggu ACC)**: `ov_cpu_2t` lebih lambat dari baseline; `ov_cpu_4t` lebih cepat (+33%) tapi kurang efisien CPU; **`ov_gpu` menunjukkan potensi lompatan performa ekstrem (5,5× lebih cepat, P95 29 ms, CPU 106%), namun belum boleh langsung diadopsi** sebelum verifikasi presisi `float16` vs `float32` (terkait `max_abs_diff = 28.64`) dan uji deteksi nyata.

## Finalisasi Tahap 2A (`FINAL / PASS` — ACC Final Pengguna) & Audit Awal Tahap 2B (Read-Only)
- **Keputusan ACC Final Tahap 2A**: Pengguna menetapkan konfigurasi resmi: **`intra_op_num_threads = 2`**, **`inter_op_num_threads = 1`**, `CPUExecutionProvider`, `yolov8n-face-lindevs.onnx` (SHA-256 `8d0bfb0c...c414`), `input_size = 640`, `conf = 0.4`, `nms_iou = 0.45`, resolusi kamera `1920 × 1080`, Decoupled Preview + MJPEG. Tidak perlu perubahan kode karena server sudah pada `2 threads` (`state = "stopped"`).
- **Ringkasan angka resmi Tahap 2A (jendela simetris 70 detik pasca-10 detik warmup, 3 putaran `2t` `(12)–(14)` vs 3 putaran `4t` `(9)–(11)`)**:
  - `2 threads` pooled: mean inferensi unik **189,00 ms**, P95 **256,56 ms**, est. AI **5,0671 FPS**, preview backend **15,9258 FPS** (0 gap >300 ms), CPU mean **244,47%**, RAM mean **189,97 MiB**.
  - Keunggulan efisiensi `2t` vs `4t`: menghemat **~42,29% CPU** (`244,47%` vs `423,61%`), **1,68×** lebih efisien (`2,073` vs `1,236` AI FPS/core), P95 lebih rendah (`256,56` vs `281,71 ms`), dan variasi antar-putaran lebih kecil.
- **Keterbatasan yang dicatat permanen**: estimasi inferensi unik berbasis perubahan `detection_ms` (bukan counter event AI di CSV), variasi antar-putaran nyata (tidak semua putaran individual mencapai ≥ 5 FPS — Putaran 2: 4,95 FPS, Putaran 3: 4,91 FPS), urutan pengujian berurutan bukan selang-seling, dan **tidak ada klaim validasi akurasi deteksi** (`DET-001` tetap terbuka).
- **Audit Awal Tahap 2B (Read-Only, tanpa instalasi/perubahan kode)**:
  - Hardware: `Intel Core i3-N305` (8 physical / 8 logical cores), iGPU `Intel(R) UHD Graphics` (driver `31.0.101.5081`), RAM total **7,68 GB** (tersedia **0,69 GB** saat audit — ketat!), disk `C:` tersedia **33,87 GB**.
  - Software `.venv`: Windows `10.0.26300` AMD64, Python `3.11.9`, `onnxruntime 1.32.0` (`['AzureExecutionProvider', 'CPUExecutionProvider']`), `numpy 2.4.6`, `opencv-python 4.14.0.94`, `protobuf 7.36.2`.
  - Ketersediaan OpenVINO: **BELUM terpasang** (`openvino`: tidak ada, `onnxruntime-openvino`: tidak ada).
  - Model `yolov8n-face-lindevs.onnx`: static FP32 `[1,3,640,640]` → `[1,5,8400]` (export PyTorch/Ultralytics), secara format kompatibel dengan OpenVINO Runtime.
  - Risiko dependency & baseline: memasang `onnxruntime-openvino` di `.venv` utama akan menimpa namespace `onnxruntime==1.32.0` dan berisiko konflik dengan `numpy 2.4.6`/`protobuf 7.36.2`; kompilasi OpenVINO (terutama iGPU) juga berisiko menekan RAM sistem (sisa 0,69 GB). Karena itu benchmark Tahap 2B **wajib dilakukan pada venv terisolasi terpisah** (menunggu ACC pengguna; belum dimulai).

## Evaluasi Akhir Benchmark Simetris 3-vs-3 Putaran Tahap 2A (`2t` vs `4t`, jendela seragam 70 detik setelah 10 detik warmup) — Menunggu ACC Final
- **Keamanan kamera**: Diverifikasi `state = "stopped"`, `threads = 2`, `error = null`. Tidak ada perubahan kode, konfigurasi, model, threshold, atau resolusi.
- **Validasi independen 3 CSV terbaru (`2 threads`, read-only)**: seluruhnya valid (18 kolom, 0 non-finite, timestamp strictly increasing, `read_ms + processing_ms == loop_ms` dengan `max_err = 0.0`, seluruh frame `1920 × 1080`, 100% murni `lab_active`, `threads = 2`, `0` gap preview >300 ms):
  - `lab-telemetry (12).csv` (`SHA-256 a7b1736b...67f268`, 1.503 baris, 94,87 s): jendela 70 s (1.118 baris, 69,94 s) → preview **15,9706 FPS**, `det_row` mean 180,84 / P95 214,52 ms, **inferensi unik** (n=374, **5,3474 FPS**) mean **180,30** / med 176,45 / P95 **212,76 ms**, CPU **252,20%**, RAM **191,15 MiB**.
  - `lab-telemetry (13).csv` (`SHA-256 ffb6f14c...8e6db6`, 1.403 baris, 88,50 s): jendela 70 s (1.112 baris, 69,92 s) → preview **15,8905 FPS**, `det_row` mean 199,06 / P95 310,76 ms, **inferensi unik** (n=346, **4,9488 FPS**) mean **192,50** / med 180,81 / P95 **241,60 ms**, CPU **237,44%**, RAM **195,76 MiB**.
  - `lab-telemetry (14).csv` (`SHA-256 15773cbe...51ac83`, 1.335 baris, 84,46 s): jendela 70 s (1.114 baris, 69,93 s) → preview **15,9165 FPS**, `det_row` mean 203,83 / P95 368,24 ms, **inferensi unik** (n=343, **4,9051 FPS**) mean **194,95** / med 175,60 / P95 **303,15 ms**, CPU **243,73%**, RAM **183,01 MiB**.
- **Irisan simetris 70 detik (setelah 10 detik warmup, tanpa segmen Monitoring/transisi) pada 3 CSV `4 threads` (`(9), (10), (11)`)**:
  - `(9)` (1.117 baris, 69,94 s): preview **15,9577 FPS**, `det_uniq` (n=410, **5,8626 FPS**) mean **159,21** / P95 **176,85 ms**, CPU **460,39%**, RAM **202,82 MiB**.
  - `(10)` (1.116 baris, 69,94 s): preview **15,9417 FPS**, `det_uniq` (n=344, **4,9183 FPS**) mean **193,04** / P95 **306,74 ms**, CPU **408,23%**, RAM **181,07 MiB**.
  - `(11)` (1.114 baris, 69,95 s): preview **15,9118 FPS**, `det_uniq` (n=345, **4,9322 FPS**) mean **193,05** / P95 **307,44 ms**, CPU **402,15%**, RAM **183,31 MiB**.
- **Perbandingan Simetris Pooled 3-vs-3 Putaran (`2t`: n=3.344 baris / 209,79 s / 1.063 unik vs `4t`: n=3.347 baris / 209,83 s / 1.099 unik)**:
  - Preview backend FPS: `2t` **15,9258** vs `4t` **15,9371 FPS** (+0,07%; keduanya 0 gap >300 ms, interval P95 69,98 vs 71,44 ms).
  - Latensi inferensi unik mean / median: `2t` **189,00 / 177,62 ms** vs `4t` **180,42 / 165,60 ms** (`4t` hanya −4,54% mean).
  - Latensi inferensi unik **P95**: `2t` **256,56 ms** vs `4t` **281,71 ms** (`2t` lebih rendah / lebih stabil **−8,93%** pada ekor P95).
  - Estimasi AI FPS: `2t` **5,0671** vs `4t` **5,2377 FPS** (`4t` hanya +3,37%; keduanya ≥ 5 FPS).
  - **CPU proses mean / P95**: `2t` **244,47% / 372,0%** vs `4t` **423,61% / 598,4%** (`4t` lebih boros **+73,28%** / **+179,15 pp**).
  - **RAM proses mean**: `2t` **189,97 MiB** vs `4t` **189,08 MiB** (−0,47%, setara).
  - **Efisiensi komputasi**: `2t` **2,073 AI FPS per 100% core** vs `4t` **1,236 AI FPS per 100% core** (`2t` 1,68× lebih efisien).
  - **Konsistensi antar-putaran (std mean unik)**: `2t` **7,85 ms** (0,24 FPS) vs `4t` **19,53 ms** (0,54 FPS).
- **Rekomendasi berbasis bukti (belum permanen, menunggu ACC)**: pertahankan **`intra_op_num_threads = 2`, `inter_op_num_threads = 1`** karena mencapai target `< 200 ms` (189,0 ms) & `≥ 5 FPS` (5,07 FPS), memiliki P95 lebih rendah (256,6 vs 281,7 ms), jauh lebih hemat CPU (−179,2 pp), dan menyisakan headroom lebih besar untuk Tahap 3 (Deep SORT). `DET-001` tetap terbuka; Tahap 2B belum dimulai.

## Persiapan Benchmark Pembanding Simetris Tahap 2A (`2 threads` sementara — ACC Opsi A)
- **Checkpoint kandidat 4 threads**: disimpan di `PROJECT_BRAIN/benchmarks/stage2a/candidate_4threads_checkpoint.json`.
- **Perubahan sementara**: `cv_lab/vision.py` (`FaceDetector.__init__`) dikembalikan sementara ke `intra_op_num_threads = 2` dengan `inter_op_num_threads = 1` tetap. Seluruh variabel lain (model YOLOv8n-face, input 640, threshold 0.4/0.45, 1080p, CPUExecutionProvider, Dual-Mode, Decoupled Preview, MJPEG, 20 FPS target, 18 kolom CSV) tidak diubah.
- **Automated regression tests (`PROJECT_BRAIN/stage2a-2t-sym-tests.xml`)**: **18 passed, 1 warning in 7.45s** (exit code 0); `node --check`: **PASS** (exit code 0).
- **Server lokal**: direstart aman pada PID `13764` (`127.0.0.1:8765`, satu proses, `state = "stopped"`, `models.yolov8 = READY`, `detector_details.threads = 2`).
- **Benchmark live 3 putaran `2 threads`**: **NOT TESTED** — menunggu pengujian manual pengguna (3 putaran × 90 detik, 10 detik warmup, jeda 30 detik).

## Evaluasi Akhir Benchmark Live Tahap 2A — Kandidat `4 threads` (`lab-telemetry (8)–(11).csv`) — **ACC PARSIAL (Belum Permanen)**
- **Keamanan kamera**: Diverifikasi `state = "stopped"`, `threads = 4`, `error = null`. Tidak ada perubahan kode, model, resolusi (1080p), atau threshold.
- **Validasi independen 4 CSV (read-only)**: seluruh 4 file valid (18 kolom, 0 non-finite, timestamp strictly increasing, `read_ms + processing_ms == loop_ms` dengan `max_err = 0.0`, seluruh frame `1920 × 1080`, `0` gap preview >300 ms di dalam segmen mode).
  - **Monitoring `4t` — `lab-telemetry (8).csv`** (SHA-256 `419bf516...c86`, 1.800 baris, 112,760 s): **15,9543 FPS** (0 gap >300 ms), interval mean 62,679 / P95 72,294 ms, CPU mean **101,203%**, RAM mean **141,965 MiB**, `detection_ms = 0`, `tracking_ms = 0`, `face_count` kosong 1.800/1.800. Tidak ada regresi vs baseline Monitoring 2t (`(6)`: 15,9824 FPS, CPU 101,69%, RAM 145,11 MiB).
  - **Lab aktif `4t` — Putaran 1 (`lab-telemetry (9).csv`, SHA-256 `e93693d8...3ba`)**: memuat 37 baris transisi awal `monitoring` + **1.619 baris `lab_active`** (101,359 s, `face_count=1` semua). Statistik murni `lab_active`: preview **15,9631 FPS** (0 gap >300 ms; 1 gap 436,5 ms terjadi saat transisi mode), `det_row` mean 166,153 / P95 196,612 ms, **inferensi unik** (n=580, est. **5,7222 FPS**) mean **163,131** / med 158,181 / P95 **184,806 ms**, CPU mean 452,623%, RAM mean 200,863 MiB.
  - **Lab aktif `4t` — Putaran 2 (`lab-telemetry (10).csv`, SHA-256 `61485b21...693`)**: 1.371 baris `lab_active` (85,947 s, `face_count=1` semua), preview **15,9401 FPS** (0 gap >300 ms), `det_row` mean 204,169 / P95 351,126 ms, **inferensi unik** (n=420, est. **4,8867 FPS**) mean **194,101** / med 170,378 / P95 **328,916 ms**, CPU mean 402,974%, RAM mean 184,433 MiB.
  - **Lab aktif `4t` — Putaran 3 (`lab-telemetry (11).csv`, SHA-256 `cab1ec65...acc`)**: 1.303 baris `lab_active` (81,769 s, `face_count`: `1` 1.300, `0` 3), preview **15,9228 FPS** (0 gap >300 ms), `det_row` mean 203,873 / P95 352,523 ms, **inferensi unik** (n=405, est. **4,9530 FPS**) mean **191,595** / med 169,429 / P95 **307,441 ms**, CPU mean 403,120%, RAM mean 187,374 MiB.
- **Agregat 3 Putaran `lab_active` (`4t`, murni `lab_active`)**:
  - **Rata-rata tak berbobot (rata-rata 3 putaran)**: preview **15,9420 FPS**, `det_row` mean 191,399 ms, `det_unique` mean **182,942 ms**, est. AI **5,1873 FPS**, CPU mean 419,572%, RAM mean 190,890 MiB.
  - **Rata-rata berbobot sampel / Pooled** (n=4.293 baris, 269,075 s, n_unik=1.405): preview **15,9435 FPS** (interval mean 62,721 / P95 71,626 ms, 0 gap >300 ms), `det_row` mean 189,743 / P95 323,815 ms, **`det_unique` mean 180,594 / med 165,520 / P95 284,950 ms**, est. AI **5,2216 FPS**, CPU mean **421,742%** (P95 598,4%), RAM mean **191,522 MiB** (P95 240,91 MiB).
- **Perbandingan terhadap Baseline Live `2t` (`lab-telemetry (7).csv`, 1 putaran, 95,75 s)**:
  - Preview FPS: `15,9690` → `15,9435 FPS` (−0,16%, tetap stabil ~16 FPS tanpa gap >300 ms).
  - Latensi inferensi unik mean: `281,942` → **`180,594 ms`** (**−35,95%**); est. AI FPS: `3,4048` → **`5,2216 FPS`** (**+53,36%**).
  - Biaya sumber daya: CPU proses mean `283,337%` → **`421,742%`** (**+48,85%** / **+138,40 pp**); RAM mean `182,676` → **`191,522 MiB`** (**+4,84%** / **+8,85 MiB**).
- **Keterbatasan metodologis**:
  1. Estimasi inferensi unik berbasis perubahan `detection_ms` di CSV (bukan counter `ai_frames` per baris) berpotensi sedikit *undercount* bila dua inferensi beruntun selesai sebelum 1 siklus preview (~62,5 ms) atau memiliki durasi identik; selain itu, rata-rata per baris preview mengalami *length-biased sampling* (+9–12 ms lebih tinggi dari rata-rata inferensi unik).
  2. Variasi antar-putaran (Putaran 1: 163,1 ms / 5,72 FPS / CPU 453% vs Putaran 2–3: ~192–194 ms / ~4,89–4,95 FPS / CPU 403%) teramati nyata, namun penyebab pastinya tidak dapat diklaim karena clock CPU, suhu, dan beban proses latar OS tidak terekam.
  3. Baseline live `2t` baru 1 putaran pada jendela waktu lebih awal, sedangkan `4t` 3 putaran; perbandingan simetris memerlukan 3 putaran `2t` bila ingin pembuktian ketat.
- **Status**: **ACC PARSIAL** (belum permanen). `DET-001` tetap terbuka; Tahap 2B belum dimulai.

## Tahap 2A (Kandidat 4 Threads) — Penerapan Uji & Automated Regression (`PARTIAL`: automated PASS; uji webcam live `NOT TESTED`)
- **Persiapan & baseline sistem sebelum perubahan**: kamera terverifikasi `state = "stopped"`, CPU sistem `45,0%`, RAM sistem terpakai `6,89 / 7,68 GB` (`89,7%`, tersedia `0,79 GB`). Validasi ulang `stage2a_raw.csv` (600 baris, 0 non-finite) dan `stage2a_summary.json` (4 konfigurasi `1,2,4,6`) PASS. Backup konfigurasi baseline 2 threads disimpan di `PROJECT_BRAIN/benchmarks/stage2a/baseline_2threads_backup.json`.
- **Perubahan tunggal** (`cv_lab/vision.py`, `FaceDetector.__init__`): `intra_op_num_threads` diubah dari `2` → `4` dengan `inter_op_num_threads = 1` eksplisit dan `info['threads'] = 4`. Model YOLOv8n-face, input 640, threshold (`0.4`/`0.45`), resolusi 1080p, `CPUExecutionProvider`, Dual-Mode, Decoupled Preview, MJPEG, dan `AnonymousTracker` tidak diubah.
- **Automated regression tests (`PROJECT_BRAIN/stage2a-4t-tests.xml`)**: **18 passed, 1 warning** (exit code 0); tidak ada test yang dihapus/dilemahkan (hanya assertion `detector_threads` pada `test_real_model_telemetry_zero_faces_and_params` disesuaikan dari `2` ke `4`). Mencakup verifikasi `/api/status`, `/api/mode`, `/api/preview.mjpg`, `/api/camera/start`, `/api/camera/stop`, Monitoring 0% AI, serta pelepasan kedua worker dan kamera.
- **JavaScript syntax check (`node --check`)**: **PASS** (exit code 0).
- **Benchmark webcam terkontrol (2 threads vs 4 threads)**: **NOT TESTED** — menunggu pengujian fisik oleh pengguna dan ACC akhir sebelum finalisasi konfigurasi permanen. `DET-001` tetap terbuka.

## Tahap 2A — Benchmark Terkontrol Offline ONNX Runtime CPU Threading (`PASS` untuk benchmark offline; konfigurasi server BELUM diubah)
- **Lingkungan & hardware aktual**: `Intel(R) Core(TM) i3-N305` (8 physical cores, 8 logical processors), RAM total 7,68 GB (tersedia ~0,79–0,82 GB saat uji), Windows 10/11 (`10.0.26300`), Python `3.11.9`, ONNX Runtime `1.32.0`, providers `['AzureExecutionProvider', 'CPUExecutionProvider']`. Sensor suhu CPU tidak tersedia melalui `psutil` pada Windows. Kamera terverifikasi `state = "stopped"` sebelum benchmark.
- **Variabel dikunci**: `models/yolov8n-face-lindevs.onnx` (SHA-256 `8d0bfb0c3383c5bd7a78dd24ef79a21e2aa456619b6ab5e53867092d1c7dc414`), `input_size=640`, `conf=0.4`, `iou=0.45`, `CPUExecutionProvider`, `inter_op_num_threads=1`, frame sintetis nonbiometrik deterministik `1920×1080` (`seed=20261208`).
- **Protokol**: Skrip terpisah `scripts/benchmark_ort_threads.py`, 3 putaran dengan urutan bervariasi (`[1,2,4,6]`, `[6,4,2,1]`, `[2,6,1,4]`), masing-masing 10 warmup + 50 iterasi pengukuran = **150 sampel per konfigurasi** (600 baris mentah). Bukti tersimpan di `PROJECT_BRAIN/benchmarks/stage2a/stage2a_raw.csv` dan `stage2a_summary.json`.
- **Ringkasan hasil agregat (n = 150 per konfigurasi)**:
  - **1 thread**: `total_ms` mean 479,076 | med 480,700 | P95 556,048 | min 307,571 | max 650,950 | std 55,985 (`pre` 12,234 / `inf` 466,238 / `post` 0,605 ms) → **2,0874 FPS** | CPU mean 91,09% (P95 100,1%) | RAM mean 161,88 MiB.
  - **2 threads (baseline saat ini)**: `total_ms` mean 221,067 | med 222,641 | P95 276,566 | min 153,361 | max 398,984 | std 39,498 (`pre` 10,794 / `inf` 209,724 / `post` 0,549 ms) → **4,5235 FPS** | CPU mean 184,97% (P95 213,3%) | RAM mean 162,67 MiB.
  - **4 threads**: `total_ms` mean **138,425** | med 148,827 | P95 **182,763** | min 86,145 | max 217,721 | std 30,953 (`pre` 10,210 / `inf` 127,664 / `post` 0,551 ms) → **7,2241 FPS** (**+59,70%** vs 2t; latensi **−37,38%**) | CPU mean 366,89% (P95 448,8%) | RAM mean 160,92 MiB.
  - **6 threads**: `total_ms` mean **107,579** | med 108,910 | P95 **152,534** | min 63,028 | max 321,618 | std 30,384 (`pre` 9,825 / `inf` 97,279 / `post` 0,476 ms) → **9,2955 FPS** (**+105,49%** vs 2t; latensi **−51,34%**) | CPU mean 529,44% (P95 677,4%) | RAM mean 163,12 MiB.
- **Konsistensi numerik**: `max_abs_diff = 0.0` dan `allclose(rtol=1e-4, atol=1e-4) = True` pada seluruh 600 sampel terhadap referensi 2 threads (`detections_count = 0` pada frame noise sintetis). Konsistensi sintetis **bukan** bukti akurasi deteksi wajah.
- **Rekomendasi kandidat (belum diadopsi, menunggu ACC)**: **`intra_op_num_threads = 4`** karena memenuhi target `< 200 ms` (mean 138,4 ms, P95 182,8 ms) dan `≥ 5 FPS` (7,22 FPS) dengan RAM netral dan menyisakan ~4 core untuk preview 16–20 FPS + browser + OS, sedangkan 6 threads mengonsumsi P95 677% CPU dan menunjukkan spike maksimum lebih tinggi (321,6 ms).

## Finalisasi Optimasi 1 — Validasi `lab-telemetry (4)–(7).csv` & ACC Performa Preview (`PERF-002` PASS; `DET-001` OPEN)
- **Keputusan pengguna**: **ACC Optimasi 1** untuk performa preview dan fungsi kamera setelah pengujian ulang pada frontend terbaru pasca Hard Refresh (`Ctrl+F5`), dengan seluruh 28 checklist pengujian manual diselesaikan. Masalah tampilan UI lama pada sesi `(4)–(5)` disebabkan cache browser dan teratasi setelah Hard Refresh.
- **Keamanan kamera**: Diverifikasi pada `/api/status` live bahwa `state = "stopped"` dan `error = null`.
- **Bukti pra-Hard-Refresh (disimpan utuh, read-only)**:
  - `lab-telemetry (4).csv` (SHA-256 `e42d07f7c93e2ae44cf3715ef7b09968bf54efd86f5be4c71f23474f3816bd13`, 1.551 baris `monitoring`, 97,105 s, 1920×1080, 0 non-finite, `sum_err=0.0`): 15,9621 FPS, CPU mean 104,094%, RAM mean 131,105 MiB, `detection_ms=0`, `tracking_ms=0`.
  - `lab-telemetry (5).csv` (SHA-256 `6cd3cf09818d8f7aa0343b77bab1238fece563ce22d842fd2f28ca325a089001`, 624 baris `lab_active`, 38,964 s, 1920×1080, 0 non-finite, `sum_err=0.0`): 15,9891 FPS, CPU mean 266,719%, RAM mean 191,659 MiB, `detection_ms` mean 291,036 ms, `face_count` (`1`: 618, `0`: 6).
- **Bukti final pasca-Hard-Refresh (validasi independen, read-only)**:
  - **Monitoring — `lab-telemetry (6).csv`** (SHA-256 `c7719088f5f78f4c7bb65a887a53be59fce945f8baa93d0bdebbdea228b21263`; screenshot `Screenshot 2026-12-08 145502.webp`):
    - 936 baris `monitoring`, durasi 58,502 s, 1920×1080, 18 kolom valid, 0 non-finite, `read_ms + processing_ms == loop_ms` (`max_err=0.0`), `face_count` & parameter detektor kosong pada 936/936 baris, `detection_ms=0`, `tracking_ms=0`.
    - FPS publikasi backend: **15,9824 FPS** | FPS browser (screenshot): **17,2 FPS** | 0 gap >300 ms.
    - Interval (ms): mean 62,569 | median 62,356 | P95 82,576 | min 19,258 | max 204,888.
    - `read_ms`: mean 10,284 | P95 31,194; `processing_ms`: mean 8,742 | P95 16,914; `loop_ms`: mean 19,026 | P95 47,228.
    - CPU proses: mean **101,689%** | median 99,200% | P95 199,500%; RAM: mean **145,106 MiB** | median 131,438 | P95 259,668.
  - **Lab aktif — `lab-telemetry (7).csv`** (SHA-256 `c91ce66d8041f6d3f72a2c64da055f922f8a31fbbfcac99bbac3cf0038974bab`; screenshot `Screenshot 2026-12-08 145744.webp`):
    - 1.530 baris `lab_active`, durasi 95,748 s, 1920×1080, 18 kolom valid, 0 non-finite, `read_ms + processing_ms == loop_ms` (`max_err=0.0`), parameter detektor konsisten (`yolov8n-face-lindevs`, `CPUExecutionProvider`, `640`, `2`, `0.4`, `0.45`).
    - FPS publikasi backend: **15,9690 FPS** | FPS browser (screenshot): **16,3 FPS** | Inferensi AI (screenshot): **3,2 FPS** (estimasi CSV: 326 pembaruan = 3,405 Hz) | 0 gap >300 ms, 0 gap >500 ms.
    - Interval (ms): mean 62,621 | median 62,634 | P95 73,655 | min 21,508 | max 162,369.
    - `read_ms`: mean 5,912 | P95 14,475; `detection_ms` (paralel): mean **283,731** | median 284,611 | P95 **341,800** | min 138,566 | max 454,268; `tracking_ms`: 0,0.
    - `processing_ms` (khusus preview): mean 8,967 | P95 13,567; `loop_ms` (khusus preview): mean 14,878 | P95 26,169.
    - CPU proses: mean **283,337%** | median 277,200% | P95 403,200%; RAM: mean **182,676 MiB** | median 183,293 | P95 244,752.
    - Distribusi `face_count`: `1` (1.435 baris), `0` (95 baris) — dicatat sebagai observasi output detektor saja, **bukan akurasi AI**.
- **Perbandingan terhadap Baseline `lab-telemetry (2).csv`**:
  - **Monitoring** (`(2)` → `(6)`): FPS publikasi `4,9015` → **15,9824 FPS** (**+226,07%**, **3,26×**); interval mean `204,02` → `62,57 ms` (**−69,33%**), P95 `221,32` → `82,58 ms` (**−62,69%**); CPU mean `75,27%` → `101,69%` (+35,09% / +26,42 pp); RAM mean `129,51` → `145,11 MiB` (+12,04% / +15,59 MiB).
  - **Lab aktif** (`(2)` → `(7)`): FPS publikasi `3,1637` → **15,9690 FPS** (**+404,76%**, **5,05×**); interval mean `316,09` → `62,62 ms` (**−80,19%**), P95 `375,52` → `73,66 ms` (**−80,39%**), gap >300 ms `502` → **`0`**; `detection_ms` mean `290,40` → `283,73 ms` (−2,30%); CPU mean `248,46%` → `283,34%` (+14,04% / +34,88 pp); RAM mean `164,51` → `182,68 MiB` (+11,04% / +18,17 MiB).
- **Efisiensi Dual-Mode Processing (`(6)` Monitoring vs `(7)` Lab aktif)**:
  - Pada kelancaran preview yang setara (~16 FPS backend / 16–17 FPS browser), mode `monitoring` menghemat **−64,11% CPU proses** (`101,69%` vs `283,34%`, hemat 181,65 pp) dan **−20,57% RAM** (`145,11` vs `182,68 MiB`, hemat 37,57 MiB) dengan 0 ms inferensi AI.
- **Status batas klaim**: `PERF-002` **PASS / FINAL** dalam cakupan performa preview & fungsi kamera. `DET-001` tetap **TERBUKA** (distribusi `face_count` bukan metrik akurasi penelitian). Tahap 2 belum dimulai.

## Validasi Fisik Optimasi 1 — `lab-telemetry (3).csv` vs Baseline `lab-telemetry (2).csv` (14:20:28–14:22:20 WIB) — ACC PARSIAL (`PARTIAL`)
- **Konfirmasi & ACC fungsional pengguna**:
  - Kamera lebih halus dibandingkan sebelumnya: **PASS (ACC pengguna)**.
  - Kotak hijau tampil dengan baik: **PASS (ACC pengguna)**.
  - Kamera berhasil dihentikan dan lampu kamera mati: **PASS (ACC pengguna)**.
- **Sumber read-only**: `C:/Users/MAHTUM/Downloads/lab-telemetry (3).csv`; SHA-256 `d38666932c8706eb3b7be9dc633770ddd111e2b4765c0d5303a03f9c6ba35499`. Baseline `lab-telemetry (2).csv` dipertahankan utuh.
- **Validasi integritas**: 1.800 baris (penuh ring buffer `maxlen=1800`), durasi 112,655 detik; 18 kolom cocok; 0 nilai non-finite; timestamp strictly increasing; `read_ms + processing_ms == loop_ms` tepat di semua baris (error maks `0.0`); seluruh frame `1920×1080`.
- **Segmen mode**: seluruh **1.800 baris adalah `lab_active`** (`0` baris `monitoring`, karena pada ~16 FPS ring buffer 1.800 sampel hanya menampung ~112,7 detik terakhir). Parameter detektor konsisten di seluruh baris (`yolov8n-face-lindevs`, `CPUExecutionProvider`, `640`, `2`, `0.4`, `0.45`). Distribusi `face_count`: `1` pada 1.800/1.800 baris; estimasi pembaruan inferensi AI unik dari perubahan `detection_ms`: 364 pembaruan (~3,231 Hz).
- **Statistik Mode `lab_active` pasca-Optimasi 1 (n=1.800, 1.799 interval, FPS publikasi preview 15,9691 FPS, 7 gap >100 ms, 0 gap >300 ms, 0 gap >500 ms)**:
  - Interval sampel (ms): mean 62,621 | median 62,539 | P95 75,854 | min 20,148 | max 194,085
  - `read_ms`: mean 5,898 | median 4,618 | P95 14,216 | min 1,954 | max 51,607
  - `detection_ms` (worker AI paralel, diulang pada baris preview hingga inferensi berikutnya selesai): mean 299,914 | median 294,712 | P95 352,184 | min 203,315 | max 427,628
  - `tracking_ms`: seluruhnya 0,0
  - `processing_ms` (khusus alur preview: resize + overlay + JPEG): mean 10,276 | median 9,272 | P95 16,407 | min 5,172 | max 80,755
  - `loop_ms` (alur preview: `read_ms + processing_ms`): mean 16,174 | median 14,120 | P95 28,685 | min 8,319 | max 132,361
  - `process_cpu_percent`: mean 290,507% | median 277,200% | P95 403,200% | min 0,000% | max 1145,800%
  - `rss_mb`: mean 185,340 | median 184,102 | P95 189,746 | min 165,930 | max 195,559
- **Perbandingan `lab_active` (`lab-telemetry (3).csv` vs baseline `lab-telemetry (2).csv`)**:
  - FPS publikasi preview: `3,1637` → **`15,9691 FPS`** (**+404,76%**, **5,05×**).
  - Interval frame mean: `316,087` → **`62,621 ms`** (**−80,19%**); P95: `375,520` → **`75,854 ms`** (**−79,80%**); gap >300 ms: `502` → **`0`**; gap >500 ms: `2` → **`0`**.
  - `detection_ms` mean: `290,400` → **`299,914 ms`** (**+3,28%**); P95: `347,499` → **`352,184 ms`** (**+1,35%**) — kecepatan AI tetap ~300 ms (~3,2–3,7 Hz), tidak dipercepat oleh Optimasi 1.
  - `process_cpu_percent` mean: `248,460%` → **`290,507%`** (**+16,92%** / **+42,05 pp**); P95: `281,325%` → **`403,200%`** (**+43,32%**).
  - `rss_mb` mean: `164,511` → **`185,340 MiB`** (**+12,66%** / **+20,83 MiB**); P95: `165,357` → **`189,746 MiB`** (**+14,75%**).
- **Perbedaan definisi metrik (validitas ilmiah)**: sebelum Optimasi 1 (`lab-telemetry (2).csv`), `processing_ms` dan `loop_ms` mencakup `detection_ms` penuh karena sinkron 1-thread; sesudah Optimasi 1 (`lab-telemetry (3).csv`), `processing_ms` dan `loop_ms` hanya mengukur alur preview (resize+overlay+JPEG), sedangkan `detection_ms` berjalan konkuren pada thread AI terpisah. Angka `processing_ms` sebelum vs sesudah **tidak boleh** dibandingkan langsung sebagai percepatan AI.
- **Pengujian yang masih tertunda (`NOT TESTED`)**:
  - Benchmark CSV khusus mode **Monitoring** pasca-Optimasi 1 (tidak ada baris `monitoring` di `lab-telemetry (3).csv`).
  - Nilai terukur **Preview browser (FPS)** dari UI (tidak dicatat di CSV dan belum dilaporkan pengguna).
  - Uji visual 3 pose Tahap 1 (menghadap depan, menoleh kiri/kanan, keluar frame) dan konfirmasi **`DET-001`** (1× `face_count=2` & 16× `face_count=0`).

## Optimasi 1 — Decoupled Camera Preview & MJPEG Stream — PARTIAL (automated PASS; uji webcam fisik NOT TESTED)
- **Perubahan kode** (atas ACC pengguna, tanpa mengubah model YOLOv8n-face, resolusi 1080p, input 640, threshold, atau Dual-Mode):
  - `cv_lab/engine.py`: memisahkan loop kamera/preview (`_run`, target 20 FPS) dari worker AI asinkron (`_run_ai`, single latest-frame slot tanpa antrean frame lama). Mode `monitoring` tidak mengirim frame ke worker AI. Error inferensi menghentikan dan melepaskan kamera dengan aman. Menambah `ai_processed_frames`, `ai_throughput_fps`, `preview_target_fps` ke `/api/status`.
  - `cv_lab/api.py`: menambah `GET /api/preview.mjpg` (`multipart/x-mixed-replace; boundary=frame` dengan `Content-Length` per frame, `503` saat kamera berhenti); `GET /api/preview.jpg` tetap dipertahankan.
  - `cv_lab/static/index.html`: mengonsumsi `/api/preview.mjpg` via `fetch` `ReadableStream` + `createImageBitmap` → `<canvas>` (drop-stale bila ada frame lebih baru, pause saat tab tersembunyi), serta menampilkan **Preview browser (FPS)**, **Preview backend (FPS)**, dan **Inferensi AI (FPS)** secara terpisah.
- **Automated tests (`PROJECT_BRAIN/opt1-tests.xml`)**: **18 passed, 1 warning** (exit 0) — seluruh 16 tes sebelumnya tetap lulus + 2 tes regresi baru (`test_decoupled_preview_not_blocked_by_slow_ai` dengan `SlowDetector` 250 ms membuktikan preview tetap berjalan tanpa terblokir AI dan kedua thread berhenti bersih; `test_mjpeg_stream_endpoint_and_503_when_stopped`). `node --check` pada skrip `index.html`: **PASS** (exit 0).
- **Perbandingan fisik sebelum vs sesudah (terhadap baseline `lab-telemetry (2).csv`)**: **NOT TESTED** — menunggu pengujian webcam fisik oleh pengguna melalui browser. Target 15–20 FPS belum diklaim tercapai sebelum bukti uji nyata tersedia.

## Validasi Telemetry Tahap 1 & Audit Lag — `lab-telemetry (2).csv` (13:50:06–13:57:27 WIB) — PARTIAL
- **Sumber read-only**: `C:/Users/MAHTUM/Downloads/lab-telemetry (2).csv`; SHA-256 `d8e3462d57bd65f5b02dbf33a94a23a204aec352ff1f7e8e147e3c7d9d1719a0`. File sumber tidak diubah.
- **Validasi integritas**: 1.779 baris total, durasi total 440,700 detik; seluruh 18 kolom Tahap 1 hadir; 0 nilai non-finite; timestamp strictly increasing; `read_ms + processing_ms == loop_ms` tepat pada setiap baris (error maks `0.0`); seluruh frame `1920×1080`. Segmen: 1.087 baris `monitoring` (221,566 detik) dilanjutkan 692 baris `lab_active` (218,416 detik).
- **Validasi kolom baru Tahap 1**:
  - `monitoring` (1.087 baris): `face_count` kosong (`""`) pada 100% baris, seluruh 6 parameter detektor kosong (`""`), `detection_ms=0`, `tracking_ms=0`.
  - `lab_active` (692 baris): distribusi `face_count` = `1` (675 baris), `0` (16 baris), `2` (1 baris); parameter detektor konsisten di semua baris (`yolov8n-face-lindevs`, `CPUExecutionProvider`, `640`, `2`, `0.4`, `0.45`).
- **Ringkasan metrik Mode Monitoring (n=1.087, 1.086 interval, FPS publikasi terukur 4,9015 FPS, 0 gap >300 ms)**:
  - Interval sampel (ms): mean 204,021 | median 203,338 | P95 221,322 | min 137,970 | max 279,467
  - `read_ms`: mean 7,055 | median 5,834 | P95 14,908 | min 2,502 | max 76,899
  - `processing_ms` (resize + JPEG encode): mean 10,431 | median 8,597 | P95 21,291 | min 3,899 | max 50,656
  - `loop_ms`: mean 17,486 | median 14,609 | P95 35,287 | min 7,287 | max 86,267
  - `process_cpu_percent`: mean 75,273% | median 75,200% | P95 112,640% | min 17,700% | max 145,300%
  - `rss_mb`: mean 129,512 | median 133,949 | P95 136,617 | min 100,039 | max 198,793
- **Ringkasan metrik Mode Lab Aktif (n=692, 691 interval, FPS publikasi terukur 3,1637 FPS, 502 gap >300 ms, 2 gap >500 ms)**:
  - Interval sampel (ms): mean 316,087 | median 312,092 | P95 375,520 | min 200,160 | max 519,940
  - `read_ms`: mean 5,824 | median 5,344 | P95 10,164 | min 2,135 | max 22,534 (1,84% waktu loop)
  - `detection_ms`: mean 290,400 | median 285,622 | P95 347,499 | min 186,199 | max 496,559 (**91,88%** waktu loop)
  - `tracking_ms`: seluruhnya 0,0
  - `processing_ms`: mean 310,255 | median 305,729 | P95 369,567 | min 196,659 | max 525,429
  - Non-AI overhead (`processing_ms - detection_ms`): mean 19,854 | median 18,480 | P95 32,986 | min 4,260 | max 66,727 (6,28% waktu loop)
  - `loop_ms`: mean 316,079 | median 311,782 | P95 375,913 | min 200,559 | max 528,847
  - `process_cpu_percent`: mean 248,460% | median 250,000% | P95 281,325% | min 132,000% | max 305,500%
  - `rss_mb`: mean 164,511 | median 164,895 | P95 165,357 | min 139,297 | max 166,266
- **Temuan audit penyebab lag (berbasis bukti kode + CSV)**:
  1. Di `monitoring`, `loop_ms` hanya ~17,5 ms, tetapi dibatasi throttle backend `0,2 s` (`cv_lab/engine.py:180`) dan polling frontend `200 ms` (`cv_lab/static/index.html:63`) sehingga plafon preview ≤ 5 FPS.
  2. Di `lab_active`, arsitektur sinkron satu-thread membuat `detector.detect()` (mean 290,4 ms, 91,88% waktu loop) memblokir pembacaan dan encoding preview sehingga preview jatuh ke ~3,16 FPS.
  3. FPS preview aktual di browser tidak terukur di CSV, tetapi dibatasi oleh `min(FPS publikasi backend, 5 Hz polling frontend)`.
- **Laporan pengguna & status gerbang Tahap 1**: Pengguna mengonfirmasi kotak hijau muncul setelah menekan Terapkan mode dan melaporkan tampilan preview terasa lag/kurang halus. Pengujian terstruktur wajah depan vs menoleh vs keluar frame serta catatan *false positive/negative* (termasuk klarifikasi 1 baris `face_count=2` dan 16 baris `face_count=0`) belum dilaporkan. Status Tahap 1 tetap **PARTIAL** (bukan PASS).

## Tahap 1 — lengkapi bukti deteksi (telemetry `face_count` & parameter detektor) — PARTIAL (menunggu uji manual webcam)
- Audit baseline sebelum perubahan:
  - Server `127.0.0.1:8765` berjalan (PID 13988), `state: "stopped"`, `models.yolov8: READY`, `models.deep_sort: NOT LOADED`.
  - `.venv\Scripts\python.exe -m pip check`: `No broken requirements found.`
  - SHA-256 `models/yolov8n-face-lindevs.onnx` terverifikasi cocok: `8d0bfb0c3383c5bd7a78dd24ef79a21e2aa456619b6ab5e53867092d1c7dc414`.
  - Baseline pytest sebelum ubah kode: **14 passed, 1 warning in 16.00s** (exit 0).
- Perubahan kecil (`cv_lab/engine.py`): menambahkan 7 kolom telemetry di akhir sampel (`face_count`, `detector_name`, `detector_provider`, `detector_input_size`, `detector_threads`, `detector_confidence_threshold`, `detector_nms_iou_threshold`) tanpa mengubah 11 kolom sebelumnya dan tanpa menyimpan foto/bounding box/identitas. Pada mode `monitoring`, ketujuh kolom bernilai `None` (CSV kosong), sehingga tegas berbeda dari `lab_active` dengan `face_count=0`.
- Automated suite setelah perubahan (`tests/test_lab.py` + `tests/test_detector_model.py`, bukti `PROJECT_BRAIN/stage1-tests.xml`): **16 passed, 1 warning** (exit 0):
  - Sintetis (`test_telemetry_face_count_and_detector_params_csv`): PASS — memverifikasi `monitoring` menghasilkan `face_count=None`/CSV kosong, `lab_active` 0 wajah menghasilkan `face_count=0`/CSV `"0"`, `lab_active` 2 wajah menghasilkan `face_count=2` sesuai `observation.faces`, dan seluruh 18 kolom CSV valid.
  - Bobot nyata pada frame kosong (`test_real_model_telemetry_zero_faces_and_params`): PASS — `YOLOv8n-face` pada frame kosong 640x480 menghasilkan `face_count=0` dan mencatat parameter detektor aktual (`yolov8n-face-lindevs`, `CPUExecutionProvider`, `640`, `2`, `0.4`, `0.45`).
- Pengujian manual webcam Tahap 1 (wajah menghadap depan, menoleh, keluar frame, catatan false positive/negative, dan ekspor CSV nyata): **NOT TESTED** — menunggu pengujian fisik oleh pengguna. Tahap 1 belum dinyatakan selesai sebelum bukti manual tercatat.

## Konfirmasi visual pengguna setelah uji Lab aktif
Pengguna menyatakan: "iya tadi cuma wajah aku yang ada kotak hijaunya". Dicatat sebagai keberhasilan deteksi satu wajah menurut observasi pengguna, terpisah dari telemetry. Tidak cukup untuk precision/recall, evaluasi seluruh pose, kelompok, tracking atau akurasi penelitian. Handoff Antigravity dibuat atas permintaan pengguna dengan aturan satu tahap -> uji -> perbaiki -> dokumentasikan sebelum lanjut.

## Telemetry webcam Lab aktif dari pengguna — 13:22:21–13:24:50 WIB
Sumber read-only: C:/Users/MAHTUM/Downloads/lab-telemetry (1).csv; SHA-256 d7da6c7f48f22a785a9261fdc170d2c81741cb9c9926913cd18b7a89fbcdf745. 824 sampel lab_active selama 148.830524 detik; seluruh frame 1920x1080, seluruh nilai numerik finite, timestamp berurutan, read+processing=loop pada setiap baris.
Throughput publikasi teramati 823/148.830524 = 5.529780 FPS. Interval median170.996 ms, p95251.302 ms, maksimum316.121 ms. Lima gap >300 ms, nol gap >500 ms. Tidak ada bukti stall panjang di antara sampel ini, tetapi CSV tidak mencatat seluruh event reconnect atau frame sensor yang tidak terbaca.
Deteksi mean165.309 ms, p95229.479 ms, max301.151 ms; nonzero pada seluruh sampel. Tracking seluruhnya0. Processing mean176.900 ms, p95246.967 ms; loop mean180.740 ms. Deteksi sekitar91.46% waktu loop terukur (termasuk preprocess/ONNX/postprocess di dalam detector.detect), jadi kandidat utama optimasi. Tidak boleh menjumlahkan detection_ms dengan processing_ms karena detection termasuk processing.
CPU proses mean241.441%, mean berbobot interval tanpa sampel pertama242.446%; ukuran psutil setara sekitar2.42 logical CPU rata-rata, bukan241% kapasitas total laptop. RAM mean192.181 MiB, max275.727 MiB, awal271.855 MiB, akhir175.145 MiB. Tidak tampak kenaikan menetap dalam uji singkat; belum membuktikan bebas memory leak.
Perbandingan dengan baseline Monitoring sebelumnya: 4.9825 vs5.5298 FPS; CPU mean65.121 vs241.441%; RAM mean145.919 vs192.181 MiB. Monitoring sengaja throttle5 Hz, lab_active tidak; FPS lebih tinggi bukan bukti AI lebih ringan/lebih cepat. Sesi berbeda dan kondisi tidak dikontrol, bukan eksperimen kausal atau benchmark backend.
CSV membuktikan jalur deteksi dipanggil, tetapi tidak memuat face_count, confidence, bounding boxes, ground truth, browser FPS atau sensor-to-display delay. Deteksi wajah berhasil/akurasi dan kontinuitas bounding box belum dapat diverifikasi dari CSV ini. Langkah lanjutan yang relevan: validasi observasi visual dan instrumentasi jumlah deteksi, lalu benchmark backend/threads terkontrol dengan bobot dan resolusi tetap sebelum perubahan optimasi.

## Checkpoint 0.2 — YOLOv8-face nyata
- File ONNX release Lindevs 1.0.1 berhasil diunduh; SHA-256 cocok dengan publisher. Model metadata dan tensor kontrak diverifikasi sebelum load; hasil startup inference wajib finite.
- Automated suite: **14 passed, 1 warning in 6.69s**, exit 0. Bukti: detector-tests.xml. Tambahan test meliputi real-weight inference gambar kosong pada 3 resolusi, model load API tanpa membuka kamera, error load tetap terlihat, dan threshold invalid ditolak. Satu warning deprecation Starlette/httpx masih ada.
- Smoke pada environment .venv pengguna (Python 3.11.9, ONNX Runtime 1.32.0): screenshot yang sebelumnya dikirim pengguna menghasilkan satu deteksi confidence 0.877256, gambar kosong nol. Screenshot dibaca lokal di RAM, tidak disimpan ulang atau diunggah.
- 20 inference screenshot berulang: mean 146.317 ms, p95 151.596 ms, input model 640, CPUExecutionProvider, 2 threads. Ini microbenchmark satu gambar, bukan FPS webcam/akurasi. Bukti: detector-smoke.json.
- API server direstart untuk auto-load models/detector.json. Readiness model membedakan startup inference dengan accuracy NOT TESTED. Kamera dibiarkan berhenti untuk tindakan pengguna berikutnya.
- Python tests dan JavaScript syntax/simulated DOM PASS. Kelancaran UI di browser nyata sesudah perubahan ini belum diuji oleh agen.
- Deep SORT appearance model nyata, uji YOLO webcam live, pose/multi-person, precision/recall dan benchmark kedua mode: NOT TESTED. Catatan di bawah adalah checkpoint sebelumnya bila status bertentangan.

## Telemetry nyata dari pengguna — 13:06:24–13:08:35 WIB
Sumber read-only: C:/Users/MAHTUM/Downloads/lab-telemetry.csv. SHA-256: f61e74d33c7930940471d8d47875ef5e3f7eb9803d0571af78f2b55be19ac478. File sumber tidak diubah.
655 baris, semua monitoring, durasi timestamp pertama-terakhir 131.259479 detik. Seluruh frame 1920x1080; semua nilai numerik finite, timestamp berurutan naik. read_ms + processing_ms sama dengan loop_ms pada semua baris.
Throughput teramati = 654 interval / 131.259479 detik = 4.982497 FPS. Interval median 200.831 ms, p95 207.547 ms, maksimum 228.183 ms; tidak ada gap di atas 300 ms.
Read kamera mean 5.368 ms (maksimum 106.636 ms pada sampel pertama); processing mean 7.461 ms, p95 11.153 ms; loop mean 12.829 ms, p95 18.251 ms. Loop tidak memasukkan sleep throttle atau latensi sensor/browser.
CPU proses mean sampel 65.121%, mean dibobot interval dengan sampel pertama dikeluarkan 65.206%, maksimum 133%. Definisi psutil process CPU, bukan persentase total semua core. Tidak dapat menyimpulkan CPU sistem jenuh.
RSS mean 145.919 MiB, rentang 134.211–208.938 MiB, awal 206.992 MiB, akhir 134.262 MiB. Tidak terlihat pertumbuhan RAM menetap pada rekaman pendek; bukan bukti bebas memory leak.
detection_ms dan tracking_ms nol pada semua baris; ini baseline kamera/preview, bukan benchmark AI. Tidak tersedia metrik decoded/display FPS browser, umur frame sejak exposure, disconnect events atau ground truth deteksi.
Kesimpulan: laju publikasi frame konsisten dengan throttle monitoring 5 Hz. Data mendukung batas pembaruan sebagai penyebab gerakan patah-patah; tidak membuktikan penyebab semua delay yang dirasakan. Tidak mengubah konfigurasi berdasarkan satu rekaman atau mengklaim target 30 FPS lulus. Tahap berikut: validasi model deteksi wajah anonim dengan provenance/kontrak sesuai sebelum benchmark lab_active.

## Bukti pengguna dan perbaikan preview (checkpoint berikutnya)
Screenshot pengguna menunjukkan preview kamera nyata, state running, frame aktual 1920x1080, throughput sesi 4.7 FPS, processing p95 8.8 ms, CPU proses 61.6%, RAM 146.9 MiB. Ini satu observasi screenshot, bukan benchmark terkontrol atau bukti FPS sensor. Identitas/model webcam USB belum diverifikasi. Status model NOT LOADED.
Perbaikan UI: pengambilan JPEG dipisahkan dari polling status (hingga 5 Hz versus 1 Hz), tanpa antrean request, pause tab tersembunyi, blob URL dilepas. node --check PASS. Harness Node dengan DOM/fetch simulasi PASS untuk refresh independen, satu request berjalan, pause tab tersembunyi dan cleanup URL. Uji kelancaran browser/kamera sesudah patch: NOT TESTED. Bagian di bawah merupakan hasil checkpoint sebelumnya.

## Automated test
Perintah dari workspace: work/cv-venv/Scripts/python.exe -m pytest outputs/Pesantren_AI_Computer_Vision/tests -q -o faulthandler_timeout=20 --basetemp=work/pytest-final-01 --junitxml=outputs/Pesantren_AI_Computer_Vision/PROJECT_BRAIN/automated-tests.xml

Hasil aktual: **10 passed, 1 warning in 5.47s**. Exit code 0. Bukti mesin: automated-tests.xml.
Seluruh frame, bounding box, fitur, dan camera lifecycle input pada suite adalah sintetis. Algoritme Deep SORT yang dipanggil adalah library nyata, tetapi feature extractor ONNX dan webcam nyata tidak dipakai.

| Pemeriksaan | Hasil | Batas bukti |
|---|---|---|
| Letterbox, inverse coordinates, NMS | PASS | Koordinat sintetis |
| Kontrak output dan nilai nonfinite | PASS | Array sintetis |
| Kualitas deskriptif | PASS | Gambar konstan, tanpa pose/distance |
| Manifest checksum/license gate | PASS | File fixture, bukan bobot ONNX |
| Monitoring tanpa inferensi, stop release | PASS | FakeCapture |
| Transisi aktif ke monitoring | PASS | FakeDetector |
| Disconnect/reconnect | PASS | FakeCapture |
| Exception inferensi melepaskan kamera | PASS | Exception buatan |
| API guards, validation, preview, CSV | PASS | TestClient dan FakeCapture |
| Deep SORT continuity dan expiry | PASS | Library nyata, fitur sintetis |
| Python compileall | PASS | Syntax saja |
| JavaScript node --check | PASS | Syntax saja; bukan browser test |
| uv pip check | PASS | Semua dependency terpasang kompatibel menurut metadata |

Warning: Starlette TestClient menyatakan dukungan httpx deprecated dan menyarankan httpx2. Test masih lulus; migrasi dependency test belum dilakukan.

## Riwayat kegagalan lingkungan
Percobaan awal test dalam sandbox tertahan di socketpair asyncio sebelum API dijalankan; dua proses tersebut dihentikan. Retry dengan akses loopback memberi 9 passed/1 error karena ACL folder TEMP pada fixture. Basetemp dipindahkan ke work/pytest-final-01; run akhir 10 passed. Tidak mengklaim run awal lulus.

## Pengujian fisik/model/research
Webcam USB dan resolusi/FPS aktual: NOT TESTED.
YOLOv8-face bobot nyata dan akurasi deteksi: NOT TESTED.
MobileNet appearance ONNX untuk Deep SORT: NOT TESTED.
Tracking wajah nyata dan jumlah peserta 1/5/10/15/20: NOT TESTED.
Benchmark i3-N305, CPU/OpenVINO, memory soak, sensor-to-display latency: NOT TESTED.
UI dalam browser nyata: NOT TESTED.
Pose otomatis, oklusi, registrasi identitas dan ArcFace recognition: NOT IMPLEMENTED.
Tidak ada nilai accuracy/precision/recall/F1/FAR/FRR/FPS hardware yang dibuat-buat.

Status keseluruhan: PARTIAL. Prototipe belum memenuhi Definition of Done master prompt.
