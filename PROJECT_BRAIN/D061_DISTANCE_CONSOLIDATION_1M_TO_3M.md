# Laporan Konsolidasi Pengujian Jarak Fisik `CAM-004` s.d. `CAM-006` (`1,00 m` – `3,00 m`)

> [!NOTE]
> Laporan ini mengonsolidasikan hasil pengujian langsung kamera USB eksternal (`1920 × 1080 @ 30 FPS`) pada backend default **`ONNX Runtime CPU (2 threads, inter_op=1, FP32)`**, detektor **`YOLOv8n-face`** (`input=640`, `conf=0,4`, `nms_iou=0,45`), dan tracker **`Deep SORT spatial_temporal`** (`max_age=15, n_init=3, nn_budget=30, max_iou_distance=0,7`), menggunakan **satu subjek manusia sukarela** tanpa identifikasi biometrik, tanpa penyimpanan foto/video/embedding, dan tanpa mengubah konfigurasi maupun dependency proyek.

---

## 1. Metodologi Perbandingan Setara & Pemisahan Cakupan Observasi

1. **Jendela Telemetry Setara (`~30 detik` pasca-5 detik stabilisasi)**:
   - **`CAM-004` (`1,00 m`)**: diambil irisan setara **`29,9475 detik`** (`[5,0 .. 35,0 dtk]` relatif terhadap awal CSV `d061_cam004_1m_session2_20261218_154553.csv`), menghasilkan **`481` sampel telemetry CSV** dan **`153` inferensi AI unik** (`Δ counter = 152`). *(Sesi penuh CSV berdurasi `49,554 dtk` / `801` baris.)*
   - **`CAM-005` (`2,00 m`)**: seluruh berkas pasca-warmup berdurasi **`30,1918 detik`**, menghasilkan **`484` sampel telemetry CSV** dan **`160` inferensi AI unik** (`Δ counter = 159`).
   - **`CAM-006` (`3,00 m`)**: seluruh berkas pasca-warmup berdurasi **`29,9633 detik`**, menghasilkan **`481` sampel telemetry CSV** dan **`158` inferensi AI unik** (`Δ counter = 157`).
2. **Pemisahan Cakupan Observasi Kualitas Citra & Tracking (`4 Hz` `_obs.jsonl`)**:
   - Metrik kualitas citra (`face_width_px`, `face_height_px`, `frame_area_ratio`, `laplacian_variance`, `brightness_mean`, `detection_confidence`) dan `track_ids` dipisahkan pada bagian tersendiri karena **cakupan waktu observasi `_obs.jsonl` berbeda**:
     - **`CAM-004` (`1,00 m`)**: **`76` observasi** mencakup hanya **`19,7869 detik` terakhir** sesi (`08:45:53.062Z` – `08:46:12.849Z`), karena perekam mulai memantau di tengah sesi penuh `49,554 dtk`.
     - **`CAM-005` (`2,00 m`)**: **`113` observasi** mencakup penuh **`29,9308 detik`** jendela pengukuran (`08:53:16.406Z` – `08:53:46.337Z`).
     - **`CAM-006` (`3,00 m`)**: **`113` observasi** mencakup penuh **`29,7571 detik`** jendela pengukuran (`08:59:32.913Z` – `09:00:02.670Z`).
3. **Batas Klaim Ilmiah**: proporsi deteksi `100,0%` pada setiap sesi berlaku **khusus untuk satu sesi dan satu subjek uji masing-masing**, dan **tidak boleh disamakan dengan akurasi model keseluruhan** (`Precision/Recall` populasi nyata).

---

## 2. Tabel Perbandingan Metrik Performa Telemetry (Jendela Setara `~30 Detik`)

| Metrik Performa (`CPU 2t FP32`, `1080p`) | `CAM-004` (`1,00 m`, slice) | `CAM-005` (`2,00 m`, penuh) | `CAM-006` (`3,00 m`, penuh) |
|---|---:|---:|---:|
| Status Verifikasi & ACC | **`PASS & ACC`** | **`PASS & ACC`** | **`PASS & ACC`** |
| Durasi Jendela Telemetry | `29,9475 dtk` | `30,1918 dtk` | `29,9633 dtk` |
| Jumlah Sampel Telemetry CSV | `481` *(dari `801` penuh)* | `484` | `481` |
| Inferensi AI Unik / Δ Counter | `153` / `152` | `160` / `159` | `158` / `157` |
| **Preview Backend FPS** | **`16,0280 FPS`** | **`15,9977 FPS`** | **`16,0196 FPS`** |
| **AI Throughput FPS** | **`5,0755 FPS`** | **`5,2663 FPS`** | **`5,2397 FPS`** |
| Max Jeda Preview / Gap `> 300 ms` | `87,9998 ms` / `0` | `83,0169 ms` / `0` | `82,7479 ms` / `0` |
| Preview `processing_ms` (`mean` / `median` / `P95`) | `6,7422` / `6,0839` / `9,8321` | `6,7154` / `6,1815` / `10,1006` | `6,7551` / `6,4770` / `9,8632` |
| **Detection Latency (`mean` / `median` / `P95`)** | `193,0453` / `181,0485` / `258,4326 ms` | `185,6657` / `183,6116` / `217,9145 ms` | `187,6664` / `186,3371` / `221,7096 ms` |
| Detection Min – Max | `148,0535 – 412,1146 ms` | `147,5017 – 252,5231 ms` | `150,9921 – 239,9396 ms` |
| **Tracking Latency (`mean` / `median` / `P95` / `max`)** | `1,1954` / `0,9709` / `2,0701` / `5,8478 ms` | `1,1115` / `0,8780` / `2,0738` / `4,2120 ms` | `1,1647` / `0,9332` / `2,0869` / `6,9270 ms` |
| CPU Proses (`mean` / `max`) | `256,29%` / `504,00%` | `269,77%` / `531,90%` | `269,94%` / `565,20%` |
| RAM Proses `rss_mb` (`mean` / `max` binary MiB) | `159,72 MiB` / `237,15 MiB` | `171,44 MiB` / `232,13 MiB` | `172,18 MiB` / `233,61 MiB` |
| Proporsi CSV `face_count == 1` *(sesi tunggal)* | `481 / 481` (`100,0%`) | `484 / 484` (`100,0%`) | `481 / 481` (`100,0%`) |
| Error / Fallback / Buffer Wrap | `0` / `False` / N/A | `0` / `False` / `0` | `0` / `False` / `0` |

---

## 3. Tabel Terpisah Observasi Kualitas Citra, Ukuran Bounding Box, & Tracking (`4 Hz` JSONL)

> [!IMPORTANT]
> Kolom **`CAM-004` (`n = 76` obs, `19,7869 dtk` akhir sesi)** memiliki cakupan waktu lebih pendek daripada **`CAM-005` (`n = 113` obs, `29,9308 dtk`)** dan **`CAM-006` (`n = 113` obs, `29,7571 dtk`)**, sehingga nilai disajikan secara terpisah dari ringkasan telemetry `30 detik`.

| Metrik Observasi `4 Hz` (`1920×1080`) | `CAM-004` (`1,00 m`, **19,79 s akhir**) | `CAM-005` (`2,00 m`, **29,93 s penuh**) | `CAM-006` (`3,00 m`, **29,76 s penuh**) |
|---|---:|---:|---:|
| Jumlah Observasi / Terdeteksi | `76` / `76` (`100,0%` sub-sesi) | `113` / `113` (`100,0%` sesi) | `113` / `113` (`100,0%` sesi) |
| Track ID Anonim Teramati (`0` switch/dup) | `["1"]` (`76/76`) | `["2"]` (`113/113`) | `["3"]` (`113/113`) |
| **`face_width_px` (`mean` [`min–max`])** | **`250,0 px`** (`246–255`) | **`199,1 px`** (`184–209`) | **`124,9 px`** (`118–138`) |
| **`face_height_px` (`mean` [`min–max`])** | **`313,8 px`** (`306–321`) | **`254,6 px`** (`207–281`) | **`150,7 px`** (`138–169`) |
| Rasio Tinggi vs `1,00 m` *(observasional)* | `100,0%` | `81,1%` | `48,0%` |
| **`frame_area_ratio` (`mean` [`min–max`])** | **`3,78%`** (`3,65–3,92%`) | **`2,45%`** (`2,01–2,76%`) | **`0,91%`** (`0,79–1,12%`) |
| **`detection_confidence` (`mean` / `min` / `max`)** | **`0,8547`** / `0,8437` / `0,8860` | **`0,8490`** / `0,8317` / `0,8792` | **`0,8397`** / `0,8008` / `0,8679` |
| `laplacian_variance` (`mean` [`min–max`]) | `49,47` (`44,68–53,04`) | `47,57` (`35,06–67,55`) | `70,61` (`36,36–104,76`) |
| `brightness_mean` (`mean` [`min–max`]) | `119,86` (`118,15–121,85`) | `122,48` (`113,74–133,65`) | `104,34` (`98,19–110,46`) |
| `dark_fraction` max / `saturated_fraction` max | `0,0` / `0,0` | `0,0` / `0,0` | `0,0` / `0,0` |

---

## 4. Grafik Perbandingan (`PROJECT_BRAIN/benchmarks/d061/plots/`)

Seluruh grafik dihasilkan langsung dari berkas CSV dan JSONL mentah menggunakan skrip [plot_d061_distance_consolidation.py](file:///c:/Users/MAHTUM/Documents/Codex/2026-12-08/files-pasted-by-the-user-master/outputs/Pesantren_AI_Computer_Vision/scripts/plot_d061_distance_consolidation.py).

1. **Jarak terhadap Confidence Deteksi** (`62687f8540379e4bd006514eba1b827b6d9d3d66c8c078a080fe62e5c82328b4`):
   ![Jarak vs Confidence Deteksi](PROJECT_BRAIN/benchmarks/d061/plots/d061_dist_vs_confidence.png)
2. **Jarak terhadap Ukuran Bounding Box & Rasio Area** (`0e9c32790d8e6083a8e856ef5de73bc8fb4ced927fa3dc48eab1c832b9e46f42`):
   ![Jarak vs Ukuran Bounding Box](PROJECT_BRAIN/benchmarks/d061/plots/d061_dist_vs_bbox.png)
3. **Preview FPS & AI FPS (Jendela Setara `~30 Detik`)** (`4d2f43969a6814f8bec6f2b3c6e5b038a95410636d15aed59366c1740504259e`):
   ![Preview FPS vs AI FPS](PROJECT_BRAIN/benchmarks/d061/plots/d061_dist_vs_fps.png)
4. **Detection Latency & Tracking Latency** (`007ed2dcb84c5c9dca81b36e7f3ae723f5017dcf74c3bc8c69461a1ee5cd810b`):
   ![Detection vs Tracking Latency](PROJECT_BRAIN/benchmarks/d061/plots/d061_dist_vs_latency.png)
5. **Penggunaan CPU & RAM Proses** (`5029cce8cdb7048601bc0948960e5b88e271bed0d2e0e9f778a92954c0e274c3`):
   ![CPU vs RAM Proses](PROJECT_BRAIN/benchmarks/d061/plots/d061_dist_vs_cpu_ram.png)

---

## 5. Temuan Utama & Keterbatasan Penelitian

1. **Tren Penurunan Ukuran Wajah & Confidence Monotonik**: dari `1,00 m` ke `3,00 m`, mean tinggi wajah turun `313,8 → 254,6 → 150,7 px` (`3,78% → 2,45% → 0,91%` area frame `1080p`), dan mean `detection_confidence` turun perlahan namun masih tinggi jauh di atas ambang `0,40` (`0,8547 → 0,8490 → 0,8397`).
2. **Skala Bounding Box Non-Linear antara `2,00 m` vs `3,00 m`**: rasio tinggi terhadap `1,00 m` tercatat `81,1%` pada `2,00 m` dan `48,0%` pada `3,00 m` (vs proyeksi pinhole ideal `50,0%` dan `33,3%`). Audit `cv_lab/engine.py` memastikan **tidak ada *software zoom/crop*** sebelum *letterbox* `1920×1080 → 640×640`; variasi tersebut tidak dapat disimpulkan sebagai hubungan sebab-akibat tunggal dari `1` sesi per jarak (dapat dipengaruhi optik lensa/UVC *auto-framing* webcam, variasi posisi kepala, maupun titik ukur).
3. **Keterbatasan Cakupan & Generalisasi**:
   - Subjek hanya **`1` orang sukarela** per jarak pada `1` sesi per jarak di `1` ruangan (`backend = ONNX Runtime CPU 2t FP32`).
   - Observasi JSONL `CAM-004` hanya merekam `19,79 dtk` akhir sesi (`76` obs vs `113` obs pada `CAM-005` & `CAM-006`).
   - `thresholds` kualitas tetap `"NOT CALIBRATED"`, dan nilai `100%` deteksi/tracking per sesi **tidak** mewakili akurasi maupun tingkat *re-identification* sistem presensi sesungguhnya.
4. **Invarian Sistem & Tracking**: pada seluruh jarak `1–3 m`, pipeline Preview tetap stabil di **`~16,0 FPS`** (`0` gap `>300 ms`), tracking latency `P95` **`2,07–2,09 ms` (`≤ 10 ms`)**, `0` ID switch/duplikasi dalam observasi yang tersedia, serta `0` error maupun fallback.

---

## 6. Referensi Artefak Mentah & Checksum SHA-256

| Skenario | File | Ukuran | SHA-256 |
|---|---|---:|---|
| **`CAM-004` (1 m, utama)** | `PROJECT_BRAIN/benchmarks/d061/d061_cam004_1m_session2_20261218_154553.csv` | `226.773 B` | `e7a13ee7360c7c7392c7567e30b18c6cb8f2b4b5e9a664515bfd5e4e8dcfa7ff` |
| **`CAM-004` (1 m, obs `4 Hz`)** | `PROJECT_BRAIN/benchmarks/d061/d061_cam004_1m_session2_20261218_154553_obs.jsonl` | `55.436 B` | `96c95b4e30d9a87bf79e24b5996f702881dffc349518cfc488b0213ed04591f3` |
| **`CAM-004` (audit sesi awal)** | `PROJECT_BRAIN/benchmarks/d061/d061_cam004_1m_20261218_154058.csv` | `13.396 B` | *(tersimpan utuh beserta `_obs.jsonl` & `_meta.json` sebagai jejak audit)* |
| **`CAM-005` (2 m, CSV)** | `PROJECT_BRAIN/benchmarks/d061/d061_cam005_2m_20261218_155105.csv` | `137.235 B` | `2f571a601b2b8b3f0e354c7d79aa4ebcde3fca0db77613f7d18a858a2471d6ac` |
| **`CAM-005` (2 m, obs `4 Hz`)** | `PROJECT_BRAIN/benchmarks/d061/d061_cam005_2m_20261218_155105_obs.jsonl` | `98.719 B` | `92f674c91f95a04f3ee35bfb3343a8e0a7227557831acf58788c4198055b6be8` |
| **`CAM-005` (2 m, meta)** | `PROJECT_BRAIN/benchmarks/d061/d061_cam005_2m_20261218_155105_meta.json` | `1.149 B` | `488ce459cd3bb976183e460de76b0b7f824bf430a9ec207f77973ef70756da21` |
| **`CAM-006` (3 m, CSV)** | `PROJECT_BRAIN/benchmarks/d061/d061_cam006_3m_20261218_155745.csv` | `136.268 B` | `1eb11fd04f0671f6b29e2350421a8bd796d73740388a94d47a89695a08438a52` |
| **`CAM-006` (3 m, obs `4 Hz`)** | `PROJECT_BRAIN/benchmarks/d061/d061_cam006_3m_20261218_155745_obs.jsonl` | `98.703 B` | `bf0e420f9a7a6965d2d310f0f40710490c8c6e7df51ea63fbddaecb797162f6d` |
| **`CAM-006` (3 m, meta)** | `PROJECT_BRAIN/benchmarks/d061/d061_cam006_3m_20261218_155745_meta.json` | `1.149 B` | `03a74bc61c3e6b362f9f01446a0bda1dad6ad83d0ba035a46604649bbe11cd2f` |
