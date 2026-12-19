# Protokol Pengujian `CAM-007` — Stabilitas Deteksi Anonim (**`APPROVED & ACC`**)

> [!NOTE]
> **Status Protokol**: **`APPROVED & ACC`** (`D061`, 18 Desember 2026). Seluruh kriteria kelulusan **`K7-1` s.d. `K7-6` TERKUNCI** sebelum pengujian fisik dimulai dan **tidak boleh diubah** setelah melihat hasil. Pengujian berjalan bertahap per putaran (`R1` → ACC → `R2` → ACC → `R3` → ACC). Ruang lingkup tetap laboratorium deteksi anonim tanpa pengenalan identitas, tanpa penyimpanan foto/video/embedding wajah, dan tanpa perubahan model, threshold, parameter tracker, maupun dependency.

---

## 1. Tujuan Pengujian
Mengevaluasi kestabilan keluaran detektor wajah anonim (**`YOLOv8n-face`**, `input=640`, `conf=0,4`, `nms_iou=0,45`) secara kontinu melalui kamera USB eksternal nyata (`1920 × 1080 @ 30 FPS`, mode `lab_active`) menggunakan **target uji sintetis atau manekin berstruktur wajah manusia** dalam kondisi statis terkendali untuk:
1. Mengukur konsistensi **`detection rate`** antar-inferensi AI, sampel telemetry CSV, dan observasi `4 Hz` tanpa pengaruh gerak acak manusia.
2. Mendeteksi ada/tidaknya **kehilangan deteksi sesaat (*missed drop/streak*)** dan **deteksi palsu tambahan (*extra false positive*)**.
3. Mengukur kestabilan distribusi **latensi deteksi**, **preview FPS**, **CPU/RAM**, serta memastikan **`0` error dan `0` fallback** di seluruh pengulangan.

---

## 2. Durasi Pengukuran
- **Stabilisasi / warmup per putaran**: **`10 detik`** sesudah kamera memasuki status `running` + `lab_active`.
- **Pengukuran efektif per putaran**: **`60 detik`** murni pasca-warmup.
- **Total waktu kamera aktif per putaran**: `~70 detik` (jeda istirahat antar-putaran minimal **`15 detik`** dalam status `stopped` agar sesi `Engine` tereset bersih dan suhu/beban CPU stabil).

---

## 3. Kondisi Pengujian Terkendali
| Parameter | Spesifikasi Terkunci (`CAM-007`) |
|---|---|
| **Kamera** | Kamera USB eksternal pada posisi statis/tripod, resolusi `1920 × 1080 @ 30 FPS` (`requested` via DirectShow/OpenCV sesuai konfigurasi berjalan) |
| **Target Uji** | **1 unit target uji sintetis atau manekin berstruktur wajah manusia** (sesuai kelas detector `yolov8n-face`; **bukan** data santri, tanpa menyimpan citra/embedding/identitas) |
| **Jarak & Posisi** | Statis tegak lurus pada jarak terukur **`1,50 meter`** di area tengah frame (menjaga ukuran bounding box berada di zona nyaman terverifikasi `~200–260 px` dan menghilangkan faktor jarak ekstrem maupun gerak subjek) |
| **Pencahayaan & Latar** | Pencahayaan ruangan stabil (tidak berkedip, bebas sorotan silau/backlight langsung; target kisaran `brightness_mean ~95–150`, `dark_fraction = 0,0`, `saturated_fraction = 0,0`), latar belakang tenang dan **tidak ada orang melintas** di frame |
| **Backend & Mode** | `ONNX Runtime CPU` (`intra_op=2, inter_op=1`, `FP32`), `mode = "lab_active"`, Decoupled Preview (`target 20 FPS`) |
| **Model & Parameter Terkunci** | `yolov8n-face-lindevs.onnx` (`8d0bfb0c...c414`, `input=640`, `conf=0,4`, `nms_iou=0,45`), `Deep SORT spatial_temporal` (`max_age=15, n_init=3, nn_budget=30, max_iou_distance=0,7`), `thresholds = "NOT CALIBRATED"` |

---

## 4. Jumlah Pengulangan
- Dilakukan **`3 putaran identik berurutan`**: **`R1`**, **`R2`**, dan **`R3`** pada hari/kondisi ruangan yang sama tanpa menggeser kamera maupun target uji.
- Total durasi pengukuran bersih `3 × 60 detik = 180 detik` (`~900–960` inferensi AI unik dan `~2.850` sampel telemetry CSV).

---

## 5. Definisi `Detection Rate` & `CV Confidence` (Terkunci Sebelum Uji)
Untuk mencegah bias agregasi antar-rate polling yang berbeda, **`detection rate` utama** wajib dihitung berdasarkan **inferensi AI unik**, bukan jumlah baris preview CSV:
1. **`DR_ai` (*Unique AI-Inference Detection Rate* — Metrik Utama Detector)**:
   $$\text{DR}_{\text{ai}} = \frac{N_{\text{ai}}(\text{face\_count} = 1)}{N_{\text{ai,total}}} \times 100\%$$
   Dihitung setelah menduplikasi baris CSV berdasarkan `ai_inference_count` (satu entri per nomor inferensi YOLOv8 unik pada jendela `60 detik` pasca-warmup). Proporsi `face_count >= 1` juga dicatat terpisah bila muncul `face_count > 1`.
2. **`DR_csv` (*Telemetry Sample Detection Presence* — Sekunder)**:
   $$\text{DR}_{\text{csv}} = \frac{N_{\text{csv}}(\text{face\_count} = 1)}{N_{\text{csv,total}}} \times 100\%$$
   Proporsi sampel telemetry CSV (`~16 Hz`, **bukan** penentu kelulusan `K7-1`), disajikan sebagai indikator pembanding tampilan status.
3. **`DR_obs` (*4 Hz Observation Detection Rate* — Sekunder)**:
   $$\text{DR}_{\text{obs}} = \frac{N_{\text{obs}}(\text{len}(\text{quality\_faces}) = 1)}{N_{\text{obs,total}}} \times 100\%$$
   Proporsi polling `/api/status` (`4 Hz`).
4. **Definisi & Metode Perhitungan `CV Confidence`**:
   $$\text{CV} = \frac{s}{\bar{x}} \times 100\%$$
   *(standar deviasi dibagi rata-rata dikalikan 100%, dengan standar deviasi sampel `ddof = 1`)*:
   - **Dalam setiap putaran (`CV_round`, per `R1`, `R2`, `R3`)**: dihitung dari seluruh `n` observasi valid berdeteksi tunggal (`len(quality_faces) == 1`) pada `_obs.jsonl` putaran tersebut (`s_round / mean_round × 100%`), menggambarkan fluktuasi *detection confidence* di dalam 1 sesi `60 detik`.
   - **Agregat antar-putaran (`CV_inter_round` — Penentu Kriteria `K7-6`)**: dihitung dari 3 nilai rata-rata putaran $\bar{x}_1, \bar{x}_2, \bar{x}_3$ menggunakan standar deviasi sampel (`n = 3, ddof = 1`) dibagi rata-rata ketiga mean putaran × `100%`. Untuk kelengkapan audit, turut dilaporkan `CV_pooled` dari seluruh observasi gabungan `R1 + R2 + R3`.

> **Batasan Ilmiah**: seluruh angka `detection rate` di atas merepresentasikan **stabilitas deteksi pada target tunggal statis dalam kondisi laboratorium terkendali**, dan **bukan** klaim akurasi populasi nyata maupun presensi.

---

## 6. Kriteria Kelulusan Kuantitatif (`K7-1` s.d. `K7-6` — **TERKUNCI**)

| ID | Kriteria | Ambang Kelulusan Kuantitatif |
|---|---|---|
| **`K7-1`** | Stabilitas **`DR_ai`** (`face_count == 1`, inferensi AI unik) | **`≥ 98,0%`** pada setiap putaran (`R1`, `R2`, `R3`) **dan** rata-rata 3 putaran **`≥ 99,0%`** |
| **`K7-2`** | Ketidakberadaan *False Positive* Ekstra (`face_count > 1`) | **`0` kejadian** `face_count > 1` di seluruh inferensi AI unik (`R1–R3`); bila terjadi `> 0`, seluruh kejadian dicatat eksplisit & kriteria gagal |
| **`K7-3`** | Batas *Missed Streak* Berkelanjutan | **`0` kejadian** hilangnya deteksi berturut-turut **`> 2` inferensi AI** (`max missed streak ≤ 2`) pada tiap putaran |
| **`K7-4`** | Kestabilan Pipeline Preview & Latency | Preview FPS mean **`≥ 15,0 FPS`**, **`0` gap `> 300 ms`** pasca-warmup pada tiap putaran, dan tracking `P95 ≤ 10,0 ms` *(AI FPS CPU 2t dicatat objektif terhadap baseline `~4,8–5,3 FPS`)* |
| **`K7-5`** | Integritas Runtime, Fallback & Privasi | **`error = null`**, **`fallback_active = false`**, **`wrap_warnings = 0`**, kamera kembali bersih ke `stopped`, **`0`** artefak foto/video/embedding/identitas |
| **`K7-6`** | Reprodusibilitas Antar-Putaran (`R1–R3`) | Selisih `DR_ai` antarpengulangan **`≤ 2,0` poin persentase** dan **`CV_inter_round`** (`(s / mean) × 100%`) `detection_confidence` **`≤ 3,0%`** |

---

## 7. Metode Pencatatan Kehilangan Deteksi, Deteksi Tambahan & Keterbatasan Observasi
1. Skrip analisis pasca-sesi mengurutkan baris CSV v2 tiap putaran berdasarkan `timestamp` dan mengekstrak **seluruh transisi `ai_inference_count` unik** sebagai referensi utama (menghindari bias laju sampling preview `~16 Hz`).
2. **Kehilangan deteksi (`face_count == 0`)**: setiap kejadian dicatat dengan `timestamp`, `t_rel_s`, `ai_inference_count`, panjang *miss streak* (jumlah inferensi AI berturut-turut dan durasi `ms`), serta nilai citra terdekat pada `_obs.jsonl` (`brightness_mean`, `laplacian_variance`).
3. **Metode penghitungan deteksi tambahan / kandidat *false positive* (`face_count > 1`)**: karena hanya ada **1 target uji tunggal** statis di depan kamera, setiap entri inferensi AI unik pada CSV dengan `face_count > 1` langsung dihitung sebagai kejadian deteksi tambahan (`extra_detection_ai_count`) dan dicatat `timestamp`, `t_rel_s`, `ai_inference_count`, dan nilai `face_count`; pada `_obs.jsonl` (`4 Hz`), bila teramati `len(quality_faces) > 1` atau `len(faces) > 1`, dicatat juga koordinat bounding box & *confidence* anonimnya tanpa menyimpan citra.
4. **Keterbatasan observasi `4 Hz` (`_obs.jsonl`)**: polling status berjalan pada `4 Hz` (`~250 ms`), sedangkan inferensi AI CPU berjalan sekitar `5,0–5,3 Hz` (`~190–200 ms`). Oleh sebab itu, tidak semua siklus inferensi AI muncul pada `_obs.jsonl` sehingga kejadian sesaat (`< 250 ms`) mungkin tercatat di `CSV ai_inference_count` tanpa sampel `bounding box` di `_obs.jsonl`. Analisis jumlah deteksi, *missed streak*, dan *extra detection* wajib bertumpu pada **CSV unik per `ai_inference_count`**, sedangkan `_obs.jsonl` digunakan untuk *confidence*, kualitas citra, ukuran box, dan `CV` dengan catatan keterbatasan sampling `4 Hz` tersebut.

---

## 8. Metode Pencatatan Error & Fallback
1. Setiap putaran memeriksa seluruh baris CSV untuk memastikan `requested_backend == actual_backend == "onnxruntime_cpu"`, `execution_device == "CPU"`, `actual_precision == "FP32"`, `fallback_active == False`, dan `fallback_reason == ""`.
2. Di samping CSV, skrip perekam memantau field `error` dan `events` dari `/api/status` pada `4 Hz`, serta memeriksa `wrap_warnings` pada `_meta.json`.
3. Segala error/fallback dicatat ke berkas ringkasan analisis dengan timestamp kemunculan dan otomatis menandai `K7-5` sebagai `FAIL`.

---

## 9. Metode Pemisahan Telemetry Antar-Sesi (`R1`, `R2`, `R3`)
Pemisahan antar-putaran dijamin pada tiga tingkat sekaligus:
1. **Tingkat Siklus Kamera Manual**: setiap selesai 1 putaran, pengguna wajib mengklik **`Hentikan`** (`state = "stopped"`), menunggu jeda `≥ 15 dtk`, lalu mengklik **`Mulai kamera`** untuk putaran berikutnya.
2. **Tingkat Engine Server (`cv_lab/engine.py`)**: `Engine.start()` secara atomik mengosongkan `self.metrics`, mereset `processed_frames = 0` & `ai_processed_frames = 0`, menaikkan `generation`, dan menerbitkan `session_id` UUID baru yang unik.
3. **Tingkat Perekam (`scripts/record_d061_session.py`)**: setiap putaran dijalankan terpisah dengan parameter `--scenario cam007_r1`, `cam007_r2`, `cam007_r3` (`--warmup 10 --duration 60`), merekam `initial_cutoff_ts` sebelum start dan `post_warmup_cutoff_ts` sesudah `10 dtk`, serta menghasilkan berkas terpisah `CSV`, `_obs.jsonl`, `_meta.json` yang diverifikasi memiliki `session_id` dan `SHA-256` independen.

4. **Ketentuan Konsistensi Putaran (`R2` & `R3`) & Rencana Uji Tambahan Pasca-`CAM-007`**:
   - Target uji aktual yang digunakan sejak `R1` adalah **gambar wajah berlapisi plastik** pada jarak `1,50 m`. Untuk `R2` dan `R3`, pertahankan target, posisi, jarak, dan kondisi pencahayaan **sebisa mungkin setara** dengan `R1`, dan catat setiap perubahan kondisi (misal sudut atau intensitas cahaya matahari).
   - Berdasarkan pengamatan langsung penguji terhadap **pantulan cahaya matahari pada permukaan plastik** saat terjadi pergeseran sementara tracking `R1` (`t ≈ 49,0 s`, dicatat sebagai **dugaan penyebab, bukan akar penyebab terbuktikan**), **setelah `CAM-007` (`R1`–`R3`) selesai**, dijadwalkan **pengujian tambahan terkontrol** (membandingkan kondisi *dengan* pantulan cahaya vs *tanpa* pantulan cahaya pada target yang sama) untuk menguji dugaan tersebut tanpa mengubah kode, threshold, atau parameter tracker.

---

## 10. Format Laporan Hasil (`CAM-007`)
Setelah ketiga putaran selesai (sesudah ACC pengguna), laporan hasil `CAM-007` wajib disajikan dalam format baku berikut:
1. **Identitas Uji & Manifest Bukti**: tanggal, target uji terkendali yang digunakan, konfirmasi kamera/backend terkunci, lokasi & `SHA-256` penuh dari `9` artefak (`R1–R3` × `.csv`, `_obs.jsonl`, `_meta.json`) beserta verifikasi `session_id` unik.
2. **Ringkasan Kondisi Terkendali Terukur**: jarak, `brightness_mean`, `dark/saturated_fraction`, `laplacian_variance`, dan ukuran bounding box rata-rata tiap putaran.
3. **Tabel Perbandingan `R1`, `R2`, `R3` & Agregat**: memuat durasi aktual, jumlah CSV/AI unik/`4 Hz` obs, `DR_ai`, `DR_csv`, `DR_obs`, jumlah drop & `max missed streak`, `FP > 1`, `Preview FPS`, `AI FPS`, `det min/mean/med/P95/max`, `trk P95`, `CPU mean`, `RAM mean`, `confidence mean/CV`, `error`, dan `fallback`.
4. **Log Anomali**: daftar lengkap kejadian `face_count == 0`, `face_count > 1`, gap `> 300 ms`, atau `error/fallback` (atau konfirmasi eksplisit `0 kejadian`).
5. **Matriks Kelulusan `K7-1` s.d. `K7-6`**: status objektif `PASS / PARTIAL / FAIL` per kriteria tanpa menurunkan ambang.
6. **Keterbatasan & Status Akhir**: menegaskan batas kesimpulan target tunggal statis serta status `CAM-007` menunggu ACC sebelum `CAM-008`.
