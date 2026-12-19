# Rancangan Tahap 5E — Evaluasi Kualitas Gambar & Jarak Kamera (Objek Uji Nonpersonal)

Tanggal penyusunan: 9 Desember 2026  
Keputusan terkait: `D057` (Finalisasi Tahap 5D Bagian A `FINAL / PASS`, Bagian B Live tetap `NOT TESTED`, & Persiapan Tahap 5E)  
Status pelaksanaan: **RANCANGAN — `NOT TESTED` (Menunggu ACC pengguna sebelum implementasi skrip & eksekusi)**

---

## 1. Tujuan & Batas Ruang Lingkup
Mengukur secara objektif perilaku modul deskriptor kualitas [`quality(frame, detections)`](file:///C:/Users/MAHTUM/Documents/Codex/2026-12-08/files-pasted-by-the-user-master/outputs/Pesantren_AI_Computer_Vision/cv_lab/vision.py#L18-L42) pada `YOLOv8n-face` (`input = 640`, `conf = 0,4`, `nms_iou = 0,45`, kanvas/kamera `1920 × 1080`) terhadap variasi:
1. **Ketajaman gambar** (`laplacian_variance` pada ROI wajah terdeteksi)
2. **Pencahayaan** (`brightness_mean`, `dark_fraction`, `saturated_fraction`)
3. **Ukuran bounding box** (`face_width_px`, `face_height_px`, `frame_area_ratio`)
4. **Jarak kamera `1 m`, `2 m`, dan `3 m`** menggunakan **objek uji nonpersonal** (tanpa foto pribadi, tanpa pengenalan identitas, tanpa `ArcFace`, dan tanpa presensi).

**Aturan anti-pengulangan & isolasi**:
- **Tidak mengulang** benchmark baseline `YOLOv8` (`DET-001`), benchmark performa `CPU vs GPU`, `Deep SORT` (`Tahap 3/4/5D`), `ArcFace` (`Tahap 5B`), maupun `facial landmark` (`Tahap 5C`).
- **Tidak mengubah** parameter Deep SORT (`max_age=15, n_init=3, nn_budget=30, max_iou_distance=0,7`), model, `.venv` utama, atau label produksi `thresholds: "NOT CALIBRATED"` sebelum hasil evaluasi disetujui.

---

## 2. Rancangan Evaluasi Dua Tahap (Offline Kalibrasi + Fisik Terkontrol Nonpersonal)

### Bagian A — Evaluasi Offline Terkontrol (Dataset Nonpersonal `WIDER FACE val` `S2` + Degradasi Deterministik, `seed = 20261209`)
Memanfaatkan **30 gambar tunggal frontal nonpersonal** (`S2_single_frontal_clean`, manifest `DET-001 Lapis 2A`) yang sudah tersedia di luar Git pada `work/eval_datasets/widerface_val/` untuk memetakan sensitivitas `YOLOv8n-face` & fungsi `quality()` tanpa menyentuh kamera:

| ID Uji | Variabel Uji | Kondisi / Level Uji | Metrik yang Dicatat |
|---|---|---|---|
| **Q5E-1** | **Ketajaman (`laplacian_variance`)** | Blur Gaussian deterministik pada gambar uji dengan `σ ∈ {0,0 (asli), 1,0, 2,0, 3,5, 5,0, 7,0}` px pada resolusi kerja standar. | `laplacian_variance` (median, Q25–Q75, P10), *detection rate* (%), *confidence* mean/median, laju penurunan IoU terhadap GT `σ=0`. |
| **Q5E-2** | **Pencahayaan (`brightness_mean`)** | Transformasi iluminasi linier & gamma deterministik ke `gain ∈ {0,20, 0,40, 0,70, 1,00, 1,35, 1,70}` (diklip `[0, 255]`). | `brightness_mean`, `dark_fraction (<20)`, `saturated_fraction (>235)`, *detection rate* (%), *confidence* mean. |
| **Q5E-3** | **Ukuran Bounding Box & Skala Jarak Ekivalen (`1 m, 2 m, 3 m`)** | Menempatkan ROI nonpersonal pada kanvas `1920 × 1080` berlatar netral pada skala piksel representatif jarak `1 m` (~`220–320 px`), `2 m` (~`110–160 px`), `3 m` (~`70–105 px`), serta membandingkan statistik kotak dari `DET-001 Lapis 2A` (`S2` vs `S4_small_faces`). | `face_width_px`, `face_height_px`, `frame_area_ratio`, `detection_rate (%)`, `confidence`, dan rasio kecukupan ukuran untuk landmark (`≥ 48 px`) maupun alignment masa depan (`≥ 112 px`). |

### Bagian B — Protokol Terkontrol Webcam Fisik 1080p pada Jarak `1 m, 2 m, 3 m` (Objek Uji Nonpersonal — Menunggu ACC Terpisah Sesudah/Bersama Bagian A)
Karena kamera USB nyata memiliki *focal length*, distorsi optik, *auto-exposure*, dan pencahayaan ruangan spesifik perangkat uji, pengukuran jarak fisik aktual dilakukan melalui skrip perekam JSON/CSV **tanpa menyimpan foto, video, frame, maupun identitas**:
- **Objek uji nonpersonal**: cetakan standar wajah publik berlisensi terbuka (`WIDER FACE val` / gambar sintetis atau manekin berukuran kepala manusia rata-rata `~15 × 20 cm`) yang dipasang tegak lurus kamera USB 1080p. **Tidak menggunakan wajah pengguna/santri.**
- **Matriks uji fisik (`3 jarak × 2 pencahayaan = 6 sesi pendek`)**:
  - Jarak terukur pita ukur: **`1,0 m`**, **`2,0 m`**, dan **`3,0 m`** tepat di sumbu optik kamera.
  - Pencahayaan: **`Cahaya Ruangan Normal`** vs **`Cahaya Redup Terukur`**.
  - Durasi per sel: **`15–20 detik`** stabil (`~200–300` observasi `GET /api/status` + CSV v2 pada backend terpilih, dicatat eksplisit).
- **Data yang direkam**: hanya angka agregat `observation.quality.faces[]` (`laplacian_variance`, `brightness_mean`, `dark_fraction`, `saturated_fraction`, `face_width_px`, `face_height_px`, `frame_area_ratio`, `detection_confidence`), `face_count`, dan `state`/`actual_backend`.

---

## 3. Kriteria Kelulusan Objektif & Terukur (`K5E-1` s.d. `K5E-6`)

| Kode | Kriteria | Target Kelulusan Terukur |
|---|---|---|
| **K5E-1** | Validitas & Keterpenuhan Deskriptor `quality()` | `100%` deteksi positif menghasilkan ke-7 bidang metrik *finite* sesuai domain matematis (`laplacian_variance ≥ 0`, `0 ≤ brightness_mean ≤ 255`, `0 ≤ dark/saturated_fraction ≤ 1`, `face_width/height_px > 0`). |
| **K5E-2** | Pemetaan Kurva Ketajaman (`laplacian_variance`) | Terukur *detection rate* & *confidence* pada **`≥ 6` tingkat ketajaman (`σ`)**, lengkap dengan batas empiris di mana *detection rate* turun `< 80%` atau confidence mendekati ambang `0,4`. |
| **K5E-3** | Pemetaan Kurva Pencahayaan (`brightness_mean`) | Terukur *detection rate*, `dark_fraction`, dan `saturated_fraction` pada **`≥ 6` tingkat pencahayaan**, menghasilkan rentang aman berbasis data `[B_min, B_max]`. |
| **K5E-4** | Pemetaan Ukuran Bounding Box & Jarak `1 m / 2 m / 3 m` | Terukur distribusi `face_width_px × face_height_px`, `frame_area_ratio`, dan *detection rate* di **`1 m`, `2 m`, dan `3 m`** pada resolusi `1920 × 1080`, termasuk status kecukupan piksel terhadap input landmark (`48 px`) dan skala `112 px`. |
| **K5E-5** | Integritas Baseline & Tidak Mengubah Produksi | `cv_lab/` (`thresholds: "NOT CALIBRATED"` & parameter Deep SORT `15/3/30/0,7`), model `YOLOv8n-face` (`8d0bfb0c...c414`), `.venv` utama (`029b056b...df3`), dan kamera (`stopped`) 100% utuh; tidak mengulang benchmark Tahap 1–5D. |
| **K5E-6** | Kepatuhan Privasi & Ruang Lingkup | `0` penyimpanan gambar/video/crop/foto pribadi, `0` penggunaan `ArcFace`, dan `0` klaim pengenalan identitas atau presensi. |

---

## 4. Batasan Ilmiah yang Dinyatakan Sebelum Pengujian
1. Bagian A mengukur degradasi citra sintetis deterministik pada kanvas `1080p` sebagai baseline terkontrol; angka jarak fisik nyata `1–3 m` bergantung pada *Field of View (FoV)* kamera USB aktual dan hanya dapat dipastikan melalui Bagian B.
2. Pengujian menggunakan **objek uji nonpersonal** (bukan subjek manusia/santri) untuk menjaga ruang lingkup laboratorium anonim; respons *motion blur* alami dan *skin reflectance* manusia di kelas nyata belum diukur pada tahap ini.
3. Hasil kalibrasi awal Stage 5E bersifat **rekomendasi deskriptif berbasis data** dan **tidak** langsung mengubah `thresholds: "NOT CALIBRATED"` di produksi sebelum mendapat ACC terpisah.
