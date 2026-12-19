# Protokol Eksperimen Tambahan `CAM-007A` — Pengaruh Pantulan Cahaya pada Permukaan Plastik (**`DEFERRED / POST-UAS`**)

> [!NOTE]
> **Status Protokol**: **`DEFERRED / POST-UAS`** (`D061`, 18 Desember 2026; lihat [`POST_UAS_BACKLOG.md`](POST_UAS_BACKLOG.md) item `PU-01`). Sebelumnya disetujui (`APPROVED & ACC`) dan perekam `cam007a_a1` (`task-2069`) sempat berstatus `RECORDER_READY`, lalu **dibatalkan bersih sebelum merekam** demi memprioritaskan penyelesaian fungsional UAS (Senin, 21 Desember 2026). Seluruh rancangan protokol, urutan (`A1 → B1 → B2 → A2 → A3 → B3`), dan kriteria **`EA-1`–`EA-4`** dipertahankan utuh untuk dikerjakan setelah UAS.

---

## 1. Tujuan & Faktor Pembanding
Menguji secara terkontrol dugaan dari observasi `CAM-007 R1` mengenai pengaruh **pantulan cahaya pada permukaan plastik target wajah sintetis** terhadap deteksi wajah dan kestabilan *tracking* anonim dengan mempertahankan seluruh variabel lain konstan (jarak `1,50 meter`, posisi & penopang target statis, sudut kamera USB `1920 × 1080 @ 30 FPS`, backend `ONNX Runtime CPU 2t FP32`, `YOLOv8n-face` `640/0,4/0,45`, dan `Deep SORT spatial_temporal` `15/3/30/0,7`, mode `lab_active`):
- **Kondisi A (*Baseline Tanpa Pantulan Mengganggu*)**: permukaan plastik bebas pantulan spekular langsung ke lensa kamera (`saturated_fraction` mendekati `0`, pencahayaan difus/terteduhkan).
- **Kondisi B (*Dengan Pantulan Cahaya Terkendali*)**: sumber cahaya diarahkan pada sudut yang menghasilkan pantulan spekular teramati secara konsisten pada permukaan plastik target wajah (tanpa menggerakkan penopang target ataupun kamera).

---

## 2. Desain Urutan, Durasi, & Jumlah Pengulangan
1. **Durasi tiap pengulangan**: **`10 detik` stabilisasi/warmup + `45 detik` pengukuran efektif** (total `~55 detik` per putaran), dengan jeda **`stopped` minimal `15 detik`** antar-putaran.
2. **Jumlah pengulangan**: **`3 putaran Kondisi A` (`A1, A2, A3`) dan `3 putaran Kondisi B` (`B1, B2, B3`)** = `6 putaran` total (`270 detik` waktu ukur efektif).
3. **Urutan penyeimbang bias pencahayaan lingkungan (*counterbalanced alternating*)**:
   $$\mathbf{A_1 \rightarrow B_1 \rightarrow B_2 \rightarrow A_2 \rightarrow A_3 \rightarrow B_3}$$
   Pola **ABBAAB** dipilih agar pergeseran *drift* cahaya ruangan/matahari sepanjang waktu terdistribusi simetris antara blok A dan B (rata-rata indeks urutan Kondisi A $= (1+4+5)/3 = 3,33$, Kondisi B $= (2+3+6)/3 = 3,67$, dan berimbang atas tren linear).

---

## 3. Metode Pengendalian Pencahayaan & Invarian Setup
- Target uji gambar wajah sintetis berlapis plastik yang sama dipasang pada **penopang statis terkunci di jarak `1,50 meter`**; kamera tidak dipindah sepanjang seluruh 6 putaran.
- **Kondisi A**: tirai/penghalang cahaya spekular dipasang atau sudut lampu kontrol dipadamkan/diredam; verifikasi awal pada preview memastikan tidak ada *specular glare* di wajah target.
- **Kondisi B**: satu sumber cahaya terkendali (lampu sorot/reflektor kecil sudut tetap atau tirai terbuka ke sudut pantul tetap yang ditandai posisi fisiknya) dihidupkan secara konsisten selama jendela `B` tanpa menyentuh target. *Auto-exposure* / pengaturan kamera UVC dibiarkan default konsisten atau dicatat kondisinya.

---

## 4. Definisi Operasional Metrik Wajib (No. 3–10)
| No | Metrik | Sumber & Cara Penghitungan |
|---:|---|---|
| **3** | **`Detection rate` (`DR_ai`, `DR_csv`, `DR_obs`)** | Metrik utama **`DR_ai`**: proporsi inferensi AI unik (`ai_inference_count`) dengan `face_count == 1`; disertai `DR_csv`, `DR_obs`, *missed streak* maks, dan *extra FP* (`face_count > 1`). |
| **4** | **`Confidence`** | `mean`, `median`, `min`, `max`, serta **`CV_round = (s / mean) × 100%`** (`ddof=1`) per putaran, **`CV_inter_round`** per kondisi, dan selisih mean `Δconf (B − A)`. |
| **5** | **`Brightness`** | `mean`, `min`, `max`, dan rentang `brightness_mean` dari `quality_faces` (`_obs.jsonl`). |
| **6** | **`Saturated fraction`** | `mean` dan **`max`** `saturated_fraction` dari `quality_faces` (`_obs.jsonl`) sebagai verifikasi kuantitatif tercapainya kondisi pantulan B vs A. |
| **7** | **`Laplacian variance`** | `mean`, `median`, dan **`min`** `laplacian_variance` dari `quality_faces` (`_obs.jsonl`). |
| **8** | **Perubahan bounding box** | `mean`, `SD`, `min`, `max` dari `face_width_px`, `face_height_px`, dan `frame_area_ratio`, serta pencatatan fluktuasi koordinat box `(x, y)` dari `/api/status` (`observation.faces`) bila terekam dalam `_obs.jsonl`. |
| **9** | **Kehilangan track anonim (*track drop*)** | Jumlah & durasi kemunculan `track_ids == []` (`track_count == 0`) pada `_obs.jsonl` saat `quality_faces` tetap ada (`len >= 1`) maupun saat deteksi hilang. |
| **10** | **Perubahan track ID (*ID switch*)** | Jumlah transisi ID berbeda (`track_ids[t] != track_ids[t-1]` yang non-kosong setelah putus atau pindah nomor ID), dicatat beserta `t_rel_s` dan korelasi lokal (`brightness`, `saturated_fraction`, `laplacian_variance`, ukuran bbox). |

---

## 5. Kriteria Evaluasi (`EA-1` s.d. `EA-4`)
1. **`EA-1` (Manipulasi Kondisi Terverifikasi)**: Kondisi B menghasilkan peningkatan terukur `saturated_fraction` dan/atau `brightness_mean` dibanding Kondisi A (`Sat_max(B) > Sat_max(A)` dan/atau `Brightness_mean(B) > Brightness_mean(A)`). Apabila keduanya identik, manipulasi pantulan dianggap gagal terbentuk (**`INCONCLUSIVE`**).
2. **`EA-2` (Kestabilan Detektor)**: membandingkan `DR_ai`, jumlah *missed streak*, dan selisih `CV_round` / `confidence mean` antara Kondisi A dan B.
3. **`EA-3` (Uji Hipotesis Tracking)**: mengevaluasi apakah jumlah kehilangan track (`track_ids == []`) dan perubahan track ID pada **Kondisi B lebih tinggi secara konsisten dibanding Kondisi A**, serta apakah tiap kejadian berkorelasi waktu dengan lonjakan `saturated_fraction` / penurunan `laplacian_variance` / loncatan ukuran bbox.
4. **`EA-4` (Isolasi & Integritas)**: `6` `session_id` unik terpisah (`d061_cam007a_a1..b3_*`), `0` kontaminasi dengan `CAM-007` utama, `0` penyimpanan gambar/embedding, `0` fallback/error tak tercatat.

---

## 6. Metode Analisis, Pemisahan Artefak, & Keterbatasan
- **Pemisahan artefak**: seluruh hasil `CAM-007A` disimpan dengan skenario terpisah (`--scenario cam007a_a1 .. cam007a_b3`) pada `PROJECT_BRAIN/benchmarks/d061/` (atau subdirektori `d061/cam007a/`), tidak pernah mencampuri tabel atau status `CAM-007` (`R1–R3` `FINAL / PARTIAL`).
- **Metode analisis**: membandingkan agregat `A (n=3)` vs `B (n=3)` (mean, median, rentang min–max tiap metrik pada jendela `45 s`) plus analisis jendela waktu lokal (`±1 s` di sekitar setiap *track drop/ID switch*).
- **Keterbatasan**: desain ini bersifat `n = 3 + 3` putaran pada 1 target gambar plastik tanpa *lux meter* eksternal (mengukur intensitas cahaya melalui piksel bbox kamera), `_obs.jsonl` ber-sampling `4 Hz` (`250 ms`), dan apabila faktor pencahayaan alami di luar kendali berubah drastik selama `~10 menit`, hasil tetap dilaporkan beserta keterbatasan pengendalian cahayanya.
