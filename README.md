# PPSALSAMA — Multi-Platform Smart Classroom Attendance System Using Edge Computer Vision (`ppsalsama-cv` / CV Lab)

Layanan *edge computer vision* lokal berbasis CPU-only untuk sistem presensi kelas cerdas **PPSALSAMA** (*Multi-platform smart classroom attendance system using edge computer vision*) pada **Pondok Pesantren Salafiyah Safi'iyah Miftahul Jannah Al-Hasaniyah**.

- **Penulis:** Moh. Farhan — Program Studi Teknik Informatika, Fakultas Teknik, Universitas Islam Madura
- **Repositori Utama (Backend FastAPI, PostgreSQL 18, Web React 19, Mobile Flutter):** [`ppsalsama`](https://github.com/FarhanDev2025/ppsalsama)
- **Unduhan Aplikasi Android (APK):** `[TEMPEL LINK GOOGLE DRIVE APK DI SINI]`

---

## Arsitektur Pipeline CV Lab (`127.0.0.1:8765`)

- **Akuisisi & Threading Non-Blocking:** Dual-Daemon Thread (`CameraFrameGrabber` + `_ai_inference_worker`) dihubungkan oleh antrean `LifoQueue(maxsize=1)` untuk menjaga aliran preview bebas penumpukan frame (*zero-frame queue lag*).
- **Deteksi, Pelacakan, & Pengenalan Wajah:**
  - **YOLOv8n** (`yolov8n-face-lindevs.onnx`, ONNX Runtime CPU 2-thread FP32)
  - **Deep SORT** (`deep-sort-realtime 1.3.2`, mode `spatial_temporal`, `max_age=15`, `n_init=3`, `nn_budget=30`) dengan *skip-frame* & *EMA smoothing*
  - **ArcFace MobileFaceNet** (`w600k_mbf.onnx` / `buffalo_s`, embedding 512-dimensi ternormalisasi L2, *Cosine Similarity* `τ = 0.55`) + *Multi-Hit Confirmation* & *Dual-Tier Cooldown*
- **Integrasi Aman ke Sistem Utama:** Berjalan terisolasi di `127.0.0.1:8765` dengan token lokal `X-Lab-Token` dan tersinkronisasi dengan Backend FastAPI (`port 8000`) + PostgreSQL 18 (19 tabel, RBAC 4 peran termasuk mode `GURU` *read-only*) melalui `MainAppAttendanceBridge`.

---

## Ringkasan Hasil Uji & Benchmark Aktual (`PROJECT_BRAIN/benchmarks/`)

Diujikan pada **Intel Core i3-N305** (8 cores, 8 threads, TDP 15W, RAM 8 GB, Windows 11, CPU-only):

- **DET-001 Layer 1 (30 citra negatif 1080p):** 0 *false positive* (`0.0%`), akurasi kecocokan negatif 100%.
- **DET-001 Layer 2A (150 citra WIDER FACE, 604 wajah, IoU ≥ 0.50):** Precision **0.9643**, Recall **0.7599**, F1-Score **0.8500**, Mean IoU **0.8160**.
- **Stage 4A (`soak_cpu_15m`, 14.726 frame 1080p):** Preview **15.92 FPS**, AI **3.45 FPS**, Mean RAM **193.36 MB** (p95: 225.23 MB, slope: `-1.39 MB/menit`, 0 non-finite).
- **Stage 5B (`w600k_mbf.onnx`, 150 sampel sintetis CPU):** Mean **21.47 ms**, Median **18.57 ms**, p95 **31.91 ms**, Peak RSS **80.97 MB**.
- **Stage 5D (`deep-sort-realtime`):** Kontinuitas ID terjaga pada oklusi singkat 3–14 frame & re-entry jeda 5 frame (p95 **1.09–1.76 ms**, 6/6 gates **PASS**).
- **Stage 5E (*Part A offline* skala piksel 1080p):** `sim_2m_mid_140px` **100.0%**, `sim_3m_far_90px` **93.33%**, `sim_gt3m_60px` **76.67%**, `sim_sub48_36px` **6.67%**.

---

## Cara Menjalankan Lokal
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]" --constraint constraints-tested.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m uvicorn cv_lab.api:app --host 127.0.0.1 --port 8765
```

---

## Keterbatasan & Pengembangan Selanjutnya (*Future Work*)
- Uji fisik jarak 1–3 meter di dalam ruang kelas nyata (`Stage 5E Part B`) dan evaluasi *TAR/FAR* kondisi kelas aktual.
- Penambahan modul *anti-spoofing* aktif pada aliran video CV Lab.
- Pengembangan fitur presensi lokasi guru berbasis *GPS geofencing* Haversine pada aplikasi seluler di repositori utama [`ppsalsama`](https://github.com/FarhanDev2025/ppsalsama).
