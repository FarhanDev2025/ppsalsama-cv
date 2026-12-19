# Panduan Instalasi, Operasional, Troubleshooting, & Pengembangan Lanjutan

Versi rilis dokumentasi & paket arsip: **`0.3.1`** *(metadata modul kode Python `pesantren-cv-lab` & OpenAPI tetap `0.2.0`; Finalisasi Koreksi `D060` — 18 Desember 2026)*

---

## 1. Prasyarat & Instalasi (Windows PowerShell 5.1)
1. **Python 3.11 (64-bit, `3.11–3.13`, teruji pada `3.11.9`)** dan kamera USB `1920 × 1080` (opsional untuk uji live).
2. Buat virtual environment utama dan pasang dependency terkunci dari `pyproject.toml` + `constraints-tested.txt`:
   ```powershell
   & "C:\Path\To\Python311\python.exe" -m venv .venv
   & .\.venv\Scripts\python.exe -m pip install -e ".[test]" --constraint constraints-tested.txt
   & .\.venv\Scripts\python.exe -m pip check
   ```
3. **Bobot model (diunduh terpisah, tidak disertakan di paket ZIP *source-only*)**:
   - Unduh `yolov8n-face-lindevs.onnx` dari `https://github.com/lindevs/yolov8-face/releases/tag/1.0.1` ke folder `models/` menggunakan installer resmi:
     ```powershell
     & .\.venv\Scripts\python.exe scripts/install_detector.py
     ```
   - Verifikasi SHA-256 wajib cocok:
     ```powershell
     (Get-FileHash -Algorithm SHA256 models\yolov8n-face-lindevs.onnx).Hash.ToLower()
     # Wajib: 8d0bfb0c3383c5bd7a78dd24ef79a21e2aa456619b6ab5e53867092d1c7dc414
     ```
   - Pastikan `models/detector.json` menunjuk ke `yolov8n-face-lindevs.onnx` dengan checksum di atas.
4. **(Opsional) Environment Terisolasi OpenVINO GPU FP32**:
   - Jangan memasang `openvino` langsung di `.venv` utama untuk mencegah konflik namespace/DLL.
   - Buat venv terpisah (mis. `..\..\work\openvino-bench-venv`), pasang `openvino==2026.5.0`, `fastapi`, `uvicorn`, `deep-sort-realtime==1.3.2`, `opencv-python`, `onnxruntime`, `psutil`, `pytest`, `httpx`, lalu jalankan `pip check`.

---

## 2. Menjalankan Aplikasi & Automated Tests
- **Menjalankan server lokal (satu worker, loopback only `127.0.0.1:8765`)**:
  ```powershell
  # Mode default resmi (ONNX Runtime CPU 2t FP32)
  & .\.venv\Scripts\python.exe -m uvicorn cv_lab.api:app --host 127.0.0.1 --port 8765

  # Atau dengan opsi akselerasi OpenVINO GPU FP32 (dari venv terisolasi)
  & ..\..\work\openvino-bench-venv\Scripts\python.exe -m uvicorn cv_lab.api:app --host 127.0.0.1 --port 8765
  ```
- Buka `http://127.0.0.1:8765` di browser (tekan **Ctrl+F5** setelah pembaruan UI).
- **Menjalankan seluruh 42 automated regression tests pada kedua environment**:
  ```powershell
  # Gunakan --basetemp di luar %TEMP% apabila Windows ACL menolak (ENV-005)
  & .\.venv\Scripts\python.exe -m pytest -q --basetemp=..\..\work\pytest_tmp_main
  & ..\..\work\openvino-bench-venv\Scripts\python.exe -m pytest -q --basetemp=..\..\work\pytest_tmp_ov
  ```
- **Endpoint validasi teknis & self-test terisolasi (`Tahap 5B.2`)**:
  - `GET /api/validation-summary` — ringkasan status terukur tiga komponen (`MODEL_VERIFIED`, `LIVE_TESTED`, `INTEGRATED`) dan batasan Pola A/B.
  - `POST /api/arcface/isolated-test` *(butuh `X-Lab-Token`, hanya tensor sintetis `[1,3,112,112]` nonbiometrik saat kamera berhenti dan bila `work/eval_models/arcface/w600k_mbf.onnx` tersedia)*.
- **Skrip perekaman & evaluasi lanjutan (`scripts/`)**:
  - Telemetry jangka panjang tanpa batas ring buffer 1.800 sampel: `record_soak_telemetry.py`
  - Observasi track anonim 4 Hz + CSV v2: `record_stage4c_tracks.py`
  - Evaluasi offline tracking GT (`Tahap 5D Bagian A`): `eval_stage5d_tracking.py`
  - Evaluasi kualitas citra & skala piksel offline (`Tahap 5E Bagian A`): `eval_stage5e_quality_offline.py`
  - Evaluasi landmark `48×48` & co-residency Pola B (`Tahap 5C`, via `work/openvino-bench-venv`): `benchmark_stage5c_landmark.py`

---

## 3. Troubleshooting Umum
| Gejala | Penyebab Umum | Penanganan |
|---|---|---|
| Perintah `python` / `py` tidak dikenal (`ENV-001`) | Alias Microsoft Store aktif di Windows | Panggil path eksplisit `.\.venv\Scripts\python.exe` dengan operator `&` di PowerShell. |
| `PermissionError [WinError 5]` saat menjalankan `pytest` (`ENV-005`) | Folder `%TEMP%\pytest-of-*` terkendala ACL Windows | Gunakan flag `--basetemp=..\..\work\pytest_tmp_main` di folder workspace terpisah. |
| Tampilan dashboard tidak menampilkan elemen terbaru | Cache browser | Lakukan Hard Refresh (**Ctrl+F5**). |
| `POST /api/camera/stop` mengembalikan `HTTP 409` (`stop_pending`) | Driver kamera USB native sedang memblokir `cap.read()` | Tunggu beberapa detik hingga driver melepas frame, lalu klik **Hentikan** lagi; jangan memulai worker kedua. |
| Memilih `OpenVINO GPU FP32` otomatis fallback ke CPU | Server berjalan di `.venv` utama (tanpa OpenVINO), sisa RAM < 350 MiB, atau GPU tidak tersedia | Jalankan server dari venv OpenVINO terisolasi (`work/openvino-bench-venv`) dan pastikan RAM bebas ≥ 350 MiB. |
| `POST /api/backend` ditolak `HTTP 409` | Kamera sedang dalam state `running` | Klik **Hentikan** hingga `state = stopped`, baru ubah backend. |
| Menutup tab browser tapi lampu kamera masih menyala | Menutup tab tidak menghentikan kamera/server | Buka kembali `http://127.0.0.1:8765` dan klik **Hentikan**, atau panggil `POST /api/camera/stop`. |

---

## 4. Checklist Pengujian Manual Kamera (Apabila Diperlukan Sesudah ACC)
*(Status pada siklus `D060`: **`NOT RUN`** — kamera tetap `stopped` sampai ada persetujuan pengguna.)*
1. Verifikasi status awal `GET /api/status` menunjukkan `state = "stopped"`, `actual_backend = "onnxruntime_cpu"`, `threads = 2`.
2. Klik **Mulai kamera** pada `Lab aktif`, pastikan resolusi `1920 × 1080` dan kotak deteksi anonim tampil.
3. Jalankan uji fisik **Tahap 5E Bagian B** (jarak ukur `1 m`, `2 m`, `3 m` memakai objek uji nonpersonal pada 2 kondisi cahaya) untuk memetakan *FoV* optik nyata.
4. Jalankan uji *event-marked* **Tahap 5D Bagian B** (oklusi singkat, *re-entry*, dan 2–3 objek anonim bersilangan) dan akhiri dengan klik **Hentikan** (`state = "stopped"`).

---

## 5. Panduan Melanjutkan Pengembangan (`D061+`)
1. **Selalu mulai dari checkpoint**: baca `AGENTS.md`, `PROJECT_BRAIN/FINAL_PROJECT_CHECKPOINT.md`, dan `PROJECT_BRAIN/RESUME_CHECKPOINT.md`.
2. **Pertahankan konvensi & lisensi**: jangan memasukkan foto pribadi, dataset gambar, embedding biometrik, bobot `.onnx/.bin`, maupun rahasia ke paket distribusi; tinjau kewajiban lisensi **AGPL-3.0** (`licenses/Ultralytics-AGPL-3.0.txt`) dan *Non-Commercial Research Only* (`w600k_mbf.onnx`) sebelum integrasi lanjut.
3. **Catatan satuan**: seluruh laporan memori `rss_mb` menggunakan **binary MiB** (`1.048.576` B). Jangan mengubah `thresholds: "NOT CALIBRATED"` maupun parameter Deep SORT (`15/3/30/0,7`) tanpa eksperimen terukur dan ACC terpisah.
