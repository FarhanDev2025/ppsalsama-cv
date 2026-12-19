# D061 Preflight & Dashboard Preparation Report (`D061.1` & `D061.2`)

Tanggal pemeriksaan: **18 Desember 2026** (`15:24 WIB`)  
Dasar baseline: **`D060`** (`v0.3.1`, kode internal `0.2.0`, `42/42 PASS` pada Run #2 `.venv` utama & `work/openvino-bench-venv`)

---

## 1. Hasil Preflight Check (`D061.1`) — Seluruh Pemeriksaan *Read-Only*

| Komponen | Hasil Aktual Terukur | Status |
|---|---|---|
| **Sistem Operasi** | `Windows-10-10.0.26300-SP0` | **`PASS`** |
| **CPU** | `8` physical cores / `8` logical processors (`Intel Core i3-N305`) | **`PASS`** |
| **RAM** | Total **`7,68 GiB`**, tersedia saat preflight **`0,92 GiB`** (~`942 MiB`) *(catatan operasional: pantau memori sebelum mengaktifkan GPU atau tab browser berlebih)* | **`PASS`** *(perlu pantauan)* |
| **GPU** | `Intel(R) UHD Graphics` (`driver 31.0.101.5081`), terdeteksi OpenVINO `['CPU', 'GPU']` | **`PASS`** |
| **Penyimpanan** | `C:\` tersedia **`29,08 GiB`**; `D:\` tersedia **`191,87 GiB`** | **`PASS`** |
| **Kamera USB (PnP *Non-Invasive*, tanpa menyalakan capture)** | Ditemukan **2 perangkat kamera aktif PnP (`Status = OK`)**:<br>1. `USB Camera` (`USB\VID_4C4A&PID_4A55&MI_00\6&94CE7A4&1&0000`)<br>2. `ACER HD User Facing` (`USB\VID_04F2&PID_B79C&MI_00\6&12616C3E&0&0000`)<br>*(Catatan: pemetaan ke indeks OpenCV `0` vs `1` diverifikasi saat uji manual `CAM-001`.)* | **`PASS`** |
| **Port `8765` & Proses Ganda** | Tidak ada proses Python/Uvicorn yang berjalan maupun mendengarkan port `8765` sebelum server dimulai (`0` proses duplikat) | **`PASS`** |
| **`.venv` Utama** | Python `3.11.9`, `onnxruntime 1.32.0` (`['AzureExecutionProvider', 'CPUExecutionProvider']`), `pip check` bersih (`No broken requirements found.`) | **`PASS`** |
| **`work/openvino-bench-venv`** | Python `3.11.9`, `onnxruntime 1.32.0`, `openvino 2026.5.0-23836-f36b4c17f38-releases/2026/5`, device `['CPU', 'GPU']`, `pip check` bersih | **`PASS`** |
| **Integritas Model `YOLOv8n-face`** | `models/yolov8n-face-lindevs.onnx` — SHA-256 cocok (`8d0bfb0c3383c5bd7a78dd24ef79a21e2aa456619b6ab5e53867092d1c7dc414`), `threshold_validation = "NOT CALIBRATED"` | **`PASS`** |
| **Konfigurasi `Deep SORT`** | `mode = "spatial_temporal"`, `deep-sort-realtime 1.3.2`, `max_age = 15, n_init = 3, nn_budget = 30, max_iou_distance = 0,7`, `face_descriptors_used = false`, `identity_matching = false` | **`PASS`** |

---

## 2. Hasil Persiapan Dashboard (`D061.2`)
- **Perintah server aktif (1 proses/worker, loopback only)**: dijalankan dari `work/openvino-bench-venv` (default startup tetap `onnxruntime_cpu 2t FP32`, sekaligus mendukung opsi `openvino_gpu_fp32` apabila dipilih manual nanti) pada `http://127.0.0.1:8765/` (`PID = 2276`).
- **Verifikasi backend aktual**:
  - `GET http://127.0.0.1:8765/` → **`HTTP 200`** (`14.751` byte HTML dashboard).
  - `GET http://127.0.0.1:8765/api/status` → `state = "stopped"`, `mode = "monitoring"`, `error = null`, `preview_target_fps = 20.0`, `actual_backend = "onnxruntime_cpu"`, `threads = 2`, `tracker_mode = "spatial_temporal"`, `yolov8 = "READY — startup inference passed; accuracy NOT TESTED"`, `deep_sort = "READY — spatial-temporal Kalman/IoU; no face descriptors; field tracking NOT TESTED"`, `arcface = "NOT IMPLEMENTED — outside delivered scope"`.
  - Arsitektur `Decoupled Preview` & AI worker terpisah utuh; `error` backend = `null`.
- **Verifikasi Chrome DevTools / Browser Console**: **`BLOCKED / NOT RUN`** pada alat otomasi karena Google Chrome pada perangkat belum mengaktifkan remote debugging (`DevToolsActivePort` tidak ditemukan — `ENOENT`). Sintaks JS inline `cv_lab/static/index.html` sudah lulus `node --check` (exit `0`, `D060`), namun **pembukaan dashboard dan pemeriksaan F12 Console secara langsung tetap perlu dikonfirmasi pengguna saat membuka `http://127.0.0.1:8765/`**.
- **Status kamera**: **`stopped`** (tidak diaktifkan otomatis).
