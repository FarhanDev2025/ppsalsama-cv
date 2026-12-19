# Rancangan Tahap 4B — Uji Ketahanan dan Pemulihan Gangguan (Resilience & Fault Recovery)

Tanggal penyusunan: 9 Desember 2026  
Status: **RANCANGAN — `NOT TESTED` (Belum dimulai; menunggu ACC pengguna)**  
Ruang lingkup: Laboratorium lokal anonim (`YOLOv8n-face` + `Deep SORT spatial_temporal` tanpa deskriptor wajah, tanpa ArcFace, tanpa presensi, tanpa perubahan model/threshold/resolusi/parameter tracker/dependency utama).

---

## 1. Tujuan Tahap 4B
Memverifikasi bahwa pipeline laboratorium (`Engine`, `FaceDetector`, `AnonymousTracker`, `FastAPI`) tangguh terhadap siklus hidup berulang dan gangguan operasional nyata (putus kamera, driver terblokir, error inferensi GPU/tracker, dan shutdown paksa), serta selalu melepas resource secara aman tanpa kebocoran thread, kebocoran memori, maupun kebocoran state antar-sesi.

---

## 2. Rancangan 6 Skenario Pengujian (`R1`–`R6`)

### R1 — Siklus Start/Stop Berulang (10 Siklus Berturut-turut)
- **Metode**: menjalankan 10 siklus penuh `start() -> running -> stop()` menggunakan synthetic capture pada `Engine` nyata (offline, tanpa webcam) serta verifikasi opsional 3 siklus singkat pada webcam fisik (hanya bila mendapat ACC fisik terpisah).
- **Yang diverifikasi**: `state` kembali ke `stopped` di setiap akhir siklus, `0` thread yatim (`cv-camera` & `cv-ai` tidak hidup), `capture.released == True`, `observation is None`, `session` unik pada setiap siklus, dan pertumbuhan RSS antar-siklus terkendali.

### R2 — Perpindahan Mode Cepat Berulang (10 Siklus `monitoring ↔ lab_active`)
- **Metode**: saat `Engine` aktif dengan objek sintetis bergerak, lakukan 10 perpindahan mode cepat `lab_active -> monitoring -> lab_active`.
- **Yang diverifikasi**: setiap segmen `monitoring` memiliki `detection_ms = 0`, `tracking_ms = 0`, `face_count = None`, `observation = None`; setiap kembali ke `lab_active` menghasilkan `session` baru dan `0` track lama yang terbawa (isolasi `(generation, session)` ketat).

### R3 — Perpindahan Backend Berulang (`onnxruntime_cpu ↔ openvino_gpu_fp32`, 3–5 Siklus)
- **Metode**: pada `work/openvino-bench-venv` (saat `state = stopped`), lakukan 3–5 siklus `POST /api/backend` bolak-balik antara `onnxruntime_cpu` dan `openvino_gpu_fp32`, ditambah uji penolakan `HTTP 409` saat kamera sedang berjalan.
- **Yang diverifikasi**: `close()` melepas runtime lama sebelum memuat runtime baru, `fallback_active = False` saat GPU tersedia, `execution_device = ['GPU.0']` & `actual_precision = FP32`, serta RSS tidak menumpuk tak terkendali antar-pergantian.

### R4 — Fault Injection Kamera (Gagal Buka, Putus Baca Tengah Sesi, & Driver Terblokir `stop_pending`)
- **Metode**: simulasi 3 kegagalan kamera pada `Engine`:
  1. `isOpened() == False` saat `start()` → `state = error`/`stopped`, pesan error jelas, tidak ada thread tersisa.
  2. `read()` mengembalikan `(False, None)` di tengah sesi `lab_active` → worker berhenti bersih, `capture.release()` terpanggil, `tracker.reset()` terpanggil, dan sesi baru dapat dimulai kembali (*recovery*).
  3. `read()` memblokir lebih lama dari timeout `stop()` → `state = stop_pending` dilaporkan (`HTTP 409`), `start()` kedua ditolak, dan setelah driver bebas, state dapat pulih bersih.

### R5 — Fault Injection Detektor GPU & Tracker
- **Metode**:
  1. Exception mendadak saat inferensi `openvino_gpu_fp32` → kamera dilepas bersih, tracker direset, dan fallback eksplisit ke `onnxruntime_cpu` tercatat pada status & log.
  2. Exception mendadak pada `AnonymousTracker.update()` → kamera dilepas bersih, error tercatat, tidak ada *deadlock* lock, dan sesi baru tetap dapat berjalan.

### R6 — Shutdown Bersih (`lifespan` / `engine.close()`) & Regresi Penuh
- **Metode**: verifikasi shutdown FastAPI `lifespan` memanggil `engine.close()` dengan pelepasan capture, detektor, dan tracker, diikuti regresi penuh seluruh automated tests (`34` tes lama + tes baru Tahap 4B) pada `.venv` utama maupun `work/openvino-bench-venv`.

---

## 3. Kriteria Kelulusan Terukur Tahap 4B (`R1`–`R6`)
| Kode | Kriteria | Target Kelulusan |
|---|---|---|
| **R1** | Start/Stop 10 Siklus | 10/10 siklus `stopped` bersih, `0` thread yatim, `10` session unik, `100%` capture released |
| **R2** | Mode Switch Cepat 10 Siklus | `0` kebocoran track/observasi lintas sesi, `0` AI/tracking pada semua segmen `monitoring` |
| **R3** | Backend Switch CPU ↔ GPU | 100% pergantian sukses tanpa fallback saat `stopped`, `HTTP 409` saat `running`, RSS stabil |
| **R4** | Pemulihan Gangguan Kamera | Gagal buka, putus baca, dan `stop_pending` ditangani tanpa crash/deadlock & dapat pulih |
| **R5** | Pemulihan Gangguan Detektor/Tracker | Error GPU memicu fallback eksplisit ke CPU; error tracker melepas kamera & mereset state |
| **R6** | Regresi & Integritas | 100% automated tests (lama + baru) PASS di kedua venv; `.venv` hash & model SHA-256 utuh |

---

## 4. Batasan Wajib
- Tidak mengubah model YOLOv8n-face, input `640`, threshold `0.4`/`0.45`, resolusi `1080p`, parameter Deep SORT, maupun dependency `.venv` utama.
- Tetap dalam ruang lingkup laboratorium anonim (tanpa deskriptor wajah, tanpa ArcFace, tanpa presensi).
- Tidak menyalakan webcam fisik otomatis dan tidak menghapus bukti Tahap 1–4A.
- **Belum dimulai** — menunggu ACC pengguna sebelum pembuatan skrip uji dan eksekusi Tahap 4B.
