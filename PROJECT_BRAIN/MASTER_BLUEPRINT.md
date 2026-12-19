# Arsitektur yang diimplementasikan (`D060`, `v0.3.1` — 18 Desember 2026)
> [!NOTE]
> **Status Aktual (`D060`)**: Catatan Fase 1 di bawah sudah diperbarui oleh Tahap 1–6: capture & AI worker kini berjalan asinkron (latest-frame) dengan Decoupled Preview (`JPEG` + `MJPEG 20 FPS` target), `Deep SORT` aktif dalam mode **`spatial_temporal`** (`max_age=15, n_init=3, max_iou_distance=0,7`, **tanpa** membutuhkan model MobileNet ONNX), `OpenVINO GPU FP32` tersedia opsional di `work/openvino-bench-venv`, dan `GET /api/validation-summary` + `POST /api/arcface/isolated-test` tersedia terpisah dari pipeline kamera. `ArcFace`, *facial landmark*, presensi, dan PostgreSQL 18 tetap **`NOT IMPLEMENTED`**.

## Catatan Arsitektur Awal Fase 1 (Historis)
Browser localhost -> FastAPI -> satu worker kamera OpenCV DirectShow.
Monitoring: capture -> preview JPEG.
Lab aktif: capture -> letterbox -> ONNX Runtime CPU / YOLOv8-face -> NMS -> Deep SORT opsional -> kualitas deskriptif -> preview + JSON.
Deep SORT memerlukan fitur MobileNet generik lokal, bukan ArcFace. Semua descriptor hanya di RAM untuk asosiasi track; dibuang pada stop/reconnect/perubahan mode.
Buffer terbatas: satu JPEG, satu observasi, 1.800 sampel telemetry, 100 log.
Perubahan mode menambah generation; output dari mode lama dibuang. Model dimuat sekali saat startup.
Satu worker serial menjaga urutan frame dan penggunaan resource. Capture asinkron, skipping adaptif, serta OpenVINO belum diterapkan karena belum ada benchmark hardware.
Tidak ada identitas, gallery, tabel siswa, draft presensi, atau sinkronisasi database.

