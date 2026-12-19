# Audit Hardware & Environment (`D060`, `v0.3.1` — 18 Desember 2026)
> [!NOTE]
> **Status Terverifikasi Aktual (Tahap 2A s.d. Tahap 6)**: Perangkat pengujian terukur langsung melalui runtime Python (`psutil`, `onnxruntime`, `openvino`, & probe UI/USB): **`Intel(R) Core(TM) i3-N305`** (`8` cores / `8` logical processors), iGPU **`Intel(R) UHD Graphics`** (`driver 31.0.101.5081`), **RAM total `7,68 GiB`**, Windows `10.0.26300`, Python **`3.11.9`**, drive sistem `C:` & data `D:`, serta kamera USB `1920 × 1080` terverifikasi live ~`15,9 FPS` (`gpu_15m 15,88 AI FPS` vs `cpu_15m 3,45 AI FPS`). Environment aktif adalah `.venv` (ONNX Runtime `1.32.0`) dan `work/openvino-bench-venv` (OpenVINO `2026.5.0`). Model/indeks perangkat USB fisik spesifik di luar resolusi `1920×1080` tetap merujuk kondisi perangkat pengguna.

## Catatan Audit FASE 0 — 8 Desember 2026 (Historis)
## Informasi dari pengguna, belum diverifikasi
Acer Aspire AG14-31P; Intel Core i3-N305; RAM 8 GB 3200 MT/s; Intel UHD; storage 477 GB; Windows 11 64-bit; webcam USB nominal 1920x1080. Tidak membutuhkan Android.
## Observasi eksekusi
Workspace awal hanya outputs/ dan work/. Tidak ditemukan AGENTS.md pada direktori proyek/ancestor yang diperiksa.
python/py PATH mengarah ke alias WindowsApps yang gagal dijalankan.
Python nyata ditemukan: C:/Users/MAHTUM/AppData/Local/Python/pythoncore-3.11-64/python.exe, versi 3.11.9.
uv 0.11.14 tersedia. Environment dibuat di work/cv-venv.
CIM Win32_ComputerSystem/Processor/OperatingSystem/VideoController/PnPEntity gagal karena akses resource tidak tersedia.
Tidak menyimpulkan akses webcam dari keberadaan tool lokal. Webcam tidak diaktifkan oleh agen.
Unduhan PyPI pertama gagal DNS dalam sandbox; retry dengan akses network berhasil.
## Tindakan fisik
Jalankan scripts/audit.ps1 lalu UI kamera. Periksa actual frame dimensions dan reported FPS; kumpulkan CSV di laptop. Status kamera, CPU, GPU, RAM aktual: NOT TESTED.

