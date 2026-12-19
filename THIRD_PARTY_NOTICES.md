# Atribusi model dan dependency

## YOLOv8n-face Lindevs
- Publisher/release: https://github.com/lindevs/yolov8-face/releases/tag/1.0.1
- Model: yolov8n-face-lindevs.onnx, SHA-256 8d0bfb0c3383c5bd7a78dd24ef79a21e2aa456619b6ab5e53867092d1c7dc414.
- Metadata bobot menyatakan **AGPL-3.0 License**, author Ultralytics, version 8.3.27, trained on widerface.yaml, class face. Teks lisensi disimpan di licenses/Ultralytics-AGPL-3.0.txt; sumber https://github.com/ultralytics/ultralytics/blob/v8.3.27/LICENSE.
- Repositori penerbit pada revision c6a3deef371922dfc2f6e4f25a91e999e781c71d mencantumkan MIT, Copyright (c) 2023 Lindevs. Teks di licenses/Lindevs-MIT.txt. File LICENSE tidak tersedia pada tag 1.0.1 saat diambil; karena itu kedua sumber dicatat terpisah, bukan menganggap bobot bebas dari AGPL.
- README penerbit menyebut WIDERFace dan initial weights YOLOv8. Tidak ada dataset diunduh dalam proyek ini. Tidak ada klaim bahwa hak dataset dan bobot sama dengan lisensi kode.
- Review pada checkpoint ini untuk eksperimen deteksi anonim lokal. Kewajiban distribusi atau deployment aplikasi terintegrasi harus tetap mengikuti lisensi terkait; tidak ada pengubahan lisensi proyek utama Antigravity dan tidak ada publikasi layanan.
- ZIP source-only tidak memuat bobot. Installer mengunduh langsung dari publisher dengan checksum terkunci. Model tidak dimodifikasi, metadata lisensi dipertahankan.

## Runtime & Bobot Evaluasi Terisolasi (Di Luar Git & Paket ZIP)
ONNX Runtime CPU digunakan untuk inference tanpa pemasangan PyTorch/Ultralytics ke server (dengan OpenVINO GPU FP32 opsional pada environment terisolasi `work/openvino-bench-venv`). Deep SORT memakai `deep-sort-realtime 1.3.2` (MIT) dalam mode asosiasi spasial-temporal (Kalman Filter + IoU) tanpa pemasangan bobot model appearance tambahan dan tanpa ekstraksi deskriptor wajah.

Selain bobot produksi `yolov8n-face-lindevs.onnx`, dua model evaluasi teknis terisolasi disimpan secara lokal di luar Git (`work/eval_models/`, **tidak** disertakan dalam `models/`, `.venv`, maupun paket ZIP *source-only*):
- **ArcFace (`w600k_mbf.onnx`)**: dari arsip resmi InsightFace `buffalo_sc.zip` (`SHA-256: 9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f`), lisensi **Non-Commercial Research Only**; hanya diuji pada tensor sintetis nonbiometrik terisolasi (`Tahap 5B–5B.2`) dan **tidak** terintegrasi ke pipeline kamera.
- **Facial Landmark (`landmarks-regression-retail-0009.xml/.bin`)**: dari OpenVINO Open Model Zoo `2022.1/models_bin/3/.../FP32/`, lisensi **Apache License 2.0**; hanya diuji pada tahap validasi terisolasi (`Tahap 5C`) dan **tidak** terhubung ke `ArcFace` atau presensi.

Library lain tetap mengikuti lisensi masing-masing distribusi dependency.
