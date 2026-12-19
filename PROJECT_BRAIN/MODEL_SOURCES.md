# Sumber model dan runtime
## Update Tahap 5C (`D054`) — Evaluasi Terisolasi Facial Landmark `landmarks-regression-retail-0009` (Di Luar Git, Tidak Dipasang ke Server)
- **Model**: `landmarks-regression-retail-0009` (OpenVINO IR v11, presisi FP32)
- **Sumber resmi**: OpenVINO Open Model Zoo 2022.1 (`https://storage.openvinotoolkit.org/repositories/open_model_zoo/2022.1/models_bin/3/landmarks-regression-retail-0009/FP32/`)
- **Lokasi penyimpanan pengujian**: di luar Git pada `C:\Users\MAHTUM\Documents\Codex\2026-12-08\files-pasted-by-the-user-master\work\eval_models\landmark\` (**tidak** dimasukkan ke `models/` ataupun `.venv` utama)
- **Berkas & Checksum SHA-256 terverifikasi (`D054`)**:
  - `landmarks-regression-retail-0009.xml`: `51.883` B | SHA-256 `4664b6785c1454c25483d008a6a542bd95aec4f7d6269106b351b31999979600`
  - `landmarks-regression-retail-0009.bin`: `762.464` B | SHA-256 `0700711ab6d1a738cc16fafda2b040de8e9e0cc8b13430ee3ddd6abbe8c81969`
- **Lisensi model**: **Apache License 2.0** (permisif)
- **Kontrak & Prapemrosesan IR**: Input `0` (`float32 [1, 3, 48, 48]`, BGR `[0..255]`, `Multiply_2806 + Add` tertanam di IR) → Output `95` (`float32 [1, 10, 1, 1]`, 5 pasang `(x,y)` ter-normalisasi `[0,1]`: `left_eye, right_eye, nose, left_lip, right_lip`).
- **Status integrasi aplikasi**: **MODEL VERIFIED (terisolasi `work/openvino-bench-venv`, `6/6` gerbang `L1`–`L6` `PASS`)**; belum dipasang ke pipeline kamera `cv_lab/` dan tidak dihubungkan ke `ArcFace` atau presensi.

## Update Tahap 5B (`D049`) — Evaluasi Terisolasi Kandidat ArcFace `w600k_mbf.onnx` (Di Luar Git, Tidak Dipasang ke Server)
- **Sumber resmi**: `https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip` (`14.969.382` byte, `SHA-256: 57d31b56b6ffa911c8a73cfc1707c73cab76efe7f13b675a05223bf42de47c72`).
- **Model diuji terisolasi**: `w600k_mbf.onnx` (MobileFaceNet, `13.616.099` byte, `SHA-256: 9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f`), disimpan lokal di luar Git pada `work/eval_models/arcface/` (tidak dimasukkan ke `models/` atau paket source-only).
- **Lisensi**: kode repositori InsightFace **MIT**; bobot pre-trained (`w600k_mbf.onnx`) berlisensi **Non-Commercial Research Only**.
- **Kontrak tensor terverifikasi**: `input.1 float32 ['None', 3, 112, 112]` → `516 float32 [1, 512]`. Hanya diuji inferensi sintetis nonbiometrik terisolasi (`D049`); **belum diintegrasikan** ke `cv_lab/` dan **bukan** bukti akurasi pengenalan identitas.

## Update Tahap 3A — Audit Model Appearance Generik & Deep SORT Spasial-Temporal
- **Library tracker**: `deep-sort-realtime 1.3.2` (MIT, `https://github.com/levan92/deep_sort_realtime`) sudah terpasang pada `.venv` utama maupun `work/openvino-bench-venv`.
- **Audit MobileNetV2 ONNX standar**: model klasifikasi standar seperti `mobilenetv2-12.onnx` (ONNX Model Zoo) mengeluarkan *logits* klasifikasi 1.000 kelas (`[1, 1000]`), **bukan** vektor deskriptor fitur generik. Oleh karena itu, model klasifikasi tidak dipasang dan **ditolak secara eksplisit** oleh kontrak `AnonymousTracker` (`output_contract == "feature_descriptor_vector"`, `non_biometric_only == True`, penolakan dimensi keluaran `1000`).
- **Mode aktif untuk wajah di laboratorium**: `AnonymousTracker` berjalan dalam mode **`spatial_temporal`** (Kalman Filter + IoU, tanpa ekstraksi crop/deskriptor wajah dan tanpa bobot ONNX tambahan) sesuai batasan nonbiometrik anonim.

## Update checkpoint 0.2 — model yang dipasang
YOLOv8n-face Lindevs release 1.0.1: https://github.com/lindevs/yolov8-face/releases/tag/1.0.1. SHA-256 cocok dengan README publisher: 8d0bfb0c3383c5bd7a78dd24ef79a21e2aa456619b6ab5e53867092d1c7dc414.
Tensor aktual images float32 [1,3,640,640] -> output0 float32 [1,5,8400]. Metadata: task detect, names {0: face}, author Ultralytics, version 8.3.27, license AGPL-3.0, description trained on widerface.yaml. Repository MIT dicatat terpisah; lihat THIRD_PARTY_NOTICES.md. Tidak mengganti model penelitian dengan detektor lain.
Uji real-weight blank input dan screenshot pengguna berhasil, bukan evaluasi akurasi. Threshold confidence .4, NMS IoU .45 masih NOT CALIBRATED. Model tidak diunggah atau dipublikasikan.

## Catatan audit awal 0.1 (historis)
Diperiksa 8 Desember 2026. Tidak ada bobot diterima/diunduh dalam checkpoint ini.
- YOLOv8 architecture: https://docs.ultralytics.com/models/yolov8/
- Kandidat face + landmark: https://github.com/derronqi/yolov8-face — halaman repositori menyatakan GPL-3.0. Bukan konfirmasi lisensi tiap bobot. Output landmark bukan kontrak adapter [1,5,N]; perlu audit/export terpisah. Tidak dipilih secara otomatis.
- Deep SORT runtime: https://github.com/levan92/deep_sort_realtime — MIT https://github.com/levan92/deep_sort_realtime/blob/master/LICENSE . API update_tracks menerima raw detections dan embeddings. Descriptor generic belum tersedia.
- ONNX Runtime OpenVINO: https://onnxruntime.ai/docs/execution-providers/OpenVINO-ExecutionProvider.html . Dukungan provider bukan bukti akselerasi pada i3-N305; belum diinstal/diuji.
Lisensi code repository tidak otomatis sama dengan bobot/dataset. Simpan source URL revisi, lisensi bobot, tanggal review dan SHA-256 sebelum load. Manifest bukan alat verifikasi hukum otomatis.

