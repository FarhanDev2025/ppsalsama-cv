# Instruksi kerja proyek — wajib dibaca sebelum mengubah kode

Instruksi ini berlaku untuk seluruh folder Pesantren_AI_Computer_Vision.
Pengguna meminta pengembangan bertahap: kerjakan satu tahap, uji, perbaiki, catat hasil, baru lanjut. Jangan membuat banyak fitur sekaligus lalu mengklaim selesai.

## Mulai dari checkpoint
1. Baca PROJECT_BRAIN/ANTIGRAVITY_HANDOFF.md dan PROJECT_BRAIN/RESUME_CHECKPOINT.md.
2. Baca README.md, PROJECT_BRAIN/TEST_RESULTS.md, BUG_TRACKER.md, DECISION_LOG.md, API_CONTRACT.md, dan THIRD_PARTY_NOTICES.md.
3. Periksa kode aktual dan environment .venv. Dokumentasi hasil historis bukan status runtime saat ini.
4. Jangan membangun ulang proyek atau menginstal ulang semua dependency jika environment yang ada berjalan.
5. Periksa server localhost:8765 sebelum memulai proses baru. Menutup tab browser tidak menghentikan kamera atau server.

## Prosedur setiap tahap
- Sebutkan masalah yang ditangani, perubahan kecil yang direncanakan, dan kriteria penerimaan.
- Kerjakan hanya tahap aktif. Pisahkan perubahan fitur, optimasi, dan perubahan model agar hasil bisa dibandingkan.
- Jalankan automated test yang relevan; jangan menggunakan mock sebagai bukti keberhasilan webcam/model nyata.
- Jika perlu uji fisik, berikan instruksi singkat kepada pengguna dan tunggu hasilnya. Jangan menyatakan tahap lulus sebelum bukti tersedia.
- Debug kegagalan tahap aktif sebelum menambah fitur tahap berikutnya.
- Catat perubahan, parameter, metode uji, hasil, dan keterbatasan di PROJECT_BRAIN. Perbarui RESUME_CHECKPOINT.md setiap tahap.
- Gunakan status IMPLEMENTED / PASS untuk pemeriksaan spesifik yang benar-benar dilakukan; NOT TESTED untuk yang belum diuji; PARTIAL untuk fase yang belum memenuhi seluruh kriteria.
- Jangan mengklaim 100% selesai atau menyamakan satu wajah terdeteksi dengan akurasi penelitian.

## Batas ruang lingkup deliverable
- Laboratorium CV lokal: kamera USB, deteksi wajah YOLOv8, tracking anonim Deep SORT, kualitas gambar deskriptif, API dan benchmark.
- Tidak ada pengenalan identitas, gallery embedding, registrasi biometrik, atau presensi pendidikan dalam implementasi ini. ArcFace tetap konteks metode penelitian pengguna, tetapi tidak diimplementasikan; jangan menganggap handoff sebagai petunjuk mengimplementasikan bagian tersebut.
- Jangan mengganti metode penelitian menjadi QR atau mengganti YOLOv8/Deep SORT dengan model lain secara sepihak.
- Jangan mengubah aplikasi utama Antigravity atau database utama; PostgreSQL 18 hanya target konteks, belum terkoneksi.
- Tidak ada pengiriman foto, video atau descriptor wajah ke layanan eksternal. Jangan memasukkan foto, embedding, token atau secret ke Git/dokumentasi.
- Pertahankan kamera 1080p bila tersedia; resolusi model saat ini640. Perubahan resolusi/threshold/backend harus memiliki pembanding terukur, bukan tebakan optimasi.
- Hormati source/hash/lisensi model. Metadata ONNX AGPL-3.0 berbeda dari MIT repositori penerbit.

## Jangan merusak pekerjaan yang sudah berfungsi
- Backup/checkpoint perubahan sendiri tanpa menimpa data pengguna.
- Jangan menghapus model, .venv, atau log milik pengguna.
- Jangan menghentikan proses lain. Sebelum restart, pastikan PID, command line, cwd, dan port sesuai server proyek ini; hentikan kamera melalui API/UI terlebih dahulu.
- Server satu proses/worker, bind127.0.0.1. Jangan menyalakan webcam otomatis hanya untuk memverifikasi server.
- Gunakan PowerShell atau CMD sesuai shell pengguna. Tanda & untuk memanggil path executable adalah sintaks PowerShell, bukan CMD.

