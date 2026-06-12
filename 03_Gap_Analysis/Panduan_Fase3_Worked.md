# PANDUAN FASE 3 (WORKED) — Gap & Novelty
# Untuk pembelajaran. Bagian "PERNYATAAN FINAL" tetap kamu yang tulis.

## 1. Apa itu gap & novelty (jangan dilewati)
- **Gap** = sesuatu yang penelitian sebelumnya BELUM/KURANG kerjakan, dan kamu temukan
  setelah MEMBACA, bukan menebak. Bukti = baris di Comparison Matrix.
- **Novelty** = cara kamu mengisi gap itu. Harus turun langsung dari gap.
- Aturan: kalau ada penguji tanya "gap ini dari paper mana?", kamu harus bisa tunjuk
  baris di matrix-mu. Kalau tidak bisa -> gap-nya belum sah.

## 2. Rantai penalaran (template berpikir)
Observasi (matrix) -> Pola (banyak paper sama-sama X) -> Gap (yang belum dikerjakan)
-> Novelty (caramu) -> Bukti terukur (metrik yang membuktikan novelty berhasil).

## 3. WORKED EXAMPLE — water potability
> Status: KANDIDAT dari ABSTRAK. WAJIB divalidasi dari full paper sebelum dipakai.
> Kalau setelah baca ternyata polanya beda, gap-mu ikut berubah. Itu normal & benar.

### Pola yang teramati (cek lagi saat baca):
- P1: akurasi loncat 70% (pipeline jujur #2,#5) -> 97-100% (#3,#6,#7) di dataset sama.
- P2: 38.6% baris punya missing value; mayoritas paper drop/mean-impute, tak bandingkan strategi.
- P3: sedikit yang sediakan pipeline reproducible / deployment.

### Tiga arah gap (pilih, jangan ambil semua):
**A. Rigor metodologi (KUAT)**
- Gap: belum ada benchmark leakage-safe yang adil pada dataset ini; banyak angka diduga inflated.
- Novelty: pipeline leakage-safe + DEMONSTRASI eksperimental bahwa leakage menggelembungkan metrik.
- Bukti terukur: selisih AUC pipeline-bocor vs leakage-safe (mis. "akurasi turun dari 0.99 ke 0.70 setelah dibetulkan").

**B. Imputasi (KUAT, mudah diimplementasi)**
- Gap: pengaruh strategi imputasi (median/KNN/iterative) belum diuji sistematis padahal missing 38.6%.
- Novelty: perbandingan strategi imputasi x model, dengan CV.
- Bukti terukur: tabel AUC/F1 per strategi imputasi.

**C. Deployment (LEMAH sebagai gap — jangan jadi gap utama)**
- Maksimal jadi kontribusi tambahan / poin bonus, bukan inti kebaruan.

### Rekomendasi: gabung A + B
"Studi terdahulu cenderung (i) melaporkan performa yang terinflasi akibat pipeline bocor,
atau (ii) tidak menangani missingness tinggi secara sistematis. Penelitian ini membangun
pipeline leakage-safe yang membandingkan strategi imputasi dengan model ter-tuning, sekaligus
mengukur dampak leakage." -> beda dari heart disease (Nasywan), dan eksperimennya konkret.

## 4. Cara VALIDASI sebelum commit (minimal effort)
Untuk tiap paper ⚠️ (#3,#6,#7), buka bagian Methods/Preprocessing, cari urutan:
- SMOTE / imputasi dilakukan SEBELUM atau SESUDAH train-test split?
  - SEBELUM split -> bocor -> mendukung gap A.
  - SESUDAH split saja -> tidak bocor -> gap A melemah, geser ke B.
Untuk gap B: cek apakah ada paper yang membandingkan >1 strategi imputasi. Kalau tak ada -> B sah.

## 5. PERNYATAAN FINAL (INI KAMU YANG TULIS — setelah validasi)
Jangan salin kalimat di atas mentah. Tulis pakai bahasamu, sebut paper pendukung.

> Research Gap (tulis sendiri, sebut minimal 3 paper bukti):
> ........................................................................

> Novelty (turun langsung dari gap di atas):
> ........................................................................

> Bukti terukur yang akan kupakai untuk membuktikan novelty:
> ........................................................................

## 6. Self-check sebelum lanjut Fase 4
- [ ] Tiap klaim gap bisa kutunjuk ke baris Comparison Matrix
- [ ] Novelty jelas beda dari semua paper di matrix
- [ ] Aku bisa jelaskan gap & novelty ini tanpa baca catatan (siap viva)
- [ ] Bukti terukurnya realistis diimplementasi di Fase 5
