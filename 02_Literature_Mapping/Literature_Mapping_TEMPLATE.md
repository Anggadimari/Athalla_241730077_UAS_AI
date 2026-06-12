# LITERATURE MAPPING — Water Potability Classification

> **Cara pakai:** kolom deskriptif & reputasi sudah diisi dari pencarian. Tugasmu:
> (1) ambil PDF & BACA, (2) konfirmasi/koreksi kolom Dataset/Metode/Hasil dari isi
> sebenarnya, (3) isi **Kelebihan & Kekurangan** di `Comparison_Matrix_TEMPLATE.md` &
> `Ringkasan_Literatur_TEMPLATE.md` — bagian itu yang dinilai, tidak boleh disalin.
>
> ⭐ = pakai dataset 3.276-baris yang sama | ⚠️ = curiga data leakage (cek!)
> | (cek) = info tak ada di abstrak, isi dari full paper.
>
> **Reputasi diverifikasi 12 Jun 2026 via Scimago/Scopus.** ✅ = terverifikasi.
> Tetap screenshot bukti Scimago saat submit (quartile bisa berubah per tahun/kategori).

| No | Tahun | Penulis | Venue & Reputasi | Dataset | Metode | Hasil utama | Flag |
|----|-------|---------|------------------|---------|--------|-------------|------|
| 1 ⭐ | 2025 | Kamath et al. | ETASR 15(2) — **Scopus Q2** (Engineering, 2024) ✅ | Water Potability, 3.276 baris | EDA + ensemble RF+KNN (weighted voting) | akurasi (cek) | usulan ensemble |
| 2 ⭐ | 2026 | Alsabet et al. | ETASR — **Scopus Q2** (Engineering) ✅ | Water potability (fisikokimia) | Pipeline anti-leakage: stratified split + mean imputation + standardisasi + SMOTE + grid search + 5-fold CV (RF/LR/DT/AdaBoost/KNN/SVC/GBC) | (cek) | paling mirip arah metodemu |
| 3 ⭐ | 2025 | (cek) | MDPI Applied Sciences 15(13):7262 — **Scopus Q2** (Computer Science Applications; Q1 di beberapa kategori teknik) ✅ | Water potability (fisikokimia) | Transformer frameworks + classical ML | XGBoost presisi 100%, F1 0.99, specificity 1.0 | ⚠️ leakage |
| 4 ⭐ | 2026 | (cek) | MDPI Sustainability 18(4):1721 — **Scopus Q1** (CS misc / Env Sci misc; Q2 Environmental Sciences) ✅ | Water potability | Extra Trees + SMOTE-ENN + Explainable AI | akurasi 0.87 (kelas potable: P0.85 / R0.95 / F1 0.90) | XAI |
| 5 ⭐ | 2025 | (cek) | Elsevier/ScienceDirect — nama jurnal & quartile **BELUM terverifikasi** ⚠️ cek di DOI | Public water potability | SVM, Random Forest | RF: akurasi 70%, presisi 72%, ROC-AUC 75% | pipeline jujur |
| 6 | (cek) | (cek) | IEEE (PROSIDING, doc 10017579) — venue IEEE; konferensi, bukan jurnal; tahun cek | Water quality (eksperimen) | DT, KNN, SVM, RF, LightGBM | LightGBM 99.74% | ⚠️ leakage |
| 7 | (cek) | (cek) | IEEE (PROSIDING, doc 9689727) — konferensi; tahun cek | Water potability | DT vs Naïve Bayes, k-fold CV | DT terbaik 97.23% | ⚠️ leakage |
| 8 | (cek) | (cek) | Springer (book chapter) — publisher kuat; indeks/quartile **cek** | Fisikokimia | Beberapa algoritma ML | screening cepat on-site (angka cek) | — |
| 9 | 2023 | Hussein et al. | MDPI Water 15(20):3540 — **Scopus Q1** (Water Sci & Tech / Aquatic Science) ✅ | Water Quality Index | Algoritma ML untuk WQI | (cek) | terkait (WQI, bukan potability biner) |
| 10 | 2024 | Karthick et al. | J. Water & Climate Change (IWA) 15(2):431–452 — Scopus terindeks; quartile **BELUM terverifikasi** ⚠️ | Water quality | ML + data augmentation | (cek) | relevan ke imputasi/augmentasi |
| 11 | 2025 | (cek) | MDPI Water 17(15):2243 — **Scopus Q1** ✅ | — (REVIEW) | Review model ML & statistik | mengidentifikasi research gap bidang ini | REVIEW — Related Works saja, JANGAN dihitung 10 primary |

## Catatan reputasi (terverifikasi 12 Jun 2026)
- **ETASR**: Scopus + Scimago **Q2 (Engineering)** 2023 & 2024. Aman.
- **MDPI Water**: **Q1** (Aquatic Science, Water Science & Technology, Geography). Aman.
- **MDPI Sustainability**: best **Q1** (Geography/Planning, Env Sci misc, CS misc); **Q2** Environmental Sciences.
- **MDPI Applied Sciences**: best **Q2** (Computer Science Applications); **Q1** beberapa kategori teknik.
- **Belum saya verifikasi (kamu cek sendiri di Scimago):** jurnal Elsevier #5, IEEE #6 & #7 (prosiding), Springer chapter #8, IWA J. Water & Climate Change #10.

## Akses baca
- **Open access (gratis):** semua MDPI (#3,#4,#9,#11), ETASR (#1,#2). Langsung dari DOI.
- **Mungkin paywall:** Elsevier #5, IEEE #6/#7, Springer #8, IWA #10 → pakai akses kampus / Google Scholar / minta ke penulis (ResearchGate).

## DOI / Link
1. https://doi.org/10.48084/etasr.8904
2. https://doi.org/10.48084/etasr.16495
3. https://doi.org/10.3390/app15137262
4. https://doi.org/10.3390/su18041721
5. https://www.sciencedirect.com/science/article/pii/S2667010025000496
6. https://ieeexplore.ieee.org/document/10017579/
7. https://ieeexplore.ieee.org/document/9689727/
8. https://doi.org/10.1007/978-3-032-04222-4_43
9. https://doi.org/10.3390/w15203540
10. https://doi.org/10.2166/wcc.2023.403
11. https://doi.org/10.3390/w17152243

## Checklist sebelum lanjut ke Gap Analysis
- [ ] Untuk #5,#6,#7,#8,#10: verifikasi reputasi/quartile di Scimago, catat hasilnya
- [ ] Minimal 10 paper PRIMARY bereputasi terkonfirmasi bisa diakses & dibaca
- [ ] Kolom (cek) diisi dari full paper, bukan abstrak
- [ ] Tiap ⚠️: konfirmasi leakage (urutan SMOTE/imputasi vs train-test split)
- [ ] Comparison Matrix (kelebihan/kekurangan) terisi dengan analisismu sendiri
