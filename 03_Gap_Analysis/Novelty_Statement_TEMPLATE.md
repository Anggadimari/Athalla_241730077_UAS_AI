# NOVELTY STATEMENT — Water Potability

> **Dinilai 15%. Kamu yang rumuskan.** Novelty WAJIB turun dari research gap.
> Kalau gap-mu "belum ada perbandingan imputasi", novelty-mu harus menjawab itu.

## Syarat novelty (cek sendiri)
- [ ] Berasal langsung dari gap yang sudah dibuktikan
- [ ] Realistis & bisa diimplementasi dalam waktu kuliah
- [ ] Terukur (ada metrik yang membuktikan ia lebih baik dari baseline)
- [ ] Jelas bedanya dengan paper yang sudah ada

## Arah yang LAYAK dipertimbangkan (kamu pilih & finalkan, jangan telan mentah)
Contoh kombinasi yang konsisten dengan data:
- Perbandingan sistematis strategi imputasi (median / KNN / iterative) +
  ensemble ter-tuning (mis. XGBoost/Stacking + Optuna) vs baseline sederhana,
  dievaluasi dengan stratified k-fold dan ROC-AUC.

Tapi: kalau teman sekelas (mis. Nasywan) sudah pakai XGBoost+Optuna di proyek heart disease, JANGAN
identik. Diferensiasi minimal salah satu: fokus imputasi, atau metode ensemble
berbeda (mis. stacking), atau tambahan deployment + analisis fitur.

## Rumusan Novelty (TULIS SENDIRI)
> Novelty: ............................................................
>
> Kenapa belum dilakukan paper lain: ..................................
