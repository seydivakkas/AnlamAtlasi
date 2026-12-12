# Arama Kalitesi Değerlendirme Raporu (BM25 · Bilge · Hibrit)

- **Belge sayısı:** 31
- **Sorgu sayısı:** 15
- **Ana metrik:** `Hit@5` (ilk 5 sonuçta en az bir doğru eşleşme oranı)
- **Bilge model SHA-256:** `764f1f7d479ab1b9…` (Cihaz: `cuda`)

## Genel Karşılaştırma

| Yöntem | Sorgu | Hit@5 | Hit@1 | MRR@5 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 15 | 93.3% | 93.3% | 0.933 |
| Bilge | 15 | 100.0% | 100.0% | 1.000 |
| Hibrit (RRF) | 15 | 100.0% | 100.0% | 1.000 |

## Alt Kırılımlar (Hit@5)

| Kırılım | Sorgu | BM25 Hit@5 | Bilge Hit@5 | Hibrit (RRF) Hit@5 |
| --- | ---: | ---: | ---: | ---: |
| Genel | 6 | 100.0% | 100.0% | 100.0% |
| Hata kodu | 3 | 100.0% | 100.0% | 100.0% |
| Yazım yanlışı | 4 | 75.0% | 100.0% | 100.0% |
| Olumsuzluk | 4 | 75.0% | 100.0% | 100.0% |
