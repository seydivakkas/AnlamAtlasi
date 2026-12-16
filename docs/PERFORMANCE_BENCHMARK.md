# AnlamAtlası — Performans ve Bellek Benchmark Raporu

Bu rapor, mevcut **her sorguda modeli yükle-kapat (`load_per_query`)** mimarisi ile **oturum boyunca bellekte tutma (`in_memory_cache`)** yaklaşımının gerçek donanım üzerindeki ölçümlerini karşılaştırır.

## Ölçüm Ortamı (Gerçek Tespit)

- **Platform:** Windows-11-10.0.26300-SP0
- **İşlemci:** Intel64 Family 6 Model 183 Stepping 1, GenuineIntel (28 mantıksal çekirdek)
- **Sistem RAM:** 31.71 GiB
- **GPU durumu:** CUDA available
- **GPU:** NVIDIA GeForce RTX 4070 Laptop GPU (8.00 GiB VRAM)
- **Model:** Bilge-embedding-1B (`764f1f7d479ab1b9…`, cihaz: `cuda`)

## Karşılaştırma Tablosu (1.000 ve 10.000 Kayıt)

| Kayıt | Mimari | İlk Açılış (sn) | P50 Gecikme (ms) | P95 Gecikme (ms) | Tepe RAM (GiB) | Tepe VRAM (GiB) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1,000 | Her sorguda yükle-kapat | 7.69 | 10102.5 | 10837.2 | 1.44 | 2.37 |
| 1,000 | Bellekte tut (in-memory) | 10.81 | 45.3 | 49.3 | 1.44 | 2.37 |
| 10,000 | Her sorguda yükle-kapat | 11.14 | 10939.0 | 11110.3 | 1.52 | 2.37 |
| 10,000 | Bellekte tut (in-memory) | 10.57 | 57.0 | 156.8 | 1.52 | 2.37 |

## Mühendislik Özeti (Hız Kazancı vs. Bellek Maliyeti)

- **1,000 kayıt (indeks matrisi: 7.8 MiB):** Bellekte tutma yaklaşımı P95 sorgu gecikmesini **10837.2 ms → 49.3 ms** düzeyine indirerek **219.9× hızlanma** (sorgu başına ~10788 ms kazanç) sağladı, oturum boyu tutulan VRAM: **2.37 GiB**.
- **10,000 kayıt (indeks matrisi: 78.1 MiB):** Bellekte tutma yaklaşımı P95 sorgu gecikmesini **11110.3 ms → 156.8 ms** düzeyine indirerek **70.9× hızlanma** (sorgu başına ~10953 ms kazanç) sağladı, oturum boyu tutulan VRAM: **2.37 GiB**.
