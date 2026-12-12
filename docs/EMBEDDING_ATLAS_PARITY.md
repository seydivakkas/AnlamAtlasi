# Embedding Atlas İşlevsel Eşdeğerlik Durumu (PR #19)

Bu belge, AnlamAtlası'nın Apple Embedding Atlas'ın işlevsel yaklaşımına ne ölçüde yaklaştığını özellik bazında özetler. Hiçbir madde için tam eşdeğerlik iddia edilmez.

| Özellik | Tamamlanan | Açık kalan |
| --- | --- | --- |
| **F22 / F23** Bağlantılı grafikler ve çapraz filtreleme | Satır kimliğine dayalı ortak seçim, AND/OR birleştirme, seçili kayıt tablosu ve atlas filtresi. İlk kapsam: çubuk, saçılım ve çizgi grafiği seçimi. | Diğer grafik türlerinde seçim; atlastan dashboard'a ters yönlü eşzamanlama. |
| **F25** Özelleştirilebilir grafikler | Yedi grafik türü, eksen ve başlık seçimi, HTML indirme. | Renk ve toplulaştırma yapılandırması. |
| **F31** WebGPU çizim motoru | Mevcut WebGPU ve OIT altyapısı korundu. | Tam GPU seçimi (picking), kaydırma, yakınlaştırma, tooltip, seçim araçları, FPS ve kaynak yaşam döngüsü bu PR'da hâlâ gerekli. Eşdeğerlik iddiası yoktur. |
| **F46** Dinamik dashboard | Düğmelerle panel ekleme, kaldırma, çoğaltma ve sıralama; düzeni JSON olarak kaydetme, yükleme ve sıfırlama. | Sürükle-bırak, yeniden boyutlandırma, genişliğin uygulanması, tam ekran ve grafik ayarlarının tam olarak saklanması. |

## Kapsam ve kabul durumu

- F01–F45 değişmeden korunur. Onaylı F46, M08 kapsamına eklenmiştir.
- Toplam kabul noktası sayısı 414'tür (46 özellik × 9 kapı).
- Tarayıcı ve fiziksel donanım kabulü yapılmamıştır.
