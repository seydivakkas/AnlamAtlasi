---
name: scientific-dashboard-design
description: S03 — AnlamAtlası profesyonel bilimsel analiz arayüzü tasarımı. Sade, yüksek veri yoğunluklu, Türkçe, masaüstü odaklı (1366x768 ve 1920x1080) UI/UX standartları.
---

# S03 — scientific-dashboard-design

## Amaç

AnlamAtlası arayüzünü sıradan bir Streamlit demo görünümünden çıkarıp yüksek veri yoğunluğuna uygun, okunabilir, tutarlı ve özgün bir Türkçe bilimsel embedding araştırma yazılımı tasarımına kavuşturmak.

## Tetiklenme Koşulları

- Çalışma alanı düzeni, tipografi, renk paleti, boşluk sistemi, navigasyon veya kontrol yerleşimi tasarlanırken/iyileştirilirken.
- 1366×768 veya 1920×1080 masaüstü çözünürlüklerinde görsel hiyerarşi ve okunabilirlik denetlenirken.
- Boş durum, yükleniyor, hata ve başarı bildirimleri standardize edilirken.

## İlgili Kaynak Dosyaları

- `app.py` — Sayfa yapılandırması (`layout="wide"`), sol navigasyon (`st.sidebar.radio`), etkin veri göstergesi.
- `anlamatlasi/projection_ui.py`, `anlamatlasi/atlas_ui.py`, `anlamatlasi/dashboard_ui.py`, `anlamatlasi/linked_ui.py`.
- `anlamatlasi/visualization_ui.py`, `anlamatlasi/clustering_ui.py`, `anlamatlasi/density_ui.py`.
- `anlamatlasi/similarity_ui.py`, `anlamatlasi/linguistic_ui.py`, `anlamatlasi/performance_ui.py`, `anlamatlasi/persistence_ui.py`, `anlamatlasi/advanced_ui.py`.
- `docs/UI_REVIEW.md` ve `docs/UI_FEATURE_MAP.md` (oluşturulacak/güncellenecek arayüz belgeleri).

## Uygulanacak Yöntemler

1. **Masaüstü bilimsel düzen:** Kalıcı sol navigasyon, geniş ana analiz alanı, gerektiğinde açılıp kapanabilen bağlamsal kontrol paneli ve grafiklerin hemen yanında konumlandırılmış ilgili ayarlar.
2. **Görsel disiplin:** Net renk kontrastı (WCAG AA), veri görselleştirme için ayırt edilebilir kategorik palet (`#4285F4`, `#159F91`, `#D99130`, `#9474D0`, `#C65B43` ve tutarlı nötr yüzeyler), tabular sayı hizalaması (`tabular-nums`) ve dengeli yoğunluk.
3. **Türkçe bilimsel terminoloji:** Tüm butonlar, başlıklar, ipuçları, hata mesajları ve boş durum metinleri anlaşılır, tutarlı Türkçe olmalı; 2B koordinatların anlamsal benzerlik skoru olmadığı uyarısı (`atlas_ui.py`, `projection_ui.py`) korunmalıdır.
4. **Sıfır gereksiz sayfa geçişi:** Tek bir analiz akışı için kullanıcıyı çalışma alanları arasında gidip gelmeye zorlama; veri durumu, model durumu ve aktif filtre özetini görünür tut.
5. **Kullanıcı onayı:** İlk aşamada mevcut çalışan arayüzü kullanıcıyla birlikte incele; toplu görsel değişiklikleri ancak kullanıcı onayladıktan sonra uygula.

## Yasaklar

- Aşırı yuvarlak köşeler, neon/dekoratif gradyanlar, gereksiz gölgeli kart yığınları ve jenerik "AI dashboard" şablonları.
- Dış CDN'lerden Google Fonts, ikon paketi veya harici CSS/JS yüklemek (çevrimdışı çalışma ihlali).
- Apple Embedding Atlas'ın marka görsellerini veya logosunu taklit etmek.
- İşlevsiz dekoratif butonlar veya sahte metrikler göstermek.

## Kabul Kriterleri

- 1366×768 ve 1920×1080 çözünürlüklerinde yatay taşma, üst üste binen kontrol veya kesilen etiket bulunmaz.
- Altı çalışma alanının tamamında tutarlı başlık hiyerarşisi, boş durum yönlendirmesi ve Türkçe etiketleme vardır.
- Tüm CSS/font/ikon varlıkları %100 yerel ve çevrimdışı çalışır.

## Doğrulama Komutları

```powershell
.venv\Scripts\python.exe -m unittest tests.test_visualization_ui tests.test_performance_ui tests.test_persistence_ui -v
```
