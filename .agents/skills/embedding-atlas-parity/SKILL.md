---
name: embedding-atlas-parity
description: S02 — Apple Embedding Atlas işlevsel eşdeğerliği (F22, F23, F25, F31, F46). Çift yönlü bağlantılı grafikler, çoklu çapraz filtreleme, 7 özelleştirilebilir grafik türü, tam etkileşimli WebGPU ve dinamik dashboard geliştirme rehberi.
---

# S02 — embedding-atlas-parity

## Amaç

AnlamAtlası'nı Apple Embedding Atlas'ın işlevsel yetenekleriyle (bağlantılı grafikler, çapraz filtreleme, özelleştirilebilir grafikler, tam etkileşimli WebGPU/OIT ve dinamik dashboard düzenleme) eşdeğer seviyeye taşımak; bunu yaparken AnlamAtlası'nın özgün Türkçe bilimsel kimliğini korumak.

## Tetiklenme Koşulları

- `F22` (Bağlantılı grafikler), `F23` (Çapraz filtreleme), `F25` (Özelleştirilebilir grafikler), `F31` (WebGPU çizim motoru), `F32` (OIT) veya `F46` (Dinamik dashboard) geliştirilirken.
- `docs/EMBEDDING_ATLAS_PARITY.md` içerisinde açık bırakılan eşdeğerlik boşlukları kapatılırken.
- Atlas ile dashboard panelleri arasındaki çift yönlü seçim senkronizasyonu incelenirken.

## İlgili Kaynak Dosyaları

- `docs/EMBEDDING_ATLAS_PARITY.md` — PR #19 sonrası mevcut eşdeğerlik durumu ve açık kalan kalemler.
- `anlamatlasi/dashboard.py` ve `anlamatlasi/dashboard_ui.py` — `KINDS` (7 grafik türü), `validate_layout()`, `combine()`, `load_layout()`, `render_dashboard()`.
- `anlamatlasi/linked_ui.py` ve `anlamatlasi/filtering.py` — `controls()`, `chart_panel()`, `render_summary()`, `filter_records()`, `chart_selection()`.
- `anlamatlasi/atlas.py` ve `anlamatlasi/atlas_ui.py` — `build_atlas()`, `selected_ids()`, `render_atlas()`.
- `anlamatlasi/frontend/webgpu.html` ve `anlamatlasi/advanced_ui.py` — `render_gpu()`, WGSL shader ve WBOIT.
- `tests/test_dashboard.py`, `tests/test_filtering.py`, `tests/test_atlas.py`, `tests/test_advanced.py`.

## Uygulanacak Yöntemler

1. `docs/EMBEDDING_ATLAS_PARITY.md` belgesindeki açık maddeleri tek tek izle:
   - **F22/F23:** Yalnızca `bar`/`scatter`/`line` ile sınırlı olan grafik seçimini diğer grafik türlerine (`histogram`, `box`, `pie`, `heatmap`) ve ters yönlü Atlas → Dashboard senkronizasyonuna genişlet.
   - **F25:** 7 grafik türünde (`bar`, `histogram`, `scatter`, `line`, `box`, `pie`, `heatmap`) eksen, başlık, renk alanı ve toplulaştırma (count/mean/sum/median) seçimlerini gerçek veriyle bağla.
   - **F31/F32:** WebGPU bileşenini önizlemeden çıkarıp pan, zoom, GPU picking, tooltip, tekil/kutu/lasso seçim, FPS ve kaynak temizliği ile tam etkileşimli hale getir; Plotly/WebGL yedeğini koru.
   - **F46:** Sürükle-bırak konumlandırma, yeniden boyutlandırma, genişlik uygulaması (`width`), tam ekran, panel daraltma/genişletme ve tam grafik ayarlarının JSON kaydet/yükle desteğini tamamla.
2. Tüm seçim birleştirmelerinde kararlı `row_id` listesi ve `dashboard.combine(ids, selections, mode)` (`AND`/`OR`) sözleşmesini kullan.
3. Çalışan Python veri/algoritma katmanını yeniden yazma; yalnızca UI/interaksiyon katmanı yetersiz kaldığında özel bileşen (S07) değerlendir.

## Yasaklar

- Apple logosu, marka kimliği, ticari adları veya özgün grafik varlıklarını kopyalamak.
- Seçim bağlantısı olmayan grafik türlerini "bağlantılı" olarak etiketlemek (`dashboard_ui.py` satır 64 gibi dürüst bildirim zorunludur).
- Eşdeğerlik sağlanmadan `docs/EMBEDDING_ATLAS_PARITY.md` veya `registry/acceptance.g01.json` içinde `PASS` iddiasında bulunmak.

## Kabul Kriterleri

- 7 grafik türü de gerçek veriyle hatasız çizilir ve HTML olarak dışa aktarılabilir.
- Atlas ↔ Dashboard ↔ Tablo arasında çift yönlü `row_id` seçimi ve `AND`/`OR` çapraz filtreleme anlık çalışır.
- WebGPU kullanılamadığında Plotly/WebGL yedeği sorunsuz devreye girer ve etkin çizim motoru arayüzde doğru gösterilir.
- Tüm değişiklikler `tests/test_dashboard.py`, `tests/test_filtering.py` ve Playwright testleriyle doğrulanır.

## Doğrulama Komutları

```powershell
.venv\Scripts\python.exe -m unittest tests.test_dashboard tests.test_filtering tests.test_atlas tests.test_advanced -v
```
