---
name: linked-dashboard-engineering
description: S05 — Bağlantılı grafikler, çoklu çapraz filtreleme ve dinamik dashboard mühendisliği (F22, F23, F24, F25, F46). Ortak row_id seçim durumu, AND/OR birleştirme ve düzen kalıcılığı.
---

# S05 — linked-dashboard-engineering

## Amaç

AnlamAtlası'ndaki Atlas, Bağlantılı Grafikler (`linked_ui.py`), Dashboard Stüdyosu (`dashboard_ui.py`) ve Veri Tablosu arasında kararlı `row_id` temelli çift yönlü seçim senkronizasyonu, `AND`/`OR` çapraz filtreleme, 7 grafik türü desteği ve kalıcı dinamik panel düzeni sağlamak.

## Tetiklenme Koşulları

- `F22` (Bağlantılı grafikler), `F23` (Çapraz filtreleme), `F24` (Dağılım grafikleri), `F25` (Özelleştirilebilir grafikler) veya `F46` (Dinamik dashboard düzenleme) üzerinde çalışılırken.
- `anlamatlasi/dashboard.py`, `anlamatlasi/dashboard_ui.py`, `anlamatlasi/linked_ui.py` veya `anlamatlasi/filtering.py` değiştirilirken.
- Seçim temizleme, filtre sıfırlama veya dashboard JSON kaydet/geri yükle akışları test edilirken.

## İlgili Kaynak Dosyaları

- `anlamatlasi/dashboard.py` — `KINDS`, `validate_layout()` (en fazla 12 panel, `{id, kind, width}`), `combine(ids, selections, mode)`, `load_layout()` (64 KB sınır).
- `anlamatlasi/dashboard_ui.py` — `render_dashboard()`, panel ekleme/kaldırma/çoğaltma/sıralama, JSON indir/yükle, 7 Plotly Express grafik türü.
- `anlamatlasi/linked_ui.py` — `controls()`, `chart_panel()`, `render_summary()`.
- `anlamatlasi/filtering.py` — `Predicate`, `categories()`, `numeric()`, `value_of()`, `filter_records()`, `distribution()`, `chart_selection()`.
- `anlamatlasi/projection_ui.py` — `render_atlas_section()` içindeki `controls → render_dashboard → chart_panel → render_atlas → render_summary` akışı.
- `anlamatlasi/workspace.py` — Veri değiştiğinde `atlas_selection:*`, `chartgen:*` ve türetilmiş durumların temizlenmesi.
- `tests/test_dashboard.py`, `tests/test_filtering.py`, `tests/test_integration_g02.py`.

## Uygulanacak Yöntemler

1. **Kararlı kimlik sözleşmesi:** Tüm seçimler tablo satır indeksi yerine veri setinin değişmez `row_id` değerleri üzerinden taşınmalı; `custom_data=["ID"]` / `customdata` eksik bırakılmamalıdır.
2. **Çapraz filtreleme (`combine`):** Birden fazla grafik veya metadata filtresi etkin olduğunda `AND` (kesişim) ve `OR` (birleşim) modları tutarlı uygulanmalı; etkin filtre sayısı ve tek tıkla sıfırlama görünür olmalıdır.
3. **Veri türü güvenliği:** İç içe `list`/`dict` içeren metadata alanları Plotly/Pandas öncesi deterministik olarak metne dönüştürülmeli (`json.dumps(..., ensure_ascii=False)`), boş veri veya eksik sayısal alanlarda uygulama çökmeden uyarı göstermelidir.
4. **Düzen şeması ve güvenlik:** `load_layout()` boyut limitini (64 KB) ve sıkı şema doğrulamasını korumalı; genişletilmiş panel ayarları (`x`, `y`, `color`, `agg`, `title`, `collapsed`, `grid`) eklendiğinde geriye dönük uyumlu şema doğrulaması yazılmalıdır.
5. **Bütünleşik akış:** Veri seti değiştiğinde (`workspace.set_records`) eski seçim ve grafik nesilleri (`chartgen:*`, `atlas_generation:*`) temizlenmelidir.

## Yasaklar

- Seçim eşlemesini sıralı DataFrame indeksine bağlamak (filtre sonrası yanlış satır eşleşir).
- Geçersiz veya 64 KB üstü JSON düzen dosyalarını doğrulamadan `st.session_state` içine yazmak.
- Gerçek veri yerine örnek/sabit grafik verisi göstermek.

## Kabul Kriterleri

- `dashboard.validate_layout()`, `combine()` ve `load_layout()` sınır durumları birim testlerle doğrulanır.
- Panel ekleme, kaldırma, çoğaltma, yeniden sıralama, JSON kaydet/yükle ve varsayılana dönme gerçek arayüzde hatasız çalışır.
- Grafik seçimi yaptığında `Dashboard seçimi` metriği, tablo ve Atlas senkronize güncellenir.

## Doğrulama Komutları

```powershell
.venv\Scripts\python.exe -m unittest tests.test_dashboard tests.test_filtering tests.test_integration_g02 -v
```
