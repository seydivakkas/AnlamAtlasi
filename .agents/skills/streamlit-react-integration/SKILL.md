---
name: streamlit-react-integration
description: S07 — Streamlit ve özel React/TypeScript/WebGPU bileşen entegrasyonu. İki yönlü session_state köprüsü, deterministik widget anahtarları, gereksiz rerun önleme ve çevrimdışı bundle kuralları.
---

# S07 — streamlit-react-integration

## Amaç

AnlamAtlası'nın mevcut Streamlit 1.35+ mimarisini koruyarak çalışan Python algoritmalarını bozmadan yüksek etkileşimli özel frontend bileşenlerini (WebGPU canvas, React Grid Layout tabanlı dinamik dashboard, gelişmiş Plotly.js bağlantısı) güvenli ve çevrimdışı biçimde entegre etmek.

## Tetiklenme Koşulları

- Streamlit `st.session_state`, `st.plotly_chart(on_select="rerun")` veya `streamlit.components.v1` köprüleri geliştirilirken/hata ayıklanırken.
- Sürükle-bırak dashboard (`F46`), tam etkileşimli WebGPU (`F31`) veya çift yönlü seçim senkronizasyonu (`F22/F23`) için özel React/TS bileşeni değerlendirilirken.
- Streamlit rerun döngüleri, `key` çakışmaları veya veri seti değişiminde bayat durum (`stale state`) sorunları giderilirken.

## İlgili Kaynak Dosyaları

- `app.py` — Ana giriş noktası, çalışma alanı yönlendirmesi, `st.session_state["dataset_records"]`.
- `anlamatlasi/workspace.py` — `DERIVED` anahtar listesi, `revision()`, `set_records()` ile bayat durum temizliği.
- `anlamatlasi/advanced_ui.py` ve `anlamatlasi/frontend/webgpu.html` — `components.html(..., height=480)` mevcut özel HTML/JS bileşeni.
- `anlamatlasi/atlas_ui.py` — `atlas_selection:*`, `atlas_generation:*`, `restored_selection`, `on_select="rerun"`.
- `anlamatlasi/dashboard_ui.py` ve `anlamatlasi/linked_ui.py` — `dashboard:layout`, `chartgen:*`, `dash:{scope}:{pid}:*`.
- `anlamatlasi/persistence_ui.py` — Oturum kaydetme ve geri yükleme (`restored_records`, `restored_selection`).
- `tests/test_integration_g02.py`, `tests/test_advanced_ui.py`, `tests/test_persistence_ui.py`.

## Uygulanacak Yöntemler

1. **Deterministik anahtar & revizyon disiplini:** Her etkileşimli grafik ve bileşen anahtarını `scope` (veri revizyonu + parametre imzası) ve `generation` sayacıyla oluştur; temizle butonları `generation` sayacını artırarak seçimi güvenle sıfırlar.
2. **Bayat durum önleme:** Veri seti değiştiğinde tüm türetilmiş anahtarların `workspace.set_records()` üzerinden temizlendiğini doğrula; yeni bir `session_state` anahtarı eklersen `workspace.DERIVED` veya önek temizliğine ekle.
3. **Özel bileşen kararı (Streamlit vs React/TS):**
   - Mevcut Python algoritmalarını (`projection.py`, `clustering.py`, `density.py`, `filtering.py`, `dashboard.py`) asla JS'e yeniden yazma.
   - Yalnızca Streamlit'in yerel olarak sunamadığı etkileşimler (sürükle-bırak/resize grid, WebGPU picking geri dönüşü) için `declare_component` ile önceden derlenmiş, %100 çevrimdışı (CDN'siz) statik React/TS bundle kullan.
   - Büyük mimari geçiş (yeni React bileşeni ekleme) öncesi kullanıcı onayı al.
4. **Payload boyutu ve serileştirme:** Python → JS veri aktarımında `NaN`/`Infinity` değerlerini engelle (`allow_nan=False`), yalnızca gerekli alanları (`row_id`, normalize koordinatlar, kısa etiket) gönder.

## Yasaklar

- Çalışan Python backend modüllerini gereksiz yere yeniden yazmak.
- Özel bileşenlerde harici CDN (`unpkg`, `jsdelivr`, Google Fonts) kullanmak.
- Sonsuz `st.rerun()` döngüsü oluşturan durum güncellemeleri bırakmak.
- Kullanıcı onayı olmadan Streamlit'i tamamen söküp başka bir framework'e geçmek.

## Kabul Kriterleri

- Çalışma alanları arası geçişte `dataset_records` ve `shared:projection:*` ayarları korunur.
- Veri değiştirildiğinde eski seçim/küme/yoğunluk durumları yeni veriye sızmaz.
- `tests/test_integration_g02.py` ve ilgili `*_ui.py` testleri eksiksiz geçer.

## Doğrulama Komutları

```powershell
.venv\Scripts\python.exe -m unittest tests.test_integration_g02 tests.test_advanced_ui tests.test_persistence_ui tests.test_visualization_ui -v
```
