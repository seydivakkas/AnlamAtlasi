---
name: ui-placement-review
description: S10 — Gerçek tarayıcı (Playwright / Microsoft Edge) ile arayüz bileşen yerleşimi, 1366x768 ve 1920x1080 görünüm, konsol hataları ve G09 kapısı denetimi.
---

# S10 — ui-placement-review

## Amaç

Gerçek çalışan AnlamAtlası Streamlit uygulamasını Playwright ile açıp altı çalışma alanının tamamında buton, kutucuk, slider, seçim menüsü, grafik ve tabloların doğru konumlandırıldığını, taşma/örtüşme olmadığını ve tarayıcı konsolunda hata bulunmadığını (`G09` kapısı) doğrulamak.

## Tetiklenme Koşulları

- Mevcut veya güncellenmiş arayüz gerçek tarayıcıda incelenirken.
- Kullanıcı bir butonun konumunu, ekran düzenini, grafik boyutunu veya akışını değiştirmek istediğinde (öncesi/sonrası doğrulaması).
- `docs/UI_REVIEW.md` veya `docs/UI_FEATURE_MAP.md` oluşturulurken/güncellenirken.
- `G08` ve `G09` kabul kapıları denetlenirken.

## İlgili Kaynak Dosyaları

- `app.py` — Altı çalışma alanı (`Anlam Atlası`, `Veri Stüdyosu`, `Benzerlik Laboratuvarı`, `İzdüşüm Laboratuvarı`, `Türkçe Dil Laboratuvarı`, `Sistem ve Performans`).
- `anlamatlasi/*_ui.py` — Tüm arayüz modülleri (`atlas_ui.py`, `dashboard_ui.py`, `linked_ui.py`, `projection_ui.py`, `search_ui.py`, `clustering_ui.py`, `density_ui.py`, `visualization_ui.py`, `similarity_ui.py`, `linguistic_ui.py`, `persistence_ui.py`, `performance_ui.py`, `advanced_ui.py`).
- `anlamatlasi/frontend/webgpu.html` — WebGPU canvas yerleşimi.
- `docs/UI_REVIEW.md` ve `docs/UI_FEATURE_MAP.md`.

## Uygulanacak Yöntemler

1. Gerçek uygulamayı yerel sunucuda başlat (`streamlit run app.py --server.headless true`) ve hazır olmasını bekle.
2. Playwright ile hem `1366×768` hem `1920×1080` masaüstü çözünürlüklerinde uygulamayı aç.
3. Altı çalışma alanını tek tek gez ve her biri için şunları kontrol et:
   - Yatay taşma (`document.documentElement.scrollWidth > window.innerWidth`).
   - Üst üste binen, kesilen veya ekrandan taşan buton/slider/selectbox/grafik öğeleri.
   - Tarayıcı `console.error`, `pageerror` ve başarısız ağ istekleri (çevrimdışı ihlali dahil).
   - Türkçe etiketlerin tutarlılığı, boş durum mesajları ve kontrol–grafik yakınlığı.
4. Veri Stüdyosu'nda örnek bir yerel CSV/TXT/JSON dosyası yükleyerek tablo, arama, dışa aktarma, oturum yönetimi ve diğer çalışma alanlarındaki etkileşimli akışları gerçek tarayıcıda dene.
5. Bulguları bileşen adı, kaynak dosya ve somut konum/ekran görüntüsü kanıtıyla raporla; kullanıcı onayı olmadan toplu tasarım değişikliği yapma.

## Yasaklar

- Yalnızca kaynak kod okuyarak `G09` (yerleşim) kapısına `PASS` vermek.
- Gerçek backend olmadan statik HTML maketi üzerinden arayüz onayı vermek.
- Kullanıcı onayı olmadan toplu yerleşim veya tema değişikliği yapmak.

## Kabul Kriterleri

- Altı çalışma alanının tamamı gerçek tarayıcıda sıfır `pageerror` ile açılır.
- `1366×768` ve `1920×1080` çözünürlüklerinde kritik taşma/örtüşme veya erişilemeyen kontrol raporlanır ve izlenir.
- Her bulgu ilgili `anlamatlasi/*_ui.py` veya `app.py` dosyasıyla eşleştirilir.

## Doğrulama Komutları

```powershell
.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501 --server.headless true
# Ardından Playwright MCP veya Python Playwright betiği ile http://localhost:8501 üzerinde 6 çalışma alanı ve 1366x768 / 1920x1080 incelemesi yapılır.
```
