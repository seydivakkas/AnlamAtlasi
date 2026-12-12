---
name: feature-acceptance-audit
description: S09 — F01–F46 (46 özellik) × 9 zorunlu kabul kapısı = 414 kabul noktası denetimi. Kanıt doğrulaması, dürüst durum etiketleme (PASS/PARTIAL/FAIL/UNVERIFIED/DEFERRED) ve regresyon kontrolü.
---

# S09 — feature-acceptance-audit

## Amaç

AnlamAtlası'ndaki sabit 46 özelliğin (`F01–F46`) her birini dokuz zorunlu kabul kapısı (`G01–G09`, toplam `414` kabul noktası) bazında gerçek kaynak kodu, gerçek çalıştırma ve gerçek tarayıcı kanıtlarıyla denetlemek.

## Tetiklenme Koşulları

- Bir özellik tamamlandığında, düzeltildiğinde veya PR açılmadan önce kabul durumu güncellenirken.
- `registry/acceptance.g01.json` veya `docs/G01.md`, `docs/G02.md`, `docs/INTEGRATION_ISSUES.md` incelenirken/güncellenirken.
- Kapsam bütünlüğü veya tam test paketi doğrulaması istendiğinde.

## İlgili Kaynak Dosyaları

- `anlamatlasi/audit.py` — `GATES` (`G01–G09`), `STATUS` (`PASS`, `PARTIAL`, `FAIL`, `UNVERIFIED`, `DEFERRED`), `verify_audit()`.
- `anlamatlasi/registry.py` — `load_features()`, `verify_manifest()`.
- `registry/features.json` ve `registry/approved/features.v1.1.json`.
- `registry/acceptance.g01.json` — 46 özellik için `backend`/`ui`/`test` sembol kanıtları ve `G01–G09` kapı durumları.
- `docs/ACCEPTANCE.md`, `docs/G01.md`, `docs/G02.md`, `docs/EMBEDDING_ATLAS_PARITY.md`.
- `tests/test_audit.py`, `tests/test_scope_integrity.py`, `tests/test_integration_g02.py`.

## Uygulanacak Yöntemler

1. Her özellik (`F01–F46`) için 9 kabul kapısını ayrı ayrı değerlendir:
   - `G01`: Kaynak kodu gerçekten mevcut mu?
   - `G02`: Algoritma doğru uygulanmış mı?
   - `G03`: Arayüzden erişilebiliyor mu?
   - `G04`: Arayüz ilgili algoritmayı gerçekten çalıştırıyor mu?
   - `G05`: Sonuç doğru gösteriliyor mu?
   - `G06`: Hata ve sınır durumları yönetiliyor mu?
   - `G07`: Otomatik kabul testi mevcut mu?
   - `G08`: Uçtan uca çalışma doğrulandı mı?
   - `G09`: Arayüz elemanları doğru konumlandırılmış mı?
2. `python -m anlamatlasi.audit` ile tüm 46 özelliğin `backend`, `ui` ve `test` sembol kanıtlarının dosyalarda gerçekten bulunduğunu doğrula.
3. Yalnızca kaynak kodun varlığı, CI'ın geçmesi veya butonun görünmesi `G04/G05/G08/G09` için `PASS` kanıtı sayılmaz; gerçek çalıştırma veya Playwright tarayıcı kanıtı gerektirir.
4. Yerel Bilge ağırlıklarının yokluğu nedeniyle çalıştırılamayan kapıları dürüstçe `DEFERRED` olarak koru; eksik etkileşimleri `PARTIAL` veya `FAIL` olarak raporla.

## Yasaklar

- Gerçekleştirilmemiş veya yalnızca statik kod incelemesine dayanan kapılara `PASS` vermek.
- `registry/acceptance.g01.json` içinden özellik silmek veya 414 kapı sayısını değiştirmek.
- Açık hata veya başarısız test varken PR'ı tamamlanmış ilan etmek.

## Kabul Kriterleri

- `python -m anlamatlasi.audit` sıfır hata ile `46 features; 414 gates` çıktısı verir.
- `python -m unittest discover -s tests -v` tam paketi çalıştırılır ve gerçek sonuçlar eksiksiz raporlanır.
- Her `PASS` güncellemesinin arkasında tekrar üretilebilir test veya tarayıcı kanıtı bulunur.

## Doğrulama Komutları

```powershell
.venv\Scripts\python.exe -m anlamatlasi.audit
.venv\Scripts\python.exe -m unittest tests.test_audit tests.test_scope_integrity -v
.venv\Scripts\python.exe -m unittest discover -s tests -v
```
