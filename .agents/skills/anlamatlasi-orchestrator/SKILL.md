---
name: anlamatlasi-orchestrator
description: S01 — AnlamAtlası proje orkestratörü. F01–F46 sabit kapsamını, 414 kabul noktasını, altı Türkçe çalışma alanını, çevrimdışı çalışma kuralını ve PR/dal disiplinini koordine eder.
---

# S01 — anlamatlasi-orchestrator

## Amaç

AnlamAtlası projesinde tüm geliştirme, denetim ve entegrasyon görevlerini sabit kapsam (`F01–F46`, `414` kabul noktası), yerel çevrimdışı çalışma zorunluluğu, TÜBİTAK BİLGEM `Bilge-embedding-1B` (2048 boyut) sözleşmesi ve altı Türkçe çalışma alanı mimarisi çerçevesinde koordine etmek.

## Tetiklenme Koşulları

- Çoklu modül veya çalışma alanı etkileyen görevler başladığında.
- Yeni bir faz, PR veya kapsam doğrulaması planlandığında.
- Hangi S02–S10 veya üçüncü taraf skill'in devreye alınacağına karar verileceğinde.
- Kullanıcı onayı gerektiren mimari veya arayüz kararları ortaya çıktığında.

## İlgili Kaynak Dosyaları

- `app.py` — Ana Streamlit giriş noktası ve altı çalışma alanı yönlendirmesi (`WORKSPACES`).
- `anlamatlasi/workspace.py` — `WORKSPACES`, `DERIVED`, `revision()`, `set_records()`.
- `anlamatlasi/orchestrator.py` — `Orchestrator`, `Task`, `State`, deterministik topolojik görev yürütme.
- `anlamatlasi/registry.py` — `load_features()`, `load_tasks()`, `verify_manifest()`, `APPROVED` (SHA-256 kapsam doğrulaması).
- `anlamatlasi/config.py` — `Config` (`offline=True`, `embedding_dimension=2048`, `seed=42`).
- `registry/features.json` ve `registry/approved/features.v1.1.json` — Onaylı 46 özellik tanımı (`F01–F46`).
- `registry/acceptance.g01.json` — 46 özellik × 9 kabul kapısı = 414 kabul noktası.
- `docs/SCOPE.md` ve `docs/EMBEDDING_ATLAS_PARITY.md` — Kapsam ve eşdeğerlik belgeleri.
- `tests/test_foundation.py`, `tests/test_scope_integrity.py`, `tests/test_integration_g02.py`.

## Uygulanacak Yöntemler

1. Görevi başlatmadan önce mevcut Git dalını, son commit'i ve `registry/features.json` SHA-256 bütünlüğünü doğrula (`python -m anlamatlasi`).
2. `AGENTS.md` kurallarına göre yalnızca görevle doğrudan ilişkili 2–4 skill'i etkinleştir; tüm skill'leri aynı anda yükleme.
3. Altı çalışma alanının (`Anlam Atlası`, `Veri Stüdyosu`, `Benzerlik Laboratuvarı`, `İzdüşüm Laboratuvarı`, `Türkçe Dil Laboratuvarı`, `Sistem ve Performans`) durum paylaşımını `anlamatlasi/workspace.py` üzerindeki `set_records()` ve `revision()` sözleşmesine uygun koru.
4. Kapsamlı tasarım veya mimari değişikliklerden önce kullanıcı onayı al; mevcut çalışan Python algoritmalarını bozmadan artımlı ilerle.
5. Her PR/commit öncesinde ilgili birim testlerini, kapsam bütünlüğü testini ve tarayıcı doğrulamasını çalıştır.

## Yasaklar

- `F01–F46` listesinden herhangi bir özelliği kaldırmak, kapsam dışına çıkarmak veya sahte arayüzle değiştirmek.
- `registry/features.json` veya `registry/approved/*` dosyalarını kullanıcı onayı ve yönetişim kararı olmadan değiştirmek.
- Ücretli API, harici LLM servisi veya internet bağımlı çalışma eklemek.
- Kullanıcı onayı olmadan `main` dalına merge etmek veya toplu mimari yeniden yazım yapmak.
- Gerçekleştirilmemiş testleri `PASS` olarak işaretlemek.

## Kabul Kriterleri

- `python -m anlamatlasi` sıfır hata ile `46` özelliği ve SHA-256 manifest bütünlüğünü doğrular.
- Altı çalışma alanının tamamı `app.py` üzerinden erişilebilir ve Türkçe etiketlidir.
- `tests/test_scope_integrity.py` ve `tests/test_foundation.py` tamamen geçer.
- Görev çıktısında kullanılan dal, commit, etkilenen özellik kimlikleri ve açık eksiklikler şeffaf biçimde raporlanır.

## Doğrulama Komutları

```powershell
git status --short; git branch --show-current; git log -n 3 --oneline
.venv\Scripts\python.exe -m anlamatlasi
.venv\Scripts\python.exe -m unittest tests.test_foundation tests.test_scope_integrity tests.test_integration_g02 -v
```
