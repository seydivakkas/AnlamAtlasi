---
name: bilge-embedding-engineering
description: S06 — TÜBİTAK BİLGEM Bilge-embedding-1B (2048 boyut) yerel çıkarım, SHA-256 parmak izi, prompt sözleşmesi, Türkçe dil deneyleri ve benzerlik hesaplama mühendisliği.
---

# S06 — bilge-embedding-engineering

## Amaç

TÜBİTAK BİLGEM `Bilge-embedding-1B` modelinin yerel, çevrimdışı, 2048 boyutlu, L2-normalize embedding çıkarım sözleşmesini, `allow_custom_code` güvenlik onayını, SHA-256 parmak izi önbelleklemesini, semantik arama/benzerlik ve Türkçe dil deneylerini (`F08`, `F09`, `F35–F38`, `F42–F44`) sıfır sahte çıktı ilkesiyle yönetmek.

## Tetiklenme Koşulları

- `anlamatlasi/embedding.py`, `anlamatlasi/model_check.py`, `anlamatlasi/similarity.py`, `anlamatlasi/linguistic.py` veya `anlamatlasi/search.py` üzerinde çalışılırken.
- Yerel Bilge model dizini (`models/Bilge-embedding-1B`), CUDA/BF16 bellek yönetimi, prompt türleri (`plain`, `query`, `document`, `sts`, `classification`, `clustering`) veya `.npy` önbellek doğrulaması incelenirken.
- Model ağırlıklarının mevcut olmadığı ortamda gerçek test ile ertelenen (`DEFERRED`) test ayrımı yapılırken.

## İlgili Kaynak Dosyaları

- `anlamatlasi/embedding.py` — `PROMPTS`, `Settings`, `fingerprint()`, `validate_vectors()`, `Engine.load()`, `Engine.encode()`, `Engine.close()`, `EmbeddingError`.
- `anlamatlasi/model_check.py` — Yerel model dizini doğrulama aracı.
- `anlamatlasi/config.py` — `Config` (`model_path=Path("models/Bilge-embedding-1B")`, `embedding_dimension=2048`, `offline=True`).
- `anlamatlasi/similarity.py` ve `anlamatlasi/similarity_ui.py` — İki cümle karşılaştırma (`F35`), benzerlik matrisi (`F36`), eşik (`F37`), en uzak cümleler (`F42`), 2048 boyut inceleme (`F43`).
- `anlamatlasi/linguistic.py` ve `anlamatlasi/linguistic_ui.py` — Türkçe dil deneyleri (`F44`), Silhouette (`F40`), Trustworthiness (`F41`).
- `anlamatlasi/search.py` ve `anlamatlasi/search_ui.py` — `turkish_fold()`, tam metin (`F10`) ve semantik arama (`F09`), en yakın komşular (`F08`).
- `tests/test_embedding_contract.py`, `tests/test_embedding_vectors.py`, `tests/test_similarity.py`, `tests/test_linguistic.py`, `tests/test_search.py`.

## Uygulanacak Yöntemler

1. **Çevrimdışı ve güvenlik kilidi:** `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` ve `local_files_only=True` her zaman aktif kalır. `Settings.allow_custom_code=False` varsayılanı korunur; kullanıcı yerel modelin özel Python kodlarını inceleyip onaylamadan `trust_remote_code=True` çağrısı yapılmaz.
2. **Sıkı vektör sözleşmesi:** Tüm çıktı tensörleri `validate_vectors()` ile `(N, 2048)`, sonlu (`np.isfinite`), `float32` ve L2 normu `1 ± 1e-4` olacak şekilde doğrulanır.
3. **Semantik doğruluk:** Kosinüs benzerliği ve en yakın komşular daima orijinal 2048 boyutlu vektörler üzerinde hesaplanır; 2B PCA/UMAP koordinatları benzerlik skoru yerine kullanılmaz.
4. **CUDA / RTX 4070 (8 GB VRAM) disiplini:** `torch.cuda.is_bf16_supported()` destekleniyorsa `bfloat16`, aksi halde `float32` kullanılır; işlem sonrası `Engine.close()` içinde `torch.cuda.empty_cache()` çağrılır.
5. **Dürüst test ayrımı:** Gerçek Bilge ağırlıkları bilgisayarda yoksa sentetik/rastgele vektör üretilip "Bilge sonucu" olarak sunulmaz; yalnızca deterministik birim test fixture'ları açıkça test verisi olarak etiketlenir ve gerçek model kabulü `DEFERRED` kaydedilir.

## Yasaklar

- Sahte, rastgele veya başka bir modelden üretilmiş vektörleri Bilge-embedding-1B çıktısı gibi göstermek.
- Bilge model ağırlıklarını GitHub deposuna eklemek veya onay olmadan otomatik indirmek.
- `allow_custom_code` onay kontrolünü devre dışı bırakmak.
- Türkçe büyük/küçük harf dönüşümünde (`İ/i`, `I/ı`) `turkish_fold()` yerine standart `.lower()` kullanmak.

## Kabul Kriterleri

- `tests/test_embedding_contract.py` ve `tests/test_embedding_vectors.py` eksiksiz geçer.
- Model dizini eksik/bozuksa uygulama çökmeden açık Türkçe hata mesajı (`MODEL_LAYOUT_INVALID`, `MODEL_WEIGHTS_MISSING`, `REVIEW_LOCAL_MODEL_CODE_AND_EXPLICITLY_ENABLE`) üretir.
- Benzerlik ve Türkçe dil testleri (`test_similarity.py`, `test_linguistic.py`, `test_search.py`) tamamen geçer.

## Doğrulama Komutları

```powershell
.venv\Scripts\python.exe -m unittest tests.test_embedding_contract tests.test_embedding_vectors tests.test_similarity tests.test_linguistic tests.test_search -v
```
