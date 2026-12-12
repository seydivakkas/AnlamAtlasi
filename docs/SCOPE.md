# Sabit Kapsam

Bu belge projenin onaylı kapsamını ve kapsamın nasıl korunduğunu tanımlar.

## Kapsam v1.0

- 45 özellik [registry/features.json](../registry/features.json) dosyasında tanımlıdır.
- F01–F45 kimlikleri, işlevleri ve modül eşlemeleri açık kullanıcı onayı olmadan değiştirilemez. Değişiklik için karar kaydı ve ayrı bir PR gerekir.
- M00–M14 modülleri sıralı bir PR zincirinde geliştirilir. M00 ve M01 altyapı modülleridir.
- Teknik çerçeve: Bilge-embedding-1B, 2048 boyut, PCA/UMAP, Plotly, Streamlit, Türkçe arayüz, Windows ve çevrimdışı çalışma.
- Kapsam dışı: ince ayar (fine-tuning), üretken LLM ve ücretli API.
- Benzerlik özgün vektörlerde hesaplanır. 2B uzaklık eşdeğer değildir. Ölçülmemiş sonuç gösterilmez.
- F31–F34 gerçek özel arayüz ve yerel entegrasyon gerektirir.
- Multimodal görüntüleyici, metin modeline multimodal yetenek kazandırmaz.

### Altı çalışma alanı

Anlam Atlası, Veri Stüdyosu, Benzerlik Laboratuvarı, İzdüşüm Laboratuvarı, Türkçe Dil Laboratuvarı, Sistem ve Performans.

## Kapsam bütünlüğü

- Onaylı v1.0 dosyaları `registry/approved` altında tutulur.
- SHA-256 doğrulaması komut satırında ve CI sırasında çalışır.
- PR CI ayrıca hedef dalın kayıtlarıyla karşılaştırır. Normal geliştirme PR'larında kayıt veya referans değişikliği reddedilir.
- Onaylı kapsam değişikliği, ayrı bir yönetişim kararı ve koruma kuralı güncellemesi gerektirir.
- Bu mekanizma, depo yöneticisinin CI veya koruma kurallarını değiştirmesine karşı mutlak güvenlik sağlamaz.
- M00 görev defteri, sonraki modüllerin ayrı görev kayıtlarıyla genişletilir. Mevcut dosya korunur.

## Kullanıcı arayüzü kabul kuralı

- Her özellik, erişilebilir ve işlevsel bir arayüz bileşenine ve çıktı gösterimine sahip olmalıdır. Arka uç kodu tek başına kabul sayılmaz.
- Yeni modüllerde özellik–arayüz–test eşlemesi kaydedilir.
- Önceki modüller ve gerçek tarayıcı etkileşimleri, nihai bütünleşik kabulde denetlenir.
- Türkçe PR açıklamalarında şunlar bulunur: amaç, ELI5 anlatımı, geliştirme planı, özellikler, testler ve açık noktalar.

## Onaylı kapsam değişikliği v1.1

- F46 (dinamik dashboard düzenleme) kullanıcı tarafından onaylanmıştır.
- F01–F45 aynen korunur. Toplam 46 özellik ve 414 kabul noktası vardır.
- F22, F23, F25 ve F31 genişletilir.
- v1.0 onaylı dosya arşiv olarak korunur. v1.1, bayt düzeyinde yeni referans (baseline) olur.
- CI yalnızca bu kesin eklemeye geçiş izni verir. Sonraki PR'larda değişiklik yine reddedilir.
