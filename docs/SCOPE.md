# Sabit kapsam v1.0
45 özellik registry/features.json dosyasındadır. F01–F45 kimlikleri, işlevleri ve modül eşlemeleri açık kullanıcı onayı olmadan değiştirilemez. Değişiklik için karar kaydı ve ayrı PR gerekir.
M00–M14 modülleri sıralı PR zincirinde geliştirilir. M00 ve M01 altyapıdır.
Bilge-embedding-1B, 2048 boyut, PCA/UMAP, Plotly, Streamlit, Türkçe UI, Windows ve çevrimdışı çalışma. Fine-tuning ve üretken LLM kapsam dışı. Ücretli API yok.
Benzerlik orijinal vektörlerde hesaplanır; 2B uzaklık eşdeğer değildir. Ölçülmemiş sonuç gösterilmez. F31–F34 gerçek özel frontend/yerel entegrasyon gerektirir. Multimodal viewer metin modeline multimodal yetenek kazandırmaz.
Altı çalışma alanı: Anlam Atlası, Veri Stüdyosu, Benzerlik Laboratuvarı, İzdüşüm Laboratuvarı, Türkçe Dil Laboratuvarı, Sistem ve Performans.

## Kapsam bütünlüğü
Onaylı v1.0 dosyaları registry/approved altında tutulur. SHA-256 doğrulaması CLI ve CI sırasında çalışır. PR CI ayrıca hedef dalın kayıtlarıyla karşılaştırır; normal geliştirme PR'larında kayıt veya referans değişikliği reddedilir. Onaylı kapsam değişikliği ayrı bir yönetişim kararı ve koruma kuralı güncellemesi gerektirir. Bu mekanizma depo yöneticisinin CI veya koruma kurallarını değiştirmesine karşı mutlak güvenlik sağlamaz. M00 görev defteri sonraki modüllerin ayrı görev kayıtlarıyla genişletilir; mevcut dosya korunur.

## Kullanıcı arayüzü kabul kuralı
F01–F45 özelliklerinin her biri erişilebilir, işlevsel bir arayüz bileşenine ve çıktı gösterimine sahip olmalıdır. Backend kodu tek başına kabul değildir. Yeni modüllerde özellik–arayüz–test eşlemesi kaydedilir; önceki modüller ve gerçek tarayıcı etkileşimleri nihai bütünleşik kabulde denetlenir. Türkçe PR açıklamalarında amaç, ELI5, geliştirme planı, özellikler, testler ve açık noktalar bulunur.

## Onaylı kapsam değişikliği v1.1
Kullanıcı F46 dinamik dashboard düzenlemeyi onayladı. F01–F45 aynen korunur; 46 özellik, 414 kabul noktası. F22/F23/F25/F31 genişletilir. v1.0 onaylı dosya arşiv olarak korunur; v1.1 yeni byte-level baseline. CI yalnız bu kesin eklemeye geçiş izni verir, sonraki PR'larda yine değişiklik reddedilir.
