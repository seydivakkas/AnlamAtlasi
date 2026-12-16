# AnlamAtlası

[![Lisans: All Rights Reserved](https://img.shields.io/badge/license-All%20Rights%20Reserved-red?style=flat-square)](LICENSE)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square)
![Çevrimdışı](https://img.shields.io/badge/%C3%87al%C4%B1%C5%9Fma%20Modu-Yerel%20%C2%B7%20%C3%87evrimd%C4%B1%C5%9F%C4%B1-0F766E?style=flat-square)
![Model](https://img.shields.io/badge/Model-Bilge--embedding--1B%20(2048B)-1D4ED8?style=flat-square)

AnlamAtlası, Türkçe metinleri **TÜBİTAK BİLGEM Bilge-embedding-1B** ile yerelde inceleyen bir araştırma uygulamasıdır. Bir veri kümesindeki benzer metinleri bulabilir, kategorilerin nerede örtüştüğünü inceleyebilir, PCA ve UMAP sonuçlarını 2B ve 3B olarak karşılaştırabilir ve Türkçe dil örnekleri üzerinde kontrollü deneyler yapabilirsiniz.

Uygulama Streamlit ile çalışır. Model ağırlıkları ve bağımlılıklar hazır olduğunda dosya işleme, model çıkarımı ve görselleştirme çevrimdışı yapılır. Model ağırlıkları bu depoya dahil değildir. Modelin kökeni, görev yönergeleri ve erişim koşulları için [TÜBİTAK BİLGEM’in resmî model kartına](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) bakın.

[Proje amacı ve yerli özgünlük](#proje-amacı-kapsamı-ve-yerli-özgünlük) · [Kurulum](#kurulum) · [İlk analiz](#ilk-analiz) · [Operasyonel analiz akışları](#operasyonel-analiz-ve-arama-mühendisliği-akışları) · [Ekran görüntüleri](#ekran-görüntüleri) · [Bilge entegrasyonu](#bilge-entegrasyonu) · [Doğrulama](#doğrulama) · [Lisans](#lisans)

![AnlamAtlası Demo — Çevrimdışı Türkçe Embedding Araştırma ve Operasyon Platformu](docs/anlamatlasi-demo.gif)

*Yukarıdaki canlı demoda temel analiz laboratuvarları ve dört operasyonel akışın tamamı gerçek `Bilge-embedding-1B` çıktılarıyla gösterilmektedir.*

![AnlamAtlası’nda gerçek Bilge vektörleriyle oluşturulan 3B UMAP haritası](docs/screenshots/08-atlas-3b.png)

## Proje amacı, kapsamı ve yerli özgünlük

AnlamAtlası, Türkçe metin verilerini harici bulut servislerine göndermeden kendi bilgisayarınızda derinlemesine analiz edebilmeniz için geliştirilmiş **%100 yerel, çevrimdışı ve Türkçe odaklı** bir anlamsal embedding araştırma ve operasyon platformudur. Proje, yalnızca vektör üreten basit bir arayüz maketi değil; akademik araştırmacılar, müşteri destek yöneticileri ve arama mühendisleri için veri hazırlamadan 2B/3B anlamsal haritalamaya, dönemlik sorun takibinden bilgi bankası boşluk analizine ve prosedür belgesi erişimine kadar uçtan uca çalışan bir masaüstü analiz iş istasyonudur.

### Türkiye’nin yerli yapay zekâ ekosistemi ve özgün yönler

- **Yerli embedding modeli (TÜBİTAK BİLGEM `Bilge-embedding-1B`):** Sistemin anlamsal çekirdeğinde, Türkiye’de **TÜBİTAK BİLGEM Yapay Zekâ Enstitüsü** tarafından Türkçe doğal dil işleme ihtiyaçları gözetilerek geliştirilen 2048 boyutlu **Bilge-embedding-1B** modeli yer alır. Uygulama, modelin görev bazlı yönergelerini (`sts`, `query`, `document`, `classification`, `clustering`) ve safetensors/SHA-256 parmak izi doğrulamasını doğrudan yerel katmanda uygular.
- **Türkçe’nin yapısal özelliklerine özel mühendislik:** Eklemeli (sondan eklemeli) dil yapısı ile `İ/i`, `I/ı`, `ç, ğ, ö, ş, ü` karakter hassasiyetine özel Türkçe katlama (`turkish_fold`), Türkçe etkisiz kelime (stop-word) filtreli TF-IDF küme etiketleme, 13 kategorilik Türkçe dil davranış deneyleri ve Türkçe karakter düşürmeli CheckList arama testleri (`Değişmezlik` ve `Yönlü Değişim`) yerleşik olarak sunulur.
- **Tam çevrimdışı mimari ve veri egemenliği (KVKK uyumlu yaklaşım):** `Config.offline = True` kuralı kod düzeyinde zorunludur. Ücretli yabancı API, harici LLM servisi, bulut telemetrisi veya dış CDN bağımlılığı bulunmaz. Müşteri destek talepleri, kurum içi prosedür PDF’leri, yardım merkezi makaleleri ve hassas Türkçe metinler hiçbir zaman yerel bilgisayar dışına çıkmaz.
- **Bilimsel şeffaflık ve sahte çıktı yasağı:** AnlamAtlası hiçbir ekranda sentetik/uydurma vektör veya tahmini performans metriği göstermez. 2B/3B izdüşüm haritalarındaki görsel mesafelerin anlamsal benzerlik skoru yerine geçmediği açıkça belirtilir; tüm benzerlik, arama ve kümeleme hesapları orijinal 2048 boyutlu L2-normalize vektörler üzerinde yapılır.
- **Kayıtlı ve denetlenebilir kapsam:** Uygulama, `registry/features.json` altında SHA-256 bütünlük korumalı **46 çekirdek özellik** (`F01–F46`), **414 kabul noktası** (`9` zorunlu kapı), **6 temel analiz çalışma alanı** ve **4 operasyonel iş akışı sayfasıyla** (toplam 10 sayfa) kurumsal düzeyde izlenebilir biçimde geliştirilmiştir.

### Kapsam özeti

- **Veriyi keşfetme.** Türkçe haber, destek talebi, yorum veya araştırma metinlerini (`CSV`, `TXT`, `JSON`, `JSONL`, `Parquet`) yükleyin; metadata ile filtreleyin ve örnek cümlelerin yakın komşularını inceleyin.
- **Anlamsal benzerlik ve arama.** Cümle çiftlerini, bir metin grubunu veya bir sorguya en yakın belgeleri orijinal 2048 boyutlu vektörler üzerinden karşılaştırın.
- **İzdüşüm, kümeleme ve dinamik dashboard.** PCA ve UMAP ile yerleşimleri 2B/3B olarak karşılaştırın; yoğunluk konturlarını, TF-IDF etiketli kümeleri, LOF aykırı kayıtlarını, bağlantılı grafikleri ve WebGPU/WBOIT çizimini deneyimleyin.
- **Türkçe dil deneyleri.** Eş anlam, olumsuzluk, sayısal hassasiyet ve morfoloji dahil 13 deney grubunda Bilge’nin aday cümleleri nasıl sıraladığını gözlemleyin.
- **Operasyonel destek ve arama mühendisliği akışları.** İki dönemlik yükselen konu analizi (`Δpp`), bilgi bankası kapsama boşluğu tespiti ve editör kararları, CheckList tarzı Türkçe arama davranışı testleri ve uzun `PDF/TXT/MD` belgelerde bölüm başlığı korumalı kaynak paragraf arama (`Hit@3` değerlendirmesiyle).
- **Tekrar üretilebilir analiz.** Seçili kayıtları, editör kararlarını veya oturum durumunu JSON/CSV/HTML olarak dışa aktarın ve aynı ayarlarla tekrar çalışın.

Haritadaki mesafe indirgenmiş koordinatlardaki geometrik uzaklıktır. Anlamsal benzerlik için orijinal vektörlerden hesaplanan kosinüs skorunu kullanın. Kümeleme ve dil deneyleri araştırma amaçlı gözlem sağlar. Model görsel, ses ve video için embedding üretmez. Bu dosyaları Sistem ve Performans alanında yerel olarak önizleyebilirsiniz.

## Kurulum

Python 3.12 ile, Windows PowerShell’de proje kökünde çalıştırın.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-ui.txt -r requirements-projection.txt -r requirements-model.txt -r requirements-mcp.txt
```

1. [Bilge-embedding-1B model sayfasında](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) erişim ve lisans koşullarını inceleyin. Model dosyalarını yerel bir klasöre alın. Varsayılan konum `models/Bilge-embedding-1B`.
2. Ağırlıklarla birlikte yapılandırma, tokenizer, Sentence Transformers modül tanımları ve modelin özel Python dosyalarının da aynı model klasöründe bulunduğundan emin olun.
3. Uygulamayı başlatın. Uygulama sabit olarak `models/Bilge-embedding-1B` dizinini kullanır; isterseniz **Yerel modeli ayarla** menüsünden işlem birimini (`Otomatik`, `CPU`, `CUDA`) seçebilirsiniz. Bu ayar açık oturumdaki laboratuvarlar arasında paylaşılır.

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

Tarayıcıda terminalde gösterilen yerel adresi açın. CPU ile çalışabilirsiniz. CUDA kullanacaksanız donanımınıza ve sürücünüze uygun PyTorch kurulumu gerekir. PyTorch, uygulamayı başlattığınız aynı sanal ortamda bulunmalıdır.

## İlk analiz

1. **Veri Stüdyosu → Örnek veriyi aç** ile [24 Türkçe kaydı](examples/turkce-kategoriler.csv) yükleyin. Veri altı konu içerir: eğitim, yapay zekâ, sağlık, ekonomi, teknoloji ve toplum.
2. **İzdüşümü hesapla** ile İzdüşüm Laboratuvarı’na geçin. Sol panelde hesaplamayı başlatın. Metinler Bilge ile vektörlere dönüştürülür.
3. Grafiğin üstünde yöntem olarak **Karşılaştırma**, boyut olarak **3B** seçin. **Kategori** alanıyla renklendirin. Grafiklerin üzerinde sürükleyerek kamerayı döndürün.
4. **Atlas’ta aç** ile haritaya geçin. Karşılaştırma görünümünden Atlas’a geçildiğinde UMAP açılır. Atlas’ta `çevrimiçi ders ve uzaktan eğitim` gibi bir sorguyla yakın metinleri arayın.

### Kendi veri kümenizi kullanma

**Veri Stüdyosu → Dış veri kümesi aç** üzerinden Kaggle, Hugging Face veya başka bir kaynaktan önceden indirdiğiniz CSV, TXT, JSON, JSONL ya da Parquet dosyasını seçin. JSON, nesnelerden oluşan bir dizi bekler. JSONL’de her dolu satır bir JSON nesnesi olmalıdır. 20 MB üzerindeki dosyalar için **Yerel dosya yolu** seçeneğini ve dosyanın tam yolunu kullanın.

Önizlemede metin sütununu ve kullanılacak metadata alanlarını seçin. Örnek boyutunu ve örnekleme tohumunu belirleyin. **Örneği hazırla** işlemi boş veya geçersiz metinleri ve tekrarları sayar. **Etkin veri olarak aç** düğmesi hazırlanan örneği analize alır. Aynı dosya ve ayarlarla örnek yeniden üretilebilir. Veri kümesi adı, kaynak bağlantısı, sürüm ve lisans isteğe bağlıdır ve oturumla saklanabilir. Kaydedilen oturum analiz örneğini içerir. Yeniden açtıktan sonra izdüşümleri yerel modelle tekrar hesaplayabilirsiniz.

## Operasyonel analiz ve arama mühendisliği akışları

AnlamAtlası, temel keşif laboratuvarlarına ek olarak destek yöneticilerinin ve arama mühendislerinin günlük karar süreçlerinde doğrudan kullanabileceği **dört yeni operasyonel çalışma sayfası** sunar. Bu sayfalar sol menünün alt bölümünde yer alır ve tamamı yerel `Bilge-embedding-1B` vektörleriyle çevrimdışı çalışır.

```mermaid
flowchart LR
    T1["1. Yükselen Konular\n(Dönem A vs Dönem B · Δpp)"] -->|"Tek tıkla aktarım"| T2["2. Bilgi Bankası Eksik Analizi\n(Talep × Yardım Makalesi)"]
    T2 -->|"Editör Kararları\n(CSV / JSON)"| KB["Yeni / Güncel Makale"]
    T3["3. Arama Davranışı Testi\n(Değişmezlik & Yönlü Değişim)"] -->|"Sıra / Skor Fark (Diff)"| Q["Arama Kalitesi"]
    T4["4. Belge Paragraf Arama\n(PDF/TXT/MD · Hit@3)"] -->|"Bağlamlı Kaynak Paragraf"| Q
```

### 1. Yükselen Konular ve Dönem Karşılaştırması (`↗ Yükselen Konular`)

**Hangi soruyu yanıtlar?** *"Geçen haftaya göre hangi destek sorunu gerçekten büyüdü ve önce hangi müşteri kayıtlarını okumalıyım?"*

- **Neden iki dönem birleşik kümelenir?** Dönem A ve Dönem B ayrı ayrı kümelenseydi her dönem farklı küme kimlikleri üretir, aynı konuyu iki dönem arasında takip etmek mümkün olmazdı. [anlamatlasi/emerging_topics.py](anlamatlasi/emerging_topics.py) iki dönemin birleşik kayıtlarını **tek seferde** 2048B `sts` vektörlerine dönüştürüp kümeler; böylece aynı `Konu ID` ve Türkçe TF-IDF özeti her iki dönemde tutarlı biçimde izlenir.
- **Hacim yanılsamasına karşı yüzde puan ($\Delta\text{pp}$) ölçümü:** Bir haftadan diğerine toplam talep sayısı iki katına çıktığında tüm konuların ham kayıt sayısı doğal olarak artar. Sistem mutlak sayı artışına değil, her konunun **toplam talepler içindeki pay değişimine** ($\Delta\text{pp} = \text{Pay}_B - \text{Pay}_A$) bakar. Toplam hacim iki katına çıksa bile dağılım oranları sabit kaldığında $\Delta\text{pp} = 0{,}0\text{ pp}$ hesaplanır ve **yanlış büyüme uyarısı üretilmez**.
- **Nasıl kullanılır?**
  1. Sol menüden **Yükselen Konular** sayfasını açın ve **Örnek dönemsel destek taleplerini aç (38 kayıt)** düğmesiyle [examples/destek-talepleri-donemsel.csv](examples/destek-talepleri-donemsel.csv) verisini yükleyin (veya tarih sütunu içeren kendi verinizi kullanın).
  2. Üst çubuktan **Dönem A (Baz)** ve **Dönem B (Karşılaştırılan)** tarih aralıklarını, konu sayısını ve `+pp` uyarı eşiğini belirleyip **Dönemleri karşılaştır** düğmesine tıklayın.
  3. Ortadaki sonuç tablosunda her konunun durumunu (`▲ Yükselen`, `▬ Dengeli`, `▼ Gerileyen`), kayıt değişimini (`A → B`), pay değişimini (`%A → %B`), `Δpp` değerini ve küme merkezine en yakın **3 temsilî örnek metni** görün.
  4. Tablodan bir konuya tıklayın; sağdaki **Konu İnceleme Paneli** her iki döneme ait temsilî destek kayıtlarını tam metin olarak açar.
  5. Panelin üstündeki **Bilgi Bankası Eksik Analizinde İncele →** düğmesiyle seçili yükselen konunun kayıtlarını tek tıkla 2. aşamaya aktarın.

![Yükselen Konular — Birleşik iki dönem kümelemesi, Δpp pay değişimi ve yan inceleme paneli](docs/screenshots/09-yukselen-konular.png)

### 2. Bilgi Bankası Eksik Analizi (`◫ Bilgi Bankası Eksik Analizi`)

**Hangi soruyu yanıtlar?** *"Müşterilerin sık sorduğu ama mevcut yardım makalelerimizin zayıf karşıladığı konular hangileri?"*

- **Nasıl çalışır?** [anlamatlasi/kb_gap.py](anlamatlasi/kb_gap.py) destek taleplerini `query`, yardım makalelerini `document` yönergesiyle kodlayarak her talep için en yakın yardım makalesini ve kosinüs benzerlik skorunu bulur. Seçilen benzerlik eşiğinin (`threshold`) altında kalan taleplerin sayısı ile kapsama boşluğu ($1 - \text{ort. en yakın skor}$) çarpılarak **Öncelik Skoru** hesaplanır; böylece hem **sık sorulan** hem de **bilgi bankasında karşılığı zayıf** konular en üstte görünür.
- **Nasıl kullanılır?**
  1. Sayfaya **Yükselen Konular**'dan tek tıkla geldiyseniz üstte **Yükselen Konulardan Aktarıldı** kartı görünür; tek tıkla yalnızca aktarılan konuyu ya da tüm etkin talepleri inceleyebilirsiniz.
  2. **Örnek KB yükle (7)** ile [examples/yardim-makaleleri.csv](examples/yardim-makaleleri.csv) makalelerini açın veya **KB dosyası seç** ile kendi yardım merkezi makalelerinizi (`CSV`, `TXT`, `JSON`) yükleyin.
  3. **Eksik analizini çalıştır** düğmesine basın. Vektörler oturumda önbelleklendiği için **Kapsama benzerlik eşiği** kaydırıcısını hareket ettirdiğinizde tablo beklemeden anlık güncellenir.
  4. Sağdaki **Editör Karar ve İnceleme Paneli**'nde konu geneli veya tekil bir talep için en yakın mevcut makaleyi okuyup **`Yeni makale gerekli`** ya da **`Mevcut makaleyi güncelle`** kararını notunuzla birlikte kaydedin; tüm kararları **CSV** veya **JSON** olarak dışa aktarın.

![Bilgi Bankası Eksik Analizi — Yükselen konudan aktarım, kapsama boşluğu tablosu ve editör karar paneli](docs/screenshots/10-bilgi-bankasi-eksik.png)

### 3. Türkçe İfade Değişimi ve Arama Davranışı Testi (`⇄ Arama Davranışı Testi`)

**Hangi soruyu yanıtlar?** *"Kullanıcı yazım hatası yaptığında arama aynı doğru çözümü koruyor mu; cümleyi olumsuzlaştırdığında ise doğru biçimde başka çözüme geçiyor mu?"*

- **CheckList yaklaşımı:** [anlamatlasi/search_behavior.py](anlamatlasi/search_behavior.py), **Türkçe Dil Laboratuvarı** mantığını gerçek `document`/`query` arama sıralamasına bağlar ve iki temel davranışı yan yana sınar:
  1. **Değişmezlik (Invariance):** Baz sorguda (örn. *"Kartımdan iki kez çekildi"*) Türkçe karakterler düşürüldüğünde veya günlük eş anlamlı ifadeler kullanıldığında (örn. *"kartimdan iki kere cekildi"*) seçili hedef doğru çözümün sırası (`#1`) korunmalıdır.
  2. **Yönlü Değişim (Directional):** Sorguya olumsuzluk veya farklı bir niyet eklendiğinde (örn. *"Kartımdan hiç çekilmedi, ödeme reddedildi"*) 1. sıradaki çözümün değişmesi veya eski hedefin skorunun belirgin biçimde düşmesi beklenir.
- **Nasıl kullanılır?**
  1. Sol menüden (veya Türkçe Dil Laboratuvarı sağ panelindeki hızlı bağlantıdan) **Arama Davranışı Testi**'ni açın. Sayfa [examples/cozum-katalogu.csv](examples/cozum-katalogu.csv) ve 3 hazır Türkçe senaryoyla doğrudan çalışmaya hazırdır; isterseniz çözüm havuzunu **Bilgi Bankası Makaleleri** veya **Etkin Veri Kümesi** olarak değiştirebilirsiniz.
  2. **Baz sorgu** ve **Hedef doğru çözüm** seçimini yapın; sol panele değişmezlik varyasyonlarını (`+ Türkçe karaktersiz ekle` kısayoluyla tek tıkla ASCII sürüm üretebilirsiniz), sağ panele yönlü değişim varyasyonlarını girin.
  3. **Arama davranışını test et** düğmesine bastığınızda **Sıralama ve Skor Fark (Diff) Tablosu** her varyasyon için `GEÇTİ / UYARI / BAŞARISIZ` sonucunu, `#baz → #yeni` sıra farkını ve `Δskor` değerini gösterir. Satıra tıklayarak sağdaki **Yan Yana Top-5 Sıralama** panelinde baz sorgu ile varyasyonun ilk 5 sonucunu karşılaştırın.

![Arama Davranışı Testi — Değişmezlik ve Yönlü Değişim diff tablosu ile yan yana Top-5 sıralama](docs/screenshots/11-arama-davranisi.png)

### 4. Uzun Belgede Kaynak Paragraf Bulma (`§ Belge Paragraf Arama`)

**Hangi soruyu yanıtlar?** *"Uzun prosedür veya kullanım kılavuzlarında aradığım kural tam olarak hangi bölümün hangi paragrafında geçiyor ve çevresinde ne yazıyor?"*

- **Bölüm başlığı korumalı parçalama:** [anlamatlasi/doc_passage.py](anlamatlasi/doc_passage.py) `PDF` (`pypdf`), `TXT` ve `MD` belgelerini paragraf bazlı parçalarken aktif bölüm başlığı hiyerarşisini (`1. Ödeme Operasyonları › 1.2. Çift Çekim ve Mükerrer Provizyon İadesi`) her parçaya taşır ve gömme girdisine dahil eder. Ayrıca her paragraf için aynı belgedeki **önceki** ve **sonraki** paragraf bağlamını saklar.
- **`Hit@3` değerlendirme kancası:** Arama mühendislerinin parçalama veya sorgu kalitesini nesnel biçimde ölçebilmesi için doğru paragrafın ilk 3 sonuçta gelme oranı (**`Hit@3`**), **`Hit@1`** ve **`MRR@3`** metrikleri hem Python API (`evaluate_hit_at_k`) hem de arayüz üzerinden hesaplanır.
- **Nasıl kullanılır?**
  1. **Belge Paragraf Arama** sayfası varsayılan olarak [examples/odeme-iade-proseduru.md](examples/odeme-iade-proseduru.md) kılavuzuyla açılır; dilerseniz üst alandan kendi `PDF`, `TXT` veya `MD` belgelerinizi çoklu olarak yükleyip **Seçilen belgeleri parçala** diyebilirsiniz.
  2. Doğal dille sorunuzu yazıp **Kaynak paragraf ara** düğmesine tıklayın. Her sonuç kartında **sıra/skor**, **belge adı**, **bölüm başlığı**, sorgu terimleri **vurgulanmış eşleşen paragraf** ve açılır/kapanır **Çevresindeki metin (önceki / sonraki paragraf)** yer alır.
  3. Sağdaki **Hit@3 Değerlendirme Kancası** panelinden hazır 5 soruyla (veya kendi eklediğiniz `Sorgu → Beklenen Bölüm` çiftleriyle) **Hit@3 değerlendirmesini çalıştır** düğmesine basarak erişim başarısını ölçün.

![Belge Paragraf Arama — Bölüm başlığı korumalı vurgulu paragraf sonuçları ve Hit@3 değerlendirme paneli](docs/screenshots/12-belge-paragraf-arama.png)

## Ekran görüntüleri

Görüntüler uygulamanın çalışan sürümünden, yerel **Bilge-embedding-1B** modeliyle alınmıştır. Temel laboratuvar ekranları (`01–08`) aşağıda, yeni eklenen dört operasyonel akışın canlı ekran görüntüleri (`09–12`) ise yukarıdaki ilgili alt başlıklarda ([Yükselen Konular](#1-yükselen-konular-ve-dönem-karşılaştırması--yükselen-konular), [Bilgi Bankası Eksik Analizi](#2-bilgi-bankası-eksik-analizi--bilgi-bankası-eksik-analizi), [Arama Davranışı Testi](#3-türkçe-i̇fade-değişimi-ve-arama-davranışı-testi--arama-davranışı-testi), [Belge Paragraf Arama](#4-uzun-belgede-kaynak-paragraf-bulma--belge-paragraf-arama)) yer alır. Sistem ekranı çekim sırasında ölçülen gerçek değerleri gösterir.

### Anlam Atlası

2B harita, renkli kategoriler, yoğunluk katmanı ve bağlantılı grafiklerin çalışma alanı. Yukarıdaki 3B görüntü aynı örneğin döndürülebilir görünümünü gösterir.

![Anlam Atlası 2B UMAP görünümü](docs/screenshots/01-anlam-atlasi.png)

### Veri Stüdyosu

Etkin veri tablosu, metin ve metadata alanları, kayıt önizlemesi ve dağılımlar.

![Veri Stüdyosu’nda işlenen örnek veri](docs/screenshots/02-veri-studyosu.png)

### Benzerlik Laboratuvarı

Cümle karşılaştırması, kosinüs skoru, benzerlik matrisi ve vektör bileşenleri.

![Benzerlik Laboratuvarı’nda gerçek Bilge çıktısı](docs/screenshots/04-benzerlik.png)

### İzdüşüm Laboratuvarı

PCA ve UMAP karşılaştırması, kategori filtreleri, yeni cümle yerleştirme ve 2B izdüşüm kalite ölçümü.

![PCA ve UMAP 2B karşılaştırması](docs/screenshots/05-izdusum.png)

![Döndürülebilir PCA ve UMAP 3B karşılaştırması](docs/screenshots/07-izdusum-3b.png)

### Türkçe Dil Laboratuvarı

Deney kapsamı, cümle hipotezleri ve yakın ya da karşıt adayların ölçülen benzerlikleri.

![Türkçe dil deneylerinin gerçek model sonuçları](docs/screenshots/03-turkce-dil.png)

### Sistem ve Performans

CPU, RAM ve erişilebilen GPU/VRAM verileri, işlem geçmişi, yerel MCP bağlantısı ve medya önizleme.

![Sistem ve Performans ekranındaki yerel ölçümler](docs/screenshots/06-sistem-performans.png)

## Bilge entegrasyonu

| Adım | Uygulamadaki karşılığı |
| --- | --- |
| Veri hazırlama | [Yerel içe aktarma](anlamatlasi/dataset_import.py) dosyayı önizler, metin ve metadata alanlarını ayrıştırır ve analiz örneğini oluşturur. Dosya özeti ile kayıt sırası kararlı bir satır kimliği sağlar. |
| Model yükleme | [Çıkarım motoru](anlamatlasi/embedding.py) sabit yerel `models/Bilge-embedding-1B` klasörünü doğrular ve dosyaların SHA-256 parmak izini çıkarır. Sentence Transformers yerel dosya kipinde, safetensors ağırlıklarıyla çalışır. CLI doğrulama aracında (`anlamatlasi.model_check`) özel Python kodu için `--reviewed-local-code` bayrağı korunur. |
| Göreve göre vektör üretimi | Karşılaştırma, izdüşüm ve dil deneylerinde `sts` yönergesi kullanılır. Anlamsal aramada koleksiyon `document`, arama metni `query` yönergesiyle kodlanır. |
| Çıktı sözleşmesi | Her metin için 2048 boyutlu, sonlu ve L2-normalize bir `float32` vektör doğrulanır. Cihaz seçimi otomatik, CPU veya CUDA olabilir. Uygun CUDA cihazında model çıkarımı BF16 kullanabilir. |
| Analiz ve çizim | [İzdüşüm modülü](anlamatlasi/projection.py) aynı Bilge vektörlerinden PCA ve UMAP üretir. 2B ve 3B ayrı hesaplanır. Boyut değiştirmek için metinler Bilge’ye tekrar gönderilmez. [Arama](anlamatlasi/search.py) orijinal vektörleri kullanır. |
| Operasyonel akışlar | [Yükselen konular](anlamatlasi/emerging_topics.py) birleşik dönem kümelemesi ve `Δpp` hesabı; [Bilgi bankası eksik analizi](anlamatlasi/kb_gap.py) `query`/`document` kapsama boşluğu ve editör kararları; [Arama davranışı](anlamatlasi/search_behavior.py) CheckList diff analizi; [Belge paragraf arama](anlamatlasi/doc_passage.py) başlık korumalı parçalama ve `Hit@3` değerlendirmesi sunar. |
| Saklama | [Oturum modülü](anlamatlasi/persistence.py) veriyi, seçimleri, ayarları ve varsa kaynak bilgilerini JSON’a yazar. Eski oturum şeması okunabilir. |

```mermaid
flowchart LR
    A[Yerel veri dosyası] --> B[Önizleme ve örnek seçimi]
    B --> C[Bilge yerel çıkarımı]
    C --> D[2048 boyutlu vektörler]
    D --> E[Kosinüs benzerliği ve arama]
    D --> F[PCA ve UMAP]
    F --> G[2B ve 3B Atlas]
```

## Doğrulama

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Yerel modeli arayüzden bağımsız kontrol etmek için, model kodunu inceledikten sonra çalıştırın.

```powershell
.venv\Scripts\python.exe -m anlamatlasi.model_check models/Bilge-embedding-1B --device auto --reviewed-local-code
```

Bu komut üç örnek cümle için vektör boyutunu, model parmak izini, kosinüs skorlarını ve ölçülen süreyi yazdırır. Dış veri akışı doğrulamasında beş biçim ayrı ayrı test edildi. 502,7 MB’lık CSV’den 500 kayıt örneklendi. Ayrı bir Parquet çalışmasında 24 kayıt gerçek Bilge modeliyle işlendi ve iki 3B izdüşüm üretildi. Dört yeni operasyonel akış için de ayrı birim ve arayüz kabul testleri eklendi ([test_emerging_topics.py](tests/test_emerging_topics.py), [test_kb_gap.py](tests/test_kb_gap.py), [test_search_behavior.py](tests/test_search_behavior.py), [test_doc_passage.py](tests/test_doc_passage.py)); özellikle toplam talep hacminin 2 katına çıktığı ancak konu paylarının sabit kaldığı senaryoda büyüme uyarısı verilmediği doğrulanır. Dosya tarama ölçümü tüm uygulama veya model çıkarımı için performans taahhüdü oluşturmaz.

Projenin özellik envanteri [registry/features.json](registry/features.json), kabul kayıtları [docs/ACCEPTANCE.md](docs/ACCEPTANCE.md) ve [registry/acceptance.g01.json](registry/acceptance.g01.json) altında tutulur. Envanter 46 özellik ve 414 kabul noktası tanımlar. Her özelliğin doğrulama durumu kendi kaydında görünür. Tarayıcıda okunabilecek kısa tanıtım [tanıtım.html](tanıtım.html) dosyasındadır.

## Lisans

**ÖZEL LİSANS — TÜM HAKLAR SAKLIDIR**

Telif Hakkı (c) 2026 Seydi Eryılmaz (`@seydivakkas`). Ayrıntılar için [LICENSE](LICENSE) dosyasına bakın.

- Bu yazılım ve ilgili tüm dosyalar yalnızca GitHub üzerinde görüntüleme ve kişisel öğrenim amacıyla inceleme için paylaşılmıştır.
- Yazarın açık yazılı izni olmaksızın kopyalanamaz, çoğaltılamaz, değiştirilemez, dağıtılamaz, ticari/ticari olmayan projelerde kullanılamaz veya tersine mühendislik yapılamaz.
- İzin talepleri için: GitHub `@seydivakkas`.
- *Not: TÜBİTAK BİLGEM `Bilge-embedding-1B` model ağırlıkları bu depoya dahil değildir ve kendi resmî lisans koşullarına tabidir.*
