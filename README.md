# AnlamAtlası

[![Lisans: All Rights Reserved](https://img.shields.io/badge/license-All%20Rights%20Reserved-red?style=flat-square)](LICENSE)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square)
![Çevrimdışı](https://img.shields.io/badge/%C3%87al%C4%B1%C5%9Fma%20Modu-Yerel%20%C2%B7%20%C3%87evrimd%C4%B1%C5%9F%C4%B1-0F766E?style=flat-square)
![Model](https://img.shields.io/badge/Model-Bilge--embedding--1B%20(2048B)-1D4ED8?style=flat-square)

AnlamAtlası, Türkçe metinleri **TÜBİTAK BİLGEM Bilge-embedding-1B** ile yerelde inceleyen bir araştırma uygulamasıdır. Bir veri kümesindeki benzer metinleri bulabilir, kategorilerin nerede örtüştüğünü inceleyebilir, PCA ve UMAP sonuçlarını 2B ve 3B olarak karşılaştırabilir ve Türkçe dil örnekleri üzerinde kontrollü deneyler yapabilirsiniz.

Uygulama Streamlit ile çalışır. Model ağırlıkları ve bağımlılıklar hazır olduğunda dosya işleme, model çıkarımı ve görselleştirme çevrimdışı yapılır. Model ağırlıkları bu depoya dahil değildir. Modelin kökeni, görev yönergeleri ve erişim koşulları için [TÜBİTAK BİLGEM’in resmî model kartına](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) bakın.

[Kurulum](#kurulum) · [İlk analiz](#ilk-analiz) · [Ekran görüntüleri](#ekran-görüntüleri) · [Bilge entegrasyonu](#bilge-entegrasyonu) · [Doğrulama](#doğrulama) · [Lisans](#lisans)

![AnlamAtlası’nda gerçek Bilge vektörleriyle oluşturulan 3B UMAP haritası](docs/screenshots/08-atlas-3b.png)

## Kullanım amacı ve kapsam

- **Veriyi keşfetme.** Türkçe haber, yorum veya araştırma metinlerini yükleyin. Metadata ile filtreleyin ve örnek cümlelerin yakın komşularını inceleyin.
- **Anlamsal benzerlik ve arama.** Cümle çiftlerini, bir metin grubunu veya bir sorguya en yakın belgeleri orijinal 2048 boyutlu vektörler üzerinden karşılaştırın.
- **İzdüşüm ve kümeleme.** PCA ve UMAP ile yerleşimleri karşılaştırın. 2B Atlas üzerinde yoğunluk konturlarını, kümeleme sonuçlarını ve aykırı kayıtları inceleyin. 3B görünümde haritayı döndürüp yakınlaştırın.
- **Türkçe dil deneyleri.** Eş anlam, olumsuzluk, sayısal hassasiyet ve morfoloji dahil 13 deney grubunda modelin aday cümleleri nasıl sıraladığını inceleyin.
- **Tekrar üretilebilir analiz.** Seçili kayıtları dışa aktarın, oturumu JSON olarak kaydedin ve aynı örnekleme ayarlarıyla tekrar çalışın.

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

## Ekran görüntüleri

Görüntüler uygulamanın çalışan sürümünden alınmıştır. Veri ekranlarında 24 kayıtlık örnek, vektör tabanlı ekranlarda gerçek Bilge çıktısı kullanılmıştır. Sistem ekranı çekim sırasında ölçülen değerleri gösterir. Çekimler önceki sürüme ait olduğu için güncel dış veri içe aktarma paneli görüntülerde yer almaz.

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

Bu komut üç örnek cümle için vektör boyutunu, model parmak izini, kosinüs skorlarını ve ölçülen süreyi yazdırır. Dış veri akışı doğrulamasında beş biçim ayrı ayrı test edildi. 502,7 MB’lık CSV’den 500 kayıt örneklendi. Ayrı bir Parquet çalışmasında 24 kayıt gerçek Bilge modeliyle işlendi ve iki 3B izdüşüm üretildi. Dosya tarama ölçümü tüm uygulama veya model çıkarımı için performans taahhüdü oluşturmaz.

Projenin özellik envanteri [registry/features.json](registry/features.json), kabul kayıtları [docs/ACCEPTANCE.md](docs/ACCEPTANCE.md) ve [registry/acceptance.g01.json](registry/acceptance.g01.json) altında tutulur. Envanter 46 özellik ve 414 kabul noktası tanımlar. Her özelliğin doğrulama durumu kendi kaydında görünür. Tarayıcıda okunabilecek kısa tanıtım [tanıtım.html](tanıtım.html) dosyasındadır.

## Lisans

**ÖZEL LİSANS — TÜM HAKLAR SAKLIDIR**

Telif Hakkı (c) 2026 Seydi Eryılmaz (`@seydivakkas`). Ayrıntılar için [LICENSE](LICENSE) dosyasına bakın.

- Bu yazılım ve ilgili tüm dosyalar yalnızca GitHub üzerinde görüntüleme ve kişisel öğrenim amacıyla inceleme için paylaşılmıştır.
- Yazarın açık yazılı izni olmaksızın kopyalanamaz, çoğaltılamaz, değiştirilemez, dağıtılamaz, ticari/ticari olmayan projelerde kullanılamaz veya tersine mühendislik yapılamaz.
- İzin talepleri için: GitHub `@seydivakkas`.
- *Not: TÜBİTAK BİLGEM `Bilge-embedding-1B` model ağırlıkları bu depoya dahil değildir ve kendi resmî lisans koşullarına tabidir.*
