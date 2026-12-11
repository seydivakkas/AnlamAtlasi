"""Controlled Turkish experiments; scores are observations, not accuracy."""
from dataclasses import dataclass
import numpy as np
from sklearn.manifold import trustworthiness
from .projection import matrix

@dataclass(frozen=True)
class Experiment:
    id: str
    category: str
    anchor: str
    related: str
    contrast: str
    hypothesis: str

EXPERIMENTS = (
    Experiment("E01","Eş anlam","Araç hızlı gidiyor.","Araç süratli gidiyor.","Araç yavaş gidiyor.","Eş anlamlı kullanım daha yakın olabilir."),
    Experiment("E02","Paraphrase","Bilgisayarım yavaş.","Bilgisayarımın performansı düşük.","Bilgisayarım çok hızlı.","Yeniden ifade daha yakın olabilir."),
    Experiment("E03","Olumsuzluk","Bu kararı onaylıyorum.","Bu kararı kabul ediyorum.","Bu kararı onaylamıyorum.","Olumsuzluk anlamı değiştirebilir."),
    Experiment("E04","Zıt anlam","Su sıcak.","Su ılık.","Su soğuk.","Zıt anlamlı sözcükler yine benzer bağlamlarda bulunabilir."),
    Experiment("E05","Sayısal hassasiyet","Ücret 100 TL.","Ücret yüz Türk lirası.","Ücret 1000 TL.","Sayısal değişimin etkisini incele."),
    Experiment("E06","İlişki yönü","Ali, Mehmet'in babasıdır.","Mehmet, Ali'nin oğludur.","Mehmet, Ali'nin babasıdır.","İlişki yönü anlamı değiştirebilir."),
    Experiment("E07","Türkçe morfoloji","Evlerimizden ayrıldık.","Kendi evlerimizden çıktık.","Evlerimize döndük.","Ekler ve yön değişiminin etkisini incele."),
    Experiment("E08","Yazım hataları","Bilgisayar çalışıyor.","Bilgsayar çalışıyor.","Bilgisayar çalışmıyor.","Yazım hatasına dayanıklılığı incele."),
    Experiment("E09","Kullanıcı niyeti","Bilet almak istiyorum.","Bilet satın almak istiyorum.","Bilet iptal etmek istiyorum.","İşlem niyetindeki farkı incele."),
    Experiment("E10","Sosyal üslup","Buraya gel.","Buraya gelebilir misiniz?","Buradan git.","Aynı istek farklı üslupla ifade edilebilir."),
    Experiment("E11","İroni","Harika iş çıkardın, her şey çalışıyor.","Mükemmel iş çıkardın, sistem çalışıyor.","Harika iş çıkardın, yine her şeyi bozdun.","Bağlamlı ironi; duygu sınıflandırması değildir."),
    Experiment("E12","Çoklu niyet","Biletimi değiştir.","Biletimin tarihini değiştir.","Biletimi değiştir ve otelimi iptal et.","Eklenen niyetin etkisini incele."),
    Experiment("E13","Teknik terminoloji","Kosinüs benzerliği vektör açısını ölçer.","Kosinüs benzerliği vektörlerin yönünü karşılaştırır.","Kosinüs fonksiyonu bir trigonometrik fonksiyondur.","Alan içi yakınlık ile ortak terimi ayırmayı incele."),
)

def evaluate(experiment, vectors):
    a=matrix(vectors,3)
    if len(a)!=3:
        raise ValueError("Expected anchor, related, contrast")
    related=float(np.clip(a[0] @ a[1],-1,1))
    contrast=float(np.clip(a[0] @ a[2],-1,1))
    return {"id":experiment.id,"category":experiment.category,"related":related,"contrast":contrast,
            "margin":related-contrast,"ordering":"related" if related>contrast+1e-6 else "contrast" if contrast>related+1e-6 else "tie"}

def projection_quality(vectors,pca,umap,k):
    a=matrix(vectors,3)
    if len(a)>2000:
        raise ValueError("Quality evaluation limited to 2000 records")
    if not isinstance(k,int) or not 1<=k<len(a)/2:
        raise ValueError("Invalid neighborhood size")
    result={}
    for name,coords in (("PCA",pca),("UMAP",umap)):
        z=np.asarray(coords,dtype=np.float64)
        if z.shape!=(len(a),2) or not np.isfinite(z).all():
            raise ValueError("Invalid projection coordinates")
        result[name]=float(trustworthiness(a,z,n_neighbors=k,metric="euclidean"))
    return result
