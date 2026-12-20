# ML.NET ile 4 Örnek

Sistem Analizi dersi, ML.NET grubu. ML.NET'in dört farklı makine öğrenmesi görevini gerçek verilerle gösteren, tarayıcıdan denenebilen bir uygulama.

**Hazırlayan:** Süleyman Yılmaz (20251129025)

> **Finalde eklenenler**
> - **4. örnek: Film öneri sistemi (Matrix Factorization).** Sevdiğin filmleri seçip yıldız veriyorsun, sistem sana 12 film öneriyor ve her önerinin sebebini yazıyor.
> - Bu README, projeyi baştan sona anlatacak şekilde genişletildi.
> - Çalışma rehberine ([CALISMA.md](CALISMA.md)) ve sunum metnine ([SUNUM.md](SUNUM.md)) film örneği eklendi.
>
> Vizede teslim edilen sürüm `vize` etiketinde duruyor: [vize sürümünü gör](../../tree/vize)

![Film önerisi ekranı](docs/film-onerisi.jpg)

## Örnekler ve sonuçlar

| # | Örnek | ML.NET görevi | Veri | Test sonucu |
|---|---|---|---|---|
| 1 | İkinci el araba fiyatı | Regresyon (sayı tahmini) | 2020 Türkiye ikinci el ilanları, 8.686 ilan ([kaynak](https://github.com/ozyuzer/turkeycarmarket)) | R² = 0,92, ortalama hata ~15 bin TL |
| 2 | Spam SMS | İkili sınıflandırma (evet/hayır) | Türkçe SMS koleksiyonu, 4.751 mesaj (Karasoy ve Ballı, 2021) | %99,3 doğruluk |
| 3 | Atık türü | Görüntü sınıflandırma (transfer learning) | TrashNet, 2.527 fotoğraf, 6 sınıf ([kaynak](https://github.com/garythung/trashnet)) | %87,3 doğruluk |
| 4 | **Film önerisi** | **Öneri sistemi (Matrix Factorization)** | MovieLens, 610 kişinin 99.979 film puanı ([kaynak](https://grouplens.org/datasets/movielens/)) | Ortalama puan hatası 0,68 yıldız |

Bütün sonuçlar, modelin eğitimde **hiç görmediği** test verisinden (verinin %20'si) ölçüldü.

## Örneklerin detayı

### 1. İkinci el araba fiyatı (Regresyon)
Marka, seri, model yılı, kilometre, yakıt, vites, motor hacmi, kasa tipi ve satıcıya bakarak arabanın fiyatını tahmin eder.
Yazı olan özellikler **One-Hot Encoding** ile sayıya çevrilir, **FastTree** (art arda kurulan karar ağaçları) ile eğitilir.
Sıfır km, hasarlı ve fiyatı hatalı ilanlar eğitimden önce temizlendi. Fiyatlar 2020 piyasasına göredir.

### 2. Spam SMS (İkili sınıflandırma)
Bir SMS'in spam mı normal mi olduğunu ve spam olma olasılığını söyler.
**FeaturizeText** metni kelime ve harf gruplarına göre sayılara çevirir, **SDCA lojistik regresyon** her kelimeye bir ağırlık öğrenir.
Kesinlik %99,2, duyarlılık %99,4.

### 3. Atık türü (Görüntü sınıflandırma)
Fotoğraftaki atığın karton, cam, metal, kağıt, plastik ya da diğer çöp olduğunu söyler.
Sıfırdan eğitmek yerine milyonlarca fotoğrafla önceden eğitilmiş **ResNet** modelinin son katmanı bizim 6 sınıfımıza göre yeniden eğitildi (**transfer learning**).

### 4. Film önerisi (Öneri sistemi) — finalde eklendi
Sevdiğin birkaç filmi seçip yıldız veriyorsun, sistem daha önce seçmediğin filmlerden 12 tane öneriyor.

- **Veri:** MovieLens (ml-latest-small). Her satır sadece "kullanıcı, film, puan". Modele filmin türü ya da konusu **verilmiyor**.
- **Algoritma:** **Matrix Factorization.** Model her filme ve her kişiye 32 sayılık bir "zevk vektörü" öğrenir. Bir kişinin bir filme vereceği puan, bu iki vektörün çarpımıdır. Aynı kişilerin sevdiği filmler kendiliğinden birbirine yakın vektörler alır (işbirlikçi filtreleme).
- **Pipeline:** `MapValueToKey` (kullanıcı ve film numaralarını sıra numarasına çevirir) → `MatrixFactorization` (rank 32, 40 tur, lambda 0,1).
- **Sonuç:** test verisindeki ~20 bin puanı ortalama **0,68 yıldız** hatayla tahmin ediyor (RMSE 0,87).
- **Yeni kullanıcı sorunu (cold start):** Arayüzde film seçen kişi veri setinde yok, modelde onun vektörü yok. Çözüm olarak modelden film vektörlerini çıkarıp, seçilen filmlere **en çok benzeyen** filmleri buluyoruz (kosinüs benzerliği). 4-5 yıldız benzerlerini çeker, 1-2 yıldız iter. Her önerinin yanında hangi seçim yüzünden geldiği yazar.
- **Yöntem seçimi:** Üç öneri yöntemi 495 gerçek kullanıcıyla denendi. Kişinin sevdiği 5 film verilip, sakladığımız diğer sevdiklerinden en az biri ilk 12 öneride çıkıyor mu diye bakıldı. Kullanılan yöntem **%75**, ilk denenen yöntem %56 isabet verdi.

## Sistem tasarımı

```
[Ham veri: CSV / fotoğraflar]
        │  veri-indir.ps1
        ▼
[Eğitim programı: src/Egitim] ── temizleme → %80/%20 bölme → pipeline → Fit → test → kaydet
        │
        ▼
[modeller/: araba_model.zip, sms_model.zip, atik_model.zip, film_model.zip + sonuclar.json]
        │
        ▼
[Web sunucusu: src/Web] ◄── istek (JSON / fotoğraf) ── [Tarayıcı: wwwroot/index.html]
        │                                                   ▲
        └──────────────── tahmin / öneri (JSON) ────────────┘
```

Eğitim ve kullanım iki ayrı program: model bir kez eğitilip `.zip` olarak kaydediliyor, web sunucusu açılırken bu dosyaları yüklüyor. Böylece arayüzü açmak için veri indirmeye ya da eğitime gerek kalmıyor.

**Web sunucusunun uç noktaları:**

| Adres | Yöntem | Ne yapar |
|---|---|---|
| `/api/araba/secenekler` | GET | Açılır listeler için marka, seri ve diğer seçenekler |
| `/api/araba/tahmin` | POST | Araba bilgilerini alır, tahmini fiyatı döner |
| `/api/sms/tahmin` | POST | Mesajı alır, spam sonucunu ve olasılığını döner |
| `/api/atik/tahmin` | POST | Fotoğrafı alır, atık türünü ve her sınıfın olasılığını döner |
| `/api/film/liste` | GET | Arama kutusu için film listesi (en az 10 puan almış 2.248 film) |
| `/api/film/oner` | POST | Seçilen filmleri ve yıldızları alır, 12 öneriyi sebebiyle döner |
| `/api/sonuclar` | GET | Modellerin test sonuçları |

## Çalıştırma

Proje **.NET 7** ve **ML.NET 3.0.1** ile yazıldı. Gereken tek şey .NET 7 SDK ya da daha yeni bir .NET SDK. Repoyu `git clone` ile ya da GitHub'daki **Code → Download ZIP** ile indirebilirsin.

Eğitilmiş modeller repoda hazır, yani **direkt arayüzü açabilirsin**:

**Visual Studio 2022 ile:** `MlOdev.sln` dosyasını aç. **Web** projesine sağ tıklayıp **Set as Startup Project** de, sonra ▶ butonuna bas. Tarayıcı kendiliğinden açılır.

**Komut satırından:**

```powershell
dotnet run --project src/Web
```

Sonra tarayıcıda http://localhost:5080 adresini aç.

### .NET kurulu olmayan bilgisayar için paket

Kurulum gerektirmeyen bir sürüm hazırlanabilir (içinde .NET de var, hedef bilgisayarda sadece 64-bit Windows yeterli):

```powershell
powershell -ExecutionPolicy Bypass -File paketle.ps1
```

`paket\MlOdev` klasörünü istediğin bilgisayara kopyala ve **BASLAT.bat** dosyasına çift tıkla. Tarayıcı kendiliğinden açılır.

### Modelleri yeniden eğitmek istersen

Ham veriler repoda yok (boyut ve lisans nedeniyle). Önce indir, sonra eğit:

```powershell
powershell -ExecutionPolicy Bypass -File veri-indir.ps1

# Modelleri eğit (modeller/ klasörüne kaydeder). Atık modeli birkaç dakika sürer.
dotnet run --project src/Egitim

# Sadece birini eğitmek için: araba | sms | atik | film
dotnet run --project src/Egitim -- film
```

## Klasörler

- `data/` indirilen ham veriler (repoda yok, `veri-indir.ps1` oluşturur)
- `src/Ortak/Modeller.cs` modele giren ve modelden çıkan veri sınıfları
- `src/Egitim/Program.cs` dört modelin eğitimi ve testi (asıl ML.NET kodu burada)
- `src/Web/Program.cs` tahmin yapan küçük web sunucusu
- `src/Web/FilmOnerici.cs` film modelinin vektörleriyle öneri yapan sınıf
- `src/Web/wwwroot/index.html` tarayıcıdaki arayüz
- `modeller/` eğitilmiş modeller (`*.zip`), film listesi ve başarı sonuçları (`sonuclar.json`)
- `SUNUM.md` sunumda söylenecekler ve olası sorular
- `CALISMA.md` kapsamlı çalışma rehberi (kavramlar, her örneğin detayı, sistem analizi, sorular)

## Kullanılan teknolojiler

C#, .NET 7, ASP.NET Core (minimal API), ML.NET 3.0.1 (`Microsoft.ML.FastTree`, `Microsoft.ML.Vision`, `Microsoft.ML.Recommender`), TensorFlow (atık modeli için), sade HTML/CSS/JavaScript arayüz.

## Sınırlar

- Araba fiyatları 2020 piyasasına göre.
- Atık modeli sade zeminde tek nesneyle eğitildi, kalabalık fotoğraflarda zorlanır. Alakasız bir fotoğrafta da 6 sınıftan birini seçer.
- SMS modeli 2021'e kadarki spam kalıplarını biliyor.
- Film modeli 2018'e kadarki filmleri biliyor. Sadece en az 20 kişinin puanladığı 1.290 film öneriliyor. Çok puan alan klasikler (Forrest Gump gibi) bazen her listeye girebiliyor.

## Veri kaynakları

- **Araba:** [turkeycarmarket](https://github.com/ozyuzer/turkeycarmarket)
- **SMS:** Turkish SMS Collection (Karasoy ve Ballı, 2021)
- **Atık:** [TrashNet](https://github.com/garythung/trashnet), Gary Thung ve Mindy Yang
- **Film:** F. Maxwell Harper ve Joseph A. Konstan (2015). The MovieLens Datasets: History and Context. *ACM TiiS*. [GroupLens](https://grouplens.org/datasets/movielens/). Puanlar Microsoft'un [ML.NET örnek reposundan](https://github.com/dotnet/machinelearning-samples) indirildi.
