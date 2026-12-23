# 🤖 ML.NET ile 4 Örnek

Dört farklı makine öğrenmesi örneğinin tarayıcıdan denenebildiği bir uygulama. Araba fiyatı tahmin eder, spam SMS'i yakalar, fotoğraftan atık türünü bulur ve sevdiğiniz filmlere göre film önerir.

C# ve ML.NET ile Sistem Analizi dersi projesi olarak hazırlandı.

**Hazırlayan:** Süleyman Yılmaz (20251129025)

![Film önerisi](docs/images/film.png)

## Örnekler

| Örnek | Ne yapar? | ML.NET görevi | Test sonucu |
|---|---|---|---|
| 🚗 Araba fiyatı | Özelliklerine bakıp ikinci el arabanın fiyatını tahmin eder | Regresyon | R² 0,92, ortalama hata 15.395 TL |
| ✉️ Spam SMS | Mesajın spam olup olmadığını olasılığıyla söyler | İkili sınıflandırma | %99,3 doğruluk |
| ♻️ Atık türü | Fotoğraftaki atığı 6 sınıftan birine ayırır | Görüntü sınıflandırma | %87,3 doğruluk |
| 🎬 Film önerisi | Seçilen filmlere göre 12 film önerir, sebebini yazar | Öneri sistemi | Ortalama hata 0,68 yıldız |

Sonuçlar, verinin eğitimde kullanılmayan %20'lik kısmında ölçüldü.

**Finalde eklenenler:** Film önerisi örneği ve bu açıklama. Vizede teslim edilen sürüm [`vize` etiketinde](../../tree/vize) duruyor.

## Nasıl çalışır?

1. **Veri:** Ham veri okunur, hatalı kayıtlar temizlenir.
2. **Bölme:** Verinin %80'i eğitime, %20'si teste ayrılır.
3. **Eğitim:** Yazılar ve fotoğraflar sayıya çevrilir, model bu sayılardan öğrenir.
4. **Test:** Model, görmediği verilerle ölçülür.
5. **Kayıt:** Eğitilen model `.zip` dosyası olarak `modeller/` klasörüne kaydedilir.
6. **Kullanım:** Web uygulaması bu dosyayı yükler ve tarayıcıdan gelen isteğe cevap verir.

Eğitilmiş modeller projede hazır gelir, denemek için yeniden eğitmek gerekmez.

## Ekran görüntüleri

| Araba fiyatı | Spam SMS |
|---|---|
| ![Araba fiyatı](docs/images/araba.png) | ![Spam SMS](docs/images/sms.png) |

| Atık türü | Film önerisi (telefon) |
|---|---|
| ![Atık türü](docs/images/atik.png) | <img src="docs/images/telefon.png" alt="Telefon görünümü" width="260"> |

## Örneklerin detayı

**🚗 Araba fiyatı**
- Marka, seri, yıl, kilometre, yakıt, vites, motor hacmi, kasa tipi ve satıcı bilgisini kullanır.
- Yazılar One-Hot Encoding ile sayıya çevrilir, FastTree (art arda kurulan karar ağaçları) ile eğitilir.
- Veri 2020 yılına ait olduğu için fiyatlar o yılın piyasasını gösterir.

**✉️ Spam SMS**
- FeaturizeText mesajı kelime ve harf gruplarına göre sayıya çevirir.
- Lojistik regresyon, hangi kelimelerin spam'e işaret ettiğini öğrenir.

**♻️ Atık türü**
- Sınıflar: karton, cam, metal, kağıt, plastik ve diğer çöp.
- Önceden eğitilmiş ResNet modelinin son katmanı bu sınıflara göre yeniden eğitildi (transfer learning).
- En iyi sonucu sade zeminde, tek nesneli fotoğraflarda verir.

**🎬 Film önerisi**
- Matrix Factorization, 610 kişinin 99.979 puanından her film için 32 sayılık bir vektör öğrenir. Aynı kişilerin sevdiği filmlerin vektörleri birbirine benzer.
- Filmin türü modele verilmez, model yalnızca kimin hangi filme kaç puan verdiğini görür.
- Seçilen filmlere en çok benzeyenler önerilir. 4-5 yıldız benzer filmleri öne çıkarır, 1-2 yıldız geriye iter.
- Veri setinde 2018'e kadarki filmler var.

<details>
<summary>Film önerisi nasıl test edildi?</summary>

Kullanıcılar 5 gruba bölündü. Her seferinde bir grup eğitimden tamamen çıkarıldı, yani model bu kişileri hiç görmedi. Her kişinin sevdiği 5 film sisteme verildi ve sevdiği diğer filmlerden en az birinin ilk 12 öneride çıkıp çıkmadığına bakıldı (484 kişi).

| Yöntem | İsabet |
|---|---|
| Tahmini puana göre sıralama (ilk deneme) | %56 |
| **Film benzerliği (kullanılan)** | **%70** |
| Herkese aynı popüler filmleri önerme | %76 |

Popüler filmleri çok kişi izlediği için bu ölçüde önde çıkıyor, ama herkese aynı listeyi veriyor. Projede kişinin seçimine göre değişen öneriler istendiği için film benzerliği kullanıldı.

</details>

## Kullanılan teknolojiler

| Alan | Teknoloji |
|---|---|
| Altyapı | C#, .NET 7, ASP.NET Core Minimal API |
| Makine öğrenmesi | ML.NET 3.0.1 |
| Tablo ve metin | FastTree, SDCA lojistik regresyon |
| Görüntü | ML.NET Vision, TensorFlow, ResNet |
| Öneri | Microsoft.ML.Recommender (Matrix Factorization) |
| Arayüz | HTML, CSS, JavaScript |

## Kurulum

Gerekenler: Visual Studio 2022 ve .NET 7 (ya da daha yeni bir .NET SDK).

1. Projeyi indirin:
   ```
   git clone https://github.com/suleimannn/mlnet-odev.git
   ```
2. `MlOdev.sln` dosyasını Visual Studio ile açın.
3. **Web** projesine sağ tıklayıp **Set as Startup Project** seçin.
4. Projeyi çalıştırın (F5). Tarayıcı kendiliğinden açılır.

Komut satırından çalıştırmak için `dotnet run --project src/Web` yazıp http://localhost:5080 adresini açın.

<details>
<summary>Modelleri yeniden eğitmek</summary>

Ham veriler boyut ve lisans nedeniyle projede yok. Önce indirilir, sonra eğitilir:

```powershell
powershell -ExecutionPolicy Bypass -File veri-indir.ps1
dotnet run --project src/Egitim
```

Tek bir modeli eğitmek için sona adı eklenir: `dotnet run --project src/Egitim -- film` (araba, sms, atik, film).

</details>

<details>
<summary>.NET kurulu olmayan bilgisayarda çalıştırmak</summary>

```powershell
powershell -ExecutionPolicy Bypass -File paketle.ps1
```

Oluşan `paket\MlOdev` klasörü 64 bit Windows bilgisayara kopyalanır ve `BASLAT.bat` dosyasına çift tıklanır.

</details>

## Proje yapısı

```
mlnet-odev/
├── src/
│   ├── Ortak/       Modellere giren ve çıkan veri sınıfları
│   ├── Egitim/      Dört modelin eğitimi ve testi (asıl ML.NET kodu)
│   └── Web/         Web sunucusu, film önerici ve arayüz
├── modeller/        Eğitilmiş modeller ve test sonuçları
├── docs/images/     Ekran görüntüleri
├── CALISMA.md       Ayrıntılı anlatım ve sistem analizi
├── SUNUM.md         Sunum metni ve olası sorular
├── veri-indir.ps1   Ham verileri indirir
└── paketle.ps1      Kurulumsuz paket hazırlar
```

## Veri kaynakları

| Örnek | Veri |
|---|---|
| Araba | [turkeycarmarket](https://github.com/ozyuzer/turkeycarmarket), 8.686 ilan |
| SMS | Turkish SMS Collection (Karasoy ve Ballı, 2021), 4.751 mesaj |
| Atık | [TrashNet](https://github.com/garythung/trashnet), 2.527 fotoğraf |
| Film | [MovieLens](https://grouplens.org/datasets/movielens/) (Harper ve Konstan, 2015), 99.979 puan |
