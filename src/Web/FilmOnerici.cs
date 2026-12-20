// ============================================================
// FİLM ÖNERİCİ
// Eğitilmiş Matrix Factorization modelini (film_model.zip) kullanır.
//
// Model eğitimde her filme ve her kullanıcıya 32 sayılık bir vektör ("zevk vektörü") öğrendi.
// Benzer kişilerin sevdiği filmler birbirine yakın vektörler alır.
//
// Arayüzde film seçen kişiyi model eğitimde görmedi, yani onun bir vektörü yok. Bu yüzden
// seçtiği filmlerin vektörlerine en çok benzeyen filmleri buluyoruz (kosinüs benzerliği).
// Sevdiği filmler (4-5 yıldız) öneriyi kendine çeker, sevmedikleri (1-2 yıldız) iter.
// ============================================================
using System.Text.Json;
using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Trainers.Recommender;
using Ortak;

public class FilmOnerici
{
    private readonly Dictionary<int, float[]> filmVektoru = new();   // film numarası -> birim uzunlukta vektör
    private readonly Dictionary<int, float> genelBegeni = new();     // film numarası -> herkese ne kadar beğenildiği (standart puan)
    public IReadOnlyList<FilmBilgisi> Filmler { get; }
    private readonly Dictionary<int, FilmBilgisi> filmler;
    private readonly List<FilmBilgisi> adaylar;

    // Önerilecek filmler en az bu kadar puan almış olsun (az puanlı filmin vektörü gürültülü olur)
    private const int OneriIcinEnAzPuan = 20;
    // Benzerliğin yanına eklenen "genel beğeni" payı. 495 gerçek kullanıcıyla denendi, en iyi sonuç ~0,2.
    private const float GenelBegeniPayi = 0.2f;

    public FilmOnerici(MLContext ml, string modelYolu, string listeYolu)
    {
        var model = ml.Model.Load(modelYolu, out var girdiSemasi);

        Filmler = JsonSerializer.Deserialize<List<FilmBilgisi>>(File.ReadAllText(listeYolu),
            new JsonSerializerOptions { PropertyNameCaseInsensitive = true })!;
        filmler = Filmler.ToDictionary(f => f.Id);

        // --- Modelin içinden öğrenilmiş vektörleri çıkarıyoruz ---
        var mf = ((TransformerChain<ITransformer>)model).OfType<MatrixFactorizationPredictionTransformer>().Single().Model;
        int k = mf.ApproximationRank;
        var filmMatrisi = mf.LeftFactorMatrix.ToArray();    // satırlar = filmler
        var kisiMatrisi = mf.RightFactorMatrix.ToArray();   // sütunlar = kullanıcılar

        // Anahtar (satır sırası) -> gerçek film numarası eşlemesi modelin şemasında saklı
        VBuffer<float> filmNo = default;
        model.GetOutputSchema(girdiSemasi)["FilmKey"].GetKeyValues(ref filmNo);
        var filmIdleri = filmNo.DenseValues().Select(x => (int)x).ToArray();
        if (filmIdleri.Length != mf.NumberOfRows) throw new Exception("Film sayısı modeldeki satır sayısıyla uyuşmuyor.");

        var hamVektor = filmIdleri.Select((id, i) => (id, v: filmMatrisi[(i * k)..((i + 1) * k)])).ToDictionary(x => x.id, x => x.v);
        adaylar = Filmler.Where(f => f.PuanSayisi >= OneriIcinEnAzPuan && hamVektor.ContainsKey(f.Id)).ToList();

        // Ortalama kullanıcı vektörü: bir filmin "ortalama kişiye" tahmini puanı = genel beğenisi
        var ortKisi = new float[k];
        for (int u = 0; u < kisiMatrisi.Length / k; u++)
            for (int j = 0; j < k; j++) ortKisi[j] += kisiMatrisi[u * k + j] / (kisiMatrisi.Length / k);
        var begeni = adaylar.ToDictionary(f => f.Id, f => Carp(ortKisi, hamVektor[f.Id]));
        float ort = begeni.Values.Average(), ss = MathF.Sqrt(begeni.Values.Average(b => (b - ort) * (b - ort)));
        foreach (var (id, b) in begeni) genelBegeni[id] = (b - ort) / ss;

        // Vektörlerden ortak bileşeni (her filmde olan "iyi film" yönünü) çıkarıp birim uzunluğa getiriyoruz.
        // Böylece benzerlik "ikisi de iyi film" değil "aynı kişiler seviyor" anlamına gelir.
        var ortFilm = new float[k];
        foreach (var f in adaylar) for (int j = 0; j < k; j++) ortFilm[j] += hamVektor[f.Id][j] / adaylar.Count;
        foreach (var (id, v) in hamVektor)
        {
            var c = v.Select((x, j) => x - ortFilm[j]).ToArray();
            var uzunluk = MathF.Sqrt(Carp(c, c));
            filmVektoru[id] = c.Select(x => x / uzunluk).ToArray();
        }
    }

    /// <summary>Yeni kullanıcı: seçtiği filmlere ve verdiği puanlara göre benzer filmleri önerir.</summary>
    public List<object> Oner(IList<(int film, float puan)> secimler, int adet = 12)
    {
        var bilinen = secimler.Where(s => filmVektoru.ContainsKey(s.film) && filmler.ContainsKey(s.film)).ToList();
        if (bilinen.Count == 0) return new();
        var secili = bilinen.Select(s => s.film).ToHashSet();

        return adaylar
            .Where(f => !secili.Contains(f.Id))
            .Select(f =>
            {
                // Her seçilen filme benzerlik × (puan - 3):  5 yıldız çeker, 1 yıldız iter, 3 yıldız etkisiz
                var katkilar = bilinen.Select(s => (s.film, katki: (s.puan - 3) * Carp(filmVektoru[s.film], filmVektoru[f.Id]))).ToList();
                var skor = katkilar.Sum(x => x.katki) / bilinen.Count + GenelBegeniPayi * genelBegeni[f.Id];
                // Öneriye en çok katkı yapan seçim = sebep. Sevdiğin filme benzediği için ya da sevmediğin filme benzemediği için.
                var enCok = katkilar.MaxBy(x => x.katki);
                var puan = bilinen.First(s => s.film == enCok.film).puan;
                var sebep = enCok.katki <= 0.02f ? null
                    : puan > 3 ? $"{filmler[enCok.film].Ad} filmini sevdiğin için"
                    : $"{filmler[enCok.film].Ad} filmini sevmediğin için";
                return (f, skor, sebep);
            })
            .OrderByDescending(x => x.skor)
            .Take(adet)
            .Select(x => (object)new { id = x.f.Id, ad = x.f.Ad, yil = x.f.Yil, turler = x.f.Turler, ortalama = x.f.OrtalamaPuan, puanSayisi = x.f.PuanSayisi, sebep = x.sebep })
            .ToList();
    }

    private static float Carp(float[] a, float[] b)
    {
        float t = 0;
        for (int i = 0; i < a.Length; i++) t += a[i] * b[i];
        return t;
    }
}
