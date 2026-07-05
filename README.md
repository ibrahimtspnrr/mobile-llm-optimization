# Mobil ve Gömülü Sistemler için Hafif Dil Modeli Geliştirme ve Dağıtımı

**Hazırlayan:** İbrahim Taşpınar
**Tarih:** Temmuz 2026

---

## 1. Projenin Amacı

Bu çalışma, büyük dil modellerinin (LLM) sınırlı hesaplama kaynağına ve belleğe sahip mobil/gömülü cihazlarda gerçek zamanlı çalıştırılabilmesi için gerekli model sıkıştırma ve optimizasyon tekniklerini araştırmak amacıyla yürütülmüştür. Çalışma, niceleme (quantization) yöntemlerinin sistematik olarak karşılaştırılmasını ve elde edilen bulguların Android platformunda uçtan uca bir çıkarım (inference) hattı ile doğrulanmasını kapsamaktadır.

## 2. Yöntem ve Araçlar

Çalışma üç aşamada yürütülmüştür:

1. **Temel kavram doğrulama** — GPT-2 (124M parametre) üzerinde niceleme mantığının küçük ölçekte test edilmesi
2. **Gerçek model deneyleri** — Llama 3.2 1B Instruct üzerinde çoklu niceleme karşılaştırması
3. **Mobil platform entegrasyonu** — Android üzerinde MediaPipe LLM Inference API ile gerçek cihaz testi

Kullanılan araçlar: PyTorch, Hugging Face Transformers, bitsandbytes, llama.cpp (llama-cpp-python), MediaPipe LLM Inference API, Android Studio.

## 3. Niceleme Yöntemlerinin Karşılaştırılması

### 3.1 Araç Seçimi Üzerine Bir Bulgu

İlk denemede, GPU-odaklı `bitsandbytes` kütüphanesi CPU ortamında test edilmiştir. Sonuçlar, bu aracın **mobil/CPU senaryosu için uygun olmadığını** göstermiştir:

| Yöntem | Boyut | Üretim Süresi |
|---|---|---|
| FP32 (transformers) | 4714 MB | 4.55 s |
| INT8 (bitsandbytes, CPU) | 1429 MB | **19.65 s** |
| GGUF Q4_K_M (llama.cpp) | 808 MB | **1.07 s** |

`bitsandbytes`'ın INT8 niceleme algoritması GPU'larda donanımsal hızlanma için tasarlanmıştır; CPU'da bu format için gereken ekstra dequantization işlemleri, boyut avantajını fazlasıyla götürmüş ve modeli **4 kat yavaşlatmıştır**. Bu bulgu, mobil/edge dağıtımlar için doğru aracın (llama.cpp / GGUF) GPU-odaklı araçlardan (bitsandbytes) ayrı değerlendirilmesi gerektiğini ortaya koymaktadır.

### 3.2 GGUF Niceleme Seviyelerinin Karşılaştırılması

Llama 3.2 1B Instruct modeli, üç farklı niceleme seviyesinde (Q4_K_M, Q5_K_M, Q8_0) llama.cpp ile test edilmiştir. Ölçümler, 5 farklı konudaki prompt üzerinden alınan ortalamalara dayanmaktadır (tokens/second metriği dahil):

| Model | Boyut (MB) | Ort. Süre (s) | Ort. Hız (tok/s) |
|---|---|---|---|
| **Q4_K_M** | 770.28 | 1.09 | 36.6 |
| Q5_K_M | 869.28 | 1.13 | 35.8 |
| Q8_0 | 1259.88 | 1.40 | 28.6 |

**Bulgular:**
- Q4_K_M'den Q8_0'a geçişte dosya boyutu %64 artarken, çıkarım hızı %22 azalmıştır.
- Q4_K_M ile Q5_K_M arasındaki hız farkı yalnızca %2'dir, ancak boyut farkı %13'tür — bu, Q5_K_M'in mobil dağıtım için "gereksiz maliyetli" bir ara nokta olduğunu göstermektedir.
- Üç seviyede de çıktı kalitesi tutarlı ve akıcı kalmıştır (bitsandbytes denemesindeki tekrar döngüsü sorunu gözlenmemiştir).

**Sonuç:** Kaynak kısıtlı mobil/İHA operasyon sistemleri için **Q4_K_M niceleme seviyesi**, boyut/hız/kalite dengesi açısından en uygun aday olarak değerlendirilmiştir.

## 4. Android Platform Entegrasyonu

Google'ın resmi **MediaPipe LLM Inference Android Demo** projesi temel alınarak, bir Samsung SM-A515F cihazında uçtan uca test gerçekleştirilmiştir.

**Karşılaşılan ve çözülen teknik engeller:**
- Windows uzun dosya yolu (long path) desteğinin etkinleştirilmesi
- C++ derleme ortamının (Visual Studio Build Tools) kurulması
- 12. nesil Intel işlemcilerde (hibrit P-core/E-core mimarisi) AVX-512 komut seti uyumsuzluğunun CPU'ya özel derleme ile aşılması
- Model deposu erişim izinlerinin (Hugging Face gated repository) yönetilmesi

**Sonuç:** `Qwen2.5-1.5B-Instruct` modeli, MediaPipe LLM Inference API üzerinden cihaza indirilmiş ve **internet bağlantısı olmadan, tamamen yerel olarak** çalıştırılmıştır. Model, doğal dilde sorulan bir soruya ("What is artificial intelligence?") tutarlı ve yapılandırılmış bir yanıt üretmiştir.

## 5. Karşılaşılan Kısıt: Model Dönüştürme Hattı

Llama 3.2 1B'nin doğrudan Android'de test edilmesi hedeflenmiş, ancak iki engelle karşılaşılmıştır:

1. Google'ın `litert-community/Llama-3.2-1B-Instruct` model deposu, MediaPipe örnek projesinin koduna gömülü olmasına rağmen **kaldırılmış** durumdadır (doğrulama: Hugging Face arama motorunda 0/5180 sonuç).
2. Kendi model dönüştürme hattını (`ai-edge-torch` ile transformers → `.task` formatı) kurma girişimi, üç farklı sürüm stratejisiyle (otomatik çözümleme, sabit sürüm, alt sınır belirleme) denenmiş; her durumda kütüphanenin bağımlılık zincirinin (`ai-edge-tensorflow`, `ai-edge-litert`) PyPI üzerinde yayınlanmamış geliştirme (dev/nightly) sürümlerine referans verdiği tespit edilmiştir.

Bu bulgu, hızlı gelişen ML tooling ekosistemlerinde paket istikrarının üretim ortamları için bir risk faktörü teşkil ettiğini göstermektedir ve gelecek çalışma olarak not edilmiştir (örneğin Google Colab üzerinden, önceden yapılandırılmış bir ortamda dönüştürme denenmesi önerilir).

## 6. Genel Değerlendirme ve Çıkarımlar

1. **Doğru aracın seçimi, doğru niceleme seviyesinden daha kritiktir.** GPU-odaklı bir kütüphanenin CPU'da kullanılması, niceleme seviyesinden bağımsız olarak performansı ciddi şekilde bozabilmektedir.
2. **Agresif niceleme (Q4), mobil senaryoda kalite kaybı yaratmadan önemli boyut/hız kazancı sağlamaktadır** — bu, kaynak kısıtlı İHA/mobil sistemlerde tercih edilebilir bir stratejidir.
3. **Üçüncü parti model depolarına bağımlılık, üretim sistemlerinde bir kırılganlık kaynağıdır** — hem model deposunun kaldırılması hem de dönüştürme kütüphanesinin kararsız sürüm yönetimi, bu riski somut biçimde göstermiştir.
4. **Uçtan uca bir mobil LLM dağıtım hattı** (model seçimi → niceleme → cihaz üzerinde çalıştırma) başarıyla kurulmuş ve gerçek bir Android cihazda doğrulanmıştır.

## 7. Kullanılan Teknolojiler

`Python`, `PyTorch`, `Hugging Face Transformers`, `bitsandbytes`, `llama.cpp` / `llama-cpp-python`, `GGUF`, `MediaPipe LLM Inference API`, `Kotlin` / `Android Studio`, `Git`

## 8. Ekler

- Python deney betikleri: `test_model.py`, `quantize_test.py`, `llama_quantize.py`, `compare_quantization_v2.py`
- Android entegrasyon ekran görüntüleri: model seçim ekranı, cihazda üretilen çıktı örneği
- Model dönüştürme deneme günlükleri: `ai-edge-torch` bağımlılık çakışması kayıtları

---

