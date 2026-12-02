# SAIE Project Genesis v0.3

Genesis, üç aday kuvvet yasasından hangisinin iki parçacığın hareketini ürettiğini ölçümlerden kestirir. v0.3'te deneyin başarısı, sabitlenen modelin ailesinin gizli aileyle eşleşmesiyle ölçülür. Ayrılmış uzaklıklardaki kuvvet tahmin hatası (RMSE) ikinci ölçüttür.

## Sonuç

Her koşuda her yönteme aynı 3 başlangıç ölçümü ve kendi seçtiği 5 ölçüm verildi. İlk 60 dünya v0.2 referans çalışmasındaki dünyalardır. Ardından yöntemleri aynı kuralla 60 yeni tohumda tekrar sınadık.

| Tohumlar | v0.3 doğru aile | v0.2 doğru aile | Rastgele doğru aile | Ortalama test RMSE (v0.3 / v0.2 / rastgele) |
| --- | ---: | ---: | ---: | --- |
| 1–60 | 34/60 | 33/60 | 21/60 | 0,02238 / 0,02343 / 0,04363 |
| 61–120 | 46/60 | 44/60 | 21/60 | 0,02280 / 0,02350 / 0,06596 |
| Toplam | **80/120** | **77/120** | **42/120** | |

v0.3 rastgele seçimi iki seride de geçti. v0.2 karşısında fark küçük. İlk seride 6 dünyada yalnızca v0.3, 5 dünyada yalnızca v0.2 doğru bildi. İkinci seride bu sayılar 7 ve 5 oldu. İki taraflı kesin McNemar testinde v0.2 karşılaştırmasının p değerleri sırasıyla 1,000 ve 0,774. Sonuç v0.2'ye karşı güvenilir bir üstünlük göstermiyor. Rastgele seçimle aynı eşleştirilmiş karşılaştırmalarda v0.3 lehine ve aleyhine sayılar ilk seride 18 ve 5, ikinci seride 27 ve 2 oldu. Rapordaki p değerleri her yöntem çifti için ayrı hesaplandı.

| Gerçek aile (iki seri birlikte) | v0.3 doğru | v0.2 doğru | Rastgele doğru |
| --- | ---: | ---: | ---: |
| `softened_power` | 32/40 | 28/40 | 21/40 |
| `quadratic_core` | 22/40 | 27/40 | 8/40 |
| `shifted_power` | 26/40 | 22/40 | 13/40 |

## Bir sonraki uzaklık nasıl seçiliyor?

1. Simülatör gürültülü hız ölçümleri verir. Araştırmacı bu hızlardaki değişimi parçacıklar arasındaki doğrultuya izdüşürerek yük çarpımı başına radyal kuvveti kestirir.
2. **v0.3** (`disagreement`), o ana kadarki ölçümlere her ailenin en iyi uyan modelini alır. Kalan her uzaklıkta üç kuvvet tahmini yapar. En büyük ve en küçük tahmin arasındaki farkı hesaplar ve bu farkın en yüksek olduğu uzaklığı seçer. Aileler eşit söz hakkına sahiptir. Eşit puanda havuzdaki ilk uzaklık seçilir. Her yeni ölçümden sonra temsilci modeller yeniden kestirilir.
3. **v0.2** (`adaptive`) aday modellerin tahminlerini eğitime uyumlarına göre ağırlıklandırır ve genlik belirsizliğini de hesaba katar. **Rastgele seçim** (`random`) kalan adaylara eşit olasılık verir.
4. Üç yöntem aynı 36 adaydan tekrarsız seçim yapar. Bir dünyada aynı adayın gürültüsü de aynıdır. Her yöntem yalnızca kendi eğitim ölçümlerini görür. Son aile kararını üçü de aynı kuralla, en düşük eğitim kare hatasıyla verir. Üç karar sabitlenince 24 ortak test uzaklığındaki kuvvet hataları hesaplanır ve ardından gerçek aile günlüğe yazılır.

Bu ölçüt iki aile arasındaki en büyük farkı hedefler. Üçüncü aile diğerlerinden biriyle yakın tahminler verdiğinde o ikisini ayırmak hâlâ güç olabilir. Sonuçlar bu üç aday aile, ölçüm gürültüsü, uzaklık aralığı ve deney bütçesi için geçerlidir.

## Çalıştırma

Python 3.10 veya üzeri yeterli. Proje yalnızca Python standart kütüphanesini kullanır. Ek paket, API anahtarı, internet bağlantısı, LLM ve GPU gerekmez.

### Fedora

Terminali `saie-genesis` klasöründe aç. Python sürümünü kontrol et, ardından karşılaştırmayı ve otomatik testleri çalıştır.

```bash
python3 --version
python3 -m genesis
python3 -m unittest discover -s tests -v
```

`python3` bulunamazsa Fedora'da `sudo dnf install python3` ile kurabilirsin.

### Windows

PowerShell'i `saie-genesis` klasöründe aç. Dosya Gezgini'nde klasörün adres çubuğuna `powershell` yazıp Enter'a basabilirsin.

```powershell
py -3 --version
py -3 -m genesis
py -3 -m unittest discover -s tests -v
```

`py` komutu yoksa `python --version` ile sürümü kontrol et ve diğer komutlarda `py -3` yerine `python` kullan. Kullanılabilir bir Python yoksa Python 3.10 veya üzerini kurup PowerShell'i yeniden aç.

İlk çalıştırma `runs/genesis-v03` klasörünü oluşturur. Her yeni çalıştırma için farklı bir çıktı yolu ver. Örneğin tek eşleştirilmiş koşuyu üç ek deneyle denemek için Fedora'da şu komutu kullan.

```bash
python3 -m genesis --seed 42 --seeds 1 --budget 3 --out runs/deneme-42
```

`--seed` başlangıç tohumunu, `--seeds` ardışık tohumların sayısını, `--budget` ise üç ortak başlangıç ölçümüne eklenecek deney sayısını belirler. Ek bütçe 0 ile 36 arasında olabilir.

İkinci seriyi tekrar çalıştırmak için Fedora'da aşağıdaki komutu kullan. Windows'ta başındaki `python3` yerine `py -3` yaz.

```bash
python3 -m genesis --seed 61 --seeds 60 --budget 5 --out runs/tekrar-61
```

## Gizli dünyalar ve hipotezler

`r` parçacıklar arası uzaklık, `s` yumuşatma ölçeği ve `x = r/s` olsun. Birinci parçacıktan ikinciye yönelen birim vektör `r̂` için kuvvet `F₁ = −k·q₁·q₂·g(x)·r̂`, ikinci parçacık için `F₂ = −F₁` olur. Aynı işaretli yükler birbirini iter, zıt işaretliler birbirini çeker.

| Aile | Kuvvet profili `g(x)` |
| --- | --- |
| `softened_power` | `1 / (1 + x^p)` |
| `quadratic_core` | `1 / (1 + x²)^(p/2)` |
| `shifted_power` | `1 / (1 + x)^p` |

Aileler sırayla değişir. Böylece her üç ardışık koşuda üç aileden birer örnek bulunur. Ölçek her tohumda ayrı bir rastgele sayı üreteciyle [0,75; 1,65] aralığındaki sürekli düzgün dağılımdan çekilir. Aile ve ölçek değişiminin etkisini incelemek için simülatörde `k = 2,4` ve `p = 2,7` sabit tutulur.

Araştırmacı üç adayın formüllerini, merkezi kuvvet yönünü, kütleleri, yük çarpımına bağımlılığı ve ölçüm gürültüsünü önceden bilir. Koşunun gizli ailesini ve katsayılarını yalnızca değerlendirme katmanı kullanır. `researcher.py` simülatörü içe aktarmaz. Her aile için `p` değerlerini 1,5–4,5 aralığında 0,125 adımla, `s` değerlerini 0,55–1,95 aralığında 0,05 adımla tarar ve işaretli genliği en küçük karelerle bulur. Gerçek üs iki ızgara noktası arasındadır. Üç yöntem aynı kestirim kodunu kullanır.

## Sonuç dosyaları

[v0.3 sürümünde](../../releases/tag/v0.3) her deney serisi için ayrı ZIP dosyası bulunur. `genesis-v0.3-seeds-1-60.zip` ilk 60 dünyayı, `genesis-v0.3-seeds-61-120.zip` sonraki 60 dünyayı içerir.

- `report.json` içinde `correct_family` doğru aile sayılarını, `paired_family_vs` v0.3'ün her karşılaştırma yöntemiyle eşleştirilmiş sonuçlarını, `by_family` gerçek aileye göre dökümü verir. `trials` her dünyadaki gizli parametreleri ve üç sabitlenmiş hipotezi içerir. v0.2'den gelen `adaptive_wins`, `random_wins` ve `ties` alanları v0.2 ile rastgele seçimin test RMSE karşılaştırmasına aittir.
- `experiments.jsonl` dosyasında her satır bir olaydır. v0.3'ün seçtiği her ek deneyin `selection` alanında, ölçümden önceki üç tahmin ve aralarındaki en büyük fark bulunur. `frozen_model` aile kararını, `world_reveal` o koşunun gerçek yasasını gösterir.

13 otomatik test geçti. İlk seride v0.2 ve rastgele yöntemin ölçüm ve sonuçları v0.2 arşiviyle eşleşti. İki serideki 600 v0.3 seçimi, her adımda yalnızca önceki ölçümler kullanılarak aday uzaklıklar üzerinde yeniden doğrulandı.

## Kodun haritası

| Dosya | Görevi |
| --- | --- |
| `genesis/interface.py` | Deney ayarları, ölçüm arayüzü ve radyal kuvvet tahmini |
| `genesis/world.py` | İki boyutlu simülatör ve gürültülü ölçüm |
| `genesis/researcher.py` | Hipotez ve parametre kestirimi, deney seçimi |
| `genesis/study.py` | Eğitim ve test ayrımı, karşılaştırma ve deney kaydı |
| `genesis/__main__.py` | Komut satırı |
| `tests/test_genesis.py` | Fizik, kestirim, veri ayrımı ve komut satırı testleri |
