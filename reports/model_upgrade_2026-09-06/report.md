**Yeni modeller eğitildi; eski modeller ve bütün karşılaştırmalar korundu.**

Daha sağlam bir veri/eğitim hattı ve iki yeni araştırma modeli hazır. Yeni modeller 2024–2025 karşılaştırmasında F1 ve Brier hatasını iyileştirdi. 2026 döneminde üstünlük bütün ölçümlerde sürmedi; otomatik uyarı için güvenilirlik gösterilmiş değil. Eski model dosyalarının üzerine yazılmadı.

Seçilen yeni bölgesel yöntem: `logistic`; mekânsal yöntem: `hgb_medium`. Seçimler 2015–2017 doğrulamasından yapıldı. AFAD'dan 2004–2025 için 118.662, 2026 Ocak–Ağustos için 9.498 kayıt indirildi. İlk iki Kandilli/local deneyi ve son AFAD deneyi ayrı klasörlerde saklanıyor.

**Karşılaştırma**

| Dönem | Hedef | Yöntem | Precision | Recall | F1 | Brier ↓ | Yanlış alarm |
|---|---|---|---:|---:|---:|---:|---:|
| 2024–2025 | regional | Eski | %69.80 | %43.33 | 0.535 | 0.26461 | 45 |
| 2024–2025 | regional | Eski, yeniden eşiklenmiş | %50.30 | %68.75 | 0.581 | 0.26461 | 163 |
| 2024–2025 | regional | Yeni | %56.93 | %65.00 | 0.607 | 0.17619 | 118 |
| 2024–2025 | regional | Basit geçmiş | %44.87 | %58.33 | 0.507 | 0.22590 | 172 |
| 2024–2025 | spatial | Eski | %43.97 | %40.54 | 0.422 | 0.01322 | 437 |
| 2024–2025 | spatial | Eski, yeniden eşiklenmiş | %36.10 | %46.81 | 0.408 | 0.01322 | 701 |
| 2024–2025 | spatial | Yeni | %41.46 | %46.22 | 0.437 | 0.00227 | 552 |
| 2024–2025 | spatial | Basit geçmiş | %19.27 | %50.00 | 0.278 | 0.00243 | 1772 |
| 2026 Nisan–Ağustos | regional | Eski | %0.00 | %0.00 | 0.000 | 0.30423 | 0 |
| 2026 Nisan–Ağustos | regional | Eski, yeniden eşiklenmiş | %7.56 | %56.25 | 0.133 | 0.30423 | 110 |
| 2026 Nisan–Ağustos | regional | Yeni | %11.90 | %93.75 | 0.211 | 0.13038 | 111 |
| 2026 Nisan–Ağustos | regional | Basit geçmiş | %23.68 | %56.25 | 0.333 | 0.10877 | 29 |
| 2026 Nisan–Ağustos | spatial | Eski | %11.72 | %24.29 | 0.158 | 0.01317 | 128 |
| 2026 Nisan–Ağustos | spatial | Eski, yeniden eşiklenmiş | %5.06 | %31.43 | 0.087 | 0.01317 | 413 |
| 2026 Nisan–Ağustos | spatial | Yeni | %13.16 | %21.43 | 0.163 | 0.00114 | 99 |
| 2026 Nisan–Ağustos | spatial | Basit geçmiş | %4.21 | %30.00 | 0.074 | 0.00124 | 478 |

2026'da bölgesel yeni model 147 referans gününün 126'sinde alarm verdi: 15 doğru, 111 yanlış alarm; 1 pozitif pencere kaçırıldı. Basit geçmiş modeli bu dönemde daha yüksek bölgesel F1 verdi (0.333). Bu bulgu rapordan çıkarılmadı ve bu sonuca bakılarak yeni eşik seçilmedi.

Mekânsal yeni model aynı 2026 döneminde 15 doğru ve 99 yanlış alarm üretti; eski modelde bunlar 17 ve 128. Yeni F1 0.163, eski F1 0.158; bu küçük farkın %95 blok aralığı [-0.05151159614955889, 0.0867144964180362], dolayısıyla belirgin üstünlük gösterilmiş değil.

Brier hatası her iki hedefte düştü; bu tek başına faydalı alarm üretmek anlamına gelmez. Skorlar doğrulanmış deprem olasılığı olarak sunulmaz. Pencereler örtüşür; sayılar benzersiz deprem sayıları değildir. İlk 2026 testi kaynak farkını görünür kıldı; eğitim kaynağının AFAD olarak değiştirilmesi bundan sonra yapıldı. Son 2026 sonuçları yeniden kullanılan araştırma değerlendirmesidir; tamamen dokunulmamış test iddiası taşımıyor. Yeni sürüm otomatik olarak üretime geçirilmedi.

**Yapılan değişiklikler**

- Tek günlük takvim, geçmişi koruyan özellik hesabı ve doğru `[t, t+7 gün)` hedefleri.
- Eğitim/tahminde ortak 15×27 grid; katalog sınırını aşan hücreler çıkarıldı.
- Kronolojik eğitim, ayrı model seçimi, kalibrasyon ve eşik dönemleri; sınırlarda hedef sızıntısına karşı boşluk.
- Sınıf dengesizliği için ağırlıklı negatif örnekleme; üç adayın aynı kurallarla karşılaştırılması.
- Doğrulama döneminde alarm bütçesi; eski eşikler ve yeniden seçilen eski eşiklerle karşılaştırma.
- AFAD indirmesinde zaman aşımı, sınırlı tekrar, yanıt sınırında aralık bölme, ham yanıt/kapsam kaydı ve devam edebilme.
- Model, özellik sırası, kalibrasyon, eşik, veri hashleri, kaynak kod ve ortam sürümlerinin birlikte saklanması.
- Açık gözlem kapsamı olmadan güncel tahmin üretmeyen yeni CLI ve regresyon testleri.

**Kullanım**

```sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python main.py train-v2 --catalog data/raw/afad_historical_2004_2025/catalog.csv
.venv/bin/python main.py predict-v2 --run /Users/enes/Desktop/sensv2/models/experiments/20260905T223614Z --date 2026-01-01 --complete-through 2026-01-01
```

[2024–2025 ayrıntıları](/Users/enes/Desktop/sensv2/models/experiments/20260905T223614Z/comparison.md) · [2026 ayrıntıları](/Users/enes/Desktop/sensv2/models/experiments/20260905T223614Z/forward_2026/comparison.md) · [Model manifesti](/Users/enes/Desktop/sensv2/models/experiments/20260905T223614Z/manifest.json) · [Ham karşılaştırma](/Users/enes/Desktop/sensv2/models/experiments/20260905T223614Z/forward_2026/results.json) · [Üretime geçirme kararı](/Users/enes/Desktop/sensv2/reports/model_upgrade_2026-09-06/promotion_decision.json)

![Karşılaştırma grafiği](/Users/enes/Desktop/sensv2/reports/model_upgrade_2026-09-06/comparison.png)

Kaynaklar: [AFAD deprem kataloğu](https://deprem.afad.gov.tr/), [zaman serisi doğrulaması](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html), [olasılık kalibrasyonu](https://scikit-learn.org/stable/modules/calibration.html). Kaynaktaki küçük negatif derinlikler silinmedi; [USGS açıklaması](https://www.usgs.gov/observatories/hvo/news/volcano-watch-why-do-some-earthquakes-have-negative-depths) bunun referans seviyesine bağlı olabileceğini açıklıyor.

**Son kontroller:** 18 regresyon testi geçti. Gerçek kaydedilmiş modellerin tahminleri, 2026 karşılaştırma dosyalarıyla iki hedefte de eşleşti. Yedi eski model/scaler dosyası ve kopyalarının SHA-256 değerleri aynı kaldı. `requirements.lock.txt` ve `validated_source.zip` tekrar çalıştırma için kaydedildi.
