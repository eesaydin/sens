**SensV2 proje değerlendirmesi — 6 Eylül 2026**

Araştırma ve öğrenme projesi olarak iyi bir başlangıç. Veri hattı, model denemeleri ve çalıştırılabilir araçlar somut bir temel oluşturuyor. Ancak mevcut haliyle güvenilir bir deprem tahmin sistemi olarak değerlendirmem: veri hazırlama, coğrafi eşleme ve doğrulama hataları başarı iddialarını zayıflatıyor. Öncelik daha karmaşık bir model kurmak değil, ölçümün doğruluğunu sağlamak olmalı.

İncelenen commit: `6316876`. Uygulama kodu, veri ve model ağırlıkları değiştirilmedi. Yalnızca bu klasöre denetim betiği ve raporlar eklendi. Denetim çevrimdışı yapıldı; API hata senaryoları kontrollü yanıtlarla, model hesapları gerçek kayıtlı ağırlıklarla çalıştırıldı. Modeller yeniden eğitilmedi.

**Yapılan kontroller**

26 Python dosyası sözdizimi kontrolünden geçti. CLI yardım komutu çalıştı; `pip check` bağımlılık çakışması bulmadı. Ana katalogda 77.274 kayıt bulunuyor; incelenen sütunlarda boş değer ve tarih–enlem–boylam–büyüklük anahtarında tekrar yok. Bu, kataloğun dış kaynaklara göre eksiksiz olduğunu kanıtlamaz. Kayıtlı dört NumPy dizisinin tamamında NaN/sonsuz değer taraması yapıldı ve hedeflerin ikili olduğu doğrulandı.

Hedefli 19 denetimin **9'u geçti, 10'u beklenen doğruluk koşulunu sağlayamadı**. Bunlar özellikle şüpheli noktaları sınamak için seçildi; 9/19 oranı genel bir kalite puanı değildir. LSTM için 1.118 örnek, V5 için son %20 bölümdeki 1.600 pencerenin tamamı, yani 793.600 hücre–pencere tahmini ölçüldü. Harita üretimi standart veri şemasıyla çalıştı.

**Model ölçümleri**

Aşağıdaki değerler mevcut veri bölmelerindeki performansı yeniden ölçer; bağımsız gelecek başarısı değildir. LSTM'de mevcut kodun rastgele bölmesi yeniden oluşturuldu; eski ağırlık dosyasının tam eğitim geçmişini doğrulayacak deney manifesti bulunmuyor. V5'in sonuçları eski eğitim günlüğündeki değerlere uyuyor, ancak bu bölüm model ve eşik seçimi için de kullanılmış.

| Model / karşılaştırma | Eşik | Pozitifleri yakalama (recall) | Alarmların doğruluğu (precision) | F1 |
|---|---:|---:|---:|---:|
| Kayıtlı LSTM | 0,60 | %12.80 | %71.11 | 0.2169 |
| Kayıtlı ConvLSTM V5 | 0,40 | %27.65 | %47.68 | 0.3500 |
| Aynı hücrede son 7 günde M≥3,5 varsa alarm | — | %28.48 | %28.75 | 0.2861 |

LSTM'de 32 doğru alarm, 13 yanlış alarm ve 218 kaçırılan pozitif pencere var. V5'te 370 doğru alarm, 406 yanlış alarm ve 968 kaçırılan pozitif hücre–pencere var. Ardışık yedi günlük pencereler aynı depremi tekrar içerebildiğinden bunlar benzersiz deprem sayıları değildir. Modellerin hedef büyüklükleri ve tahmin birimleri de farklı; tablo doğrudan model sıralaması değildir.

V5 basit yakın geçmiş kuralına göre daha yüksek precision ve F1 üretiyor; bu, veride yararlı bir örüntü öğrenmiş olabileceğine işaret ediyor. Ancak varsayılan eşikte pozitif hücre–pencerelerin yaklaşık %72'sini kaçırıyor. LSTM'de kaçırma oranı %87,2. Eşik değişince bu oranlar değişir; düşük eşik karşılığında yanlış alarm sayısı da değerlendirilmelidir.

V5 doğruluğu %99.827; sürekli “deprem yok” diyen karşılaştırmanın doğruluğu %99.831. Dolayısıyla tek başına yüksek accuracy başarı kanıtı değildir. V5 average precision değeri 0.2628; pozitif hücre–pencere oranı %0.1686. Sıralama başarısı ile doğru olasılık üretmek ayrı ölçümlerdir: V5 Brier hatası 0.00914, eğitimdeki pozitif oranını sabit olasılık veren karşılaştırmanın hatası 0.00168 (küçük değer daha iyi). Bu sonuçlarla ekrandaki yüzdeleri doğrulanmış deprem olasılıkları olarak sunmak uygun değil.

**Öncelikli bulgular**

1. **P1 — Eğitim ve tahmin farklı coğrafyaları aynı matris gibi işliyor.** Eğitim yapılandırması 39–42° enlem, 26–32° boylam ve 0,2° hücre; canlı tahmin 40–41,5°, 26–29° ve 0,1° hücre kullanıyor. Her iki yol da gerçekte 16×31 ürettiği için şekil kontrolü bu farkı yakalamıyor. Kayıtlı gridin ilk 30 günlük sayım kanalını geniş eğitim bölgesiyle yeniden oluşturdum: tam eşleşti. Canlı tahmin ve iki tarihsel senaryo daha dar koordinat eşlemesini kullanıyor. Model dosyasına grid sınırlarını, hücre boyutunu ve ön işleme sürümünü bağlayan metadata eklenmeli; tahmin aynı dönüşümü kullanmalı. Kaynak: [src/config.py](../../src/config.py#L39), [src/inference/predict_grid.py](../../src/legacy/inference/predict_grid.py#L69).

2. **P1 — LSTM günlük özellikleri gerçek verinin başlangıcını kaybediyor.** DataFrame'in tarih indeksi önce M<2 kayıtlarından kuruluyor. Gerçek katalog 01.01.2004'te başlarken özellik serisi 11.08.2010'da başlıyor; 6.801 kayıt dışarıda kalıyor. Üç günlük sentetik örnekte ilk ve son günün M4,5/M4,2 olayları tamamen kayboldu, ortadaki M1 olayı kaldı. Tüm gözlem aralığından ortak günlük indeks kurulup bütün özellikler bu indekse yerleştirilmeli. Kaynak: [src/data/preprocess_lstm.py](../../src/legacy/data/preprocess_lstm.py#L35).

3. **P1 — Rastgele LSTM bölmesi bağımsız zaman testi oluşturmuyor.** 1.118 test penceresinin tamamının 29 gün yakınında eğitim penceresi var; %95,53'ünün hemen komşusu eğitimde. Kayıtlı komşu X pencereleri gerçekten 29 günü birebir paylaşıyor. Ayrıca scaler tüm veri üzerinde öğreniliyor ve “test” bölümü early stopping/model seçimi için kullanılıyor. V5 normalizasyonu da ayırmadan önce yapılıyor; kronolojik bölmede hedef aralıklarının sınırı aşmasını engelleyen boşluk yok. Eğitim, doğrulama ve son test tarihleri ayrılmalı; dönüşümler yalnızca eğitimde öğrenilmeli; eğitim hedeflerinin doğrulama başlangıcına taşması önlenmeli. Geçmiş bağlamın paylaşılması tek başına her koşulda sızıntı demek değildir; burada rastgele tarihler ve örtüşen gelecek hedefleri asıl sorundur. Kaynak: [src/models/lstm.py](../../src/legacy/models/lstm.py#L52), [src/data/preprocess_lstm.py](../../src/legacy/data/preprocess_lstm.py#L73), [src/models/variants/convlstm_v5.py](../../src/legacy/models/variants/convlstm_v5.py#L102). Yöntem dayanağı: [scikit-learn veri sızıntısı rehberi](https://scikit-learn.org/stable/common_pitfalls.html), [zaman serisi doğrulaması](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html).

4. **P1 — İleri doğrulama LSTM'ye tahmin gününü gösteriyor.** Veri alma fonksiyonu son günü de kapsıyor; LSTM son 30 günü alırken referans gününü açıkça dışlamıyor. Kontrollü 31 Ocak senaryosunda o günkü M4,5 deprem LSTM girdisine girdi; sonuç hedefinde de bulunuyor. Aynı denemede grid girdisi referans gününü dışladı: iki modelin zaman sınırları da tutarsız. `[t−30 gün, t)` girdi ve `[t, t+7 gün)` hedef sözleşmesi uygulanmalı. Kaynak: [src/analysis/backtest.py](../../src/legacy/analysis/backtest.py#L150), [src/analysis/backtest.py](../../src/legacy/analysis/backtest.py#L170), [src/api/kandilli.py](../../src/legacy/api/kandilli.py#L133).

5. **P1 — Grid etiketleri ilk tahmin gününü atlıyor.** Girdi `i−30:i`, hedef `i+1:i+8`; bu, girdinin son gününden sonra 1–7 yerine 2–8. günleri kapsıyor. 30 Ocak'ta biten girdiye karşı 31 Ocak M4,5 olayı pozitif etiket üretmedi. Ana katalogdan tüm grid hedeflerini yeniden hesaplayınca mevcut kaymış etiketlerle tam eşleşme elde edildi; bir günlük düzeltme 1.197 hücre–pencere etiketini değiştiriyor. Düzeltme sonrası diziler ve modeller yeniden üretilmeli. Kaynak: [src/data/preprocess_grid.py](../../src/legacy/data/preprocess_grid.py#L88).

6. **P2 — Grid sınırları ve kanallar tutarsız.** Ondalıklı `np.arange(max+step)` fazladan satır/sütun üretiyor; beklenen 15×30 yerine 16×31, geniş gridde 42,2°/32,2° üst kenarlar oluşuyor. Ayrıca `int()` negatif kesirleri sıfıra kestiği için odak alanının güneyindeki 39,95° olayı sayım kanalına girmediği halde büyüklük kanalına girdi. Tek, ortak binleme yordamı ve açık sınır maskesi kullanılmalı. Kaynak: [src/data/preprocess_grid.py](../../src/legacy/data/preprocess_grid.py#L48), [src/inference/predict_grid.py](../../src/legacy/inference/predict_grid.py#L95).

7. **P2 — API hatası sakin günle aynı sonuç oluyor.** HTTP 403 ve gerçekten boş bir gün aynı `([], 0)` sonucunu döndürdü. Kısmi kesintilerde diğer günlerin kayıtlarıyla tahmin sürüp eksik günler sıfır gibi temsil edilebilir. Veri kapsamı, hata durumu ve güncellik ayrıca taşınmalı; eksik gözlemin “normal” sonucu üretmesi engellenmeli. 429 tekrarlarında da deneme sınırı yok. Canlı servislerin erişilebilirliği bu çevrimdışı denetimde ölçülmedi. Kaynak: [src/api/kandilli.py](../../src/legacy/api/kandilli.py#L87).

8. **P2 — Yedek model üretimdeki yükleyiciyle açılamıyor.** LSTM ve V5 yüklenip gerçek çıkarım yaptı. `convlstm_model.keras`, canlı tahminde kullanılan custom object eşlemesiyle “Could not locate function 'loss'” hatası veriyor. V5 olmadığında seçilen yedek yol çalışmıyor. Yalnızca çıkarım için uygun yükleme ve ayrı yedek yol testi gerekli. Ana CLI eğitim yolu normalizasyon uygulamazken tahmin uygulaması sabit normalizasyon yapıyor; yeni eğitim ile kullanılan V5 seçimi de ortak bir model/ön işleme paketi olarak düzenlenmeli. Kaynak: [src/inference/predict_grid.py](../../src/legacy/inference/predict_grid.py#L48), [src/models/convlstm.py](../../src/legacy/models/convlstm.py#L86).

Ek doğrulama sorunu: `run_forward_validation` griddeki en yüksek skoru tüm geniş bölgedeki herhangi bir M≥3,5 olayıyla karşılaştırıyor; hücre konumunun doğruluğunu sınamıyor. Tahmin alanı dışındaki bir deprem doğru alarm sayılabilir. Gün aralıkları son gün dahil edildiğinden belirtilen yedi günlük hedeften de uzun olabilir. Kaynak: [src/analysis/backtest.py](../../src/legacy/analysis/backtest.py#L214).

**Güçlü taraflar ve önerilen sıra**

Modüllerin veri, model, tahmin ve analiz olarak ayrılması; merkezi yapılandırma; çalışan CLI; yeniden kullanılabilir veri kataloğu; birden çok model denemesi ve kayıtlı eğitim günlükleri iyi bir temel. V5'in basit geçmiş kuralından daha iyi F1 üretmesi araştırmayı sürdürmek için olumlu bir bulgu. Bunun kapsamı mevcut, kusurlu doğrulama bölümüyle sınırlı.

Önce tek zaman/coğrafya/özellik sözleşmesi kurulmalı ve yukarıdaki hata örnekleri regresyon testlerine dönüştürülmeli. Sonra veriler yeniden hazırlanmalı; kronolojik eğitim–doğrulama–test ve eğitimde öğrenilen normalizasyonla modeller yeniden eğitilmeli. Son aşamada ayrı test döneminde basit geçmiş/frekans modellerine karşı precision, recall, PR eğrisi, olasılık kalibrasyonu ve yanlış alarm yükü ölçülmeli. Güven aralıkları günlük pencereleri bağımsız varsaymadan, zaman bloklarıyla hesaplanmalı. Bağımlılıklar ve deney metadata'sı sürümlenmeli. Bu adımlar tamamlanmadan yeni katman veya daha uzun eğitim, güvenilirlik sorunlarını çözmez.

**Tekrarlama ve kanıtlar**

Proje kökünde çalıştırın:

```sh
.venv/bin/python reports/audit_2026-09-06/run_audit.py
```

[Denetim betiği](run_audit.py), [ham ölçümler](results.json), [çalıştırma günlüğü](execution.log), [ek etiket/CLI/bağımlılık kontrolleri](supplemental.json).

| Hedefli denetim | Sonuç |
|---|---|
| python_syntax | PASS |
| catalog_integrity | PASS |
| daily_features_preserve_catalog_start | FAIL |
| daily_features_preserve_edge_events | FAIL |
| daily_features_without_micro_events | PASS |
| saved_arrays_finite_and_binary_targets | PASS |
| lstm_split_has_no_overlapping_windows | FAIL |
| training_and_inference_geography_agree | FAIL |
| saved_grid_matches_broad_training_geography | PASS |
| grid_edges_stay_inside_configured_bounds | FAIL |
| grid_label_includes_first_forecast_day | FAIL |
| lstm_label_includes_first_forecast_day | PASS |
| out_of_focus_event_excluded_from_all_channels | FAIL |
| forward_validation_excludes_reference_day_from_lstm_input | FAIL |
| api_outage_distinguishable_from_zero_events | FAIL |
| map_with_canonical_schema | PASS |
| saved_lstm_load_and_inference | PASS |
| fallback_model_loads_with_production_loader | FAIL |
| saved_v5_load_and_inference | PASS |
