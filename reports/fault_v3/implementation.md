# Uygulama ve deney sonucu — 6 Eylül 2026

İlk araştırma sürümü çalışır durumda. Geliştirmeye v3 altyapısından devam edilebilir; yeni adayın eski modeli değiştirmesini destekleyen üstünlük kanıtı yok. Karar: **Üstünlük gösterilemedi / research_only**.

## Aynı hedefte sonuç

2018–2026 yeniden değerlendirmesi, 417 haftalık referans. Ana hedef Marmara zarfında AFAD'ın raporladığı M≥4 / 7 gün. Daha düşük Brier daha iyi.

| Model | 7 gün Brier | 30 gün Brier |
|---|---:|---:|
| rate | 0.042423 | 0.157828 |
| v2-hgb | 0.041941 | 0.141920 |
| etas | 0.041353 | 0.147243 |
| fault-etas | 0.041397 | 0.145632 |
| fault-state | 0.042093 | 0.147533 |
| fault-state-no-gnss | 0.041864 | 0.147298 |

7 günlük ana karşılaştırmada faylı aday–ETAS farkının %95 aralığı −0,000222 ile +0,000271; faylı aday–v2-matched farkının aralığı −0,001399 ile +0,000174. İkisi de sıfırı içeriyor. 30 günlük skorda v2-matched, faylı adaydan daha iyi. GNSS/durum eklemek de burada üstünlük sağlamadı.

## Teslim edilenler

- UTC, kaynak kimliği, revizyon ve erişim zamanlarını koruyan kaynak hattı; tamlık kontrolü, büyüklük türleri ve geçerli aralıklardaki Mw eşdeğeri deneyi.
- 28 hesaplama parçası, 350 IPGP izi, olasılıklı olay ilişkilendirmesi ve ayrı arka plan. 7.451 GFZ eşleşmesi kataloğa eklenmeden denetlendi.
- Güncellik ve kapsam eşikleriyle GNSS, b-değeri belirsizliği, ETAS sapması ve literatür bağlamı. Mevcut GNSS gözlemleri kısa dönem yeterlilik eşiğini karşılamıyor.
- Beş ana model ailesi, GNSS kapalı kontrol, yıllık eğitim/kalibrasyon ayrımı ve sınır etiketlerinin çıkarılması. 2015–2017 geliştirme; 2018–2026 araştırma yeniden değerlendirmesi.
- Ortak tam dallanma benzetimleri; beklenen olay sayısı ile en az bir olay olasılığı ayrı. Tarihsel referanslarda 1.024, yeni tahminde 4.096 benzetim.
- 30/90/180 günlük eşleştirilmiş blok aralıkları; dizi öncesi/sonrası ve sakin dönem incelemesi; geometri, GNSS, konum, sınır ve büyüklük duyarlılıkları.
- `prepare-v3`, `train-v3`, `evaluate-v3`, `predict-v3`, `report-v3`; sürümlü JSON/CSV ve çevrimdışı HTML paneli.
- 78 eski model/rapor dosyası değişmeden arşivlendi. Son modeller ve kaynak kod hash ile doğrulandı. 36 test geçti; sayısal normalizasyon ve sentetik geri kazanım kontrolü tamamlandı.
- Son sürümün ilk gerçek ileriye dönük tahmini `research_20260906_final/T0.json` ile kaydedildi. Sonraki sonuçları henüz gözlenmedi; otomatik alarm kurulmadı.

## İlk sürümün sınırları

Faylı uzantı, standart ETAS uyarlamasından sonra eğitimdeki olay ilişkilendirme ağırlıklarıyla öğreniliyor; ortak tam parametre uyarlaması veya mekanik gerilim modeli değil. 5/20 km ve 2/10 km senaryoları beş sabit tarihte yeniden uyarlanan duyarlılık deneyi; tüm yılların alternatif sıralaması değil. Sayı/mekân/büyüklük kontrolleri CSEP yaklaşımında tanısal kontroller; resmî pyCSEP doğrulaması değil. Olay başına bilgi kazancı, ikili log-skor farkının olay sayısına bölünmesi; sürekli mekân-zaman olay olabilirliği uygulanmadı. Bunlar raporda açıkça ayrıldı.

## Dosyalar

- `current/index.html`: seçilebilir fay haritası, GNSS grafikleri ve karşılaştırma.
- `current/report.md`: sayısal rapor; `current/report_data.json`: panel verileri.
- `verification.json`: doğrulama kaydı ve sınırlar.
- `source_delivery.zip`: son kaynak kod, testler, bağımlılık sürümleri ve lisanslı ETAS çekirdeği.
- `models/fault_v3/research_20260906_final`: donmuş modeller, tüm tahminler, metrikler, duyarlılıklar ve T0.
