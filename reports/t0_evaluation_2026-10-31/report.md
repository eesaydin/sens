# T0 ileriye dönük tahmin değerlendirmesi — 31 Ekim 2026

**Sonuç:** 6 Eylül 2026'da kaydedilen tahminden sonraki 7 ve 30 günde hedef bölgede M≥4 deprem olmadı. Kalibre edilmiş tahmin bu tek sonuçta tarihsel taban oranından daha kötü, kalibre edilmemiş (ham) tahmin daha iyi skor aldı. Tek bir gözlem olduğundan bu fark istatistiksel bir üstünlük ya da zayıflık kanıtı değildir.

## Tahmin

Kaynak: `models/fault_v3/research_20260906_final/forecasts/20260906T185339202028Z.json`

- Model: `fault-etas`, fold 2026, `mode: prospective`
- Gözlem kapsamı sonu: 2026-09-06 18:51 UTC
- Bölge: 26.5–29.6°D, 40.3–41.1°K; hedef: AFAD tarafından raporlanan M≥4

| Ufuk | p (ham) | p (kalibre) |
|---|---:|---:|
| 7 gün | 0.0249 | 0.0671 |
| 30 gün | 0.0955 | 0.2842 |

## Gözlem

AFAD'ın herkese açık `apiv2/event/filter` uç noktası 31 Ekim 2026'da geçmiş tarihler için boş liste döndürdü (yalnızca son ~10 gün geliyor). Bu yüzden aynı kutu ve pencere için EMSC ve USGS FDSN kataloglarına bakıldı:

- **EMSC**, 2026-09-06 18:51 → 2026-10-06 18:51, M≥2.5: 3 olay, en büyüğü M3.0 (`emsc_window_M2.5.txt`). M≥3.5 sorgusu boş (HTTP 204).
- **USGS**, aynı pencere, M≥3.5: olay yok (`usgs_window_M3.5.csv`).
- Kontrol: aynı EMSC sorgusu 23–25 Nisan 2025 için Marmara dizisini (M5.0 ve dört M≥4) doğru döndürüyor.

Her iki ufuk için gerçekleşen sonuç: **0** (M≥4 yok).

Sınır: hedef tanımı AFAD büyüklüğü; EMSC/USGS büyüklükleri farklı tipte olabilir. Penceredeki en büyük olay M3.0 olduğundan büyüklük tipi farkının sonucu değiştirmesi beklenmez.

## Skor (Brier, sonuç = 0, küçük daha iyi)

Taban oran: AFAD 2004–2025 kataloğunda aynı kutuda M≥4 olan (62 olay) günlük referanslarla hesaplanan, ufuk içinde en az bir olay olma sıklığı (2015 sonrası).

| Ufuk | Ham tahmin | Kalibre tahmin | Taban oran |
|---|---:|---:|---:|
| 7 gün | 0.00062 | 0.00450 | 0.00203 (p=0.0451) |
| 30 gün | 0.00911 | 0.08077 | 0.02756 (p=0.1660) |

## Yorum

- Sakin bir dönemde düşük olasılık veren tahmin doğal olarak daha iyi skor alır; tek bir sakin pencere modeli doğrulamaz.
- Kalibrasyon bu dönemde olasılığı taban oranın üstüne çıkardı (7 günde 0.025 → 0.067). Bunun sistematik olup olmadığı yalnızca birçok ileriye dönük tahminle anlaşılabilir.
- Anlamlı bir değerlendirme için tahminin düzenli aralıklarla (ör. haftalık) dondurularak kaydedilmesi ve her biri dolduktan sonra aynı yöntemle skorlanması gerekir.

## Tekrar üretme

```sh
curl -sS 'https://www.seismicportal.eu/fdsnws/event/1/query?starttime=2026-09-06T18:51:00&endtime=2026-10-06T18:51:00&minlatitude=40.3&maxlatitude=41.1&minlongitude=26.5&maxlongitude=29.6&minmagnitude=2.5&format=text&limit=500'
curl -sS 'https://earthquake.usgs.gov/fdsnws/event/1/query?starttime=2026-09-06T18:51:00&endtime=2026-10-06T18:51:00&minlatitude=40.3&maxlatitude=41.1&minlongitude=26.5&maxlongitude=29.6&minmagnitude=3.5&format=csv'
```
