# Marmara fay davranışı — v3 araştırma raporu

Üstünlük gösterilemedi

Veri kesimi: 2026-09-06 18:53:38.920735+00:00. Kayıt türü: prospective; canlı deprem uyarısı değildir.
Korunan eski modeller: `models/fault_v3/legacy_archive`. Yeni ana aday: fault-etas.

| Ufuk | Model | Brier ↓ | Log loss ↓ | Pozitif pencere |
|---|---|---:|---:|---:|
| 7 gün | etas | 0.041353 | 0.180356 | 18 |
| 7 gün | fault-etas | 0.041397 | 0.181093 | 18 |
| 7 gün | fault-state | 0.042093 | 0.188590 | 18 |
| 7 gün | fault-state-no-gnss | 0.041864 | 0.183065 | 18 |
| 7 gün | rate | 0.042423 | 0.189148 | 18 |
| 7 gün | v2-hgb | 0.041941 | 0.185084 | 18 |
| 7 gün | v2-logistic | 0.042522 | 0.190184 | 18 |
| 30 gün | etas | 0.147243 | 0.484419 | 70 |
| 30 gün | fault-etas | 0.145632 | 0.478310 | 70 |
| 30 gün | fault-state | 0.147533 | 0.488506 | 70 |
| 30 gün | fault-state-no-gnss | 0.147298 | 0.479846 | 70 |
| 30 gün | rate | 0.157828 | 0.530208 | 70 |
| 30 gün | v2-hgb | 0.141920 | 0.468970 | 70 |
| 30 gün | v2-logistic | 0.148738 | 0.484490 | 70 |

## Sınırlar

- Faylı ETAS, fiziksel gerilim veya kırılmaya kalan süre modeli değildir.
- GNSS geçmiş serileri yeniden işlenmiş ürünlerdir; varsayılan 14 günlük gecikme gerçek tarihsel erişimi kanıtlamaz.
- Büyüklük türleri karışıktır. Ana hedef AFAD tarafından raporlanan M≥4 değeridir.
- ETAS uzantısında geometri, sabitlenmiş tetiklenme parametrelerinin ardından eğitim sorumluluklarıyla öğrenilir; ortak tam yeniden uyarlama değildir.
- Olasılık kalibrasyonu bölgesel ikili olaya uygulanır; olay sayısı ve parça olasılıkları ortak benzetimin ham çıktılarıdır.
- EM yakınsaması, katalog tamlığı ve benzetim belirsizliği ilgili fit/robustness dosyalarında raporlanır.

## Tekrar üretme

`.venv/bin/python main.py report-v3 --run models/fault_v3/research_20260906_final`

[ETAS kaynak kodu](https://github.com/lmizrahi/etas) · [EFSM20](https://seismofaults.eu/efsm20data) · [IPGP](https://www.ipgp.fr/~delorme/marmara.php) · [GFZ](https://doi.org/10.5880/GFZ.4.2.2023.002) · [GNSS](https://geodesy.unr.edu/PlugNPlayPortal.php)