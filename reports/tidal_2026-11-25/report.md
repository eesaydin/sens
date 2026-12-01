# Gelgit tetiklemesi testi, 1. aşama — sonuç raporu (25 Kasım 2026)

**Sonuç:** Marmara'da (AFAD 2004–2025) katı yer gelgitinin depremleri tetiklediğine dair **sağlam bir kanıt yok**. Ön kayıtlı birincil test eşiği geçti (p = 0.004), ancak iki sorun bu sonucu geçersiz kılıyor:
- Testin varsaydığı boş dağılım yanlış ayarlıydı.
- Katalog maden patlamalarıyla kirliydi.

Bu iki sorun düzeltildiğinde gelgit fazındaki fazlalık **a ≈ %5 ± 2.5** çıkıyor ve hiçbir düzeltilmiş testte p < 0.05 değil (p = 0.06–0.70). Fazlalığın yönü fiziğe uygun: gelgit gerilmesinin tepesine yakın. Buna rağmen bu veriyle "gerçek ama küçük bir etki" ile "hiç etki yok" birbirinden ayrılamıyor. Etki varsa oran modülasyonu kabaca %10'un altında.

**Güncelleme (patlama temizliği):** Katalogdan olası maden ve taş ocağı patlamaları olasılık temelli bir yöntemle çıkarıldı (aşağıda "Patlama temizliği" bölümü). Güneş saati yanlılığı neredeyse tamamen kayboldu, gelgit sonucu ise değişmedi: a ≈ 0.06, faz ≈ −10°, p ≈ 0.07.

Ön kayıt: [`PREREGISTRATION.md`](PREREGISTRATION.md). Tüm sayılar: [`results.json`](results.json). Olay bazında fazlar: `event_phases.csv.gz`. Kod: `src/tidal/`, testler: `tests/test_tidal.py`. Yeniden üretme: `.venv/bin/python -m src.tidal.run --etas` (yaklaşık 1 dakika).

## Ne yapıldı

- **Katalog:** AFAD, 26.0–30.2°D × 39.8–41.6°K, dönem bazlı tamlık eşiği (Mc 1.5–3.1). Eşiği geçen 6.234 deprem var.
- **Fay ataması:** 20 km içindeki en yakın EFSM20 fayına atanan 5.628 deprem. Bunlardan Zaliapin–Ben-Zion yöntemiyle artçı olmadığı belirlenen **3.626 deprem** birincil kümeyi oluşturuyor.
- **Gerilme:** Ay + Güneş katı yer gelgiti. Her depremin kendi fay düzlemindeki Coulomb gerilmesi (ΔCFS, μ' = 0.4). Fazı Tanaka yöntemiyle hesaplandı: 0° = gerilme tepesi.

**Doğrulama:**
- Hesaplanan gelgit bileşenleri Cartwright–Tayler denge değerleriyle örtüşüyor: M2 1.008, S2 1.002, K1 1.022, O1 1.028 oranında.
- Alansal gerinim özdeşliği 10⁻⁹ hassasiyetle sağlanıyor.
- Izgara ile tam koordinat arasındaki faz farkı medyanda 0°, %95'te 1.9°.
- Ana Marmara fayında ΔCFS en fazla yaklaşık 1.5 kPa, standart sapması 0.56 kPa.

## Ön kayıtlı testler

| Test | n | Sonuç | p | Not |
|---|---:|---|---:|---|
| **H1** Schuster (birincil) | 3626 | a = 0.078 [0.039, 0.128], φ0 = −33° [−71°, 3°] | **0.0039** | rastgele zaman boş dağılımına göre p = 0.116 |
| H2 ΔCFS > 0 oranı | 3626 | %40.6, beklenen %39.4 | 0.057 (Holm 0.11) | |
| H3 yüksek genlikli günler | 3626 | ortalama yüzdelik 0.509 | 0.036 (Holm 0.11) | |
| H4 M ≥ 4 | 50 | a = 0.14, φ0 = −101° | 0.75 | güç çok düşük |

Ön kayıttaki karar kuralı (p < 0.05 ve |φ0| ≤ 90°) harfiyen uygulanırsa H1 "etki var" diyor. Ama aynı tablonun kendi kontrolü olan rastgele zaman boş dağılımı p = 0.116 veriyor. Yani tesadüfen dağılmış zamanlar bile bu kadar büyük bir Schuster değerini sık sık üretiyor. Aşağıdaki iki sorun yüzünden H1'i kanıt olarak kabul etmiyoruz.

### Sağlamlık kontrolleri (ön kayıtlı)

| Kontrol | n | a | φ0 | p (Schuster) |
|---|---:|---:|---:|---:|
| Artçı ayıklama yok | 5628 | 0.031 | −25° | 0.27 |
| Gardner–Knopoff | 2803 | 0.073 | −33° | 0.025 |
| ETAS ağırlıklı (M ≥ 3) | 693 (etkin) | 0.054 | −17° | 0.65 |
| Mc + 0.3 | 1660 | 0.049 | −51° | 0.37 |
| Yalnızca Ay | 3626 | 0.055 | −37° | 0.065 |
| Yalnızca kayma gerilmesi | 3626 | 0.019 | −1° | 0.72 |
| Yalnızca normal gerilme | 3626 | 0.067 | 6° | 0.016 |
| Tek mekanizma (KAF), tüm olaylar | 4039 | 0.082 | −42° | 0.0012 |
| 2004–07 / 08–12 / 13–17 / 18–21 / 22–25 | 679 / 287 / 546 / 1662 / 452 | | | 0.04 / 0.73 / 0.15 / 0.12 / 0.19 |

Örüntü tutarsız. Sinyal büyüklük eşiği yükselince (Mc + 0.3, ETAS M ≥ 3) ve Güneş çıkarılınca zayıflıyor. Bu, küçük olaylarla ve güneş saatiyle ilgili bir yapaylığa işaret ediyor.

## İki sorun

**1. Faz zamanda düzgün dağılmıyor.** Günlük eşitsizlik yüzünden gerilmenin yükselme ve alçalma süreleri eşit değil. Bu yüzden rastgele zamanlar da 0° civarında hafif bir yığılma gösteriyor (boş dağılım yanlılığı a ≈ 0.046). Analitik Schuster testi, yani p = exp(−R²/N), bunu bilmiyor ve p değerini olduğundan küçük gösteriyor.

**2. Katalogda maden patlamaları var.** Ayıklanmış olayların yerel güneş saati dağılımı (24 saatlik Schuster p ≈ 0):
- Gece saat başına 129 olay, gündüz 185, zirve 11:00'de 257.
- Fazlalık Orhaneli/Büyükorhan (Bursa) ve Tunçbilek/Domaniç (Kütahya) linyit sahalarında toplanıyor. 0.1°'lik 11 hücrede olayların %70–100'ü 09–17 arasında; bu hücrelerde 437 olay var.
- Patlamalar hep aynı saatte yapıldığı için güneş kaynaklı gelgit bileşeniyle (S2) sahte bir faz ilişkisi kuruyor.

## Ön kayıttan sapma: sonradan eklenen analizler

Bunlar ilk sonuçlar görüldükten sonra eklendi. Karar verici değiller, ama yukarıdaki iki sorunu doğrudan düzeltiyorlar.

- **Ortalanmış test:** istatistik |S_gözlenen − E[S_boş]|². Boş dağılımın yanlılığını çıkarıyor, p değeri Monte Carlo ile (1000 tekrar).
- **Gün kaydırmalı boş dağılım:** her olay rastgele sayıda tam gün kaydırılıyor. Günün saati korunuyor (patlama ve tespit örüntüsü dahil), Ay fazı karışıyor.
- **Patlama hücreleri:** en az 10 olayı olan ve olaylarının en az %70'i 09–17 arasında olan 0.1°'lik hücreler çıkarıldı.

| Küme | n | Boş dağılım | Fazlalık a | Faz | p | Tespit eşiği (p < 0.05) |
|---|---:|---|---:|---:|---:|---:|
| Birincil | 3626 | düzgün zaman | 0.063 | 2° | 0.033 | 0.057 |
| Birincil | 3626 | gün kaydırmalı | 0.052 | 13° | 0.056 | 0.053 |
| Birincil, yalnızca Ay | 3626 | gün kaydırmalı | 0.045 | 0° | 0.14 | 0.055 |
| **Patlama hücreleri hariç** | 3189 | düzgün zaman | 0.050 | −2° | 0.14 | 0.062 |
| **Patlama hücreleri hariç** | 3189 | gün kaydırmalı | 0.054 | −6° | 0.065 | 0.058 |
| **Patlama hücreleri hariç, yalnızca Ay** | 3189 | gün kaydırmalı | 0.054 | −10° | 0.081 | 0.059 |
| Gece (20–06) | 1315 | düzgün zaman | 0.115 | −1° | 0.016 | 0.095 |
| Gece (20–06) | 1315 | gün kaydırmalı | 0.032 | −26° | 0.70 | 0.087 |
| Gece, patlama hücreleri hariç | 1291 | gün kaydırmalı | 0.037 | −32° | 0.62 | 0.090 |

Gece kümesindeki %11.5'lik "sinyal" gün kaydırmalı boş dağılımda tamamen kayboluyor. Gece seçmek, olayları güneş gelgitine göre sabit bir faza kilitliyor; sinyal bu seçimden geliyor.

## Patlama temizliği (ek analiz)

Kod: `src/cleaning/blasts.py`. Çıktı: `data/processed/blast_flags/` (`blast_flags.csv.gz` olay bazında p_blast, `summary.json` doğrulama). Gelgit analizi: `blasts_removed/results.json`. Yeniden üretme:

```
.venv/bin/python -m src.cleaning.blasts
.venv/bin/python -m src.tidal.run --drop-blasts 0.5 --out reports/tidal_2026-11-25/blasts_removed
```

**Yöntem** (Wiemer & Baer 2000 fikri):
- Her olayın 5 km çevresinde, yerel resmî saate (Europe/Istanbul) ve gün türüne (pazartesi–cumartesi / pazar) göre olaylar sayılıyor.
- Sayım olay olarak değil, farklı (tarih, saat) olarak yapılıyor. Böylece gündüz başlayan bir artçı dizisi tek kez sayılıyor, her gün tekrarlanan bir patlama programı ise her gün sayılıyor.
- Gündüz payı, gece sayısına göre koşullu binom testiyle sınanıyor (α = 0.01, en az 3 fazla gün). Gündüz tespit kaybı, temiz bölgelerden yinelemeli olarak tahmin edilen bir katsayıyla düzeltiliyor.
- Anlamlı bölgelerdeki gündüz olaylarına p_blast = (gözlenen − beklenen) / gözlenen veriliyor.
- M ≥ 3.5 olaylar asla patlama sayılmıyor.

**Ayarların seçimi:** Ayarlar yalnızca gelgit dışı ölçütlerle seçildi: hafta içi öğle zirvesinin ne kadar kaldığı ve denizde işaretlenen olay sayısı (denizde patlama olmaz, bu sayı yanlış pozitif oranının üst sınırı). Gelgit sonuçlarına bakılmadı. Ayrıca sentetik bir test var: taş ocağı programı işaretleniyor (ortalama p > 0.8), gündüz başlayan bir artçı dizisi işaretlenmiyor.

**Doğrulama (kutu içi tüm katalog, 2004–2025, 23.961 olay):**

| Ölçüt | Değer |
|---|---|
| Beklenen patlama sayısı (Σ p_blast) | 3.595 (%15) |
| p_blast ≥ 0.5 olanlar | 4.162; medyan M 1.7, en büyük M 3.4; %8.5'i pazar günü |
| Denizde işaretlenen (yanlış pozitif üst sınırı) | 94 olay (%2.3); bir kısmı Marmara Adası mermer ocakları |
| Hafta içi öğle zirvesi (12–13 / komşu saatler) | 1.63 → 1.28 |
| En çok patlama çıkan ilçeler | Orhaneli, Mustafakemalpaşa, Domaniç, Orhangazi, Bozüyük, Arnavutköy, Çan, Körfez, Osmangazi, İnegöl, Keles, Çatalca |

Öğle zirvesinin bir kısmı (1.28) kalıyor. Az olaylı bölgelerdeki dağınık ocaklar bu yöntemle yakalanamıyor. Gün kaydırmalı boş dağılım bu kalıntıya karşı zaten dayanıklı.

**Gelgit testinin temizlenmiş katalogla sonucu** (5.526 olay Mc üstünde, 3.010 birincil):

| | Orijinal | Patlamalar çıkarılmış |
|---|---:|---:|
| Güneş saati 24 s Schuster p | 4·10⁻¹⁷ | 0.046 |
| Güneş saati 12 s Schuster p | 0.0013 | 0.67 |
| H1 (analitik Schuster) | p = 0.004, a = 0.078 | p = 0.033, a = 0.067 |
| H1, rastgele zaman boş dağılımı | p = 0.12 | p = 0.18 |
| Ortalanmış, düzgün zaman | a = 0.062, p = 0.033 | a = 0.049, p = 0.16 |
| **Ortalanmış, gün kaydırmalı** | a = 0.052, p = 0.056 | **a = 0.057, faz −9°, p = 0.074** |
| **Ortalanmış, gün kaydırmalı, yalnızca Ay** | a = 0.045, p = 0.14 | **a = 0.060, faz −15°, p = 0.068** |
| Gece, gün kaydırmalı | a = 0.032, p = 0.70 | a = 0.033, p = 0.68 |
| H2 / H3 / H4 (Holm) | 0.11 / 0.11 / 0.75 | 0.45 / 0.30 / 0.75 |

Temizlik güneş saati yapaylığını büyük ölçüde gideriyor. Gelgit için kalan tahmin ise değişmiyor: gerilme tepesinin hemen önünde a ≈ 0.06, p ≈ 0.07, tespit eşiği yaklaşık 0.06.

**ETAS modeline etkisi:** Projenin ETAS modeli M ≥ 3 kullanıyor. Patlamaların bu eşiğin üstünde kalan kısmı küçük: M ≥ 3 olan 1.662 olayın beklenen 79'u (yaklaşık %5) patlama. Patlamalar maden bölgelerindeki arka plan oranını biraz şişiriyor olabilir. M ≥ 4 hedefine doğrudan etkisi yok.

## Yorum

- Düzeltilmiş tüm testlerde fazlalık yaklaşık 0° civarında, yani gelgit gerilmesinin tepesine yakın, büyüklüğü a ≈ 0.03–0.06. Yön tetikleme fiziğiyle uyumlu, ama hiçbiri p < 0.05 değil ve tahminler tespit eşiğinin altında ya da hemen sınırında.
- Bu veriyle yaklaşık %6'nın altındaki bir modülasyon tespit edilemiyor. Gözlenen a ≈ 0.05, standart hatası yaklaşık 0.025. %95 üst sınır kabaca a ≈ 0.10.
- Literatürdeki doğrultu atımlı faylar için beklenen etki yüzde birkaç mertebesinde. Bu sonuç o beklentiyle de, "hiç etki yok" ile de uyumlu.
- Yeni ay/dolunay (14.77 günlük) döngüsü: p = 0.23, etki yok (keşif amaçlı).
- **Tahmin açısından:** a = 0.05 doğru çıksa bile, ETAS'ın verdiği günlük olasılık gelgit fazına göre en fazla ±%5 oynar. Bu, 7 günlük M ≥ 4 tahminini pratikte değiştirmez.

## Sınırlamalar

- Okyanus yüklemesi yok (Akdeniz/Marmara mikro-gelgitli, ama Marmara içindeki faylarda küçük bir katkı olabilir).
- Fay mekanizması olay bazında değil, EFSM bileşik fay ortalaması.
- AFAD büyüklük türü dönemler içinde değişiyor (MD/ML).
- Patlama ayıklaması kaba, hücre bazında. Gündüz yapılan ama 09–17 dışına düşen ya da dağınık patlamalar kalmış olabilir.
- ETAS ağırlıklı kontrolün etkin örneklemi küçük (693).

## Sonraki adımlar

1. **Patlama temizliği:** zaman bazlı ilk sürüm yapıldı (yukarıda). Kalan dağınık patlamalar için KOERI'nin patlama etiketleri ya da dalga formu tabanlı ayrım (3. aşama) gerekiyor.
2. **Daha yoğun katalog:** GFZ Becker 2023 yeniden konumlandırılmış kataloğu (2006–2020) ve ileride makine öğrenmesiyle üretilen faz okumaları. a = 0.05'i p < 0.05 ile görmek için yaklaşık 2–3 kat fazla bağımsız olay gerekiyor.
3. **Yeni ön kayıt:** düzeltilmiş test (gün kaydırmalı boş dağılım, patlama hücreleri hariç, ortalanmış istatistik), daha önce dokunulmamış 2026 AFAD verisi ve sonraki aylar için ayrı bir ön kayıtla dondurulmalı. 2026 verisi bu raporda hiç kullanılmadı.
4. **ETAS'a gelgit terimi:** μ(1 + a cos φ) ancak etki net görülürse anlamlı. Şimdilik beklemede.
