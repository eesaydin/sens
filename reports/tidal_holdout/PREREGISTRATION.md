# Gelgit tetiklemesi — doğrulama ön kaydı (2026 ve sonrası)

Yazılış: 2026-11-25. Bu belge yazılırken 2026 verisinin gelgit fazlarına hiç bakılmadı. 2026 için yalnızca olay sayısına ve büyüklük dağılımına (tamlık eşiği için) bakıldı. Belge sonradan değiştirilmez; her değişiklik tarihli bir "Ek" olarak sona eklenir ve o tarihten önce görülmüş veriyi kapsamaz.

## Hipotez

Keşif analizi ([`reports/tidal_2026-11-25/report.md`](../tidal_2026-11-25/report.md); AFAD 2004–2025, patlamalar çıkarılmış, gün kaydırmalı ortalanmış test) şu sonucu verdi: a ≈ 0.057–0.060, faz ≈ −9° ile −15°, p ≈ 0.07.

**H (doğrulama):** Marmara'da artçı olmayan depremler, kendi fay düzlemlerindeki gelgit Coulomb gerilmesinin fazına göre f(φ) ∝ f0(φ)·(1 + a·cos(φ − φp)) biçiminde modüle oluyor. Önceden belirlenen değerler a = 0.05 ve φp = −10°. Burada f0, günün saatini koruyan (gün kaydırmalı) boş dağılım.

## Kanıt ölçüsü: e-değer (her an geçerli)

- Her olay için olabilirlik oranı LR_i = (1 + a cos(φ_i − φp)) / (1 + a·E0[cos(φ − φp)]). E0, o olayın 1000 gün kaydırmalı boş tekrarından alınıyor.
- E = Π LR_i, olaylar zaman sırasında çarpılıyor. Boş hipotez altında E bir test martingalidir. Ville eşitsizliğine göre, ne kadar sık bakılırsa bakılsın, E'nin bir gün 20'yi geçme olasılığı en fazla %5.
- **Karar kuralı:** E herhangi bir güncellemede ≥ 20 olursa "doğrulama kanıtı eşiği aşıldı (α = 0.05)". Eşik aşılmadıkça sonuç "henüz yok"; bu "etki yok" anlamına gelmez.
- Raporlanacak ek değerler (karar vermez): yönlü z ve tek yönlü p (sabit örneklem), ortalanmış gün kaydırmalı tahmin (a, faz, p) ve aylık E yolu.
- Bağımsız yeni veri setleri (örneğin Türkiye geneli ya da makine öğrenmesiyle üretilmiş katalog), kendi ön kayıt ekiyle, aynı a ve φp ile hesaplanıp çarpılarak eklenebilir.

## Güç (dürüst beklenti)

- Etki tam a = 0.05 ise E'nin 20'ye ulaşması için beklenen olay sayısı ln(20) / (a²/4) ≈ 4.800.
- Etki a = 0.06 ise yaklaşık 3.400 olay; a = 0.03 ise on binlerce.
- AFAD'ın 2026 Mc'si (≈ 1.4–1.5) ile yılda kabaca 400–500 doğrulama olayı bekleniyor. Bu tahmin keşif dönemindeki oranlardan geliyor; 2026 sayısı patlama ve artçı ayıklamasından sonra belli olacak.
- **Yani yalnızca Marmara AFAD verisiyle sonuç yıllar sürer (kabaca 6–12 yıl).**
- Keşif tahmini, seçilim etkisi ("kazananın laneti") nedeniyle büyük olasılıkla gerçek değerin üstünde. Bu yüzden a = 0.05'e küçültüldü.

## Veri

- AFAD, kutu 26.0–30.2°D, 39.8–41.6°K. Doğrulama olayları: zamanı ≥ 2026-01-01 olanlar.
- İlk dilim: `data/raw/afad_evaluation_2026` (2026-01-01 → 2026-09-01). Sonraki dilimler aynı manifest biçimiyle yeni klasörlere çekilir ve `--source` ile eklenir.
- Tamlık: her takvim yılı için `completeness()` tahmini, en az 1.5 (keşifte doğrulanmış en düşük eşik). Tahmin yapılamazsa 2.1.
- Patlamalar: `src.cleaning.blasts.flag_blasts` (5 km, α = 0.01, en az 3 fazla gün, M < 3.5), 2004'ten kesme tarihine kadar olan tüm kutu kataloğu üzerinde hesaplanır. p_blast ≥ 0.5 olanlar çıkarılır. Bu yöntem yalnızca günün saatini kullanır, gelgit fazını kullanmaz.
- Artçı ayıklama: Zaliapin–Ben-Zion (b = 1, d_f = 1.6, q = 0.5). Eşik keşiften donduruldu: log10 η = −4.5665. 2004'ten kesme tarihine kadar olan katalog üzerinde uygulanır, böylece 2026 olaylarının 2025'teki ana şokları görülür.
- Fay ataması: 20 km içindeki en yakın EFSM20 fayı (`data/raw/fault_v3/efsm.json`), ortalama doğrultu/eğim/kayma açısı.
- Fizik: Ay + Güneş katı yer gelgiti, derece 2, h = 0.6078, l = 0.0847, düzlem gerilme, μ = 30 GPa, ν = 0.25, μ' = 0.4. Faz Tanaka yöntemiyle, 0° = ΔCFS tepesi.
- Boş dağılım: her olay için 1000 gün kaydırmalı tekrar (|k| ≥ 1 gün), 2004-01-01 ile kesme tarihi arasında, seed 42.

## Çalıştırma

```
.venv/bin/python -m src.tidal.holdout --cutoff 2026-09-01
.venv/bin/python -m src.tidal.holdout --cutoff <YYYY-MM-DD> --source data/raw/<yeni AFAD klasörü>
```

Çıktı: `reports/tidal_holdout/cutoff_<tarih>/holdout_result.json`. Her güncelleme ayrı bir klasör olarak saklanır; önceki sonuçlar silinmez.

Mekanik kontrol: `--verify-on-discovery`, 2025'i sözde-test olarak kullanır (keşif verisi, test değil). 2026-11-25'te çalıştırıldı: 366 olay, E = 1.66, yönlü p = 0.13. Bu, kodun uçtan uca çalıştığını gösterir; kanıt değildir.

## Dondurulmuş kod ve veri (SHA-256)

```
e83d5bd6df26908680497727fb7a740dafdbb7f87ebdde819f324d52a74b50fa  src/tidal/holdout.py
97839c204dd21313c5fd32d9841015fc093a83e70c10eaa7468df5e85c40c4da  src/tidal/engine.py
1fdec4481b5ea3bcb3f4597936d8cc7020fb2e273a8fd9fb77908d4421e981a3  src/tidal/stress.py
170c3c6c93db67d26b5cdb5cef13fe5c10ed0123d36f4ff11d9ce1ae1617e325  src/tidal/ephemeris.py
fdc0c384a381fbbfaef7df8800c6d282ac15e5220afd105249221804deba7bdc  src/tidal/phase.py
3d2df748d8621c45a3fbe136fdcb40e4e5c562fc93b0806f0c8ac6f1e26e101d  src/tidal/stats.py
2f2d9eb9082d70a5d9658160bdb06982d068ea5ae3ed8d4204351de3271d72cb  src/tidal/catalog.py
0ee334862811850f6493d833ff6ef84d1c6aeb0bf9bb4408047897daa003f34d  src/cleaning/blasts.py
362c1a1ea564b25833bfc767a8b63d125858ac6e8acef5fe95cfd0983a892d67  src/fault_forecasting/data.py
497530406fac1065aa970b53ee6465bc11ed4c254930740c2ddbd2bfbf6a08a1  src/fault_forecasting/common.py
de00d160157ecb89c1cad72be57484ee0d932289d8a1daf0355b8952f7d48e0c  src/fault_forecasting/geometry.py
fa5d51a0fd30b9500f05005a9376efca9f7d429aa458eac8c4a198a0a7a50452  data/raw/fault_v3/efsm.json
```

Kontrol: `shasum -a 256 -c` ile bu liste doğrulanabilir. Bir dosya değişirse, o tarihten sonraki sonuçlar ancak bir ek ile geçerli sayılır.

## Ön kaydın gücü

Bu belge ancak git ile commit edilip zaman damgası aldığında dışarıdan doğrulanabilir bir ön kayıt olur. İlk 2026 sonucu, commit'ten sonra hesaplanmalıdır.
