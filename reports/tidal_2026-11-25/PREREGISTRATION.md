# Gelgit tetiklemesi testi, 1. aşama — ön kayıt

Yazılış: 2026-11-25, sonuçlar hesaplanmadan önce. Bu dosya sonuçlar görüldükten sonra değiştirilmez; sonradan gelen her sapma `report.md` içinde "ön kayıttan sapma" başlığıyla yazılır.

## Soru

Marmara bölgesinde katı yer gelgitinin fay düzlemi üzerindeki Coulomb gerilmesi, artçı olmayan depremlerin zamanlamasını etkiliyor mu? Etkiliyorsa ne kadar?

## Veri

- AFAD kataloğu, 2004-01-01 → 2026-01-01, kutu 26.0–30.2°D, 39.8–41.6°K (projenin `CONTEXT` kutusu), `src.fault_forecasting.data.import_afad` + `asof_catalog('2026-01-01')`.
- Tamlık: büyüklük türü dönem içinde değiştiği için beş sabit dönemde ayrı eşik. Eşikler veriye bakılmadan, projenin mevcut `completeness()` fonksiyonuyla (Mizrahi KS) hesaplandı ve burada donduruldu:

  | Dönem | Mc |
  |---|---:|
  | 2004–2007 | 2.8 |
  | 2008–2012 | 3.1 |
  | 2013–2017 | 2.5 |
  | 2018–2021 | 1.5 |
  | 2022–2025 | 2.1 |

- 2026 AFAD verisi (`afad_evaluation_2026`) bu aşamada kullanılmaz; ileride doğrulama için saklanır.

## Fay düzlemi

Her deprem, yatay uzaklığı 20 km içinde olan en yakın EFSM20 bileşik fay izine atanır ve o fayın ortalama doğrultu/eğim/kayma açısı (`strikeavg`, `dipavg`, `rakeavg`) kullanılır. 20 km içinde fay yoksa birincil analizden çıkarılır.

## Gelgit gerilmesi

- Yalnızca katı yer gelgiti, Ay + Güneş, derece-2 potansiyel. Love sayıları h = 0.6078, l = 0.0847.
- Yüzeyde düzlem gerilme varsayımı (σ_zz = σ_xz = σ_yz = 0), μ = 30 GPa, ν = 0.25. Gerilme odak derinliğinde yüzeydekiyle aynı kabul edilir (dalga boyu gezegen ölçeğinde).
- Okyanus yüklemesi yok sayılır (Akdeniz/Marmara mikro-gelgitli). Bu bir sınırlamadır.
- ΔCFS = Δτ (kayma yönünde) + μ' Δσn (çekme pozitif), μ' = 0.4.
- Efemeris: düşük hassasiyetli analitik Ay/Güneş formülleri (Astronomical Almanac / Meeus). Hata < 0.5°, gerilme hatası < %1.
- Uzaysal ızgara: 0.5° hücre merkezlerinde 5 dakikalık zaman serisi; her deprem kendi hücresinin serisini kullanır. Izgara/tam hesap farkı rastgele 500 olayda raporlanır.

## Faz

Tanaka (2002) yöntemi: ΔCFS zaman serisinin ardışık tepe ve çukurları arasında doğrusal ara değerleme. 0° = ΔCFS tepesi (kaymayı en çok teşvik eden an), ±180° = çukur.

## Artçı ayıklama

Birincil: Zaliapin & Ben-Zion en yakın komşu yöntemi (b = 1, d_f = 1.6, q = 0.5; eşik log10 η üzerinde iki bileşenli Gauss karışımının kesişimi). Ana olay sayılanlar ("background") test edilir.

## Birincil test (tek test, α = 0.05)

**H1:** Ayıklanmış ve fay atanmış depremlerin gelgit ΔCFS fazı düzgün dağılmıyor. Schuster testi, p = exp(−R²/N).

Etki büyüklüğü: f(φ) ∝ 1 + a·cos(φ − φ0) modelinin en çok olabilirlik tahmini; a ve φ0 için 1000 tekrarlı bootstrap %95 aralığı. Ayrıca rastgele zaman boş dağılımı: her olayın zamanı katalog aralığında düzgün rastgele bir zamanla değiştirilir (konum ve fay aynı), 1000 tekrar.

"Etki var" denebilmesi için: p < 0.05 **ve** φ0, 0° ± 90° aralığında (tetikleme fiziği ile uyumlu yön).

## İkincil testler (Holm düzeltmesi, birlikte α = 0.05)

- **H2 (Cochran 2004 tipi):** Oluş anında ΔCFS > 0 olan depremlerin oranı, aynı yer ve faylar için zamanın ΔCFS > 0 olduğu orandan büyük. Tek yönlü binom testi.
- **H3 (Ide 2016 tipi):** Depremler, gelgit genliğinin yüksek olduğu günlerde fazla. Oluş günündeki günlük maksimum |ΔCFS| değerinin, o hücre/fay serisinin tüm günlerine göre yüzdelik dilimi; düzgün dağılıma karşı tek yönlü test (ortalama > 0.5).
- **H4:** M ≥ 4 alt kümesinde H1.

## Sağlamlık kontrolleri (karar vermez, raporlanır)

1. Artçı ayıklama yok / ETAS arka plan olasılığı ile ağırlıklı (mevcut `ETASModel`, M ≥ 3) / Gardner–Knopoff.
2. Mc + 0.3 eşiği.
3. Yalnızca Ay kaynaklı gerilme (güneş kaynaklı günlük tespit yanlılığını ayırmak için).
4. Gece/gündüz ayrımı ve güneş saati (24 s ve 12 s) Schuster testi: tespit yanlılığı göstergesi.
5. Tüm olaylara tek fay mekanizması (KAF: doğrultu 265°, eğim 90°, kayma 180°).
6. Yalnızca kayma gerilmesi (μ' = 0) ve yalnızca normal gerilme.
7. Dönemlere göre ayrı H1.

## Keşif amaçlı (yorumlanırken "keşif" diye etiketlenir)

- Ay'ın 14.77 günlük yeni ay/dolunay döngüsü.
- Gelgit duyarlılığının zamanla değişimi (2. aşamaya hazırlık).
