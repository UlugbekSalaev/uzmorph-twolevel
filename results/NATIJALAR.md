# Natijalar

## 1. M1 (so'z darajasi): mustaqil test to'plamlarida lemma aniqligi, %

M1 faqat UzUDT train va sintetik so'zshakllarda o'qitilgan; 5 urug' bo'yicha o'rtacha ± standart chetlanish.

| Tizim | UT | TueCL | UzUDT | UniMorph_noun | UniMorph_verb |
|---|---|---|---|---|---|
| **M1** | 89,37 ± 0,33 | 91,16 ± 1,17 | 88,02 ± 0,80 | 89,51 ± 2,19 | 79,27 ± 2,11 |
| qat'iy cheklov | 89,75 ± 0,50 | 89,95 ± 0,54 | 86,82 ± 0,54 | 84,57 ± 1,27 | 75,96 ± 1,51 |
| lug'at xususiyatlarisiz | 86,95 ± 0,29 | 88,62 ± 2,10 | 86,61 ± 1,27 | 86,24 ± 3,10 | 76,56 ± 1,15 |
| suffikslar zanjiri tasvirisiz | 88,42 ± 0,69 | 90,27 ± 0,89 | 89,20 ± 0,29 | 94,02 ± 2,52 | 79,94 ± 2,74 |
| tiklashsiz | 88,35 ± 0,68 | 91,95 ± 1,31 | 88,24 ± 1,02 | 90,11 ± 1,65 | 78,19 ± 2,04 |
| suffikslar zanjiri cheklovisiz | 87,54 ± 0,37 | 90,45 ± 1,16 | 88,76 ± 0,60 | 92,79 ± 1,67 | 80,82 ± 2,56 |
| faqat sintetik | 80,67 ± 1,89 | 76,71 ± 4,75 | 74,55 ± 3,04 | 82,76 ± 2,19 | 71,57 ± 2,28 |
| UzMorphAnalyser | 81,98 | 86,58 | 79,25 | 89,92 | 71,73 |
| uzmorph | 80,94 | 72,45 | 77,65 | 90,16 | 68,17 |
| uzbek_morph | 76,30 | 75,85 | 69,95 | 100,00 | 99,84 |
| NStemmer | 69,29 | 74,78 | 67,66 | 61,98 | 33,38 |
| NStemmer_prefix | 75,20 | 82,47 | 72,54 | 76,83 | 47,04 |
| UzbekStemmer | 55,33 | 57,07 | 55,76 | 66,03 | 42,94 |
| identity | 38,99 | 35,06 | 34,71 | 1,19 | 1,04 |

uzbek_morph o'z ichki bazasida UniMorph so'zshakllarining hammasini saqlaydi, shuning uchun uning UniMorph ustunlaridagi natijasi tahlil emas, yodlangan javob.


McNemar testi (M1 va mavjud dasturlar; M1 ustun bo'lgan va p < 0,05 chiqqan urug'lar soni):

| Dastur | UT | TueCL | UzUDT | UniMorph_noun | UniMorph_verb |
|---|---|---|---|---|---|
| UzMorphAnalyser | 5/5 | 5/5 | 5/5 | 1/5 (past: 1) | 5/5 |
| uzmorph | 5/5 | 5/5 | 5/5 | 1/5 (past: 1) | 5/5 |
| uzbek_morph | 5/5 | 5/5 | 5/5 | 0/5 (past: 5) | 0/5 (past: 5) |
| NStemmer | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| UzbekStemmer | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |

To'g'ri o'zak nomzodlar to'plamida (%): UT 97,76, TueCL 96,60, UzUDT 94,66, UniMorph_noun 88,81, UniMorph_verb 85,42. Parametrlar: 329822.

Suffikslar zanjiri jadvalida yo'q bo'linish (erkin nomzod) tanlangan so'zlar ulushi (%): UT 2,17, TueCL 1,04, UzUDT 3,17, UniMorph_noun 4,29, UniMorph_verb 10,74


M1 variantlari UD so'zlarida birgalikda (UT + TueCL + UzUDT; urug'lar bo'yicha o'rtacha aniqlik va McNemar: p < 0,05 bo'lgan urug'lar soni):

| Variant | Aniqlik, % | M1 ustun | M1 past |
|---|---|---|---|
| **M1** | 89,24 | — | — |
| qat'iy cheklov | 89,10 | 0/5 | 0/5 |
| lug'at xususiyatlarisiz | 87,03 | 5/5 | 0/5 |
| suffikslar zanjiri tasvirisiz | 88,77 | 3/5 | 0/5 |
| tiklashsiz | 88,67 | 3/5 | 0/5 |
| suffikslar zanjiri cheklovisiz | 88,09 | 4/5 | 0/5 |
| faqat sintetik | 78,90 | 5/5 | 0/5 |

## 2. Barcha tizimlar bir xil test gaplarida (UT + TueCL, 5 qismli kross-validatsiya)

| Tizim | Lemma | So'z turkumi | To'liq moslik | Faol moslik | Lemma va tavsif | UT: to'liq moslik | TueCL: to'liq moslik |
|---|---|---|---|---|---|---|---|
| M2, faqat kontekstli tuzatish (g=1) | 93,46 | 88,03 | 77,32 | 80,42 | 75,82 | 77,32 | 77,32 |
| **M2** | 93,44 | 88,18 | 77,65 | 80,55 | 76,18 | 77,67 | 77,53 |
| M2, teng ulushli yig'indi (g=1/2) | 93,44 | 87,13 | 76,66 | 79,62 | 75,21 | 76,51 | 77,64 |
| M2, faqat morfologik tuzatish (g=0) | 93,44 | 86,81 | 76,04 | 78,64 | 74,73 | 75,94 | 76,68 |
| M2, o'qitilmagan so'z darajasidagi qaror | 93,46 | 86,75 | 75,88 | 78,61 | 74,54 | 75,62 | 77,53 |
| M2, M1 modelsiz nomzodlar | 56,59 | 86,04 | 75,28 | 77,78 | 56,12 | 75,19 | 75,83 |
| eng ko'p uchragan tahlil | 56,55 | 81,90 | 70,04 | 72,53 | 53,52 | 69,38 | 74,23 |
| M1+T | 93,33 | 79,53 | 69,37 | 71,64 | 67,54 | 70,05 | 65,07 |
| M1+T+X | 93,40 | 87,25 | 76,39 | 79,20 | 75,00 | 76,05 | 78,49 |
| darvozali model | 47,58 | 84,68 | 62,67 | 76,94 | 43,11 | 61,89 | 67,63 |
| darvozali model, cheklovli dekodlash | 47,58 | 84,44 | 64,90 | 76,62 | 44,01 | 64,25 | 69,01 |
| darvozali model, faqat etalon to'plamda o'qitilgan | 25,14 | 80,91 | 55,83 | 71,99 | 29,32 | 55,30 | 59,21 |
| darvozali model, konkatenatsiya | 43,81 | 83,56 | 62,40 | 76,11 | 40,97 | 61,67 | 66,99 |
| darvozali model, regulyarizatorsiz | 49,14 | 83,94 | 59,44 | 76,94 | 41,91 | 58,74 | 63,90 |
| darvozali model, dastlabki avtomatik annotatsiya bilan | 52,91 | 83,35 | 60,08 | 74,23 | 44,07 | 59,14 | 66,03 |
| darvozali model, faqat kontekstual tasvir | 40,55 | 83,74 | 60,94 | 76,28 | 39,19 | 60,27 | 65,18 |
| darvozali model, faqat morfologik tasvir | 46,91 | 83,40 | 60,88 | 75,37 | 41,80 | 60,24 | 64,96 |
| lemma: UzMorphAnalyser | 82,56 | — | — | — | — | — | — |
| lemma: uzmorph | 79,88 | — | — | — | — | — | — |
| lemma: uzbek_morph | 76,24 | — | — | — | — | — | — |
| lemma: NStemmer | 69,98 | — | — | — | — | — | — |
| lemma: UzbekStemmer | 55,54 | — | — | — | — | — | — |

Tokenlar: 6869, lemma baholanadigan mustaqil so'zlar: 4483.


McNemar testi (M2 va boshqa tizimlar; “+” -- faqat M2 to'g'ri topgan tokenlar, “−” -- faqat boshqa tizim to'g'ri topganlari):

| Tizim | Lemma | So'z turkumi | To'liq moslik | Faol moslik | Lemma va tavsif |
|---|---|---|---|---|---|
| M2, faqat kontekstli tuzatish (g=1) | +0/−1, p=1,000 | +93/−83, p=0,498 | +136/−113, p=0,163 | +119/−110, p=0,597 | +130/−105, p=0,117 |
| M2, teng ulushli yig'indi (g=1/2) | +0/−0, p=1,000 | +153/−81, p=3·10^-6 | +199/−131, p=2·10^-4 | +193/−129, p=4·10^-4 | +186/−119, p=1·10^-4 |
| M2, faqat morfologik tuzatish (g=0) | +1/−1, p=1,000 | +183/−89, p=1·10^-8 | +228/−117, p=2·10^-9 | +242/−111, p=3·10^-12 | +212/−112, p=3·10^-8 |
| M2, o'qitilmagan so'z darajasidagi qaror | +0/−1, p=1,000 | +163/−65, p=7·10^-11 | +209/−87, p=1·10^-12 | +219/−86, p=2·10^-14 | +196/−83, p=1·10^-11 |
| M2, M1 modelsiz nomzodlar | +1721/−69, p=<10^-300 | +306/−159, p=9·10^-12 | +369/−206, p=1·10^-11 | +380/−190, p=1·10^-15 | +1510/−132, p=1·10^-296 |
| eng ko'p uchragan tahlil | +1722/−68, p=<10^-300 | +607/−176, p=3·10^-56 | +724/−201, p=6·10^-70 | +753/−202, p=3·10^-75 | +1687/−130, p=<10^-300 |
| M1+T | +10/−5, p=0,302 | +680/−86, p=2·10^-115 | +699/−130, p=6·10^-95 | +731/−119, p=4·10^-108 | +724/−130, p=1·10^-100 |
| M1+T+X | +3/−1, p=0,625 | +143/−79, p=2·10^-5 | +192/−105, p=5·10^-7 | +197/−104, p=9·10^-8 | +179/−98, p=1·10^-6 |
| darvozali model | +2104/−48, p=<10^-300 | +485/−245, p=4·10^-19 | +1259/−230, p=8·10^-172 | +627/−379, p=5·10^-15 | +2412/−140, p=<10^-300 |
| darvozali model, cheklovli dekodlash | +2104/−48, p=<10^-300 | +505/−248, p=4·10^-21 | +1141/−265, p=1·10^-129 | +653/−383, p=4·10^-17 | +2359/−149, p=<10^-300 |
| darvozali model, faqat etalon to'plamda o'qitilgan | +3087/−25, p=<10^-300 | +762/−263, p=8·10^-57 | +1708/−209, p=3·10^-292 | +973/−385, p=6·10^-59 | +3294/−75, p=<10^-300 |
| darvozali model, konkatenatsiya | +2274/−49, p=<10^-300 | +550/−233, p=2·10^-30 | +1269/−221, p=9·10^-179 | +674/−369, p=3·10^-21 | +2534/−115, p=<10^-300 |
| darvozali model, regulyarizatorsiz | +2042/−56, p=<10^-300 | +531/−240, p=4·10^-26 | +1446/−195, p=5·10^-236 | +629/−381, p=6·10^-15 | +2467/−113, p=<10^-300 |
| darvozali model, dastlabki avtomatik annotatsiya bilan | +1880/−63, p=<10^-300 | +595/−263, p=2·10^-30 | +1440/−233, p=3·10^-212 | +812/−378, p=6·10^-37 | +2341/−135, p=<10^-300 |
| darvozali model, faqat kontekstual tasvir | +2413/−42, p=<10^-300 | +567/−262, p=1·10^-26 | +1370/−222, p=8·10^-202 | +699/−406, p=1·10^-18 | +2648/−107, p=<10^-300 |
| darvozali model, faqat morfologik tasvir | +2136/−50, p=<10^-300 | +569/−241, p=2·10^-31 | +1365/−213, p=1·10^-205 | +739/−383, p=1·10^-26 | +2488/−126, p=<10^-300 |
| lemma: UzMorphAnalyser | +595/−107, p=7·10^-83 | — | — | — | — |
| lemma: uzmorph | +735/−127, p=1·10^-104 | — | — | — | — |
| lemma: uzbek_morph | +899/−128, p=3·10^-143 | — | — | — | — |
| lemma: NStemmer | +1125/−73, p=6·10^-243 | — | — | — | — |
| lemma: UzbekStemmer | +1779/−80, p=<10^-300 | — | — | — | — |

Notanish so'zlar (o'qitish gaplarida uchramagan): to'liq moslik 65,45, lemma 90,51; tanish so'zlar: to'liq moslik 88,14.

Nomzodlar: o'rtacha 4,04 ta, to'g'ri tahlil nomzodlar orasida 88,87% (oracle). Parametrlar: 1176011. O'qitish: 1,0 daqiqa/qism.

Darvoza (gate varianti), o'rtacha qiymat: 5-8 0,997, 1-4 0,997, 9+ 0,997, notanish 0,997, tanish 0,997


Darvozali model komponentlari (to'liq model va variantlari; McNemar):

| Variant | To'liq moslik | Faol moslik | So'z turkumi | Lemma |
|---|---|---|---|---|
| darvozali model, cheklovli dekodlash | +0/−153, p=2·10^-46 | +85/−63, p=0,084 | +89/−72, p=0,207 | +0/−0, p=1,000 |
| darvozali model, konkatenatsiya | +398/−379, p=0,518 | +352/−295, p=0,028 | +279/−202, p=5·10^-4 | +378/−209, p=3·10^-12 |
| darvozali model, faqat kontekstual tasvir | +457/−338, p=3·10^-5 | +348/−303, p=0,085 | +270/−205, p=0,003 | +497/−182, p=1·10^-34 |
| darvozali model, faqat morfologik tasvir | +464/−341, p=2·10^-5 | +398/−290, p=4·10^-5 | +287/−199, p=8·10^-5 | +292/−262, p=0,218 |
| darvozali model, regulyarizatorsiz | +507/−285, p=3·10^-15 | +255/−255, p=1,000 | +205/−154, p=0,008 | +231/−301, p=0,003 |
| darvozali model, dastlabki avtomatik annotatsiya bilan | +514/−336, p=1·10^-9 | +473/−287, p=2·10^-11 | +312/−220, p=8·10^-5 | +167/−406, p=6·10^-24 |
| darvozali model, faqat etalon to'plamda o'qitilgan | +787/−317, p=1·10^-46 | +661/−321, p=8·10^-28 | +480/−221, p=6·10^-23 | +1032/−26, p=5·10^-267 |

“+” — faqat to'liq model to'g'ri topgan tokenlar, “−” — faqat variant to'g'ri topganlari.


M1 (qismlar bo'yicha o'qitilgan) qo'shimcha testlarda: UzUDT 89,96 ± 0,27, UniMorph_noun 91,19 ± 1,47, UniMorph_verb 80,88 ± 3,08

