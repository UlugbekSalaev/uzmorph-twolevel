# uzmorph-twolevel

[![Natijalarni tekshirish](https://github.com/UlugbekSalaev/uzmorph-twolevel/actions/workflows/verify.yml/badge.svg)](https://github.com/UlugbekSalaev/uzmorph-twolevel/actions/workflows/verify.yml)
[![Google Colab’da ochish](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UlugbekSalaev/uzmorph-twolevel/blob/main/verify.ipynb)

O‘zbek tilidagi matnlarni morfologik tahlil qiluvchi ikki darajali neyron model: dastur kodi, o‘qitilgan modellar, ma’lumotlar to‘plamlari va natijalarni tekshirish dasturi. Bu “O‘zbek tilidagi matnlarni morfologik tahlil qilish model va algoritmlari” mavzusidagi dissertatsiyaning dasturiy paketi (3-ilova).

```text
> python demo.py "Bolalar maktabga ketishdi."
Bolalar              bola            NOUN   Case=Nom|Number=Plur
maktabga             maktab          NOUN   Case=Dat|Number=Sing
ketishdi             ket             VERB   Number=Plur|Person=3|Tense=Past|Mood=Ind|VerbForm=Fin
.                    .               PUNCT  _
```

*In English: see [below](#in-english).*

## 1. Dissertatsiya natijalarini tekshirish

Bitta buyruq saqlangan modellarni test to‘plamlarida qayta ishga tushiradi, ko‘rsatkichlarni hisoblaydi va ularni dissertatsiya jadvallarida yozilgan qiymatlar bilan katakma-katak solishtiradi. Modellar qayta o‘qitilmaydi, grafik protsessor kerak emas.

1. [Python](https://www.python.org/downloads/) ning 3.10 yoki undan yangi versiyasini o‘rnating.
2. Shu sahifadagi **Code → Download ZIP** tugmasi bilan paketni yuklab oling va arxivni oching (yoki `git clone https://github.com/UlugbekSalaev/uzmorph-twolevel`).
3. Ochilgan papkada buyruqlar satrini ishga tushirib, quyidagilarni yozing:

```
python -m pip install -r requirements.txt
python verify.py
```

Windowsda `python` buyrug‘i topilmasa, uning o‘rniga `py` deb yozing. Linuxda `pip` grafik protsessor uchun ham kutubxonalar yuklab oladi; ular kerak emas, kichik hajmli variant: `python -m pip install torch numpy --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple`.

Kutilgan natija (oxirgi qatorlar):

```text
4. Dissertatsiya jadvallari bilan solishtirish
  3.1-jadval    25 /  25 qiymat mos
  3.3-jadval    18 /  18 qiymat mos
  3.4-jadval    35 /  35 qiymat mos
  3.5-jadval    20 /  20 qiymat mos
  3.6-jadval    18 /  18 qiymat mos
  3.7-jadval    36 /  36 qiymat mos
  3.8-jadval    32 /  32 qiymat mos
  3.12-jadval   42 /  42 qiymat mos
  3.13-jadval   36 /  36 qiymat mos
  3.14-jadval   25 /  25 qiymat mos
  3.15-jadval   20 /  20 qiymat mos

  JAMI: 307 / 307 qiymat dissertatsiyadagi bilan bir xil

NATIJA: hammasi mos. To'liq jadvallar: check\jadvallar.md
```

To‘liq jadvallar `check/jadvallar.md` fayliga yoziladi. Tekshiruv oddiy kompyuterda, grafik protsessorsiz 6–9 daqiqa davom etadi. Qisqa tekshiruv (faqat asosiy modellar, 2–3 daqiqa): `python verify.py --fast`.

Natija protsessor turiga, oqimlar soniga va kutubxona versiyasiga bog‘liq emas: saqlangan modellar ikkilangan aniqlikda (float64) va har doim bir xil tartibda ishga tushiriladi. Sinab ko‘rilgan muhitlar: Windows 11, Windows Server 2025, Ubuntu 26.04 va macOS 26 (Apple protsessori); Python 3.12 va 3.14; PyTorch 2.5.1 va 2.16.0; NumPy 2.2.4 va 2.6.0; 1–4 ta oqim; x86-64 protsessorning AVX-512, AVX2 va SSE4.2 rejimlari.

**Hech narsa o‘rnatmasdan tekshirish.** Yuqoridagi *Open in Colab* tugmasi shu buyruqni brauzerda, Google serverida bajaradi (Google akkaunti kerak): sahifa ochilgach, **Runtime → Run all** ni tanlang. *Natijalarni tekshirish* belgisi esa shu buyruqning GitHub serverlaridagi oxirgi natijasini ko‘rsatadi (Windows, Linux va macOS).

### Nima qanday tekshiriladi

| Dissertatsiyada | Mazmuni | Nimadan qayta hisoblanadi |
|---|---|---|
| 3.1-jadval | nomzodlar to‘plamining tavsifi | ma’lumotlar to‘plamlari va suffikslar zanjirlari jadvali |
| 3.3-jadval | lemma aniqligi: M1 va mavjud dasturlar | M1: saqlangan modellar (5 ta urug‘); mavjud dasturlar: ularning saqlangan natijalari, `--tools` bilan qayta ishga tushiriladi |
| 3.4-, 3.5-, 3.14-, 3.15-jadvallar | M1 variantlari, Tasdiq 3.4, urug‘lar, nomzodlar | saqlangan modellar (7 variant × 5 urug‘) |
| 3.6-, 3.7-jadvallar | M2, uning variantlari va kontekstsiz tizimlar | saqlangan modellar (6 variant × 5 qism) |
| 3.8-jadval | darvozali model | to‘liq model va cheklovli dekodlash: saqlangan modellar (5 qism); qolgan olti variant: saqlangan bashoratlar |
| 3.12-, 3.13-jadvallar | kategoriyalar va qismlar bo‘yicha natijalar | saqlangan modellar |
| 4.9-jadval | saqlangan modellar bashoratlarining bir xilligi, cheklovli dekodlashning to‘g‘riligi | `verify.py` ning 2- va 3-bosqichlari |
| 4.10-jadval | test gaplarining tahlili | yakuniy modellar, `examples/` |

4.3-jadvaldagi ishlash tezligi kompyuterga bog‘liq, shuning uchun solishtirilmaydi. Morfemalarga ajratish va tokenizatsiya natijalari (3.9–3.11- va 4.6-jadvallar) alohida paketda: [uzmorph-segtok](https://github.com/UlugbekSalaev/uzmorph-segtok).

Asosiy natijalar (etalon to‘plam, 5 qismli kross-validatsiya, 6869 token, %):

| Tizim | To‘liq moslik | Faol moslik | Lemma |
|---|---|---|---|
| **M2** | **77,65** | **80,55** | **93,44** |
| M1+T+X (kontekstsiz) | 76,39 | 79,20 | 93,40 |
| M1+T (kontekstsiz) | 69,37 | 71,64 | 93,33 |
| Darvozali model, cheklovli dekodlash bilan | 64,90 | 76,62 | 47,58 |

M1 ning mustaqil test to‘plamlaridagi lemma aniqligi: UT — 89,37 ± 0,33%, TueCL — 91,16 ± 1,17%, UzUDT — 88,02 ± 0,80% (beshta urug‘ bo‘yicha o‘rtacha ± standart chetlanish).

## 2. Modeldan foydalanish

```
python demo.py "Kitoblarimizdan birini do‘stingizga bering."
```

Python dasturida:

```python
from uzmorph_twolevel import load_models

word, context = load_models()
word.lemma("kitoblarimizdan")                                  # M1: so‘zning o‘zagi
context.analyse(["Bolalar", "maktabga", "ketishdi", "."])      # M2: [(lemma, so‘z turkumi, belgilar), ...]
```

`models/final` dagi yakuniy modellar barcha etalon gaplarda o‘qitilgan. Ular amaliy foydalanish uchun, ko‘rsatkichlar esa har bir gapni o‘qitishda ko‘rmagan kross-validatsiya modellari bilan hisoblanadi. Belgilar [Universal Dependencies](https://universaldependencies.org/) formatida. Kirill yozuvidagi matn avval lotin yozuviga o‘tkazilishi kerak ([UzTransliterator](https://pypi.org/project/UzTransliterator/)).

## 3. Modellar

| Belgisi | Kodda | Vazifasi |
|---|---|---|
| M1 (3.1.2-, 3.1.3-bandlar) | `uzmorph_twolevel/word_model.py` | So‘z darajasidagi model. Suffikslar zanjirlari jadvali (1444 yozuv) va allomorf qoidalari ruxsat bergan “o‘zak + qo‘shimcha” bo‘linishlardan eng mosini belgilar darajasidagi BiLSTM tanlaydi (*yuragi → yurak*, *burni → burun*) |
| M2 (3.1.4-band) | `uzmorph_twolevel/context_model.py` | Gap darajasidagi model. So‘z darajasi taklif qilgan tayyor tahlillar (lemma, so‘z turkumi, 13 atribut) orasidan gap kontekstiga moslarini tanlaydi |
| M1+T+X, M1+T | `uzmorph_twolevel/word_analysis.py` | kontekstsiz tizimlar, taqqoslash uchun |
| Darvozali model (3.2.4-band) | `gated_model/` | [Yusupov, Salaev, Babayarov, Kholikulov (2026)](https://doi.org/10.3390/ai7120519) modeli, shu ma’lumotlarda qayta o‘qitilgan, taqqoslash uchun |

## 4. Paket tarkibi

```text
verify.py            natijalarni tekshirish (bitta buyruq)
demo.py              gapni tahlil qilish
uzmorph_twolevel/    modellar kodi
models/              o‘qitilgan modellar: word_model/ (M1), context_model/ (M2), final/ (yakuniy)
data/                ma’lumotlar to‘plamlari, suffikslar zanjirlari jadvali, lug‘at, kross-validatsiya qismlari
results/             saqlangan bashoratlar, ko‘rsatkichlar (results/NATIJALAR.md — barcha jadvallar) va
                     o‘qitish jurnallari (ularda M1 “1-model”, M2 “2-model” deb yozilgan)
expected/            dissertatsiya jadvallarida yozilgan qiymatlar
scripts/             o‘qitish, baholash va hisobot dasturlari
gated_model/         darvozali model: kodi, o‘qitilgan modellari, natijalari
examples/            test gaplari va ularning tahlili
run_all.py           barcha tajribalarni boshidan bajarish
```

## 5. Modellarni qayta o‘qitish

Tekshirish uchun qayta o‘qitish shart emas. Barcha tajribalarni boshidan bajarish uchun:

```
python -m pip install -r requirements-train.txt
python run_all.py --workers 4
python gated_model/train.py --config full --fold 0
```

Dissertatsiyadagi modellar shu faylda ko‘rsatilgan versiyalarda o‘qitilgan (Python 3.12, PyTorch 2.5.1).

`run_all.py` tayyor natijalarni qayta hisoblamaydi, shuning uchun boshidan o‘qitishda avval `models/` va `results/` papkalarini boshqa joyga ko‘chiring. Grafik protsessor shart emas. O‘qitish urug‘lari belgilangan (M1 uchun 17, 29, 43, 71, 97). Qayta o‘qitilgan modelning ko‘rsatkichlari saqlangan modelnikidan biroz farq qilishi mumkin: suzuvchi nuqtali amallarning oxirgi raqamlari protsessorga, kutubxona versiyasiga va hisoblashning oqimlarga bo‘linishiga bog‘liq, o‘qitish davomida bu farq to‘planadi. Saqlangan modellarni tekshirishga bu ta’sir qilmaydi.

Darvozali modelning variantlari: `full`, `gold_only`, `concat`, `ctx`, `morph`, `no_cons`, `old_silver`; qismlar 0–4. Avtomatik annotatsiyali to‘plam `gated_model/make_silver.py` bilan hosil qilinadi.

## 6. Ma’lumotlar manbalari va litsenziyalar

Kod va o‘qitilgan modellar [MIT](LICENSE) litsenziyasi bilan tarqatiladi. Ma’lumotlar o‘z manbalarining litsenziyalari bilan tarqatiladi: [DATA_LICENSES.md](DATA_LICENSES.md).

## 7. Iqtibos keltirish

Paketdan foydalansangiz, [CITATION.cff](CITATION.cff) dagi ma’lumotdan foydalaning (GitHub sahifasidagi *Cite this repository* tugmasi).

## In English

**uzmorph-twolevel** is a two-level neural model for the morphological analysis of Uzbek, with code, trained weights, data and a one-command check of the results reported in the dissertation. M1 splits a word into a stem and a suffix chain: the candidates come from a table of 1444 suffix chains and allomorph rules, and a character BiLSTM scores them. M2 selects a complete analysis (lemma, UPOS and 13 features) for every token in its sentence.

```
python -m pip install -r requirements.txt
python verify.py        # reruns the saved models and compares every table cell with the dissertation
python demo.py "Bolalar maktabga ketishdi."
```

`verify.py` does not train anything and needs no GPU. It exits with code 0 only if all saved predictions are reproduced and all 307 table values match. For the six ablations of the comparison model (`gated_model/`) the weights are not included, their metrics are recomputed from the stored predictions. Code and weights: MIT; data: see [DATA_LICENSES.md](DATA_LICENSES.md).
