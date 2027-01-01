# Darvozali model (taqqoslash uchun)

O. Yusupov, U. Salaev, A. Babayarov, S. Kholikulov, “Adaptive Context–Morphology Gating and Grammatical Constraints for Neural Morphological Analysis of Uzbek,” *AI*, 7(12), 519, 2026, [doi:10.3390/ai7120519](https://doi.org/10.3390/ai7120519) maqolasidagi model. Bu yerda u M1 va M2 bilan bir xil ma’lumotlarda va bir xil kross-validatsiya qismlarida qayta o‘qitilgan, shuning uchun natijalari ular bilan bevosita taqqoslanadi (dissertatsiyaning 3.2.4-bandi, 3.8-jadvali). Maqoladagi ko‘rsatkichlar boshqa test to‘plamida olingan, ular [uzmorph-net](https://github.com/UlugbekSalaev/uzmorph-net) paketida.

## Tuzilishi

- **Kodlovchilar:** belgilar darajasidagi CNN (kengliklari 3, 5, 7) va kontekst uchun Transformer (3 qatlam, d = 256).
- **Birlashtirish:** kontekstual va morfologik tasvirlar adaptiv darvoza bilan birlashtiriladi.
- **Chiqishlar:** so‘z turkumi va 13 atribut uchun 14 ta klassifikator, lemma uchun GRU dekoder.
- **Yo‘qotish funksiyasi:** fokal yo‘qotish, noaniqlik bo‘yicha vaznlash va grammatik moslik regulyarizatori (λ = 0,1).
- **O‘qitish:** avval avtomatik annotatsiyali to‘plamda (ko‘pi bilan 5 davr), so‘ng etalon gaplarda (ko‘pi bilan 35 davr, dev to‘plam bo‘yicha erta to‘xtatish).
- **Dekodlash:** erkin yoki cheklovli (`train.py` dagi `constrained_decode`, Algoritm 3.2).

`model2/` papkasidagi modullar uzmorph-net paketidan olingan, `net.py` ularni birlashtiradi.

## Tekshirish

Asosiy papkadagi `python verify.py` to‘liq modelni ham tekshiradi. Faqat shu modelni tekshirish:

```
python gated_model/check_checkpoints.py
```

`checkpoints/model_full_f<k>.pt` fayllarida to‘liq modelning 5 ta qism uchun o‘qitilgan parametrlari saqlangan. Qolgan variantlarning parametrlari saqlanmagan, `results/m2/` da ularning har bir token uchun bashoratlari berilgan, 3.8-jadvaldagi ko‘rsatkichlar shu bashoratlardan hisoblanadi.

## Qayta o‘qitish

```
python gated_model/train.py --config full --fold 0
```

| Konfiguratsiya | 3.8-jadvaldagi variant |
|---|---|
| `full` | to‘liq model (cheklovli dekodlash natijasi ham shu yerda) |
| `concat` | darvoza o‘rniga konkatenatsiya |
| `ctx` | faqat kontekstual tasvir |
| `morph` | faqat morfologik tasvir |
| `no_cons` | regulyarizatorsiz |
| `old_silver` | dastlabki avtomatik annotatsiya bilan |
| `gold_only` | faqat etalon to‘plamda o‘qitilgan |

## Ma’lumotlar (`data/`)

| Fayl | Mazmuni |
|---|---|
| `folds.json` | kross-validatsiya qismlari, gaplari bilan |
| `silver_sentences.json` | avtomatik annotatsiyali to‘plam gaplari, etalon gaplar bilan kesishmaydi |
| `silver_new_f<k>.json` | shu gaplarning k-qism uchun M1 asosidagi annotatsiyasi (`make_silver.py` hosil qiladi) |
| `silver_old.json` | shu gaplarning maqoladagi dastlabki annotatsiyasi |
