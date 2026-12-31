"""Barcha natijalarni jadvallarga yig'adi: results/NATIJALAR.md va results/summary.json"""
import collections
import glob
import json
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from uzmorph_twolevel.data import load_treebanks, load_folds, sentence_index, independent_tests
from uzmorph_twolevel.metrics import score_token, summarise, mcnemar
from uzmorph_twolevel.paths import RESULTS, GATED_RESULTS
from uzmorph_twolevel.text import normalize

R = RESULTS
NAMES = {'M2: gate': '**M2**', 'M2: context': 'M2, faqat kontekstli tuzatish (g=1)', 'M2: sum': 'M2, teng ulushli yig\'indi (g=1/2)',
         'M2: morph': 'M2, faqat morfologik tuzatish (g=0)', 'M2: prior': 'M2, o\'qitilmagan so\'z darajasidagi qaror',
         'M2: no_word_model': 'M2, M1 modelsiz nomzodlar', 'word+memory': 'M1+T+X', 'word': 'M1+T',
         'MFT': 'eng ko\'p uchragan tahlil', 'darvozali model: full': 'darvozali model',
         'darvozali model: full_cd': 'darvozali model, cheklovli dekodlash', 'darvozali model: concat': 'darvozali model, konkatenatsiya',
         'darvozali model: ctx': 'darvozali model, faqat kontekstual tasvir',
         'darvozali model: morph': 'darvozali model, faqat morfologik tasvir',
         'darvozali model: no_cons': 'darvozali model, regulyarizatorsiz',
         'darvozali model: old_silver': 'darvozali model, dastlabki avtomatik annotatsiya bilan',
         'darvozali model: gold_only': 'darvozali model, faqat etalon to\'plamda o\'qitilgan'}
SEEDS = [17, 29, 43, 71, 97]
TEST_NAMES = ['UT', 'TueCL', 'UzUDT', 'UniMorph_noun', 'UniMorph_verb']
WORD_VARIANTS = ['main', 'hard', 'no_lexicon', 'no_cse_feats', 'no_restore', 'unconstrained', 'synthetic_only']
CONTEXT_VARIANTS = ['context', 'gate', 'sum', 'morph', 'prior', 'no_word_model']
GATED = GATED_RESULTS


def num(x, d=2):
    return '—' if x is None else f'{x:.{d}f}'.replace('.', ',')


def mean_sd(xs):
    return statistics.mean(xs), (statistics.stdev(xs) if len(xs) > 1 else 0.0)


def speed(system):
    """scripts/measure_speed.py o'lchagan tezlik (kompyuterga bog'liq)."""
    path = os.path.join(ROOT, 'results', 'speed.json')
    if not os.path.exists(path):
        return ''
    r = json.load(open(path, encoding='utf-8'))[system]
    return f' Tezlik: soniyasiga {r["oddiy"]:.0f} ta so\'z (aniq rejimda {r["aniq"]:.0f} ta).'


def pval(p):
    if p >= 0.001:
        return f'{p:.3f}'.replace('.', ',')
    if p < 1e-300:
        return '<10^-300'
    return f'{p:.0e}'.replace('e-0', '·10^-').replace('e-', '·10^-')


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    banks = load_treebanks()
    sents = sentence_index(banks)
    folds = load_folds()
    fold_of = {sid: f['fold'] for f in folds for sid in f['test']}
    known = {f['fold']: {normalize(t['form']) for i in f['train'] for t in sents[i]['tokens']} for f in folds}
    cv_ids = [sid for f in folds for sid in f['test']]
    S, md = {}, []

    # ---------- M1, mustaqil testlar
    word = {}
    for v in WORD_VARIANTS:
        runs = [json.load(open(p, encoding='utf-8')) for p in sorted(glob.glob(os.path.join(R, 'word_model', 'independent', f'{v}_s*.json')))]
        if len(runs) == 5:
            word[v] = runs
    tests = independent_tests(banks)
    tools_path = os.path.join(R, 'baselines', 'tools_lemmas.json')
    tools = json.load(open(tools_path, encoding='utf-8')) if os.path.exists(tools_path) else {}
    md.append('# Natijalar\n')
    md.append('## 1. M1 (so\'z darajasi): mustaqil test to\'plamlarida lemma aniqligi, %\n')
    md.append('M1 faqat UzUDT train va sintetik so\'zshakllarda o\'qitilgan; 5 urug\' bo\'yicha o\'rtacha ± standart chetlanish.\n')
    md.append('| Tizim | ' + ' | '.join(TEST_NAMES) + ' |')
    md.append('|---' * (len(TEST_NAMES) + 1) + '|')
    S['word_independent'] = {}
    titles = {'main': '**M1**', 'hard': 'qat\'iy cheklov', 'no_lexicon': 'lug\'at xususiyatlarisiz',
              'no_cse_feats': 'suffikslar zanjiri tasvirisiz', 'no_restore': 'tiklashsiz',
              'unconstrained': 'suffikslar zanjiri cheklovisiz', 'synthetic_only': 'faqat sintetik'}
    for v, runs in word.items():
        cells, row = [], {}
        for t in TEST_NAMES:
            m, sd = mean_sd([r['tests'][t]['accuracy'] for r in runs])
            row[t] = [m, sd]
            cells.append(f'{num(m)} ± {num(sd)}')
        S['word_independent'][v] = row
        md.append(f'| {titles[v]} | ' + ' | '.join(cells) + ' |')
    for name in ('UzMorphAnalyser', 'uzmorph', 'uzbek_morph', 'NStemmer', 'NStemmer_prefix', 'UzbekStemmer', 'identity'):
        if name not in tools:
            continue
        cells, row = [], {}
        for t in TEST_NAMES:
            acc = 100.0 * sum(tools[name].get(x['raw'], x['w']) == x['stem'] for x in tests[t]) / len(tests[t])
            row[t] = acc
            cells.append(num(acc))
        S['word_independent'][name] = row
        md.append(f'| {name} | ' + ' | '.join(cells) + ' |')
    if 'uzbek_morph' in tools:
        md.append('\nuzbek_morph o\'z ichki bazasida UniMorph so\'zshakllarining hammasini saqlaydi, shuning uchun uning '
                  'UniMorph ustunlaridagi natijasi tahlil emas, yodlangan javob.\n')
    if 'main' in word and tools:
        md.append('\nMcNemar testi (M1 va mavjud dasturlar; M1 ustun bo\'lgan va p < 0,05 chiqqan urug\'lar soni):\n')
        md.append('| Dastur | ' + ' | '.join(TEST_NAMES) + ' |')
        md.append('|---' * (len(TEST_NAMES) + 1) + '|')
        S['word_mcnemar'] = {}
        for name in ('UzMorphAnalyser', 'uzmorph', 'uzbek_morph', 'NStemmer', 'UzbekStemmer'):
            cells = []
            for t in TEST_NAMES:
                b = [tools[name].get(x['raw'], x['w']) == x['stem'] for x in tests[t]]
                res = [mcnemar(r['tests'][t]['correct'], b) for r in word['main']]
                better = sum(1 for a_, b_, p in res if p < 0.05 and a_ > b_)
                worse = sum(1 for a_, b_, p in res if p < 0.05 and a_ < b_)
                S['word_mcnemar'][f'{name}|{t}'] = res
                cells.append(f'{better}/5' + (f' (past: {worse})' if worse else ''))
            md.append(f'| {name} | ' + ' | '.join(cells) + ' |')
        r0 = word['main'][0]
        md.append('\nTo\'g\'ri o\'zak nomzodlar to\'plamida (%): ' + ', '.join(f'{t} {num(r0["tests"][t]["coverage"])}' for t in TEST_NAMES)
                  + f'. Parametrlar: {r0["parameters"]}.{speed("M1")}\n')
        md.append('Suffikslar zanjiri jadvalida yo\'q bo\'linish (erkin nomzod) tanlangan so\'zlar ulushi (%): ' +
                  ', '.join(f'{t} {num(statistics.mean(r["tests"][t]["free_share"] for r in word["main"]))}' for t in TEST_NAMES) + '\n')

    # ablatsiyalar: UD so'zlari birgalikda (UT + TueCL + UzUDT), har bir urug'da McNemar
    if 'main' in word:
        ud = ['UT', 'TueCL', 'UzUDT']
        pooled = lambda r: [o for t in ud for o in r['tests'][t]['correct']]
        md.append('\nM1 variantlari UD so\'zlarida birgalikda (UT + TueCL + UzUDT; urug\'lar bo\'yicha o\'rtacha aniqlik va '
                  'McNemar: p < 0,05 bo\'lgan urug\'lar soni):\n')
        md.append('| Variant | Aniqlik, % | M1 ustun | M1 past |')
        md.append('|---|---|---|---|')
        S['word_ablation_pooled'] = {}
        for v, runs in word.items():
            acc = statistics.mean(100.0 * sum(pooled(r)) / len(pooled(r)) for r in runs)
            res = [mcnemar(pooled(m), pooled(r)) for m, r in zip(word['main'], runs)] if v != 'main' else []
            better = sum(1 for a_, b_, p in res if p < 0.05 and a_ > b_)
            worse = sum(1 for a_, b_, p in res if p < 0.05 and a_ < b_)
            S['word_ablation_pooled'][v] = {'accuracy': acc, 'mcnemar': res}
            md.append(f'| {titles[v]} | {num(acc)} | ' + ('— | — |' if v == 'main' else f'{better}/5 | {worse}/5 |'))

    # ---------- birgalikdagi kross-validatsiya (UT + TueCL)
    systems = {}
    for v in CONTEXT_VARIANTS:
        runs = [json.load(open(os.path.join(R, 'context_model', f'{v}_f{k}.json'), encoding='utf-8'))
                for k in range(5) if os.path.exists(os.path.join(R, 'context_model', f'{v}_f{k}.json'))]
        if len(runs) == 5:
            systems[f'M2: {v}'] = ({sid: p for r in runs for sid, p in r['pred'].items()}, runs)
    base_path = os.path.join(R, 'baselines', 'word_level_cv.json')
    if os.path.exists(base_path):
        for name, pred in json.load(open(base_path, encoding='utf-8')).items():
            systems[name] = (pred, None)
    for name in ('full', 'full_cd', 'gold_only', 'concat', 'no_cons', 'old_silver', 'ctx', 'morph'):
        p = os.path.join(GATED, f'{name}.json')
        if os.path.exists(p):
            systems[f'darvozali model: {name}'] = (json.load(open(p, encoding='utf-8')), None)
    for name in ('UzMorphAnalyser', 'uzmorph', 'uzbek_morph', 'NStemmer', 'UzbekStemmer'):
        if name in tools:
            pred = {sid: [(tools[name].get(t['raw'], normalize(t['form'])), None, None) for t in sents[sid]['tokens']]
                    for sid in cv_ids}
            systems[f'lemma: {name}'] = (pred, None)

    rows = {}
    for name, (pred, _) in systems.items():
        rr = []
        for sid in cv_ids:
            for t, p in zip(sents[sid]['tokens'], pred[sid]):
                r = score_token(t, tuple(p))
                r['unknown'] = normalize(t['form']) not in known[fold_of[sid]]
                r['src'], r['fold'] = sents[sid]['src'], fold_of[sid]
                rr.append(r)
        rows[name] = rr
    S['cv'] = {}
    md.append('\n## 2. Barcha tizimlar bir xil test gaplarida (UT + TueCL, 5 qismli kross-validatsiya)\n')
    md.append('| Tizim | Lemma | So\'z turkumi | To\'liq moslik | Faol moslik | Lemma va tavsif | UT: to\'liq moslik | TueCL: to\'liq moslik |')
    md.append('|---|---|---|---|---|---|---|---|')
    for name, rr in rows.items():
        m = summarise(rr)
        ut = summarise([r for r in rr if r['src'] == 'UT'])
        tc = summarise([r for r in rr if r['src'] == 'TueCL'])
        per_fold = [summarise([r for r in rr if r['fold'] == k]) for k in range(5)]
        m['fold_sd'] = {k: statistics.stdev([pf[k] for pf in per_fold]) for k in ('lemma', 'strict')
                        if per_fold[0].get(k) is not None}
        m['per_fold'] = [{k: pf.get(k) for k in ('lemma', 'upos', 'strict', 'active', 'full')} for pf in per_fold]
        m['UT'], m['TueCL'] = ut, tc
        S['cv'][name] = m
        md.append(f'| {NAMES.get(name, name)} | {num(m["lemma"])} | {num(m.get("upos"))} | {num(m.get("strict"))} | {num(m.get("active"))} | '
                  f'{num(m.get("full"))} | {num(ut.get("strict"))} | {num(tc.get("strict"))} |')
    n_tok = len(next(iter(rows.values())))
    n_cont = sum(r['content'] for r in next(iter(rows.values())))
    md.append(f'\nTokenlar: {n_tok}, lemma baholanadigan mustaqil so\'zlar: {n_cont}.\n')

    main_name = 'M2: gate'          # asosiy variant: adaptiv darvoza bilan
    if main_name in rows:
        md.append('\nMcNemar testi (M2 va boshqa tizimlar; “+” -- faqat M2 to\'g\'ri topgan tokenlar, “−” -- faqat boshqa tizim to\'g\'ri topganlari):\n')
        md.append('| Tizim | Lemma | So\'z turkumi | To\'liq moslik | Faol moslik | Lemma va tavsif |')
        md.append('|---|---|---|---|---|---|')
        S['cv_mcnemar'] = {}
        a = rows[main_name]
        for name, b in rows.items():
            if name == main_name:
                continue
            cells, res = [], {}
            for key in ('lemma', 'upos', 'strict', 'active', 'full'):
                if key not in b[0]:
                    cells.append('—')
                    continue
                aa = [r[key] for r in a if (key != 'lemma' or r['content'])]
                bb = [r[key] for r in b if (key != 'lemma' or r['content'])]
                n01, n10, p = mcnemar(aa, bb)
                res[key] = [n01, n10, p]
                cells.append(f'+{n01}/−{n10}, p={pval(p)}')
            S['cv_mcnemar'][name] = res
            md.append(f'| {NAMES.get(name, name)} | ' + ' | '.join(cells) + ' |')
        m = S['cv'][main_name]
        md.append(f'\nNotanish so\'zlar (o\'qitish gaplarida uchramagan): to\'liq moslik {num(m["strict_unknown"])}, '
                  f'lemma {num(m["lemma_unknown"])}; tanish so\'zlar: to\'liq moslik {num(m["strict_known"])}.\n')
        runs = systems[main_name][1]
        md.append(f'Nomzodlar: o\'rtacha {num(statistics.mean(r["mean_candidates"] for r in runs))} ta, '
                  f'to\'g\'ri tahlil nomzodlar orasida {num(statistics.mean(r["oracle"] for r in runs))}% (oracle). '
                  f'Parametrlar: {runs[0]["parameters"]}. O\'qitish: {num(statistics.mean(r["train_minutes"] for r in runs), 1)} daqiqa/qism.{speed("M2")}\n')
    if 'M2: gate' in systems:
        g_len, g_unk = collections.defaultdict(list), collections.defaultdict(list)
        for r in systems['M2: gate'][1]:
            for sid, gs in r['gates'].items():
                for t, gv in zip(sents[sid]['tokens'], gs):
                    n = len(t['form'])
                    g_len['1-4' if n <= 4 else '5-8' if n <= 8 else '9+'].append(gv)
                    g_unk['notanish' if normalize(t['form']) not in known[fold_of[sid]] else 'tanish'].append(gv)
        S['gate'] = {k: statistics.mean(v) for d in (g_len, g_unk) for k, v in d.items()}
        md.append('Darvoza (gate varianti), o\'rtacha qiymat: ' + ', '.join(f'{k} {num(v, 3)}' for k, v in S['gate'].items()) + '\n')

    # ---------- darvozali model: komponentlar (to'liq model va uning variantlari)
    if 'darvozali model: full' in rows:
        md.append('\nDarvozali model komponentlari (to\'liq model va variantlari; McNemar):\n')
        md.append('| Variant | To\'liq moslik | Faol moslik | So\'z turkumi | Lemma |')
        md.append('|---|---|---|---|---|')
        full = rows['darvozali model: full']
        S['gated_mcnemar'] = {}
        for name in ('full_cd', 'concat', 'ctx', 'morph', 'no_cons', 'old_silver', 'gold_only'):
            other = rows.get(f'darvozali model: {name}')
            if other is None:
                continue
            cells, res = [], {}
            for key in ('strict', 'active', 'upos', 'lemma'):
                n01, n10, p = mcnemar([r[key] for r in full if key != 'lemma' or r['content']],
                                      [r[key] for r in other if key != 'lemma' or r['content']])
                res[key] = [n01, n10, p]
                cells.append(f'+{n01}/−{n10}, p={pval(p)}')
            S['gated_mcnemar'][name] = res
            md.append(f'| {NAMES["darvozali model: " + name]} | ' + ' | '.join(cells) + ' |')
        md.append('\n“+” — faqat to\'liq model to\'g\'ri topgan tokenlar, “−” — faqat variant to\'g\'ri topganlari.\n')

    # ---------- UzUDT testi (lemma), qism modellari
    cv_runs = [json.load(open(p, encoding='utf-8')) for p in sorted(glob.glob(os.path.join(R, 'word_model', 'cv', 'fold*.json')))]
    if len(cv_runs) == 5:
        S['word_cv_extra'] = {t: mean_sd([r['tests'][t]['accuracy'] for r in cv_runs]) for t in cv_runs[0]['tests']}
        md.append('\nM1 (qismlar bo\'yicha o\'qitilgan) qo\'shimcha testlarda: ' +
                  ', '.join(f'{t} {num(m)} ± {num(sd)}' for t, (m, sd) in S['word_cv_extra'].items()) + '\n')

    json.dump(S, open(os.path.join(R, 'summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1,
              default=lambda o: list(o) if isinstance(o, tuple) else str(o))
    open(os.path.join(R, 'NATIJALAR.md'), 'w', encoding='utf-8').write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
