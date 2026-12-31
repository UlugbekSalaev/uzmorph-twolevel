"""Dissertatsiyadagi natija jadvallarini (3.1, 3.3-3.8, 3.12-3.15) natija fayllaridan qayta hisoblaydi va dissertatsiyada
yozilgan qiymatlar (expected/thesis_tables.json) bilan katakma-katak solishtiradi.

  python scripts/thesis_tables.py            results/ dagi saqlangan natijalar bo'yicha
Saqlangan modellarni qayta ishga tushirib tekshirish uchun: python verify.py
"""
import json
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from uzmorph_twolevel.data import load_treebanks, sentence_index
from uzmorph_twolevel.metrics import ATTRS, bundle
from uzmorph_twolevel.paths import RESULTS, GATED_RESULTS

EXPECTED = os.path.join(ROOT, 'expected', 'thesis_tables.json')
TESTS = ['UT', 'TueCL', 'UzUDT', 'UniMorph_noun', 'UniMorph_verb']
TEST_TITLES = ['UT', 'TueCL', 'UzUDT (test)', 'UniMorph, otlar', 'UniMorph, fe\'llar']
SEEDS = [17, 29, 43, 71, 97]
WORD_VARIANTS = {'main': 'Asosiy model', 'hard': 'Qat\'iy cheklov', 'no_lexicon': 'Lug\'at xususiyatlarisiz',
                 'no_cse_feats': 'Suffikslar zanjiri tasvirisiz', 'no_restore': 'Tiklashsiz',
                 'unconstrained': 'Suffikslar zanjiri cheklovisiz', 'synthetic_only': 'Faqat sintetik'}
CONTEXT_VARIANTS = {'gate': 'O\'qitiladigan darvoza (asosiy)', 'context': 'Faqat kontekstli tuzatish (g=1)',
                    'sum': 'Teng ulushli yig\'indi (g=1/2)', 'morph': 'Faqat morfologik tuzatish (g=0)',
                    'prior': 'O\'qitilmagan so\'z darajasidagi qaror', 'no_word_model': 'M1 modelsiz nomzodlar'}
GATED_VARIANTS = {'full': 'To\'liq model', 'full_cd': 'Cheklovli dekodlash bilan', 'concat': 'Darvoza o\'rniga konkatenatsiya',
                  'ctx': 'Faqat kontekstual tasvir', 'morph': 'Faqat morfologik tasvir', 'no_cons': 'Regulyarizatorsiz',
                  'old_silver': 'Dastlabki avtomatik annotatsiya bilan', 'gold_only': 'Faqat DE to\'plamda o\'qitilgan'}
TOOLS = ['UzMorphAnalyser', 'uzmorph', 'uzbek_morph', 'NStemmer', 'UzbekStemmer']
CATEGORIES = ['UPOS', 'Case', 'Number', 'Person', 'Tense', 'Mood', 'VerbForm', 'Voice', 'Polarity', 'Aspect', 'Poss',
              'PronType', 'NumType', 'Degree']
SUPERSCRIPT = str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹')


def num(x, digits=2):
    return f'{x:.{digits}f}'.replace('.', ',')


def mean_sd(xs):
    return f'{num(statistics.mean(xs))} ± {num(statistics.stdev(xs))}'


def p_value(p):
    if p >= 0.001:
        return num(p, 3)
    mantissa, exponent = f'{p:.0e}'.split('e')
    return f'{mantissa}·10' + str(int(exponent)).translate(SUPERSCRIPT)


def read(*parts):
    return json.load(open(os.path.join(RESULTS, *parts), encoding='utf-8'))


def compute():
    """{jadval: {'rows': [...], 'cols': [...], 'cells': [[matn, ...], ...]}}"""
    S = read('summary.json')
    sets = read('word_model', 'analysis.json')['sets']
    bound = read('word_model', 'bound_check.json')
    icr = read('context_model', 'consistency.json')['pooled_icr']
    runs = [read('word_model', 'independent', f'main_s{s}.json')['tests'] for s in SEEDS]
    word, cv = S['word_independent'], S['cv']
    short = lambda pair: f'{num(pair[0])} ± {num(pair[1])}'
    T = {}

    def table(name, rows, cols, cells):
        T[name] = {'rows': list(rows), 'cols': list(cols), 'cells': cells}

    table('3.1', TEST_TITLES, ['So\'zlar soni', 'O\'rtacha uzunlik', 'O\'rtacha |Omega(w)|', 'Eng katta |Omega(w)|', 'Qamrov, %'],
          [[str(sets[t]['n']), num(sets[t]['mean_word_length'], 1), num(sets[t]['mean_candidates']),
            str(sets[t]['max_candidates']), num(runs[0][t]['coverage'])] for t in TESTS])
    table('3.3', ['M1'] + TOOLS, TEST_TITLES[:3],
          [[short(word['main'][t]) for t in TESTS[:3]]] + [[num(word[n][t]) for t in TESTS[:3]] for n in TOOLS])
    table('3.4', WORD_VARIANTS.values(), TEST_TITLES, [[short(word[v][t]) for t in TESTS] for v in WORD_VARIANTS])
    rows = []
    for t in TESTS:
        q = [b for b in bound if b['test'] == t]
        rows.append([num(statistics.mean(b[k] for b in q)) for k in ('acc_free', 'acc_cse', 'rho')] +
                    [f'{sum(b["holds"] for b in q)}/5'])
    table('3.5', TEST_TITLES, ['Acc(Omega2)', 'Acc(Omega1)', 'Delta', 'Tengsizlik bajarilgan urug\'lar'], rows)
    metrics = {'lemma': 'Lemma', 'upos': 'So\'z turkumi', 'strict': 'To\'liq moslik', 'active': 'Faol moslik',
               'full': 'Lemma va tavsif', 'strict_unknown': 'To\'liq moslik (notanish so\'zlar)'}
    table('3.6', ['M2', 'M1+T+X', 'M1+T'], metrics.values(),
          [[num(cv[n][k]) for k in metrics] for n in ('M2: gate', 'word+memory', 'word')])
    table('3.7', CONTEXT_VARIANTS.values(), list(metrics.values())[:5] + ['p (to\'liq moslik)'],
          [[num(cv[f'M2: {v}'][k]) for k in list(metrics)[:5]] +
           ['—' if v == 'gate' else p_value(S['cv_mcnemar'][f'M2: {v}']['strict'][2])] for v in CONTEXT_VARIANTS])
    table('3.8', GATED_VARIANTS.values(), ['To\'liq moslik', 'Faol moslik', 'ICR', 'p (to\'liq moslik)'],
          [[num(cv[f'darvozali model: {v}']['strict']), num(cv[f'darvozali model: {v}']['active']),
            num(icr[f'darvozali model: {v}']), '—' if v == 'full' else p_value(S['gated_mcnemar'][v]['strict'][2])]
           for v in GATED_VARIANTS])
    table('3.12', CATEGORIES, ['M2', 'M1+T+X', 'Darvozali model'], by_category())
    lines = [('M2: to\'liq moslik', 'M2: gate', 'strict'), ('M2: lemma aniqligi', 'M2: gate', 'lemma'),
             ('M2 (g=1): to\'liq moslik', 'M2: context', 'strict'), ('M1+T+X: to\'liq moslik', 'word+memory', 'strict'),
             ('Darvozali model: to\'liq moslik', 'darvozali model: full', 'strict'),
             ('Darvozali model, cheklovli dekodlash: to\'liq moslik', 'darvozali model: full_cd', 'strict')]
    rows = [[f[k] for f in cv[n]['per_fold']] for _, n, k in lines]
    table('3.13', [x[0] for x in lines], [f'{k}-qism' for k in range(1, 6)] + ['O\'rtacha ± st. chetlanish'],
          [[num(x) for x in r] + [mean_sd(r)] for r in rows])
    table('3.14', SEEDS, TEST_TITLES, [[num(r[t]['accuracy']) for t in TESTS] for r in runs])
    table('3.15', ['Qamrov, %', 'Erkin nomzod tanlangan so\'zlar, %', 'Lemmasi lug\'atda yo\'q so\'zlar soni', 'Aniqlik, %'],
          TEST_TITLES, [[num(runs[0][t]['coverage']) for t in TESTS],
                        [num(statistics.mean(r[t]['free_share'] for r in runs)) for t in TESTS],
                        [str(runs[0][t]['n_oov']) for t in TESTS],
                        [num(statistics.mean(r[t]['accuracy_oov'] for r in runs)) for t in TESTS]])
    return T


def by_category():
    """Har bir kategoriya bo'yicha aniqlik: M2 (gate), M1+T+X va darvozali model (full)."""
    sents = sentence_index(load_treebanks())
    systems = [{i: p for k in range(5) for i, p in read('context_model', f'gate_f{k}.json')['pred'].items()},
               read('baselines', 'word_level_cv.json')['word+memory'],
               json.load(open(os.path.join(GATED_RESULTS, 'full.json'), encoding='utf-8'))]
    columns = []
    for pred in systems:
        ok, n = [0] * (1 + len(ATTRS)), 0
        for sid, tokens in pred.items():
            for gold, p in zip(sents[sid]['tokens'], tokens):
                n += 1
                for k, (a, b) in enumerate(zip(bundle(gold['upos'], gold['feats']), bundle(p[1], p[2]))):
                    ok[k] += a == b
        columns.append([num(100 * ok[0 if c == 'UPOS' else 1 + list(ATTRS).index(c)] / n) for c in CATEGORIES])
    return [list(r) for r in zip(*columns)]


def compare(tables, expected):
    """[(jadval, qator, ustun, dissertatsiyada, hisoblangan)] -- faqat farqlar; va jami kataklar soni."""
    wrong, total = [], 0
    for name, e in expected.items():
        for i, row in enumerate(e['cells']):
            for j, value in enumerate(row):
                total += 1
                got = tables[name]['cells'][i][j]
                if got != value:
                    wrong.append((name, tables[name]['rows'][i], tables[name]['cols'][j], value, got))
    return wrong, total


def markdown(tables, expected):
    """Barcha jadvallar; dissertatsiyadagidan farq qilgan katakda ikkala qiymat ham ko'rsatiladi."""
    out = ['# Dissertatsiya jadvallari: saqlangan modellardan qayta hisoblangan qiymatlar\n']
    for name, t in tables.items():
        e = expected.get(name, {})
        out += [f'\n**{name}-jadval.** {e.get("title", "")}\n', '| | ' + ' | '.join(map(str, t['cols'])) + ' |',
                '|---' * (len(t['cols']) + 1) + '|']
        for i, (label, row) in enumerate(zip(t['rows'], t['cells'])):
            cells = [v if not e or e['cells'][i][j] == v else f'**{v}** (dissertatsiyada {e["cells"][i][j]})'
                     for j, v in enumerate(row)]
            out.append(f'| {label} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(out) + '\n'


def report(tables, expected, show=print):
    """Jadvallar bo'yicha qisqa xulosa; True -- hamma katak mos."""
    wrong, total = compare(tables, expected)
    for name, e in expected.items():
        n = sum(len(r) for r in e['cells'])
        bad = [w for w in wrong if w[0] == name]
        show(f'  {name + "-jadval":12s} {n - len(bad):3d} / {n:3d} qiymat mos' + ('' if not bad else '   <-- FARQ'))
        for _, row, col, value, got in bad:
            show(f'      {row} | {col}: dissertatsiyada {value}, hisoblandi {got}')
    show(f'\n  JAMI: {total - len(wrong)} / {total} qiymat dissertatsiyadagi bilan bir xil')
    return not wrong


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    ok = report(compute(), json.load(open(EXPECTED, encoding='utf-8')))
    sys.exit(0 if ok else 1)
