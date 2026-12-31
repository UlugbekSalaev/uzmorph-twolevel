"""Barcha tizimlar uchun yagona baholash.

Token tahlili = (lemma, so'z turkumi, 13 ta grammatik belgi). Ko'rsatkichlar:
  lemma        -- mustaqil so'zlarda lemma to'liq mosligi;
  upos         -- so'z turkumi;
  strict (EM)  -- so'z turkumi va 13 belgining hammasi (belgi yo'qligi ham) to'g'ri;
  active (EM)  -- so'z turkumi va etalonda mavjud belgilar to'g'ri;
  full         -- lemma ham, strict ham to'g'ri.
"""
import collections
import math

from .data import gold_lemma, is_content
from .text import normalize

ATTRS = ['Case', 'Number', 'Person', 'Tense', 'Mood', 'VerbForm', 'Voice', 'Polarity', 'Aspect', 'Poss', 'PronType',
         'NumType', 'Degree']
NONE = '<NONE>'


def parse_feats(s):
    d = {}
    if s and s != '_':
        for kv in s.split('|'):
            if '=' in kv:
                k, v = kv.split('=', 1)
                if k in ATTRS:
                    d[k] = v
    return d


def bundle(upos, feats):
    """Tahlil -> (UPOS, Case, Number, ...) kortej; yo'q belgi <NONE>."""
    d = parse_feats(feats)
    return (upos,) + tuple(d.get(a, NONE) for a in ATTRS)


def feats_string(b):
    return '|'.join(f'{a}={v}' for a, v in zip(ATTRS, b[1:]) if v != NONE) or '_'


def score_token(token, pred):
    """pred = (lemma, upos, feats); upos None bo'lsa tizim faqat lemma beradi."""
    lemma, upos, feats = pred
    r = {'lemma': normalize(lemma or '') == gold_lemma(token), 'content': is_content(token)}
    if upos is None:
        return r
    g, p = bundle(token['upos'], token['feats']), bundle(upos, feats)
    r['upos'] = g[0] == p[0]
    for i, a in enumerate(ATTRS, 1):
        r[a] = g[i] == p[i]
    r['strict'] = g == p
    r['active'] = g[0] == p[0] and all(g[i] == p[i] for i in range(1, len(g)) if g[i] != NONE)
    r['full'] = r['strict'] and r['lemma']
    r['gold'], r['pred'] = g, p
    return r


def macro_f1(rows, index):
    tp, fp, fn = collections.Counter(), collections.Counter(), collections.Counter()
    for r in rows:
        gv, pv = r['gold'][index], r['pred'][index]
        if gv == pv:
            if gv != NONE:
                tp[gv] += 1
        else:
            if pv != NONE:
                fp[pv] += 1
            if gv != NONE:
                fn[gv] += 1
    classes = set(tp) | set(fn)
    if not classes:
        return None
    scores = []
    for c in classes:
        p = tp[c] / (tp[c] + fp[c]) if tp[c] + fp[c] else 0.0
        q = tp[c] / (tp[c] + fn[c]) if tp[c] + fn[c] else 0.0
        scores.append(2 * p * q / (p + q) if p + q else 0.0)
    return 100.0 * sum(scores) / len(scores)


def percent(xs):
    return 100.0 * sum(xs) / len(xs) if xs else None


def summarise(rows):
    content = [r for r in rows if r['content']]
    out = {'tokens': len(rows), 'content_tokens': len(content), 'lemma': percent([r['lemma'] for r in content])}
    if rows and 'upos' in rows[0]:
        for key in ['upos', 'strict', 'active', 'full'] + ATTRS:
            out[key] = percent([r[key] for r in rows])
        out['macro_f1'] = {a: macro_f1(rows, i) for i, a in enumerate(['UPOS'] + ATTRS)}
        out['strict_unknown'] = percent([r['strict'] for r in rows if r.get('unknown')])
        out['strict_known'] = percent([r['strict'] for r in rows if not r.get('unknown')])
    out['lemma_unknown'] = percent([r['lemma'] for r in content if r.get('unknown')])
    return out


def mcnemar(a, b):
    """Juftlangan natijalar uchun aniq ikki tomonlama McNemar testi: (faqat a to'g'ri, faqat b to'g'ri, p)."""
    n01 = sum(1 for x, y in zip(a, b) if x and not y)
    n10 = sum(1 for x, y in zip(a, b) if y and not x)
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    k = min(n01, n10)
    return n01, n10, min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
