"""Common evaluation for every system (Model 1, Model 2, baselines) on the same tokens.

Analysis of a token = (lemma, UPOS, 13 features). Features (UT/TueCL conventions):"""
import collections, math, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from uzmorph_twolevel.text import normalize as norm, is_word as ok_word

ATTRS = ['Case', 'Number', 'Person', 'Tense', 'Mood', 'VerbForm', 'Voice', 'Polarity', 'Aspect', 'Poss', 'PronType',
         'NumType', 'Degree']
CORE = ['Case', 'Number', 'Person', 'Tense', 'Mood', 'VerbForm', 'Polarity']
CONTENT = ('NOUN', 'PROPN', 'ADJ', 'VERB')
NONE = '<NONE>'


def feats_dict(s):
    d = {}
    if s and s != '_':
        for kv in s.split('|'):
            if '=' in kv:
                k, v = kv.split('=', 1)
                if k in ATTRS:
                    d[k] = v
    return d


def bundle(upos, feats):
    d = feats_dict(feats)
    return (upos,) + tuple(d.get(a, NONE) for a in ATTRS)


def gold_lemma(t):
    lem = norm(t['lemma'])
    if t['upos'] in ('VERB', 'AUX') and lem.endswith(('moq', 'mak')) and len(lem) > 4:
        lem = lem[:-3]
    return lem


def is_content(t):
    return t['upos'] in CONTENT and ok_word(norm(t['form'])) and ok_word(gold_lemma(t))


def token_scores(gold_t, pred):
    """pred = (lemma, upos, feats or None).  feats None -> system gives no features (lemma-only systems)"""
    lem, up, fe = pred
    r = {'lemma': norm(lem or '') == gold_lemma(gold_t)}
    if up is None:
        return r
    g = bundle(gold_t['upos'], gold_t['feats'])
    p = bundle(up, fe if fe is not None else '_')
    r['upos'] = g[0] == p[0]
    for i, a in enumerate(ATTRS, 1):
        r[a] = g[i] == p[i]
    r['strict'] = g == p
    r['active'] = g[0] == p[0] and all(g[i] == p[i] for i in range(1, len(g)) if g[i] != NONE)
    r['core'] = g[0] == p[0] and all(g[1 + ATTRS.index(a)] == p[1 + ATTRS.index(a)] for a in CORE)
    r['full'] = r['strict'] and r['lemma']
    r['_g'], r['_p'] = g, p
    return r


def macro_f1(pairs, attr_index):
    """Macro-F1 over the gold-positive classes of one attribute (pairs: list of (gold_bundle, pred_bundle))"""
    tp, fp, fn = collections.Counter(), collections.Counter(), collections.Counter()
    for g, p in pairs:
        gv, pv = g[attr_index], p[attr_index]
        if gv == pv:
            if gv != NONE:
                tp[gv] += 1
        else:
            if pv != NONE:
                fp[pv] += 1
            if gv != NONE:
                fn[gv] += 1
    classes = [c for c in set(tp) | set(fn)]
    if not classes:
        return None
    f = []
    for c in classes:
        p = tp[c] / (tp[c] + fp[c]) if tp[c] + fp[c] else 0.0
        r = tp[c] / (tp[c] + fn[c]) if tp[c] + fn[c] else 0.0
        f.append(2 * p * r / (p + r) if p + r else 0.0)
    return 100.0 * sum(f) / len(f)


def summarise(rows):
    """rows: list of dicts from token_scores (+ 'content', 'oov' flags) -> metric dict (percent)"""
    out = {}
    pct = lambda xs: 100.0 * sum(xs) / len(xs) if xs else None
    cont = [r for r in rows if r['content']]
    out['n_tokens'], out['n_content'] = len(rows), len(cont)
    out['lemma_content'] = pct([r['lemma'] for r in cont])
    out['lemma_all'] = pct([r['lemma'] for r in rows])
    if rows and 'upos' in rows[0]:
        for key in ['upos', 'strict', 'active', 'core', 'full'] + ATTRS:
            out[key] = pct([r[key] for r in rows])
            out[key + '_content'] = pct([r[key] for r in cont])
        pairs = [(r['_g'], r['_p']) for r in rows]
        out['macro_f1'] = {a: macro_f1(pairs, i) for i, a in enumerate(['UPOS'] + ATTRS)}
        oov = [r for r in rows if r.get('oov')]
        seen = [r for r in rows if not r.get('oov')]
        out['strict_oov'], out['strict_seen'] = pct([r['strict'] for r in oov]), pct([r['strict'] for r in seen])
    oovc = [r for r in cont if r.get('oov')]
    out['lemma_content_oov'] = pct([r['lemma'] for r in oovc])
    out['n_content_oov'] = len(oovc)
    return out


def mcnemar(a, b):
    """exact two-sided McNemar test on paired 0/1 outcomes"""
    n01 = sum(1 for x, y in zip(a, b) if x and not y)
    n10 = sum(1 for x, y in zip(a, b) if y and not x)
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    k = min(n01, n10)
    return n01, n10, min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
