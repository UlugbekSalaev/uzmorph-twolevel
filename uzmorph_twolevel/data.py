"""Ma'lumotlar to'plamlari: UD treebanklar, kross-validatsiya qismlari, UniMorph.

Etalon (qo'lda annotatsiya qilingan real gaplar):
  UT test (500 gap) va TueCL test (148 gap) -- 5 qismli kross-validatsiya;
  UzUDT train (483) -- faqat lemma o'qitish uchun; UzUDT test (201) -- qo'shimcha lemma testi.
"""
import json
import os
import random

from .text import read_conllu, normalize, is_word, strip_infinitive

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
UD_FILES = {
    'UT': 'uz_ut-ud-test.conllu',
    'TueCL': 'uz_tuecl-ud-test.conllu',
    'UzUDT_train': 'uz_uzudt-ud-train.conllu',
    'UzUDT_test': 'uz_uzudt-ud-test.conllu',
}
FOLD_SEEDS = [17, 29, 43, 71, 97]
CONTENT_UPOS = ('NOUN', 'PROPN', 'ADJ', 'VERB')


def load_treebanks():
    """{nom: [{'id': 'UT:0', 'src': 'UT', 'tokens': [...]}, ...]}"""
    banks = {}
    for name, fname in UD_FILES.items():
        sents = read_conllu(os.path.join(DATA, 'ud', fname))
        banks[name] = [{'id': f'{name}:{i}', 'src': name, 'tokens': toks} for i, toks in enumerate(sents)]
    return banks


def make_folds(banks, seed=2026):
    """UT va TueCL gaplarini 5 qismga bo'ladi (har bir treebank alohida aralashtiriladi).
    k-qism uchun: test = k-qism, qolgan gaplarning 10 foizi dev, qolgani train."""
    parts = [[] for _ in range(5)]
    for src in ('UT', 'TueCL'):
        ids = [s['id'] for s in banks[src]]
        random.Random(seed).shuffle(ids)
        for i, sid in enumerate(ids):
            parts[i % 5].append(sid)
    folds = []
    for k in range(5):
        rest = [sid for j in range(5) if j != k for sid in parts[j]]
        random.Random(FOLD_SEEDS[k]).shuffle(rest)
        n_dev = len(rest) // 10
        folds.append({'fold': k, 'seed': FOLD_SEEDS[k], 'test': sorted(parts[k]),
                      'dev': sorted(rest[:n_dev]), 'train': sorted(rest[n_dev:])})
    return folds


def load_folds():
    path = os.path.join(DATA, 'splits.json')
    if not os.path.exists(path):
        raise FileNotFoundError('avval scripts/build_data.py ni ishga tushiring')
    return json.load(open(path, encoding='utf-8'))


def sentence_index(banks):
    return {s['id']: s for sents in banks.values() for s in sents}


def gold_lemma(token):
    lemma = normalize(token['lemma'])
    return strip_infinitive(lemma) if token['upos'] in ('VERB', 'AUX') else lemma


def is_content(token):
    """Lemma baholanadigan mustaqil so'z: ot, atoqli ot, sifat, fe'l."""
    return (token['upos'] in CONTENT_UPOS and is_word(normalize(token['form']))
            and is_word(gold_lemma(token)))


def word_items(sentences):
    """So'z darajasidagi o'qitish/baholash uchun mustaqil so'zlar ro'yxati."""
    items = []
    for s in sentences:
        for t in s['tokens']:
            if is_content(t):
                items.append({'raw': t['raw'], 'w': normalize(t['form']), 'stem': gold_lemma(t), 'upos': t['upos']})
    return items


def unimorph_items():
    """UniMorph (o'zbek): otlar va fe'llar; fe'l lemmasidan -moq olib tashlanadi."""
    out = {'UniMorph_noun': [], 'UniMorph_verb': []}
    for fname, kind in (('uzb.txt', 'NOUN'), ('uzb_verbs.txt', 'VERB')):
        for line in open(os.path.join(DATA, 'unimorph', fname), encoding='utf-8'):
            p = line.rstrip('\n').split('\t')
            if len(p) < 3 or ' ' in p[0] or ' ' in p[1]:
                continue
            w, lemma = normalize(p[1]), normalize(p[0])
            if kind == 'VERB':
                lemma = strip_infinitive(lemma)
            if is_word(w) and is_word(lemma):
                key = 'UniMorph_noun' if kind == 'NOUN' else 'UniMorph_verb'
                out[key].append({'raw': p[1], 'w': w, 'stem': lemma, 'upos': kind})
    return out


def independent_tests(banks=None):
    """So'z darajasidagi modelning mustaqil test to'plamlari (modelni o'qitishda ishlatilmaydi)."""
    banks = banks or load_treebanks()
    tests = {'UT': word_items(banks['UT']), 'TueCL': word_items(banks['TueCL']),
             'UzUDT': word_items(banks['UzUDT_test'])}
    tests.update(unimorph_items())
    return tests
