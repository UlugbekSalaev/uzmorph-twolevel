"""Taqqoslash uchun tizimlar: mavjud dasturlar (PyPI), NStemmer va eng ko'p uchraydigan tahlil (MFT)."""
import collections
import os

import numpy as np

from .text import normalize, strip_infinitive

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')


def as_stem(lemma):
    return strip_infinitive(normalize(lemma or ''))


def author_tools():
    """{nom: funksiya(asl so'zshakl) -> lemma}; pip paketlari: UzMorphAnalyser, uzmorph, uzbek_morph, UzbekStemmer."""
    from UzMorphAnalyser import UzMorphAnalyser
    from uzmorph import UzMorph
    import uzbek_morph
    from UzbekStemmer.UzbekStemmer import UzStemmer
    uma, uzm = UzMorphAnalyser(), UzMorph()

    def uzmorph_lemma(form):
        res = uzm.analyze(form)
        if not res:
            return normalize(form)
        best = sorted(res, key=lambda d: -(d.get('ball') or 0))[0]
        return as_stem(best.get('lemma') or best.get('stem'))

    def uzbek_morph_lemma(form):
        res = uzbek_morph.analyze(form, print_result=False)
        return as_stem(res[0]['lemma']) if res else normalize(form)

    return {
        'UzMorphAnalyser': lambda form: as_stem(uma.lemmatize(form)),
        'uzmorph': uzmorph_lemma,
        'uzbek_morph': uzbek_morph_lemma,
        'UzbekStemmer': lambda form: normalize(UzStemmer(normalize(form))),
    }


class NStemmer:
    """NStemmer modeli (UBMK 2025) daftardagi ko'rinishida: bir qatlamli sigmoid tarmoq,
    25 x 28 one-hot kirish -> o'zak matritsasi, delta qoidasi, har bir so'z uchun ichki sikl (MSE < 0,01 yoki 100 takror),
    10 davr, fayldagi tartib. Bir xil kirishning faqat faol satrlari o'zgaradi (hisob sonli jihatdan bir xil)."""
    CHARS = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v',
             'x', 'y', 'z', 'c', '‘', 'ʼ']
    L = 25

    def __init__(self, seed=0, lr=0.1, max_iter=100, err=0.01):
        self.C = len(self.CHARS)
        self.index = {}
        for i, ch in enumerate(self.CHARS):
            self.index.setdefault(ch, i)
        D = self.L * self.C
        rng = np.random.RandomState(seed)
        self.W, self.b = rng.rand(D, D), rng.rand(D)
        self.lr, self.max_iter, self.err = lr, max_iter, err

    def active(self, word):
        return np.array([i * self.C + self.index[ch] for i, ch in enumerate(word[:self.L])], dtype=np.int64)

    def output(self, a):
        return 1.0 / (1.0 + np.exp(-(self.W[a].sum(0) + self.b)))

    def train_word(self, a, target):
        out = self.output(a)
        mse, it = 0.5 * np.sum((target - out) ** 2), 0
        while not (abs(mse) < self.err or it > self.max_iter):
            delta = self.lr * (target - out) * out * (1 - out)
            self.W[a] += delta
            self.b += delta
            out = self.output(a)
            mse = 0.5 * np.sum((target - out) ** 2)
            it += 1

    def fit(self, epochs=10, log=print):
        rows = []
        for line in open(os.path.join(DATA, 'nstemmer', 'output.txt'), encoding='utf-8'):
            line = line.rstrip('\n')
            if '/' not in line:
                continue
            stem, affix = line.split('/', 1)
            if all(ch in self.index for ch in stem + affix):
                rows.append((self.active(stem + affix), stem))
        data = []
        for a, stem in rows:
            t = np.zeros(self.L * self.C)
            t[self.active(stem)] = 1.0
            data.append((a, t))
        for epoch in range(epochs):
            for a, t in data:
                self.train_word(a, t)
            log(f'NStemmer: davr {epoch + 1}')
        return self

    @staticmethod
    def to_alphabet(w):
        return w.replace("o'", 'o‘').replace("g'", 'g‘').replace("'", 'ʼ')

    @staticmethod
    def from_alphabet(w):
        return w.replace('‘', "'").replace('ʼ', "'")

    def stem(self, w, prefix=False):
        """prefix=False -- asl dekodlash (0,5 chegara); prefix=True -- so'zning prefiksi bo'lgan o'zak tanlanadi."""
        x = self.to_alphabet(w)
        if not x or not all(ch in self.index for ch in x):
            return w
        m = self.output(self.active(x)).reshape(self.L, self.C)
        if not prefix:
            return self.from_alphabet(''.join(self.CHARS[int(row.argmax())] for row in m if row.max() > 0.5))
        n = min(len(x), self.L)
        keep = np.log(np.array([m[i, self.index[x[i]]] for i in range(n)]) + 1e-9)
        stop = np.log(1 - m[:n].max(1) + 1e-9)
        cum_keep = np.concatenate([[0.0], np.cumsum(keep)])
        cum_stop = np.concatenate([[0.0], np.cumsum(stop[::-1])])[::-1]
        k = 1 + int(np.argmax([cum_keep[k] + cum_stop[k] for k in range(1, n + 1)]))
        return self.from_alphabet(x[:k])


class MostFrequent:
    """Eng ko'p uchraydigan tahlil: so'zshakl o'qitishda uchragan bo'lsa uning eng ko'p tahlili,
    aks holda so'z oxiridagi 4..1 harf bo'yicha eng ko'p turkum va belgilar, lemma = so'zshakl."""

    def __init__(self, train_sentences):
        self.memory = collections.defaultdict(collections.Counter)
        self.suffix = collections.defaultdict(collections.Counter)
        self.overall = collections.Counter()
        for s in train_sentences:
            for t in s['tokens']:
                w = normalize(t['form'])
                self.memory[w][(normalize(t['lemma']), t['upos'], t['feats'])] += 1
                for j in range(1, 5):
                    if len(w) > j:
                        self.suffix[w[-j:]][(t['upos'], t['feats'])] += 1
                self.overall[(t['upos'], t['feats'])] += 1

    def analyse(self, forms):
        out = []
        for f in forms:
            w = normalize(f)
            if w in self.memory:
                out.append(self.memory[w].most_common(1)[0][0])
                continue
            for j in range(4, 0, -1):
                if len(w) > j and w[-j:] in self.suffix:
                    upos, feats = self.suffix[w[-j:]].most_common(1)[0][0]
                    break
            else:
                upos, feats = self.overall.most_common(1)[0][0]
            out.append((w, upos, feats))
        return out
