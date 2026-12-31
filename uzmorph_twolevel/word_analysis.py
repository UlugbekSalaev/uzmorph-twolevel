"""So'z darajasidagi to'liq tahlil (lemma + so'z turkumi + UD belgilari).

M1 so'zni o'zak va qo'shimchaga ajratadi. Qo'shimchaning UD belgilari o'qitish gaplaridan olinadi:
  P(UPOS, belgilar | qo'shimcha, o'zakning lug'atdagi turkumi), topilmasa qo'shimchaning qisqaroq oxiri.
So'zshakl xotirasi -- o'qitish gaplarida uchragan so'zshakllarning tahlillari.
Bu sinf M2 uchun har bir so'zning nomzod tahlillarini ham beradi.
"""
import collections
import math
import re

from .metrics import bundle
from .text import normalize, is_word, strip_infinitive

LEXICON_TO_UPOS = {'NOUN': 'NOUN', 'ADJ': 'ADJ', 'VERB': 'VERB', 'PRN': 'PRON', 'ADV': 'ADV', 'AUX': 'AUX',
                   'MOD': 'ADJ', 'INTJ': 'INTJ', 'NUM': 'NUM', 'CNJ': 'CCONJ', 'IMIT': 'ADV', 'PRT': 'PART',
                   'ADP': 'ADP', 'PPN': 'PROPN'}
PUNCT = re.compile(r"^[\W_]+$")
NUMBER = re.compile(r"^[0-9][0-9.,:/%-]*\w*$")
N_PHI = 9


def lemma_for(stem, upos):
    return strip_infinitive(stem) if upos in ('VERB', 'AUX') else stem


class WordAnalyser:
    def __init__(self, word_model, train_sentences, use_word_model=True):
        """word_model -- M1 (WordModel); use_word_model=False -- ablatsiya: so'z bo'linmaydi,
        jadval so'zning oxirgi harflari bo'yicha tuziladi, lemma = so'zshakl."""
        self.word_model = word_model
        self.use_word_model = use_word_model
        self.table = collections.defaultdict(collections.Counter)
        self.memory = collections.defaultdict(collections.Counter)
        words = [normalize(t['form']) for s in train_sentences for t in s['tokens']]
        splits = self.split([w for w in words if is_word(w)])
        for s in train_sentences:
            for t in s['tokens']:
                w = normalize(t['form'])
                self.memory[w][(normalize(t['lemma']), t['upos'], t['feats'])] += 1
                if is_word(w):
                    k, stem = splits[w]
                    for key in self.keys(w, k, stem):
                        self.table[key][(t['upos'], t['feats'])] += 1

    def split(self, words):
        """{so'z: (kesish nuqtasi, o'zak)}"""
        if not self.use_word_model:
            return {w: (len(w), w) for w in words}
        return {w: (a[0], a[3]) for w, a in self.word_model.analyse(words).items()}

    def lexicon_pos(self, stem):
        pos = self.word_model.gen.lexicon_pos(stem)
        return '|'.join(sorted({LEXICON_TO_UPOS.get(p, 'NOUN') for p in pos})) if pos else 'OOV'

    def keys(self, w, k, stem):
        """Jadval kalitlari: aniqdan umumiyga (qo'shimcha + turkum, qo'shimcha, qo'shimcha oxiri, ..., umumiy)."""
        if not self.use_word_model:
            return [('R', w[-j:]) for j in range(min(len(w) - 1, 6), 0, -1)] + [('G',)]
        ending, lp = w[k:], self.lexicon_pos(stem)
        out = [('E', ending, lp), ('E', ending)]
        for j in range(min(len(ending), 6) - 1, 0, -1):
            out += [('R', ending[-j:], lp), ('R', ending[-j:])]
        return out + [('L', lp), ('G',)]

    def lookup(self, w, k, stem):
        for key in self.keys(w, k, stem):
            if self.table.get(key):
                return self.table[key].most_common(1)[0][0]
        return 'NOUN', 'Case=Nom|Number=Sing'

    def analyse(self, forms, use_memory=False):
        """Gapdagi har bir so'z uchun eng ehtimolli tahlil (kontekstsiz)."""
        ws = [normalize(f) for f in forms]
        splits = self.split([w for w in ws if is_word(w)])
        out = []
        for i, (f, w) in enumerate(zip(forms, ws)):
            capital = i > 0 and f[:1].isupper()
            if use_memory and w in self.memory:
                lemma, upos, feats = self.memory[w].most_common(1)[0][0]
                if upos == 'PROPN' or not capital:
                    out.append((lemma, upos, feats))
                    continue
            if not is_word(w):
                if PUNCT.match(f):
                    out.append((w, 'PUNCT', '_'))
                elif NUMBER.match(f):
                    out.append((w, 'NUM', 'NumType=Card'))
                elif use_memory:
                    out.append(self.memory[w].most_common(1)[0][0] if w in self.memory else (w, 'NOUN', 'Case=Nom|Number=Sing'))
                else:
                    out.append((w, 'X', '_'))
                continue
            k, stem = splits[w]
            upos, feats = self.lookup(w, k, stem)
            if upos == 'NOUN' and capital:
                upos = 'PROPN'
            out.append((lemma_for(stem, upos), upos, feats))
        return out

    def candidates(self, forms):
        """M2 uchun: har bir so'zning nomzod tahlillari [(bundle, lemma, phi), ...].
        phi -- so'z darajasidagi dalillar: xotiradagi nisbiy chastota, log soni, o'rni, xotiradanmi;
        jadvaldagi nisbiy chastota, o'rni, jadvaldanmi; so'z tanishmi; jadval kalitining umumiylik darajasi."""
        ws = [normalize(f) for f in forms]
        splits = self.split([w for w in ws if is_word(w)])
        result = []
        for i, (f, w) in enumerate(zip(forms, ws)):
            cands = collections.OrderedDict()           # bundle -> [lemma, phi]
            mem = self.memory.get(w)
            known = 1.0 if mem else 0.0
            if mem:
                total = sum(mem.values())
                for rank, ((lemma, upos, feats), n) in enumerate(mem.most_common()):
                    b = bundle(upos, feats)
                    if b not in cands:
                        cands[b] = [lemma, [n / total, math.log1p(n), 1.0 / (rank + 1), 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]]
            if not is_word(w):
                if PUNCT.match(f):
                    b = bundle('PUNCT', '_')
                elif NUMBER.match(f):
                    b = bundle('NUM', 'NumType=Card')
                else:
                    b = bundle('X', '_')
                if b not in cands:
                    cands[b] = [w, [0, 0, 0, 0, 1.0, 0, 0, known, 0]]
            else:
                k, stem = splits[w]
                for level, key in enumerate(self.keys(w, k, stem)):
                    counts = self.table.get(key)
                    if not counts:
                        continue
                    total = sum(counts.values())
                    for rank, ((upos, feats), n) in enumerate(counts.most_common(5)):
                        b = bundle(upos, feats)
                        lemma = lemma_for(stem, upos)
                        if upos == 'NOUN' and i > 0 and f[:1].isupper():
                            b = ('PROPN',) + b[1:]
                        if b in cands:
                            cands[b][1][4] = n / total
                            cands[b][1][5] = 1.0 / (rank + 1)
                            cands[b][1][6] = 1.0
                        else:
                            cands[b] = [lemma, [0, 0, 0, 0, n / total, 1.0 / (rank + 1), 1.0, known, level / 10.0]]
                    if len(cands) >= 3:
                        break
            if not cands:
                cands[bundle('NOUN', 'Case=Nom|Number=Sing')] = [w, [0.0] * N_PHI]
            result.append([(b, lemma, phi) for b, (lemma, phi) in cands.items()])
        return result
