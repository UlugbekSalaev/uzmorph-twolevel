"""Suffikslar zanjirlari jadvali (CSE, complete set of endings) va so'zning nomzod tahlillarini hosil qilish.

So'z w uchun nomzodlar to'plami Omega(w) quyidagi (k, e, rho, r) to'rtliklardan iborat:
  k   -- kesish nuqtasi: w[:k] o'zak, w[k:] qo'shimcha;
  e   -- CSE yozuvi (yoki qo'shimchasiz holat ZERO); w[k:] e ning allomorf qoidalari bo'yicha
         o'zakdan keyingi ko'rinishi bo'lishi shart;
  rho -- o'zakni tiklash: 0 yo'q, 1 g->k, 2 g'->q (unli oldida jarangli bo'lish), 3 unli tushishi
         (burni -> burun);
  r   -- tiklangan (lug'atdagi) o'zak.
Bu qism deterministik: neyron tarmoq (word_model.py) faqat nomzodlarni baholaydi.
"""
import csv
import functools
import itertools
import os

from .text import normalize, is_word

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'cse')
CSE_FILE = os.path.join(DATA, 'affixes.csv')
LEXICON_FILE = os.path.join(DATA, 'root.csv')

VOWELS = set('aeiou')
# allomorf belgilari (2.2.2-band): har biri qaysi harflar bilan almashishi mumkin
ALLOMORPHS = {'G': ['g', 'k', 'q'], 'K': ['g', 'k'], 'Y': ['a', 'y'], 'T': ['t', 'd'],
              'Q': ['g', "g'", 'k', 'q'], 'S': ['s', 'y'], 'A': ['a', 'i']}
LEXICAL = set('TAQK')      # tanlovi o'zakning o'ziga bog'liq (qoida bilan aniqlanmaydi)

# CSE jadvalidagi grammatik belgilar
CATEGORIES = {
    'pos':        ['NOUN', 'VERB', 'ADJ', 'NUM', 'PRN', 'ADV'],
    'tense':      ['Past', 'Present', 'Future'],
    'person':     ['1', '2', '3'],
    'possession': ['1', '2', '3'],
    'cases':      ['Genitive', 'Accusative', 'Dative', 'Locative', 'Ablative'],
    'voice':      ['Active', 'Reflexive', 'Passive', 'Causative', 'Reciprocal'],
    'verb_func':  ['Participle', 'Adverbial', 'Infinitive', 'Finite'],
    'impulsion':  ['Message', 'Imperative', 'Conditional', 'Proposal'],
}
BINARY = ['singular', 'plural', 'question', 'negative', 'copula']
# har bir belgi uchun qiymatlar soni: 0 = qo'shimchasiz so'z, 1 = belgi yo'q, 2.. = qiymatlar
FEATURE_SIZES = [len(v) + 2 for v in CATEGORIES.values()] + [3] * len(BINARY)

ZERO = -1      # qo'shimchasiz tahlil
FREE = -2      # CSE ga kirmaydigan kesish (yumshoq cheklov)


def ends_with_vowel(s):
    return s.endswith("o'") or (len(s) > 0 and s[-1] in VOWELS)


def starts_with_vowel(s):
    return s.startswith("o'") or (len(s) > 0 and s[0] in VOWELS)


def letters(s):
    """O'zbek lotin alifbosi harflari: o', g', sh, ch, ng bitta harf hisoblanadi."""
    out, i = [], 0
    while i < len(s):
        if s[i:i + 2] in ("o'", "g'", 'sh', 'ch', 'ng'):
            out.append(s[i:i + 2])
            i += 2
        else:
            out.append(s[i])
            i += 1
    return out


def is_vowel_letter(u):
    return u == "o'" or u in VOWELS


def ending_parts(abstract):
    """'(i)mizdan' -> ['(i)', 'm', 'i', 'z', 'd', 'a', 'n']"""
    out, i = [], 0
    while i < len(abstract):
        if abstract[i] == '(':
            j = abstract.index(')', i)
            out.append(abstract[i:j + 1])
            i = j + 1
        else:
            out.append(abstract[i])
            i += 1
    return out


def surface_forms(abstract):
    """Qo'shimchaning barcha mumkin bo'lgan yozilishlari."""
    options = []
    for p in ending_parts(abstract):
        if p.startswith('('):
            inner = p[1:-1]
            options.append(ALLOMORPHS[inner] + [''] if inner in ALLOMORPHS else [normalize(inner), ''])
        elif p in ALLOMORPHS:
            options.append(ALLOMORPHS[p])
        else:
            options.append([normalize(p)])
    return sorted({''.join(x) for x in itertools.product(*options)} - {''})


def is_lexical(abstract):
    for p in ending_parts(abstract):
        if p in LEXICAL or (p.startswith('(') and p[1:-1] in (LEXICAL | {'t'})):
            return True
    return False


def realise(abstract, stem):
    """Qo'shimchaning o'zakdan keyingi ko'rinishi (allomorf qoidalari).
    Tanlovi o'zakning o'ziga bog'liq bo'lgan qo'shimchalar uchun None."""
    if is_lexical(abstract):
        return None
    out = ''
    for p in ending_parts(abstract):
        prev = stem + out
        if p.startswith('('):
            inner = p[1:-1]
            if inner in ('i', 'a', 'u'):
                out += '' if ends_with_vowel(prev) else inner
            elif inner == 'S':
                out += 's' if ends_with_vowel(prev) else ''
            elif inner == 'n':
                out += '' if prev.endswith('n') else 'n'
            else:
                return None
        elif p == 'G':
            out += 'k' if prev.endswith('k') else 'q' if prev.endswith('q') else 'g'
        elif p == 'Y':
            out += 'y' if ends_with_vowel(prev) else 'a'
        elif p == 'S':
            out += 's' if ends_with_vowel(prev) else ''
        else:
            out += normalize(p)
    return out or None


def load_cse():
    """Suffikslar zanjiri jadvali (1444 yozuv): har bir yozuv uchun qo'shimcha, so'z turkumi va 13 ta grammatik
    xususiyat (nisbat -- zanjirdagi birinchi nisbat qo'shimchasi)."""
    entries = []
    with open(CSE_FILE, encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            row = {k.strip(): (v or '').strip() for k, v in row.items()}
            feats = []
            for name, values in CATEGORIES.items():
                v = row.get('verb_voice1', '') if name == 'voice' else row.get(name, '')
                feats.append(values.index(v) + 2 if v in values else 1)
            for name in BINARY:
                feats.append(2 if row.get(name, '') == '1' else 1)
            affix = row['affix']
            entries.append({'id': int(row['id']), 'abstract': affix, 'pos': row['pos'], 'feats': feats,
                            'lexical': is_lexical(affix), 'surfaces': surface_forms(affix),
                            'sample_roots': [normalize(x) for x in row['sample_root'].split('/') if is_word(normalize(x))]})
    return entries


def load_lexicon():
    """O'zaklar lug'ati: o'zak -> so'z turkumlari to'plami (89 815 o'zak)."""
    lexicon = {}
    with open(LEXICON_FILE, encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            w = normalize(row['stem'])
            if is_word(w):
                lexicon.setdefault(w, set()).add(row['pos'].strip())
    return lexicon


class CandidateGenerator:
    """Omega(w) ni hosil qiladi. soft=True bo'lsa CSE ga kirmaydigan har bir kesish ham FREE nomzod sifatida
    qo'shiladi (uni tarmoq o'rganiladigan jarima bilan baholaydi). unconstrained=True -- CSE cheklovisiz:
    so'zning har bir prefiksi o'zak nomzodi (ablatsiya uchun)."""

    def __init__(self, entries=None, lexicon=None, restore=True, elision=True, soft=True, unconstrained=False,
                 min_stem=2):
        self.entries = entries if entries is not None else load_cse()
        self.lexicon = lexicon if lexicon is not None else load_lexicon()
        self.restore, self.elision, self.soft, self.unconstrained = restore, elision, soft, unconstrained
        self.min_stem = min_stem
        self.index = {}                     # qo'shimchaning yozilishi -> CSE yozuvlari
        for i, e in enumerate(self.entries):
            for s in e['surfaces']:
                self.index.setdefault(s, []).append(i)
        self.max_len = max(len(s) for s in self.index)

    @functools.lru_cache(maxsize=500000)
    def cse_candidates(self, w):
        """Qat'iy cheklovli Omega(w); qo'shimchasiz tahlil (k = |w|) har doim bor."""
        out = [(len(w), ZERO, 0, w)]
        for k in range(1, len(w)):
            ending, stem = w[k:], w[:k]
            if len(ending) > self.max_len or ending.startswith("'"):
                continue
            if k < self.min_stem and stem not in self.lexicon:
                continue
            if stem.endswith(('o', 'g')) and ending.startswith("'"):
                continue
            for ei in self.index.get(ending, ()):
                e = self.entries[ei]
                if not e['lexical'] and realise(e['abstract'], stem) != ending:
                    continue
                if ends_with_vowel(stem) and starts_with_vowel(ending):
                    continue
                out.append((k, ei, 0, stem))
                if self.restore and starts_with_vowel(ending):
                    if stem.endswith("g'") and len(stem) > 2:
                        out.append((k, ei, 2, stem[:-2] + 'q'))          # o'rtog'i -> o'rtoq
                    elif stem.endswith('g') and not stem.endswith('ng') and len(stem) > 1:
                        out.append((k, ei, 1, stem[:-1] + 'k'))          # yuragi -> yurak
                    if self.elision:
                        u = letters(stem)
                        if len(u) >= 3 and not is_vowel_letter(u[-1]) and not is_vowel_letter(u[-2]) and u[-1] != "'":
                            for v in ('i', 'u', 'a'):                    # burni -> burun
                                full = ''.join(u[:-1]) + v + u[-1]
                                if full in self.lexicon:
                                    out.append((k, ei, 3, full))
        seen, result = set(), []
        for c in out:                       # bir xil (k, yozuv, o'zak) faqat bir marta
            key = (c[0], c[1], c[3])
            if key not in seen:
                seen.add(key)
                result.append(c)
        return tuple(result)

    def candidates(self, w):
        if self.unconstrained:
            return tuple((k, ZERO, 0, w[:k]) for k in range(len(w), 0, -1))
        cands = list(self.cse_candidates(w))
        if self.soft:
            have = {(k, stem) for (k, _, _, stem) in cands}
            cands += [(k, FREE, 0, w[:k]) for k in range(len(w) - 1, 0, -1) if (k, w[:k]) not in have]
        return tuple(cands)

    def lexicon_pos(self, stem):
        return self.lexicon.get(stem, set())
