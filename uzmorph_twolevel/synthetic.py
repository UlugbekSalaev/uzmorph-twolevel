"""Sintetik o'qitish so'zshakllari: lug'atdagi o'zak + CSE yozuvi (allomorf qoidalari bo'yicha).

Baholash to'plamlaridagi barcha lemmalar o'zaklar ro'yxatidan chiqarib tashlanadi, ya'ni test so'zlari o'zaklari
orqali o'qitishga tushmaydi.
"""
import random
import re

from .cse import realise, starts_with_vowel, ends_with_vowel, ZERO
from .text import is_word

# nisbat qo'shimchalari: bunday CSE yozuvlari faqat jadvaldagi namunaviy o'zaklar bilan ishlatiladi
VOICE_ONSETS = ('(i)l', '(i)n', '(i)t', 'il', 'iz', 'Gaz', 'Giz', 'gaz', 'giz', 'sat', 'dir', 'tir')
VOICE_SUFFIXES = ('tir', 'dir', 'giz', 'kiz', 'qiz', 'gaz', 'kaz', 'qaz', 'sat', 'il', 'in', 'ish', 'iz', 'ar', 'ir',
                  'l', 'n', 't', 'sh')
ELISION = re.compile(r"^[^aeiou]*[aeiou][^aeiou]*[iu][lnrz]$")     # burun, og'iz: unli tushishi mumkin


def is_restricted(entry):
    if entry['pos'] not in ('NOUN', 'VERB'):
        return True
    if entry['feats'][5] in (3, 4, 5, 6):          # nisbat: o'zlik, majhul, orttirma, birgalik
        return True
    return entry['pos'] == 'VERB' and entry['abstract'].startswith(VOICE_ONSETS)


def starts_with_two_consonants(s):
    for d in ('sh', 'ch', 'ng'):
        if s.startswith(d):
            s = s[1:]
            break
    return len(s) > 1 and not starts_with_vowel(s) and s[1] not in 'aeiou' and s[1] != "'"


def junction(root, ending, pos):
    """0 -- odatiy qo'shilish, 1 -- k/q jarangli bo'ladi (yurak+i -> yuragi), -1 -- qoidalar bunday shakl bermaydi."""
    if ends_with_vowel(root) and starts_with_vowel(ending):
        return -1
    if not ends_with_vowel(root) and starts_with_two_consonants(ending):
        return -1
    if pos in ('NOUN', 'ADJ') and starts_with_vowel(ending):
        if root[-1] in 'kq':
            return 1
        if ELISION.match(root.replace("o'", 'o').replace("g'", 'g')):
            return -1
    return 0


def root_pools(gen, exclude):
    """So'z turkumlari bo'yicha sintetik shakllar uchun o'zaklar (yasama va nisbatli o'zaklarsiz)."""
    long_surfaces = {s for e in gen.entries for s in e['surfaces'] if len(s) >= 3}
    verbs = {w for w, p in gen.lexicon.items() if 'VERB' in p}
    pools = {}
    for w, pos_set in gen.lexicon.items():
        if w in exclude or not is_word(w) or w.endswith(('moq', 'mak')):
            continue
        for p in pos_set:
            if p not in ('NOUN', 'VERB', 'ADJ', 'NUM', 'PRN', 'ADV'):
                continue
            lo, hi = (3, 11) if p != 'VERB' else (2, 9)
            if not lo <= len(w) <= hi:
                continue
            if any(w[-k:] in long_surfaces for k in range(3, len(w) - 1)):
                continue            # o'zakning oxiri qo'shimchaga o'xshaydi (yasama o'zak)
            if p == 'VERB' and any(w.endswith(sx) and w[:-len(sx)] in verbs and len(w) - len(sx) >= 2
                                   for sx in VOICE_SUFFIXES):
                continue            # nisbatli fe'l o'zagi (kel-tir, ko'r-sat)
            pools.setdefault(p, []).append(w)
    return {p: sorted(v) for p, v in pools.items()}


def synthetic_forms(gen, exclude, n_roots=8, n_roots_noun=24, n_bare=3000, seed=2026):
    """Har bir CSE yozuvi uchun namunaviy o'zaklar va lug'atdan tasodifiy o'zaklar bilan so'zshakllar,
    hamda qo'shimchasiz o'zaklar. Natija: {'w', 'stem', 'k', 'entry', 'rho'} ro'yxati."""
    rng = random.Random(seed)
    pools = root_pools(gen, exclude)
    items = []
    for ei, e in enumerate(gen.entries):
        if e['lexical']:
            continue
        pos = e['pos'] if e['pos'] in pools else 'NOUN'
        roots = [r for r in e['sample_roots'] if r not in exclude]
        if not is_restricted(e):
            n = n_roots_noun if e['pos'] == 'NOUN' else n_roots
            roots += rng.sample(pools[pos], min(n, len(pools[pos])))
        for r in roots:
            ending = realise(e['abstract'], r)
            if ending is None:
                continue
            j = junction(r, ending, pos)
            if j < 0:
                continue
            if j == 1:
                surface = r[:-1] + ('g' if r[-1] == 'k' else "g'")
                items.append({'w': surface + ending, 'stem': r, 'k': len(surface), 'entry': ei,
                              'rho': 1 if r[-1] == 'k' else 2})
            else:
                items.append({'w': r + ending, 'stem': r, 'k': len(r), 'entry': ei, 'rho': 0})
    all_roots = sorted({r for p in pools.values() for r in p})
    for r in rng.sample(all_roots, min(n_bare, len(all_roots))):
        items.append({'w': r, 'stem': r, 'k': len(r), 'entry': ZERO, 'rho': 0})
    seen, out = set(), []
    for x in items:
        if x['w'] not in seen and is_word(x['w']):
            seen.add(x['w'])
            out.append(x)
    return out
