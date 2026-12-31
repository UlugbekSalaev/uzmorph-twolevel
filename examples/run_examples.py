"""Test namunalari: yakuniy modellar bilan gaplarni va alohida so'zlarni tahlil qiladi (dissertatsiya, 4.10-jadval).

  python examples/run_examples.py
Natijalar:
  examples/output_sentences.tsv -- har bir gap uchun M2 tahlili (tartib raqami, so'zshakl, lemma, so'z turkumi, belgilar);
  examples/output_words.txt     -- tanlangan so'zlar uchun M1 nomzodlari (o'zak + suffikslar zanjiri) va tanlangan nomzod.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from uzmorph_twolevel import load_models, tokenize
from uzmorph_twolevel.text import normalize

WORDS = ['kitoblarimizdan', 'yuragi', 'burni', 'olma', "o'qituvchilarga", 'keldim', 'qurilmoqda']
RHO = {0: '', 1: ' (g -> k)', 2: " (g' -> q)", 3: ' (unli tiklandi)'}


def analyse():
    """{fayl nomi: matni}"""
    word, context = load_models()
    lines = []
    for i, text in enumerate(open(os.path.join(HERE, 'sentences.txt'), encoding='utf-8').read().split('\n'), 1):
        if not text.strip():
            continue
        forms = tokenize(text)
        lines.append(f'# {i}. {text}')
        for k, (form, (lemma, upos, feats)) in enumerate(zip(forms, context.analyse(forms)), 1):
            lines.append(f'{k}\t{form}\t{lemma}\t{upos}\t{feats}')
        lines.append('')
    out = []
    for w in WORDS:
        w = normalize(w)
        cands = word.gen.cse_candidates(w)
        best = word.predict([w])[0]
        out.append(f'{w}: {len(cands)} ta nomzod')
        for k, ei, rho, stem in cands:
            ending = word.gen.entries[ei]['abstract'] if ei >= 0 else '-'
            mark = '  <- tanlandi' if (k, ei, stem) == (best[0], best[1], best[3]) else ''
            out.append(f'   {w[:k]} + {w[k:] or "-"}   zanjir: {ending}{RHO[rho]}   o\'zak: {stem}{mark}')
        out.append('')
    return {'output_sentences.tsv': '\n'.join(lines), 'output_words.txt': '\n'.join(out)}


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    for name, text in analyse().items():
        open(os.path.join(HERE, name), 'w', encoding='utf-8', newline='\n').write(text)
        print(text)


if __name__ == '__main__':
    main()
