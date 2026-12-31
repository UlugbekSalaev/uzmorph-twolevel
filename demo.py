"""Yakuniy modellar bilan gaplarni tahlil qilish.

  python demo.py "Bolalar maktabga ketishdi."
  python demo.py            (gap so'raladi)
"""
import sys

from uzmorph_twolevel import load_models, tokenize


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    text = ' '.join(sys.argv[1:]) or input('Gap: ')
    try:
        _, context = load_models()
    except ModuleNotFoundError as e:
        sys.exit(f'{e.name} kutubxonasi o\'rnatilmagan. Avval shu papkada bajaring: pip install -r requirements.txt')
    forms = tokenize(text)
    for form, (lemma, upos, feats) in zip(forms, context.analyse(forms)):
        print(f'{form:20s} {lemma:15s} {upos:6s} {feats}')


if __name__ == '__main__':
    main()
