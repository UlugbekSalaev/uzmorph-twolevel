"""Avtomatik annotatsiyali to'plamni har bir qism uchun annotatsiya qiladi (data/silver_new_f<k>.json).

  python gated_model/make_silver.py
Annotatsiya: M1 (asosiy variant, urug' 17, mustaqil sharoit) + qo'shimcha -> UD belgilari jadvali + so'zshakl xotirasi;
jadval va xotira faqat qismning etalon o'qitish gaplaridan quriladi.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from uzmorph_twolevel.data import load_treebanks, load_folds, sentence_index
from uzmorph_twolevel.word_analysis import WordAnalyser
from uzmorph_twolevel.word_model import WordModel


def annotate():
    """Har bir qism uchun (k, annotatsiyalangan gaplar)."""
    sents = sentence_index(load_treebanks())
    silver = json.load(open(os.path.join(HERE, 'data', 'silver_sentences.json'), encoding='utf-8'))
    word_model = WordModel.load(os.path.join(ROOT, 'models', 'word_model', 'independent', 'main_s17.pt'))
    for fold in load_folds():
        analyser = WordAnalyser(word_model, [sents[i] for i in fold['train']])
        out = []
        for s in silver:
            analysis = analyser.analyse(s['forms'], use_memory=True)
            out.append({'id': s['id'], 'tokens': [{'form': f, 'lemma': l, 'upos': u, 'feats': fe}
                                                  for f, (l, u, fe) in zip(s['forms'], analysis)]})
        yield fold['fold'], out


def main():
    for k, out in annotate():
        json.dump(out, open(os.path.join(HERE, 'data', f'silver_new_f{k}.json'), 'w', encoding='utf-8'), ensure_ascii=False)
        print(f'qism {k}: {len(out)} gap', flush=True)


if __name__ == '__main__':
    main()
