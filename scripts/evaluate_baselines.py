"""Taqqoslash tizimlari.

1) Kontekstsiz so'z darajasidagi tahlil (har bir qismda, test gaplarida):
     MFT          -- eng ko'p uchraydigan tahlil;
     word         -- M1 + qo'shimcha jadvali;
     word+memory  -- M1 + qo'shimcha jadvali + so'zshakl xotirasi.
2) Mavjud dasturlar (PyPI) va NStemmer: barcha test so'zshakllari uchun lemma.
Natijalar: results/baselines/word_level_cv.json, results/baselines/tools_lemmas.json
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import torch

from uzmorph_twolevel.data import load_treebanks, load_folds, sentence_index, independent_tests
from uzmorph_twolevel.paths import RESULTS
from uzmorph_twolevel.tools import author_tools, NStemmer, MostFrequent
from uzmorph_twolevel.word_analysis import WordAnalyser
from uzmorph_twolevel.word_model import WordModel
from uzmorph_twolevel.text import normalize


def word_level(sents, out_dir, log=print):
    """Kontekstsiz tizimlar: har bir qismning M1 modeli (models/word_model/cv/fold<k>.pt) bilan test gaplarida."""
    preds = {'MFT': {}, 'word': {}, 'word+memory': {}}
    for fold in load_folds():
        train_s = [sents[i] for i in fold['train']]
        word_model = WordModel.load(os.path.join(ROOT, 'models', 'word_model', 'cv', f'fold{fold["fold"]}.pt')).exact()
        analyser = WordAnalyser(word_model, train_s)
        mft = MostFrequent(train_s)
        for sid in fold['test']:
            forms = [t['form'] for t in sents[sid]['tokens']]
            preds['MFT'][sid] = mft.analyse(forms)
            preds['word'][sid] = analyser.analyse(forms, use_memory=False)
            preds['word+memory'][sid] = analyser.analyse(forms, use_memory=True)
        log(f'qism {fold["fold"]}: so\'z darajasidagi tahlillar tayyor')
    json.dump(preds, open(os.path.join(out_dir, 'word_level_cv.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    return preds


def tool_lemmas(banks, out_dir, log=print):
    """Mavjud dasturlar (PyPI, requirements-train.txt) va NStemmer: asl so'zshakl -> lemma."""
    forms = set()
    for name in ('UT', 'TueCL', 'UzUDT_test'):
        forms |= {t['raw'] for s in banks[name] for t in s['tokens']}
    for items in independent_tests(banks).values():
        forms |= {x['raw'] for x in items}
    forms = sorted(forms)
    lemmas = {'identity': {f: normalize(f) for f in forms}}
    for name, fn in author_tools().items():
        out = {}
        for f in forms:
            try:
                out[f] = fn(f)
            except Exception:          # ba'zi dasturlar ayrim so'zlarda xato beradi -- so'z o'zgarishsiz qoladi
                out[f] = normalize(f)
        lemmas[name] = out
        log(f'{name}: tayyor')
    ns = NStemmer().fit(log=lambda *_: None)
    lemmas['NStemmer'] = {f: ns.stem(normalize(f)) for f in forms}
    lemmas['NStemmer_prefix'] = {f: ns.stem(normalize(f), prefix=True) for f in forms}
    json.dump(lemmas, open(os.path.join(out_dir, 'tools_lemmas.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    return lemmas


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    torch.set_num_threads(2)
    out_dir = os.path.join(RESULTS, 'baselines')
    os.makedirs(out_dir, exist_ok=True)
    banks = load_treebanks()
    word_level(sentence_index(banks), out_dir)
    tool_lemmas(banks, out_dir)


if __name__ == '__main__':
    main()
