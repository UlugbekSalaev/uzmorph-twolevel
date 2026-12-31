"""Amaliy foydalanish uchun yakuniy modellar: barcha etalon ma'lumotlarda o'qitiladi.

M1: UzUDT train + UT + TueCL ning mustaqil so'zlari (+ sintetik shakllar);
M2: UT + TueCL gaplari, asosiy (darvozali) variant. Ikkalasida ham gaplarning 10 foizi (urug' 2026) dev uchun
ajratiladi. --reuse-word: models/final/word_model.pt bor bo'lsa, M1 qayta o'qitilmaydi.
Bu modellar baholash uchun emas (test qolmaydi); dissertatsiyadagi natijalar kross-validatsiya modellaridan olingan.
Natija: models/final/word_model.pt, models/final/context_model.pt, models/final/info.json
"""
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import torch

from uzmorph_twolevel.context_model import ContextModel, train as train_context
from uzmorph_twolevel.data import load_treebanks, word_items
from uzmorph_twolevel.synthetic import synthetic_forms
from uzmorph_twolevel.word_model import WordModel, train as train_word

SEED = 17


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    torch.set_num_threads(2)
    out_dir = os.path.join(ROOT, 'models', 'final')
    os.makedirs(out_dir, exist_ok=True)
    banks = load_treebanks()
    etalon = banks['UT'] + banks['TueCL']
    ids = [s['id'] for s in etalon]
    random.Random(2026).shuffle(ids)
    dev_ids = set(ids[:len(ids) // 10])
    train_s = [s for s in etalon if s['id'] not in dev_ids]
    dev_s = [s for s in etalon if s['id'] in dev_ids]

    random.seed(SEED)
    torch.manual_seed(SEED)
    word_path = os.path.join(out_dir, 'word_model.pt')
    if '--reuse-word' in sys.argv and os.path.exists(word_path):
        word = WordModel.load(word_path)
    else:
        word = WordModel('main')
        synthetic = synthetic_forms(word.gen, exclude=set())
        real = word_items(banks['UzUDT_train']) + word_items(train_s)
        train_word(word, synthetic, real, word_items(dev_s), random.Random(SEED))
        word.save(word_path)

    torch.manual_seed(SEED)
    context = ContextModel(word, train_s, 'gate')
    dev_strict, _ = train_context(context, train_s, dev_s, SEED)
    context.save(os.path.join(out_dir, 'context_model.pt'), meta={'train_sentences': [s['id'] for s in train_s]})
    json.dump({'word_model': 'UzUDT train + UT/TueCL (dev 10%)', 'context_model': 'UT/TueCL (dev 10%)',
               'train_sentences': [s['id'] for s in train_s], 'dev_sentences': sorted(dev_ids),
               'dev_strict': dev_strict}, open(os.path.join(out_dir, 'info.json'), 'w', encoding='utf-8'), indent=1)


if __name__ == '__main__':
    main()
