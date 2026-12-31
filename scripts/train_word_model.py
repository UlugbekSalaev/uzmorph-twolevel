"""M1 modelni o'qitish va baholash.

  python scripts/train_word_model.py --setting independent --variant main --seed 17
      UzUDT train (+ sintetik shakllar) da o'qitiladi, mustaqil testlarda (UT, TueCL, UzUDT test, UniMorph) baholanadi.
  python scripts/train_word_model.py --setting cv --fold 0
      UzUDT train + qismning UT/TueCL o'qitish gaplarida o'qitiladi (M2 shu modeldan foydalanadi).
Natijalar: models/word_model/..., results/word_model/...
"""
import argparse
import json
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import torch

from uzmorph_twolevel.data import load_treebanks, load_folds, sentence_index, word_items, independent_tests
from uzmorph_twolevel.synthetic import synthetic_forms
from uzmorph_twolevel.cse import FREE
from uzmorph_twolevel.word_model import WordModel, VARIANTS, train


def evaluate(model, tests):
    result = {}
    for name, items in tests.items():
        t0 = time.time()
        pred = model.predict([x['w'] for x in items])
        speed = len(items) / (time.time() - t0)
        ok = [p[3] == x['stem'] for p, x in zip(pred, items)]
        covered = [x['stem'] in {c[3] for c in model.gen.cse_candidates(x['w'])} for x in items]   # CSE qamrovi
        unknown = [x['stem'] not in model.gen.lexicon for x in items]
        free = [p[1] == FREE for p in pred]
        result[name] = {
            'n': len(items), 'accuracy': 100.0 * sum(ok) / len(ok), 'words_per_second': speed,
            'coverage': 100.0 * sum(covered) / len(items),
            'accuracy_oov': 100.0 * sum(o for o, u in zip(ok, unknown) if u) / max(1, sum(unknown)),
            'n_oov': sum(unknown), 'free_share': 100.0 * sum(free) / len(free),
            'correct': [int(o) for o in ok], 'stems': [p[3] for p in pred],
        }
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--setting', choices=['independent', 'cv'], default='independent')
    ap.add_argument('--variant', default='main', choices=list(VARIANTS))
    ap.add_argument('--seed', type=int, default=17)
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--threads', type=int, default=2)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    torch.set_num_threads(a.threads)

    banks = load_treebanks()
    tests = independent_tests(banks)
    exclude = {x['stem'] for items in tests.values() for x in items}     # test lemmalari sintetik o'zaklarga kirmaydi
    if a.setting == 'independent':
        seed, name = a.seed, f'{a.variant}_s{a.seed}'
    else:
        fold = load_folds()[a.fold]
        seed, name = fold['seed'], f'fold{a.fold}'
    out_dir = os.path.join(ROOT, 'results', 'word_model', a.setting)
    os.makedirs(out_dir, exist_ok=True)
    log_file = open(os.path.join(out_dir, f'log_{name}.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + '\n')
        log_file.flush()

    random.seed(seed)
    torch.manual_seed(seed)
    model = WordModel(a.variant)
    synthetic = synthetic_forms(model.gen, exclude)
    if a.setting == 'independent':
        real = word_items(banks['UzUDT_train'])
        if not VARIANTS[a.variant]['real']:
            real = real[:len(real) // 10]          # faqat dev uchun; real so'zlar o'qitishda ishlatilmaydi
        rng = random.Random(seed)
        rng.shuffle(real)
        n_dev = len(real) // 10
        dev, real_train = real[:n_dev], real[n_dev:]
        if not VARIANTS[a.variant]['real']:
            dev, real_train = real, []
    else:
        sents = sentence_index(banks)
        real_train = word_items(banks['UzUDT_train']) + word_items([sents[i] for i in fold['train']])
        dev = word_items([sents[i] for i in fold['dev']])
        rng = random.Random(seed)
    log(f'M1, {a.setting}, {name}, variant {a.variant}')
    t0 = time.time()
    dev_acc = train(model, synthetic, real_train, dev, rng, epochs=a.epochs, log=log)
    train_time = time.time() - t0
    model.save(os.path.join(ROOT, 'models', 'word_model', a.setting, f'{name}.pt'))

    if a.setting == 'cv':
        tests = {k: v for k, v in tests.items() if k not in ('UT', 'TueCL')}   # UT/TueCL qismlar orqali baholanadi
    res = evaluate(model.exact(), tests)
    for k, r in res.items():
        log(f'{k:14s} aniqlik {r["accuracy"]:6.2f}  qamrov {r["coverage"]:6.2f}  lug\'atda yo\'q lemmalar {r["accuracy_oov"]:6.2f}')
    json.dump({'setting': a.setting, 'variant': a.variant, 'seed': seed, 'dev_accuracy': dev_acc,
               'train_minutes': train_time / 60,
               'parameters': sum(p.numel() for p in model.net.parameters()), 'tests': res},
              open(os.path.join(out_dir, f'{name}.json'), 'w', encoding='utf-8'), ensure_ascii=False)


if __name__ == '__main__':
    main()
