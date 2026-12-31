"""M2 modelni bitta kross-validatsiya qismida o'qitish va baholash.

  python scripts/train_context_model.py --fold 0 --variant gate
Shu qismning M1 modeli (models/word_model/cv/fold0.pt) oldindan o'qitilgan bo'lishi kerak.
Natijalar: models/context_model/<variant>_f<k>.pt, results/context_model/<variant>_f<k>.json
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

from uzmorph_twolevel.context_model import ContextModel, VARIANTS, train, predict
from uzmorph_twolevel.data import load_treebanks, load_folds, sentence_index
from uzmorph_twolevel.metrics import bundle
from uzmorph_twolevel.word_model import WordModel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--variant', default='gate', choices=list(VARIANTS))
    ap.add_argument('--threads', type=int, default=2)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    torch.set_num_threads(a.threads)

    fold = load_folds()[a.fold]
    sents = sentence_index(load_treebanks())
    train_s, dev_s, test_s = ([sents[i] for i in fold[part]] for part in ('train', 'dev', 'test'))
    name = f'{a.variant}_f{a.fold}'
    out_dir = os.path.join(ROOT, 'results', 'context_model')
    os.makedirs(out_dir, exist_ok=True)
    log_file = open(os.path.join(out_dir, f'log_{name}.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + '\n')
        log_file.flush()

    seed = fold['seed']
    random.seed(seed)
    torch.manual_seed(seed)
    word_model = WordModel.load(os.path.join(ROOT, 'models', 'word_model', 'cv', f'fold{a.fold}.pt'))
    model = ContextModel(word_model, train_s, a.variant)
    log(f'M2, qism {a.fold}, variant {a.variant}')
    t0 = time.time()
    dev_strict, use_prior = train(model, train_s, dev_s, seed, log=log)
    train_time = time.time() - t0
    path = os.path.join(ROOT, 'models', 'context_model', f'{name}.pt')
    model.save(path, meta={'fold': a.fold, 'train_sentences': fold['train'], 'word_model': f'word_model/cv/fold{a.fold}.pt'})
    word_model.exact()                                       # ko'rsatkichlar aniq rejimda hisoblanadi
    model = ContextModel.load(path, word_model, train_s).exact()
    t1 = time.time()
    pred, gates, cands = predict(model, test_s)
    speed = sum(len(s['tokens']) for s in test_s) / (time.time() - t1)
    covered = [bundle(t['upos'], t['feats']) in {b for b, _, _ in c}
               for s, cs in zip(test_s, cands) for t, c in zip(s['tokens'], cs)]
    n_cands = [len(c) for cs in cands for c in cs]
    log(f'test: nomzodlar o\'rtacha {sum(n_cands) / len(n_cands):.2f}, to\'g\'ri tahlil nomzodlar orasida '
        f'{100 * sum(covered) / len(covered):.2f}%, {speed:.0f} token/s, o\'qitish {train_time / 60:.1f} daqiqa')
    json.dump({'fold': a.fold, 'variant': a.variant, 'dev_strict': dev_strict, 'kept_word_level_decision': use_prior,
               'train_minutes': train_time / 60, 'tokens_per_second': speed,
               'parameters': sum(p.numel() for p in model.net.parameters()),
               'mean_candidates': sum(n_cands) / len(n_cands), 'oracle': 100.0 * sum(covered) / len(covered),
               'pred': {s['id']: p for s, p in zip(test_s, pred)}, 'gates': {s['id']: g for s, g in zip(test_s, gates)}},
              open(os.path.join(out_dir, f'{name}.json'), 'w', encoding='utf-8'), ensure_ascii=False)


if __name__ == '__main__':
    main()
