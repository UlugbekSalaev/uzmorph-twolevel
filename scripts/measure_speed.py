"""Neyron modellarning ishlash tezligi (dissertatsiya, 4.3-jadval): soniyasiga qayta ishlanadigan so'zlar soni.

  python scripts/measure_speed.py [--repeats 5]
Har bir o'lchov bir necha marta takrorlanadi va vaqtlarning medianasi olinadi. Ikki rejim o'lchanadi: oddiy (float32) va
aniq (float64, WordModel.exact ga qarang). Tezlik kompyuterga bog'liq, shuning uchun verify.py uni solishtirmaydi.
Natija: results/speed.json
"""
import argparse
import json
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'gated_model')]
import torch

import check_checkpoints as gated
from uzmorph_twolevel.context_model import ContextModel, predict
from uzmorph_twolevel.data import independent_tests, load_folds, load_treebanks, sentence_index
from uzmorph_twolevel.paths import RESULTS
from uzmorph_twolevel.word_model import WordModel, make_generator


def median_time(work, repeats):
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        work()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repeats', type=int, default=5)
    ap.add_argument('--threads', type=int, default=2)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    torch.set_num_threads(a.threads)
    banks, folds, out = load_treebanks(), load_folds(), {}
    sents, gen = sentence_index(banks), make_generator('main')
    models = os.path.join(ROOT, 'models')

    def record(name, mode, n, seconds):
        out.setdefault(name, {'words': n})[mode] = n / seconds
        print(f'{name}, {mode} rejim: {n} so\'z, {n / seconds:.0f} so\'z/s, bitta so\'zga {1000 * seconds / n:.3f} ms', flush=True)

    words = [x['w'] for items in independent_tests(banks).values() for x in items]
    for mode in ('oddiy', 'aniq'):
        model = WordModel.load(os.path.join(models, 'word_model', 'independent', 'main_s17.pt'), gen)
        model = model.exact() if mode == 'aniq' else model

        def work():
            for cached in (gen.candidates, gen.cse_candidates):       # nomzodlar har safar qaytadan tuziladi
                getattr(cached, 'cache_clear', lambda: None)()
            model.predict(words)
        record('M1', mode, len(words), median_time(work, a.repeats))

        total = 0.0
        for fold in folds:
            word = WordModel.load(os.path.join(models, 'word_model', 'cv', f'fold{fold["fold"]}.pt'), gen)
            context = ContextModel.load(os.path.join(models, 'context_model', f'gate_f{fold["fold"]}.pt'),
                                        word.exact() if mode == 'aniq' else word, [sents[i] for i in fold['train']])
            context = context.exact() if mode == 'aniq' else context
            test = [sents[i] for i in fold['test']]

            def work():
                word.cache = {}
                predict(context, test)
            total += median_time(work, a.repeats)
        record('M2', mode, sum(len(sents[i]['tokens']) for f in folds for i in f['test']), total)

        total = n = 0
        for k in range(5):
            model, vocab, comp, *_, test = gated.prepare('full', k)
            model.load_state_dict(torch.load(gated.checkpoint('full', k), weights_only=True))
            total += median_time(lambda: gated.predict(model, vocab, test, comp=comp, exact=mode == 'aniq'), max(1, a.repeats // 2))
            n += sum(len(s['tokens']) for s in test)
        record('darvozali model', mode, n, total)
    json.dump(out, open(os.path.join(RESULTS, 'speed.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
