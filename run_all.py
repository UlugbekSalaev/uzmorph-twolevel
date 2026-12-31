"""Barcha tajribalarni ketma-ket bosqichlarda ishga tushiradi (tayyor natijalar qayta hisoblanmaydi).

  python run_all.py --workers 4
Bosqichlar:
  1. kross-validatsiya qismlari;
  2. M1: har bir qism uchun (M2 shulardan foydalanadi) va mustaqil sharoitda 5 urug' bilan;
  3. M2 (6 variant x 5 qism), so'z darajasidagi taqqoslash tizimlari, M1 ablatsiyalari;
  4. yakuniy modellar (barcha etalon ma'lumotlarda) va hisobot;
  5. dissertatsiyadagi qo'shimcha tahlillar, test namunalari va grafiklar.
Darvozali model (gated_model/) alohida o'qitiladi: gated_model/README.md ga qarang.
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
SEEDS = [17, 29, 43, 71, 97]
WORD_ABLATIONS = ['hard', 'no_lexicon', 'no_cse_feats', 'no_restore', 'unconstrained', 'synthetic_only']
CONTEXT_VARIANTS = ['context', 'gate', 'sum', 'morph', 'prior', 'no_word_model']


def script(name, *args):
    return [PY, os.path.join(ROOT, 'scripts', name)] + [str(x) for x in args]


def result(*parts):
    return os.path.join(ROOT, 'results', *parts)


def stages():
    word_cv = [(result('word_model', 'cv', f'fold{k}.json'), script('train_word_model.py', '--setting', 'cv', '--fold', k))
               for k in range(5)]
    word_main = [(result('word_model', 'independent', f'main_s{s}.json'),
                  script('train_word_model.py', '--setting', 'independent', '--variant', 'main', '--seed', s)) for s in SEEDS]
    context = [(result('context_model', f'{v}_f{k}.json'), script('train_context_model.py', '--fold', k, '--variant', v))
               for v in CONTEXT_VARIANTS for k in range(5)]
    baselines = [(result('baselines', 'tools_lemmas.json'), script('evaluate_baselines.py'))]
    ablations = [(result('word_model', 'independent', f'{v}_s{s}.json'),
                  script('train_word_model.py', '--setting', 'independent', '--variant', v, '--seed', s))
                 for v in WORD_ABLATIONS for s in SEEDS]
    final = [(os.path.join(ROOT, 'models', 'final', 'context_model.pt'), script('train_final.py'))]
    report = [(None, script('make_report.py'))]          # hisobot har safar yangilanadi
    analyses = [(result('data_statistics.json'), script('data_statistics.py')),
                (result('word_model', 'analysis.json'), script('analyse_word_errors.py')),
                (result('word_model', 'bound_check.json'), script('check_bound.py')),
                (result('context_model', 'analysis.json'), script('analyse_context.py')),
                (result('context_model', 'consistency.json'), script('check_consistency.py')),
                (result('decoding_check.json'), script('check_decoding.py')),
                (os.path.join(ROOT, 'examples', 'output_sentences.tsv'),
                 [PY, os.path.join(ROOT, 'examples', 'run_examples.py')])]
    figures = [(None, script('make_figures.py'))]
    return [('qismlar', [(os.path.join(ROOT, 'data', 'splits.json'), script('build_data.py'))]),
            ('M1', word_cv + word_main),
            ('M2 va taqqoslash', context + baselines + ablations),
            ('yakuniy modellar', final),
            ('hisobot', report),
            ('qo\'shimcha tahlillar va namunalar', analyses),
            ('grafiklar', figures)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    log = open(os.path.join(ROOT, 'results', 'run_all.log'), 'a', encoding='utf-8')

    def run(job):
        out, cmd = job
        t0 = time.time()
        r = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                           encoding='utf-8', errors='replace')
        ok = r.returncode == 0 and (out is None or os.path.exists(out))
        name = os.path.relpath(out, ROOT) if out else ' '.join(cmd[1:])
        log.write(f'{time.strftime("%Y-%m-%d %H:%M")}  {name}  {(time.time() - t0) / 60:.1f} daq  '
                  f'{"tayyor" if ok else "XATO: " + r.stderr[-1500:]}\n')
        log.flush()

    for name, jobs in stages():
        todo = [j for j in jobs if j[0] is None or not os.path.exists(j[0])]
        log.write(f'{time.strftime("%Y-%m-%d %H:%M")}  bosqich: {name} ({len(todo)} ta ish)\n')
        log.flush()
        with ThreadPoolExecutor(a.workers) as pool:
            list(pool.map(run, todo))
    log.write(f'{time.strftime("%Y-%m-%d %H:%M")}  hammasi tugadi\n')
    log.close()


if __name__ == '__main__':
    main()
