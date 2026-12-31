"""M1: nomzodlar to'plami Omega(w) statistikasi, xatolar turlari va CSE jadvalidagi bo'shliqlar (urug' 17).
Natija: results/word_model/analysis.json"""
import collections
import json
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from uzmorph_twolevel.data import independent_tests, load_treebanks
from uzmorph_twolevel.paths import RESULTS
from uzmorph_twolevel.word_model import WordModel

EXAMPLES = ['kitoblarimizdan', 'yuragi', 'burni', "o'qituvchilarga", 'keldim', 'olma']


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    model = WordModel.load(os.path.join(ROOT, 'models', 'word_model', 'independent', 'main_s17.pt')).exact()
    gen = model.gen
    tests = independent_tests(load_treebanks())
    out = {'cse_entries': len(gen.entries), 'surface_strings': len(gen.index),
           'max_entries_per_surface': max(len(v) for v in gen.index.values()), 'max_ending_length': gen.max_len,
           'lexicon': len(gen.lexicon), 'sets': {}, 'examples': {}}
    for name, items in tests.items():
        words = [x['w'] for x in items]
        gen.cse_candidates.cache_clear()
        t0 = time.time()
        sizes = [len(gen.cse_candidates(w)) for w in words]
        gen_ms = 1000 * (time.time() - t0) / len(words)
        pred = model.predict(words)
        kinds, gaps = collections.Counter(), collections.Counter()
        for p, x in zip(pred, items):
            if p[3] == x['stem']:
                kinds['correct'] += 1
            elif x['stem'] not in {c[3] for c in gen.cse_candidates(x['w'])}:
                kinds['not_in_cse'] += 1
                if x['w'].startswith(x['stem']):
                    gaps[x['w'][len(x['stem']):]] += 1
            elif len(p[3]) < len(x['stem']):
                kinds['over_stripping'] += 1
            elif len(p[3]) > len(x['stem']):
                kinds['under_stripping'] += 1
            else:
                kinds['restoration'] += 1
        out['sets'][name] = {'n': len(items), 'mean_word_length': statistics.mean(len(w) for w in words),
                             'mean_candidates': statistics.mean(sizes), 'max_candidates': max(sizes),
                             'generation_ms_per_word': gen_ms,
                             'errors': {k: 100.0 * v / len(items) for k, v in kinds.items()},
                             'cse_gaps': gaps.most_common(10)}
        print(name, out['sets'][name]['errors'])
    for w in EXAMPLES:
        best = model.predict([w])[0]
        out['examples'][w] = {
            'candidates': [{'stem': c[3], 'ending': gen.entries[c[1]]['abstract'] if c[1] >= 0 else '',
                            'restoration': c[2]} for c in gen.cse_candidates(w)],
            'chosen': {'stem': best[3], 'ending': gen.entries[best[1]]['abstract'] if best[1] >= 0 else ''}}
    json.dump(out, open(os.path.join(RESULTS, 'word_model', 'analysis.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
