"""M2 nomzodlari haqida statistika: test gaplaridagi notanish so'zlar ulushi va jackknife usulida qurilgan
o'qitish nomzodlaridagi notanish so'zlar ulushi (ular yaqin bo'lishi kerak), to'g'ri tahlilning nomzodlar orasida
bo'lish ulushi (oracle) o'qitish va test gaplarida.
Natija: results/context_model/analysis.json"""
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from uzmorph_twolevel.context_model import jackknife_candidates
from uzmorph_twolevel.data import load_treebanks, load_folds, sentence_index
from uzmorph_twolevel.metrics import bundle
from uzmorph_twolevel.paths import RESULTS
from uzmorph_twolevel.text import normalize
from uzmorph_twolevel.word_analysis import WordAnalyser
from uzmorph_twolevel.word_model import WordModel


def share(xs):
    return 100.0 * sum(xs) / len(xs)


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    sents = sentence_index(load_treebanks())
    rows = []
    for f in load_folds():
        train = [sents[i] for i in f['train']]
        test = [sents[i] for i in f['test']]
        known = {normalize(t['form']) for s in train for t in s['tokens']}
        test_unknown = [normalize(t['form']) not in known for s in test for t in s['tokens']]
        # jackknife: har bir bo'lak qolgan to'rt bo'lakka nisbatan
        order = list(range(len(train)))
        random.Random(f['seed']).shuffle(order)
        train_unknown = []
        for p in range(5):
            held = set(order[p::5])
            seen = {normalize(t['form']) for i, s in enumerate(train) if i not in held for t in s['tokens']}
            train_unknown += [normalize(t['form']) not in seen for i in held for t in train[i]['tokens']]
        word_model = WordModel.load(os.path.join(ROOT, 'models', 'word_model', 'cv', f'fold{f["fold"]}.pt')).exact()
        c_train = jackknife_candidates(word_model, train, True, f['seed'])
        analyser = WordAnalyser(word_model, train)
        c_test = [analyser.candidates([t['form'] for t in s['tokens']]) for s in test]

        def oracle(sentences, cands):
            return share([bundle(t['upos'], t['feats']) in {b for b, _, _ in c}
                          for s, cs in zip(sentences, cands) for t, c in zip(s['tokens'], cs)])
        row = {'fold': f['fold'], 'test_unknown': share(test_unknown), 'train_unknown_jackknife': share(train_unknown),
               'oracle_train': oracle(train, c_train), 'oracle_test': oracle(test, c_test)}
        rows.append(row)
        print(row, flush=True)
    mean = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0] if k != 'fold'}
    print('o\'rtacha:', mean)
    json.dump({'per_fold': rows, 'mean': mean}, open(os.path.join(RESULTS, 'context_model', 'analysis.json'), 'w',
                                                     encoding='utf-8'), indent=1)


if __name__ == '__main__':
    main()
