"""Grammatik moslikni tekshirish (2.3.3-band): har bir qismda R_k munosabat o'qitish gaplaridan tiklanadi va
test bashoratlarida ICR = mos kelmaydigan (so'z turkumi, belgi qiymati) juftliklar ulushi hisoblanadi.
Shu bilan birga etalon annotatsiyaning o'zi uchun ICR va rho (to'g'ri tavsifi Z_R ga kirmaydigan tokenlar ulushi)
hamda to'g'ri tavsifi o'qitish gaplarida umuman uchramagan tokenlar ulushi hisoblanadi.
Natija: results/context_model/consistency.json"""
import collections
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from uzmorph_twolevel.data import load_treebanks, load_folds, sentence_index
from uzmorph_twolevel.metrics import ATTRS, NONE, bundle
from uzmorph_twolevel.paths import RESULTS, GATED_RESULTS

R = RESULTS
CONTEXT_VARIANTS = ['context', 'gate', 'sum', 'morph', 'prior', 'no_word_model']
GATED_VARIANTS = ['full', 'full_cd', 'gold_only', 'concat', 'no_cons', 'old_silver', 'ctx', 'morph']
SYSTEMS = ([f'M2: {v}' for v in CONTEXT_VARIANTS] + ['word+memory', 'word', 'MFT']
           + [f'darvozali model: {v}' for v in GATED_VARIANTS])


def load_predictions():
    out = {}
    for v in CONTEXT_VARIANTS:
        out[f'M2: {v}'] = {sid: p for k in range(5)
                                for sid, p in json.load(open(os.path.join(R, 'context_model', f'{v}_f{k}.json'),
                                                             encoding='utf-8'))['pred'].items()}
    out.update(json.load(open(os.path.join(R, 'baselines', 'word_level_cv.json'), encoding='utf-8')))
    for name in GATED_VARIANTS:
        out[f'darvozali model: {name}'] = json.load(open(os.path.join(GATED_RESULTS, f'{name}.json'),
                                                          encoding='utf-8'))
    return out


def relation(sentences):
    """R_k: o'qitish gaplarida uchragan (so'z turkumi, qiymat) juftliklari; (u, <NONE>) har doim ruxsat."""
    pairs = set()
    for s in sentences:
        for t in s['tokens']:
            b = bundle(t['upos'], t['feats'])
            for k, v in enumerate(b[1:]):
                if v != NONE:
                    pairs.add((k, b[0], v))
    return pairs


def check(b, pairs):
    """(tekshirilgan qiymatlar soni, mos kelmaganlari soni)"""
    n_chk = n_inv = 0
    for k, v in enumerate(b[1:]):
        if v != NONE:
            n_chk += 1
            n_inv += (k, b[0], v) not in pairs
    return n_chk, n_inv


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    sents = sentence_index(load_treebanks())
    preds = load_predictions()
    totals = collections.defaultdict(lambda: [0, 0])
    per_fold = []
    for f in load_folds():
        train = [sents[i] for i in f['train']]
        pairs = relation(train)
        seen = {bundle(t['upos'], t['feats']) for s in train for t in s['tokens']}
        row = {'fold': f['fold'], 'pairs': len(pairs), 'bundles_seen': len(seen)}
        n_tok = outside = unseen = 0
        gold_chk = gold_inv = 0
        for sid in f['test']:
            for t in sents[sid]['tokens']:
                g = bundle(t['upos'], t['feats'])
                c, i = check(g, pairs)
                gold_chk, gold_inv = gold_chk + c, gold_inv + i
                n_tok += 1
                outside += i > 0
                unseen += g not in seen
        row.update({'tokens': n_tok, 'rho': 100.0 * outside / n_tok, 'unseen_bundle': 100.0 * unseen / n_tok,
                    'gold_icr': 100.0 * gold_inv / gold_chk})
        totals['etalon'][0] += gold_chk
        totals['etalon'][1] += gold_inv
        for name in SYSTEMS:
            n_chk = n_inv = 0
            for sid in f['test']:
                for p in preds[name][sid]:
                    c, i = check(bundle(p[1], p[2]), pairs)
                    n_chk, n_inv = n_chk + c, n_inv + i
            totals[name][0] += n_chk
            totals[name][1] += n_inv
            row[name] = 100.0 * n_inv / max(1, n_chk)
        per_fold.append(row)
        print(f"qism {f['fold']}: rho {row['rho']:.2f}%, o'qitishda uchramagan tavsif {row['unseen_bundle']:.2f}%, "
              f"etalon ICR {row['gold_icr']:.2f}%, M2 ICR {row['M2: gate']:.2f}%")
    pooled = {name: 100.0 * inv / max(1, chk) for name, (chk, inv) in totals.items()}
    for name, v in pooled.items():
        print(f'{name:30s} ICR {v:.2f}%')
    json.dump({'per_fold': per_fold, 'pooled_icr': pooled},
              open(os.path.join(R, 'context_model', 'consistency.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
