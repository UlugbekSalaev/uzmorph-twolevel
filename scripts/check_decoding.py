"""Cheklovli dekodlash (Algoritm 3.2, gated_model/train.py: constrained_decode) to'g'riligini to'liq sanab chiqish bilan
tekshiradi va tezligini o'lchaydi.

1) 3000 ta tasodifiy kichik masala: 2-5 so'z turkumi, 2-5 atribut, har birida 2-4 qiymat, tasodifiy moslik munosabati;
2) etalon to'plam bo'yicha tiklangan haqiqiy munosabat (|U| = 17, 13 atribut) va 20 ta tasodifiy taqsimotlar to'plami:
   har birida Z_R ning barcha elementlari sanab chiqiladi;
3) tezlik: 100 000 ta token uchun vektorlashtirilgan hisob.
Natija: results/decoding_check.json"""
import itertools
import json
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'gated_model'))
import numpy as np
import torch

from uzmorph_twolevel.data import load_treebanks
from uzmorph_twolevel.metrics import ATTRS, NONE, bundle
from uzmorph_twolevel.paths import RESULTS
from train import constrained_decode


def brute_force(lp_u, lp_a, allowed):
    """max over all compatible descriptions of log p(u) + sum_a log p_a(v_a)"""
    best = -math.inf
    for u in range(len(lp_u)):
        choices = [[v for v in range(len(lp)) if allowed[a][u, v]] for a, lp in enumerate(lp_a)]
        for combo in itertools.product(*choices):
            best = max(best, lp_u[u] + sum(lp_a[a][v] for a, v in enumerate(combo)))
    return best


def decode_score(lp_u, lp_a, allowed):
    lp = {'UPOS': torch.tensor(lp_u)}
    logmask = {}
    for a, lpa in enumerate(lp_a):
        lp[a] = torch.tensor(lpa)
        logmask[a] = torch.tensor(np.where(allowed[a], 0.0, -1e9))
    u, vals = constrained_decode(lp, logmask)
    u = int(u)
    assert all(allowed[a][u, int(vals[a])] for a in range(len(lp_a)))       # natija har doim mos
    return lp_u[u] + sum(lp_a[a][int(vals[a])] for a in range(len(lp_a)))


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    rng = np.random.default_rng(2026)
    out = {}

    # 1) tasodifiy masalalar
    worst = 0.0
    for _ in range(3000):
        n_u, n_a = rng.integers(2, 6), rng.integers(2, 6)
        sizes = rng.integers(2, 5, size=n_a) + 1                             # 0-qiymat -- "yo'q" (doim ruxsat)
        allowed = [np.concatenate([np.ones((n_u, 1), bool), rng.random((n_u, s - 1)) < 0.5], 1) for s in sizes]
        lp_u = np.log(rng.dirichlet(np.ones(n_u)))
        lp_a = [np.log(rng.dirichlet(np.ones(s))) for s in sizes]
        worst = max(worst, abs(decode_score(lp_u, lp_a, allowed) - brute_force(lp_u, lp_a, allowed)))
    out['random'] = {'problems': 3000, 'max_abs_difference': worst}
    print(f'tasodifiy masalalar: 3000, eng katta farq {worst:.2e}', flush=True)

    # 2) haqiqiy moslik munosabati (butun etalon to'plam)
    banks = load_treebanks()
    bundles = [bundle(t['upos'], t['feats']) for s in banks['UT'] + banks['TueCL'] for t in s['tokens']]
    upos = sorted({b[0] for b in bundles})
    values = [[NONE] + sorted({b[k + 1] for b in bundles} - {NONE}) for k in range(len(ATTRS))]
    allowed = [np.zeros((len(upos), len(vals)), bool) for vals in values]
    for k in range(len(ATTRS)):
        allowed[k][:, 0] = True
    for b in bundles:
        for k in range(len(ATTRS)):
            allowed[k][upos.index(b[0]), values[k].index(b[k + 1])] = True
    z_r = sum(math.prod(int(allowed[k][u].sum()) for k in range(len(ATTRS))) for u in range(len(upos)))
    worst = 0.0
    t0 = time.time()
    for _ in range(20):
        lp_u = np.log(rng.dirichlet(np.ones(len(upos))))
        lp_a = [np.log(rng.dirichlet(np.ones(len(v)))) for v in values]
        worst = max(worst, abs(decode_score(lp_u, lp_a, allowed) - brute_force(lp_u, lp_a, allowed)))
    out['etalon'] = {'upos': len(upos), 'sum_domain_sizes': sum(len(v) for v in values), 'Z_R': z_r,
                     'distributions': 20, 'max_abs_difference': worst, 'seconds': time.time() - t0}
    print(f'haqiqiy munosabat: |U| = {len(upos)}, |Z_R| = {z_r}, 20 ta taqsimot, eng katta farq {worst:.2e}', flush=True)

    # 3) tezlik
    torch.set_num_threads(2)
    n = 100000
    lp = {'UPOS': torch.log_softmax(torch.randn(n, len(upos)), -1)}
    logmask = {}
    for k in range(len(ATTRS)):
        lp[k] = torch.log_softmax(torch.randn(n, len(values[k])), -1)
        logmask[k] = torch.tensor(np.where(allowed[k], 0.0, -1e9), dtype=torch.float32)
    t0 = time.time()
    constrained_decode(lp, logmask)
    speed = n / (time.time() - t0)
    out['tokens_per_second'] = speed
    print(f'tezlik: soniyasiga {speed:.0f} token', flush=True)
    json.dump(out, open(os.path.join(RESULTS, 'decoding_check.json'), 'w', encoding='utf-8'), indent=1)


if __name__ == '__main__':
    main()
