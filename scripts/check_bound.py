"""Tasdiq 3.4 ni tajribada tekshirish: CSE cheklovisiz o'qitilgan baholovchi (variant 'unconstrained') ikki xil
dekodlanadi -- barcha kesishlar bo'yicha va faqat Omega(w) dagi kesishlar bo'yicha. Har bir urug' va test to'plamida
Acc(Omega) >= Acc(barcha kesishlar) - rho bajarilishi kerak, bu yerda rho -- oltin o'zak Omega(w) kesishlarida yo'q so'zlar ulushi.
Natija: results/word_model/bound_check.json"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import torch

from uzmorph_twolevel.cse import CandidateGenerator
from uzmorph_twolevel.data import independent_tests, load_treebanks
from uzmorph_twolevel.paths import RESULTS
from uzmorph_twolevel.word_model import TIE, WordModel


def first_best(scores, indexes):
    top = max(scores[j] for j in indexes)
    return next(j for j in indexes if scores[j] >= top - TIE)


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    tests = independent_tests(load_treebanks())
    cse = CandidateGenerator(restore=False, elision=False, soft=False)
    rows = []
    for seed in (17, 29, 43, 71, 97):
        model = WordModel.load(os.path.join(ROOT, 'models', 'word_model', 'independent', f'unconstrained_s{seed}.pt')).exact()
        for name, items in tests.items():
            free = correct = outside = 0
            rest = iter(items)
            for cands, table in model.tables([x['w'] for x in items]):
                for cs, scores, x in zip(cands, table.tolist(), rest):
                    w, stem = x['w'], x['stem']
                    allowed = {c[0] for c in cse.cse_candidates(w)}
                    free += cs[first_best(scores, range(len(cs)))][3] == stem
                    correct += cs[first_best(scores, [j for j, c in enumerate(cs) if c[0] in allowed])][3] == stem
                    outside += stem not in {w[:k] for k in allowed}
            acc_free, acc_cse, rho = free / len(items), correct / len(items), outside / len(items)
            rows.append({'seed': seed, 'test': name, 'acc_free': 100 * acc_free, 'acc_cse': 100 * acc_cse,
                         'rho': 100 * rho, 'holds': acc_cse >= acc_free - rho - 1e-12})
    print(f'tengsizlik {sum(r["holds"] for r in rows)} / {len(rows)} holatda bajarildi')
    json.dump(rows, open(os.path.join(RESULTS, 'word_model', 'bound_check.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
