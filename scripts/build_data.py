"""Kross-validatsiya qismlarini tuzadi: data/splits.json"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from uzmorph_twolevel.data import DATA, load_treebanks, make_folds

banks = load_treebanks()
folds = make_folds(banks)
json.dump(folds, open(os.path.join(DATA, 'splits.json'), 'w', encoding='utf-8'), indent=1)
for name, sents in banks.items():
    print(f'{name:12s} {len(sents):4d} gap, {sum(len(s["tokens"]) for s in sents):5d} token')
for f in folds:
    print(f'qism {f["fold"]} (urug\' {f["seed"]}): train {len(f["train"])}, dev {len(f["dev"])}, test {len(f["test"])}')
