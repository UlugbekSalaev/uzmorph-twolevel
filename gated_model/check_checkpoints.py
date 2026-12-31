"""Saqlangan darvozali modellar (checkpoints/model_<config>_f<k>.pt) results/m2/<config>_f<k>.json dagi bashoratlarni --
erkin va cheklovli dekodlash bilan -- aynan takrorlashini tekshiradi (qayta o'qitmasdan).

  python gated_model/check_checkpoints.py
"""
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train import CONFIGS, checkpoint, predict, prepare


def available(config):
    return all(os.path.exists(checkpoint(config, k)) for k in range(5))


def fold_predictions(config, fold):
    """({gap: tahlillar} erkin dekodlash bilan, {gap: tahlillar} cheklovli dekodlash bilan)"""
    model, vocab, comp, *_, test = prepare(config, fold)
    model.load_state_dict(torch.load(checkpoint(config, fold), weights_only=True))
    pred, pred_cd, _ = predict(model, vocab, test, comp=comp, exact=True)
    return {s['id']: p for s, p in zip(test, pred)}, {s['id']: p for s, p in zip(test, pred_cd)}


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    torch.set_num_threads(2)
    for config in CONFIGS:
        for fold in range(5) if available(config) else ():
            pred, pred_cd = fold_predictions(config, fold)
            saved = json.load(open(os.path.join(HERE, 'results', 'm2', f'{config}_f{fold}.json'), encoding='utf-8'))
            n = sum(len(p) for p in pred.values())
            same, same_cd = (sum(tuple(a) == tuple(b) for i in new for a, b in zip(new[i], saved[key][i]))
                             for new, key in ((pred, 'pred'), (pred_cd, 'pred_cd')))
            print(f'{config}, qism {fold}: erkin dekodlash {same}/{n}, cheklovli dekodlash {same_cd}/{n} token bir xil', flush=True)


if __name__ == '__main__':
    main()
