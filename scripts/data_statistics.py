"""Ma'lumotlar to'plamlari statistikasi (dissertatsiyaning 2.3.2-2.3.4-bandlari uchun).

- har bir treebank: gaplar, tokenlar, mustaqil so'zlar, belgisiz ot va fe'llar ulushi;
- etalon to'plam (UT + TueCL): so'z turkumlari, atribut qiymatlari, |Z|, R_k, |Z_R| (so'z turkumlari bo'yicha), uchragan tavsiflar;
- avtomatik annotatsiyali to'plam: hajmi va dastlabki annotatsiyada belgisiz mustaqil so'zlar ulushi.
Natija: results/data_statistics.json"""
import collections
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from uzmorph_twolevel.data import load_treebanks, is_content
from uzmorph_twolevel.metrics import ATTRS, NONE, bundle, parse_feats
from uzmorph_twolevel.paths import RESULTS


def treebank_stats(sents):
    toks = [t for s in sents for t in s['tokens']]
    nouns = [t for t in toks if t['upos'] == 'NOUN']
    verbs = [t for t in toks if t['upos'] == 'VERB']
    return {'sentences': len(sents), 'tokens': len(toks), 'content_words': sum(is_content(t) for t in toks),
            'nouns_without_case': 100.0 * sum('Case' not in parse_feats(t['feats']) for t in nouns) / max(1, len(nouns)),
            'verbs_without_features': 100.0 * sum(not parse_feats(t['feats']) for t in verbs) / max(1, len(verbs))}


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    banks = load_treebanks()
    out = {'treebanks': {name: treebank_stats(s) for name, s in banks.items()}}

    etalon = banks['UT'] + banks['TueCL']
    toks = [t for s in etalon for t in s['tokens']]
    bundles = [bundle(t['upos'], t['feats']) for t in toks]
    upos = collections.Counter(b[0] for b in bundles)
    values = {a: collections.Counter(b[k + 1] for b in bundles if b[k + 1] != NONE) for k, a in enumerate(ATTRS)}
    sizes = {a: len(values[a]) + 1 for a in ATTRS}                     # qiymatlar va bo'sh qiymat
    pairs = {a: collections.defaultdict(set) for a in ATTRS}
    for b in bundles:
        for k, a in enumerate(ATTRS):
            pairs[a][b[0]].add(b[k + 1])
    z_r = {u: math.prod(len(pairs[a][u] | {NONE}) for a in ATTRS) for u in upos}
    out['etalon'] = {
        'sentences': len(etalon), 'tokens': len(toks), 'upos': dict(upos.most_common()),
        'values': {a: dict(values[a].most_common()) for a in ATTRS},
        'domain_sizes': sizes, 'sum_domain_sizes': sum(sizes.values()),
        'Z': len(upos) * math.prod(sizes.values()),
        'Z_R': sum(z_r.values()), 'Z_R_by_upos': dict(sorted(z_r.items(), key=lambda kv: -kv[1])),
        'observed_bundles': len(set(bundles)),
    }
    out['etalon']['Z_R_share'] = 100.0 * out['etalon']['Z_R'] / out['etalon']['Z']

    silver_path = os.path.join(ROOT, 'gated_model', 'data', 'silver_old.json')
    if os.path.exists(silver_path):
        silver = json.load(open(silver_path, encoding='utf-8'))
        stoks = [t for s in silver for t in s['tokens']]
        content = [t for t in stoks if t['upos'] in ('NOUN', 'VERB', 'ADJ')]
        out['auxiliary'] = {'sentences': len(silver), 'tokens': len(stoks),
                            'old_annotation_content_without_features':
                                100.0 * sum(not parse_feats(t['feats']) for t in content) / max(1, len(content))}
    json.dump(out, open(os.path.join(RESULTS, 'data_statistics.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
