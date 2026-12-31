"""Dissertatsiyadagi natijalarni saqlangan modellardan qayta hisoblab tekshiradi (modellar qayta o'qitilmaydi).

  python verify.py           barcha saqlangan modellar
  python verify.py --fast    faqat asosiy modellar: M1 (5 urug'), M2 (gate) va darvozali model (full)
  python verify.py --tools   taqqoslangan PyPI dasturlari ham qayta ishga tushiriladi (requirements-train.txt kerak)

Bosqichlar:
  1) fayllar butunligi: data/, models/ va gated_model/ fayllarining SHA-256 yig'indilari;
  2) har bir saqlangan model test to'plamida qayta ishga tushiriladi, bashoratlari results/ dagilar bilan solishtiriladi;
  3) yangi bashoratlardan barcha ko'rsatkichlar va McNemar testlari qayta hisoblanadi (check/ papkasida);
  4) hisoblangan qiymatlar dissertatsiya jadvallarida yozilgan qiymatlar bilan katakma-katak solishtiriladi.
Natija ekranga chiqadi, to'liq jadvallar check/jadvallar.md ga yoziladi. Hammasi mos bo'lsa, dastur 0 kodi bilan tugaydi.
"""
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'scripts')]
CHECK = os.path.join(ROOT, 'check')          # --out bilan boshqa papka tanlash mumkin
SEEDS = [17, 29, 43, 71, 97]
WORD_VARIANTS = ['main', 'hard', 'no_lexicon', 'no_cse_feats', 'no_restore', 'unconstrained', 'synthetic_only']
CONTEXT_VARIANTS = ['gate', 'context', 'sum', 'morph', 'prior', 'no_word_model']
START = time.time()


def say(*parts):
    print(*parts, flush=True)


def title(text):
    say(f'\n[{(time.time() - START) / 60:4.1f} daq] {text}')


def load(path):
    return json.load(open(path, encoding='utf-8'))


def dump(obj, path):
    json.dump(obj, open(path, 'w', encoding='utf-8'), ensure_ascii=False)


def same_tokens(new, old):
    """Ikki bashorat lug'atida ({gap: [(lemma, turkum, belgilar), ...]}) bir xil tokenlar soni va jami."""
    pairs = [(tuple(a), tuple(b)) for sid in new for a, b in zip(new[sid], old[sid])]
    return sum(a == b for a, b in pairs), len(pairs)


def check_files():
    path = os.path.join(ROOT, 'SHA256SUMS')
    if not os.path.exists(path):
        say('  SHA256SUMS yo\'q, bu bosqich o\'tkazib yuborildi')
        return True
    bad = total = 0
    for line in open(path, encoding='utf-8'):
        digest, name = line.rstrip('\n').split('  ', 1)
        total += 1
        file = os.path.join(ROOT, *name.split('/'))
        if not os.path.exists(file) or hashlib.sha256(open(file, 'rb').read()).hexdigest() != digest:
            bad += 1
            say(f'  FARQ: {name}')
    say(f'  {total - bad} / {total} fayl asl holatida')
    return bad == 0


def prepare():
    """check/ -- results/ nusxasi; hosila fayllar o'chiriladi, chunki ular yangi bashoratlardan qayta hisoblanadi."""
    marker = os.path.join(CHECK, '.uzmorph-check')
    if os.path.isdir(CHECK) and os.listdir(CHECK) and not os.path.exists(marker):
        sys.exit(f'{CHECK} papkasida boshqa fayllar bor, --out bilan bo\'sh papka ko\'rsating')
    shutil.rmtree(CHECK, ignore_errors=True)
    os.makedirs(CHECK)
    open(marker, 'w').close()
    skip = shutil.ignore_patterns('summary.json', 'analysis.json', 'bound_check.json', 'consistency.json', 'decoding_check.json', '*.md', 'log_*', '*.log',
                                  'figures')
    shutil.copytree(os.path.join(ROOT, 'results'), os.path.join(CHECK, 'results'), ignore=skip)
    shutil.copytree(os.path.join(ROOT, 'gated_model', 'results'), os.path.join(CHECK, 'gated_model', 'results'), ignore=skip)


def word_models(variants, folds):
    """M1: har bir variant va urug' -- mustaqil test to'plamlaridagi so'zlarning o'zaklari. folds=True: M2 foydalanadigan
    qism modellari ham (UT va TueCL gaplari ularning o'qitish to'plamiga kiradi, shuning uchun qolgan testlarda)."""
    from train_word_model import evaluate
    from uzmorph_twolevel.data import independent_tests
    from uzmorph_twolevel.word_model import WordModel, make_generator
    tests, ok = independent_tests(), True
    jobs = [(f'{v}: 5 urug\'', v, 'independent', [f'{v}_s{seed}' for seed in SEEDS]) for v in variants]
    if folds:
        jobs.append(('qism modellari: 5 qism', 'main', 'cv', [f'fold{k}' for k in range(5)]))
    for label, variant, folder, names in jobs:
        gen, same, total = make_generator(variant), 0, 0
        for name in names:
            model = WordModel.load(os.path.join(ROOT, 'models', 'word_model', folder, f'{name}.pt'), gen).exact()
            path = os.path.join(CHECK, 'results', 'word_model', folder, f'{name}.json')
            saved = load(path)
            new = evaluate(model, {t: tests[t] for t in saved['tests']})
            for t in new:
                same += sum(a == b for a, b in zip(new[t]['stems'], saved['tests'][t]['stems']))
                total += new[t]['n']
            dump(dict(saved, tests=new), path)
        ok &= same == total
        say(f'  M1, {label}, {same} / {total} so\'z bir xil')
    return ok


def context_models(variants):
    """M2: har bir variant -- 5 qismning test gaplaridagi to'liq tahlillar. So'z darajasidagi tizimlar ham shu yerda."""
    from evaluate_baselines import word_level
    from uzmorph_twolevel.context_model import ContextModel, predict
    from uzmorph_twolevel.data import load_treebanks, load_folds, sentence_index
    from uzmorph_twolevel.metrics import bundle
    from uzmorph_twolevel.word_model import WordModel, make_generator
    sents, folds, gen = sentence_index(load_treebanks()), load_folds(), make_generator('main')
    count = {v: [0, 0] for v in variants}
    for fold in folds:
        k = fold['fold']
        word = WordModel.load(os.path.join(ROOT, 'models', 'word_model', 'cv', f'fold{k}.pt'), gen).exact()
        train, test = ([sents[i] for i in fold[part]] for part in ('train', 'test'))
        for v in variants:
            model = ContextModel.load(os.path.join(ROOT, 'models', 'context_model', f'{v}_f{k}.pt'), word, train).exact()
            pred, gates, cands = predict(model, test)
            path = os.path.join(CHECK, 'results', 'context_model', f'{v}_f{k}.json')
            saved, new = load(path), {s['id']: p for s, p in zip(test, pred)}
            a, n = same_tokens(new, saved['pred'])
            count[v][0] += a
            count[v][1] += n
            covered = [bundle(t['upos'], t['feats']) in {b for b, _, _ in c}
                       for s, cs in zip(test, cands) for t, c in zip(s['tokens'], cs)]
            sizes = [len(c) for cs in cands for c in cs]
            dump(dict(saved, pred=new, gates={s['id']: g for s, g in zip(test, gates)},
                      mean_candidates=sum(sizes) / len(sizes), oracle=100.0 * sum(covered) / len(covered)), path)
    for v, (a, n) in count.items():
        say(f'  M2, {v}: 5 qism, {a} / {n} token bir xil')
    out = os.path.join(CHECK, 'results', 'baselines')
    saved = load(os.path.join(out, 'word_level_cv.json'))
    new = word_level(sents, out, log=lambda *_: None)
    ok = all(a == n for a, n in count.values())
    for name in ('word+memory', 'word', 'MFT'):
        a, n = same_tokens(new[name], saved[name])
        ok &= a == n
        say(f'  so\'z darajasidagi tizim {name}: {a} / {n} token bir xil')
    return ok


def gated_model(fast):
    """Darvozali model: parametrlari saqlangan variantlar (to'liq model uchun cheklovli dekodlash ham)."""
    sys.path.insert(0, os.path.join(ROOT, 'gated_model'))
    from check_checkpoints import CONFIGS, available, fold_predictions
    out, ok = os.path.join(CHECK, 'gated_model', 'results'), True
    for config in ['full'] if fast else CONFIGS:
        if not available(config):
            say(f'  darvozali model, {config}: parametrlari paketda yo\'q, saqlangan bashoratlari olinadi')
            continue
        merged, count = {'pred': {}, 'pred_cd': {}}, {'pred': [0, 0], 'pred_cd': [0, 0]}
        for k in range(5):
            path = os.path.join(out, 'm2', f'{config}_f{k}.json')
            saved, new = load(path), dict(zip(merged, fold_predictions(config, k)))
            for key in merged:
                a, n = same_tokens(new[key], saved[key])
                count[key][0] += a
                count[key][1] += n
                merged[key].update(new[key])
            dump(dict(saved, **new), path)
        for key, name, note in (('pred', config, ''), ('pred_cd', f'{config}_cd', ', cheklovli dekodlash')):
            if key == 'pred' or config == 'full':
                dump(merged[key], os.path.join(out, f'{name}.json'))
                a, n = count[key]
                ok &= a == n
                say(f'  darvozali model, {config}{note}: 5 qism, {a} / {n} token bir xil')
    return ok


def tools():
    from evaluate_baselines import tool_lemmas
    from uzmorph_twolevel.data import load_treebanks
    out = os.path.join(CHECK, 'results', 'baselines')
    saved, new = load(os.path.join(out, 'tools_lemmas.json')), tool_lemmas(load_treebanks(), out, log=lambda *_: None)
    ok = True
    for name in new:
        a = sum(new[name][f] == saved[name][f] for f in new[name])
        ok &= a == len(new[name])
        say(f'  {name}: {a} / {len(new[name])} so\'zshakl bir xil')
    return ok


def silver():
    """Avtomatik annotatsiyali to'plam (DA, darvozali model shu to'plamda dastlab o'qitiladi) M1 bilan qayta hosil qilinadi.
    To'plam o'qitishdagi kabi oddiy aniqlikda (float32) tuzilgan, shuning uchun boshqa protsessorda bir necha token farq
    qilishi mumkin. Dissertatsiya jadvallari unga bog'liq emas: bu qator axborot uchun, umumiy natijaga qo'shilmaydi."""
    sys.path.insert(0, os.path.join(ROOT, 'gated_model'))
    from make_silver import annotate
    same = total = 0
    for k, new in annotate():
        saved = load(os.path.join(ROOT, 'gated_model', 'data', f'silver_new_f{k}.json'))
        for a, b in zip(new, saved):
            same += sum(x == y for x, y in zip(a['tokens'], b['tokens']))
            total += len(b['tokens'])
    say(f'  avtomatik annotatsiyali to\'plam (axborot uchun): 5 qism, {same} / {total} token bir xil')


def examples():
    """Yakuniy modellar (models/final): test gaplari va so'zlarining tahlili saqlangan fayllar bilan bir xilmi."""
    sys.path.insert(0, os.path.join(ROOT, 'examples'))
    import run_examples
    ok = True
    for name, text in run_examples.analyse().items():
        same = open(os.path.join(ROOT, 'examples', name), encoding='utf-8').read() == text
        ok &= same
        say(f'  yakuniy modellar, examples/{name}: ' + ('bir xil' if same else 'FARQ BOR'))
    return ok


def decoding():
    """Cheklovli dekodlash (scripts/check_decoding.py) natijasi to'liq sanab chiqish bilan bir xilmi."""
    r = load(os.path.join(CHECK, 'results', 'decoding_check.json'))
    a, b = r['random'], r['etalon']
    ok = max(a['max_abs_difference'], b['max_abs_difference']) < 1e-6
    say(f'  cheklovli dekodlash va to\'liq sanab chiqish: {a["problems"]} masala va {b["distributions"]} x {b["Z_R"]} tavsif, '
        + ('farq yo\'q' if ok else 'FARQ BOR'))
    return ok


def reports(threads):
    """Hisobot dasturlari bir-biriga bog'liq emas, shuning uchun bir vaqtda uchtasi ishlaydi."""
    env = dict(os.environ, UZMORPH_RESULTS=CHECK, PYTHONIOENCODING='utf-8', OMP_NUM_THREADS=str(max(1, threads // 2)))

    def run(name):
        return name, subprocess.run([sys.executable, os.path.join(ROOT, 'scripts', f'{name}.py')], env=env, cwd=ROOT,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, encoding='utf-8', errors='replace')
    names = ('check_bound', 'analyse_word_errors', 'make_report', 'analyse_context', 'check_consistency', 'check_decoding')
    with ThreadPoolExecutor(3) as pool:
        for name, r in pool.map(run, names):
            if r.returncode:
                sys.exit(f'scripts/{name}.py xato bilan tugadi:\n{r.stderr[-2000:]}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--fast', action='store_true', help='faqat asosiy modellar qayta ishga tushiriladi')
    ap.add_argument('--tools', action='store_true', help='PyPI dasturlari ham qayta ishga tushiriladi')
    ap.add_argument('--threads', type=int, default=max(1, (os.cpu_count() or 2) // 2), help='protsessor oqimlari soni')
    ap.add_argument('--out', default=CHECK, help='natijalar papkasi (check/)')
    a = ap.parse_args()
    globals()['CHECK'] = os.path.abspath(a.out)
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    try:
        import numpy
        import torch
    except ImportError as e:
        sys.exit(f'{e.name} kutubxonasi o\'rnatilmagan. Avval shu papkada bajaring: pip install -r requirements.txt')
    torch.set_num_threads(a.threads)
    say(f'Python {platform.python_version()}, PyTorch {torch.__version__}, NumPy {numpy.__version__}, '
        f'{platform.system()} {platform.machine()}')

    title('1. Fayllar butunligi')
    ok = check_files()
    title('2. Saqlangan modellarni qayta ishga tushirish')
    prepare()
    ok &= word_models(WORD_VARIANTS[:1] if a.fast else WORD_VARIANTS, folds=not a.fast)
    ok &= context_models(CONTEXT_VARIANTS[:1] if a.fast else CONTEXT_VARIANTS)
    ok &= gated_model(a.fast)
    ok &= examples()
    if not a.fast:
        silver()
    if a.tools:
        ok &= tools()
    title('3. Ko\'rsatkichlar va statistik testlarni qayta hisoblash')
    reports(a.threads)
    ok &= decoding()
    os.environ['UZMORPH_RESULTS'] = CHECK
    for name in ('uzmorph_twolevel.paths', 'thesis_tables'):
        sys.modules.pop(name, None)
    import thesis_tables
    title('4. Dissertatsiya jadvallari bilan solishtirish')
    tables, expected = thesis_tables.compute(), load(thesis_tables.EXPECTED)
    ok &= thesis_tables.report(tables, expected, say)
    open(os.path.join(CHECK, 'jadvallar.md'), 'w', encoding='utf-8').write(thesis_tables.markdown(tables, expected))
    path = os.path.join(CHECK, 'jadvallar.md')
    if path.startswith(ROOT + os.sep):
        path = os.path.relpath(path, ROOT)
    title('NATIJA: ' + ('hammasi mos' if ok else 'FARQ BOR, yuqoriga qarang') + f'. To\'liq jadvallar: {path}')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
