"""Maqoladagi kontekstli modelni bitta kross-validatsiya qismida o'qitish va baholash.

  python train.py --config full --fold 0
Konfiguratsiyalar: full, gold_only, concat, ctx, morph, no_cons, old_silver (README.md ga qarang).
1-bosqich: avtomatik annotatsiyali to'plam (<= 5 davr, lr 1.5e-4); 2-bosqich: etalon o'qitish gaplari (+ UzUDT train
faqat lemma uchun), <= 35 davr, lr 3e-4, dev to'plamdagi faol moslik (Active EM) bo'yicha erta to'xtatish (sabr 6); AdamW, batch 32, kosinus jadval.
Natija: results/m2/<config>_f<k>.json (ko'rsatkichlar va bashoratlar), checkpoints/model_<config>_f<k>.pt
"""
import argparse, json, math, os, random, sys, time, collections
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model2.net import ContextModel, PAD, NONE
from metrics import ATTRS, token_scores, summarise, is_content, norm, ok_word, gold_lemma, feats_dict

TASKS = ['UPOS'] + ATTRS
CONFIGS = {
    'full':       dict(fusion='gate', cons=True, silver='new'),
    'concat':     dict(fusion='concat', cons=True, silver='new'),
    'ctx':        dict(fusion='ctx', cons=True, silver='new'),
    'morph':      dict(fusion='morph', cons=True, silver='new'),
    'no_cons':    dict(fusion='gate', cons=False, silver='new'),
    'gold_only':  dict(fusion='gate', cons=True, silver=None),
    'old_silver': dict(fusion='gate', cons=True, silver='old'),
}
MAXW, MAXL = 24, 30
D = json.load(open(os.path.join(HERE, 'data', 'folds.json'), encoding='utf-8'))
SENT = {s['id']: s for v in D['sentences'].values() for s in v}


def lemma_target(t, lemma_only=False):
    return gold_lemma(t) if 'feats' in t else norm(t['lemma'])


class Vocab:
    def __init__(self, gold, silver):
        chars = collections.Counter()
        words = collections.Counter()
        labels = {t: set() for t in TASKS}
        for s in gold + silver:
            for t in s['tokens']:
                chars.update(t['form']); chars.update(norm(t['lemma']))
                words[norm(t['form'])] += 1
        for s in gold + silver:
            if s.get('lemma_only'):
                continue
            for t in s['tokens']:
                labels['UPOS'].add(t['upos'])
                for a, v in feats_dict(t['feats']).items():
                    labels[a].add(v)
        self.chars = {c: i + 4 for i, c in enumerate(sorted(chars))}          # 0 pad, 1 unk, 2 bos, 3 eos
        self.words = {w: i + 2 for i, w in enumerate(sorted(w for w, c in words.items() if c >= 2))}
        self.labels = {t: dict({'<PAD>': PAD, '<NONE>': NONE}, **{v: i + 2 for i, v in enumerate(sorted(labels[t]))})
                       for t in TASKS}
        self.inv = {t: {i: v for v, i in self.labels[t].items()} for t in TASKS}
        self.ichar = {i: c for c, i in self.chars.items()}

    def encode(self, s):
        """one sentence -> tensors (chars (n, w), word ids (n), lemma chars (n, l), labels {task: (n)})"""
        toks = s['tokens']
        n = len(toks)
        chs = [[self.chars.get(c, 1) for c in t['form'][:MAXW]] or [1] for t in toks]
        lems = [[self.chars.get(c, 1) for c in lemma_target(t)[:MAXL - 1]] + [3] for t in toks]
        ch = torch.zeros(n, max(len(c) for c in chs), dtype=torch.long)
        lm = torch.zeros(n, max(len(c) for c in lems), dtype=torch.long)
        for j, (c, l) in enumerate(zip(chs, lems)):
            ch[j, :len(c)] = torch.tensor(c); lm[j, :len(l)] = torch.tensor(l)
        wd = torch.tensor([self.words.get(norm(t['form']), 1) for t in toks], dtype=torch.long)
        y = {}
        if s.get('lemma_only'):
            for task in TASKS:
                y[task] = torch.zeros(n, dtype=torch.long)
        else:
            fds = [feats_dict(t['feats']) for t in toks]
            y['UPOS'] = torch.tensor([self.labels['UPOS'].get(t['upos'], PAD) for t in toks], dtype=torch.long)
            for task in ATTRS:
                y[task] = torch.tensor([self.labels[task].get(fd[task], PAD) if task in fd else NONE for fd in fds],
                                       dtype=torch.long)
        return ch, wd, lm, y


def batches(items, bs, shuffle, rng):
    order = sorted(range(len(items)), key=lambda i: len(items[i][1]))
    chunks = [order[i:i + bs] for i in range(0, len(order), bs)]
    if shuffle:
        rng.shuffle(chunks)
    for ch in chunks:
        yield [items[i] for i in ch]


def collate(batch):
    B = len(batch)
    S = max(len(b[1]) for b in batch)
    W = max(b[0].shape[1] for b in batch)
    L = max(b[2].shape[1] for b in batch)
    chars = torch.zeros(B, S, max(W, 7), dtype=torch.long)
    words = torch.zeros(B, S, dtype=torch.long)
    lem = torch.zeros(B, S, L, dtype=torch.long)
    mask = torch.zeros(B, S, dtype=torch.bool)
    y = {t: torch.zeros(B, S, dtype=torch.long) for t in TASKS}
    for i, (ch, wd, lm, yy) in enumerate(batch):
        n = len(wd)
        mask[i, :n] = True
        words[i, :n] = wd
        chars[i, :n, :ch.shape[1]] = ch
        lem[i, :n, :lm.shape[1]] = lm
        for t in TASKS:
            y[t][i, :n] = yy[t]
    return chars, words, lem, mask, y


def compat_from(gold, vocab):
    """grammatical compatibility relation estimated from the etalon training sentences: (UPOS, value) pairs observed"""
    comp = {('UPOS', a): set() for a in ATTRS}
    for s in gold:
        if s.get('lemma_only'):
            continue
        for t in s['tokens']:
            for a, v in feats_dict(t['feats']).items():
                comp[('UPOS', a)].add((t['upos'], v))
    return comp


def compat_masks(vocab, comp):
    """log of the compatibility indicator for every attribute: (|U|, |D_a|) matrix of 0 / -1e9; <NONE> always allowed"""
    logmask = {}
    for a in ATTRS:
        M = torch.full((len(vocab.labels['UPOS']), len(vocab.labels[a])), -1e9)
        M[:, NONE] = 0.0
        for (u, v) in comp[('UPOS', a)]:
            if u in vocab.labels['UPOS'] and v in vocab.labels[a]:
                M[vocab.labels['UPOS'][u], vocab.labels[a][v]] = 0.0
        logmask[a] = M
    return logmask


def constrained_decode(lp, logmask):
    """Exact constrained decoding (dissertation, Algoritm 3.2):
    u* = argmax_u [ log p(u) + sum_a max_{v compatible with u} log p_a(v) ], then the best compatible value of every
    attribute for u*. lp: {task: (..., |labels|) log-probabilities}. Returns (u*, {attribute: value index})."""
    tot = lp['UPOS'].clone()
    arg = {}
    for a in logmask:
        sc = lp[a].unsqueeze(-2) + logmask[a]              # (..., U, D_a)
        mx, ai = sc.max(-1)
        tot = tot + mx
        arg[a] = ai
    bu = tot.argmax(-1)
    return bu, {a: arg[a].gather(-1, bu.unsqueeze(-1)).squeeze(-1) for a in logmask}


@torch.no_grad()
def predict(model, vocab, sents, bs=64, lemma=True, comp=None, exact=False):
    """exact=True -- aniq rejim: ikkilangan aniqlik (float64), shunda natija protsessor turiga va oqimlar soniga bog'liq
    bo'lmaydi. Ko'rsatkichlar shu rejimda hisoblanadi."""
    model.eval()
    if exact:
        model.double()
    items = [vocab.encode(s) for s in sents]
    order = sorted(range(len(items)), key=lambda i: len(items[i][1]))
    out, outcd, gates = [None] * len(items), [None] * len(items), [None] * len(items)
    logmask = compat_masks(vocab, comp) if comp is not None else None

    def fmt(fe):
        return '|'.join(f'{a}={v}' for a, v in fe.items() if v not in ('<NONE>', '<PAD>')) or '_'
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]
        chars, words, lem, mask, y = collate([items[j] for j in idx])
        logits, lem_logits, gate = model(chars, words, mask, None, teacher_forcing=False, decode_lemma=lemma, max_len=MAXL)
        lp = {t: torch.log_softmax(logits[t], -1) for t in TASKS}
        for t in TASKS:
            lp[t][..., PAD] = -1e9
        lp['UPOS'][..., NONE] = -1e9
        am = {t: lp[t].argmax(-1) for t in TASKS}
        if logmask is not None:
            bu, cd = constrained_decode(lp, logmask)
        if lemma:
            lchars = lem_logits.argmax(-1)
        for b, j in enumerate(idx):
            n = int(mask[b].sum())
            toks, toks_cd, gg = [], [], []
            for k in range(n):
                lemma_s = ''
                if lemma:
                    for c in lchars[b, k].tolist():
                        if c in (0, 3):
                            break
                        lemma_s += vocab.ichar.get(c, '')
                up = vocab.inv['UPOS'][am['UPOS'][b, k].item()]
                toks.append((lemma_s, up, fmt({a: vocab.inv[a][am[a][b, k].item()] for a in ATTRS})))
                if logmask is not None:
                    toks_cd.append((lemma_s, vocab.inv['UPOS'][bu[b, k].item()],
                                    fmt({a: vocab.inv[a][cd[a][b, k].item()] for a in ATTRS})))
                if gate is not None:
                    gg.append(round(gate[b, k].mean().item(), 4))
            out[j], outcd[j], gates[j] = toks, toks_cd, gg
    return out, outcd, gates


def active_em(model, vocab, sents):
    pred, _, _ = predict(model, vocab, sents, lemma=False)
    ok = []
    for s, p in zip(sents, pred):
        for t, pt in zip(s['tokens'], p):
            ok.append(token_scores(t, pt)['active'])
    return 100.0 * sum(ok) / len(ok)


def icr(pred, comp):
    bad = n = 0
    for sent in pred:
        for (_, up, fe) in sent:
            n += 1
            if any((up, v) not in comp[('UPOS', a)] for a, v in feats_dict(fe).items()):
                bad += 1
    return 100.0 * bad / max(1, n)


def train_stage(model, vocab, train_items, dev, epochs, lr, patience, rng, log, tag):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, fused=True)
    steps = epochs * math.ceil(len(train_items) / 32)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps))
    best, best_state, bad = -1.0, None, 0
    for ep in range(1, epochs + 1):
        model.train(); t0 = time.time(); tot = 0.0; nb = 0
        for batch in batches(train_items, 32, True, rng):
            chars, words, lem, mask, y = collate(batch)
            drop = (torch.rand(words.shape) < 0.1) & mask        # word dropout 0.1 (unknown-word id 1)
            words = words.masked_fill(drop, 1)
            logits, lem_logits, _ = model(chars, words, mask, lem, teacher_forcing=True)
            loss, parts = model.loss(logits, lem_logits, y, lem, mask)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += loss.item(); nb += 1
        dev_em = active_em(model, vocab, dev)
        log(f'[{tag}] epoch {ep:2d} loss {tot / nb:.4f} dev ActiveEM {dev_em:.2f} ({time.time() - t0:.0f}s)')
        if dev_em > best:
            best, bad = dev_em, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return best


def prepare(config, fold, silver_limit=0):
    """(model -- o'qitilmagan, lug'atlar, moslik munosabati, avtomatik annotatsiyali, etalon + lemma, dev, test gaplari)"""
    cfg, f = CONFIGS[config], D['folds'][fold]
    gold = [SENT[i] for i in f['train']]
    dev = [SENT[i] for i in f['dev']]
    test = [SENT[i] for i in f['test']]
    lem_only = [dict(s, lemma_only=True) for s in D['sentences']['UzUDT_train']]
    silver = []
    if cfg['silver'] == 'new':
        silver = json.load(open(os.path.join(HERE, 'data', f'silver_new_f{fold}.json'), encoding='utf-8'))
    elif cfg['silver'] == 'old':
        silver = json.load(open(os.path.join(HERE, 'data', 'silver_old.json'), encoding='utf-8'))
    if silver_limit:
        silver = silver[:silver_limit]
    vocab = Vocab(gold + lem_only, silver)
    comp = compat_from(gold, vocab)
    sizes = {t: len(vocab.labels[t]) for t in TASKS}
    model = ContextModel(len(vocab.chars) + 4, len(vocab.words) + 2, sizes, TASKS, compat=comp, label_vocabs=vocab.labels,
                         fusion=cfg['fusion'], use_cons=cfg['cons'])
    return model, vocab, comp, silver, gold, lem_only, dev, test


def checkpoint(config, fold):
    return os.path.join(HERE, 'checkpoints', f'model_{config}_f{fold}.pt')


def run(config, fold, log=print, max1=5, max2=35, silver_limit=0):
    seed = D['folds'][fold]['seed']
    random.seed(seed); torch.manual_seed(seed)
    rng = random.Random(seed)
    model, vocab, comp, silver, gold, lem_only, dev, test = prepare(config, fold, silver_limit)
    n_par = sum(p.numel() for p in model.parameters())
    log(f'[{config} f{fold}] gold {len(gold)} (+{len(lem_only)} lemma-only), dev {len(dev)}, test {len(test)}, '
        f'silver {len(silver)}, params {n_par}')
    t0 = time.time()
    if silver:
        s_items = [vocab.encode(s) for s in silver]
        train_stage(model, vocab, s_items, dev, max1, 1.5e-4, 99, rng, log, f'{config} f{fold} stage1')
    g_items = [vocab.encode(s) for s in gold + lem_only]
    best = train_stage(model, vocab, g_items, dev, max2, 3e-4, 6, rng, log, f'{config} f{fold} stage2')
    train_time = time.time() - t0
    t1 = time.time()
    pred, pred_cd, gates = predict(model, vocab, test, comp=comp)
    test_time = time.time() - t1                             # tezlik oddiy rejimda o'lchanadi
    state = {k: v.clone() for k, v in model.state_dict().items()}
    pred, pred_cd, gates = predict(model, vocab, test, comp=comp, exact=True)
    upred, _, _ = predict(model, vocab, D['sentences']['UzUDT_test'], exact=True)
    seen = {norm(t['form']) for s in gold for t in s['tokens']}
    rows = collections.defaultdict(list); rows_cd = collections.defaultdict(list)
    for s, p, pc in zip(test, pred, pred_cd):
        for t, a, b in zip(s['tokens'], p, pc):
            for r_, x in ((rows, a), (rows_cd, b)):
                r = token_scores(t, x); r['content'] = is_content(t); r['oov'] = norm(t['form']) not in seen
                r_[s['src']].append(r); r_['ALL'].append(r)
    urows = []
    for s, p in zip(D['sentences']['UzUDT_test'], upred):
        for t, x in zip(s['tokens'], p):
            r = token_scores(t, (x[0], None, None)); r['content'] = is_content(t); r['oov'] = False
            urows.append(r)
    res = {'config': config, 'fold': fold, 'seed': seed, 'dev_active_em': best, 'params': n_par,
           'train_time_s': train_time, 'test_tokens_per_s': sum(len(s['tokens']) for s in test) / test_time,
           'metrics': {k: summarise(v) for k, v in rows.items()},
           'metrics_cd': {k: summarise(v) for k, v in rows_cd.items()},
           'uzudt_test': summarise(urows), 'icr': icr(pred, comp), 'icr_cd': icr(pred_cd, comp),
           'pred': {s['id']: p for s, p in zip(test, pred)}, 'pred_cd': {s['id']: p for s, p in zip(test, pred_cd)},
           'gates': {s['id']: g for s, g in zip(test, gates)},
           'pred_uzudt': {s['id']: [x[0] for x in p] for s, p in zip(D['sentences']['UzUDT_test'], upred)}}
    m = res['metrics']['ALL']
    log(f"[{config} f{fold}] TEST strict {m['strict']:.2f} active {m['active']:.2f} upos {m['upos']:.2f} "
        f"lemma(content) {m['lemma_content']:.2f}  ICR {res['icr']:.2f} -> CD {res['icr_cd']:.2f}  "
        f"UzUDT lemma {res['uzudt_test']['lemma_content']:.2f}  ({train_time / 60:.1f} min)")
    return res, state


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='full')
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--max1', type=int, default=5)
    ap.add_argument('--max2', type=int, default=35)
    ap.add_argument('--silver_limit', type=int, default=0)
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    torch.set_num_threads(a.threads)
    od = os.path.join(HERE, 'results', 'm2')
    os.makedirs(od, exist_ok=True)
    logf = open(os.path.join(od, f'log_{a.config}{a.tag}_f{a.fold}.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True); logf.write(msg + '\n'); logf.flush()
    res, state = run(a.config, a.fold, log, a.max1, a.max2, a.silver_limit)
    json.dump(res, open(os.path.join(od, f'{a.config}{a.tag}_f{a.fold}.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    os.makedirs(os.path.join(HERE, 'checkpoints'), exist_ok=True)
    torch.save(state, checkpoint(a.config + a.tag, a.fold))
