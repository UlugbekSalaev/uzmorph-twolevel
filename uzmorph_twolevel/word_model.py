"""M1: so'z darajasidagi CSE bilan cheklangan neyron morfologik analizator.

Nomzod c = (k, e, rho, r) ning bahosi:
  s(w, c) = u(w, k) + <P h(w, k), v_e> + beta_rho + <alpha, psi(c)>
  h(w, k) -- belgilar BiLSTM ining o'zakdan keyingi oldinga holati va qo'shimcha boshidagi orqaga holati,
  v_e     -- CSE yozuvi grammatik belgilarining embeddinglari yig'indisi (+ yozuv embeddingi),
  beta    -- o'zakni tiklash turi (FREE nomzodlar uchun alohida jarima),
  psi     -- lug'at belgilari (o'zak lug'atda bormi, so'z turkumi mosmi, ...).
P(c | w) = softmax Omega(w) bo'yicha; javob -- Omega(w) dagi eng katta baholi nomzod (aniq tanlov).
O'qitish: oltin o'zakka mos nomzodlar ehtimollari yig'indisining logarifmini maksimallashtirish.
"""
import os
import random
import time

import torch
import torch.nn as nn

from .cse import CandidateGenerator, FEATURE_SIZES, ZERO, FREE

ALPHABET = list("abcdefghijklmnopqrstuvwxyz'")
PAD, BOS, EOS = 0, 1, 2
CHAR_INDEX = {c: i + 3 for i, c in enumerate(ALPHABET)}
N_LEX = 8
POS_MATCH = {'NOUN': {'NOUN', 'ADJ', 'PRN', 'NUM', 'ADV', 'IMIT'}, 'VERB': {'VERB', 'AUX'},
             'ADJ': {'ADJ', 'NOUN'}, 'NUM': {'NUM'}, 'PRN': {'PRN'}, 'ADV': {'ADV', 'ADJ'}}

# variantlar: asosiy model va ablatsiyalar
VARIANTS = {
    'main':           dict(soft=True, restore=True, use_entry=True, use_lex=True, unconstrained=False, real=True),
    'hard':           dict(soft=False, restore=True, use_entry=True, use_lex=True, unconstrained=False, real=True),
    'no_lexicon':     dict(soft=True, restore=True, use_entry=True, use_lex=False, unconstrained=False, real=True),
    'no_cse_feats':   dict(soft=True, restore=True, use_entry=False, use_lex=True, unconstrained=False, real=True),
    'no_restore':     dict(soft=True, restore=False, use_entry=True, use_lex=True, unconstrained=False, real=True),
    'unconstrained':  dict(soft=False, restore=False, use_entry=False, use_lex=True, unconstrained=True, real=True),
    'synthetic_only': dict(soft=True, restore=True, use_entry=True, use_lex=True, unconstrained=False, real=False),
}


def make_generator(variant, entries=None, lexicon=None):
    v = VARIANTS[variant]
    return CandidateGenerator(entries, lexicon, restore=v['restore'], elision=v['restore'], soft=v['soft'],
                              unconstrained=v['unconstrained'])


def lexicon_features(gen, w, cand, use_lex=True):
    k, ei, rho, stem = cand
    if not use_lex:
        return [0.0] * (N_LEX - 3) + [len(stem) / 10.0, (len(w) - k) / 10.0, 1.0 if ei == ZERO else 0.0]
    pos = gen.lexicon.get(stem, set())
    in_lex = 1.0 if pos else 0.0
    if ei in (ZERO, FREE):
        pos_ok, lexical = in_lex, 0.0
    else:
        e = gen.entries[ei]
        pos_ok = 1.0 if pos & POS_MATCH.get(e['pos'], set()) else 0.0
        lexical = 1.0 if e['lexical'] else 0.0
    return [in_lex, pos_ok, in_lex * (1.0 if rho > 0 else 0.0), lexical, 1.0 if len(stem) <= 2 else 0.0,
            len(stem) / 10.0, (len(w) - k) / 10.0, 1.0 if ei == ZERO else 0.0]


class WordScorer(nn.Module):
    def __init__(self, n_entries, emb=48, hid=128, d=64, use_entry=True, use_lex=True, n_rho=5):
        super().__init__()
        self.use_entry, self.use_lex, self.hid = use_entry, use_lex, hid
        self.emb = nn.Embedding(len(ALPHABET) + 4, emb, padding_idx=PAD)
        self.lstm = nn.LSTM(emb, hid, batch_first=True, bidirectional=True)
        self.cut = nn.Sequential(nn.Linear(2 * hid, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 1))
        self.proj = nn.Sequential(nn.Linear(2 * hid, d), nn.Tanh())
        self.feat_emb = nn.ModuleList([nn.Embedding(n, d) for n in FEATURE_SIZES])
        self.entry_emb = nn.Embedding(n_entries + 1, d)
        nn.init.zeros_(self.entry_emb.weight)
        self.rho = nn.Embedding(n_rho, 1)           # 0..3 tiklash turlari, 4 = FREE
        nn.init.zeros_(self.rho.weight)
        self.lex = nn.Linear(N_LEX, 1, bias=False)
        nn.init.zeros_(self.lex.weight)

    def forward(self, chars, cb, ck, ce, cr, clex, cfeat):
        """chars (B, L); har bir nomzod uchun: so'z indeksi cb, kesish ck, yozuv ce, tiklash cr,
        lug'at belgilari clex, CSE belgilari cfeat. Natija: nomzodlar baholari (C,)."""
        h, _ = self.lstm(self.emb(chars))
        fwd, bwd = h[..., :self.hid], h[..., self.hid:]
        rep = torch.cat([fwd[cb, ck], bwd[cb, ck + 1]], dim=-1)
        score = self.cut(rep).squeeze(-1)
        if self.use_entry:
            v = self.entry_emb(ce)
            for j, emb in enumerate(self.feat_emb):
                v = v + emb(cfeat[:, j])
            score = score + (self.proj(rep) * v).sum(-1)
        score = score + self.rho(cr).squeeze(-1)
        if self.use_lex:
            score = score + self.lex(clex).squeeze(-1)
        return score


def make_batch(gen, words, cands_list, use_lex=True):
    L = max(len(w) for w in words) + 2
    chars = torch.zeros(len(words), L, dtype=torch.long)
    for i, w in enumerate(words):
        ids = [BOS] + [CHAR_INDEX[ch] for ch in w] + [EOS]
        chars[i, :len(ids)] = torch.tensor(ids)
    cb, ck, ce, cr, clex, cfeat, cpos = [], [], [], [], [], [], []
    no_feats = [0] * len(FEATURE_SIZES)
    n_entries = len(gen.entries)
    for i, (w, cands) in enumerate(zip(words, cands_list)):
        for j, c in enumerate(cands):
            k, ei, rho, stem = c
            special = ei in (ZERO, FREE)
            cb.append(i); ck.append(k); cpos.append(j)
            ce.append(n_entries if special else ei)
            cr.append(4 if ei == FREE else rho)
            clex.append(lexicon_features(gen, w, c, use_lex))
            cfeat.append(no_feats if special else gen.entries[ei]['feats'])
    t = lambda a, dt=torch.long: torch.tensor(a, dtype=dt)
    return chars, t(cb), t(ck), t(ce), t(cr), t(clex, torch.float), t(cfeat), t(cpos)


def score_table(scores, cb, cpos, n_words):
    """(so'z, nomzod) jadvali; bo'sh joylar -inf."""
    table = torch.full((n_words, int(cpos.max()) + 1), float('-inf'), dtype=scores.dtype)
    table[cb, cpos] = scores
    return table


TIE = 1e-9       # baholari shu farqdan yaqin nomzodlarning birinchisi tanlanadi (float64 rejimida)


class WordModel:
    """Nomzodlar generatori + neyron baholovchi."""

    def __init__(self, variant='main', gen=None):
        self.variant = variant
        v = VARIANTS[variant]
        self.gen = gen or make_generator(variant)
        self.use_lex = v['use_lex']
        self.net = WordScorer(len(self.gen.entries), use_entry=v['use_entry'], use_lex=v['use_lex'],
                              n_rho=5 if v['soft'] else 4)
        self.cache = {}
        self.is_exact = False

    def exact(self):
        """Aniq rejim: baholar ikkilangan aniqlikda (float64) hisoblanadi, shunda natija protsessor turiga va oqimlar soniga
        bog'liq bo'lmaydi. Ko'rsatkichlar shu rejimda hisoblanadi; o'qitish oddiy aniqlikda (float32) bajariladi."""
        self.net.double()
        self.is_exact, self.cache = True, {}
        return self

    @torch.no_grad()
    def tables(self, words, batch_size=256):
        """So'zlarni 256 tadan guruhlab baholaydi: (nomzodlar, baholar jadvali) ketma-ketligi."""
        self.net.eval()
        for i in range(0, len(words), batch_size):
            ws = words[i:i + batch_size]
            cands = [self.gen.candidates(w) for w in ws]
            chars, cb, ck, ce, cr, clex, cfeat, cpos = make_batch(self.gen, ws, cands, self.use_lex)
            if self.is_exact:
                clex = clex.double()
            yield cands, score_table(self.net(chars, cb, ck, ce, cr, clex, cfeat), cb, cpos, len(ws))

    def predict(self, words):
        """So'zlar ro'yxati -> eng yaxshi nomzodlar (k, yozuv, tiklash, o'zak)."""
        out = []
        for cands, table in self.tables(words):
            if self.is_exact:
                table = (table >= table.max(1, keepdim=True).values - TIE).int()
            out += [c[j] for c, j in zip(cands, table.argmax(1).tolist())]
        return out

    def analyse(self, words):
        """Takrorlanmas so'zlar uchun natijani eslab qoladi: {so'z: (k, yozuv, tiklash, o'zak)}."""
        todo = sorted({w for w in words if w not in self.cache})
        if todo:
            self.cache.update(zip(todo, self.predict(todo)))
        return {w: self.cache[w] for w in words}

    def lemma(self, w):
        return self.analyse([w])[w][3]

    def accuracy(self, items):
        pred = self.predict([x['w'] for x in items])
        return 100.0 * sum(p[3] == x['stem'] for p, x in zip(pred, items)) / max(1, len(items))

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({'variant': self.variant, 'state': self.net.state_dict()}, path)

    @classmethod
    def load(cls, path, gen=None):
        ckpt = torch.load(path, weights_only=True)
        model = cls(ckpt['variant'], gen)
        model.net.load_state_dict(ckpt['state'])
        model.net.eval()
        return model


def gold_candidates(x, cands):
    """Oltin tahlilga mos nomzodlar: sintetik so'zda (k, yozuv, o'zak) aniq ma'lum, real so'zda faqat o'zak."""
    if x.get('entry') is not None:
        exact = [i for i, c in enumerate(cands) if c[0] == x['k'] and c[1] == x['entry'] and c[3] == x['stem']]
        if exact:
            return exact
    return [i for i, c in enumerate(cands) if c[3] == x['stem']]


def train(model, synthetic, real, dev, rng, real_weight=5, epochs=12, batch_size=128, lr=2e-3, log=print):
    """Marginal haqiqatga o'xshashlik bo'yicha o'qitish; dev to'plamdagi eng yaxshi davr saqlanadi."""
    gen, net = model.gen, model.net
    data = []
    for x in synthetic + real * real_weight:
        cands = gen.candidates(x['w'])
        gold = gold_candidates(x, cands)
        if gold:
            data.append((x['w'], cands, gold))
    log(f'o\'qitish misollari {len(data)} (sintetik {len(synthetic)}, real {len(real)} x {real_weight}), dev {len(dev)}')
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    best, best_state, t0 = -1.0, None, time.time()
    for epoch in range(1, epochs + 1):
        net.train()
        rng.shuffle(data)
        total = 0.0
        for i in range(0, len(data), batch_size):
            chunk = data[i:i + batch_size]
            words = [d[0] for d in chunk]
            chars, cb, ck, ce, cr, clex, cfeat, cpos = make_batch(gen, words, [d[1] for d in chunk], model.use_lex)
            table = score_table(net(chars, cb, ck, ce, cr, clex, cfeat), cb, cpos, len(chunk))
            gold_table = torch.full_like(table, float('-inf'))
            for b, (_, _, gold) in enumerate(chunk):
                gold_table[b, gold] = table[b, gold]
            loss = (torch.logsumexp(table, 1) - torch.logsumexp(gold_table, 1)).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            total += loss.item() * len(chunk)
        acc = model.accuracy(dev)
        log(f'davr {epoch:2d}: loss {total / len(data):.4f}, dev aniqlik {acc:.2f} ({time.time() - t0:.0f} s)')
        if acc > best:
            best = acc
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    return best
