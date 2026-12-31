"""M2: gap kontekstida so'z darajasidagi tahlillar orasidan tanlash.

Har bir t-so'z uchun so'z darajasi (M1 + qo'shimcha jadvali + so'zshakl xotirasi) chekli A(t) to'plamni beradi:
har bir element -- to'liq tahlil (lemma, so'z turkumi, 13 belgi), o'qitish ma'lumotlarida uchragan to'plam.
Tahlil a ning bahosi (asosiy variant -- 'gate', kontekst-morfologiya darvozasi bilan):
    s(a) = pi(a) + g_t < W_c h_t , e(a) > + (1 - g_t) ( < W_m m_t , e(a) > + gamma . phi(a) + gamma_0 )
  pi(a)  -- so'z darajasidagi qaror (xotiradagi va jadvaldagi nisbiy chastotalar): tuzatishlar nolga teng
            bo'lsa, model aynan so'z darajasidagi tahlilni beradi;
  h_t    -- gapdagi kontekst: BiLSTM([so'z embeddingi ; belgilar CNN]);
  m_t    -- so'zning belgilar tasviri (morfologik tarmoq), g_t = sigmoid(w_g . [h_t ; m_t] + b_g) -- darvoza;
  e(a)   -- tahlil belgilari embeddinglari yig'indisi.
Javob -- A(t) dagi eng katta baholi tahlil (aniq tanlov). Chiqish har doim uchragan to'liq tahlil, shuning uchun
grammatik nomuvofiq kombinatsiya bo'lmaydi.
Darvozaning xususiy hollari va ablatsiyalar: 'context' (g_t = 1, faqat kontekstli tuzatish), 'sum' (g_t = 1/2,
teng ulushli yig'indi), 'morph' (g_t = 0, faqat morfologik tuzatish), 'prior' (o'qitilmagan so'z darajasidagi
qaror), 'no_word_model' (nomzodlar M1 modelsiz).
"""
import math
import os
import random
import time

import torch
import torch.nn as nn

from .metrics import ATTRS, NONE, bundle, feats_string, score_token
from .text import normalize
from .word_analysis import WordAnalyser, N_PHI
from .word_model import TIE

VARIANTS = {
    'context':       ('context', True),
    'gate':          ('gate', True),
    'sum':           ('sum', True),
    'morph':         ('morph', True),
    'prior':         ('prior', True),
    'no_word_model': ('context', False),
}


class CharCNN(nn.Module):
    """So'z harflari ustida kengligi 3, 5, 7 bo'lgan svertkalar va maksimal pooling."""

    def __init__(self, n_chars, emb=64, filters=128, widths=(3, 5, 7), dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(n_chars, emb, padding_idx=0)
        self.drop = nn.Dropout(dropout)
        self.convs = nn.ModuleList([nn.Conv1d(emb, filters, w, padding=w // 2) for w in widths])
        self.out_dim = filters * len(widths)

    def forward(self, chars):                      # (B, S, W) -> (B, S, out_dim)
        B, S, W = chars.shape
        x = self.drop(self.emb(chars.view(B * S, W))).transpose(1, 2)
        h = torch.cat([torch.relu(conv(x)).max(dim=2).values for conv in self.convs], dim=-1)
        return h.view(B, S, self.out_dim)


class ContextScorer(nn.Module):
    def __init__(self, n_chars, n_words, label_sizes, fusion='context', d=256, dropout=0.3):
        super().__init__()
        self.fusion = fusion
        self.char = CharCNN(n_chars, dropout=dropout)
        self.word = nn.Embedding(n_words, 128, padding_idx=0)
        self.lstm = nn.LSTM(128 + self.char.out_dim, d // 2, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.labels = nn.ModuleList([nn.Embedding(n + 1, d) for n in label_sizes])
        self.w_ctx = nn.Linear(d, d, bias=False)
        nn.init.normal_(self.w_ctx.weight, std=0.01)
        if fusion in ('gate', 'sum', 'morph'):
            self.morph = nn.Sequential(nn.Linear(self.char.out_dim, d), nn.GELU(), nn.Dropout(dropout),
                                       nn.Linear(d, d), nn.LayerNorm(d))
            self.w_morph = nn.Linear(d, d, bias=False)
            nn.init.normal_(self.w_morph.weight, std=0.01)
            self.phi = nn.Linear(N_PHI, 1)
            nn.init.zeros_(self.phi.weight)
            nn.init.zeros_(self.phi.bias)
        if fusion == 'gate':
            self.gate = nn.Linear(2 * d, 1)

    @staticmethod
    def prior(phi):
        """So'z darajasidagi qaror: avval xotira, keyin jadval, jadvalning aniqroq kaliti ustun."""
        return 3 * torch.log(1e-3 + phi[:, 0]) + torch.log(1e-3 + phi[:, 4]) - 20 * phi[:, 8]

    def forward(self, chars, words, mask, cb, cs, cl, phi):
        """cb, cs -- har bir nomzodning gap va so'z indekslari, cl -- belgilar id lari (C, 14), phi -- (C, N_PHI).
        Natija: nomzodlar baholari va darvoza qiymatlari."""
        prior = self.prior(phi)
        if self.fusion == 'prior':
            return prior, torch.zeros_like(prior)
        hc = self.char(chars)
        h = self.drop(self.lstm(self.drop(torch.cat([self.word(words), hc], -1)))[0])
        e = sum(emb(cl[:, j]) for j, emb in enumerate(self.labels))
        s_ctx = (self.w_ctx(h[cb, cs]) * e).sum(-1)
        if self.fusion == 'context':
            return prior + s_ctx, torch.ones_like(prior)
        hm = self.morph(hc)[cb, cs]
        s_morph = (self.w_morph(hm) * e).sum(-1) + self.phi(phi).squeeze(-1)
        if self.fusion == 'morph':
            return prior + s_morph, torch.zeros_like(prior)
        if self.fusion == 'sum':
            return prior + s_ctx + s_morph, torch.full_like(prior, 0.5)
        g = torch.sigmoid(self.gate(torch.cat([h[cb, cs], hm], -1))).squeeze(-1)
        return prior + g * s_ctx + (1 - g) * s_morph, g


class Encoder:
    """Harflar, so'zlar va tahlil belgilari lug'atlari."""

    def __init__(self, train_sentences, candidate_sets):
        chars, words = set(), {}
        for s in train_sentences:
            for t in s['tokens']:
                chars.update(t['form'])
                w = normalize(t['form'])
                words[w] = words.get(w, 0) + 1
        self.chars = {c: i + 2 for i, c in enumerate(sorted(chars))}          # 0 to'ldiruvchi, 1 notanish
        self.words = {w: i + 2 for i, w in enumerate(sorted(w for w, n in words.items() if n >= 2))}
        values = [set() for _ in range(1 + len(ATTRS))]
        for sets in candidate_sets:
            for sent in sets:
                for tok in sent:
                    for b, _, _ in tok:
                        for j, v in enumerate(b):
                            values[j].add(v)
        self.labels = [{v: i + 1 for i, v in enumerate(sorted(vs))} for vs in values]  # 0 -- notanish qiymat

    def to_dict(self):
        return {'chars': self.chars, 'words': self.words, 'labels': self.labels}

    @classmethod
    def from_dict(cls, d):
        enc = cls.__new__(cls)
        enc.chars, enc.words, enc.labels = d['chars'], d['words'], d['labels']
        return enc

    def sentence(self, forms, cands, gold=None):
        ch = [[self.chars.get(c, 1) for c in f[:24]] or [1] for f in forms]
        wd = [self.words.get(normalize(f), 1) for f in forms]
        cl = [[([self.labels[j].get(v, 0) for j, v in enumerate(b)], phi) for b, _, phi in tc] for tc in cands]
        if gold is None:
            gold_idx = [-1] * len(forms)
        else:
            gold_idx = []
            for g, tc in zip(gold, cands):
                hit = [j for j, (b, _, _) in enumerate(tc) if b == g]
                gold_idx.append(hit[0] if hit else -1)
        return ch, wd, cl, gold_idx


def collate(batch):
    B, S = len(batch), max(len(b[1]) for b in batch)
    W = max(max(len(c) for c in b[0]) for b in batch)
    chars = torch.zeros(B, S, max(W, 7), dtype=torch.long)
    words = torch.zeros(B, S, dtype=torch.long)
    mask = torch.zeros(B, S, dtype=torch.bool)
    cb, cs, cl, phi, owner, gold = [], [], [], [], [], []
    tok = 0
    for i, (ch, wd, cands, gidx) in enumerate(batch):
        n = len(wd)
        mask[i, :n] = True
        words[i, :n] = torch.tensor(wd)
        for j in range(n):
            chars[i, j, :len(ch[j])] = torch.tensor(ch[j])
            for labels, p in cands[j]:
                cb.append(i); cs.append(j); cl.append(labels); phi.append(p); owner.append(tok)
            gold.append(gidx[j])
            tok += 1
    t = lambda a, dt=torch.long: torch.tensor(a, dtype=dt)
    return chars, words, mask, t(cb), t(cs), t(cl), t(phi, torch.float), t(owner), gold


def first_index(owner):
    """Har bir so'zning birinchi nomzodi qaysi o'rinda turadi."""
    first = {}
    for i, o in enumerate(owner.tolist()):
        first.setdefault(o, i)
    return first


def log_softmax_by_token(scores, owner, n_tokens):
    with torch.no_grad():
        mx = torch.full((n_tokens,), -1e9).scatter_reduce(0, owner, scores, reduce='amax')
    ex = torch.exp(scores - mx[owner])
    den = torch.zeros(n_tokens).index_add(0, owner, ex)
    return scores - mx[owner] - torch.log(den[owner])


@torch.no_grad()
def choose(net, items, cand_sets, batch_size=32, exact=False):
    """Har bir so'z uchun eng yuqori baholi nomzod: (lemma, upos, feats) va darvoza qiymati."""
    net.eval()
    out, gates = [], []
    for i in range(0, len(items), batch_size):
        batch = items[i:i + batch_size]
        chars, words, mask, cb, cs, cl, phi, owner, gold = collate(batch)
        scores, g = net(chars, words, mask, cb, cs, cl, phi.double() if exact else phi)
        best, tie = {}, TIE if exact else 0.0
        for ci, (o, v) in enumerate(zip(owner.tolist(), scores.tolist())):
            if o not in best or v > best[o][0] + tie:
                best[o] = (v, ci)
        first = first_index(owner)
        k = 0
        for b, item in enumerate(batch):
            sent, sent_g = [], []
            for j in range(len(item[1])):
                ci = best[k][1]
                bnd, lemma, _ = cand_sets[i + b][j][ci - first[k]]
                sent.append((lemma, bnd[0], feats_string(bnd)))
                sent_g.append(round(g[ci].item(), 4))
                k += 1
            out.append(sent)
            gates.append(sent_g)
    return out, gates


def strict_accuracy(pred, sentences):
    ok = [score_token(t, p)['strict'] for s, ps in zip(sentences, pred) for t, p in zip(s['tokens'], ps)]
    return 100.0 * sum(ok) / len(ok)


def jackknife_candidates(word_model, train, use_word_model, seed, parts=5):
    """O'qitish gaplarining nomzodlari: har bir bo'lak qolgan bo'laklardan qurilgan xotira va jadval bilan
    tahlil qilinadi -- shunda notanish so'zlar test sharoitidagi kabi uchraydi."""
    order = list(range(len(train)))
    random.Random(seed).shuffle(order)
    out = [None] * len(train)
    for p in range(parts):
        held = set(order[p::parts])
        analyser = WordAnalyser(word_model, [train[i] for i in range(len(train)) if i not in held], use_word_model)
        for i in held:
            out[i] = analyser.candidates([t['form'] for t in train[i]['tokens']])
    return out


class ContextModel:
    def __init__(self, word_model, train_sentences, variant='context'):
        self.variant = variant
        self.fusion, self.use_word_model = VARIANTS[variant]
        self.word_model = word_model
        self.analyser = WordAnalyser(word_model, train_sentences, self.use_word_model)
        self.encoder = None
        self.net = None
        self.is_exact = False

    def exact(self):
        """Aniq rejim: float64 (WordModel.exact ga qarang)."""
        self.net.double()
        self.is_exact = True
        return self

    def build(self, encoder):
        self.encoder = encoder
        self.net = ContextScorer(len(encoder.chars) + 2, len(encoder.words) + 2, [len(m) for m in encoder.labels],
                                 self.fusion)

    def analyse(self, forms):
        """Bitta gap (so'zshakllar ro'yxati) -> [(lemma, upos, feats)]."""
        cands = self.analyser.candidates(forms)
        item = self.encoder.sentence(forms, cands)
        pred, _ = choose(self.net, [item], [cands], exact=self.is_exact)
        return pred[0]

    def save(self, path, meta=None):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({'variant': self.variant, 'fusion': self.net.fusion, 'encoder': self.encoder.to_dict(),
                    'state': self.net.state_dict(), 'meta': meta or {}}, path)

    @classmethod
    def load(cls, path, word_model, train_sentences):
        ckpt = torch.load(path, weights_only=True)
        model = cls(word_model, train_sentences, ckpt['variant'])
        model.build(Encoder.from_dict(ckpt['encoder']))
        model.net.load_state_dict(ckpt['state'])
        model.net.fusion = ckpt['fusion']          # 'prior' -- dev da o'qitilmagan qaror tanlangan bo'lsa
        model.net.eval()
        return model


def train(model, train, dev, seed, epochs=40, patience=8, lr=5e-4, batch_size=16, log=print):
    """O'qitish: oltin tahlil nomzodlar orasida bo'lgan so'zlarda kross-entropiya.
    0-davr -- o'qitilmagan so'z darajasidagi qaror; dev da undan yaxshi davr bo'lmasa, o'shani qoldiramiz."""
    t0 = time.time()
    c_train = jackknife_candidates(model.word_model, train, model.use_word_model, seed)
    c_dev = [model.analyser.candidates([t['form'] for t in s['tokens']]) for s in dev]
    model.build(Encoder(train, [c_train, c_dev]))
    enc, net = model.encoder, model.net

    def items(sents, cands):
        return [enc.sentence([t['form'] for t in s['tokens']], c, [bundle(t['upos'], t['feats']) for t in s['tokens']])
                for s, c in zip(sents, cands)]
    it_train, it_dev = items(train, c_train), items(dev, c_dev)
    covered = sum(g >= 0 for it in it_train for g in it[3]) / sum(len(it[3]) for it in it_train)
    log(f'nomzodlar {time.time() - t0:.0f} s da tuzildi; o\'qitish so\'zlarining {100 * covered:.1f}% ida '
        f'to\'g\'ri tahlil nomzodlar orasida; parametrlar {sum(p.numel() for p in net.parameters())}')

    fusion = net.fusion
    net.fusion = 'prior'
    best = strict_accuracy(choose(net, it_dev, c_dev)[0], dev)
    net.fusion = fusion
    best_state, use_prior, bad = None, True, 0
    log(f'davr  0 (so\'z darajasidagi qaror): dev strict {best:.2f}')
    if model.variant == 'prior':
        epochs = 0
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * math.ceil(len(it_train) / batch_size)))
    rng = random.Random(seed)
    for epoch in range(1, epochs + 1):
        net.train()
        order = list(range(len(it_train)))
        rng.shuffle(order)
        total, t1 = 0.0, time.time()
        for i in range(0, len(order), batch_size):
            chars, words, mask, cb, cs, cl, phi, owner, gold = collate([it_train[j] for j in order[i:i + batch_size]])
            words = words.masked_fill((torch.rand(words.shape) < 0.1) & mask, 1)     # so'z dropout
            scores, _ = net(chars, words, mask, cb, cs, cl, phi)
            logp = log_softmax_by_token(scores, owner, len(gold))
            first = first_index(owner)
            targets = [first[o] + g for o, g in enumerate(gold) if g >= 0]
            if not targets:
                continue
            loss = -logp[torch.tensor(targets)].mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item()
        acc = strict_accuracy(choose(net, it_dev, c_dev)[0], dev)
        log(f'davr {epoch:2d}: loss {total:.2f}, dev strict {acc:.2f} ({time.time() - t1:.0f} s)')
        if acc >= best:
            best, bad, use_prior = acc, 0, False
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    if use_prior:
        net.fusion = 'prior'
    net.eval()
    return best, use_prior


def predict(model, sentences):
    """Gaplar ro'yxati -> bashoratlar, darvoza qiymatlari va nomzodlar to'plamlari."""
    cands = [model.analyser.candidates([t['form'] for t in s['tokens']]) for s in sentences]
    items = [model.encoder.sentence([t['form'] for t in s['tokens']], c) for s, c in zip(sentences, cands)]
    pred, gates = choose(model.net, items, cands, exact=model.is_exact)
    return pred, gates, cands
