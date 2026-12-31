"""Model 2: contextual morphological analyser with adaptive context-morphology gating (the article's architecture).

  h_char = CharCNN(w)                          (widths 3, 5, 7 -> 384)
  h_ctx  = Transformer([e_tok ; h_char])       (3 layers, d = 256, 4 heads)
  h_morph = f_morph(h_char)
  g = sigma(W_g [h_ctx ; h_morph] + b_g),  h = g * h_ctx + (1 - g) * h_morph        (fusion = 'gate')
  14 softmax heads (UPOS + 13 features, <NONE> state) + character GRU lemma decoder
  L = sum_k [ L_focal^k / (2 s_k^2) + log s_k ] + [ 2 L_lemma / (2 s_l^2) + log s_l ] + lambda_cons * L_cons
Ablations: fusion = 'concat' (fixed concatenation), 'ctx' (context only), 'morph' (morphology only); use_cons=False."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .char_encoder import CharCNNEncoder
from .contextual_encoder import CompactTransformerEncoder
from .morph_encoder import MorphEncoder
from .gating import AdaptiveGating
from .consistency import ConsistencyRegularizer
from .focal_loss import FocalLoss
from .lemma_decoder import LemmaDecoder

PAD, NONE = 0, 1


class Head(nn.Module):
    def __init__(self, d, c, hid=128, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hid), nn.GELU(), nn.LayerNorm(hid), nn.Dropout(dropout), nn.Linear(hid, c))

    def forward(self, x):
        return self.net(x)


class ContextModel(nn.Module):
    def __init__(self, n_chars, n_words, label_sizes, tasks, compat=None, label_vocabs=None, fusion='gate', use_cons=True,
                 char_dim=64, filters=128, kernels=(3, 5, 7), tok_dim=128, d=256, heads=4, ff=512, layers=3, dropout=0.3,
                 lambda_cons=0.1, none_weight=0.1, gamma=2.0):
        super().__init__()
        self.tasks, self.fusion, self.lambda_cons, self.gamma = tasks, fusion, lambda_cons, gamma
        self.char = CharCNNEncoder(n_chars, char_dim, filters, list(kernels), dropout)
        self.tok = nn.Embedding(n_words, tok_dim, padding_idx=0)
        cd = self.char.out_dim
        self.ctx = CompactTransformerEncoder(tok_dim + cd, d, heads, ff, layers, dropout)
        self.morph = MorphEncoder(cd, d, dropout)
        if fusion == 'gate':
            self.gate = AdaptiveGating(d, d, d, dropout)
        elif fusion == 'concat':
            self.cat = nn.Sequential(nn.Linear(2 * d, d), nn.LayerNorm(d))
        self.heads = nn.ModuleDict({t: Head(d, label_sizes[t], dropout=dropout) for t in tasks})
        self.lemma = LemmaDecoder(n_chars, char_dim, d, dropout)
        self.log_var = nn.ParameterDict({t: nn.Parameter(torch.zeros(())) for t in list(tasks) + ['lemma']})
        for t in tasks:
            a = torch.ones(label_sizes[t]); a[NONE] = none_weight
            self.register_buffer('alpha_' + t, a)
        self.cons = ConsistencyRegularizer(compat, label_vocabs) if (use_cons and compat) else None

    def encode(self, chars, words, mask):
        hc = self.char(chars)
        h_ctx = self.ctx(torch.cat([self.tok(words), hc], -1), mask=~mask)
        gate = None
        if self.fusion == 'ctx':
            return h_ctx, None
        h_m = self.morph(hc)
        if self.fusion == 'morph':
            return h_m, None
        if self.fusion == 'concat':
            return self.cat(torch.cat([h_ctx, h_m], -1)), None
        o = self.gate(h_ctx, h_m)
        return o['h'], o['gate']

    def forward(self, chars, words, mask, lemma_tgt=None, teacher_forcing=True, decode_lemma=True, max_len=30):
        h, gate = self.encode(chars, words, mask)
        logits = {t: self.heads[t](h) for t in self.tasks}
        lem = self.lemma(h, lemma_tgt, mask, max_len=max_len, teacher_forcing=teacher_forcing) if decode_lemma else None
        return logits, lem, gate

    def loss(self, logits, lem_logits, targets, lemma_tgt, mask):
        total, parts = 0.0, {}
        for t in self.tasks:
            y = targets[t]
            if not (y != PAD).any():
                continue
            fl = FocalLoss(self.gamma, getattr(self, 'alpha_' + t), ignore_index=PAD)(logits[t].reshape(-1, logits[t].size(-1)),
                                                                                      y.reshape(-1))
            s = self.log_var[t].clamp(-3, 3)                    # s = log sigma^2
            total = total + 0.5 * torch.exp(-s) * fl + 0.5 * s
            parts[t] = fl.item()
        if lem_logits is not None and (lemma_tgt != PAD).any():
            ll = F.cross_entropy(lem_logits.reshape(-1, lem_logits.size(-1)), lemma_tgt.reshape(-1), ignore_index=PAD)
            s = self.log_var['lemma'].clamp(-3, 3)
            total = total + torch.exp(-s) * ll + 0.5 * s        # 2 L / (2 sigma^2) + log sigma
            parts['lemma'] = ll.item()
        if self.cons is not None:
            c = self.cons(logits, mask=mask)
            total = total + self.lambda_cons * c
            parts['cons'] = c.item()
        return total, parts
