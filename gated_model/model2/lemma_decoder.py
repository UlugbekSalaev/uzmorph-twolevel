"""Belgi darajasidagi lemma dekoderi.

- O'qitishda dekoderga etalon lemma belgilari beriladi (teacher forcing). Baholash va foydalanishda u faqat o'zining
  oldingi bashoratiga tayanadi (free-running decoding).
- O'qitishda butun ketma-ketlik `nn.GRU` orqali bir marta o'tkaziladi va faqat haqiqiy tokenlar dekodlanadi, bo'sh
  (padding) o'rinlar hisoblanmaydi.

    P(l_i | w_i) = prod_t P(l_it | l_{i,<t}, h_i)
"""
import torch
import torch.nn as nn

BOS_ID = 2
EOS_ID = 3


class LemmaDecoder(nn.Module):
    """h_i vektoridan lemma belgilarini ketma-ket generatsiya qiladi."""

    def __init__(self, char_vocab_size: int, embed_dim: int = 64,
                 hidden_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        self.char_embed = nn.Embedding(char_vocab_size, embed_dim, padding_idx=0)
        self.proj_init = nn.Linear(hidden_dim, hidden_dim)
        self.gru = nn.GRU(embed_dim + hidden_dim, hidden_dim, batch_first=True)
        self.out = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, char_vocab_size),
        )
        self.hidden_dim = hidden_dim
        self.char_vocab_size = char_vocab_size
        self.packed = True

    def forward(self, h: torch.Tensor, target_lemma_chars: torch.Tensor = None,
                valid_mask: torch.Tensor = None, max_len: int = 30,
                teacher_forcing: bool = True) -> torch.Tensor:
        """
        h                 : (B, S, H) token tasvirlari
        target_lemma_chars: (B, S, L) gold lemma belgilari
        valid_mask        : (B, S) bool -- True bo'lgan o'rinlargina dekodlanadi
        teacher_forcing   : True bo'lsa gold belgilar kiritiladi (faqat o'qitish)

        Qaytaradi: (B, S, L, V) logitlar. Dekodlanmagan o'rinlar nol bilan
        to'ldiriladi -- ular yo'qotish funksiyasida ham, baholashda ham
        hisobga olinmaydi.
        """
        B, S, H = h.shape
        device = h.device

        if target_lemma_chars is not None:
            L = target_lemma_chars.size(2)
        else:
            L = max_len

        if valid_mask is None:
            valid_mask = torch.ones(B, S, dtype=torch.bool, device=device)

        flat_mask = valid_mask.reshape(B * S)
        idx = flat_mask.nonzero(as_tuple=True)[0]

        logits = h.new_zeros(B * S, L, self.char_vocab_size)
        if idx.numel() == 0:
            return logits.view(B, S, L, self.char_vocab_size)

        h_sel = h.reshape(B * S, H)[idx]              # (N, H)
        N = h_sel.size(0)
        h0 = torch.tanh(self.proj_init(h_sel)).unsqueeze(0)   # (1, N, H)

        if teacher_forcing and target_lemma_chars is not None and self.packed:
            # same computation as below, but padded steps of short lemmas are skipped (packed sequences):
            # the GRU states and logits of all real steps are identical, padded steps are ignored by the loss anyway
            tgt = target_lemma_chars.reshape(B * S, L)[idx]    # (N, L)
            lens = (tgt != 0).sum(1).clamp(min=1)
            bos = torch.full((N, 1), BOS_ID, dtype=torch.long, device=device)
            dec_in = torch.cat([bos, tgt[:, :-1]], dim=1)      # (N, L)
            x = torch.cat([self.char_embed(dec_in), h_sel.unsqueeze(1).expand(-1, L, -1)], dim=-1)
            pk = nn.utils.rnn.pack_padded_sequence(x, lens.cpu(), batch_first=True, enforce_sorted=False)
            out, _ = self.gru(pk, h0)
            lg = nn.utils.rnn.PackedSequence(self.out(out.data), out.batch_sizes, out.sorted_indices, out.unsorted_indices)
            sel_logits, _ = nn.utils.rnn.pad_packed_sequence(lg, batch_first=True, total_length=L)
        elif teacher_forcing and target_lemma_chars is not None:
            # Butun ketma-ketlik bir o'tishda: kirish = <BOS> + gold[:-1]
            tgt = target_lemma_chars.reshape(B * S, L)[idx]    # (N, L)
            bos = torch.full((N, 1), BOS_ID, dtype=torch.long, device=device)
            dec_in = torch.cat([bos, tgt[:, :-1]], dim=1)      # (N, L)
            emb = self.char_embed(dec_in)                      # (N, L, E)
            ctx = h_sel.unsqueeze(1).expand(-1, L, -1)         # (N, L, H)
            gru_out, _ = self.gru(torch.cat([emb, ctx], dim=-1), h0)
            sel_logits = self.out(gru_out)                     # (N, L, V)
        else:
            # Free-running: har qadamda modelning o'z bashorati kiritiladi
            step_in = torch.full((N,), BOS_ID, dtype=torch.long, device=device)
            hidden = h0
            ctx = h_sel.unsqueeze(1)                           # (N, 1, H)
            steps = []
            for _ in range(L):
                emb = self.char_embed(step_in).unsqueeze(1)    # (N, 1, E)
                gru_out, hidden = self.gru(torch.cat([emb, ctx], dim=-1), hidden)
                step_logit = self.out(gru_out)                 # (N, 1, V)
                steps.append(step_logit)
                step_in = step_logit.squeeze(1).argmax(dim=-1)
            sel_logits = torch.cat(steps, dim=1)               # (N, L, V)

        logits[idx] = sel_logits
        return logits.view(B, S, L, self.char_vocab_size)
