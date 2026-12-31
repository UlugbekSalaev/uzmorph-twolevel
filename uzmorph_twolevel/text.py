"""Matnni normallashtirish va CoNLL-U fayllarni o'qish."""
import re

# o', g' va tutuq uchun matnlarda uchraydigan turli belgilar
APOSTROPHES = '`‘’ʻʼ´ʹ'


def unify_apostrophes(text):
    for ch in APOSTROPHES:
        text = text.replace(ch, "'")
    return text.replace('­', '')


def normalize(word):
    """So'zni solishtirish uchun yagona ko'rinishga keltiradi (kichik harf, barcha tutuqlar ')."""
    w = unify_apostrophes(word.strip().lower())
    return w.replace('ö', "o'").replace('ğ', "g'").replace('ş', 'sh').replace('ç', 'ch')


def is_word(w):
    """Faqat lotin harflari va tutuqdan iborat so'z (son va tinish belgisi emas)."""
    return bool(re.fullmatch(r"[a-z']+", w)) and not w.startswith("'")


def strip_infinitive(lemma):
    """Fe'l lemmasidagi -moq/-mak qo'shimchasini olib tashlaydi: ko'rmoq -> ko'r."""
    if lemma.endswith(('moq', 'mak')) and len(lemma) > 4:
        return lemma[:-3]
    return lemma


def read_conllu(path):
    """Gaplar ro'yxati; har bir token: raw (asl ko'rinish), form, lemma, upos, feats."""
    sentences, tokens = [], []
    for line in open(path, encoding='utf-8'):
        line = line.rstrip('\r\n')
        if not line:
            if tokens:
                sentences.append(tokens)
                tokens = []
            continue
        if line.startswith('#'):
            continue
        cols = line.split('\t')
        if len(cols) < 10 or '-' in cols[0] or '.' in cols[0]:
            continue          # ko'p so'zli tokenlar va bo'sh tugunlar tahlil qilinmaydi
        tokens.append({'raw': cols[1], 'form': unify_apostrophes(cols[1]), 'lemma': unify_apostrophes(cols[2]),
                       'upos': cols[3], 'feats': cols[5]})
    if tokens:
        sentences.append(tokens)
    return sentences
