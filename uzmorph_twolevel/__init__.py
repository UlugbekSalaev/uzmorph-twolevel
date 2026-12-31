"""O'zbek tilidagi matnlarni morfologik tahlil qilish: so'z darajasidagi, suffikslar zanjirlari bilan cheklangan neyron
model (M1) va gap kontekstida to'liq tahlilni tanlovchi model (M2).

  from uzmorph_twolevel import load_models
  word, context = load_models()
  word.lemma('kitoblarimizdan')                                   # M1: so'zning o'zagi
  context.analyse(['Bolalar', 'maktabga', 'ketishdi', '.'])       # M2: [(lemma, so'z turkumi, belgilar), ...]
"""
import json
import os
import re


def tokenize(text):
    return re.findall(r"[\w'`\u2018\u2019\u02bb\u02bc-]+|[^\w\s]", text)


def load_models():
    """Barcha etalon ma'lumotlarda o'qitilgan yakuniy modellar (models/final): (M1, M2)."""
    from .context_model import ContextModel
    from .data import load_treebanks, sentence_index
    from .word_model import WordModel
    final = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models', 'final')
    word = WordModel.load(os.path.join(final, 'word_model.pt')).exact()
    info = json.load(open(os.path.join(final, 'info.json'), encoding='utf-8'))
    sents = sentence_index(load_treebanks())
    context = ContextModel.load(os.path.join(final, 'context_model.pt'), word, [sents[i] for i in info['train_sentences']]).exact()
    return word, context
