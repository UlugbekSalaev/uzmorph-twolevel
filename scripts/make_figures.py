"""Dissertatsiyadagi grafiklar: results/figures/*.png (barcha qiymatlar results/ dagi fayllardan olinadi)."""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from uzmorph_twolevel.paths import RESULTS as R
OUT = os.path.join(R, 'figures')
BLUE, LIGHT, GREY, AMBER, RED, INK = '#3E6E93', '#8DB0CC', '#A9B4BF', '#A6862C', '#B5524A', '#1A1A1A'
COMMA = FuncFormatter(lambda v, p: ('%g' % v).replace('.', ','))
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10.5, 'axes.edgecolor': '#666666', 'axes.linewidth': 0.8,
                     'axes.spines.top': False, 'axes.spines.right': False, 'xtick.color': INK, 'ytick.color': INK,
                     'axes.labelcolor': INK, 'axes.titlesize': 11.5, 'axes.titleweight': 'bold'})
SETS = ['UT', 'TueCL', 'UzUDT', 'UniMorph_noun', 'UniMorph_verb']
SET_NAMES = ['UT', 'TueCL', 'UzUDT', 'UniMorph\n(otlar)', 'UniMorph\n(fe’llar)']


def c(v, f='.1f'):
    return format(v, f).replace('.', ',')


def grid(ax, axis='y'):
    (ax.xaxis if axis == 'x' else ax.yaxis).set_major_formatter(COMMA)
    ax.grid(axis=axis, color='#E3E3E3', linewidth=0.7)
    ax.set_axisbelow(True)


def save(fig, name, scale=1.0):
    """scale < 1: smaller canvas with the same fonts, i.e. larger text in the thesis."""
    os.makedirs(OUT, exist_ok=True)
    if scale != 1.0:
        w, h = fig.get_size_inches()
        fig.set_size_inches(w * scale, h * scale)
    fig.savefig(os.path.join(OUT, name), dpi=300, facecolor='white', bbox_inches='tight')
    plt.close(fig)


def box(ax, x, y, w, h, text, color='#EEF3F7', edge=BLUE, size=9.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.08', facecolor=color,
                                edgecolor=edge, linewidth=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=size, color=INK,
            fontweight='bold' if bold else 'normal', linespacing=1.3)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='-|>', color='#555555', lw=1.2))


def two_level_diagram():
    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.set_xlim(0, 11); ax.set_ylim(0, 6.6); ax.axis('off')
    ax.text(0.2, 6.35, 'So‘z darajasidagi model ($\\mathcal{M}_1$)', fontsize=11, fontweight='bold', color=BLUE)
    box(ax, 0.2, 4.7, 1.8, 1.1, 'So‘zshakl w\n(masalan,\nyuragi)')
    box(ax, 2.5, 4.7, 2.5, 1.1, 'Nomzodlar Ω(w):\nsuffikslar zanjirlari,\nallomorf qoidalari,\no‘zakni tiklash')
    box(ax, 5.5, 4.7, 2.6, 1.1, 'Neyron baholash s(w, c):\nbelgilar BiLSTM, zanjir va\nlug‘at xususiyatlari')
    box(ax, 8.6, 4.7, 2.2, 1.1, 'Aniq tanlov\nĉ = argmax s(w, c)\n→ yurak + (S)i', color='#E6EEF5', bold=True)
    for x1, x2 in ((2.0, 2.5), (5.0, 5.5), (8.1, 8.6)):
        arrow(ax, x1, 5.25, x2, 5.25)
    ax.text(0.2, 3.85, 'Gap darajasidagi model ($\\mathcal{M}_2$)', fontsize=11, fontweight='bold', color=BLUE)
    box(ax, 0.2, 2.2, 1.8, 1.1, 'Gap\nS = (w₁, …, wₙ)')
    box(ax, 2.5, 2.2, 2.5, 1.1, 'Har bir so‘z uchun\ntahlillar A(t): xotira $\\mathcal{X}$\nva tavsiflar jadvali $T$')
    box(ax, 5.5, 2.2, 2.6, 1.1, 'Baholash (darvoza gₜ bilan):\nπ(a) + gₜ·kontekst +\n(1 − gₜ)·morfologiya')
    box(ax, 8.6, 2.2, 2.2, 1.1, 'Aniq tanlov âₜ:\nlemma, turkum,\natributlar', color='#E6EEF5', bold=True)
    for x1, x2 in ((2.0, 2.5), (5.0, 5.5), (8.1, 8.6)):
        arrow(ax, x1, 2.75, x2, 2.75)
    arrow(ax, 6.8, 4.7, 3.75, 3.3)
    ax.text(5.6, 3.75, 'o‘zak va qo‘shimcha', fontsize=9, color='#555555')
    box(ax, 2.2, 0.35, 6.2, 1.0, 'O‘qitish ma’lumotlari: etalon gaplar (lemma, turkum, atributlar),\nsuffikslar zanjiri jadvali (1444 zanjir), o‘zaklar lug‘ati (89 815 o‘zak)', color='#F6F6F6', edge=GREY, size=9)
    arrow(ax, 5.3, 1.35, 5.3, 2.2)
    save(fig, 'fig_two_level.png')


def word_vs_tools(S):
    systems = [('$\\mathcal{M}_1$', 'main', BLUE), ('UzMorphAnalyser', 'UzMorphAnalyser', LIGHT), ('uzmorph', 'uzmorph', GREY),
               ('NStemmer', 'NStemmer', '#C9CFD6'), ('UzbekStemmer', 'UzbekStemmer', '#E0E3E7')]
    W = S['word_independent']
    sets, names = SETS[:3], SET_NAMES[:3]  # UD treebanklari; UniMorph natijalari model variantlari jadvalida
    fig, ax = plt.subplots(figsize=(11, 4.6))
    n, width = len(systems), 0.16
    for i, (label, key, col) in enumerate(systems):
        vals = [W[key][t][0] if isinstance(W[key][t], list) else W[key][t] for t in sets]
        xs = [j + (i - (n - 1) / 2) * width for j in range(len(sets))]
        bars = ax.bar(xs, vals, width, color=col, edgecolor='white', linewidth=1.2, label=label)
        if key == 'main':
            for r, v in zip(bars, vals):
                ax.text(r.get_x() + r.get_width() / 2, v + 1, c(v), ha='center', va='bottom', fontsize=8.5, color=INK)
    ax.set_xticks(range(len(sets))); ax.set_xticklabels(names)
    ax.set_ylim(0, 100); ax.set_ylabel('Lemma aniqligi, %'); grid(ax)
    ax.legend(frameon=False, ncol=5, loc='upper center', bbox_to_anchor=(0.5, 1.12), fontsize=9.5)
    save(fig, 'fig_word_tools.png', scale=0.8)


def word_errors():
    a = json.load(open(os.path.join(R, 'word_model', 'analysis.json'), encoding='utf-8'))
    kinds = [('over_stripping', 'ortiqcha qirqish', BLUE), ('under_stripping', 'kam qirqish', LIGHT),
             ('not_in_cse', 'to‘g‘ri tahlil Ω(w) da yo‘q', AMBER), ('restoration', 'o‘zakni tiklash', GREY)]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    bottom = [0.0] * len(SETS)
    for key, label, col in kinds:
        vals = [a['sets'][s]['errors'].get(key, 0.0) for s in SETS]
        ax.bar(range(len(SETS)), vals, 0.55, bottom=bottom, color=col, edgecolor='white', linewidth=1.2, label=label)
        bottom = [b + v for b, v in zip(bottom, vals)]
    for j, b in enumerate(bottom):
        ax.text(j, b + 0.3, c(b), ha='center', va='bottom', fontsize=9, color=INK)
    ax.set_xticks(range(len(SETS))); ax.set_xticklabels(SET_NAMES)
    ax.set_ylabel('So‘zlar ulushi, %'); ax.set_ylim(0, max(bottom) + 3); grid(ax)
    ax.legend(frameon=False, ncol=4, loc='upper center', bbox_to_anchor=(0.5, 1.12), fontsize=9.5)
    save(fig, 'fig_word_errors.png', scale=0.8)


def cv_systems(S):
    rows = [('$\\mathcal{M}_2$', 'M2: gate', BLUE), ('$\\mathcal{M}_1+T+\\mathcal{X}$', 'word+memory', LIGHT),
            ('$\\mathcal{M}_1+T$', 'word', GREY)]
    rows = [r for r in rows if r[1] in S['cv']]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for ax, key, title in ((axes[0], 'strict', 'To‘liq moslik, %'), (axes[1], 'lemma', 'Lemma aniqligi, %')):
        vals = [S['cv'][k][key] for _, k, _ in rows]
        bars = ax.bar(range(len(rows)), vals, 0.6, color=[col for *_, col in rows], edgecolor='white', linewidth=1.2)
        for r, v in zip(bars, vals):
            ax.text(r.get_x() + r.get_width() / 2, v + 1, c(v), ha='center', va='bottom', fontsize=9, color=INK)
        ax.set_xticks(range(len(rows))); ax.set_xticklabels([n for n, *_ in rows], fontsize=8.8)
        ax.set_ylim(0, 100); ax.set_title(title); grid(ax)
    fig.tight_layout()
    save(fig, 'fig_cv_systems.png', scale=0.8)


def known_unknown(S):
    rows = [('$\\mathcal{M}_2$', 'M2: gate', BLUE), ('$\\mathcal{M}_1+T+\\mathcal{X}$', 'word+memory', LIGHT),
            ('$\\mathcal{M}_1+T$', 'word', GREY)]
    rows = [r for r in rows if r[1] in S['cv']]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    width = 0.2
    for i, (label, key, col) in enumerate(rows):
        vals = [S['cv'][key]['strict_known'], S['cv'][key]['strict_unknown']]
        xs = [j + (i - (len(rows) - 1) / 2) * width for j in range(2)]
        bars = ax.bar(xs, vals, width, color=col, edgecolor='white', linewidth=1.2, label=label)
        for r, v in zip(bars, vals):
            ax.text(r.get_x() + r.get_width() / 2, v + 1, c(v), ha='center', va='bottom', fontsize=8.5, color=INK)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['O‘qitish gaplarida uchragan so‘zlar', 'Notanish so‘zlar'])
    ax.set_ylim(0, 100); ax.set_ylabel('To‘liq moslik, %'); grid(ax)
    ax.legend(frameon=False, ncol=4, loc='upper center', bbox_to_anchor=(0.5, 1.12), fontsize=9.3)
    save(fig, 'fig_known_unknown.png', scale=0.8)


def context_ablation(S):
    rows = [('o‘qitiladigan\ndarvoza (asosiy)', 'gate'), ('faqat kontekstli\ntuzatish (gₜ ≡ 1)', 'context'), ('teng ulushli\nyig‘indi (gₜ ≡ 1/2)', 'sum'),
            ('faqat morfologik\ntuzatish (gₜ ≡ 0)', 'morph'), ('o‘qitilmagan\nso‘z darajasi', 'prior'), ('$\\mathcal{M}_1$ modelsiz\nnomzodlar', 'no_word_model')]
    vals = [S['cv'][f'M2: {k}']['strict'] for _, k in rows]
    sds = [S['cv'][f'M2: {k}']['fold_sd']['strict'] for _, k in rows]
    fig, ax = plt.subplots(figsize=(10.5, 4.0))
    cols = [BLUE if k == 'gate' else GREY for _, k in rows]
    ax.errorbar(range(len(rows)), vals, yerr=sds, fmt='none', ecolor='#888888', elinewidth=1, capsize=4, zorder=2)
    ax.scatter(range(len(rows)), vals, s=[110 if k == 'gate' else 80 for _, k in rows], color=cols, zorder=3, edgecolor='white', linewidth=1.5)
    for i, v in enumerate(vals):
        ax.text(i + 0.12, v + 0.15, c(v, '.2f'), ha='left', va='bottom', fontsize=9.2, color=INK)
    ax.set_xticks(range(len(rows))); ax.set_xticklabels([n for n, _ in rows], fontsize=9.2)
    ax.set_ylim(min(vals) - 3.5, max(vals) + 3); ax.set_ylabel('To‘liq moslik, %'); grid(ax)
    save(fig, 'fig_context_ablation.png', scale=0.8)


def data_protocol():
    fig, ax = plt.subplots(figsize=(11, 5.6))
    ax.set_xlim(0, 11); ax.set_ylim(0, 6); ax.axis('off')
    box(ax, 0.2, 4.4, 2.4, 1.2, 'UD Uzbek-UT\n500 gap, 5930 token')
    box(ax, 0.2, 2.9, 2.4, 1.2, 'UD Uzbek-TueCL\n148 gap, 939 token')
    box(ax, 0.2, 1.4, 2.4, 1.2, 'UD Uzbek-UzUDT\no‘quv qismi 483 gap,\ntest qismi 201 gap')
    box(ax, 0.2, 0.1, 2.4, 1.0, 'UniMorph: 1260 ot va\n8582 fe’l shakli', color='#F6F6F6', edge=GREY, size=9)
    box(ax, 3.4, 3.4, 3.0, 1.7, 'Etalon to‘plam: 648 gap\n5 qismli kross-validatsiya\n(har qismda o‘qitish ≈467,\nvalidatsiya 51, test ≈130 gap)', color='#E6EEF5', bold=True, size=9.0)
    box(ax, 3.4, 1.4, 3.0, 1.2, 'Faqat lemma uchun:\no‘quv qismi o‘qitishda,\ntest qismi mustaqil testda', size=9.3)
    box(ax, 3.4, 0.1, 3.0, 1.0, 'So‘z darajasidagi model\nuchun qo‘shimcha test', size=9.3)
    box(ax, 7.2, 3.75, 3.6, 1.8, 'Avtomatik annotatsiyali to‘plam:\n14 859 real gap (112 648 token),\netalon gaplar bilan kesishmaydi,\nso‘z darajasidagi tizim bilan\nannotatsiya qilinadi va faqat\ndastlabki o‘qitishda qo‘llaniladi', size=9)
    arrow(ax, 2.6, 5.0, 3.4, 4.5); arrow(ax, 2.6, 3.5, 3.4, 4.0); arrow(ax, 2.6, 2.0, 3.4, 2.0); arrow(ax, 2.6, 0.6, 3.4, 0.6)
    arrow(ax, 6.4, 4.25, 7.2, 4.75)
    ax.text(6.45, 4.75, 'xotira va\njadval', fontsize=8.5, color='#555555')
    save(fig, 'fig_data_protocol.png')


def services_model():
    """4.2-rasm: majmua xizmatlari IV bobdagi A(T) konveyeri operatorlarining kompozitsiyalari sifatida."""
    fig, ax = plt.subplots(figsize=(8.3, 7.55))
    ax.set_xlim(0, 8.3); ax.set_ylim(0, 7.55); ax.axis('off')
    ax.text(1.4, 7.38, 'Ma’lumotlar fazolari', ha='center', fontsize=11.5, fontweight='bold', color=BLUE)
    ax.text(5.82, 7.38, 'Xizmatlar va ularning formal ta’rifi', ha='center', fontsize=11.5, fontweight='bold', color=BLUE)
    nodes = [(6.85, 'Kiruvchi matn', r'$T\in\Sigma^{*}$'), (5.75, 'Lotin yozuvidagi matn', r'$\tau(T)$'),
             (4.7, 'Normallashtirilgan matn', r'$\eta(\tau(T))$'), (3.15, 'Tokenlar', r'$w_1,\ldots,w_N$'),
             (2.0, 'Nomzod tahlillar', r'$A(t),\ t=1,\ldots,N$'), (1.0, 'To‘liq tahlillar', r'$\hat{a}_1,\ldots,\hat{a}_N$')]
    x0, w, h = 0.12, 2.55, 0.62
    for y, label, formula in nodes:
        box(ax, x0, y - h / 2, w, h, label + '\n' + formula, color='#E6EEF5', size=11)
    ops = [r'$\tau$', r'$\eta$', r'$\mathrm{Tok}$', r'$\mathcal{M}_1$', r'$\mathcal{M}_2$']
    for (ya, *_), (yb, *_), op in zip(nodes, nodes[1:], ops):
        arrow(ax, x0 + w / 2, ya - h / 2, x0 + w / 2, yb + h / 2)
        ax.text(x0 + w / 2 + 0.1, (ya + yb) / 2, op, ha='left', va='center', fontsize=11.5, color=INK)
    sx, sw, sh = 3.45, 4.75, 0.62
    services = [  # (source node index, y, title, formula line)
        (1, 5.75, 'Transliteratsiya', r'$\tau$   (UzTransliterator)'),
        (2, 5.05, 'Normallashtirish', r'$\eta$'),
        (2, 4.35, 'Bo‘g‘inlarga ajratish', r'$\beta\circ\eta$   (UzSyllable)'),
        (3, 3.5, 'Lug‘atsiz stemming', r'$\mathrm{stem}\circ\mathrm{Tok}\circ\eta\circ\tau$   (UzbekStemmer)'),
        (3, 2.8, 'Qoidaviy tahlil', r'$\Omega\circ\mathrm{Tok}\circ\eta\circ\tau$   (UzMorphAnalyser)'),
        (4, 2.0, 'Lemmatizatsiya', r'$\mathcal{M}_1\circ\mathrm{Tok}\circ\eta\circ\tau$   (uzmorph_twolevel)'),
        (5, 1.1, 'To‘liq morfologik tahlil', r'$A=\mathcal{M}_2\circ\mathcal{M}_1\circ\mathrm{Tok}\circ\eta\circ\tau$   (CoNLL-U, JSON)'),
        (None, 0.33, 'Affikslar bazasiga so‘rov', r'$\sigma_q(E)$,  $E$ — suffikslar zanjiri jadvali'),
    ]
    for k, (src, y, title, formula) in enumerate(services, 1):
        ax.add_patch(FancyBboxPatch((sx, y - sh / 2), sw, sh, boxstyle='round,pad=0.02,rounding_size=0.08',
                                    facecolor='#F7F9FC', edgecolor=GREY, linewidth=1.2))
        ax.text(sx + 0.12, y + 0.13, f'$X_{{{k}}}$. ' + title, ha='left', va='center', fontsize=11, color=INK, fontweight='bold')
        ax.text(sx + 0.12, y - 0.15, formula, ha='left', va='center', fontsize=11, color=INK)
        if src is not None:
            arrow(ax, x0 + w, nodes[src][0], sx, y)
    save(fig, 'fig_services.png')


def main():
    S = json.load(open(os.path.join(R, 'summary.json'), encoding='utf-8'))
    two_level_diagram()
    word_vs_tools(S)
    word_errors()
    cv_systems(S)
    known_unknown(S)
    context_ablation(S)
    data_protocol()
    print('grafiklar:', sorted(os.listdir(OUT)))


if __name__ == '__main__':
    main()
