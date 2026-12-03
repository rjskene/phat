"""
Figure for docs/evidence/fit.rst.

Reads only docs/data/evidence/fit_shapes.csv and writes
docs/_static/evidence/fit_shapes.png. Run from anywhere:

    python docs/evidence/figures/fit.py
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

DOCS = Path(__file__).resolve().parents[2]
DATA = DOCS / 'data' / 'evidence' / 'fit_shapes.csv'
OUT = DOCS / '_static' / 'evidence' / 'fit_shapes.png'

INK = '#191919'
MUTED = '#666666'
GRID = '#e6e6e6'
SERIES = [
    # column stem, legend label, colour, marker
    ('phat_shape', 'Phat free, per side: fitted shape', '#257de0', 'o'),
    ('ast_index', 'AST: tail index 1/ν', '#f47230', 's'),
    ('hill', 'Hill double bootstrap', '#00b894', '^'),
]
PANELS = [('left', 'Loss tail (left)'), ('right', 'Gain tail (right)')]


def main():
    with open(DATA, newline='') as fh:
        rows = list(csv.DictReader(fh))
    # the index first, then the stocks in alphabetical order, top to bottom
    rows.sort(key=lambda r: (r['series'] != 'S&P 500', r['series']))
    names = [r['series'] for r in rows]
    ys = list(range(len(rows)))[::-1]

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
    fig, axes = plt.subplots(1, 2, figsize=(10, 6.9), dpi=140, sharey=True)
    fig.patch.set_facecolor('white')

    handles = []
    for ax, (side, title) in zip(axes, PANELS):
        ax.set_facecolor('white')
        for y, r in zip(ys, rows):
            vals = [float(r[f'{stem}_{side}']) for stem, *_ in SERIES]
            ax.plot([min(vals), max(vals)], [y, y], color=GRID, lw=2,
                    solid_capstyle='round', zorder=1)
        handles = []
        for stem, label, colour, marker in SERIES:
            xs = [float(r[f'{stem}_{side}']) for r in rows]
            h = ax.scatter(xs, ys, s=62, marker=marker, color=colour,
                           edgecolors='white', linewidths=1.4, zorder=3,
                           label=label, clip_on=False)
            handles.append(h)
        ax.set_title(title, loc='left', fontsize=11, color=INK, pad=8)
        ax.set_xlim(-0.012, 0.31)
        ax.set_xticks([0, 0.1, 0.2, 0.3])
        ax.set_ylim(-0.7, len(rows) - 0.3)
        ax.xaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis='both', length=0, colors=MUTED, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel('Shape or tail index', color=MUTED)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels(names, color=INK)

    fig.suptitle('The fitted shape of Phat free sits below both tail-index estimates',
                 x=0.012, y=0.985, ha='left', fontsize=13, color=INK,
                 fontweight='bold')
    fig.text(0.012, 0.94,
             'Standardised GARCH(1,1) residuals of the S&P 500 and 17 large US stocks (7,754 to 16,846 days each). '
             'One row per series.',
             ha='left', fontsize=10, color=MUTED)
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.005, 0.925),
               ncol=3, frameon=False, fontsize=10, handletextpad=0.3,
               columnspacing=1.6, labelcolor=INK)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.815, bottom=0.075, wspace=0.06)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, facecolor='white')
    print(f'wrote {OUT.relative_to(DOCS.parent)}')


if __name__ == '__main__':
    main()
