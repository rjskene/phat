"""Figure for docs/evidence/simulation.rst.

Reads docs/data/evidence/simulation_far_quantile.csv and writes
docs/_static/evidence/simulation_far_quantile.png. Run from anywhere:

    python docs/evidence/figures/simulation.py
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

DOCS = Path(__file__).resolve().parents[2]
SOURCE = DOCS / 'data' / 'evidence' / 'simulation_far_quantile.csv'
TARGET = DOCS / '_static' / 'evidence' / 'simulation_far_quantile.png'

INK = '#191919'
MUTED = '#666666'
GRID = '#e7e7e7'
AXIS = '#c2c2c2'
BAND = '#f6f6f6'

# fit -> (colour, marker, lane offset inside a row); the order is fixed
FITS = {
    'Phat free per side': ('#257de0', 'o', -0.27),
    'Student-t': ('#f47230', 's', -0.09),
    'AST': ('#00b894', '^', 0.09),
    'Two-stage': ('#f2a600', 'D', 0.27),
}
LEGEND = {
    'Phat free per side': 'Phat free, per side (likelihood)',
    'Student-t': 'Student-t',
    'AST': 'Asymmetric Student-t (AST)',
    'Two-stage': 'Phat free, two-stage (Hill shapes first)',
}


def main() -> None:
    with SOURCE.open(newline='') as handle:
        rows = list(csv.DictReader(handle))

    truths, groups = [], {}
    for row in rows:
        if row['truth'] not in truths:
            truths.append(row['truth'])
            groups[row['truth']] = row['truth_group']
    ypos = {truth: i for i, truth in enumerate(truths)}

    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Helvetica Neue', 'Helvetica', 'Arial', 'DejaVu Sans'],
        'font.size': 11,
    })
    fig, ax = plt.subplots(figsize=(10, 6.2), dpi=140)
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    for i in range(len(truths)):
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color=BAND, zorder=0, lw=0)
    ax.axvline(0, color=AXIS, lw=1.2, zorder=1)

    for name, (colour, marker, offset) in FITS.items():
        xs = [float(r['median_error_pct']) for r in rows if r['fit'] == name]
        ys = [ypos[r['truth']] + offset for r in rows if r['fit'] == name]
        ax.scatter(xs, ys, s=95, marker=marker, color=colour, edgecolor='white',
                   linewidth=1.5, zorder=3, label=LEGEND[name])
        if name == 'Phat free per side':
            for x, y in zip(xs, ys):
                ax.annotate(f'{x:+.0f}%' if x else '0%', (x, y), xytext=(-9, 0),
                            textcoords='offset points', ha='right', va='center',
                            fontsize=10, color=INK, zorder=4)

    # divider and captions for the two groups of rows
    first_phat = next(i for i, t in enumerate(truths) if groups[t] == 'Samples from Phat free')
    ax.axhline(first_phat - 0.5, color=AXIS, lw=1.0, zorder=2)
    ax.text(69, -0.42, 'Samples from another family', ha='right', va='top',
            fontsize=10, color=MUTED, style='italic')
    ax.text(69, first_phat - 0.42, 'Samples from Phat free', ha='right', va='top',
            fontsize=10, color=MUTED, style='italic')

    ax.set_yticks(range(len(truths)))
    ax.set_yticklabels(truths, color=INK)
    ax.set_ylim(len(truths) - 0.5, -0.5)
    ax.set_xlim(-34, 70)
    ax.set_xticks(range(-30, 61, 10))
    ax.set_xticklabels([f'{v:+d}%' if v else '0%' for v in range(-30, 61, 10)], color=MUTED)
    ax.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis='both', length=0)
    for side in ('top', 'right', 'left', 'bottom'):
        ax.spines[side].set_visible(False)
    ax.set_xlabel('Median error of the fitted 0.01% loss quantile '
                  '(negative: too close in; positive: too far out)', color=MUTED, labelpad=10)
    ax.set_ylabel('Distribution the samples were drawn from', color=MUTED, labelpad=10)

    fig.suptitle('Which model reads the far tail right depends on what the data are',
                 x=0.012, y=0.985, ha='left', fontsize=14, fontweight='bold', color=INK)
    fig.text(0.012, 0.925,
             'Independent samples of 20,000 points; 300 samples per row '
             '(150 for the two-stage fit, which was not run on the fifth row).',
             ha='left', fontsize=10.5, color=MUTED)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper left', bbox_to_anchor=(0.005, 0.905), ncol=4,
               frameon=False, fontsize=10, handletextpad=0.3, columnspacing=1.4,
               labelcolor=INK)

    fig.subplots_adjust(left=0.285, right=0.985, top=0.815, bottom=0.115)
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(TARGET, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
