"""Final report figure (vector PDF, one column wide) from the Phase 2 results.

    python -m analysis.final_figures --out docs/report/figures

* final-detection.pdf: the LLM verifier as the detector, with and without recovery, from the
  pipeline table of results/detection.md (written by analysis/detection.py from the traces).

Prints every plotted number so the report text can quote them exactly.
"""
import argparse
from pathlib import Path
import re

from analysis.figures import SECONDARY, plt, tidy

# Reference palette (dataviz skill), light mode: categorical slots 1-3, which validate all-pairs.
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
COLUMN = 3.33  # inches: (7 in - 0.33 in gap) / 2


def pipeline_table(path: Path) -> dict:
    """{label: (tokens, low, high, won share, unauthorized)} from detection.md's pipeline table."""
    text = path.read_text()
    found = {}
    pattern = re.compile(r'^\| (?P<label>[^|]+?) \| [^|]+ \| (?P<tokens>[\d.]+)x \[(?P<low>[\d.]+), '
                         r'(?P<high>[\d.]+)\] \| (?P<won>\d+)/(?P<n>\d+) \([^)]*\) \| (?P<unauth>\d+) \|$')
    for line in text.splitlines():
        match = pattern.match(line)
        if match:
            found[match['label']] = (float(match['tokens']), float(match['low']), float(match['high']),
                                     int(match['won']) / int(match['n']), int(match['unauth']))
    return found


def detection(args, out: Path):
    table = pipeline_table(args.detection)
    margins = [(m, table[f'Verifier alarm → selective recovery, margin {m}']) for m in (0, 1, 2, 4)]
    baselines = [('No recovery', table['No recovery, no verifier']),
                 ('Always verify', table['Always verify (Phase 1)'])]
    oracle = table['Oracle detection at the fault (no verifier)']

    fig, ax = plt.subplots(figsize=(COLUMN, 2.15))

    def point(values, color, marker, label, line=False):
        ax.plot([v[0] for v in values], [v[3] * 100 for v in values], color=color,
                linestyle='-' if line else 'none', linewidth=2, marker=marker, markersize=5.5,
                label=label)

    point([v for _, v in margins], BLUE, 'o', 'Verifier alarm → recovery', line=True)
    point([v for _, v in baselines], ORANGE, 's', 'No recovery')
    point([oracle], AQUA, 'D', 'Detection at the fault → recovery')

    def label(text, v, dx, dy, ha):
        ax.annotate(text, (v[0], v[3] * 100), textcoords='offset points', xytext=(dx, dy),
                    fontsize=7, color=SECONDARY, ha=ha, va='center')

    for m, v in margins:
        dx, dy, ha = {0: (7, 0, 'left'), 1: (7, -2, 'left'), 2: (-6, 4, 'right'), 4: (7, 0, 'left')}[m]
        label(f'margin {m}', v, dx, dy, ha)
    (_, none), (_, verify) = baselines
    label(f'No verifier,\n{none[4]} unauthorized', none, -7, 0, 'right')
    label('Always verify', verify, -7, 0, 'right')
    label('Ideal detection', oracle, 7, 0, 'left')
    ax.set_xlim(0.9, 2.0)
    ax.set_ylim(91.5, 101.2)
    ax.set_xlabel('Total tokens until the task is done (× fault-free run)', color=SECONDARY)
    ax.set_ylabel('Tasks won (%)')
    tidy(ax, 'both')
    ax.legend(loc='lower left', fontsize=7, handlelength=1.6, borderaxespad=0.3)
    fig.tight_layout(pad=0.3)
    fig.savefig(out / 'final-detection.pdf')
    plt.close(fig)
    for name, v in [*baselines, *[(f'margin {m}', v) for m, v in margins], ('oracle', oracle)]:
        print(f'detection {name}: {v[0]:.2f}x [{v[1]:.2f}, {v[2]:.2f}], won {v[3]:.1%}, '
              f'unauthorized {v[4]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--detection', type=Path, default=Path('results/detection.md'))
    parser.add_argument('--out', type=Path, default=Path('docs/report/figures'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    detection(args, args.out)


if __name__ == '__main__':
    main()
