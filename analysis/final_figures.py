"""Final report figures (vector PDF, one column wide) from the Phase 2 results.

    python -m analysis.final_figures --out docs/report/figures

* final-savings.pdf: work after detection by recovery method, from the precision table of
  results/bookkeeping.md (analysis/bookkeeping.py).
* final-misidentified.pdf: fault removed and work after detection when recovery is given the
  fault, its cause one step early or a symptom one step late, from results/misidentified.md
  (analysis/misidentified.py).
* final-detection.pdf: the LLM verifier as the detector, with and without recovery, from the
  pipeline table of results/detection.md (written by analysis/detection.py from the traces).
* final-drift.pdf: another actor's change undone, stale views and tasks lost by world mode,
  from results/drift.md (analysis/drift.py).

Prints every plotted number so the report text can quote them exactly.
"""
import argparse
from pathlib import Path
import re

from analysis.figures import INK, SECONDARY, plt, tidy

# Brown-teal palette after ColorBrewer BrBG, with the teals saturated enough to pass the dataviz
# validator (scripts/validate_palette.js, light mode, all pairs): lightness band, chroma floor,
# CVD and normal-vision separation all pass; the light teal is below 3:1 against white, so every
# bar or point that uses it carries a direct label. Teal marks cutoff-style recovery (darker =
# more conservative), ochre the methods it is compared with.
OCHRE, TEAL, DARK_TEAL = '#bf812d', '#3cb8a8', '#00876c'
PALE_TEAL = '#a8dcd1'  # Tint for the bars the highlighted one is compared with.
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

    fig, ax = plt.subplots(figsize=(COLUMN, 2.0))

    def point(values, color, marker, size, z, line=False):
        ax.plot([v[0] for v in values], [v[3] * 100 for v in values], color=color,
                linestyle='-' if line else 'none', linewidth=2, marker=marker, markersize=size,
                markeredgecolor='white', markeredgewidth=0.8, zorder=z)

    # The always-verify square is drawn larger and below margin 0, which nearly coincides with it.
    point([v for _, v in baselines], OCHRE, 's', 8, 3)
    point([v for _, v in margins], DARK_TEAL, 'o', 6, 4, line=True)
    point([oracle], TEAL, 'D', 6.5, 4)

    def label(text, v, dx, dy, ha):
        ax.annotate(text, (v[0], v[3] * 100), textcoords='offset points', xytext=(dx, dy),
                    fontsize=7, color=SECONDARY, ha=ha, va='center')

    for m, v in margins:
        dx, dy, ha = {0: (8, 0, 'left'), 1: (7, -3, 'left'), 2: (-6, 4, 'right'), 4: (7, 0, 'left')}[m]
        label(f'margin {m}', v, dx, dy, ha)
    (_, none), (_, verify) = baselines
    ax.annotate(f'No recovery, no verifier\n({none[4]} unauthorized)', (none[0], none[3] * 100),
                textcoords='offset points', xytext=(0, -9), fontsize=7, color=SECONDARY,
                ha='center', va='top')
    label('Always verify', verify, -8, 0, 'right')
    label('Detection at the fault', oracle, 8, 0, 'left')
    ax.annotate('Recovery at\nthe verifier\'s\nfirst alarm', (1.655, 95.6), fontsize=7,
                color=INK, ha='left', va='center')
    ax.set_xlim(0.9, 2.0)
    ax.set_ylim(91.8, 101.0)
    ax.set_xlabel('Total tokens until the task is done (× fault-free)', color=SECONDARY)
    ax.set_ylabel('Tasks won (%)')
    tidy(ax, 'both')
    fig.savefig(out / 'final-detection.pdf', bbox_inches='tight', pad_inches=0.06)
    plt.close(fig)
    for name, v in [*baselines, *[(f'margin {m}', v) for m, v in margins], ('oracle', oracle)]:
        print(f'detection {name}: {v[0]:.2f}x [{v[1]:.2f}, {v[2]:.2f}], won {v[3]:.1%}, '
              f'unauthorized {v[4]}')


def rows(path: Path, first: str) -> list:
    """Cells of the markdown table rows of path whose first cell is first."""
    found = []
    for line in path.read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip('|').split('|')]
        if line.startswith('|') and cells[0] == first:
            found.append(cells)
    return found


def times(cell: str) -> float:
    """0.46 from '0.46x [0.44, 0.49]' or '0.46×'."""
    return float(re.match(r'-?[\d.]+', cell).group())


def share(cell: str) -> float:
    """Percentage from '152/389 (39%)', '571 (58.1%)' or a count/total pair."""
    match = re.match(r'(\d+)/(\d+)', cell)
    if match:
        return 100 * int(match[1]) / int(match[2])
    return float(re.search(r'\(([\d.]+)%\)', cell)[1])


def bar_labels(ax, bars, values, fmt, pad=1.5, size=7):
    for bar, value in zip(bars, values):
        ax.annotate(fmt(value), (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    textcoords='offset points', xytext=(0, pad), ha='center', va='bottom',
                    fontsize=size, color=SECONDARY)


def savings(args, out: Path):
    methods = [('Full restart', 'Restart'), ('Rollback to the fault step', 'Roll back to the fault'),
               ('Selective, invalidate', 'Invalidate descendants'),
               ('Selective, cutoff', 'Cutoff'),
               ('Ideal: only the necessary calls', 'Ideal (oracle)')]
    work = {}
    for label, _ in methods:
        # The precision table is the one whose fifth cell is the work after detection.
        (cells,) = [c for c in rows(args.bookkeeping, label) if len(c) > 4 and 'x [' in c[4]]
        work[label] = times(cells[4])
    fig, ax = plt.subplots(figsize=(COLUMN, 1.35))
    names = [name for _, name in methods][::-1]
    values = [work[label] for label, _ in methods][::-1]
    colors = [DARK_TEAL if name == 'Cutoff' else PALE_TEAL for name in names]
    bars = ax.barh(names, values, color=colors, height=0.62, edgecolor='white', linewidth=1)
    ideal = bars[0]
    ideal.set_facecolor('white')
    ideal.set_edgecolor(DARK_TEAL)
    ideal.set_linestyle((0, (2, 1.5)))
    ideal.set_linewidth(0.9)
    for bar, value in zip(bars, values):
        ax.annotate(f'{value:.2f}×', (value, bar.get_y() + bar.get_height() / 2),
                    textcoords='offset points', xytext=(3, 0), va='center', fontsize=7,
                    color=SECONDARY, bbox=dict(facecolor='white', edgecolor='none', pad=0.6))
    ax.set_xlim(0, 1.2)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel('Work after detection (× fault-free)', color=SECONDARY)
    ax.tick_params(axis='y', labelsize=7.5)
    tidy(ax, 'x')
    fig.tight_layout(pad=0.3)
    fig.savefig(out / 'final-savings.pdf', bbox_inches='tight', pad_inches=0.06)
    plt.close(fig)
    for label, name in methods:
        print(f'savings {name}: {work[label]:.2f}x')


def misidentified(args, out: Path):
    blames = [('the faulty artifact', 'Exact fault'), ('one step early (an ancestor)', 'One step early'),
              ('one step late (a symptom)', 'One step late')]
    series = {}
    for mode in ('cutoff', 'invalidate'):
        by_blame = {}  # The first table: mode, identity, recoveries, fault removed, ..., work.
        for cells in rows(args.misidentified, mode):
            by_blame.setdefault(cells[1], cells)
        series[mode.capitalize()] = [(share(by_blame[b][3]), times(by_blame[b][-1])) for b, _ in blames]
    (margin,) = rows(args.misidentified, 'cutoff, margin 1')[:1]
    series['Cutoff + margin 1'] = [
        (share(cell.split(' / ')[0]), times(cell.split(' / ')[1])) for cell in margin[1:4]]
    colors = dict(zip(series, (TEAL, OCHRE, DARK_TEAL)))

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(COLUMN, 2.35), sharex=True,
                                      gridspec_kw={'height_ratios': [1, 1], 'hspace': 0.22})
    width = 0.26
    for i, (name, values) in enumerate(series.items()):
        x = [g + (i - 1) * width for g in range(len(blames))]
        removed = [v[0] for v in values]
        bars = top.bar(x, removed, width, color=colors[name], label=name, edgecolor='white',
                       linewidth=1)
        bar_labels(top, bars, removed, lambda v: '' if v > 99.5 else f'{v:.0f}%')
        bottom.bar(x, [v[1] for v in values], width, color=colors[name], edgecolor='white',
                   linewidth=1)
    top.set_ylim(0, 112)
    top.set_yticks([0, 50, 100])
    top.set_ylabel('Removed (%)')
    bottom.axhline(1.0, color=SECONDARY, linewidth=0.8, linestyle=(0, (3, 2)))
    bottom.annotate('restart', (2.45, 1.0), textcoords='offset points', xytext=(0, 2),
                    ha='right', va='bottom', fontsize=7, color=SECONDARY)
    bottom.set_ylim(0, 1.12)
    bottom.set_yticks([0, 0.5, 1.0])
    bottom.set_ylabel('Work (×)')
    bottom.set_xticks(range(len(blames)))
    bottom.set_xticklabels([name for _, name in blames])
    for ax in (top, bottom):
        tidy(ax, 'y')
    top.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=7,
               handlelength=1.2, columnspacing=1.0, borderaxespad=0.2)
    fig.subplots_adjust(left=0.15, right=0.99, top=0.9, bottom=0.1)
    fig.savefig(out / 'final-misidentified.pdf', bbox_inches='tight', pad_inches=0.06)
    plt.close(fig)
    for name, values in series.items():
        print(f'misidentified {name}: ' + ', '.join(
            f'{b}: removed {r:.0f}%, work {w:.2f}x' for (_, b), (r, w) in zip(blames, values)))


def drift(args, out: Path):
    worlds = [('reset (snapshot)', 'Reset'), ('serve recording, compensate', 'Compensate'),
              ('validate (reset as last resort)', 'Validate')]
    totals = {cells[0]: cells for cells in rows_any(args.drift, [w for w, _ in worlds])}
    task_object = {cells[1]: cells for cells in rows(args.drift, 'Task object moved')}
    panels = [
        ('Change undone\n(lost update)', [share(totals[w][3]) for w, _ in worlds]),
        ('Shown a\nstale view', [share(totals[w][4]) for w, _ in worlds]),
        ('Task lost\n(object moved)',
         [100 * (1 - int(task_object[w][3]) / int(task_object[w][2].split()[0])) for w, _ in worlds]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(COLUMN, 1.15), sharey=True)
    colors = (OCHRE, TEAL, DARK_TEAL)
    names = [name for _, name in worlds]
    for ax, (title, values) in zip(axes, panels):
        bars = ax.barh(range(3), values, 0.66, color=colors, edgecolor='white', linewidth=1)
        for bar, value in zip(bars, values):
            ax.annotate(f'{value:.0f}%', (value, bar.get_y() + bar.get_height() / 2),
                        textcoords='offset points', xytext=(2, 0), va='center', fontsize=7,
                        color=SECONDARY)
        ax.set_title(title, fontsize=7.5, color=INK, pad=3)
        ax.set_xlim(0, max(values) * 1.45)
        ax.set_xticks([])
        for side in ('top', 'right', 'bottom'):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_yticks(range(3))
    axes[0].set_yticklabels(names, fontsize=7.5)
    axes[0].invert_yaxis()
    fig.tight_layout(pad=0.3, w_pad=0.4)
    fig.savefig(out / 'final-drift.pdf', bbox_inches='tight', pad_inches=0.06)
    plt.close(fig)
    for title, values in panels:
        print(f'drift {title.replace(chr(10), " ")}: ' + ', '.join(
            f'{name} {v:.1f}%' for (_, name), v in zip(worlds, values)))


def rows_any(path: Path, firsts: list) -> list:
    """Rows of the first table in path whose first cell is one of firsts (the totals table)."""
    found, seen = [], set()
    for line in path.read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip('|').split('|')]
        if line.startswith('|') and cells[0] in firsts and cells[0] not in seen:
            found.append(cells)
            seen.add(cells[0])
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--bookkeeping', type=Path, default=Path('results/bookkeeping.md'))
    parser.add_argument('--misidentified', type=Path, default=Path('results/misidentified.md'))
    parser.add_argument('--detection', type=Path, default=Path('results/detection.md'))
    parser.add_argument('--drift', type=Path, default=Path('results/drift.md'))
    parser.add_argument('--out', type=Path, default=Path('docs/report/figures'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    savings(args, args.out)
    misidentified(args, args.out)
    detection(args, args.out)
    drift(args, args.out)


if __name__ == '__main__':
    main()
