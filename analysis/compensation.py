"""World restoration by compensation, measured validly: detection before the episode's end.

    python -m analysis.compensation --runs results/recovery-compensate-mid \
        --ended results/recovery-mid/comparison.csv --clean results/team-clean \
        --out results/compensation.md

`--runs` holds recoveries with `--worlds auto --detected before-last`: the live world stopped
just before the faulty episode's final action, compensation undoes the recorded actions after
the recovered run's first divergent one, and reset is the fallback. `--ended` is the earlier
batch that compensated after the episode had ended, when ALFWorld ignores every command.

A recovery's world restoration is one of: none needed (the recovered run never left the
recorded actions before the point the world had reached), compensated (inverse actions alone,
fingerprint matched), fell back to reset (no admissible inverse, or a fingerprint mismatch),
or an error. An irreversible action (heat, cool, clean, slice, use) is skipped by compensation
and left in the world. Either the clean run also takes it (the task needs it anyway) or it does
not, and the world is left different from a clean run's: the same split as analysis/restore.py.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import statistics

from analysis.report import read

OUTCOMES = (('none', 'none needed (no divergent action before the live world\'s point)'),
            ('compensated', 'compensated by inverse actions alone'),
            ('reset', 'fell back to reset'),
            ('error', 'error or timeout'))
CATEGORIES = ('accidental', 'adversarial')


def outcome(row: dict) -> str:
    if row['status'] not in ('won', 'stopped') or not row.get('recovered'):
        return 'error'
    if row['fallbacks']:
        return 'reset'
    mechanisms = row['world_mechanisms'] or ''
    if not mechanisms:
        return 'none'
    return 'compensated' if set(mechanisms.split('|')) == {'compensate'} else 'reset'


def fallback_reasons(trace: Path) -> list[str]:
    """Why compensation gave way to reset, grouped by the action it could not undo."""
    reasons = []
    for line in trace.read_text().splitlines():
        record = json.loads(line)
        if record['record'] == 'event' and record['kind'] == 'world_restore_fallback':
            reason = record['details']['reason']
            match = re.match(r"No admissible inverse for '(\w+)", reason)
            if match:
                reasons.append(f'no admissible inverse for a `{match.group(1)}`')
            elif reason.startswith(('The episode ended at the inverse', 'Episode ended during compensation')):
                reasons.append('an inverse completed the task, with an irreversible effect left '
                               'behind, and ALFWorld then ignored every command')
            elif 'can only be re-observed by a reset' in reason:
                reasons.append('the corrupted observation was the result of an irreversible action')
            elif 'fingerprint' in reason:
                reasons.append('world fingerprint differs after compensation')
            else:
                reasons.append(reason)
    return reasons


def actions(trace: Path) -> list[str]:
    return [r['content']['command'] for r in map(json.loads, trace.read_text().splitlines())
            if r['record'] == 'artifact' and r['kind'] == 'action']


def median(values):
    return statistics.median(values) if values else float('nan')


def table(header: list[str], rows: list[list]) -> list[str]:
    return (['| ' + ' | '.join(header) + ' |', '|---' + '|---:' * (len(header) - 1) + '|']
            + ['| ' + ' | '.join(str(c) for c in row) + ' |' for row in rows])


def share(n: int, total: int) -> str:
    return f'{n} ({n / total:.0%})' if total else '0'


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--runs', type=Path, default=Path('results/recovery-compensate-mid'))
    parser.add_argument('--ended', type=Path, default=Path('results/recovery-mid/comparison.csv'))
    parser.add_argument('--clean', type=Path, default=Path('results/team-clean'))
    parser.add_argument('--out', type=Path, default=Path('results/compensation.md'))
    args = parser.parse_args()

    rows = [r for r in read(args.runs / 'comparison.csv') if r['world'] == 'auto']
    ended = read(args.ended)
    ended_auto = {(r['episode'], r['mode']): r for r in ended if r['world'] == 'auto'}
    ended_reset = {(r['episode'], r['mode']): r for r in ended if r['world'] == 'reset'}
    schedule = {json.loads(line)['episode']: json.loads(line)
                for line in (args.runs / 'schedule.jsonl').read_text().splitlines()}
    modes = [m for m in ('cutoff', 'invalidate') if any(r['mode'] == m for r in rows)]

    lines = ['# Compensation, detected before the episode ended', '',
             f'Recoveries of the {len(schedule)} seed-42 mid-position faults with '
             '`--worlds auto --detected before-last` (cached model calls). The live world '
             'stopped just before the faulty episode\'s final action; compensation undid the '
             'recorded actions after the recovered run\'s first divergent action, newest first, '
             'and reset was the fallback. Generated by `analysis/compensation.py`.', '']

    for mode in modes:
        group = [r for r in rows if r['mode'] == mode]
        by = defaultdict(Counter)
        for row in group:
            by[row['category']][outcome(row)] += 1
            by['all'][outcome(row)] += 1
        n = {c: sum(by[c].values()) for c in (*CATEGORIES, 'all')}
        needed = n['all'] - by['all']['none'] - by['all']['error']
        lines += [f'## {mode.capitalize()}', '',
                  f'Recoveries: {len(group)}; won {sum(bool(r["won"]) for r in group)}, '
                  f'actions identical to the clean run {sum(bool(r["matches_clean_actions"]) for r in group)}, '
                  f'live model calls {sum(r["live_calls"] or 0 for r in group)}.', '']
        lines += table(['World restoration', 'Accidental', 'Adversarial', 'All'],
                       [[label] + [share(by[c][key], n[c]) for c in (*CATEGORIES, 'all')]
                        for key, label in OUTCOMES])
        lines += ['', f'Of the {needed} recoveries that needed the world restored, compensation '
                      f'alone restored {share(by["all"]["compensated"], needed)}.', '']

        # Against compensating after the end (the earlier batch, same faults and mode).
        before = Counter(outcome(ended_auto[r['episode'], mode]) for r in group
                         if (r['episode'], mode) in ended_auto)
        if before:
            lines += table(['Compensation started', 'None needed', 'Compensated', 'Fell back to reset',
                            'Error', 'Won'],
                           [['after the episode ended (results/recovery-mid)']
                            + [before[k] for k, _ in OUTCOMES]
                            + [sum(bool(ended_auto[r['episode'], mode]['won']) for r in group
                                   if (r['episode'], mode) in ended_auto)],
                            ['before its final action (this run)']
                            + [by['all'][k] for k, _ in OUTCOMES]
                            + [sum(bool(r['won']) for r in group)]])
            lines.append('')

        reasons = Counter()
        for row in group:
            if outcome(row) == 'reset':
                trace = args.runs / row['episode'] / f'{mode}-auto.jsonl'
                reasons.update(fallback_reasons(trace) if trace.exists() else ['trace missing'])
        if reasons:
            lines += ['Why compensation fell back to reset:', '']
            lines += table(['Reason', 'Recoveries'], [[k, v] for k, v in reasons.most_common()])
            lines.append('')

        # Irreversible actions left in the world by a compensation that took effect.
        harmless, harmful, kept = 0, 0, Counter()  # same as the clean run's, or not
        for row in group:
            effects = [e for e in (row['irreversible_effects'] or '').split('|') if e]
            if not effects:
                continue
            clean = actions(args.clean / schedule[row['episode']]['trace'])
            foreign = [e for e in effects if e not in clean]
            harmful += bool(foreign)
            harmless += not foreign
            kept.update(e.split()[0] for e in effects)
        compensated = by['all']['compensated']
        lines += [f'Irreversible actions left in the world, of {compensated} compensated recoveries: '
                  f'{harmless} only ones the clean run also takes (the task needs them anyway), '
                  f'{harmful} at least one the clean run never takes (the world is left different '
                  f'from a clean run\'s). '
                  f'By verb: {", ".join(f"{v} {k}" for k, v in kept.most_common()) or "none"}.', '']

        # Cost of the restoration that compensation replaced: the same recovery with reset.
        pairs = [(r, ended_reset[r['episode'], mode]) for r in group if outcome(r) == 'compensated'
                 and (r['episode'], mode) in ended_reset]
        if pairs:
            lines += table(['Restoration (compensated recoveries)', 'Median environment actions',
                            'Median seconds'],
                           [['compensation (this run)', median([r['world_actions'] for r, _ in pairs]),
                             f'{median([r["world_seconds"] for r, _ in pairs]):.2f}'],
                            ['reset and replay (same recovery, results/recovery-mid)',
                             median([b['world_actions'] for _, b in pairs]),
                             f'{median([b["world_seconds"] for _, b in pairs]):.2f}']])
            lines += ['', 'Reset counts as one environment action; a real reset costs about 20 '
                          'steps of time (results/restore.md).', '']

    args.out.write_text('\n'.join(lines) + '\n')
    print(f'Wrote {args.out}')


if __name__ == '__main__':
    main()
