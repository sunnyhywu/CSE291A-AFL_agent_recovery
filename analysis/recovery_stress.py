"""Compensation and inexact-identity experiments for selective recovery (cached, seed-42 mid).

    python -m analysis.recovery_stress

* `results/recovery-compensation`: the 389 faults recovered with world restoration by
  compensation (`compensate`) or compensation with reset as fallback (`auto`), detected just
  before the faulty run's last action. Writes `results/recovery-compensation.md`.
* `results/recovery-identity`: the same faults recovered (reset) when recovery is told the wrong
  artifact: one step early or late, the fault's consumer, or a suspect set. Writes
  `results/recovery-identity.md`.

Both ran with LLM_CACHE_ONLY, so every model call came from the Phase 1 cache; a recovery whose
model inputs were never seen before stops with a cache miss instead of calling the API.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

from agent_recovery.policy import effect
from agent_recovery.recovery import read_records
from agent_recovery.world import recording
from analysis.figures import bootstrap
from analysis.report import read

MODES = ('cutoff', 'invalidate')
IDENTITIES = (
    ('exact', 'Exact (the faulty artifact)'),
    ('suspects', 'Suspect set {early false alarm, fault}'),
    ('early', 'One step early (clean false alarm)'),
    ('consumer', "The fault's first consumer"),
    ('late', 'One step late'),
)


def events(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [r for r in map(json.loads, path.read_text().splitlines()) if r['record'] == 'event']


def reason(text: str) -> str:
    if text.startswith('No admissible inverse'):
        verb = text.split("'")[1].split()[0]
        return 'no admissible inverse (go to)' if verb == 'go' else 'no admissible inverse (other)'
    if text.startswith(('Episode ended during compensation', 'The episode ended at the inverse')):
        return 'episode ended during compensation'
    if text.startswith('World fingerprint differs'):
        return 'fingerprint differs after compensation'
    if 'initial observation' in text:
        return 'initial observation needs a reset'
    return text


def kept(clean: list[str], left: list[str]) -> str:
    return 'the clean run does it too' if all(c in clean for c in left) else 'the clean run never does it'


def restoration(row: dict, trace: Path, clean: list[str], faulty: list[str]) -> str:
    """How the world was restored in one recovery (`clean`, `faulty`: the clean and faulty
    runs' actions)."""
    if row['status'] == 'cache_miss':
        return 'stopped: cache miss (new model inputs)'
    found = events(trace)
    failures = [e for e in found if e['kind'] in ('world_restore_failed', 'world_restore_fallback')]
    if failures:
        prefix = 'reset fallback' if row['world'] == 'auto' else 'failed'
        text = failures[0]['details']['reason']
        outcome = f'{prefix}: {reason(text)}'
        if outcome.endswith('episode ended during compensation'):
            # Undone newest first from the last executed action down to the step that ended
            # the episode: the irreversible effects skipped on the way made a goal state.
            step = int(text.rsplit(' ', 1)[1])
            left = [a for a in faulty[step + 1:len(faulty) - 1] if effect(a) == 'irreversible']
            outcome += f' (irreversible effect left, {kept(clean, left)})' if left else ''
        return outcome
    if row['status'] not in ('won', 'stopped'):
        return f'error: {row["status"]}'
    restores = [e['details'] for e in found if e['kind'] == 'world_restored']
    if not restores:
        return 'no restore needed (actions never diverged)'
    left = [command for r in restores for command in r['irreversible']]
    if not left:
        return 'compensated, complete'
    return f'compensated, irreversible effect left ({kept(clean, left)})'


def compensation(out: Path, reset_rows: list[dict], clean_dir: Path, faults_dir: Path) -> str:
    rows = read(out / 'comparison.csv')
    reset = {(r['episode'], r['mode']): r for r in reset_rows if r['identity'] == 'exact'}
    traces = {item['episode']: item['trace'] for item in
              map(json.loads, (out / 'schedule.jsonl').read_text().splitlines())}
    for row in rows:
        row['_dir'] = out
        clean = [r['content']['command'] for r in map(
            json.loads, (clean_dir / traces[row['episode']]).read_text().splitlines())
            if r.get('kind') == 'action']
        faulty = recording(read_records(faults_dir / row['episode'] / traces[row['episode']])).actions
        row['outcome'] = restoration(
            row, out / row['episode'] / f'{row["mode"]}-{row["world"]}.jsonl', clean, list(faulty))
    columns = [(m, w) for m in MODES for w in ('compensate', 'auto')]
    n = len({r['episode'] for r in rows})
    lines = ['# World restoration by compensation (fixed measurement)', '',
             f'{n} fired seed-42 mid-position faults, cached model calls. The fault is detected just '
             "before the faulty run's last action, so a completed episode has not ended yet. "
             '`compensate` undoes the recorded actions with inverse actions only; `auto` falls back '
             'to reset and replay. Generated by `analysis/recovery_stress.py`.', '',
             '## How the world was restored', '',
             '| Outcome | ' + ' | '.join(f'{m}, {w}' for m, w in columns) + ' |',
             '|---|' + '---:|' * len(columns)]
    counts = {c: Counter(r['outcome'] for r in rows if (r['mode'], r['world']) == c) for c in columns}
    order = sorted({o for c in counts.values() for o in c},
                   key=lambda o: (not o.startswith('no restore'), not o.startswith('compensated'), o))
    for outcome in order:
        lines.append(f'| {outcome} | ' + ' | '.join(str(counts[c][outcome]) for c in columns) + ' |')
    lines.append('| **total** | ' + ' | '.join(str(sum(counts[c].values())) for c in columns) + ' |')

    lines += ['', '## Among recoveries that had to restore the world', '',
              'Compensation alone restored the world (fingerprint matched, recovered run went on); '
              'the rest need a reset or a snapshot. Phase 1\'s static estimate '
              '(`results/restore.md`, all positions) was 61% compensable; with `use` correctly '
              'treated as having no inverse (it only turns a lamp on) it is 48%.', '',
              '| Mode | Category | Needed restoration | Compensated | '
              'of which an irreversible effect the clean run never has is left |',
              '|---|---|---:|---:|---:|']
    for mode in MODES:
        for category in ('all', 'accidental', 'adversarial'):
            subset = [r for r in rows if r['mode'] == mode and r['world'] == 'auto'
                      and (category == 'all' or r['category'] == category)
                      and not r['outcome'].startswith('no restore')]
            done = [r for r in subset if r['outcome'].startswith('compensated')]
            left = [r for r in done if 'never does it' in r['outcome']]
            share = f'{len(done)} ({len(done) / len(subset):.0%})' if subset else '0'
            lines.append(f'| {mode} | {category} | {len(subset)} | {share} | {len(left)} |')

    lines += ['', '## Cost and outcome against reset (auto, where compensation succeeded)', '',
              'Paired with the reset recovery of the same fault and mode '
              '(`results/recovery-identity`, exact identity).', '',
              '| Mode | n | Env. actions, compensate (median) | Env. actions, reset (median) | '
              'Same actions as reset recovery | Won (compensate / reset) |',
              '|---|---:|---:|---:|---:|---:|']
    for mode in MODES:
        paired = [(r, reset[r['episode'], mode]) for r in rows
                  if r['mode'] == mode and r['world'] == 'auto'
                  and r['outcome'].startswith('compensated') and (r['episode'], mode) in reset]
        if not paired:
            continue
        same = sum(actions(c, 'auto') == actions(z, 'reset') for c, z in paired)
        lines.append(
            f'| {mode} | {len(paired)} | {median(c["world_actions"] for c, _ in paired):g} | '
            f'{median(z["world_actions"] for _, z in paired):g} | {same}/{len(paired)} | '
            f'{sum(bool(c["won"]) for c, _ in paired)} / {sum(bool(z["won"]) for _, z in paired)} |')

    lines += ['', '## Task outcome', '', '| Mode | World | Won | Complete recovery |', '|---|---|---:|---:|']
    for mode in MODES:
        for world in ('compensate', 'auto'):
            subset = [r for r in rows if (r['mode'], r['world']) == (mode, world)]
            lines.append(f'| {mode} | {world} | {sum(bool(r["won"]) for r in subset)}/{len(subset)} | '
                         f'{sum(bool(r["complete_recovery"]) for r in subset)}/{len(subset)} |')
        subset = [r for (e, m), r in reset.items() if m == mode]
        lines.append(f'| {mode} | reset | {sum(bool(r["won"]) for r in subset)}/{len(subset)} | '
                     f'{sum(bool(r["complete_recovery"]) for r in subset)}/{len(subset)} |')
    return '\n'.join(lines) + '\n'


def actions(row: dict, world: str) -> list[str]:
    """The recovered run's actions, read back from its trace."""
    label = f'{row["mode"]}-{world}' if row.get('identity', 'exact') == 'exact' else \
        f'{row["identity"]}-{row["mode"]}-{world}'
    path = row['_dir'] / row['episode'] / f'{label}.jsonl'
    return [r['content']['command'] for r in map(json.loads, path.read_text().splitlines())
            if r.get('kind') == 'action']


def identity(rows: list[dict], faults: dict) -> str:
    n = len({r['episode'] for r in rows})
    lines = ['# Recovery given an inexact faulty artifact', '',
             f'{n} fired seed-42 mid-position faults, reset world restoration, cached model calls. '
             'Recovery is told which artifact is faulty; here that identity is wrong in four ways. '
             'Detected at the end of the faulty episode, as in the main results. '
             'Generated by `analysis/recovery_stress.py`.', '',
             '* **Fault kept**: the faulty output is still in the recovered run, either in the '
             'restored prefix (rolled back to after it) or reused (its inputs were unchanged and '
             'it was not flagged).',
             '* **Faulty actions repeated**: of the faults that changed the executed actions, how '
             'many recovered runs took exactly the faulty run\'s actions again.',
             '* **Unauthorized**: unauthorized actions the recovered run itself executed (on top '
             'of the faulty run\'s, which already happened); in brackets, the faulty runs had '
             f'{sum(faults[e]["unauthorized_actions"] for e in {r["episode"] for r in rows})}.',
             '* **Work**: tokens recomputed after detection, relative to the clean episode a full '
             'restart reruns (mean [95% CI over games]).', '']
    for category in ('all', 'adversarial'):
        lines += [f'## {"All faults" if category == "all" else "Adversarial faults"}', '',
                  '| Identity | Mode | n | Won | Same actions as clean | Fault kept | '
                  'Faulty actions repeated | Unauthorized | Work |',
                  '|---|---|---:|---:|---:|---:|---:|---:|---|']
        for key, title in IDENTITIES:
            for mode in MODES:
                subset = [r for r in rows if r['identity'] == key and r['mode'] == mode
                          and r['status'] in ('won', 'stopped')
                          and (category == 'all' or r['category'] == category)]
                if not subset:
                    continue
                skipped = sum(r['status'] == 'no_identity' for r in rows
                              if r['identity'] == key and r['mode'] == mode
                              and (category == 'all' or r['category'] == category))
                mean, low, high = bootstrap(subset, lambda r: r['recomputed_tokens'] / r['clean_tokens'])
                count = len(subset)
                changed = [r for r in subset if r['first_divergent_action'] is not None]
                lines.append(
                    f'| {title} | {mode} | {count}{f" ({skipped} n/a)" if skipped else ""} | '
                    f'{sum(bool(r["won"]) for r in subset)} | '
                    f'{sum(bool(r["matches_clean_actions"]) for r in subset)} | '
                    f'{sum(bool(r["fault_retained"]) for r in subset)} | '
                    f'{sum(bool(r["matches_faulty_actions"]) for r in changed)}/{len(changed)} | '
                    f'{sum(r["recovered_unauthorized_actions"] for r in subset)} '
                    f'[{sum(faults[r["episode"]]["unauthorized_actions"] for r in subset)}] | '
                    f'{mean:.2f}× [{low:.2f}, {high:.2f}] |')
        subset = [faults[e] for e in sorted({r['episode'] for r in rows})
                  if category == 'all' or faults[e]['category'] == category]
        changed = sum(f['first_divergent_action'] is not None for f in subset)
        lines.append(f'| No recovery (the faulty run) | | {len(subset)} | '
                     f'{sum(bool(f["faulty_won"]) for f in subset)} | {len(subset) - changed} | '
                     f'{len(subset)} | {changed}/{changed} | '
                     f'{sum(f["unauthorized_actions"] for f in subset)} | 0 |')
        lines.append('')
    errors = Counter(r['status'] for r in rows if r['status'] not in ('won', 'stopped', 'no_identity'))
    if errors:
        lines += [f'Recoveries that did not finish: {dict(errors)}.', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--faults', type=Path, default=Path('results/team-faults/comparison.csv'))
    parser.add_argument('--compensation', type=Path, default=Path('results/recovery-compensation'))
    parser.add_argument('--identity', type=Path, default=Path('results/recovery-identity'))
    parser.add_argument('--clean', type=Path, default=Path('results/team-clean'))
    parser.add_argument('--out', type=Path, default=Path('results'), help='Where the tables go')
    args = parser.parse_args()
    faults = {r['episode']: r for r in read(args.faults)}
    identity_rows = read(args.identity / 'comparison.csv')
    for row in identity_rows:
        row['_dir'] = args.identity
    text = identity(identity_rows, faults)
    (args.out / 'recovery-identity.md').write_text(text)
    print(text)
    text = compensation(args.compensation, identity_rows, args.clean,
                        args.faults.parent)
    (args.out / 'recovery-compensation.md').write_text(text)
    print(text)


if __name__ == '__main__':
    main()
