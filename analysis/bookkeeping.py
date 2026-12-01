"""Recovery precision against bookkeeping: what each recovery method must record during a run,
what using that record costs at recovery time, and how much recomputation it saves.

    python -m analysis.bookkeeping --faults results/team-faults --clean results/team-clean \
        --recovery results/recovery-mid --out results/bookkeeping.md

Methods, from least to most bookkeeping, each given the faulty artifact after the episode ended:

* full restart: records only the run configuration (`run_start`) and reruns every call;
* rollback: also records a per-step checkpoint (observation, action space, oracle hint, task,
  memory, action, transition), rolls back to the fault's step and reruns every call from there;
* invalidate and cutoff (selective recovery): also record every agent output, its inputs and
  the call that produced it, so outputs can be reused (invalidate: every non-descendant of the
  faulty artifact; cutoff: every call whose inputs are unchanged).

Storage is the size of the JSON lines each method needs; the full trace adds metrics and
events kept for analysis. Recording time is serializing those records. Recovery bookkeeping is
CPU time, as implemented (agent_recovery.recovery): loading the trace, building the reuse
index (one content signature per recorded call), finding descendants (invalidate), and one
signature per lookup after the rollback. Each timing is the best of `--repeats` runs.

Precision is necessary recomputations over recomputed calls. A recomputation is necessary
when the recovered run's output differs from the recorded output of the same call (role,
step, attempt), or the faulty run never made that call. With cached model calls every
recovery in `--recovery` reproduced the clean run's actions, so the recovered run is the clean
run from the fault's step on, and the necessary calls are the clean calls from that step whose
outputs the faulty run does not have. Work for invalidate and cutoff is taken from the
recoveries in `--recovery` (world restored by reset); restart and rollback rerun the clean run.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

from agent_recovery.recovery import SelectiveReuse, descendants, faulty_artifact, read_records
from analysis.figures import bootstrap
from analysis.report import read

CHECKPOINT = {'observation', 'action_space', 'oracle_hint', 'task', 'memory', 'action'}
METHODS = (('restart', 'Full restart'), ('rollback', 'Rollback to the fault step'),
           ('invalidate', 'Selective, invalidate'), ('cutoff', 'Selective, cutoff'))


def best(function, repeats: int):
    """(fastest seconds, result) of `repeats` calls: the least disturbed by other load."""
    times, result = [], None
    for _ in range(repeats):
        started = time.perf_counter()
        result = function()
        times.append(time.perf_counter() - started)
    return min(times), result


def needed(records: list[dict]) -> dict[str, list[dict]]:
    """The records each method needs, reduced to the fields it uses."""
    start = records[:1]
    artifacts = [r for r in records if r['record'] == 'artifact']
    transitions = [r for r in records if r['record'] == 'event' and r['kind'] == 'transition']
    calls = [{'role': r['details']['role'], 'step': r['step'], 'attempt': r['details']['attempt'],
              'inputs': r['details']['inputs'], 'output': r['artifact_ids'][0]}
             for r in records if r['record'] == 'event' and r['kind'] == 'agent_call_end']
    checkpoint = start + [a for a in artifacts if a['kind'] in CHECKPOINT] + transitions
    return {'restart': start, 'rollback': checkpoint, 'invalidate': start + artifacts + calls + transitions,
            'cutoff': start + artifacts + calls + transitions}


def calls(records: list[dict]) -> dict:
    """(role, step, attempt) -> (output content, metrics) of every agent call."""
    contents = {r['id']: r['content'] for r in records if r['record'] == 'artifact'}
    return {(r['details']['role'], r['step'], r['details']['attempt']):
            (contents[r['artifact_ids'][0]], r['details']['metrics'])
            for r in records if r['record'] == 'event' and r['kind'] == 'agent_call_end'}


def tokens(metrics) -> int:
    return sum(m.get('input_tokens', 0) + m.get('output_tokens', 0) for m in metrics)


def episode(item: dict, faults: Path, clean_dir: Path, recovered: dict, repeats: int) -> dict:
    path = faults / item['episode'] / item['trace']
    load, records = best(lambda: read_records(path), repeats)
    faulty_id = faulty_artifact(records)
    step = next(r['step'] for r in records if r['record'] == 'artifact' and r['id'] == faulty_id)
    parts = needed(records)
    row = {'episode': item['episode'], 'role': item['role'], 'step': step,
           'actions': sum(r.get('kind') == 'action' for r in records)}
    for name, items in parts.items():
        row[f'{name}_bytes'] = sum(len(json.dumps(i)) + 1 for i in items)
        row[f'{name}_record_s'] = best(lambda items=items: [json.dumps(i) for i in items], repeats)[0]
    row['full_bytes'] = path.stat().st_size
    recorded = calls(records)
    index, _ = best(lambda: SelectiveReuse(records, {faulty_id}), repeats)
    traverse, _ = best(lambda: descendants(records, faulty_id), repeats)
    per_lookup = index / len(recorded)

    clean = calls(read_records(clean_dir / item['trace']))
    after = {k: v for k, v in clean.items() if k[1] >= step}
    changed = [m for k, (content, m) in after.items()
               if k not in recorded or recorded[k][0] != content]
    row['necessary'], row['necessary_tokens'] = len(changed), tokens(changed)
    row['necessary_llm_s'] = sum(m.get('llm_latency_seconds', 0) for m in changed)
    row['clean_tokens'] = tokens(m for _, m in clean.values())
    work = {'restart': (len(clean), tokens(m for _, m in clean.values()),
                        sum(m.get('llm_latency_seconds', 0) for _, m in clean.values())),
            'rollback': (len(after), tokens(m for _, m in after.values()),
                         sum(m.get('llm_latency_seconds', 0) for _, m in after.values()))}
    for mode in ('invalidate', 'cutoff'):
        r = recovered[item['episode'], mode]
        work[mode] = (r['recomputed_calls'], r['recomputed_tokens'], r['recomputed_llm_seconds'])
        row[f'{mode}_lookups'] = r['recomputed_calls'] + r['reused_calls']
    row['restart_bookkeeping_s'] = 0.0
    row['rollback_bookkeeping_s'] = load
    row['cutoff_bookkeeping_s'] = load + index + row['cutoff_lookups'] * per_lookup
    row['invalidate_bookkeeping_s'] = load + index + traverse + row['invalidate_lookups'] * per_lookup
    row['load_s'], row['index_s'], row['descendants_s'], row['signature_s'] = (
        load, index, traverse, per_lookup)
    for name, (count, spent, seconds) in work.items():
        row[f'{name}_calls'], row[f'{name}_tokens'], row[f'{name}_llm_s'] = count, spent, seconds
    return row


def table(header: list[str], rows: list[list]) -> list[str]:
    return (['| ' + ' | '.join(header) + ' |', '|---' + '|---:' * (len(header) - 1) + '|']
            + ['| ' + ' | '.join(str(c) for c in row) + ' |' for row in rows])


def mean(rows, key) -> float:
    return statistics.fmean(r[key] for r in rows)


def p95(rows, key) -> float:
    values = sorted(r[key] for r in rows)
    return values[int(0.95 * (len(values) - 1))]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--faults', type=Path, default=Path('results/team-faults'))
    parser.add_argument('--clean', type=Path, default=Path('results/team-clean'))
    parser.add_argument('--recovery', type=Path, default=Path('results/recovery-mid'))
    parser.add_argument('--out', type=Path, default=Path('results/bookkeeping.md'))
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--limit', type=int, help='Only the first N episodes (for testing)')
    args = parser.parse_args()

    schedule = [json.loads(line) for line in (args.recovery / 'schedule.jsonl').read_text().splitlines()]
    recovered = {(r['episode'], r['mode']): r for r in read(args.recovery / 'comparison.csv')
                 if r['world'] == 'reset'}
    rows = [episode(item, args.faults, args.clean, recovered, args.repeats)
            for item in schedule[:args.limit]]
    unmatched = [r for r in read(args.recovery / 'comparison.csv') if r['world'] == 'reset'
                 and r['episode'] in {x['episode'] for x in rows} and not r['matches_clean_actions']]
    n = len(rows)
    kb = 1024

    lines = ['# Recovery precision against bookkeeping', '',
             f'The {n} seed-42 mid-position faults of `{args.recovery}`, each recovered after the '
             'faulty episode ended (cached model calls). Generated by `analysis/bookkeeping.py`; '
             f'timings are the best of {args.repeats} runs on a 2-vCPU instance that other jobs '
             'shared, so they are upper bounds.', '']
    if unmatched:
        lines += [f'**Caution:** {len(unmatched)} recoveries did not reproduce the clean actions, so '
                  'their necessary recomputations are estimated from the clean run.', '']

    lines += ['## What each method must record', '']
    body = [[label, f'{mean(rows, f"{key}_bytes") / kb:.1f}',
             f'{sum(r[f"{key}_bytes"] for r in rows) / sum(r["actions"] + 1 for r in rows) / kb:.2f}',
             f'{mean(rows, f"{key}_bytes") / mean(rows, "full_bytes"):.0%}',
             f'{mean(rows, f"{key}_record_s") * 1000:.2f}']
            for key, label in METHODS]
    body.append(['Full trace (with metrics and events)', f'{mean(rows, "full_bytes") / kb:.1f}',
                 f'{sum(r["full_bytes"] for r in rows) / sum(r["actions"] + 1 for r in rows) / kb:.2f}',
                 '100%', '–'])
    lines += table(['Method', 'KB per episode', 'KB per environment step', 'Share of full trace',
                    'Serializing, ms per episode'], body)
    lines += ['', 'Invalidate and cutoff need the same records: every output and the inputs of the '
                  'call that produced it. They differ in how they use them.', '']

    lines += ['## Bookkeeping at recovery time (CPU, as implemented)', '']
    body = [['Load the trace', f'{mean(rows, "load_s") * 1000:.1f}', f'{p95(rows, "load_s") * 1000:.1f}',
             'rollback, invalidate, cutoff'],
            ['Build the reuse index (a signature per recorded call)', f'{mean(rows, "index_s") * 1000:.1f}',
             f'{p95(rows, "index_s") * 1000:.1f}', 'invalidate, cutoff'],
            ['Find the descendants of the faulty artifact', f'{mean(rows, "descendants_s") * 1000:.2f}',
             f'{p95(rows, "descendants_s") * 1000:.2f}', 'invalidate'],
            ['One lookup (a signature of the new inputs)', f'{mean(rows, "signature_s") * 1000:.3f}',
             f'{p95(rows, "signature_s") * 1000:.3f}', 'invalidate, cutoff']]
    lines += table(['Step', 'Mean ms', '95th percentile ms', 'Used by'], body) + ['']

    lines += ['## Precision and the work it saves', '']
    necessary = sum(r['necessary'] for r in rows)
    necessary_tokens = sum(r['necessary_tokens'] for r in rows)
    body = []
    for key, label in METHODS:
        recomputed = sum(r[f'{key}_calls'] for r in rows)
        mean_t, low, high = bootstrap(rows, lambda r, key=key: r[f'{key}_tokens'] / r['clean_tokens'])
        body.append([label, f'{recomputed / n:.1f}', f'{necessary / recomputed:.0%}',
                     f'{necessary_tokens / sum(r[f"{key}_tokens"] for r in rows):.0%}',
                     f'{mean_t:.2f}x [{low:.2f}, {high:.2f}]',
                     f'{mean(rows, f"{key}_llm_s"):.1f}', f'{mean(rows, f"{key}_bookkeeping_s") * 1000:.1f}'])
    mean_t, low, high = bootstrap(rows, lambda r: r['necessary_tokens'] / r['clean_tokens'])
    body.append(['Ideal: only the necessary calls', f'{necessary / n:.1f}', '100%', '100%',
                 f'{mean_t:.2f}x [{low:.2f}, {high:.2f}]', f'{mean(rows, "necessary_llm_s"):.1f}', '–'])
    lines += table(['Method', 'Recomputed calls', 'Precision (calls)', 'Precision (tokens)',
                    'Work after detection (tokens / clean)', 'LLM seconds after detection',
                    'Bookkeeping ms'], body) + ['']
    over = [r for r in rows if r['necessary'] > r['cutoff_calls']]
    lines += [f'Calls per episode: {mean(rows, "restart_calls"):.1f}, of which {mean(rows, "restart_calls") * 3 / 5:.1f} '
              'are LLM calls (observation, memory, planner); constraints and verifier are '
              f'deterministic. Episodes where cutoff recomputed fewer calls than were necessary: '
              f'{len(over)}.', '']

    # What the extra bookkeeping buys, step by step up the ladder.
    lines += ['## What each step up in bookkeeping buys', '']
    body = []
    for (low_key, low_label), (high_key, high_label) in zip(METHODS, METHODS[1:]):
        extra_kb = mean(rows, f'{high_key}_bytes') / kb - mean(rows, f'{low_key}_bytes') / kb
        extra_ms = (mean(rows, f'{high_key}_bookkeeping_s') - mean(rows, f'{low_key}_bookkeeping_s')) * 1000
        saved_tokens = mean(rows, f'{low_key}_tokens') - mean(rows, f'{high_key}_tokens')
        saved_s = mean(rows, f'{low_key}_llm_s') - mean(rows, f'{high_key}_llm_s')
        body.append([f'{low_label} → {high_label}', f'{extra_kb:+.1f}', f'{extra_ms:+.1f}',
                     f'{saved_tokens:,.0f}', f'{saved_s:.1f}',
                     f'{saved_s / (extra_ms / 1000):,.0f}x' if extra_ms > 0 else '–'])
    lines += table(['Step', 'Extra KB stored', 'Extra bookkeeping ms', 'Tokens saved',
                    'LLM seconds saved', 'LLM time saved per bookkeeping time'], body) + ['']

    # By fault stage: where precision pays.
    lines += ['## By fault stage', '']
    body = []
    for stage in ('environment', 'observation', 'memory', 'planner'):
        group = [r for r in rows if r['role'] == stage]
        if not group:
            continue
        cells = [stage, len(group)]
        for key, _ in METHODS:
            recomputed = sum(r[f'{key}_calls'] for r in group)
            cells.append(f'{sum(r["necessary"] for r in group) / recomputed:.0%} / '
                         f'{statistics.fmean(r[f"{key}_tokens"] / r["clean_tokens"] for r in group):.2f}x')
        body.append(cells)
    lines += table(['Fault stage', 'n'] + [f'{label}: precision / work' for _, label in METHODS], body)
    lines.append('')

    args.out.write_text('\n'.join(lines) + '\n')
    print(f'Wrote {args.out}')


if __name__ == '__main__':
    main()
