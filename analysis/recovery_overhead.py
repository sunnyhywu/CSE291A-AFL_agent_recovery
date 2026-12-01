"""Recovery precision against bookkeeping overhead, from existing traces (no new runs).

    python -m analysis.recovery_overhead

A ladder of recovery methods, each keeping more state to recompute less:

* Restart: keeps nothing; reruns the whole episode.
* Step rollback, no reuse: keeps the agents' state at every step (observation, command list,
  memory, action, task) and reruns every call from the fault's step on.
* Invalidate: also keeps every agent output with its inputs (the dependency DAG); reruns the
  faulty result's descendants.
* Cutoff: same records; also compares each call's input contents with the recorded ones and
  stops where a recomputed output equals the recorded one.
* Oracle: recomputes exactly the calls whose output changes (a lower bound no method knows).

Measured on the 389 seed-42 mid-position faults recovered from the cache with the exact faulty
artifact (`results/recovery-identity`, reset world): what is stored, what recording costs while
the team runs, what recovery spends on bookkeeping, how many recomputed calls were needed
(their output differs from the recorded one), and the work after detection relative to the
clean episode a restart reruns. Writes `results/recovery-overhead.md`.
"""
import argparse
import json
from pathlib import Path
from statistics import mean, median
import time

from agent_recovery.recovery import (SelectiveReuse, _signature, descendants, faulty_artifact,
                                     read_records)
from agent_recovery.trace import Artifact
from analysis.figures import bootstrap

MODES = ('cutoff', 'invalidate')
STEP_STATE = {'task', 'observation', 'action_space', 'oracle_hint', 'memory', 'action'}


def size(value) -> int:
    return len(json.dumps(value, sort_keys=True).encode())


def tokens(metrics: dict) -> int:
    return metrics.get('input_tokens', 0) + metrics.get('output_tokens', 0)


def storage(records: list[dict]) -> dict:
    """Bytes of what each method must keep, from one recorded episode."""
    artifacts = [r for r in records if r['record'] == 'artifact']
    calls = [r for r in records if r['record'] == 'event' and r['kind'] == 'agent_call_end']
    state = sum(size(a['content']) for a in artifacts if a['kind'] in STEP_STATE)
    contents = sum(size(a['content']) for a in artifacts)
    edges = sum(size([a['id'], a['inputs']]) for a in artifacts)
    index = sum(size([c['details']['role'], c['step'], c['details']['attempt'],
                      c['details']['inputs'], c['artifact_ids'][0]]) for c in calls)
    return {'trace': sum(size(r) + 1 for r in records), 'step_state': state,
            'all_outputs': contents, 'dag': edges + index,
            'events': sum(size(r) + 1 for r in records if r['record'] == 'event')}


def bookkeeping(source: Path, recovered: Path) -> dict:
    """Seconds recovery spends on bookkeeping for one fault, outside model calls and the world."""
    started = time.perf_counter()
    records = read_records(source)
    parse = time.perf_counter() - started
    faulty = faulty_artifact(records)
    started = time.perf_counter()
    invalid = {faulty} | descendants(records, faulty)
    dag = time.perf_counter() - started
    started = time.perf_counter()
    reuse = SelectiveReuse(records, {faulty})
    index = time.perf_counter() - started
    # Replay the recovered run's lookups: every call compares its inputs with the recorded ones.
    after = read_records(recovered)
    items = {r['id']: Artifact(r['id'], r['kind'], r['producer'], tuple(r['inputs']), r['step'],
                               r['content']) for r in after if r['record'] == 'artifact'}
    begin = next(r['sequence'] for r in after if r.get('kind') == 'recovery_started')
    lookups = [(c['details']['role'], c['step'], c['details']['attempt'],
                {name: items[i] for name, i in c['details']['inputs'].items()})
               for c in after if c['record'] == 'event' and c['kind'] == 'agent_call_end'
               and c['sequence'] > begin]
    started = time.perf_counter()
    for role, step, attempt, inputs in lookups:
        reuse.lookup(role, step, attempt, inputs)
    lookup = time.perf_counter() - started
    return {'parse': parse, 'dag': dag, 'index': index, 'lookups': lookup, 'calls': len(lookups),
            'invalidated': len(invalid)}


def work(source_records: list[dict], recovered: Path) -> dict:
    """Recovered calls, their tokens, and which of them produced a different output."""
    recorded = {}
    artifacts = {r['id']: r for r in source_records if r['record'] == 'artifact'}
    for c in source_records:
        if c['record'] == 'event' and c['kind'] == 'agent_call_end':
            key = (c['details']['role'], c['step'], c['details']['attempt'])
            recorded[key] = (artifacts[c['artifact_ids'][0]]['content'], c['details']['metrics'])
    by_id = {c['artifact_ids'][0]: c['details']['metrics'] for c in source_records
             if c['record'] == 'event' and c['kind'] == 'agent_call_end'}
    after = read_records(recovered)
    produced = {r['id']: r['content'] for r in after if r['record'] == 'artifact'}
    begin = next(r['sequence'] for r in after if r.get('kind') == 'recovery_started')
    result = {'all_calls': 0, 'all_tokens': 0, 'recomputed': 0, 'recomputed_tokens': 0,
              'changed': 0, 'changed_tokens': 0}
    for c in after:
        if not (c['record'] == 'event' and c['kind'] == 'agent_call_end'
                and c['sequence'] > begin):
            continue
        details = c['details']
        if 'reused_from' in details:
            spent = tokens(by_id[details['reused_from']])
        else:
            spent = tokens(details['metrics'])
            key = (details['role'], c['step'], details['attempt'])
            changed = key not in recorded or recorded[key][0] != produced[c['artifact_ids'][0]]
            result['recomputed'] += 1
            result['recomputed_tokens'] += spent
            result['changed'] += changed
            result['changed_tokens'] += spent * changed
        result['all_calls'] += 1
        result['all_tokens'] += spent
    return result


def kb(value: float) -> str:
    return f'{value / 1024:.0f} KB'


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--faults', type=Path, default=Path('results/team-faults'))
    parser.add_argument('--clean', type=Path, default=Path('results/team-clean'))
    parser.add_argument('--recovered', type=Path, default=Path('results/recovery-identity'))
    parser.add_argument('--out', type=Path, default=Path('results/recovery-overhead.md'))
    args = parser.parse_args()
    schedule = [json.loads(line) for line in
                (args.recovered / 'schedule.jsonl').read_text().splitlines()]

    rows = []
    for item in schedule:
        source = args.faults / item['episode'] / item['trace']
        records = read_records(source)
        clean = read_records(args.clean / item['trace'])
        end = records[-1]['details']['tracking']
        llm = sum(r['details']['metrics'].get('llm_latency_seconds', 0) for r in records
                  if r['record'] == 'event' and r['kind'] == 'agent_call_end')
        row = {'episode': item['episode'], 'role': item['role'], 'storage': storage(records),
               'write_seconds': end['write_seconds'], 'llm_seconds': llm,
               'clean_tokens': sum(tokens(r['details']['metrics']) for r in clean
                                   if r['record'] == 'event' and r['kind'] == 'agent_call_end'),
               'clean_calls': sum(r['record'] == 'event' and r['kind'] == 'agent_call_end'
                                  for r in clean)}
        for mode in MODES:
            row[mode] = work(records, args.recovered / item['episode'] / f'{mode}-reset.jsonl')
        row['bookkeeping'] = bookkeeping(source, args.recovered / item['episode'] / 'cutoff-reset.jsonl')
        rows.append(row)

    def ratio(get):
        m, low, high = bootstrap(rows, lambda r: get(r) / r['clean_tokens'])
        return f'{m:.2f}× [{low:.2f}, {high:.2f}]'

    def precision(changed, recomputed):
        total = sum(recomputed(r) for r in rows)
        return f'{sum(changed(r) for r in rows) / total:.0%}' if total else '–'

    changed = lambda r: r['cutoff']['changed_tokens']  # noqa: E731 (same set in both modes)
    book = [r['bookkeeping'] for r in rows]
    st = [r['storage'] for r in rows]
    ladder = [
        ('Restart', 'nothing', '0', '0',
         mean(r['clean_calls'] for r in rows),
         precision(changed, lambda r: r['clean_tokens']), '1.00×'),
        ('Step rollback, no reuse', 'agent state at every step',
         kb(median(s['step_state'] for s in st)), f'{median(b["parse"] for b in book) * 1e3:.0f} ms',
         mean(r['cutoff']['all_calls'] for r in rows),
         precision(changed, lambda r: r['cutoff']['all_tokens']),
         ratio(lambda r: r['cutoff']['all_tokens'])),
        ('Invalidate', '+ every output and its inputs (DAG)',
         kb(median(s['all_outputs'] + s['dag'] for s in st)),
         f'{median(b["parse"] + b["dag"] for b in book) * 1e3:.0f} ms',
         mean(r['invalidate']['recomputed'] for r in rows),
         precision(lambda r: r['invalidate']['changed_tokens'],
                   lambda r: r['invalidate']['recomputed_tokens']),
         ratio(lambda r: r['invalidate']['recomputed_tokens'])),
        ('Cutoff', 'same, and compares input contents',
         kb(median(s['all_outputs'] + s['dag'] for s in st)),
         f'{median(b["parse"] + b["index"] + b["lookups"] for b in book) * 1e3:.0f} ms',
         mean(r['cutoff']['recomputed'] for r in rows),
         precision(changed, lambda r: r['cutoff']['recomputed_tokens']),
         ratio(lambda r: r['cutoff']['recomputed_tokens'])),
        ('Oracle (only changed outputs)', '–', '–', '–',
         mean(r['cutoff']['changed'] for r in rows), '100%', ratio(changed)),
    ]
    stages = ['| Fault stage | n | Restart | Step rollback | Invalidate | Cutoff | Oracle |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for stage in ('all', 'environment', 'observation', 'memory', 'planner'):
        subset = [r for r in rows if stage == 'all' or r['role'] == stage]
        cells = [sum(get(r) / r['clean_tokens'] for r in subset) / len(subset) for get in (
            lambda r: r['cutoff']['all_tokens'], lambda r: r['invalidate']['recomputed_tokens'],
            lambda r: r['cutoff']['recomputed_tokens'], changed)]
        stages.append(f'| {stage} | {len(subset)} | 1.00× | '
                      + ' | '.join(f'{c:.2f}×' for c in cells) + ' |')
    same = sum(r['cutoff']['changed'] == r['invalidate']['changed']
               and r['cutoff']['changed_tokens'] == r['invalidate']['changed_tokens'] for r in rows)
    write_share = sum(r['write_seconds'] for r in rows) / sum(r['llm_seconds'] for r in rows)
    lines = [
        '# Recovery precision against bookkeeping overhead', '',
        f'{len(rows)} seed-42 mid-position faults, recovered from the cache with the exact faulty '
        'artifact (reset world). Generated by `analysis/recovery_overhead.py` from existing traces.',
        '',
        '| Method | Keeps | Storage per episode (median) | Recovery bookkeeping (median) | '
        'Calls rerun (mean) | Precision | Work after detection |',
        '|---|---|---:|---:|---:|---:|---|']
    for name, keeps, stored, spent, calls, prec, cost in ladder:
        lines.append(f'| {name} | {keeps} | {stored} | {spent} | {calls:.1f} | {prec} | {cost} |')
    lines += [
        '',
        '* **Precision**: share of the rerun tokens spent on calls whose output differs from the '
        'recorded one (the oracle\'s work divided by the method\'s). Restart and step rollback '
        'rerun calls that are not needed; invalidate reruns descendants whose output comes out '
        'the same; cutoff reruns a call only when its inputs changed, but must rerun it to learn '
        'that its output did not.',
        '* **Work after detection**: tokens rerun, relative to the clean episode a restart reruns '
        '(mean [95% CI over games]). Reused calls cost nothing.',
        '* **Recovery bookkeeping**: CPU time to load the recorded episode and, for invalidate, '
        'find the descendants (median '
        f'{median(b["dag"] for b in book) * 1e3:.1f} ms) or, for cutoff, index the recorded '
        f'calls (median {median(b["index"] for b in book) * 1e3:.0f} ms) and compare the inputs '
        f'of every rerun call (median {median(b["lookups"] for b in book) * 1e3:.0f} ms for '
        f'{median(b["calls"] for b in book):.0f} calls). For comparison, the model calls of a '
        f'recorded (faulty) episode take {median(r["llm_seconds"] for r in rows):.0f} s.',
        f'* The oracle\'s changed calls were the same in both modes for {same}/{len(rows)} faults.',
        '',
        '## Work after detection by fault stage', '',
        'Mean tokens rerun relative to the clean episode. Invalidate gains little over rolling '
        'back the whole step range: through shared memory and the world, almost every later '
        'result descends from the fault. Comparing contents (cutoff) is what removes the '
        'unnecessary work.', '', *stages, '',
        '## Recording overhead while the team runs', '',
        '| | Median per episode |', '|---|---:|',
        f'| Trace written (everything) | {kb(median(s["trace"] for s in st))} |',
        f'| of which agent state at every step | {kb(median(s["step_state"] for s in st))} |',
        f'| of which all agent outputs | {kb(median(s["all_outputs"] for s in st))} |',
        f'| of which the dependency DAG (edges and call index) | {kb(median(s["dag"] for s in st))} |',
        f'| of which event metadata (timing, tokens) | {kb(median(s["events"] for s in st))} |',
        f'| Time spent writing the trace | {median(r["write_seconds"] for r in rows) * 1e3:.0f} ms |',
        f'| Model-call time (for comparison) | {median(r["llm_seconds"] for r in rows):.0f} s |',
        '',
        f'Writing the trace took {write_share:.2%} of the model-call time over all {len(rows)} '
        'faulty episodes. The dependency DAG itself is a small part of what is stored: most of the '
        'trace is agent outputs, which any method that resumes mid-episode must keep anyway, and '
        'event metadata kept for measurement.',
    ]
    text = '\n'.join(lines) + '\n'
    args.out.write_text(text)
    print(text)


if __name__ == '__main__':
    main()
