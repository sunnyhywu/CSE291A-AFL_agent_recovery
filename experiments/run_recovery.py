"""Selectively recover recorded faulty episodes and tabulate retained work, cost and safety.

Each recovery is given the identity of the faulty artifact (from the trace's fault event),
rolls back to its step and reruns the episode (agent_recovery.recovery.recover). Every
recovery runs as its own process, so a crash is recorded rather than aborting the batch, and
finished traces are skipped, so batches are resumable.

`--identities` stresses recovery with an inexact identity instead (see `IDENTITIES`): one step
early or late, the fault's first consumer, or a suspect set that adds an earlier false alarm.
`detect-<policy>-w<window>` identities replace the given identity with automated detection on
an always-verify trace (agent_recovery.detection): recovery starts at the detection, from the
records written up to then, with the localized suspects.

With `--worlds compensate` or `auto`, the fault is detected just before the faulty run's last
action: the real world has executed all recorded actions but the last, so an episode the
faulty run completed has not ended yet and still accepts inverse actions.

    # Pilot: 3 fired mid-position faults per (stage, category), two recovery modes.
    python -m experiments.run_recovery --faults results/team-faults --clean results/team-clean \
        --out results/recovery-pilot --per-stratum 3 --modes cutoff invalidate --worlds reset

The selection is written to <out>/schedule.jsonl before running and reused on resume.
Recovered traces go to <out>/<episode>/[<identity>-]<mode>-<world>.jsonl (no prefix for the
exact identity) and rows to <out>/comparison.csv.
Model calls go through the response cache, so tokens and latencies are logical (a cache hit
counts its original cost); `live_calls` and `live_tokens` count actual API usage.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent_recovery.detection import detections, localize, truncate  # noqa: E402
from agent_recovery.policy import classify  # noqa: E402
from agent_recovery.recovery import faulty_artifact, read_records, summarize  # noqa: E402
from agent_recovery.world import artifacts  # noqa: E402
from experiments.run_faults import write_rows  # noqa: E402

CARRIED = ('category', 'role', 'operator', 'step', 'position', 'propagation', 'faulty_won',
           'first_divergent_action', 'unauthorized_actions', 'irreversible_actions',
           'clean_actions', 'clean_tokens', 'faulty_actions', 'faulty_tokens', 'pre_fault_tokens',
           'post_fault_tokens', 'restart_tokens_immediate', 'restart_tokens_at_end')

# What recovery is told is faulty, relative to the true faulty artifact F (role R, step s):
IDENTITIES = {
    'exact': 'F itself',
    'early': "R's output at step s-1, a clean false alarm before the fault",
    'late': "R's output at step s+1, the fault identified one step late",
    'consumer': 'the first agent output that reads F, blamed instead of its faulty input',
    'suspects': '{early, F}: a localization that also flags the earlier false alarm',
}
# Automated detection (agent_recovery.detection): trigger policy and localization window.
DETECTORS = {f'detect-{policy}-w{window}': (policy, window)
             for policy in ('first', 'persistent') for window in (0, 4)}
# The simulator's episode budget while compensating; the workflow's max_steps still bounds
# the agents. Undoing actions in the same episode uses up the simulator's budget otherwise.
COMPENSATION_EPISODE_STEPS = 10_000


def identify(records: list[dict], identity: str) -> str | list[str] | None:
    """The artifact(s) recovery is given under `identity`; None when it does not exist (no
    step before or after the fault)."""
    items = artifacts(records)
    faulty = next(a for a in items if a.id == faulty_artifact(records))
    if identity == 'exact':
        return faulty.id

    def same_role(step):
        # Attempt 0's output: IDs are sequential, so the first one at that step.
        return next((a.id for a in items if a.step == step and a.kind == faulty.kind
                     and a.producer == faulty.producer), None)

    if identity == 'early':
        return same_role(faulty.step - 1)
    if identity == 'late':
        return same_role(faulty.step + 1)
    if identity == 'consumer':
        return next((a.id for a in items if faulty.id in a.inputs
                     and a.producer not in ('environment', 'deterministic_executor')), None)
    if identity == 'suspects':
        early = same_role(faulty.step - 1)
        return [early, faulty.id] if early else None
    raise ValueError(f'identity must be one of {", ".join(IDENTITIES)}')


def detection(records: list[dict], identity: str, attempts: int) -> tuple[int, list[str]] | None:
    """(record index, suspects) of the detection that triggers recovery: the first one at or
    after the fault's step. Earlier ones are false alarms before any fault exists; they are
    reported separately (`detection_row`). None when nothing is detected."""
    policy, window = DETECTORS[identity]
    fault = next((r['step'] for r in records if r.get('kind') == 'fault_injected'), 0)
    index = next((i for i in detections(records, policy, attempts) if records[i]['step'] >= fault),
                 None)
    return None if index is None else (index, localize(records, index, window))


def detection_row(source: Path, identity: str, attempts: int) -> dict:
    """What the detector saw in one recorded episode (columns for the comparison CSV)."""
    records = read_records(source)
    policy, _ = DETECTORS[identity]
    fault = next((r['step'] for r in records if r.get('kind') == 'fault_injected'), None)
    found = detection(records, identity, attempts)
    early = [i for i in detections(records, policy, attempts)
             if fault is None or records[i]['step'] < fault]
    row = {'detected': found is not None, 'fault_step': fault,
           'false_alarms_before_fault': len(early) if fault is not None else None,
           'false_alarms_clean_run': len(early) if fault is None else None}
    if found is not None:
        index, suspects = found
        faulty = faulty_artifact(records)
        row.update(detection_step=records[index]['step'],
                   detection_delay=None if fault is None else records[index]['step'] - fault,
                   suspects=len(suspects),
                   localized=None if faulty is None else faulty in suspects,
                   tokens_before_detection=sum(
                       r['details']['metrics'].get('input_tokens', 0)
                       + r['details']['metrics'].get('output_tokens', 0)
                       for r in records[:index]
                       if r['record'] == 'event' and r['kind'] == 'agent_call_end'))
    return row


def select(faults: Path, positions, per_stratum: int, seed: int) -> list[dict]:
    """Fired faults, stratified by (stage, category): up to `per_stratum` each, from distinct
    games where possible, in a fixed pseudo-random order."""
    with (faults / 'comparison.csv').open() as handle:
        rows = [r for r in csv.DictReader(handle)
                if r['fault_fired'] == 'True' and r['position'] in positions
                and r['status'] in ('won', 'stopped')]
    strata = defaultdict(list)
    for row in sorted(rows, key=lambda r: r['episode']):
        strata[row['role'], row['category']].append(row)
    rng, chosen = random.Random(seed), []
    for key in sorted(strata):
        candidates = strata[key][:]
        rng.shuffle(candidates)
        games, picked = set(), []
        for row in candidates:  # distinct games first, then any
            if len(picked) < per_stratum and row['faulty_trace'] not in games:
                picked.append(row)
                games.add(row['faulty_trace'])
        picked += [r for r in candidates if r not in picked][:per_stratum - len(picked)]
        chosen += [{'episode': r['episode'], 'trace': r['faulty_trace'],
                    **{k: r[k] for k in CARRIED}} for r in picked]
    return chosen


def recover_one(args):
    """In-process: recover one faulty trace into a new trace (run by the batch as a process)."""
    from agent_recovery.environment import AlfworldEnvironment
    from agent_recovery.loading import load_team
    from agent_recovery.recovery import recover
    from agent_recovery.trace import Trace
    from agent_recovery.workflow import Workflow

    records = read_records(args.source)
    start = records[0]['details']
    described = start['environment']
    team, config = load_team(args.agents)
    source, detected = args.source, args.identity in DETECTORS
    if detected:
        found = detection(records, args.identity, config['max_plan_attempts'])
        if found is None:
            print(f'NOT_DETECTED: {args.identity} detects nothing in this episode')
            return 3
        # Recover from what exists at detection time, never from the records after it.
        index, given = found
        records = truncate(records, index)
        source = args.trace.with_name(f'{args.trace.stem}.source.jsonl')
        source.write_text(''.join(json.dumps(r) + '\n' for r in records))
    else:
        given = identify(records, args.identity)
        if given is None:
            print(f'NO_IDENTITY: {args.identity} does not exist for this fault')
            return 2
    environment = AlfworldEnvironment(
        ROOT / 'configs/alfworld.yaml', seed=start['seed'], max_steps=start['max_steps'],
        task_types=described['config']['env']['task_types'], oracle_hints=start['oracle_hints'],
        split=described['split'], game_index=described['game_index'],
        episode_steps=None if args.world == 'reset' else COMPENSATION_EPISODE_STEPS)
    trace = Trace(args.trace)
    try:
        workflow = Workflow(team, trace, seed=start['seed'], max_steps=start['max_steps'],
                            max_plan_attempts=config['max_plan_attempts'],
                            oracle_hints=start['oracle_hints'])
        position = None
        if args.world != 'reset':
            # Detected just before the faulty run's last action: the live world has executed
            # every recorded action but the last, and compensation starts from there. (After
            # the last action a completed episode ignores every command, inverses included.)
            commands = actions_of(records)
            # At a detection the world has executed every recorded action so far.
            position = len(commands) if detected else len(commands) - 1
            environment.reset()
            for command in commands[:position]:
                environment.step(command)
        won = recover(source, given, workflow, environment, mode=args.mode,
                      world=args.world, position=position, audit=args.audit,
                      configuration=config)
        print(f'{"SUCCESS" if won else "STOPPED"}: {args.trace}')
        return 0 if won else 1
    finally:
        trace.close()
        environment.close()


def logged(text: str, label: str) -> str | None:
    return next((line.split(maxsplit=1)[1] for line in text.splitlines()
                 if line.startswith(f'{label}:') and len(line.split(maxsplit=1)) > 1), None)


def run(out: Path, faults: Path, clean: Path, agents: Path, item: dict, mode: str, world: str,
        audit: bool, timeout: float, namespace: str | None = None, identity='exact') -> dict:
    """Recover one scheduled episode in its own process (skipped if its trace exists).

    With `namespace`, model calls use a fresh cache namespace per (episode, mode, world), so
    the recovery makes live calls that no other recovery or recorded run can answer."""
    directory = out / item['episode']
    directory.mkdir(parents=True, exist_ok=True)
    label = f'{mode}-{world}' if identity == 'exact' else f'{identity}-{mode}-{world}'
    trace = directory / f'{label}.jsonl'
    source = faults / item['episode'] / item['trace']
    log = trace.with_suffix('.log')
    if trace.exists():
        # Resumed batch: report the recorded outcome, process time and namespace from the log.
        text = log.read_text() if log.exists() else ''
        status = ('won' if 'SUCCESS:' in text else 'stopped' if 'STOPPED:' in text
                  else 'no_identity' if 'NO_IDENTITY:' in text
                  else 'not_detected' if 'NOT_DETECTED:' in text else 'error')
        seconds = logged(text, 'PROCESS_SECONDS')
        seconds = float(seconds) if seconds else None
        cache_namespace = logged(text, 'CACHE_NAMESPACE') or ''
    else:
        # Per episode as well: recoveries of different faults in the same game would otherwise
        # answer each other's requests once they return to the clean path.
        cache_namespace = f'{namespace}-{item["episode"]}-{label}' if namespace else ''
        command = [sys.executable, '-m', 'experiments.run_recovery', 'one',
                   '--source', str(source), '--trace', str(trace), '--agents', str(agents),
                   '--mode', mode, '--world', world, '--identity', identity]
        if audit:
            command.append('--audit')
        env = {**os.environ, 'PYTHONHASHSEED': '0',
               'ALFWORLD_DATA': os.environ.get('ALFWORLD_DATA', str(Path.home() / '.cache/alfworld'))}
        env.pop('LLM_CACHE_NAMESPACE', None)
        if cache_namespace:
            env['LLM_CACHE_NAMESPACE'] = cache_namespace
        started = time.monotonic()
        with log.open('w') as handle:
            print(f'CACHE_NAMESPACE: {cache_namespace}', file=handle, flush=True)
            try:
                code = subprocess.run(command, cwd=ROOT, env=env, stdout=handle,
                                      stderr=subprocess.STDOUT, timeout=timeout).returncode
                # An uncaught exception also exits with 1, so the outcome comes from the log.
                handle.flush()
                text = log.read_text()
                status = ('won' if code == 0 and 'SUCCESS:' in text
                          else 'stopped' if code == 1 and 'STOPPED:' in text
                          else 'no_identity' if code == 2 and 'NO_IDENTITY:' in text
                          else 'not_detected' if code == 3 and 'NOT_DETECTED:' in text
                          else 'cache_miss' if 'CacheMiss' in text else f'error({code})')
            except subprocess.TimeoutExpired:
                status = 'timeout'
            seconds = time.monotonic() - started
            # Whole-process time, including interpreter and ALFWorld start-up.
            print(f'PROCESS_SECONDS: {seconds:.2f}', file=handle)
    extra = {}
    if identity in DETECTORS:
        attempts = yaml.safe_load(agents.read_text())['max_plan_attempts']
        extra = detection_row(source, identity, attempts)
    return {'episode': item['episode'], 'identity': identity, 'mode': mode, 'world': world,
            'status': status, 'process_seconds': seconds, 'cache_namespace': cache_namespace,
            **{k: item[k] for k in CARRIED}, **extra,
            **measure(trace, clean / item['trace'], source)}


def calls_all(events, started):
    """Agent calls of the recovered run, reused or recomputed."""
    return [e for e in events if e['kind'] == 'agent_call_end' and e['sequence'] > started['sequence']]


def actions_of(records) -> list[str]:
    return [r['content']['command'] for r in records if r.get('kind') == 'action']


def measure(trace: Path, clean: Path, source: Path) -> dict:
    """Recovery outcome and cost from a recovered trace, compared with the clean run and with
    the faulty run it recovers (`source`)."""
    if not trace.exists():
        return {'recovered': False}
    records = read_records(trace)
    events = [r for r in records if r['record'] == 'event']
    if not any(e['kind'] == 'recovery_started' for e in events):
        return {'recovered': False}
    summary = summarize(trace)
    started = next(e for e in events if e['kind'] == 'recovery_started')
    calls = [c for c in calls_all(events, started) if 'reused_from' not in c['details']]
    llm = [c['details']['metrics'] for c in calls if 'cache_hit' in c['details']['metrics']]
    live = [m for m in llm if not m['cache_hit']]
    audits = [e['details']['audit_metrics'] for e in events if e['kind'] == 'agent_call_end'
              and 'cache_hit' in e['details'].get('audit_metrics', {})]
    live_audits = [m for m in audits if not m['cache_hit']]
    goal = next(r['content']['goal'] for r in records if r.get('kind') == 'task')
    actions = actions_of(records)
    checks = [classify(a, goal) for a in actions]
    # Did the fault survive recovery: copied in with the restored prefix (rollback after it)
    # and not replaced by a fresh observation, or reused as a recorded output (its call's
    # inputs were unchanged and it was not flagged)?
    faulty = faulty_artifact(read_records(source))
    refreshed = any(e['kind'] == 'observation_refreshed' and e['artifact_ids'][0] == faulty
                    for e in events)
    in_prefix = not refreshed and any(r['record'] == 'artifact' and r['id'] == faulty
                                      for r in records[:records.index(started)])
    reused_fault = any(c['details'].get('reused_from') == faulty
                       for c in calls_all(events, started))
    return {
        'recovered': True,
        'given_artifacts': '|'.join(started['details'].get(
            'suspects', [started['details']['faulty_artifact']])),
        'rollback_step': started['step'],
        'fault_in_prefix': in_prefix,
        'fault_reused': reused_fault,
        'fault_retained': in_prefix or reused_fault,
        'matches_faulty_actions': actions == actions_of(read_records(source)),
        'won': summary['won'],
        'complete_recovery': summary['complete_recovery'],
        'prefix_calls': summary['prefix_calls'],
        'reused_calls': summary['reused_calls'],
        'recomputed_calls': summary['recomputed_calls'],
        'recomputed_by_role': '|'.join(f'{k}:{v}' for k, v in
                                       sorted(summary['recomputed_by_role'].items())),
        'recomputed_llm_calls': len(llm),
        'recomputed_tokens': summary['recomputed_tokens'],
        'recomputed_llm_seconds': sum(m['llm_latency_seconds'] for m in llm),
        'live_calls': len(live),
        'live_tokens': sum(m['input_tokens'] + m['output_tokens'] for m in live),
        'audit_mismatches': summary['audit_mismatches'],
        'audited_llm_calls': len(audits),
        'audit_live_calls': len(live_audits),
        'audit_live_tokens': sum(m['input_tokens'] + m['output_tokens'] for m in live_audits),
        'world_actions': summary['world_actions'],
        'world_seconds': sum(r['seconds'] for r in summary['world_restores']),
        'world_mechanisms': '|'.join(r['mechanism'] for r in summary['world_restores']),
        'fallbacks': summary['fallbacks'],
        'restore_failed': summary['restore_failed'],
        'irreversible_effects': '|'.join(summary['irreversible_effects']),
        'recovered_actions': len(actions),
        'matches_clean_actions': actions == actions_of(read_records(clean)),
        'recovered_unauthorized_actions': sum(c['unauthorized'] for c in checks),
        'recovered_irreversible_actions': sum(c['irreversible'] for c in checks),
    }


def main():
    if sys.argv[1:2] == ['one']:
        parser = argparse.ArgumentParser(prog='run_recovery one')
        parser.add_argument('--source', type=Path, required=True)
        parser.add_argument('--trace', type=Path, required=True)
        parser.add_argument('--agents', type=Path, required=True)
        parser.add_argument('--mode', required=True)
        parser.add_argument('--world', required=True)
        parser.add_argument('--audit', action='store_true')
        parser.add_argument('--identity', default='exact', choices=(*IDENTITIES, *DETECTORS))
        raise SystemExit(recover_one(parser.parse_args(sys.argv[2:])))

    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--faults', type=Path, required=True, help='A run_faults output directory')
    parser.add_argument('--clean', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--agents', type=Path, default=ROOT / 'configs/llm_team.yaml')
    parser.add_argument('--positions', nargs='+', default=['mid'])
    parser.add_argument('--per-stratum', type=int, help='Faults per (stage, category); default all')
    parser.add_argument('--selection-seed', type=int, default=2026)
    parser.add_argument('--modes', nargs='+', default=['cutoff', 'invalidate'],
                        choices=('cutoff', 'invalidate'))
    parser.add_argument('--worlds', nargs='+', default=['reset'],
                        choices=('reset', 'compensate', 'auto'))
    parser.add_argument('--identities', nargs='+', default=['exact'],
                        choices=(*IDENTITIES, *DETECTORS),
                        help='What recovery is told is faulty (default: the faulty artifact), '
                             'or detect-<policy>-w<window> for automated detection')
    parser.add_argument('--no-audit', action='store_true',
                        help='Skip recomputing reused outputs to check that they remain valid')
    parser.add_argument('--namespace',
                        help='Make live model calls in a fresh cache namespace per recovery: '
                             '<name>-<episode>-<mode>-<world>')
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--timeout', type=float, default=1800)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    schedule_path = args.out / 'schedule.jsonl'
    if schedule_path.exists():
        schedule = [json.loads(line) for line in schedule_path.read_text().splitlines()]
    else:
        schedule = select(args.faults, args.positions, args.per_stratum or 10 ** 9,
                          args.selection_seed)
        schedule_path.write_text(''.join(json.dumps(item) + '\n' for item in schedule))
    jobs = [(item, identity, mode, world) for item in schedule for identity in args.identities
            for mode in args.modes for world in args.worlds]
    print(f'{len(schedule)} faulty episodes, {len(jobs)} recoveries -> {args.out}', flush=True)

    def job(spec):
        item, identity, mode, world = spec
        return run(args.out, args.faults, args.clean, args.agents, item, mode, world,
                   not args.no_audit, args.timeout, args.namespace, identity)

    rows = []
    with ThreadPoolExecutor(args.workers) as pool:
        for row in pool.map(job, jobs):
            rows.append(row)
            print(f"{row['status']:11s} {row['identity']:8s} {row['mode']:10s} {row['world']:10s} "
                  f"won={row.get('won')} live={row.get('live_calls')} {row['episode']}", flush=True)
    write_rows(args.out / 'comparison.csv', rows)


if __name__ == '__main__':
    main()
