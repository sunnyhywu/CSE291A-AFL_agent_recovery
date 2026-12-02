"""Recover faulty episodes after another actor changed the world (agent_recovery.drift).

The fault is detected just before the faulty run's last action, as for compensation. The live
world executes the faulty run's actions up to that point; then the other actor makes one change
the agents do not see; then recovery runs with the exact faulty artifact and one world mode:

* `reset`: reset and replay (a snapshot), which also undoes the other actor's change;
* `auto`: serve the recording, compensate at the first divergence, reset if that fails;
* `validate`: undo the agent's own actions as far as possible, then act only in the real world.

    python -m experiments.run_drift --faults results/team-faults --clean results/team-clean \
        --out results/drift-pilot --per-stratum 2 --drifts none relevant container irrelevant \
        --worlds reset auto validate

Model calls go through the shared response cache: a recovery whose inputs did not change
reuses recorded responses, and only the calls the changed world makes new are live.
Traces: <out>/<episode>/<drift>-<mode>-<world>.jsonl, with <name>.drift.json beside each
(what the actor changed, whether the change survived). Rows: <out>/comparison.csv.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
import zlib

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent_recovery.drift import KINDS, Drift, acceptable, candidates, net_change, persists  # noqa: E402
from agent_recovery.recovery import faulty_artifact, read_records  # noqa: E402
from agent_recovery.world import location_before, recording  # noqa: E402
from experiments.run_faults import write_rows  # noqa: E402
from experiments.run_recovery import CARRIED, actions_of, measure, select  # noqa: E402

WORLDS = ('reset', 'auto', 'compensate', 'validate')
DRIFTS = ('none', *KINDS)


def environment_for(start: dict, facts=True):
    from agent_recovery.environment import AlfworldEnvironment
    described = start['environment']
    return AlfworldEnvironment(
        ROOT / 'configs/alfworld.yaml', seed=start['seed'], max_steps=start['max_steps'],
        episode_steps=3 * start['max_steps'], task_types=described['config']['env']['task_types'],
        oracle_hints=start['oracle_hints'], split=described['split'],
        game_index=described['game_index'], facts=facts)


def execute(environment, commands) -> bool:
    """Run commands, each of which must be admissible; False at the first that is not."""
    frame = environment.step('look')
    for command in commands:
        if command not in frame.commands:
            return False
        frame = environment.step(command)
    return True


def choose(records: list[dict], executed: list[str], kind: str, episode: str, scratch) -> Drift | None:
    """The first planned drift whose net effect, tried on a replica of the world, is exactly
    the intended change."""
    goal = next(r['content']['goal'] for r in records if r.get('kind') == 'task')
    used = set(re.findall(r'[a-z]+ \d+', ' '.join(actions_of(records))))
    rng = random.Random(zlib.crc32(f'{episode}-{kind}'.encode()))

    def replica():
        scratch.reset()
        for command in executed:
            scratch.step(command)
        return scratch.facts()
    facts = replica()
    for drift in candidates(facts, kind, goal, location_before(executed, len(executed)), used,
                            rng)[:8]:
        before = replica()
        if not execute(scratch, drift.commands):
            continue
        added, removed = net_change(before, scratch.facts())
        if acceptable(drift, added, removed):
            drift.added, drift.removed = added, removed
            return drift
    return None


class Watched:
    """The environment, reporting after each world restoration whether the other actor's
    change survived it (a restoration that undid it is a lost update)."""

    def __init__(self, environment, drift: Drift | None):
        self.environment, self.drift = environment, drift

    def describe(self):
        return self.environment.describe()

    def reset(self):
        return self.environment.reset()

    def step(self, command):
        return self.environment.step(command)

    def close(self):
        self.environment.close()

    def after_restore(self) -> dict:
        if self.drift is None:
            return {}
        return {'drift_persists': persists(self.drift, self.environment.facts())}


def recover_one(args) -> int:
    """In-process: apply one drift, then recover (run by the batch as a process)."""
    from agent_recovery.loading import load_team
    from agent_recovery.recovery import recover
    from agent_recovery.trace import Trace
    from agent_recovery.workflow import Workflow

    records = read_records(args.source)
    start = records[0]['details']
    team, config = load_team(args.agents)
    executed = actions_of(records)[:-1]
    sidecar = {'drift': args.drift, 'world': args.world, 'mode': args.mode}
    environment = environment_for(start)
    drift = None
    try:
        if args.drift != 'none':
            # One plan per episode and drift, shared by every world mode (planning replays the
            # world for each candidate, which costs more than most recoveries).
            if args.plan and args.plan.exists():
                plan = json.loads(args.plan.read_text())
                drift = plan and Drift(**{**plan, 'added': set(plan['added']),
                                          'removed': set(plan['removed'])})
            else:
                scratch = environment_for(start)
                try:
                    drift = choose(records, executed, args.drift, args.source.parent.name, scratch)
                finally:
                    scratch.close()
                if args.plan:
                    args.plan.write_text(json.dumps(drift and {
                        **vars(drift), 'added': sorted(drift.added),
                        'removed': sorted(drift.removed)}, indent=1))
            if drift is None:
                print(f'NO_DRIFT: no {args.drift} drift can be made in this world')
                return 2
        environment.reset()
        for command in executed:
            environment.step(command)
        if args.drift != 'none':
            before = environment.facts()
            if not execute(environment, drift.commands):
                raise RuntimeError('A drift tried on the replica failed in the world')
            added, removed = net_change(before, environment.facts())
            if (added, removed) != (drift.added, drift.removed):
                raise RuntimeError('The drift changed the world differently from the replica')
            sidecar.update(entity=drift.entity, change=drift.change, commands=drift.commands,
                           added=sorted(added), removed=sorted(removed))
        trace = Trace(args.trace)
        try:
            workflow = Workflow(team, trace, seed=start['seed'], max_steps=start['max_steps'],
                                max_plan_attempts=config['max_plan_attempts'],
                                oracle_hints=start['oracle_hints'])
            won = recover(args.source, faulty_artifact(records), workflow, Watched(environment, drift),
                          mode=args.mode, world=args.world, position=len(executed),
                          configuration=config)
        finally:
            trace.close()
        if args.drift != 'none':
            sidecar['persists_at_end'] = persists(drift, environment.facts())
        args.trace.with_suffix('.drift.json').write_text(json.dumps(sidecar, indent=1))
        print(f'{"SUCCESS" if won else "STOPPED"}: {args.trace}')
        return 0 if won else 1
    finally:
        environment.close()


def drift_measures(trace: Path, source: Path) -> dict:
    """What the drift did to the recovery: was the other actor's change undone by the world
    restoration (a lost update), and how often were the agents shown the recording's view of
    the drifted object or receptacle (stale if the drift changed what they would have seen)."""
    side = trace.with_suffix('.drift.json')
    if not side.exists() or not trace.exists():
        return {}
    info = json.loads(side.read_text())
    if info['drift'] == 'none':
        return {}
    entity = info['entity']
    events = [r for r in read_records(trace) if r['record'] == 'event']
    restores = [e['details'] for e in events if e['kind'] == 'world_restored']
    reset = any(r['mechanism'] == 'reset' for r in restores)
    # Checked on the world facts right after each restoration.
    undone = any(r.get('drift_persists') is False for r in restores)
    frames = recording(read_records(source)).frames
    served = [e['step'] for e in events if e['kind'] == 'recorded_frame_served']
    return {'drift_entity': entity, 'drift_change': info['change'],
            'lost_update': reset or undone, 'lost_by_reset': reset,
            'persists_at_end': info.get('persists_at_end'),
            'frames_served': len(served),
            'stale_frames_served': sum(entity in frames[s].text for s in served),
            'restore_conflicts': sum(len(r.get('conflicts', [])) for r in restores)}


def run(out: Path, faults: Path, clean: Path, agents: Path, item: dict, drift: str, mode: str,
        world: str, timeout: float) -> dict:
    directory = out / item['episode']
    directory.mkdir(parents=True, exist_ok=True)
    trace = directory / f'{drift}-{mode}-{world}.jsonl'
    log, source = trace.with_suffix('.log'), faults / item['episode'] / item['trace']

    def status_of(text, code=None):
        return ('won' if 'SUCCESS:' in text else 'stopped' if 'STOPPED:' in text
                else 'no_drift' if 'NO_DRIFT:' in text else 'cache_miss' if 'CacheMiss' in text
                else 'error' if code is None else f'error({code})')
    if (trace.exists() or (log.exists() and 'NO_DRIFT:' in log.read_text())) \
            and log.exists() and 'PROCESS_SECONDS' in log.read_text():
        status = status_of(log.read_text())
    else:
        command = [sys.executable, '-m', 'experiments.run_drift', 'one', '--source', str(source),
                   '--trace', str(trace), '--agents', str(agents), '--drift', drift,
                   '--mode', mode, '--world', world, '--plan', str(directory / f'{drift}.plan.json')]
        env = {**os.environ, 'PYTHONHASHSEED': '0',
               'ALFWORLD_DATA': os.environ.get('ALFWORLD_DATA', str(Path.home() / '.cache/alfworld'))}
        started = time.monotonic()
        with log.open('w') as handle:
            try:
                code = subprocess.run(command, cwd=ROOT, env=env, stdout=handle,
                                      stderr=subprocess.STDOUT, timeout=timeout).returncode
                handle.flush()
                status = status_of(log.read_text(), code)
            except subprocess.TimeoutExpired:
                status = 'timeout'
            print(f'PROCESS_SECONDS: {time.monotonic() - started:.2f}', file=handle)
    return {'episode': item['episode'], 'drift': drift, 'mode': mode, 'world': world,
            'status': status, **{k: item[k] for k in CARRIED},
            **measure(trace, clean / item['trace'], source), **drift_measures(trace, source)}


def main():
    if sys.argv[1:2] == ['one']:
        parser = argparse.ArgumentParser(prog='run_drift one')
        parser.add_argument('--source', type=Path, required=True)
        parser.add_argument('--trace', type=Path, required=True)
        parser.add_argument('--agents', type=Path, required=True)
        parser.add_argument('--drift', choices=DRIFTS, required=True)
        parser.add_argument('--mode', default='cutoff')
        parser.add_argument('--world', choices=WORLDS, required=True)
        parser.add_argument('--plan', type=Path, help='Where the drift plan is kept (shared by '
                            'the world modes of one episode)')
        raise SystemExit(recover_one(parser.parse_args(sys.argv[2:])))
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--faults', type=Path, required=True)
    parser.add_argument('--clean', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--agents', type=Path, default=ROOT / 'configs/llm_team.yaml')
    parser.add_argument('--per-stratum', type=int, help='Faults per (stage, category); default all')
    parser.add_argument('--selection-seed', type=int, default=2026)
    parser.add_argument('--drifts', nargs='+', choices=DRIFTS, default=list(DRIFTS))
    parser.add_argument('--worlds', nargs='+', choices=WORLDS, default=['reset', 'auto', 'validate'])
    parser.add_argument('--modes', nargs='+', default=['cutoff'], choices=('cutoff', 'invalidate'))
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--timeout', type=float, default=1800)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    schedule_path = args.out / 'schedule.jsonl'
    if schedule_path.exists():
        schedule = [json.loads(line) for line in schedule_path.read_text().splitlines()]
    else:
        schedule = select(args.faults, ['mid'], args.per_stratum or 10 ** 9, args.selection_seed)
        schedule_path.write_text(''.join(json.dumps(item) + '\n' for item in schedule))
    # The world modes of one episode and drift run one after another: the first plans the
    # drift, the others reuse the plan.
    jobs = [(item, drift, mode) for item in schedule for drift in args.drifts
            for mode in args.modes]
    print(f'{len(schedule)} faults, {len(jobs) * len(args.worlds)} recoveries -> {args.out}',
          flush=True)

    def job(spec):
        item, drift, mode = spec
        return [run(args.out, args.faults, args.clean, args.agents, item, drift, mode, world,
                    args.timeout) for world in args.worlds]
    rows = []
    with ThreadPoolExecutor(args.workers) as pool:
        for group in pool.map(job, jobs):
            for row in group:
                rows.append(row)
                print(f"{row['status']:10s} {row['drift']:10s} {row['world']:9s} "
                      f"won={row.get('won')} live={row.get('live_calls')} "
                      f"lost={row.get('lost_update')} {row['episode']}", flush=True)
    write_rows(args.out / 'comparison.csv', rows)


if __name__ == '__main__':
    main()
