"""Resume a recorded episode from the start of step k (state restore layers 1 and 2).

Layer 1, agent results and shared memory: artifacts are immutable, so the agent state before
step k is the trace prefix written before step k's first agent call. Rolling back means
pointing the workflow at those artifacts (`rebuild_state`).

Layer 2, a resettable deterministic environment: rolling the agents back does not roll the
world back. The environment is reset and the recorded actions 0..k-1 are re-executed without
querying any agent, and every replayed observation and command list is checked against the
recording (`replay`). A mismatch raises `ReplayMismatch` instead of resuming on a wrong world.

    workflow = Workflow(team, Trace(new_path), ...)
    state = restore(source_path, step, workflow, environment)
    workflow.resume(environment, state)

Selective recovery (`recover`) accepts one faulty artifact or a set of suspects. It rolls
back to the earliest suspect (adjusted by the margin), flags every suspect and reruns the
episode. It reuses a recorded agent output whenever the same call (role, step, attempt) receives inputs
with identical content and the recorded output is still valid:

* `cutoff` (influence-aware): only the faulty artifact is invalid. A recomputed output equal
  to the recorded one makes its consumers' inputs identical again, so they are reused and
  recomputation stops along that branch.
* `invalidate` (dependency-based): the faulty artifact and all of its recorded descendants
  are invalid and always recomputed.

Both trust the given identity: a fault named one step early is reused by cutoff (its recorded
inputs are unchanged), and one named a step late stays in the restored state. A `margin` m
rolls back m steps further and also recomputes every agent output within m steps of the given
artifact, so a fault misidentified by up to m steps is recomputed in either mode.

Agents are stateless: an output depends only on the role, the call seed (derived from the
workflow seed, role, step and attempt) and the input contents, never on artifact IDs. With
`audit=True` every reused output is also recomputed and compared, at no counted cost.

The recovered run acts on the world through `world.RecordedWorld`, which restores the real
world (reset and replay, or compensation with inverse actions) only when a recovered action
first differs from the recorded one, and reports irreversible effects.
"""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import time
from typing import Iterable

from .contracts import ROLES
from .environment import Environment, Frame
from .trace import Artifact
from .workflow import StepState, Workflow, extract_task
from .world import (MECHANISMS, RecordedWorld, ReplayMismatch, RestoreFailed,  # noqa: F401
                    artifacts as _artifacts, check, recording)

MODES = ('cutoff', 'invalidate')


def read_records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def prefix(records: list[dict], step: int) -> list[dict]:
    """The records written before the first agent call of `step`."""
    if not records or records[0].get('kind') != 'run_start':
        raise ValueError('Trace does not start with run_start')
    for index, record in enumerate(records):
        if record['record'] == 'event' and record['kind'] in ('run_resumed', 'state_restored'):
            raise ValueError('Resuming from an already resumed trace is not supported')
        if (record['record'] == 'event' and record['kind'] == 'agent_call_start'
                and record['step'] == step):
            return records[:index]
    raise ValueError(f'Trace has no agent call at step {step}')


def rebuild_state(records: list[dict], step: int) -> StepState:
    """Agent state at the start of `step`, from that step's trace prefix."""
    latest: dict[str, Artifact] = {}
    last_output: dict[str, Artifact] = {}
    for artifact in _artifacts(records):
        latest[artifact.kind] = artifact
        if artifact.producer in ROLES:
            last_output[artifact.producer] = artifact
    observation, action_space = latest.get('observation'), latest.get('action_space')
    task, oracle = latest.get('task'), latest.get('oracle_hint')
    memory, previous_action = latest.get('memory'), latest.get('action')
    if observation is None or action_space is None or task is None:
        raise ValueError('Prefix lacks an observation, action space, or task')
    if observation.step != step or action_space.step != step:
        raise ValueError(f'Latest observation is not from step {step}')
    if oracle is not None and oracle.step != step:
        raise ValueError(f'Latest oracle hint is not from step {step}')
    if step == 0:
        if memory is not None or previous_action is not None:
            raise ValueError('Step 0 prefix contains memory or actions')
    elif (memory is None or previous_action is None
          or memory.step != step - 1 or previous_action.step != step - 1):
        raise ValueError(f'Prefix lacks the memory and action of step {step - 1}')
    calls = sum(r['record'] == 'event' and r['kind'] == 'agent_call_end' for r in records)
    return StepState(step, observation, action_space, oracle, task, memory, previous_action,
                     last_output, calls)


def replay(environment: Environment, records: list[dict]) -> Frame:
    """Reset, then re-execute the prefix's recorded actions, checking every observation."""
    record = recording(records)
    frame = environment.reset()
    check(frame, record.frames[0], 0)
    for index, command in enumerate(record.actions):
        frame = environment.step(command)
        check(frame, record.frames[index + 1], index + 1)
    return frame


def restore_agents(records: list[dict], step: int, workflow: Workflow) -> StepState:
    """Layer 1: copy the prefix before `step` into the workflow's fresh trace and rebuild the
    agent state from it."""
    if workflow.injector is not None:
        raise ValueError('Fault injection is not supported on a resumed run')
    records = prefix(records, step)
    workflow.trace.extend(records)
    return rebuild_state(records, step)


def restore(source: Path, step: int, workflow: Workflow, environment: Environment) -> StepState:
    """Restore the agent state before `step` and eagerly reset and replay the environment to the
    same world state; returns the state to resume from."""
    records = read_records(source)
    state = restore_agents(records, step, workflow)
    started = time.monotonic()
    replay(environment, prefix(records, step))
    workflow.trace.event('state_restored', step, (state.observation.id,), source=str(source),
                         mechanism='reset_replay', replayed_actions=step,
                         replay_seconds=time.monotonic() - started,
                         prefix_agent_calls=state.agent_calls)
    return state


def refresh(workflow: Workflow, state: StepState, frame: Frame) -> StepState:
    """Replace a corrupted observation (and what derives from it) with a fresh observation."""
    trace, step = workflow.trace, state.step
    observation, action_space, oracle = workflow.snapshot(frame, step, state.observation.inputs)
    task = state.task
    if step == 0:
        task = trace.add('task', 'task_extractor', (observation.id,), 0,
                         {'goal': extract_task(frame.text)})
    trace.event('observation_refreshed', step, (state.observation.id, observation.id))
    return replace(state, observation=observation, action_space=action_space, oracle=oracle,
                   task=task)


def _portable(artifact: Artifact) -> dict:
    """Artifact content as a reuse key, independent of the machine that recorded it.

    An observation's gamefile is an absolute path under the local ALFWorld data directory,
    which differs between machines (Phase 1 ran elsewhere). Agents never read it; the game's
    identity is kept by its last four path components (split/task/trial/file).
    """
    content = artifact.content
    if artifact.kind == 'observation' and isinstance(content.get('gamefile'), str):
        content = {**content, 'gamefile': '/'.join(Path(content['gamefile']).parts[-4:])}
    return content


def _signature(inputs: dict) -> dict:
    return {name: (artifact.kind, json.dumps(_portable(artifact), sort_keys=True))
            for name, artifact in inputs.items()}


def descendants(records: list[dict], artifact_id: str) -> set[str]:
    children: dict[str, list[str]] = {}
    for artifact in _artifacts(records):
        for parent in artifact.inputs:
            children.setdefault(parent, []).append(artifact.id)
    found, pending = set(), list(children.get(artifact_id, ()))
    while pending:
        node = pending.pop()
        if node not in found:
            found.add(node)
            pending.extend(children.get(node, ()))
    return found


class SelectiveReuse:
    """Answers the workflow's reuse lookups from a recorded episode."""

    def __init__(self, records: list[dict], invalid: set[str], audit=False):
        artifacts = {a.id: a for a in _artifacts(records)}
        self.calls = {}
        for record in records:
            if record['record'] == 'event' and record['kind'] == 'agent_call_end':
                details = record['details']
                inputs = {name: artifacts[i] for name, i in details['inputs'].items()}
                self.calls[details['role'], record['step'], details['attempt']] = (
                    _signature(inputs), artifacts[record['artifact_ids'][0]])
        self.invalid, self.audit = set(invalid), audit

    def lookup(self, role, step, attempt, inputs) -> Artifact | None:
        recorded = self.calls.get((role, step, attempt))
        if recorded is None:
            return None
        signature, output = recorded
        if output.id in self.invalid or signature != _signature(inputs):
            return None
        return output


def faulty_artifact(records: list[dict]) -> str | None:
    """ID of the artifact a recorded injected fault produced (the identity given to recovery)."""
    for index, record in enumerate(records):
        if record['record'] == 'event' and record['kind'] == 'fault_injected':
            if record['details']['role'] == 'environment':
                return record['artifact_ids'][0]
            return next(r['artifact_ids'][0] for r in records[index:]
                        if r['record'] == 'event' and r['kind'] == 'agent_call_end')
    return None


def shifted(records: list[dict], artifact_id: str, offset: int) -> str | None:
    """The identity a detector `offset` steps off would give instead of `artifact_id`: the
    first artifact of the same kind from the same producer at its step + `offset` (None if
    that step has none).

    Every step reads the previous step's results through its action, so one step early names
    an ancestor of the faulty artifact, and one step late a result the fault already reached.
    """
    items = _artifacts(records)
    target = next((a for a in items if a.id == artifact_id), None)
    if target is None:
        raise ValueError(f'Unknown faulty artifact: {artifact_id}')
    return next((a.id for a in items if (a.producer, a.kind, a.step)
                 == (target.producer, target.kind, target.step + offset)), None)


def verifier_alarm(verified: list[dict]) -> int | None:
    """The first step at which a verifier rejected a plan in a verified run, or None."""
    return min((r['step'] for r in verified if r['record'] == 'artifact'
                and r['kind'] == 'verification' and not r['content'].get('approved', True)),
               default=None)


def until_detection(records: list[dict], faulty_id: str) -> list[dict]:
    """The faulty run as it stood when its faulty artifact was detected at once: right after
    the artifact was produced, before anything consumed it.

    An agent output is detected when its call ends. A corrupted observation is detected when it
    arrives, before the step's first agent reads it; that call's start event is kept because
    rolling back to the step begins there. Either way the world has executed only the actions
    before the faulty artifact's step, so nothing derived from the fault reached it.
    """
    index = next((i for i, r in enumerate(records)
                  if r['record'] == 'artifact' and r['id'] == faulty_id), None)
    if index is None:
        raise ValueError(f'Unknown faulty artifact: {faulty_id}')
    artifact = records[index]
    for end in range(index + 1, len(records)):
        record = records[end]
        if record['record'] != 'event':
            continue
        if artifact['producer'] in ROLES:
            if record['kind'] == 'agent_call_end' and record['artifact_ids'][:1] == [faulty_id]:
                return records[:end + 1]
        elif record['kind'] == 'agent_call_start' and record['step'] == artifact['step']:
            return records[:end + 1]
    raise ValueError(f'The trace ends before the faulty artifact {faulty_id} could be detected')


def recover(source: Path, faulty_id: str | Iterable[str] | None = None,
            workflow: Workflow | None = None, environment: Environment | None = None,
            mode='cutoff', world='reset', position: int | None = None, audit=False,
            configuration=None, margin=0, *, faulty: str | Iterable[str] | None = None) -> bool:
    """Selectively recover `source` given its faulty artifact; returns the recovered success.

    `faulty_id` (also accepted as `faulty`) is one artifact ID (the identity given by the fault record) or a set of suspect
    IDs (from automatic localization, which may also flag artifacts that are not faulty).
    Recovery rolls back to the earliest suspect's step and treats every suspect as invalid.
    Passing only the earliest suspect is not enough under cutoff: if it is a false alarm before
    the real fault, its recomputed output equals the recorded one, the real fault's inputs are
    unchanged, and the faulty output would be reused.

    `world` picks how the real world is restored at the first divergent action ('reset',
    'compensate' or 'auto', see `agent_recovery.world`). For compensation, `position` is how
    many recorded actions `environment` has executed (default: all, i.e. recovery starts after
    the faulty episode ended).

    `margin` guards against a misidentified fault: recovery rolls back `margin` steps before the
    earliest suspect. Every agent output within `margin` steps of any suspect is
    recomputed rather than reused, and every observation in that window, including the one the
    restored state carries, is replaced by what the world showed (the recording stands in for
    it). Outside those windows the selected reuse mode applies.
    """
    if faulty is not None and faulty_id is not None:
        raise TypeError('Pass the fault identity only once')
    given = faulty if faulty is not None else faulty_id
    if given is None or workflow is None or environment is None:
        raise TypeError('Recovery requires a fault identity, workflow and environment')
    if mode not in MODES:
        raise ValueError(f'mode must be one of {", ".join(MODES)}')
    if world not in MECHANISMS:
        raise ValueError(f'world must be one of {", ".join(MECHANISMS)}')
    records = read_records(source)
    artifacts = {a.id: a for a in _artifacts(records)}
    suspects = {given} if isinstance(given, str) else set(given)
    if not suspects:
        raise ValueError('At least one faulty artifact is required')
    for suspect in sorted(suspects):
        if suspect not in artifacts:
            raise ValueError(f'Unknown faulty artifact: {suspect}')
        if artifacts[suspect].producer not in ROLES and artifacts[suspect].kind != 'observation':
            raise ValueError('The faulty artifact must be an agent output or an observation')
    earliest = min(suspects, key=lambda i: (artifacts[i].step, i))
    suspect_steps = {artifacts[i].step for i in suspects}
    recorded = records[0]['details']
    expected = {'seed': workflow.seed, 'agents': workflow.team.describe(),
                'oracle_hints': workflow.oracle_hints,
                'max_plan_attempts': workflow.max_plan_attempts}
    mismatched = [key for key, value in expected.items() if recorded.get(key) != value]
    if mismatched:
        # Reused outputs are only valid for the same agents, seeds and attempt structure.
        raise ValueError(f'Recovery workflow differs from the recorded run: {", ".join(mismatched)}')
    if margin < 0:
        raise ValueError('margin must be nonnegative')
    start = max(0, artifacts[earliest].step - margin)
    invalid = set(suspects)
    if margin:
        invalid |= {a.id for a in artifacts.values()
                    if (a.producer in ROLES or a.kind == 'observation')
                    and any(abs(a.step - step) <= margin for step in suspect_steps)}
    if mode == 'invalidate':
        invalid |= {d for i in set(invalid) for d in descendants(records, i)}
    world_view = RecordedWorld(environment, recording(records), workflow.trace, world, position)
    state = restore_agents(records, start, workflow)
    world_view.start(start)
    workflow.trace.event('recovery_started', start, mode=mode, world=world,
                         source=str(source), faulty_artifact=earliest, suspects=sorted(suspects),
                         invalidated=len(invalid), audit=audit, margin=margin,
                         prefix_agent_calls=state.agent_calls)
    # `validate` trusts no recorded view of the world, so the observation the recovered run
    # starts from is observed again too; otherwise it is the recording's, logged as served.
    if state.observation.id in invalid or world == 'validate':
        # The given observation is observed again; one that is only inside the margin's window
        # is replaced by the recorded original, which the world showed before any corruption.
        observe = (world_view.observe if state.observation.id in suspects or world == 'validate'
                   else world_view.recorded)
        try:
            state = refresh(workflow, state, observe(start))
        except Exception as exc:
            workflow.trace.event('run_error', start, error_type=type(exc).__name__,
                                 message=str(exc))
            raise
    else:
        workflow.trace.event('recorded_frame_served', start, initial=True)
    workflow.reuse = SelectiveReuse(records, invalid, audit)
    return workflow.resume(world_view, state, configuration)


def summarize(path: Path) -> dict:
    """Work retained and recomputed, and world restoration, of one recovered episode.

    `complete_recovery` is conservative: the task succeeded and no irreversible effect was
    left behind. Whether a reported irreversible effect was harmless (e.g. the task needed it
    anyway) is for the analysis to decide, not for recovery to assume.
    """
    records = read_records(path)
    events = [r for r in records if r['record'] == 'event']
    start = next(e for e in events if e['kind'] in ('recovery_started', 'run_resumed'))
    calls = [e for e in events if e['kind'] == 'agent_call_end' and e['sequence'] > start['sequence']]
    reused = [c for c in calls if 'reused_from' in c['details']]
    recomputed = [c for c in calls if 'reused_from' not in c['details']]
    restores = [e['details'] for e in events if e['kind'] == 'world_restored']
    # Only the restoration that took effect counts: when a compensation attempt fails its
    # fingerprint check and falls back to reset, the reset also undoes what it skipped.
    # A validated restore takes effect even when others changed the world's fingerprint.
    effective = [r for r in restores if r['fingerprint_match'] or r.get('validated')][-1:]
    irreversible = [command for r in effective for command in r['irreversible']]
    end = events[-1]['details'] if events[-1]['kind'] == 'run_end' else {}
    won = end.get('won')
    return {
        'won': won,
        'complete_recovery': bool(won) and not irreversible,
        'prefix_calls': start['details']['prefix_agent_calls'],
        'reused_calls': len(reused),
        'recomputed_calls': len(recomputed),
        'recomputed_by_role': dict(Counter(c['details']['role'] for c in recomputed)),
        'recomputed_tokens': sum(c['details']['metrics'].get('input_tokens', 0)
                                 + c['details']['metrics'].get('output_tokens', 0)
                                 for c in recomputed),
        'audit_mismatches': sum(c['details'].get('audit_match') is False for c in reused),
        'world_restores': restores,
        # Includes the actions of failed compensation attempts, which are real cost too.
        'world_actions': sum(r['environment_actions'] for r in restores)
        + sum(e['details'].get('environment_actions', 0) for e in events
              if e['kind'] in ('world_restore_failed', 'world_restore_fallback')),
        'irreversible_effects': irreversible,
        'fallbacks': sum(e['kind'] == 'world_restore_fallback' for e in events),
        'restore_failed': any(e['kind'] == 'world_restore_failed' for e in events),
    }
