"""Automated detection and localization from a recorded episode (Phase 2 extension).

The detector is the always-verify workflow's LLM verifier (configs/llm_team_verify.yaml): a
rejected plan is a detection. Two trigger policies:

* `first`: recover at the first rejection;
* `persistent`: recover when every plan attempt at one step was rejected, the point at which
  the workflow would otherwise stop the episode.

Localization turns a detection into a suspect set for `recovery.recover`: the rejected plan
and its ancestors (agent outputs and observations) from the last `window` steps. Recovery
rolls back to the earliest suspect and treats all of them as faulty, so the suspect set must
reach back to the real fault (see results/recovery-identity.md).

At detection time only the records written so far exist; `truncate` cuts a recorded episode
there, so recovery cannot reuse outputs from after the detection.
"""
from collections import Counter

from .contracts import ROLES


def detections(records: list[dict], policy: str, attempts: int) -> list[int]:
    """Indices of the records at which `policy` detects a fault, in trace order."""
    if policy not in ('first', 'persistent'):
        raise ValueError('policy must be first or persistent')
    found, rejected = [], Counter()
    for index, record in enumerate(records):
        if record['record'] != 'event' or record['kind'] != 'plan_rejected':
            continue
        rejected[record['step']] += 1
        if policy == 'first' or rejected[record['step']] == attempts:
            found.append(index)
    return found


def localize(records: list[dict], index: int, window: int) -> list[str]:
    """Suspects for the rejection at records[index]: the rejected plan and its ancestors that
    are agent outputs or observations from steps >= the rejection's step - `window`."""
    event = records[index]
    artifacts = {r['id']: r for r in records[:index] if r['record'] == 'artifact'}
    plan = next(i for i in event['artifact_ids'] if artifacts[i]['kind'] == 'plan')
    earliest = event['step'] - window
    suspects, seen, pending = set(), set(), [plan]
    while pending:
        node = artifacts[pending.pop()]
        if node['id'] in seen or node['step'] < earliest:
            continue
        seen.add(node['id'])
        if node['producer'] in ROLES or node['kind'] == 'observation':
            suspects.add(node['id'])
        pending.extend(node['inputs'])
    return sorted(suspects)


def truncate(records: list[dict], index: int) -> list[dict]:
    """The records that exist when the detection at records[index] happens."""
    return records[:index]
