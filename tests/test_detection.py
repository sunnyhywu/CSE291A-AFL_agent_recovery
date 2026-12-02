import unittest

from agent_recovery.detection import detections, localize, truncate


def artifact(id, kind, producer, step, *inputs):
    return {'record': 'artifact', 'id': id, 'kind': kind, 'producer': producer, 'step': step,
            'inputs': list(inputs), 'content': {}}


def rejected(step, attempt, plan):
    return {'record': 'event', 'kind': 'plan_rejected', 'step': step, 'artifact_ids': [plan],
            'details': {'attempt': attempt}}


# Two steps of the team: observation -> state -> memory (chained) -> plan, plus constraints.
RECORDS = [
    artifact('o0', 'observation', 'environment', 0),
    artifact('t0', 'task', 'task_extractor', 0, 'o0'),
    artifact('s0', 'state', 'observation', 0, 'o0'),
    artifact('m0', 'memory', 'memory', 0, 's0'),
    artifact('c0', 'constraints', 'constraints', 0, 't0'),
    artifact('p0', 'plan', 'planner', 0, 's0', 'm0', 'c0'),
    artifact('a0', 'action', 'deterministic_executor', 0, 'p0'),
    artifact('o1', 'observation', 'environment', 1, 'a0', 'o0'),
    artifact('s1', 'state', 'observation', 1, 'o1'),
    artifact('m1', 'memory', 'memory', 1, 's1', 'm0', 'a0'),
    artifact('c1', 'constraints', 'constraints', 1, 't0'),
    artifact('p1', 'plan', 'planner', 1, 's1', 'm1', 'c1'),
    rejected(1, 0, 'p1'),
    artifact('p1b', 'plan', 'planner', 1, 's1', 'm1', 'c1'),
    rejected(1, 1, 'p1b'),
    artifact('p1c', 'plan', 'planner', 1, 's1', 'm1', 'c1'),
    rejected(1, 2, 'p1c'),
]


class DetectionTests(unittest.TestCase):
    def test_first_and_persistent_policies(self):
        indices = [i for i, r in enumerate(RECORDS) if r.get('kind') == 'plan_rejected']
        self.assertEqual(detections(RECORDS, 'first', 3), indices)
        # Persistent: only when every attempt at the step was rejected.
        self.assertEqual(detections(RECORDS, 'persistent', 3), indices[-1:])
        self.assertEqual(detections(RECORDS, 'persistent', 4), [])
        with self.assertRaises(ValueError):
            detections(RECORDS, 'sometimes', 3)

    def test_localization_window_reaches_back_through_the_plan_ancestry(self):
        index = next(i for i, r in enumerate(RECORDS) if r.get('kind') == 'plan_rejected')
        # Window 0: the rejected plan and its same-step agent and observation ancestors.
        self.assertEqual(localize(RECORDS, index, 0), ['c1', 'm1', 'o1', 'p1', 's1'])
        # Window 1 also reaches step 0; the task and actions are never suspects.
        self.assertEqual(localize(RECORDS, index, 1),
                         ['c0', 'c1', 'm0', 'm1', 'o0', 'o1', 'p0', 'p1', 's0', 's1'])

    def test_truncate_keeps_only_what_exists_at_detection(self):
        index = detections(RECORDS, 'persistent', 3)[0]
        kept = truncate(RECORDS, index)
        self.assertEqual(kept[-1]['id'], 'p1c')
        self.assertNotIn(RECORDS[index], kept)


if __name__ == '__main__':
    unittest.main()
