from pathlib import Path
import random
import tempfile
import unittest

from agent_recovery import Workflow
from agent_recovery.drift import (World, acceptable, candidates, net_change, parse, persists,
                                  state)
from agent_recovery.environment import Frame
from agent_recovery.injection import FaultSpec, Injector
from agent_recovery.recovery import faulty_artifact, read_records, recover, summarize
from agent_recovery.trace import Trace
from agent_recovery.world import RecordedWorld, recording
from test_world import CLEAN, House, actions, team

FACTS = [
    'inreceptacle(apple 1: object, countertop 1: receptacle)',
    'inreceptacle(mug 1: object, cabinet 1: receptacle)',
    'objecttype(apple 1: object, appletype : otype)',
    'objecttype(mug 1: object, mugtype : otype)',
    'receptacletype(countertop 1: receptacle, countertoptype : rtype)',
    'receptacletype(countertop 2: receptacle, countertoptype : rtype)',
    'receptacletype(cabinet 1: receptacle, cabinettype : rtype)',
    'receptacletype(fridge 1: receptacle, fridgetype : rtype)',
    'cancontain(countertoptype : rtype, appletype : otype)',
    'cancontain(countertoptype : rtype, mugtype : otype)',
    'cancontain(fridgetype : rtype, appletype : otype)',
    'openable(cabinet 1: receptacle)', 'openable(fridge 1: receptacle)',
    'pickupable(apple 1: object)', 'pickupable(mug 1: object)',
    'not_inreceptacle(apple 1: object, fridge 1: receptacle)',
]


class DriftPlanningTests(unittest.TestCase):
    def test_parse_and_world(self):
        self.assertEqual(parse(FACTS[0]), ('inreceptacle', ['apple 1', 'countertop 1']))
        self.assertNotIn(FACTS[-1], state(FACTS))  # negated facts do not hold
        world = World.of(FACTS)
        self.assertEqual(world.location, {'apple 1': 'countertop 1', 'mug 1': 'cabinet 1'})
        self.assertEqual(world.otype['apple 1'], 'apple')
        self.assertFalse(world.accessible('fridge 1'))
        self.assertTrue(world.accessible('countertop 2'))

    def test_relevant_drift_never_completes_the_task_and_returns_the_body(self):
        (drift, *_) = candidates(FACTS, 'relevant', 'put a apple in fridge.', 'countertop 2',
                                 {'apple 1'}, random.Random(0))
        self.assertEqual(drift.entity, 'apple 1')
        # The only accessible target that can hold an apple, other than where it is: the fridge
        # is closed and is also the goal's target, so it is never used.
        self.assertEqual(drift.commands, ['go to countertop 1', 'take apple 1 from countertop 1',
                                          'go to countertop 2', 'move apple 1 to countertop 2'])

    def test_drift_puts_down_and_picks_up_what_the_agent_holds(self):
        held = FACTS + ['holds(agent1 : agent, mug 1: object)']
        held.remove('inreceptacle(mug 1: object, cabinet 1: receptacle)')
        (drift, *_) = candidates(held, 'relevant', 'put a apple in fridge.', 'countertop 2',
                                 set(), random.Random(0))
        self.assertEqual(drift.commands[0], 'move mug 1 to countertop 2')
        self.assertEqual(drift.commands[-1], 'take mug 1 from countertop 2')
        # Standing at the receptacle the task names, the body puts it down elsewhere: putting
        # an object there could complete the task for the agents.
        apple_held = [f for f in FACTS if 'apple 1: object, countertop 1' not in f]
        apple_held += ['holds(agent1 : agent, apple 1: object)', 'opened(fridge 1: receptacle)']
        (drift, *_) = candidates(apple_held, 'irrelevant', 'put a apple in fridge.', 'fridge 1',
                                 set(), random.Random(0))
        self.assertEqual(drift.commands[:2], ['go to countertop 1', 'move apple 1 to countertop 1'])
        self.assertEqual(drift.commands[-2:], ['take apple 1 from countertop 1', 'go to fridge 1'])
        self.assertNotIn('move apple 1 to fridge 1', drift.commands)

    def test_container_and_irrelevant_drifts(self):
        drifts = candidates(FACTS, 'container', 'put a apple in fridge.', 'countertop 1', set(),
                            random.Random(0))
        self.assertEqual(drifts[0].entity, 'fridge 1')  # the receptacle the task names
        self.assertEqual(drifts[0].commands, ['go to fridge 1', 'open fridge 1', 'go to countertop 1'])
        (other, *_) = candidates(FACTS, 'irrelevant', 'put a apple in fridge.', 'countertop 1',
                                 set(), random.Random(0))
        self.assertEqual(other.entity, 'mug 1')
        self.assertEqual(candidates(FACTS, 'relevant', 'put a apple in fridge.', None, set(),
                                    random.Random(0)), [])  # the body could not be returned

    def test_net_change_must_be_exactly_the_intended_one(self):
        (drift, *_) = candidates(FACTS, 'relevant', 'put a apple in fridge.', 'countertop 2',
                                 set(), random.Random(0))
        moved = [f for f in FACTS if 'apple 1: object, countertop 1' not in f]
        moved += ['inreceptacle(apple 1: object, countertop 2: receptacle)',
                  'atlocation(agent1 : agent, loc 3: location)']
        added, removed = net_change(FACTS, moved)
        self.assertTrue(acceptable(drift, added, removed))
        drift.added, drift.removed = added, removed
        self.assertTrue(persists(drift, moved))
        self.assertFalse(persists(drift, FACTS))
        # A side effect on anything else rejects the drift.
        self.assertFalse(acceptable(drift, added | {'opened(cabinet 1: receptacle)'}, removed))


class Forgiving(House):
    """Like ALFWorld, an inadmissible command changes nothing ("Nothing happens.")."""
    def __init__(self):
        super().__init__()
        self.attempted = []

    def step(self, command):
        self.attempted.append(command)
        if command not in self.commands():
            return self.frame('Nothing happens.')
        return super().step(command)


class ValidatedRecoveryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        # Step 1: a wrong 'go to microwave 1' instead of taking the apple; the run still ends.
        self.source = self.root / 'detour.jsonl'
        trace = Trace(self.source)
        injector = Injector(FaultSpec(step=1, role='planner', operator='incorrect', seed=0))
        try:
            Workflow(team(), trace, oracle_hints=False, injector=injector).run(House())
        finally:
            trace.close()

    def drifted_house(self):
        """The real world just before the faulty run's last action, after another actor
        closed the fridge the agent had opened."""
        house = Forgiving()
        house.reset()
        for command in actions(self.source)[:-1]:
            house.step(command)
        self.assertTrue(house.fridge_open)
        house.fridge_open = False
        house.executed, house.attempted = [], []
        return house, len(actions(self.source)) - 1

    def recover(self, world):
        house, position = self.drifted_house()
        path = self.root / f'{world}.jsonl'
        trace = Trace(path)
        try:
            won = recover(self.source, faulty_artifact(read_records(self.source)),
                          Workflow(team(), trace, oracle_hints=False), house, world=world,
                          position=position)
        finally:
            trace.close()
        return path, house, won

    def test_strict_compensation_trusts_the_recorded_command_list(self):
        path, house, won = self.recover('auto')
        self.assertTrue(won)
        # The recording says the fridge is open, so strict compensation sends 'close fridge 1'
        # to a world where someone already closed it; it does nothing there.
        self.assertIn('close fridge 1', house.attempted)
        self.assertNotIn('close fridge 1', house.executed)

    def test_validate_skips_the_conflict_and_never_resets(self):
        path, house, won = self.recover('validate')
        self.assertTrue(won)
        self.assertEqual(actions(path), CLEAN)
        (restore,) = summarize(path)['world_restores']
        self.assertEqual(restore['mechanism'], 'compensate')
        self.assertTrue(restore['validated'])
        self.assertEqual(restore['conflicts'], ['open fridge 1'])  # already closed by the other actor
        self.assertNotIn('close fridge 1', restore['commands'])
        # The agent reopened the fridge itself, in the real world.
        self.assertIn('open fridge 1', house.executed)
        self.assertNotIn('recorded_frame_served',
                         [r['kind'] for r in read_records(path) if r['record'] == 'event'])

    def test_lazy_replay_logs_every_frame_it_serves_from_the_recording(self):
        # A fault that never changes an action: the recovered run follows the recording.
        source = self.root / 'reasoning.jsonl'
        trace = Trace(source)
        injector = Injector(FaultSpec(step=2, role='observation', operator='contradictory'))
        try:
            Workflow(team(), trace, oracle_hints=False, injector=injector).run(House())
        finally:
            trace.close()
        self.assertEqual(actions(source), CLEAN)
        house = Forgiving()
        house.reset()
        for command in CLEAN[:-1]:
            house.step(command)
        house.attempted = []
        path = self.root / 'served.jsonl'
        trace = Trace(path)
        try:
            recover(source, faulty_artifact(read_records(source)),
                    Workflow(team(), trace, oracle_hints=False), house, world='auto',
                    position=len(CLEAN) - 1)
        finally:
            trace.close()
        served = [r['step'] for r in read_records(path) if r.get('kind') == 'recorded_frame_served']
        self.assertEqual(served, [3, 4])  # steps 2 and 3 replayed from the recording
        self.assertEqual(house.attempted, CLEAN[-1:])  # only the last action reached the world

    def test_validate_acts_only_in_the_real_world(self):
        class Fake:
            def __init__(self):
                self.sent = []

            def step(self, command):
                self.sent.append(command)
                return Frame(f'real {command}', ('look', 'go to a 1'), 'g')
        record = recording(read_records(self.source))
        trace = Trace(self.root / 'fake.jsonl')
        self.addCleanup(trace.close)
        fake = Fake()
        world = RecordedWorld(fake, record, trace, 'validate', position=len(record.actions))
        world.start(len(record.actions))
        frame = world.step('go to a 1')
        self.assertEqual(frame.text, 'real go to a 1')
        self.assertEqual(fake.sent, ['go to a 1'])


if __name__ == '__main__':
    unittest.main()
