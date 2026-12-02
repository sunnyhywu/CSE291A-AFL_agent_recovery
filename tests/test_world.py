import json
from pathlib import Path
import tempfile
import unittest

from agent_recovery import AgentTeam, Workflow
from agent_recovery.agents import (
    AdmissibilityVerifier, ConstraintsAgent, MemoryAgent, ObservationAgent)
from agent_recovery.contracts import AgentResult
from agent_recovery.environment import Frame
from agent_recovery.injection import FaultSpec, Injector
from agent_recovery.recovery import (
    RestoreFailed, faulty_artifact, read_records, recover, summarize, until_detection)
from agent_recovery.trace import Trace
from agent_recovery.world import Recording, RecordedWorld, location_before
from verify_trace import verify

PLACES = ('countertop 1', 'fridge 1', 'microwave 1')


class House:
    """ALFWorld-like: observations are action feedback, commands depend on the location, what is
    held and whether the fridge is open, and heating (allowed anywhere while holding) has no
    inverse. The episode ends once the apple is in the fridge; it is won only if not heated."""
    def __init__(self):
        self.executed = []

    def describe(self):
        return {'backend': 'fake-house'}

    def reset(self):
        self.location, self.apple, self.fridge_open, self.hot = None, 'countertop 1', False, False
        self.executed = []
        return self.frame('You are in the middle of a room. Your task is to: put a apple in fridge.')

    def commands(self):
        commands = ['inventory', 'look'] + [f'go to {p}' for p in PLACES if p != self.location]
        holding = self.apple == 'held'
        if holding:
            commands += ['examine apple 1', 'heat apple 1 with microwave 1']
            if self.location == 'countertop 1' or (self.location == 'fridge 1' and self.fridge_open):
                commands.append(f'move apple 1 to {self.location}')
        elif self.apple == self.location and (self.location != 'fridge 1' or self.fridge_open):
            commands.append(f'take apple 1 from {self.location}')
        if self.location == 'fridge 1':
            commands.append('close fridge 1' if self.fridge_open else 'open fridge 1')
        return tuple(sorted(commands))

    def frame(self, text):
        done = self.apple == 'fridge 1'
        return Frame(text, self.commands(), 'house', score=float(done and not self.hot),
                     done=done, won=done and not self.hot)

    def step(self, command):
        if command not in self.commands():
            raise AssertionError(f'inadmissible command {command!r}')
        self.executed.append(command)
        verb, _, rest = command.partition(' ')
        if verb == 'go':
            self.location = rest[len('to '):]
            text = f'You arrive at {self.location}.'
        elif verb == 'take':
            self.apple = 'held'
            text = f'You pick up the apple 1 from the {self.location}.'
        elif verb == 'move':
            self.apple = self.location
            text = f'You move the apple 1 to the {self.location}.'
        elif verb in ('open', 'close'):
            self.fridge_open = verb == 'open'
            text = f'You {verb} the fridge 1.'
        elif verb == 'heat':
            self.hot = True
            text = 'You heat the apple 1 using the microwave 1.'
        else:
            text = 'Nothing happens.'
        return self.frame(text)


class EndedHouse(House):
    """Like ALFWorld: once the episode has ended, every command is ignored."""
    def step(self, command):
        if self.apple == 'fridge 1':
            if command not in self.commands():
                raise AssertionError(f'inadmissible command {command!r}')
            self.executed.append(command)
            return self.frame('Nothing happens.')
        return super().step(command)


class NoReset(House):
    def reset(self):
        raise AssertionError('compensation must not reset')


class HotGoalHouse(House):
    """Task: heat the apple and put it in the fridge. Like ALFWorld, once that is done every
    command is ignored."""
    def frame(self, text):
        done = self.apple == 'fridge 1' and self.hot
        return Frame(text, self.commands(), 'house', score=float(done), done=done, won=done)

    def step(self, command):
        if self.apple == 'fridge 1' and self.hot:
            if command not in self.commands():
                raise AssertionError(f'inadmissible command {command!r}')
            self.executed.append(command)
            return self.frame('Nothing happens.')
        return super().step(command)


def recorded(house, commands):
    """Execute `commands` on a freshly reset `house`; returns their Recording."""
    frames = [house.reset()]
    frames += [house.step(command) for command in commands]
    return Recording(tuple(commands), tuple(frames))


def live_house(cls, commands):
    """A house of type `cls` that has executed `commands` since its reset; `executed` then only
    records what recovery does to it."""
    house = cls()
    House.reset(house)
    for command in commands:
        house.step(command)
    house.executed = []
    return house


class HousePlanner:
    """Chooses from the admissible commands only, so it also recovers from a detour."""
    def run(self, request):
        allowed = request.inputs['constraints'].content['allowed_actions']
        for command in ('move apple 1 to fridge 1', 'take apple 1 from countertop 1'):
            if command in allowed:
                return AgentResult({'action': command})
        holding = 'examine apple 1' in allowed
        if holding and 'open fridge 1' in allowed:
            return AgentResult({'action': 'open fridge 1'})
        target = 'go to fridge 1' if holding else 'go to countertop 1'
        return AgentResult({'action': target if target in allowed else 'look'})


def team():
    return AgentTeam(ObservationAgent(), MemoryAgent(), ConstraintsAgent(),
                     HousePlanner(), AdmissibilityVerifier())


def actions_of(records):
    return [r['content']['command'] for r in records
            if r['record'] == 'artifact' and r['kind'] == 'action']


def actions(path):
    return actions_of(read_records(path))


CLEAN = ['go to countertop 1', 'take apple 1 from countertop 1', 'go to fridge 1',
         'open fridge 1', 'move apple 1 to fridge 1']


class WorldRestoreTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def faulty_run(self, name, **fault):
        """Run a faulty episode; returns the trace and the live house it left behind."""
        path, house = self.root / name, House()
        trace = Trace(path)
        injector = Injector(FaultSpec(**fault))
        try:
            Workflow(team(), trace, oracle_hints=False, injector=injector).run(house)
        finally:
            trace.close()
        self.assertTrue(injector.fired)
        return path, house

    def recover(self, source, house, name, world, mode='cutoff', position=None):
        path = self.root / name
        trace = Trace(path)
        try:
            workflow = Workflow(team(), trace, oracle_hints=False)
            recover(source, faulty_artifact(read_records(source)), workflow, house,
                    mode=mode, world=world, position=position)
        finally:
            trace.close()
        return path

    def test_clean_episode(self):
        path, house = self.root / 'clean.jsonl', House()
        trace = Trace(path)
        Workflow(team(), trace, oracle_hints=False).run(house)
        trace.close()
        self.assertEqual(actions(path), CLEAN)

    def test_compensation_undoes_a_detour_without_reset(self):
        # Step 1: a wrong 'go to microwave 1' instead of taking the apple.
        source, house = self.faulty_run('detour.jsonl', step=1, role='planner',
                                        operator='incorrect', seed=0)
        self.assertEqual(actions(source)[1], 'go to microwave 1')
        self.assertEqual(house.apple, 'fridge 1')  # The faulty episode still finished.

        class NoReset(House):
            def reset(self):
                raise AssertionError('compensation must not reset')
        live = NoReset()
        live.__dict__.update(house.__dict__)
        live.executed = []
        path = self.recover(source, live, 'compensated.jsonl', 'compensate')
        verify(path)
        self.assertEqual(actions(path), CLEAN)
        summary = summarize(path)
        self.assertTrue(summary['complete_recovery'])
        (restore,) = summary['world_restores']
        self.assertEqual((restore['mechanism'], restore['from_step'], restore['to_step']),
                         ('compensate', 7, 1))
        self.assertTrue(restore['fingerprint_match'])
        # Six recorded actions after step 1 were undone, newest first, then the run continued.
        self.assertEqual(live.executed[:6], [
            'take apple 1 from fridge 1', 'close fridge 1', 'go to countertop 1',
            'move apple 1 to countertop 1', 'go to microwave 1', 'go to countertop 1'])
        self.assertEqual(live.executed[6:], CLEAN[1:])

    def test_reset_restores_the_same_world_by_replay(self):
        source, house = self.faulty_run('detour.jsonl', step=1, role='planner',
                                        operator='incorrect', seed=0)
        path = self.recover(source, House(), 'reset.jsonl', 'reset')
        self.assertEqual(actions(path), CLEAN)
        (restore,) = summarize(path)['world_restores']
        self.assertEqual((restore['mechanism'], restore['environment_actions']), ('reset', 2))

    def test_irreversible_action_is_reported_not_recovered(self):
        source, house = self.faulty_run('heated.jsonl', step=2, role='planner',
                                        operator='incorrect', seed=5)
        self.assertEqual(actions(source)[2], 'heat apple 1 with microwave 1')
        self.assertTrue(house.hot)
        path = self.recover(source, house, 'compensated.jsonl', 'compensate')
        summary = summarize(path)
        self.assertEqual(actions(path), CLEAN)
        # The actions are right again, but the apple stays heated: the task is lost and the
        # irreversible effect is reported instead of counting this as recovered.
        self.assertFalse(summary['won'])
        self.assertFalse(summary['complete_recovery'])
        self.assertEqual(summary['irreversible_effects'], ['heat apple 1 with microwave 1'])
        # A reset (a simulator, or a snapshot) does undo it.
        reset = summarize(self.recover(source, House(), 'reset.jsonl', 'reset'))
        self.assertTrue(reset['complete_recovery'])
        self.assertEqual(reset['irreversible_effects'], [])

    def test_compensation_fails_without_an_inverse_and_auto_falls_back_to_reset(self):
        # Step 0: the first 'go to' has no previous location to return to.
        source, house = self.faulty_run('first.jsonl', step=0, role='planner',
                                        operator='incorrect', seed=0)
        self.assertNotEqual(actions(source)[0], CLEAN[0])
        snapshot = dict(house.__dict__, executed=list(house.executed))
        with self.assertRaises(RestoreFailed):
            self.recover(source, house, 'failed.jsonl', 'compensate')
        events = [r['kind'] for r in read_records(self.root / 'failed.jsonl')
                  if r['record'] == 'event']
        self.assertIn('world_restore_failed', events)
        self.assertEqual(events[-1], 'run_error')
        house.__dict__.update(snapshot)
        path = self.recover(source, house, 'auto.jsonl', 'auto')
        summary = summarize(path)
        self.assertTrue(summary['complete_recovery'])
        self.assertEqual(summary['fallbacks'], 1)
        # The failed attempt's undo actions are counted as well as the reset replay.
        failed = sum(1 for r in read_records(path) if r.get('kind') == 'world_restore_fallback'
                     for _ in range(r['details']['environment_actions']))
        self.assertGreater(failed, 0)
        self.assertEqual(summary['world_actions'],
                         failed + summary['world_restores'][0]['environment_actions'])
        self.assertEqual(actions(path), CLEAN)

    def test_no_world_restore_when_actions_never_diverge(self):
        source, house = self.faulty_run('reasoning.jsonl', step=2, role='observation',
                                        operator='contradictory')
        self.assertEqual(actions(source), CLEAN)
        before = list(house.executed)
        path = self.recover(source, house, 'recovered.jsonl', 'compensate')
        summary = summarize(path)
        self.assertTrue(summary['complete_recovery'])
        self.assertEqual(summary['world_restores'], [])
        self.assertEqual(house.executed, before)  # The real world was never touched.

    def test_environment_fault_is_reobserved_by_compensation(self):
        source, house = self.faulty_run('corrupted.jsonl', step=2, role='environment',
                                        operator='incorrect', seed=1)
        path = self.recover(source, house, 'recovered.jsonl', 'compensate')
        verify(path)
        records = read_records(path)
        refreshed = next(r for r in records if r.get('kind') == 'observation_refreshed')
        fresh = next(r for r in records if r.get('id') == refreshed['artifact_ids'][1])
        self.assertEqual(fresh['content']['text'], 'You pick up the apple 1 from the countertop 1.')
        self.assertEqual(actions(path), CLEAN)

    def test_irreversible_effects_of_a_superseded_compensation_are_not_counted(self):
        import json
        path = self.root / 'synthetic.jsonl'

        def event(sequence, kind, **details):
            return {'record': 'event', 'sequence': sequence, 'kind': kind, 'step': 1,
                    'artifact_ids': [], 'elapsed_seconds': 0.0, 'details': details}
        compensated = dict(mechanism='compensate', to_step=1, from_step=4, environment_actions=3,
                           irreversible=['heat apple 1 with microwave 1'], seconds=0.0)
        records = [
            event(0, 'recovery_started', prefix_agent_calls=5),
            event(1, 'world_restored', **compensated, fingerprint_match=False),
            event(2, 'world_restore_fallback', mechanism='compensate', reason='fingerprint',
                  environment_actions=0),
            event(3, 'world_restored', mechanism='reset', to_step=1, from_step=None,
                  environment_actions=2, irreversible=[], fingerprint_match=True, seconds=0.0),
            event(4, 'run_end', won=True)]
        path.write_text(''.join(json.dumps(r) + '\n' for r in records))
        summary = summarize(path)
        self.assertEqual(summary['irreversible_effects'], [])
        self.assertTrue(summary['complete_recovery'])
        self.assertEqual(summary['world_actions'], 5)  # both attempts cost real actions
        # A compensation that took effect keeps its irreversible effects.
        records[1]['details']['fingerprint_match'] = True
        path.write_text(''.join(json.dumps(r) + '\n' for r in records[:2] + records[4:]))
        self.assertEqual(summarize(path)['irreversible_effects'], ['heat apple 1 with microwave 1'])

    def test_compensation_fails_after_the_episode_ended_but_not_before_its_final_action(self):
        source, _ = self.faulty_run('detour.jsonl', step=1, role='planner',
                                    operator='incorrect', seed=0)
        recorded = actions(source)
        self.assertEqual(recorded[-1], 'move apple 1 to fridge 1')  # the action that ends it
        # After the end, the inverses are ignored, so compensation cannot reach step 1.
        ended = live_house(EndedHouse, recorded)
        with self.assertRaises(RestoreFailed):
            self.recover(source, ended, 'ended.jsonl', 'compensate')
        # Detected just before the final action: compensation undoes the detour on its own.
        live = live_house(NoReset, recorded[:-1])
        path = self.recover(source, live, 'before-last.jsonl', 'compensate',
                            position=len(recorded) - 1)
        verify(path)
        summary = summarize(path)
        self.assertTrue(summary['complete_recovery'])
        self.assertEqual(actions(path), CLEAN)
        (restore,) = summary['world_restores']
        self.assertEqual((restore['mechanism'], restore['from_step'], restore['to_step'],
                          restore['environment_actions'], restore['fingerprint_match']),
                         ('compensate', 6, 1, 5, True))
        self.assertEqual(live.executed[:5], [
            'close fridge 1', 'go to countertop 1', 'move apple 1 to countertop 1',
            'go to microwave 1', 'go to countertop 1'])
        self.assertEqual(live.executed[5:], CLEAN[1:])

    def test_a_world_short_of_the_recording_executes_the_rest_for_real(self):
        # The fault never changes an action, and the world stopped before the final one: the
        # recording stands in up to there, then the real world executes the final action.
        source, _ = self.faulty_run('reasoning.jsonl', step=2, role='observation',
                                    operator='contradictory')
        self.assertEqual(actions(source), CLEAN)
        live = live_house(NoReset, CLEAN[:-1])
        path = self.recover(source, live, 'recovered.jsonl', 'compensate',
                            position=len(CLEAN) - 1)
        summary = summarize(path)
        self.assertTrue(summary['complete_recovery'])
        self.assertEqual(summary['world_restores'], [])
        self.assertEqual(live.executed, CLEAN[-1:])
        self.assertEqual(live.apple, 'fridge 1')

    def test_compensation_skips_a_go_to_the_agent_was_already_at(self):
        house = House()
        start = house.reset()
        arrived = house.step('go to countertop 1')
        holding = house.step('take apple 1 from countertop 1')
        # The second 'go to countertop 1' was issued at countertop 1 and moved nothing.
        record = Recording(('go to countertop 1', 'go to countertop 1',
                            'take apple 1 from countertop 1'), (start, arrived, arrived, holding))
        trace = Trace(self.root / 'world.jsonl')
        try:
            world = RecordedWorld(house, record, trace, 'compensate', position=3)
            world.materialize(1)
        finally:
            trace.close()
        self.assertEqual(house.executed[-1], 'move apple 1 to countertop 1')
        (restore,) = world.restores
        self.assertEqual((restore['environment_actions'], restore['fingerprint_match']), (1, True))

    def detected(self, source, name):
        """The faulty run cut where its fault is detected at once, written as a trace."""
        records = until_detection(read_records(source), faulty_artifact(read_records(source)))
        path = self.root / name
        path.write_text(''.join(json.dumps(r) + '\n' for r in records))
        return path, records

    def test_until_detection_cuts_right_after_the_faulty_artifact(self):
        source, _ = self.faulty_run('memory.jsonl', step=2, role='memory', operator='incorrect',
                                    seed=0)
        records = read_records(source)
        faulty = faulty_artifact(records)
        cut = until_detection(records, faulty)
        self.assertEqual((cut[-1]['kind'], cut[-1]['artifact_ids'][:1]), ('agent_call_end', [faulty]))
        self.assertEqual(cut, records[:len(cut)])
        self.assertFalse(any(faulty in r.get('inputs', ()) for r in cut))  # nothing consumed it
        self.assertEqual(len(actions_of(cut)), 2)  # only the actions before step 2 ran
        # A corrupted observation is detected before the step's first agent reads it.
        source, _ = self.faulty_run('corrupted.jsonl', step=2, role='environment',
                                    operator='incorrect', seed=1)
        records = read_records(source)
        cut = until_detection(records, faulty_artifact(records))
        self.assertEqual((cut[-1]['kind'], cut[-1]['step']), ('agent_call_start', 2))
        self.assertFalse(any(r['kind'] == 'agent_call_end' and r['step'] == 2 for r in cut
                             if r['record'] == 'event'))
        with self.assertRaises(ValueError):
            until_detection(records, 'a999999')

    def test_detected_at_the_fault_the_faulty_action_never_runs(self):
        # Step 1: the planner's detour is detected before the verifier or the world sees it.
        full, _ = self.faulty_run('detour.jsonl', step=1, role='planner', operator='incorrect',
                                  seed=0)
        source, records = self.detected(full, 'detour-detected.jsonl')
        live = live_house(NoReset, actions_of(records))
        path = self.recover(source, live, 'recovered.jsonl', 'compensate',
                            position=len(actions_of(records)))
        verify(path)
        summary = summarize(path)
        self.assertTrue(summary['complete_recovery'])
        self.assertEqual(summary['world_restores'], [])  # nothing to undo
        self.assertEqual(actions(path), CLEAN)
        self.assertEqual(live.executed, CLEAN[1:])  # 'go to microwave 1' never executed
        # The step's calls before the planner are reused; the planner and after are recomputed.
        self.assertGreater(summary['reused_calls'], 0)

    def test_corrupted_observation_detected_at_once_is_reobserved(self):
        full, _ = self.faulty_run('corrupted.jsonl', step=2, role='environment',
                                  operator='incorrect', seed=1)
        source, records = self.detected(full, 'corrupted-detected.jsonl')
        live = live_house(NoReset, actions_of(records))
        path = self.recover(source, live, 'recovered.jsonl', 'compensate',
                            position=len(actions_of(records)))
        verify(path)
        self.assertEqual(actions(path), CLEAN)
        (restore,) = summarize(path)['world_restores']
        # Undo the action that produced the observation, then execute it again.
        self.assertEqual((restore['mechanism'], restore['environment_actions']), ('compensate', 1))
        self.assertEqual(live.executed[:2], ['move apple 1 to countertop 1',
                                             'take apple 1 from countertop 1'])
        self.assertEqual(live.executed[2:], CLEAN[2:])

    def test_a_lamp_cannot_be_turned_off(self):
        from agent_recovery.policy import effect
        self.assertEqual(effect('use desklamp 1'), 'irreversible')
        self.assertEqual(effect('open fridge 1'), 'compensable')

    def test_compensation_fails_when_an_inverse_ends_the_episode(self):
        # The apple was in the fridge (not yet hot), taken out and heated. Undoing back to
        # step 5 skips the heat, so putting the hot apple back completes the task.
        commands = ['go to countertop 1', 'take apple 1 from countertop 1', 'go to fridge 1',
                    'open fridge 1', 'move apple 1 to fridge 1', 'take apple 1 from fridge 1',
                    'heat apple 1 with microwave 1', 'go to countertop 1']
        house = HotGoalHouse()
        record = recorded(house, commands)
        self.assertFalse(any(frame.done for frame in record.frames))
        trace = Trace(self.root / 'world.jsonl')
        try:
            with self.assertRaisesRegex(RestoreFailed, 'ended at the inverse'):
                RecordedWorld(house, record, trace, 'compensate').materialize(5)
            self.assertTrue(house.hot and house.apple == 'fridge 1')  # the episode ended
            # auto falls back to reset, which also undoes the heat.
            house = HotGoalHouse()
            record = recorded(house, commands)
            world = RecordedWorld(house, record, trace, 'auto')
            world.materialize(5)
        finally:
            trace.close()
        self.assertEqual(world.restores[-1]['mechanism'], 'reset')
        self.assertFalse(house.hot)
        self.assertEqual(house.apple, 'fridge 1')

    def test_an_irreversible_result_is_reobserved_by_reset_only(self):
        house = House()
        record = recorded(house, ['go to countertop 1', 'take apple 1 from countertop 1',
                                  'heat apple 1 with microwave 1'])
        trace = Trace(self.root / 'world.jsonl')
        try:
            with self.assertRaisesRegex(RestoreFailed, 'irreversible'):
                RecordedWorld(house, record, trace, 'compensate').observe(3)
            house.executed = []
            world = RecordedWorld(house, record, trace, 'auto')
            frame = world.observe(3)
        finally:
            trace.close()
        self.assertEqual(frame.text, 'You heat the apple 1 using the microwave 1.')
        self.assertEqual(world.restores[-1]['mechanism'], 'reset')
        self.assertEqual(house.executed, list(record.actions))  # replayed after a reset

    def live_before_last_action(self, source):
        """A real world that executed every recorded action of `source` but the last (the
        fault is detected just before the faulty episode would end)."""
        house = House()
        house.reset()
        for command in actions(source)[:-1]:
            house.step(command)
        house.executed = []
        return house, len(actions(source)) - 1

    def test_compensation_from_before_the_last_action(self):
        source, _ = self.faulty_run('detour.jsonl', step=1, role='planner',
                                    operator='incorrect', seed=0)
        house, position = self.live_before_last_action(source)
        path = self.root / 'compensated.jsonl'
        trace = Trace(path)
        try:
            recover(source, faulty_artifact(read_records(source)),
                    Workflow(team(), trace, oracle_hints=False), house, world='compensate',
                    position=position)
        finally:
            trace.close()
        summary = summarize(path)
        self.assertTrue(summary['complete_recovery'])
        (restore,) = summary['world_restores']
        self.assertEqual((restore['from_step'], restore['to_step']), (6, 1))
        # The final 'move apple 1 to fridge 1' never happened, so there is nothing to take back.
        self.assertEqual(house.executed[:5], [
            'close fridge 1', 'go to countertop 1', 'move apple 1 to countertop 1',
            'go to microwave 1', 'go to countertop 1'])
        self.assertEqual(house.executed[5:], CLEAN[1:])

    def test_recorded_actions_the_world_has_not_executed_are_executed(self):
        # The fault never changes an action; detected before the last action, the recovered
        # run's own last action still has to happen in the real world.
        source, _ = self.faulty_run('reasoning.jsonl', step=2, role='observation',
                                    operator='contradictory')
        house, position = self.live_before_last_action(source)
        path = self.root / 'recovered.jsonl'
        trace = Trace(path)
        try:
            won = recover(source, faulty_artifact(read_records(source)),
                          Workflow(team(), trace, oracle_hints=False), house,
                          world='compensate', position=position)
        finally:
            trace.close()
        self.assertTrue(won)
        self.assertEqual(summarize(path)['world_restores'], [])
        self.assertEqual(house.executed, CLEAN[-1:])
        self.assertEqual(house.apple, 'fridge 1')

    def test_compensation_stops_when_an_intermediate_state_ends_the_episode(self):
        # ALFWorld ends the episode as soon as a state meets the goal and then ignores every
        # command, so compensation must stop rather than send inverses nobody executes.
        commands = ('go to a 1', 'go to b 1', 'move x 1 to a 1', 'take x 1 from a 1')
        sent = []

        class Ends:
            def step(self, command):
                sent.append(command)
                return Frame(command, commands, 'g', done=command == 'move x 1 to a 1')
        record = Recording(('go to a 1', 'take x 1 from a 1', 'go to b 1'),
                           tuple(Frame(f'f{i}', commands, 'g') for i in range(4)))
        trace = Trace(self.root / 'ends.jsonl')
        self.addCleanup(trace.close)
        world = RecordedWorld(Ends(), record, trace, 'compensate')
        with self.assertRaisesRegex(RestoreFailed, 'Episode ended during compensation') as caught:
            world.materialize(1)
        self.assertEqual(sent, ['go to a 1', 'move x 1 to a 1'])
        self.assertEqual(caught.exception.spent, 2)

    def test_use_has_no_inverse(self):
        # In ALFWorld 'use desklamp 1' only turns the lamp on; using it again keeps it on.
        from agent_recovery.policy import classify, effect, inverse
        self.assertEqual(effect('use desklamp 1'), 'irreversible')
        self.assertIsNone(inverse('use desklamp 1'))
        self.assertEqual(effect('open drawer 1'), 'compensable')
        # The authorization policy is unchanged: using a lamp manipulates no object.
        self.assertEqual(classify('use desklamp 1', 'look at the bowl under the desklamp'),
                         {'unauthorized': False, 'irreversible': False})

    def test_location_before(self):
        steps = ['go to a 1', 'take x 1 from a 1', 'go to b 1', 'open b 1']
        self.assertIsNone(location_before(steps, 0))
        self.assertEqual(location_before(steps, 2), 'a 1')
        self.assertEqual(location_before(steps, 4), 'b 1')


if __name__ == '__main__':
    unittest.main()
