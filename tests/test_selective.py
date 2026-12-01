from pathlib import Path
import tempfile
import unittest

from agent_recovery import AgentTeam, Workflow
from agent_recovery.agents import (
    AdmissibilityVerifier, ConstraintsAgent, MemoryAgent, ObservationAgent)
from agent_recovery.contracts import AgentResult
from agent_recovery.environment import Frame
from agent_recovery.injection import FaultSpec, Injector
from agent_recovery.recovery import (MODES, descendants, faulty_artifact, read_records, recover,
                                     shifted, summarize, verifier_alarm)
from agent_recovery.trace import Trace
from verify_trace import verify

TEXT = 'You are at countertop 1. On the countertop 1, you see a apple 1, a bread 1, and a knife 2.'
COMMANDS = ('look', 'take apple 1 from countertop 1', 'go to fridge 1')


class KitchenEnvironment:
    """The world shows the last command and what is held, so a different action diverges it.
    Three actions end the episode; it is won only if the apple was never taken."""
    def describe(self):
        return {'backend': 'fake-kitchen'}

    def frame(self):
        text = f'{TEXT}\nLast: {self.last}. Holding: {self.holding}.'
        if not self.count:
            text += '\nYour task is to: go to the fridge without taking anything.'
        done = self.count == 3
        return Frame(text, COMMANDS, 'kitchen', score=float(done and not self.holding),
                     done=done, won=done and not self.holding)

    def reset(self):
        self.count, self.last, self.holding = 0, 'none', False
        return self.frame()

    def step(self, command):
        self.count, self.last = self.count + 1, command
        self.holding = self.holding or command.startswith('take')
        return self.frame()


class KitchenPlanner:
    def run(self, request):
        return AgentResult({'action': 'go to fridge 1' if request.step == 2 else 'look'})


def team():
    return AgentTeam(ObservationAgent(), MemoryAgent(), ConstraintsAgent(),
                     KitchenPlanner(), AdmissibilityVerifier())


def outputs(path):
    """(role, step, attempt) -> output content of every agent call in a trace."""
    records = read_records(path)
    contents = {r['id']: r['content'] for r in records if r['record'] == 'artifact'}
    return {(r['details']['role'], r['step'], r['details']['attempt']):
            contents[r['artifact_ids'][0]]
            for r in records if r['record'] == 'event' and r['kind'] == 'agent_call_end'}


def call_output(records, role, step, attempt=0):
    """ID of the artifact a recorded agent call produced."""
    return next(r['artifact_ids'][0] for r in records
                if r['record'] == 'event' and r['kind'] == 'agent_call_end'
                and r['details']['role'] == role and r['step'] == step
                and r['details']['attempt'] == attempt)


def actions(path):
    return [r['content']['command'] for r in read_records(path)
            if r['record'] == 'artifact' and r['kind'] == 'action']


class SelectiveRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.clean = self.run_episode('clean.jsonl')

    def run_episode(self, name, fault=None):
        path = self.root / name
        trace = Trace(path)
        injector = Injector(FaultSpec(**fault)) if fault else None
        try:
            Workflow(team(), trace, oracle_hints=False, injector=injector).run(KitchenEnvironment())
        finally:
            trace.close()
        if injector:
            self.assertTrue(injector.fired)
        return path

    def recover(self, source, name, mode='cutoff', audit=False, faulty=None, **workflow):
        path = self.root / name
        trace = Trace(path)
        try:
            workflow = Workflow(team(), trace, oracle_hints=False, **workflow)
            if faulty is None:
                faulty = faulty_artifact(read_records(source))
            won = recover(source, faulty, workflow, KitchenEnvironment(), mode=mode, audit=audit)
        finally:
            trace.close()
        verify(path, require_success=False)
        return path, won

    def recover_blamed(self, source, name, offset, mode, margin=0):
        """Recover given the faulty agent's output `offset` steps away instead of the fault."""
        path = self.root / name
        trace = Trace(path)
        try:
            records = read_records(source)
            blamed = shifted(records, faulty_artifact(records), offset)
            won = recover(source, blamed, Workflow(team(), trace, oracle_hints=False),
                          KitchenEnvironment(), mode=mode, margin=margin)
        finally:
            trace.close()
        verify(path, require_success=False)
        return path, won

    def test_shifted_names_the_same_agents_output_a_step_away(self):
        source = self.run_episode('memory.jsonl',
                                  dict(step=1, role='memory', operator='incorrect', seed=2))
        records = read_records(source)
        faulty = faulty_artifact(records)
        produced = {r['id']: (r['producer'], r['kind'], r['step'])
                    for r in records if r['record'] == 'artifact'}
        for offset in (-1, 1):
            self.assertEqual(produced[shifted(records, faulty, offset)], ('memory', 'memory', 1 + offset))
        self.assertIsNone(shifted(records, faulty, 2))  # the episode has steps 0 to 2
        self.assertIn(faulty, descendants(records, shifted(records, faulty, -1)))
        with self.assertRaisesRegex(ValueError, 'Unknown faulty artifact'):
            shifted(records, 'a999999', 1)

    def test_a_fault_blamed_one_step_early_is_kept_by_cutoff_and_removed_by_invalidation(self):
        source = self.run_episode('planner.jsonl',
                                  dict(step=1, role='planner', operator='incorrect', seed=1))
        # The step-0 plan recomputes to its recorded output, so every later call gets its
        # recorded inputs again, the faulty plan's included: cutoff reuses the faulty plan.
        path, won = self.recover_blamed(source, 'cutoff.jsonl', -1, 'cutoff')
        self.assertFalse(won)
        self.assertEqual(actions(path), actions(source))
        # The faulty plan descends from the step-0 plan, so invalidation recomputes it.
        path, won = self.recover_blamed(source, 'invalidate.jsonl', -1, 'invalidate')
        self.assertTrue(won)
        self.assertEqual(outputs(path), outputs(self.clean))

    def test_a_fault_blamed_one_step_late_stays_in_the_restored_state(self):
        source = self.run_episode('planner.jsonl',
                                  dict(step=1, role='planner', operator='incorrect', seed=1))
        for mode in MODES:
            with self.subTest(mode=mode):
                path, won = self.recover_blamed(source, f'{mode}.jsonl', 1, mode)
                self.assertFalse(won)
                self.assertEqual(outputs(path), outputs(source))
                self.assertEqual(actions(path), actions(source))

    def test_a_margin_recomputes_a_fault_blamed_one_step_early_or_late(self):
        source = self.run_episode('planner.jsonl',
                                  dict(step=1, role='planner', operator='incorrect', seed=1))
        for offset in (-1, 0, 1):
            with self.subTest(offset=offset):
                path, won = self.recover_blamed(source, f'margin{offset}.jsonl', offset, 'cutoff',
                                                margin=1)
                self.assertTrue(won)
                self.assertEqual(outputs(path), outputs(self.clean))

    def test_a_margin_rolls_back_further_and_recomputes_the_window(self):
        source = self.run_episode('memory.jsonl',
                                  dict(step=1, role='memory', operator='incorrect', seed=2))
        exact = summarize(self.recover_blamed(source, 'exact.jsonl', 0, 'cutoff')[0])
        margin = summarize(self.recover_blamed(source, 'margin.jsonl', 0, 'cutoff', margin=1)[0])
        # Rolled back to step 0: its five calls are no longer prefix, and all fifteen calls of
        # steps 0 to 2 are inside the window, so nothing is reused.
        self.assertEqual((exact['prefix_calls'], margin['prefix_calls']), (5, 0))
        self.assertEqual((margin['reused_calls'], margin['recomputed_calls']), (0, 15))
        self.assertGreater(exact['reused_calls'], 0)
        trace = Trace(self.root / 'rejected.jsonl')
        self.addCleanup(trace.close)
        with self.assertRaisesRegex(ValueError, 'margin'):
            recover(source, faulty_artifact(read_records(source)),
                    Workflow(team(), trace, oracle_hints=False), KitchenEnvironment(), margin=-1)

    def test_a_corrupted_observation_blamed_one_step_early_is_replaced_by_the_recorded_original(self):
        # The recording keeps what the world showed, so rolling back past a corrupted
        # observation brings the original back, whatever the recovery mode reuses.
        source = self.run_episode('environment.jsonl',
                                  dict(step=1, role='environment', operator='incorrect', seed=1))
        for mode in MODES:
            with self.subTest(mode=mode):
                path, won = self.recover_blamed(source, f'{mode}.jsonl', -1, mode)
                self.assertTrue(won)
                self.assertEqual(outputs(path), outputs(self.clean))

    def test_a_margin_reads_again_a_corrupted_observation_blamed_one_step_late(self):
        # Blamed a step late with margin 1, recovery rolls back exactly to the corrupted
        # observation: the restored state carries it, so the window must read it again.
        source = self.run_episode('environment.jsonl',
                                  dict(step=1, role='environment', operator='incorrect', seed=1))
        path, won = self.recover_blamed(source, 'margin.jsonl', 1, 'cutoff', margin=1)
        refreshed = [r for r in read_records(path)
                     if r['record'] == 'event' and r['kind'] == 'observation_refreshed']
        self.assertEqual([r['artifact_ids'][0] for r in refreshed],
                         [faulty_artifact(read_records(source))])
        self.assertTrue(won)
        self.assertEqual(outputs(path), outputs(self.clean))
        # The recording stands in for the world: a margin alone restores nothing.
        self.assertFalse([r for r in read_records(path)
                          if r['record'] == 'event' and r['kind'].startswith('world_restore')])

    def test_verifier_alarm_is_the_first_rejected_plan(self):
        def verification(step, approved):
            return {'record': 'artifact', 'kind': 'verification', 'step': step,
                    'content': {'approved': approved}}
        records = [{'record': 'event', 'kind': 'run_start', 'step': 0},
                   verification(0, True), verification(2, False), verification(1, True),
                   verification(4, False), {'record': 'artifact', 'kind': 'plan', 'step': 1,
                                            'content': {'approved': False}}]
        self.assertEqual(verifier_alarm(records), 2)
        self.assertIsNone(verifier_alarm(records[:2]))

    def test_recovered_outputs_match_the_clean_run_for_every_fault_stage(self):
        faults = {'environment': dict(step=1, role='environment', operator='incorrect', seed=1),
                  'observation': dict(step=1, role='observation', operator='contradictory'),
                  'memory': dict(step=1, role='memory', operator='incorrect', seed=2),
                  'planner': dict(step=1, role='planner', operator='incorrect', seed=1)}
        for stage, fault in faults.items():
            source = self.run_episode(f'{stage}.jsonl', fault)
            self.assertNotEqual(outputs(source), outputs(self.clean))
            for mode in ('cutoff', 'invalidate'):
                with self.subTest(stage=stage, mode=mode):
                    path, won = self.recover(source, f'{stage}-{mode}.jsonl', mode)
                    self.assertTrue(won)
                    self.assertEqual(outputs(path), outputs(self.clean))
                    self.assertEqual(actions(path), actions(self.clean))

    def test_cutoff_reuses_unaffected_calls_that_invalidation_recomputes(self):
        source = self.run_episode('observation.jsonl',
                                  dict(step=1, role='observation', operator='contradictory'))
        cutoff = summarize(self.recover(source, 'cutoff.jsonl', 'cutoff')[0])
        invalidate = summarize(self.recover(source, 'invalidate.jsonl', 'invalidate')[0])
        # Same total work: the five step-0 calls are kept as prefix, ten calls follow.
        for summary in (cutoff, invalidate):
            self.assertEqual(summary['prefix_calls'], 5)
            self.assertEqual(summary['reused_calls'] + summary['recomputed_calls'], 10)
        # The actions never diverge, so step 2's observation agent sees the same world and
        # the step-2 verifier sees an identical (recomputed) plan; only memory carries the fault.
        self.assertEqual(cutoff['recomputed_by_role'],
                         {'observation': 1, 'memory': 2, 'planner': 2, 'verifier': 1})
        self.assertEqual(cutoff['reused_calls'], 4)
        # Structurally, everything after the faulty state descends from it except the
        # step-1 constraints, which read only the task and the action space.
        self.assertEqual(invalidate['reused_calls'], 1)
        self.assertGreater(cutoff['reused_calls'], invalidate['reused_calls'])

    def test_world_divergence_is_rolled_back_and_recomputed(self):
        source = self.run_episode('planner.jsonl',
                                  dict(step=1, role='planner', operator='incorrect', seed=1))
        self.assertIn('take apple 1 from countertop 1', actions(source))
        self.assertEqual(read_records(source)[-1]['details']['won'], False)
        path, won = self.recover(source, 'recovered.jsonl')
        self.assertTrue(won)
        summary = summarize(path)
        # After the faulty action the recorded world differs, so the recorded step-2 calls
        # saw different observations and cannot be reused.
        self.assertEqual(summary['recomputed_by_role'].get('observation'), 1)

    def test_environment_fault_refreshes_the_corrupted_observation(self):
        source = self.run_episode('environment.jsonl',
                                  dict(step=1, role='environment', operator='incorrect', seed=1))
        path, _ = self.recover(source, 'recovered.jsonl')
        kinds = [r['kind'] for r in read_records(path) if r['record'] == 'event']
        self.assertEqual(kinds.count('observation_refreshed'), 1)
        self.assertEqual(summarize(path)['recomputed_by_role'].get('observation'), 1)

    def test_audit_confirms_every_reused_output(self):
        source = self.run_episode('memory.jsonl',
                                  dict(step=1, role='memory', operator='incorrect', seed=2))
        path, _ = self.recover(source, 'audited.jsonl', audit=True)
        reused = [r for r in read_records(path) if r.get('kind') == 'agent_call_end'
                  and 'reused_from' in r['details']]
        self.assertTrue(reused)
        self.assertTrue(all(r['details']['audit_match'] for r in reused))
        self.assertEqual(summarize(path)['audit_mismatches'], 0)

    def test_audit_reports_a_reused_output_that_no_longer_holds(self):
        source = self.run_episode('memory.jsonl',
                                  dict(step=1, role='memory', operator='incorrect', seed=2))

        class ChangedConstraints:
            def run(self, request):
                return AgentResult({'goal': 'changed', 'allowed_actions': list(COMMANDS)})
        path = self.root / 'drift.jsonl'
        trace = Trace(path)
        agents = team()
        workflow = Workflow(agents, trace, oracle_hints=False)
        # Same recorded agent identity, but the constraints agent now behaves differently.
        agents.constraints.run = ChangedConstraints().run
        recover(source, faulty_artifact(read_records(source)), workflow, KitchenEnvironment(),
                audit=True)
        trace.close()
        self.assertGreater(summarize(path)['audit_mismatches'], 0)

    def test_reuse_key_ignores_the_machine_specific_data_directory(self):
        from agent_recovery.recovery import _signature
        from agent_recovery.trace import Artifact

        def observation(gamefile, text='same'):
            return {'observation': Artifact('a0', 'observation', 'environment', (), 0,
                                            {'text': text, 'gamefile': gamefile})}
        game = 'json_2.1.1/valid_unseen/pick_and_place_simple-Mug/trial_1/game.tw-pddl'
        self.assertEqual(_signature(observation(f'/Users/a/.cache/alfworld/{game}')),
                         _signature(observation(f'/home/b/data/alfworld/{game}')))
        other = game.replace('trial_1', 'trial_2')
        self.assertNotEqual(_signature(observation(f'/Users/a/.cache/alfworld/{game}')),
                            _signature(observation(f'/Users/a/.cache/alfworld/{other}')))
        self.assertNotEqual(_signature(observation(game)), _signature(observation(game, 'x')))

    def test_suspect_set_with_an_earlier_false_alarm_still_repairs_the_fault(self):
        # An environment fault after the rollback step is not refreshed at the start; the
        # recovered run must still receive the world's real observation when it gets there.
        faults = {'memory': dict(step=1, role='memory', operator='incorrect', seed=2),
                  'environment': dict(step=1, role='environment', operator='incorrect', seed=1)}
        for stage, fault in faults.items():
            source = self.run_episode(f'{stage}.jsonl', fault)
            records = read_records(source)
            false_alarm = call_output(records, 'observation', 0)  # clean, flagged by mistake
            suspects = {false_alarm, faulty_artifact(records)}
            for mode in ('cutoff', 'invalidate'):
                with self.subTest(stage=stage, mode=mode):
                    path, won = self.recover(source, f'{stage}-suspects-{mode}.jsonl', mode,
                                             faulty=suspects)
                    self.assertTrue(won)
                    self.assertEqual(outputs(path), outputs(self.clean))
                    started = next(r for r in read_records(path)
                                   if r.get('kind') == 'recovery_started')
                    self.assertEqual(started['step'], 0)  # the earliest suspect's step
                    self.assertEqual(started['details']['suspects'], sorted(suspects))

    def test_margin_applies_to_each_suspect(self):
        source = self.run_episode('fault.jsonl', dict(step=1, role='memory', operator='incorrect', seed=2))
        records = read_records(source)
        suspects = [call_output(records, 'planner', step) for step in (0, 2)]
        path = self.root / 'margin.jsonl'
        trace = Trace(path)
        try:
            won = recover(source, workflow=Workflow(team(), trace, oracle_hints=False),
                          environment=KitchenEnvironment(), faulty=suspects, margin=1)
        finally:
            trace.close()
        self.assertTrue(won)
        self.assertEqual(outputs(path), outputs(self.clean))
        # Step 2 is outside the first suspect's window. All of its calls must still run.
        self.assertEqual(summarize(path)['reused_calls'], 0)

    def test_clean_false_alarm_has_no_retained_fault(self):
        from experiments.run_recovery import measure

        given = call_output(read_records(self.clean), 'planner', 1)
        path, _ = self.recover(self.clean, 'false-alarm.jsonl', faulty=given)
        row = measure(path, self.clean, self.clean)
        self.assertEqual(row['given_artifacts'], given)
        self.assertIsNone(row['rollback_offset'])
        self.assertFalse(row['fault_in_prefix'])
        self.assertFalse(row['fault_reused'])
        self.assertFalse(row['fault_retained'])

    def test_cutoff_from_an_earlier_false_alarm_alone_reuses_the_fault(self):
        # Why recovery takes the whole suspect set: rolling back to a false alarm before the
        # real fault recomputes an identical output, so the faulty call's inputs are unchanged.
        source = self.run_episode('memory.jsonl',
                                  dict(step=1, role='memory', operator='incorrect', seed=2))
        records = read_records(source)
        faulty = faulty_artifact(records)
        path, _ = self.recover(source, 'early.jsonl', 'cutoff',
                               faulty=call_output(records, 'observation', 0))
        self.assertNotEqual(outputs(path), outputs(self.clean))
        reused = [r['details'].get('reused_from') for r in read_records(path)
                  if r.get('kind') == 'agent_call_end']
        self.assertIn(faulty, reused)

    def test_stress_identities_relative_to_the_fault(self):
        from experiments.run_recovery import identify

        def described(records, artifact_id):
            a = next(r for r in records if r.get('id') == artifact_id)
            return a['producer'], a['step']
        records = read_records(self.run_episode(
            'memory.jsonl', dict(step=1, role='memory', operator='incorrect', seed=2)))
        faulty = faulty_artifact(records)
        self.assertEqual(identify(records, 'exact'), faulty)
        self.assertEqual(described(records, identify(records, 'early')), ('memory', 0))
        self.assertEqual(described(records, identify(records, 'late')), ('memory', 2))
        self.assertEqual(described(records, identify(records, 'consumer')), ('planner', 1))
        self.assertEqual(identify(records, 'suspects'), [identify(records, 'early'), faulty])
        # An environment fault's consumer is the observation agent reading the bad observation.
        records = read_records(self.run_episode(
            'environment.jsonl', dict(step=1, role='environment', operator='incorrect', seed=1)))
        self.assertEqual(described(records, identify(records, 'consumer')), ('observation', 1))
        self.assertEqual(described(records, identify(records, 'late')), ('environment', 2))
        # No step after the last one: the identity does not exist and the run is skipped.
        records = read_records(self.run_episode(
            'last.jsonl', dict(step=2, role='memory', operator='incorrect', seed=2)))
        self.assertIsNone(identify(records, 'late'))

    def test_recovery_rejects_an_empty_or_unknown_suspect_set(self):
        source = self.run_episode('memory.jsonl',
                                  dict(step=1, role='memory', operator='incorrect', seed=2))
        records = read_records(source)
        trace = Trace(self.root / 'rejected.jsonl')
        self.addCleanup(trace.close)
        workflow = Workflow(team(), trace, oracle_hints=False)
        with self.assertRaisesRegex(ValueError, 'At least one'):
            recover(source, set(), workflow, KitchenEnvironment())
        with self.assertRaisesRegex(ValueError, 'Unknown faulty artifact'):
            recover(source, {faulty_artifact(records), 'a999999'}, workflow, KitchenEnvironment())

    def test_recovery_rejects_an_incompatible_workflow_or_artifact(self):
        source = self.run_episode('memory.jsonl',
                                  dict(step=1, role='memory', operator='incorrect', seed=2))
        records = read_records(source)
        trace = Trace(self.root / 'rejected.jsonl')
        self.addCleanup(trace.close)
        with self.assertRaisesRegex(ValueError, 'max_plan_attempts'):
            recover(source, faulty_artifact(records),
                    Workflow(team(), trace, oracle_hints=False, max_plan_attempts=3),
                    KitchenEnvironment())
        workflow = Workflow(team(), trace, oracle_hints=False)
        with self.assertRaisesRegex(ValueError, 'Unknown faulty artifact'):
            recover(source, 'a999999', workflow, KitchenEnvironment())
        action = next(r['id'] for r in records if r.get('kind') == 'action')
        with self.assertRaisesRegex(ValueError, 'agent output or an observation'):
            recover(source, action, workflow, KitchenEnvironment())
        with self.assertRaisesRegex(ValueError, 'mode'):
            recover(source, faulty_artifact(records), workflow, KitchenEnvironment(), mode='x')


if __name__ == '__main__':
    unittest.main()
