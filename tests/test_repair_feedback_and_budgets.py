"""Focused regressions for matched feedback and repair-call budgets."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from real_policies import Controller, Priors, initial_belief
from run_real import run_trajectory, rotated_policy_order


PROBLEM = {'task_id': 'test/task', 'split': 'train', 'prompt': 'Return a value.',
           'entry_point': 'solve', 'visible_tests': ['assert solve() == 1']}


class RecordingAgent:
    def __init__(self):
        self.repairs = []

    def generate_solution(self, problem, seed=None):
        return {'code': 'unexecuted initial text', 'model': 'MOCK_MODEL'}

    def repair_solution(self, problem, code, visible_feedback, seed=None):
        self.repairs.append(visible_feedback)
        return {'code': code, 'model': 'MOCK_MODEL'}


class FailingTests:
    def run(self, code, tests):
        return {'passed': False, 'status': 'completed', 'feedback': 'AssertionError'}


class RepairFeedbackTests(unittest.TestCase):
    def test_no_policy_repairs_an_untested_initial_version(self):
        for policy in ['fixed_retry', 'one_step_voi', 'pomdp']:
            settings = Priors()
            controller = Controller(policy, settings)
            self.assertNotIn('debug', controller.actions(7, False, False, False, False))
            action = controller.choose(initial_belief(settings), 7, False, False,
                                       False, False, False, None, [])
            self.assertIn(action, ('test', 'submit'))

    def test_one_step_can_buy_feedback_before_its_terminal_repair(self):
        settings = Priors(initial_correct=0.05)
        controller = Controller('one_step_voi', settings)
        action = controller.choose(initial_belief(settings), 2, False, False,
                                   False, False, False, None, [])
        self.assertEqual(action, 'test')

    def test_runtime_rejects_untested_repair_before_api_call(self):
        with tempfile.TemporaryDirectory() as directory:
            agent = RecordingAgent()
            output = Path(directory) / 'run'
            with patch.object(Controller, 'choose', return_value='debug'):
                with self.assertRaisesRegex(RuntimeError, 'current code version'):
                    run_trajectory(PROBLEM, agent, FailingTests(), 'pomdp', Priors(), 7, 238, output)
            self.assertEqual(agent.repairs, [])
            self.assertEqual(json.loads((output/'trajectory.json').read_text())['status'], 'error')

    def test_every_policy_obeys_same_repair_cap_and_receives_actual_feedback(self):
        for policy in ['fixed_retry', 'one_step_voi', 'pomdp']:
            with self.subTest(policy=policy), tempfile.TemporaryDirectory() as directory:
                agent = RecordingAgent()
                trace = run_trajectory(PROBLEM, agent, FailingTests(), policy,
                                       Priors(max_repairs=1), 7, 238, Path(directory)/'run')
                self.assertEqual(len(agent.repairs), 1)
                self.assertEqual(trace['max_repairs'], 1)
                for feedback in agent.repairs:
                    self.assertIs(feedback['visible_test_result']['passed'], False)
                    self.assertIn('AssertionError', feedback['visible_test_result']['feedback'])

    def test_a_repaired_version_cannot_use_feedback_from_its_parent(self):
        class ChangingAgent(RecordingAgent):
            def repair_solution(self, problem, code, visible_feedback, seed=None):
                super().repair_solution(problem, code, visible_feedback, seed)
                return {'code': 'different unexecuted code', 'model': 'MOCK_MODEL'}

        with tempfile.TemporaryDirectory() as directory:
            agent = ChangingAgent()
            with patch.object(Controller, 'choose', side_effect=['test', 'debug', 'debug']):
                with self.assertRaisesRegex(RuntimeError, 'current code version'):
                    run_trajectory(PROBLEM, agent, FailingTests(), 'pomdp', Priors(), 7,
                                   238, Path(directory)/'run')
            self.assertEqual(len(agent.repairs), 1)

    def test_policy_rotation_preserves_each_arm_once(self):
        policies = ['fixed_retry', 'one_step_voi', 'pomdp']
        self.assertEqual(rotated_policy_order(policies, 0, 0), policies)
        self.assertEqual(rotated_policy_order(policies, 1, 0), policies[1:] + policies[:1])
        self.assertEqual({rotated_policy_order(policies, i, 0)[0] for i in range(3)}, set(policies))


if __name__ == '__main__':
    unittest.main()
