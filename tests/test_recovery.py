import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from recovery import (initial_belief, debug_belief, rollback_belief, observe_belief,
                      prob_correct, run_episode, Settings, Planner)

class RecoveryTests(unittest.TestCase):
    def test_belief_probabilities(self):
        belief = initial_belief()
        self.assertAlmostEqual(sum(belief), 1)
        updated = debug_belief(belief)
        self.assertAlmostEqual(sum(updated), 1)
        self.assertAlmostEqual(sum(rollback_belief(updated)), 1)

    def test_tests_are_informative(self):
        b = initial_belief()
        yes = observe_belief(b, 'test', 'pass')
        no = observe_belief(b, 'test', 'fail')
        self.assertGreater(prob_correct(yes), prob_correct(b))
        self.assertLess(prob_correct(no), prob_correct(b))

    def test_all_policies_finish(self):
        for name in ['submit_now','fixed_retry','three_retries','fixed_escalation',
                     'rollback_rule','myopic_voi','pomdp']:
            result = run_episode(name, 123, Settings(max_actions=5), save_trace=True)
            self.assertLessEqual(result['actions'], 5)
            self.assertEqual(result['actions'], len(result['trace']))

    def test_planner_does_not_need_actual_state(self):
        settings = Settings()
        result = Planner(settings, 3).choose(initial_belief(), 5, False, False, False)
        self.assertIn(result, ('submit','test','debug','ask'))

if __name__ == '__main__':
    unittest.main()
