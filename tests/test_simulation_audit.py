"""Regressions for the scientific-comparison mistakes found during the audit."""
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from recovery import (FixedPolicy, OneStepVoI, Planner, Settings, SimulatedTask,
                      debug_belief, initial_belief, observe_belief, prob_correct,
                      rollback_belief, run_episode)
from run_experiments import paired_comparison, summarize, wilson_interval


class SimulationAuditTests(unittest.TestCase):
    def test_three_retries_checks_original_before_repair(self):
        policy = FixedPolicy('three_retries')
        self.assertEqual(policy.choose(initial_belief(), 7, False, False, False, []),
                         'test')
        history = [{'action': 'test', 'observation': 'pass'}]
        self.assertEqual(policy.choose(initial_belief(), 6, False, False, False,
                                       history), 'submit')

    def test_escalation_actually_uses_human_reply(self):
        policy = FixedPolicy('fixed_escalation')
        for reply, expected in [('correct', 'submit'), ('large_bug', 'debug')]:
            history = [{'action': 'ask', 'observation': reply}]
            self.assertEqual(policy.choose(initial_belief(), 3, True, False, True,
                                           history), expected)

    def test_testing_does_not_change_future_repair_randomness(self):
        for seed in range(30):
            first = SimulatedTask(random.Random(seed), Settings())
            second = SimulatedTask(random.Random(seed), Settings())
            second.act('test')
            first.act('debug')
            second.act('debug')
            self.assertEqual(first.current, second.current)

    def test_rollback_keeps_information_about_original_checkpoint(self):
        belief = observe_belief(initial_belief(), 'test', 'pass')
        original_probability = prob_correct(belief)
        restored = rollback_belief(debug_belief(belief))
        self.assertAlmostEqual(prob_correct(restored), original_probability)
        self.assertAlmostEqual(sum(restored), 1)
        self.assertTrue(all(p == 0 for i, p in enumerate(restored) if i // 3 != i % 3))

    def test_information_cannot_help_with_only_submission_after_it(self):
        policy = OneStepVoI(Settings())
        # With just one remaining action, paying to observe and then being
        # forced to submit cannot improve expected correctness.
        self.assertNotIn(policy.choose(initial_belief(), 1, False, False, False),
                         ('test', 'ask'))
        self.assertEqual(policy.choose(initial_belief(), 0, False, False, False),
                         'submit')

    def test_no_human_ablation_removes_action(self):
        settings = Settings(allow_human=False, human_cost=0, human_accuracy=1)
        planner = Planner(settings, 3)
        self.assertNotIn('ask', planner.options(initial_belief(), 7, False, False, False))
        for policy in ('one_step_voi', 'short_lookahead', 'pomdp'):
            self.assertEqual(run_episode(policy, 43, settings)['asks'], 0)

    def test_recovery_denominator_excludes_initially_correct_tasks(self):
        records = [run_episode('three_retries', seed, Settings()) for seed in range(20)]
        result = summarize(records)['three_retries']
        bad = [r for r in records if r['initially_incorrect']]
        self.assertEqual(result['recovery_n'], len(bad))
        self.assertAlmostEqual(result['recovery_rate'], sum(r['correct'] for r in bad) / len(bad))

    def test_uncertainty_and_pairing_are_reproducible(self):
        self.assertIsNone(wilson_interval(0, 0))
        low, high = wilson_interval(0, 10)
        self.assertAlmostEqual(low, 0)
        self.assertGreater(high, 0)
        rows = [run_episode(p, seed, Settings(), save_trace=True)
                for p in ('one_step_voi', 'short_lookahead') for seed in range(5)]
        result = paired_comparison(rows, 'one_step_voi', 'short_lookahead', draws=100)
        self.assertEqual(result, paired_comparison(rows, 'one_step_voi', 'short_lookahead', draws=100))
        self.assertEqual(result['n'], 5)

    def test_invalid_probabilities_fail_before_an_experiment(self):
        with self.assertRaises(ValueError):
            Settings(human_accuracy=1.1)
        with self.assertRaises(ValueError):
            Settings(model_test_pass=(1, .3, -.1))
        with self.assertRaises(ValueError):
            observe_belief(initial_belief(), 'test', 'typo')


if __name__ == '__main__':
    unittest.main()
