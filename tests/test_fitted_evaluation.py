"""Regression checks for applying training estimates to real policies."""
from pathlib import Path
import sys
import hashlib
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from real_policies import Priors, Controller, initial_belief, test_belief
from run_real import check_reported_model
from benchmark import validate_dataset_files


class FittedEvaluationTests(unittest.TestCase):
    def test_learned_test_sensitivity_changes_failed_test_posterior(self):
        priors = Priors(initial_correct=0.5, false_pass=0.3, true_pass=0.8)
        posterior = test_belief(initial_belief(priors), False, priors)
        self.assertAlmostEqual(posterior[1] + posterior[3], 2 / 9)
        self.assertAlmostEqual(sum(posterior), 1)

    def test_unestimated_human_effect_is_unavailable_to_fitted_controller(self):
        controller = Controller('pomdp', Priors(allow_human=False), has_hints=True)
        self.assertNotIn('ask', controller.actions(7, False, False, False, False))

    def test_reported_model_drift_stops_fitted_evaluation(self):
        metadata = {'provenance': {'reported_models': ['qwen-pinned-123']}}
        check_reported_model({'model': 'qwen-pinned-123'}, metadata)
        with self.assertRaisesRegex(ValueError, 'changed since training'):
            check_reported_model({'model': 'qwen-different-version'}, metadata)

    def test_changed_frozen_dataset_is_rejected_without_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'public.jsonl'
            path.write_text('original data')
            manifest = {'public_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
            validate_dataset_files(path, None, manifest)
            path.write_text('modified data')
            with self.assertRaisesRegex(ValueError, 'changed after the split'):
                validate_dataset_files(path, None, manifest)


if __name__ == '__main__':
    unittest.main()
