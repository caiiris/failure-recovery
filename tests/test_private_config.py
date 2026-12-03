import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from qwen_agent import QwenAgent, QwenError, read_config


class PrivateConfigTests(unittest.TestCase):
    def make_config(self, directory):
        path = Path(directory) / '.env'
        path.write_text('QWEN_BASE_URL=https://provider.example/v1\nQWEN_MODEL="qwen-pinned"\nQWEN_API_KEY=local-test-key\n')
        path.chmod(0o600)
        return path

    def test_private_file_configures_client_without_changing_environment(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            path = self.make_config(directory)
            agent = QwenAgent.from_env(path)
            self.assertEqual(agent.model, 'qwen-pinned')
            self.assertNotIn('QWEN_API_KEY', os.environ)

    def test_environment_wins_and_file_permissions_are_checked(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {'QWEN_MODEL': 'override'}, clear=True):
            path = self.make_config(directory)
            self.assertEqual(QwenAgent.from_env(path).model, 'override')
            path.chmod(0o644)
            with self.assertRaisesRegex(QwenError, 'permissions 600'):
                QwenAgent.from_env(path)

    def test_shell_substitution_is_literal_and_unknown_settings_rejected(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            path = self.make_config(directory)
            path.write_text(path.read_text() + 'QWEN_API_KEY=$(touch SHOULD_NOT_EXIST)\n')
            self.assertEqual(read_config(path)['QWEN_API_KEY'], '$(touch SHOULD_NOT_EXIST)')
            path.write_text(path.read_text() + 'PATH=unwanted\n')
            with self.assertRaises(QwenError):
                read_config(path)

    def test_placeholders_and_fractional_token_limit_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            path = self.make_config(directory)
            path.write_text(path.read_text() + 'QWEN_MAX_TOKENS=2.5\n')
            with self.assertRaisesRegex(QwenError, 'integer'):
                QwenAgent.from_env(path)
            path.write_text(path.read_text().replace('2.5', '1024').replace('local-test-key', 'REPLACE_LOCALLY'))
            with self.assertRaisesRegex(QwenError, 'placeholder'):
                QwenAgent.from_env(path)


if __name__ == '__main__':
    unittest.main()
