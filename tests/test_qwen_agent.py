import io
import json
import os
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from qwen_agent import QwenAgent, QwenError, NoRedirects, validate_base_url


class QwenAgentTests(unittest.TestCase):
    def setUp(self):
        self.agent = QwenAgent('https://example.test/v1', 'qwen-pinned', 'private-test-key',
                               input_price=1, output_price=2)
        self.problem = {'task_id':'sample/0', 'prompt':'def add(a, b):\n    """Sum two numbers."""',
                        'entry_point':'add', 'visible_tests':['assert add(1, 2) == 3'],
                        'hidden_tests':'SECRET_HIDDEN_SENTINEL', 'canonical_solution':'SECRET_SOLUTION'}

    def response(self, content='```python\ndef add(a, b):\n    return a + b\n```'):
        return {'choices':[{'message':{'content':content}, 'finish_reason':'stop'}],
                'model':'qwen-reported', 'id':'request-1',
                'usage':{'prompt_tokens':100, 'completion_tokens':50}}

    def mocked_opener(self, response):
        opener = MagicMock()
        opener.open.return_value.__enter__.return_value.read.return_value = json.dumps(response).encode()
        return opener

    def test_generation_logs_usage_without_key_or_hidden_inputs(self):
        opener = self.mocked_opener(self.response())
        with patch('qwen_agent.urllib.request.build_opener', return_value=opener):
            result = self.agent.generate_solution(self.problem, seed=3)
        request = opener.open.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(payload['seed'], 3)
        self.assertEqual(payload['model'], 'qwen-pinned')
        self.assertEqual(result['model'], 'qwen-reported')
        self.assertEqual(result['code'], 'def add(a, b):\n    return a + b\n')
        self.assertAlmostEqual(result['cost_usd'], 0.0002)
        serialized = json.dumps(result)
        for secret in ('private-test-key', 'SECRET_HIDDEN_SENTINEL', 'SECRET_SOLUTION'):
            self.assertNotIn(secret, serialized)
            self.assertNotIn(secret, request.data.decode())
        self.assertIn('token estimate', result['cost_basis'])
        self.assertGreaterEqual(result['latency_seconds'], 0)

    def test_repair_receives_code_and_visible_feedback(self):
        opener = self.mocked_opener(self.response())
        with patch('qwen_agent.urllib.request.build_opener', return_value=opener):
            result = self.agent.repair_solution(self.problem, 'def add(a,b): return 0', {'passed':False, 'error':'AssertionError'})
        prompt = result['messages'][1]['content']
        self.assertIn('return 0', prompt)
        self.assertIn('AssertionError', prompt)
        self.assertNotIn('SECRET_', prompt)

    def test_http_failure_is_redacted_and_not_retried(self):
        opener = MagicMock()
        opener.open.side_effect = urllib.error.HTTPError('https://secret-url', 401, 'private-test-key', {}, io.BytesIO(b'private-test-key'))
        with patch('qwen_agent.urllib.request.build_opener', return_value=opener):
            with self.assertRaises(QwenError) as caught:
                self.agent.generate_solution(self.problem)
        self.assertNotIn('private-test-key', str(caught.exception))
        self.assertNotIn('secret-url', str(caught.exception))
        opener.open.assert_called_once()
        self.assertEqual(self.agent.last_request["requested_model"], "qwen-pinned")
        self.assertNotIn("private-test-key", json.dumps(self.agent.last_request))

    def test_empty_completion_is_a_failure_not_fabricated_code(self):
        opener = self.mocked_opener(self.response(content=''))
        with patch('qwen_agent.urllib.request.build_opener', return_value=opener):
            with self.assertRaises(QwenError):
                self.agent.generate_solution(self.problem)

    def test_response_size_is_bounded(self):
        opener = self.mocked_opener(self.response())
        opener.open.return_value.__enter__.return_value.read.return_value = b'x' * 2_000_001
        with patch('qwen_agent.urllib.request.build_opener', return_value=opener):
            with self.assertRaises(QwenError):
                self.agent.generate_solution(self.problem)

    def test_unknown_prices_remain_unknown(self):
        agent = QwenAgent('https://example.test/v1','qwen','key')
        opener = self.mocked_opener(self.response())
        with patch('qwen_agent.urllib.request.build_opener', return_value=opener):
            result = agent.generate_solution(self.problem)
        self.assertIsNone(result['cost_usd'])

    def test_redirects_and_unsafe_endpoint_urls_are_rejected(self):
        self.assertIsNone(NoRedirects().redirect_request(None, None, 302, '', {}, 'https://elsewhere.test'))
        for url in ('http://remote.test/v1', 'https://key@host.test/v1', 'https://host.test/v1?key=secret', 'file:///tmp/key', 'https://host.test/v1/chat/completions'):
            with self.subTest(url=url), self.assertRaises(QwenError):
                validate_base_url(url)
        self.assertEqual(validate_base_url('http://127.0.0.1:8000/v1/'), 'http://127.0.0.1:8000/v1')

    def test_missing_environment_configuration_fails_without_network(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(QwenError, 'QWEN_BASE_URL'):
                QwenAgent.from_env()


if __name__ == '__main__':
    unittest.main()
