from repro.analysis.e1_cost import recovery_calls
from repro.analysis.vllm_usage import parse

LOG = """W1205 09:48:35.357000 4 site-packages/torch/_opaque_base.py:6] deprecated
(APIServer pid=4) INFO 12-05 09:51:36 [loggers.py:335] Engine 000: Avg prompt throughput: 100.0 tokens/s, Avg generation throughput: 50.0 tokens/s, Running: 4 reqs, Waiting: 0 reqs
INFO:     127.0.0.1:1 - "POST /v1/chat/completions HTTP/1.1" 200 OK
INFO:     127.0.0.1:2 - "POST /v1/chat/completions HTTP/1.1" 200 OK
INFO:     127.0.0.1:3 - "POST /v1/chat/completions HTTP/1.1" 500 Internal Server Error
(APIServer pid=4) INFO 12-05 09:51:46 [loggers.py:335] Engine 000: Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 30.0 tokens/s, Running: 1 reqs, Waiting: 0 reqs
"""


def test_parse_counts_requests_tokens_and_time(tmp_path):
    log = tmp_path / "vllm.log"
    log.write_text(LOG)
    r = parse(log)
    assert r["requests"] == 2
    assert r["prompt_tokens"] == 1000 and r["generated_tokens"] == 800
    assert r["serving_seconds"] == 20.0
    assert r["startup_seconds"] == 181.0
    assert r["seconds_per_request"] == 10.0
    assert r["max_running"] == 4


def test_recovery_calls_counts_an_ask_as_question_and_user():
    events = [{"action": "test"}, {"action": "ask"}, {"action": "debug"}, {"action": "test"}, {"action": "submit"}]
    assert recovery_calls(events) == 3
