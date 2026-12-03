These five **original smoke tasks are not HumanEval**. They check the harness and provide three held-out smoke problems. They are too small and easy for claims about real benchmark performance. The hidden file is an offline grading input; never put it into a model prompt or controller state.

`public_tasks.jsonl` contains `task_id`, `prompt`, `entry_point`, a nonempty list of `visible_tests`, `split` (`train` or `eval`), and `benchmark`. Optional `human_hint` and `distractor_hint` are author-written public-spec hints for simulated assistance. Reliability selects between these hints; it is not an oracle diagnosis of correctness. A hint can help even if the code was already correct, or fail to help even when its advice is sound.

`hidden_tests.jsonl` contains only `task_id` and a Python `hidden_tests` string. Load it only after submission. Both visible and hidden tests execute only through the Docker sandbox.

`split_manifest.json` fixes disjoint problem IDs and records benchmark, source, and license. Freeze the split, controller assumptions, decoding settings, budgets, and cost weights before evaluation. Do not tune on eval results. The public loader rejects extra fields such as `test` and `canonical_solution` to catch accidental leakage.

For actual HumanEval, obtain the official local JSONL or gzip file from the [HumanEval repository](https://github.com/openai/human-eval), record its revision/hash, and retain its [MIT license](https://github.com/openai/human-eval/blob/master/LICENSE) with redistributed data. Do not use its upstream host executor. Write visible tests and hints using only public problem statements and examples, **before inspecting hidden tests or canonical solutions**. HumanEval is a public, old benchmark and may appear in model pretraining; held-out project splits do not eliminate that contamination risk.

Create a visible JSONL, for example:

```json
{"task_id":"HumanEval/0","visible_tests":["assert has_close_elements([1.0, 1.1], 0.2) is True"],"human_hint":"Check every relevant pair of distinct positions.","distractor_hint":"Only compare the first and last items."}
```

The split manifest has the same schema as the smoke manifest, but a benchmark name such as `HumanEval_local`, an exact source URL/revision, `license: "MIT; OpenAI (retain upstream LICENSE)"`, and your frozen train/eval task IDs. Use enough training problems to calibrate assumptions and multiple independent held-out evaluation problems.

```bash
python scripts/prepare_humaneval.py --input /path/HumanEval.jsonl.gz \
  --visible /path/researcher_visible_tests.jsonl \
  --split-manifest /path/frozen_split.json \
  --output-dir data/local/humaneval
```

The converter copies the public prompt and signature, discards canonical solutions, and stores official grading tests only in the separate hidden file. A JSON schema cannot prove that a researcher wrote visible tests independently; record that provenance in your experiment notes. This is a debugging evaluation using visible feedback, not the official one-shot HumanEval pass@k protocol.
