"""Tara's QwenAgent for a local OpenAI-compatible server (vLLM, Ollama).

LocalQwenAgent keeps her prompts (used for her datasets: MBPP, HumanEval, fixtures).
LCBAgent switches to LCB prompts: generate_solution sends the paper's build_prompt as
a single user message (the task's `prompt` field), exactly as the baseline's
candidates are generated; repair_solution follows the layout of the paper's
Reflexion prompt (iter/refine.py) with the runner's public-test feedback in place of
pass counts. Code is pulled out with the paper's extract_code, as in the baseline.
"""
from __future__ import annotations

import uuid

from repro.adapters import SRC  # noqa: F401  (puts src/ on sys.path)
from qwen_agent import QwenAgent
from repro.paper_code.lcb_harness import extract_code

REPAIR_PROMPT = """\
Your previous attempt at this programming problem failed the public example tests.

## Problem
{problem}

## Your previous code
```python
{code}
```

## Test feedback
{feedback}
{hint}
Fix the code. Output ONLY a complete `class Solution:` definition in a single \
```python``` code block, with the method exactly as declared in the starter code."""


class LocalQwenAgent(QwenAgent):
    def complete(self, messages, seed=None, max_tokens=None):
        call = super().complete(messages, seed=seed, max_tokens=max_tokens)
        # Ollama reuses short ids (chatcmpl-123); fit_real_model treats a reused id as a duplicated call.
        call["provider_response_id"] = call["response_id"]
        call["response_id"] = f"{call['response_id']}-{uuid.uuid4().hex[:12]}"
        return call


class LCBAgent(LocalQwenAgent):
    def complete(self, messages, seed=None, max_tokens=None):
        call = super().complete(messages, seed=seed, max_tokens=max_tokens)
        call["code"] = extract_code(call["raw_response"])
        return call

    def generate_solution(self, problem, seed=None):
        return self.complete([{"role": "user", "content": problem["prompt"]}], seed=seed)

    def repair_solution(self, problem, code, visible_feedback, seed=None):
        hint = visible_feedback.get("simulated_human_hint") or ""
        prompt = REPAIR_PROMPT.format(
            problem=problem["prompt"], code=code,
            feedback=visible_feedback["visible_test_result"]["feedback"],
            hint=f"\n## Hint from the user\n{hint}\n" if hint else "")
        return self.complete([{"role": "user", "content": prompt}], seed=seed)
