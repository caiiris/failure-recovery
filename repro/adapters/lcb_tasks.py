"""LiveCodeBench problems as task files for Tara's recovery pipeline (src/).

Her pipeline reads three files: public tasks, withheld tests, and a frozen split
manifest. Tests are stored one per line as references such as

    lcb_test('3141', 'public', 0)

and resolved against the pinned LCB snapshot at run time by `LCBTests`. The raw
hidden tests of LCB-medium are ~100 MB (86 problems exceed 1 MB), above the
Docker runner's 4 MB job limit, so they are not copied into the files. The split
manifest stores a fingerprint of the resolved tests; runners refuse a mismatch.

Selections (SELECTIONS): "lcb" = the baseline's 207 medium problems; "lcb_post" = all
LeetCode problems dated after Qwen2.5-Coder-32B's release (103), to limit contamination.

Hidden tests = the first MAX_PRIVATE_TESTS (12) private tests, as in the baseline's Y.
Split = the paper's split_one_generator (75% train, seed 42), so the eval tasks are
the baseline's held-out cohort.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from repro.baselines.heuristics import paper_split
from repro.paper_code.lcb_harness import (
    CACHED_LCB, MAX_PRIVATE_TESTS, build_prompt, decode_private_tests, load_lcb,
)

LCB_REVISION = CACHED_LCB.parent.name
QWEN25_CODER_32B_RELEASE = "2024-11-12"
SELECTIONS = {
    "lcb": {"difficulty": "medium", "released_after": None},
    "lcb_post": {"difficulty": "all", "released_after": QWEN25_CODER_32B_RELEASE},
}
PUBLIC_FILE, HIDDEN_FILE, MANIFEST_FILE = "public_tasks.jsonl", "hidden_tests.jsonl", "split_manifest.json"
_REF = re.compile(r"lcb_test\('([\w-]+)', '(public|private)', (\d+)\)")


def ref_line(qid: str, kind: str, index: int) -> str:
    if not re.fullmatch(r"[\w-]+", qid) or kind not in ("public", "private"):
        raise ValueError(f"bad test reference {qid!r} {kind!r}")
    return f"lcb_test('{qid}', '{kind}', {index})"


def method_name(starter_code: str) -> str | None:
    """Same rule as the paper's run_solution_functional."""
    m = re.search(r"def\s+(\w+)\s*\(\s*self", starter_code or "")
    return m.group(1) if m else None


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select_problems(difficulty: str = "medium", released_after: str | None = None) -> list[dict]:
    """LeetCode problems of releases v1-v6; released_after keeps contest dates strictly after it."""
    problems = load_lcb(difficulty, "leetcode", "all")
    if released_after:
        problems = [p for p in problems if p["contest_date"][:10] > released_after]
    return problems


def benchmark_name(difficulty: str, released_after: str | None) -> str:
    return f"livecodebench_leetcode_{difficulty}_v1-v6" + (f"_after_{released_after}" if released_after else "")


class LCBTests:
    """Starter code, public tests and hidden tests per LCB problem."""

    def __init__(self, problems: list[dict]):
        self.problems = {}
        for inst in problems:
            self.problems[str(inst["question_id"])] = {
                "starter_code": inst.get("starter_code", "") or "",
                "public": json.loads(inst.get("public_test_cases") or "[]"),
                "private": decode_private_tests(inst.get("private_test_cases", "") or "")[:MAX_PRIVATE_TESTS],
            }

    @classmethod
    def load(cls, difficulty: str = "medium", released_after: str | None = None) -> "LCBTests":
        return cls(select_problems(difficulty, released_after))

    def resolve(self, line: str) -> tuple[str, str, int, dict, str]:
        """(question_id, kind, index, test case, starter code) for one reference line."""
        m = _REF.fullmatch(line.strip())
        if not m:
            raise KeyError(f"not an lcb_test reference: {line[:80]!r}")
        qid, kind, index = m.group(1), m.group(2), int(m.group(3))
        problem = self.problems[qid]
        return qid, kind, index, problem[kind][index], problem["starter_code"]

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(self.problems, sort_keys=True).encode()).hexdigest()


def write_task_files(out_dir: Path, difficulty: str = "medium", released_after: str | None = None) -> dict:
    """Write public tasks, hidden test references and the frozen split manifest."""
    problems = select_problems(difficulty, released_after)
    benchmark = benchmark_name(difficulty, released_after)
    tests = LCBTests(problems)
    by_id = {str(inst["question_id"]): inst for inst in problems}
    train_ids, eval_ids = paper_split(sorted(by_id))
    train = set(train_ids)
    public, hidden = [], []
    for qid in sorted(by_id):
        inst, case = by_id[qid], tests.problems[qid]
        entry = method_name(case["starter_code"])
        if not entry or not case["public"] or not case["private"]:
            raise ValueError(f"{qid}: needs a starter method, public tests and hidden tests")
        if any(t.get("testtype") != "functional" for t in case["public"] + case["private"]):
            raise ValueError(f"{qid}: only functional (LeetCode) tests are supported")
        public.append({
            "task_id": qid, "prompt": build_prompt(inst), "entry_point": entry,
            "visible_tests": [ref_line(qid, "public", i) for i in range(len(case["public"]))],
            "split": "train" if qid in train else "eval", "benchmark": benchmark,
            "source": f"livecodebench/code_generation_lite@{LCB_REVISION}",
        })
        hidden.append({"task_id": qid, "hidden_tests": "\n".join(
            ref_line(qid, "private", i) for i in range(len(case["private"])))})
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in ((PUBLIC_FILE, public), (HIDDEN_FILE, hidden)):
        (out_dir / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    manifest = {
        "benchmark": benchmark,
        "source": f"livecodebench/code_generation_lite@{LCB_REVISION}, leetcode {difficulty}, releases v1-v6"
                  + (f", contest date after {released_after}" if released_after else ""),
        "lcb_selection": {"difficulty": difficulty, "released_after": released_after},
        "license": "LiveCodeBench code_generation_lite; see its Hugging Face dataset card for terms",
        "train_task_ids": sorted(train_ids), "eval_task_ids": sorted(eval_ids),
        "public_sha256": sha256_file(out_dir / PUBLIC_FILE),
        "hidden_sha256": sha256_file(out_dir / HIDDEN_FILE),
        "lcb_tests_sha256": tests.fingerprint(),
        "hidden_tests_rule": f"first {MAX_PRIVATE_TESTS} private tests (baseline Y)",
        "split_rule": "repro.baselines.heuristics.paper_split: sorted ids, random.Random(42).shuffle, first 75% train",
        "notes": "Test lines are lcb_test(...) references resolved by repro.adapters.lcb_tasks.LCBTests.",
    }
    (out_dir / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
