"""A tape of model calls and test results shared by every policy (E1, repro/E1_SPEC.md).

Every model call an episode makes is looked up by what it depends on:

    (task, repeat, kind, context, nth)

  generate   context ()                         the first attempt of this (task, repeat)
  fresh      context ()                         nth = fresh attempts already made in the episode
  repair     context (code, hint)               nth = repairs already made from this code and hint
  ask        context (code, tested)             the agent's questions and the user's answers

The first episode that needs a call makes it and writes it; every later episode that reaches
the same state reads it. So

  - policies are compared on common random numbers: two policies that take the same actions on
    a (task, repeat) see the same outcomes, and differ only from the point where they decide
    differently. Each call is still one independent draw from the model given its context, so
    every policy's own episodes are distributed as without the tape; `nth` keeps two calls an
    episode makes from the same state independent. Repeats are independent replicates;
  - a run costs the number of distinct states visited, not policies x settings x episodes;
  - a stopped run resumes without repeating a call, and a later policy can be run against the
    same tape and paid for only where it leaves the recorded states.

Visible-test results and offline grades are stored by code digest. Grades are written only by
`grade` (repro/adapters/e1.py) after the model calls of a task have stopped, and nothing in the
runner reads them.

Entries keep the response and the code, not the prompt (HumanEvalComm's text is not
redistributed); `messages_sha256` identifies the prompt.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
from pathlib import Path

CALL_FIELDS = ("code", "raw_response", "model", "requested_model", "usage", "latency_seconds", "decoding",
               "finish_reason", "response_id", "system_fingerprint")


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def slug(task_id: str) -> str:
    return re.sub(r"[^\w.-]", "_", task_id)


def call_record(call: dict) -> dict:
    record = {k: call[k] for k in CALL_FIELDS if k in call}
    if "messages" in call:
        record["messages_sha256"] = digest(json.dumps(call["messages"], sort_keys=True))
    return record


class Tape:
    def __init__(self, root: Path, stage: str):
        self.root, self.stage = Path(root), stage
        self.made, self.reused = 0, 0
        self._lock = threading.Lock()

    @staticmethod
    def key(task_id: str, repeat: int, kind: str, context: tuple, nth: int) -> str:
        return digest(json.dumps([task_id, repeat, kind, list(context), nth]))

    @staticmethod
    def seed(key: str) -> int:
        return int(key[:8], 16) & 0x7FFFFFFF

    def _read(self, path: Path):
        try:
            return json.loads(path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    def _write(self, path: Path, data: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f".{threading.get_ident()}.tmp")
        temporary.write_text(json.dumps(data))
        temporary.replace(path)

    def _count(self, made: bool) -> None:
        with self._lock:
            self.made += made
            self.reused += not made

    def call(self, task_id: str, repeat: int, kind: str, context: tuple, nth: int, make, meta: dict | None = None):
        """The entry for this call; `make(seed)` runs only if it is not on the tape. `make` returns
        the agent's call dict (kept through call_record) or, for an ask, a dict with "hint"."""
        key = self.key(task_id, repeat, kind, context, nth)
        path = self.root / "calls" / slug(task_id) / f"r{repeat}" / f"{key}.json"
        entry = self._read(path)
        if entry is None:
            result = make(self.seed(key))
            body = result if kind == "ask" else call_record(result)
            entry = {"key": key, "task_id": task_id, "repeat": repeat, "kind": kind, "context": list(context),
                     "nth": nth, "seed": self.seed(key), "stage": self.stage, "meta": meta or {}, "call": body}
            self._write(path, entry)
            self._count(True)
        else:
            self._count(False)
        return entry

    def visible(self, task_id: str, code: str, run):
        """The visible-test result of this code (deterministic per code, so shared by every episode)."""
        path = self.root / "visible" / slug(task_id) / f"{digest(code)}.json"
        result = self._read(path)
        if result is None:
            result = run()
            self._write(path, result)
        return result

    def grade(self, task_id: str, code_digest: str, run=None):
        """The offline grade of the code with this digest, or None if it has none and `run` is not given."""
        path = self.root / "grades" / slug(task_id) / f"{code_digest}.json"
        result = self._read(path)
        if result is None and run is not None:
            result = run()
            self._write(path, result)
        return result

    def calls(self, task_id: str):
        """Every call entry of a task, in a fixed order."""
        folder = self.root / "calls" / slug(task_id)
        for path in sorted(folder.glob("r*/*.json")):
            entry = self._read(path)
            if entry is not None and entry["task_id"] == task_id:  # two ids can share a folder name
                yield entry
