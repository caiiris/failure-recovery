"""Measured GPU usage of finished Modal runs, from their vLLM server logs.

vLLM prints a throughput line every 10 s while it has work and one access-log line per request.
From those: requests served, prompt and generated tokens, the serving window (first to last
throughput line) and the startup time before it (first log line to first throughput line).

    .venv/bin/python -m repro.analysis.vllm_usage repro/experiments/*/logs/vllm*.log --out usage.json
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

THROUGHPUT = re.compile(
    r"INFO (\d\d-\d\d \d\d:\d\d:\d\d).*Avg prompt throughput: ([\d.]+) tokens/s, "
    r"Avg generation throughput: ([\d.]+) tokens/s, Running: (\d+) reqs"
)
STAMP = re.compile(r"(?:INFO|WARNING|ERROR|DEBUG) (\d\d-\d\d \d\d:\d\d:\d\d)|^[IWE](\d\d)(\d\d) (\d\d:\d\d:\d\d)")
REQUEST = re.compile(r'"POST /v1/(?:chat/)?completions HTTP/1\.1" 200')
INTERVAL = 10.0


def _time(text: str) -> datetime:
    return datetime.strptime(f"2026-{text}", "%Y-%m-%d %H:%M:%S")


def parse(path: Path) -> dict:
    first = None
    samples = []
    requests = 0
    for line in path.read_text(errors="replace").splitlines():
        if first is None and (m := STAMP.search(line)):
            first = _time(m.group(1) if m.group(1) else f"{m.group(2)}-{m.group(3)} {m.group(4)}")
        if REQUEST.search(line):
            requests += 1
        if m := THROUGHPUT.search(line):
            samples.append((_time(m.group(1)), float(m.group(2)), float(m.group(3)), int(m.group(4))))
    if not samples:
        return {"log": str(path), "requests": requests, "samples": 0}
    prompt = sum(p * INTERVAL for _, p, _, _ in samples)
    generated = sum(g * INTERVAL for _, _, g, _ in samples)
    serving = (samples[-1][0] - samples[0][0]).total_seconds() + INTERVAL
    startup = (samples[0][0] - first).total_seconds() if first else None
    return {
        "log": str(path),
        "requests": requests,
        "samples": len(samples),
        "prompt_tokens": round(prompt),
        "generated_tokens": round(generated),
        "serving_seconds": serving,
        "startup_seconds": startup,
        "seconds_per_request": serving / requests if requests else None,
        "generated_per_request": generated / requests if requests else None,
        "prompt_per_request": prompt / requests if requests else None,
        "max_running": max(r for *_, r in samples),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    rows = [parse(p) for p in args.logs]
    for r in rows:
        if r.get("samples"):
            print(f"{r['log']}: {r['requests']} req, {r['serving_seconds'] / 60:.1f} min serving, "
                  f"startup {r['startup_seconds']:.0f} s, {r['seconds_per_request']:.2f} s/req, "
                  f"{r['generated_per_request']:.0f} gen tok/req, {r['prompt_per_request']:.0f} prompt tok/req, "
                  f"max running {r['max_running']}")
        else:
            print(f"{r['log']}: no throughput lines ({r['requests']} req)")
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
