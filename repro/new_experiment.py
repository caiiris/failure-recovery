"""Create or audit run folders under repro/experiments/ (rules: repro/BEST_PRACTICES.md).

  .venv/bin/python -m repro.new_experiment --id R3 --slug lcb_post_32b --component recovery \\
      --owner iris --question "Do the fitted controllers beat fixed retry on the 26 held-out problems?"
  .venv/bin/python -m repro.new_experiment --check        # audit every run folder

Creating a folder records the date, git commit, branch, uncommitted changes (saved as
code.diff) and package versions in config.json, and writes a results.md template.
Fill in the rest of config.json and results.md yourself.
"""
import argparse
import datetime
import importlib.metadata
import json
import platform
import re
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "repro/experiments"
NAME = re.compile(r"^(\d{4}-\d{2}-\d{2})_([A-Z]+\d+)_([a-z0-9_]+)$")
COMPONENTS = ("environment", "baseline", "recovery", "pomdp", "analysis", "ask")
STATUSES = ("running", "smoke", "pilot", "final", "invalid", "superseded")
REQUIRED = ("id", "title", "date", "owner", "component", "status", "question", "checks",
            "git", "command", "model", "hyperparameters", "data", "outputs", "log_entry")
PACKAGES = ("numpy", "scipy", "openai", "datasets", "matplotlib", "vllm", "torch", "modal", "wandb")
MAX_FILE_MB = 50
FORBIDDEN = [
    (re.compile(r"/Users/[^/\s\"']+/|/home/[^/\s\"']+/"), "absolute home-directory path"),
    (re.compile(r"sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{30,}|ghp_[A-Za-z0-9]{30,}"), "API token"),
]
TEXT_SUFFIXES = {".json", ".jsonl", ".md", ".log", ".txt", ".csv", ".py", ".sh", ".yaml", ".yml"}

RESULTS_TEMPLATE = """# {id}: {title}

| | |
|---|---|
| Date | {date} |
| Owner | {owner} |
| Component | {component} |
| Status | {status} |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread ?, entry "{date} ..." |
| Code | `{commit}`{dirty} |

## What and why

{question}

What it checks: (which claim, number or pipeline step this run tests, and what result
would count as a failure)

## Setup

Model, data, split and hyperparameters are in `config.json`. Differences from the
shared setup in `repro/PROJECT_PLAN.md`: (none / list)

## Command

Run from the repository root:

```bash
(exact commands, in order)
```

## Results

(Numbers with n and confidence intervals. Each number names the file it comes from.)

## Checks

(Sanity checks run and their outcome: record counts, regrade differences, comparison
with an earlier run or the paper.)

## Caveats

(Anything that limits what this run shows.)

## Files

| Path | What |
|---|---|
| `config.json` | setup and hyperparameters |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|
"""


def git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def versions():
    out = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return out


def create(args):
    date = args.date or datetime.date.today().isoformat()
    folder = EXPERIMENTS / f"{date}_{args.id}_{args.slug}"
    if not NAME.match(folder.name):
        sys.exit(f"bad folder name {folder.name}: want YYYY-MM-DD_<ID like R3>_<lowercase_slug>")
    if folder.exists():
        sys.exit(f"{folder} exists; a new run gets a new folder")
    taken = [p.name for p in EXPERIMENTS.glob(f"*_{args.id}_*")]
    if taken:
        sys.exit(f"run id {args.id} already used by {taken[0]}")
    folder.mkdir(parents=True)
    diff = git("diff", "HEAD")
    untracked = git("ls-files", "--others", "--exclude-standard", "--", "repro", "src", "scripts")
    dirty = bool(diff.strip() or untracked.strip())
    if dirty:
        (folder / "code.diff").write_text(diff + ("\n# untracked files:\n" + untracked if untracked else ""))
    config = {
        "id": args.id,
        "title": args.title or args.slug.replace("_", " "),
        "date": date,
        "owner": args.owner,
        "component": args.component,
        "status": "running",
        "question": args.question,
        "checks": "",
        "git": {"commit": git("rev-parse", "--short", "HEAD").strip(),
                "branch": git("rev-parse", "--abbrev-ref", "HEAD").strip(),
                "dirty": dirty, "diff_file": "code.diff" if dirty else None},
        "command": [],
        "model": {"name": "", "snapshot": "", "serving": ""},
        "hyperparameters": {},
        "data": {"dataset": "", "selection": "", "n_problems": None, "split": "",
                 "split_manifest_sha256": ""},
        "outputs": {},
        "compute": {"where": "", "hardware": "", "host": socket.gethostname()},
        "environment": versions(),
        "log_entry": "",
        "supersedes": None,
        "superseded_by": None,
    }
    (folder / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (folder / "results.md").write_text(RESULTS_TEMPLATE.format(
        id=args.id, title=config["title"], date=date, owner=args.owner, component=args.component,
        status="running", question=args.question or "(2-4 sentences: what this run is and why)",
        commit=config["git"]["commit"], dirty=" plus uncommitted changes in `code.diff`" if dirty else ""))
    print(f"created {folder.relative_to(ROOT)}")
    if dirty:
        print("warning: uncommitted code; saved to code.diff. Commit before a final run.")


def check_folder(folder):
    problems = []
    m = NAME.match(folder.name)
    if not m:
        return [f"{folder.name}: name is not YYYY-MM-DD_<ID>_<slug>"]
    for required in ("results.md", "config.json"):
        if not (folder / required).exists():
            problems.append(f"{folder.name}: missing {required}")
    if (folder / "config.json").exists():
        try:
            config = json.loads((folder / "config.json").read_text())
        except json.JSONDecodeError as e:
            return problems + [f"{folder.name}: config.json is not valid JSON ({e})"]
        missing = [k for k in REQUIRED if k not in config]
        if missing:
            problems.append(f"{folder.name}: config.json missing {missing}")
        if config.get("id") != m.group(2) or config.get("date") != m.group(1):
            problems.append(f"{folder.name}: config.json id/date do not match the folder name")
        if config.get("component") not in COMPONENTS:
            problems.append(f"{folder.name}: component {config.get('component')!r} not in {COMPONENTS}")
        if config.get("status") not in STATUSES:
            problems.append(f"{folder.name}: status {config.get('status')!r} not in {STATUSES}")
        if config.get("status") == "final" and config.get("git", {}).get("dirty"):
            problems.append(f"{folder.name}: final run with uncommitted code")
        if config.get("status") == "superseded" and not config.get("superseded_by"):
            problems.append(f"{folder.name}: superseded but superseded_by is empty")
    for path in folder.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(EXPERIMENTS)
        if path.stat().st_size > MAX_FILE_MB * 2**20:
            problems.append(f"{rel}: larger than {MAX_FILE_MB} MB")
        if path.suffix in TEXT_SUFFIXES or path.name.endswith(".log"):
            text = path.read_text(errors="ignore")
            for pattern, what in FORBIDDEN:
                if pattern.search(text):
                    problems.append(f"{rel}: contains {what}")
    return problems


def check():
    folders = sorted(p for p in EXPERIMENTS.iterdir() if p.is_dir() and not p.name.startswith((".", "_")))
    problems = [p for f in folders for p in check_folder(f)]
    ids = [NAME.match(f.name).group(2) for f in folders if NAME.match(f.name)]
    problems += [f"run id {i} used by more than one folder" for i in sorted({i for i in ids if ids.count(i) > 1})]
    return folders, problems


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true", help="audit every run folder and exit")
    p.add_argument("--id", help="run id: component letter + number, e.g. R3 (see BEST_PRACTICES.md)")
    p.add_argument("--slug", help="short lowercase name, e.g. lcb_post_32b")
    p.add_argument("--component", choices=COMPONENTS)
    p.add_argument("--owner")
    p.add_argument("--title", default="")
    p.add_argument("--question", default="")
    p.add_argument("--date", default="", help="default: today")
    args = p.parse_args()
    if args.check:
        folders, problems = check()
        print("\n".join(problems) or f"{len(folders)} run folders ok")
        sys.exit(1 if problems else 0)
    if not (args.id and args.slug and args.component and args.owner):
        p.error("--id, --slug, --component and --owner are required")
    create(args)


if __name__ == "__main__":
    main()
