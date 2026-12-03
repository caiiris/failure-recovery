"""Convert a locally obtained HumanEval JSONL into separate public/hidden files.

Supply visible tests you wrote from the PUBLIC specification, plus a frozen
problem-level split. This script never runs benchmark code or copies reference
solutions. It downloads nothing. See data/fixtures/README.md for the schemas.
"""

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benchmark import load_public_tasks, read_jsonl, validate_split_manifest


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def convert(source_path, visible_path, manifest_path, output_dir):
    visible = {row["task_id"]: row for row in read_jsonl(visible_path)}
    manifest = json.loads(Path(manifest_path).read_text())
    selected = manifest["train_task_ids"] + manifest["eval_task_ids"]
    if len(selected) != len(set(selected)):
        raise ValueError("Training/evaluation task IDs must be unique and disjoint.")
    opener = gzip.open if str(source_path).endswith(".gz") else open
    with opener(source_path, "rt", encoding="utf-8") as file:
        raw_tasks = [json.loads(line) for line in file if line.strip()]
    ids = [row["task_id"] for row in raw_tasks]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate source task IDs.")
    source = {row["task_id"]: row for row in raw_tasks}
    public, hidden = [], []
    for task_id in selected:
        task = source[task_id]
        own_tests = visible[task_id]
        if set(own_tests) - {"task_id", "visible_tests", "human_hint", "distractor_hint"}:
            raise ValueError("Visible file contains unexpected fields; never copy canonical solutions or hidden tests.")
        public.append({"task_id":task_id, "prompt":task["prompt"],
                       "entry_point":task["entry_point"],
                       "visible_tests":own_tests["visible_tests"],
                       "split":"train" if task_id in manifest["train_task_ids"] else "eval",
                       "benchmark":manifest["benchmark"], "source":manifest["source"],
                       **{key: own_tests[key] for key in ("human_hint", "distractor_hint") if key in own_tests}})
        # HumanEval defines check(candidate); call it on the required function.
        hidden.append({"task_id":task_id,
                       "hidden_tests":task["test"] + "\ncheck(" + task["entry_point"] + ")\n"})
    validate_split_manifest(public, manifest_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    (output/"public_tasks.jsonl").write_text("".join(json.dumps(row)+"\n" for row in public))
    load_public_tasks(output/"public_tasks.jsonl")
    (output/"hidden_tests.jsonl").write_text("".join(json.dumps(row)+"\n" for row in hidden))
    manifest["input_sha256"] = file_hash(source_path)
    manifest["visible_sha256"] = file_hash(visible_path)
    manifest["split_sha256"] = file_hash(manifest_path)
    manifest["conversion_note"] = "Separate public tests supplied by researcher; canonical_solution discarded; source test used only for final grading."
    (output/"split_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    return len(public)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Local official HumanEval.jsonl or .jsonl.gz")
    parser.add_argument("--visible", required=True, help="Your public-spec-only visible tests JSONL")
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument("--output-dir", required=True, help="A new directory, preferably below ignored data/local/")
    args = parser.parse_args()
    try:
        count = convert(args.input, args.visible, args.split_manifest, args.output_dir)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, f"Conversion failed: {error}\n")
    print(f"Prepared {count} tasks; no code was executed. Keep hidden_tests.jsonl private.")


if __name__ == "__main__":
    main()
