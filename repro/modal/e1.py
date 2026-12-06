"""E1 on Modal (repro/E1_SPEC.md, repro/adapters/e1.py): deployed functions, spawned per shard.

On a new workspace, once (CPU): `modal run repro/modal/lcb_baseline.py::download` puts the model
snapshot and LiveCodeBench on the `fr-hf-cache` volume.

  modal deploy repro/modal/e1.py --name fr-e1
  # task files and folds are built locally (HumanEvalComm's text is not in the image) and sent along
  python -m repro.adapters.e1 prepare --dataset humanevalcomm --out <run>/tasks   # or lcb_user, lcb_no_user
  # phase A: rules and probes, one call per shard of folds, then offline grading
  python repro/modal/e1.py --app fr-e1 --stage rules --tasks <run>/tasks --out /results/e1_hec \
      --shards "0 1 2,3 4" --calls-out <run>/logs/calls_rules.json
  # rates per fold from the other folds (CPU), after every rules call has finished
  python repro/modal/e1.py --app fr-e1 --stage fit --tasks <run>/tasks --out /results/e1_hec
  # phase B: planners, each fold with its own rates
  python repro/modal/e1.py --app fr-e1 --stage plan --tasks <run>/tasks --out /results/e1_hec \
      --shards "0 1 2,3 4" --args "--give-up 0 25 50 --human-costs 1.3"
  python repro/modal/e1.py --app fr-e1 --stage export --tasks <run>/tasks --out /results/e1_hec
  modal volume get fr-results e1_hec/episodes.jsonl.gz <run>/eval/
  modal app stop -y fr-e1

Each shard has its own GPU and vLLM server. Shards hold different folds, so different tasks, so
they never write the same tape entry. A stage that stopped (credits, a crash) is resumed by
spawning it again: finished calls are on the tape and finished episodes are skipped. The volume
is committed every few minutes while a stage runs, so a killed container loses little.
Call status: modal.FunctionCall.from_id(<id>).get(timeout=1).
"""
import argparse
import gzip
import json
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent.parent  # inside the container this resolves to /, unused there
MODEL = "Qwen/Qwen2.5-Coder-32B-Instruct"
PORT = 8000
TASK_FILES = ("public_tasks.jsonl", "hidden_tests.jsonl", "split_manifest.json", "folds.json")
MODEL_STAGES = ("rules", "plan")
COMMIT_SECONDS = 300

hf_vol = modal.Volume.from_name("fr-hf-cache", create_if_missing=True)
res_vol = modal.Volume.from_name("fr-results", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl")
    .uv_pip_install("vllm==0.34.0", "numpy", "scipy", "pandas", "datasets", "huggingface-hub",
                    "openai", "requests", "tqdm", "pyyaml", "matplotlib", "pytest")
    .env({"HF_HOME": "/hf", "HF_HUB_OFFLINE": "1"})
    .add_local_dir(ROOT / "repro", "/proj/repro", ignore=["data", "experiments", "**/__pycache__"])
    .add_local_dir(ROOT / "src", "/proj/src", ignore=["**/__pycache__"])
)
app = modal.App("fr-e1", image=image)


def start_vllm(log_path: Path) -> subprocess.Popen:
    import urllib.request
    log = open(log_path, "a")
    proc = subprocess.Popen(["vllm", "serve", MODEL, "--host", "127.0.0.1", "--port", str(PORT),
                             "--tensor-parallel-size", "1", "--max-model-len", "16384",
                             "--gpu-memory-utilization", "0.95", "--dtype", "bfloat16"],
                            stdout=log, stderr=subprocess.STDOUT)
    for i in range(120):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5)
            print(f"vllm up after {i * 10}s", flush=True)
            return proc
        except Exception:
            if proc.poll() is not None:
                sys.exit("vllm died; see " + str(log_path))
            time.sleep(10)
    proc.kill()
    sys.exit("vllm not up after 20 min")


def run_stage(files: dict, out: str, stage: str, argv: list, shard: str) -> int:
    out_dir = Path(out)
    tasks = out_dir / "tasks"
    for sub in ("tasks", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (tasks / name).write_bytes(gzip.decompress(data))
    stop = threading.Event()

    def commit_loop():
        while not stop.wait(COMMIT_SECONDS):
            res_vol.commit()

    threading.Thread(target=commit_loop, daemon=True).start()
    vllm = start_vllm(out_dir / "logs" / f"vllm_{stage}_{shard}.log") if stage in MODEL_STAGES else None
    command = [sys.executable, "-m", "repro.adapters.e1", stage, "--tasks-dir", str(tasks), "--out", str(out_dir / "e1")]
    if stage in MODEL_STAGES:
        command += ["--model", MODEL, "--base-url", f"http://127.0.0.1:{PORT}/v1"]
    command += [str(a) for a in argv]
    print("+", " ".join(command), flush=True)
    try:
        return subprocess.run(command, cwd="/proj").returncode
    finally:
        stop.set()
        if vllm:
            vllm.kill()
        res_vol.commit()


@app.function(gpu="A100-80GB", cpu=16, memory=65536, timeout=12 * 3600, retries=0,
              volumes={"/hf": hf_vol, "/results": res_vol})
def gpu_stage(files: dict, out: str, stage: str, argv: list, shard: str = "all") -> int:
    return run_stage(files, out, stage, argv, shard)


@app.function(cpu=16, memory=32768, timeout=6 * 3600, retries=0, volumes={"/hf": hf_vol, "/results": res_vol})
def cpu_stage(files: dict, out: str, stage: str, argv: list, shard: str = "all") -> int:
    return run_stage(files, out, stage, argv, shard)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--app", required=True, help="name the app was deployed under")
    ap.add_argument("--stage", required=True, choices=["rules", "grade", "fit", "plan", "export"])
    ap.add_argument("--tasks", type=Path, required=True, help="local folder from `e1 prepare`")
    ap.add_argument("--out", required=True, help="output folder on the volume, e.g. /results/e1_hec")
    ap.add_argument("--shards", default="", help='folds per call, e.g. "0 1,2 3,4" for three calls (default: one call, all folds)')
    ap.add_argument("--args", default="", help="further arguments for the stage, e.g. \"--repeats 3 --workers 32\"")
    ap.add_argument("--calls-out", type=Path, default=None, help="write the call ids here (JSON)")
    args = ap.parse_args()
    files = {name: gzip.compress((args.tasks / name).read_bytes()) for name in TASK_FILES}
    function = modal.Function.from_name(args.app, "gpu_stage" if args.stage in MODEL_STAGES else "cpu_stage")
    shards = [s.split() for s in args.shards.split(",") if s.strip()] if args.stage in MODEL_STAGES else []
    calls = {}
    for folds in shards or [None]:
        argv = shlex.split(args.args) + (["--folds", *folds] if folds else [])
        name = "-".join(folds) if folds else "all"
        call = function.spawn(files, args.out, args.stage, argv, name)
        calls[name] = {"call_id": call.object_id, "argv": argv}
        print(f"{args.stage} folds {name}: {call.object_id}")
    if args.calls_out:
        args.calls_out.parent.mkdir(parents=True, exist_ok=True)
        args.calls_out.write_text(json.dumps({"app": args.app, "stage": args.stage, "out": args.out, "calls": calls},
                                             indent=1) + "\n")


if __name__ == "__main__":
    main()
