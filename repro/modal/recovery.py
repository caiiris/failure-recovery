"""Tara's recovery pipeline via repro/adapters, on Modal, for a choice of dataset.

Same volumes, model snapshot and vLLM settings as repro/modal/lcb_baseline.py
(run its ::download once first; LCB must be on the volume for --dataset lcb). One
A100-80GB serves Qwen2.5-Coder-32B; the adapter runs on the same container with the
harness backend (Docker is not available inside Modal).

--dataset: lcb_post (default; 103 LeetCode problems dated after Qwen2.5-Coder-32B's release,
77 train / 26 eval), lcb (207 medium problems, 155 train / 52 eval), mbpp (Tara's 20 / 20 subset,
downloaded at prepare time), fixtures (5 smoke tasks). See repro/adapters/run.py.

Stages (in order; "all" runs every stage):
  collect   prepare task files if missing, then the generate/test/repair loop on
            train tasks + one retry pass for failed tasks, then offline grading
  fit       Tara's fit_real_model.py on the graded training collections
  evaluate  fixed_retry / one_step_voi / pomdp on the eval tasks, then summarize_real.py

  modal run --detach repro/modal/recovery.py::run --n-train 20 --n-eval 5 --out /results/recovery_lcb_post_smoke
  modal run --detach repro/modal/recovery.py::run                    # lcb_post, full
  modal run --detach repro/modal/recovery.py::run --dataset mbpp     # MBPP, 20 / 20
  modal volume get fr-results recovery_lcb_post_32b repro/experiments/YYYY-MM-DD_<name>/   # see repro/AGENTS.md

E6 (ASK on HumanEvalComm, repro/ask/HEC_SPEC.md): `e6_main` sends the locally built task files
(gzipped; repro/data/ is not in the image and has no license to be uploaded elsewhere) and runs
`evaluate` on the eval split once per human cost, with the realistic user by default. One of
--measured-priors (a local file from repro/ask/hec_priors.py, sent along and passed to evaluate
as --measured-priors) or --priors (passed to evaluate as is: "--allow-assumed-priors" or
"--fitted-model <path on the volume>") is required, so a run never falls back to Tara's default
priors silently.

  .venv/bin/python -m repro.ask.hec_priors --tasks-dir repro/data/humanevalcomm_tasks \
      --model Qwen/Qwen2.5-Coder-32B-Instruct --out <run>/fit/measured_priors.json
  modal run --detach repro/modal/recovery.py::e6_main --measured-priors <run>/fit/measured_priors.json \
      --out /results/e6_hec_realistic_32b
  modal run --detach repro/modal/recovery.py::e6_main --measured-priors ... --ask-user hint --ask-success 0.670 \
      --ask-success-source "Q9 train ask" --out /results/e6_hec_hint_32b
"""
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent.parent  # inside the container this resolves to /, unused there
MODEL = "Qwen/Qwen2.5-Coder-32B-Instruct"
PORT = 8000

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
    .add_local_dir(ROOT / "scripts", "/proj/scripts", ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "data/fixtures", "/proj/data/fixtures")
)
app = modal.App("fr-lcb-recovery", image=image)


def sh(*cmd, check=True):
    print("+", " ".join(map(str, cmd)), flush=True)
    return subprocess.run([str(c) for c in cmd], cwd="/proj", check=check).returncode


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


@app.function(gpu="A100-80GB", cpu=16, memory=65536, timeout=8 * 3600, retries=0,
              volumes={"/hf": hf_vol, "/results": res_vol})
def run(dataset: str = "lcb_post", stage: str = "all", n_train: int = 0, n_eval: int = 0, workers: int = 16,
        out: str = "", policies: str = "fixed_retry,one_step_voi,pomdp", max_repairs: int = 3):
    out_dir = Path(out or f"/results/recovery_{dataset}_32b")
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks, training, fitted = out_dir / "tasks", out_dir / "train", out_dir / "fit" / "fitted_model.json"
    for sub in ("fit", "logs"):
        (out_dir / sub).mkdir(exist_ok=True)
    adapter = [sys.executable, "-m", "repro.adapters.run"]
    model = ["--model", MODEL, "--base-url", f"http://127.0.0.1:{PORT}/v1",
             "--workers", workers, "--max-repairs", max_repairs]
    stages = ["collect", "fit", "evaluate"] if stage == "all" else stage.split(",")
    vllm = start_vllm(out_dir / "logs" / "vllm.log") if {"collect", "evaluate"} & set(stages) else None
    try:
        if "collect" in stages:
            if not tasks.exists():
                sh(*adapter, "prepare", "--dataset", dataset, "--out", tasks)
            collect = [*adapter, "collect", "--tasks-dir", tasks, "--out", training, *model, "--limit", n_train]
            sh(*collect, check=False)
            res_vol.commit()
            sh(*collect, check=False)  # retry pass: redoes only tasks that are not graded
            res_vol.commit()
        if "fit" in stages:
            if sh(*adapter, "fit", training, "--output", fitted, check=False) != 0:
                sys.exit("fit refused (see message above); not evaluating")
            res_vol.commit()
        if "evaluate" in stages:
            evals = out_dir / "eval"
            before = set(evals.glob("*")) if evals.exists() else set()
            sh(*adapter, "evaluate", "--tasks-dir", tasks, "--out", evals, *model, "--limit", n_eval,
               "--fitted-model", fitted, "--policies", *policies.split(","), check=False)
            for run_dir in sorted(set(evals.glob("*")) - before):
                sh(sys.executable, "src/summarize_real.py", run_dir, check=False)
    finally:
        if vllm:
            vllm.kill()
        res_vol.commit()


E6_TASK_FILES = ("public_tasks.jsonl", "hidden_tests.jsonl", "split_manifest.json")


@app.local_entrypoint()
def e6_main(out: str, priors: str = "", measured_priors: str = "", tasks: str = "repro/data/humanevalcomm_tasks",
            ask_user: str = "realistic",
            ask_success: float = 0.354, ask_success_source: str = "Q9 train ask_q", human_costs: str = "0.5,1.3,3,5",
            policies: str = "fixed_retry,fixed_escalation,always_ask,one_step_voi,pomdp", repeats: int = 3,
            workers: int = 16, limit: int = 0, max_repairs: int = 3, ask_rates: str = ""):
    import gzip
    if bool(priors) == bool(measured_priors):
        sys.exit("pass exactly one of --measured-priors <local file> or --priors \"<evaluate options>\"")
    files = {name: gzip.compress((Path(tasks) / name).read_bytes()) for name in E6_TASK_FILES}
    measured = Path(measured_priors).read_bytes() if measured_priors else None
    rates = Path(ask_rates).read_bytes() if ask_rates else None  # for the *_rounds policies
    e6.remote(files, priors, out, ask_user, ask_success, ask_success_source, human_costs, policies, repeats,
              workers, limit, max_repairs, measured, rates)


@app.function(gpu="A100-80GB", cpu=16, memory=65536, timeout=12 * 3600, retries=0,
              volumes={"/hf": hf_vol, "/results": res_vol})
def e6(files: dict, priors: str, out: str, ask_user: str, ask_success: float, ask_success_source: str,
       human_costs: str, policies: str, repeats: int, workers: int, limit: int, max_repairs: int,
       measured: bytes | None = None, ask_rates: bytes | None = None):
    import gzip
    import shlex
    out_dir = Path(out)
    tasks = out_dir / "tasks"
    for sub in ("tasks", "logs", "eval", "fit"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (tasks / name).write_bytes(gzip.decompress(data))
    if measured is not None:
        (out_dir / "fit" / "measured_priors.json").write_bytes(measured)
        priors = f"--measured-priors {out_dir / 'fit' / 'measured_priors.json'}"
    if ask_rates is not None:
        (out_dir / "fit" / "ask_rates.json").write_bytes(ask_rates)
        priors += f" --ask-rates {out_dir / 'fit' / 'ask_rates.json'}"
    adapter = [sys.executable, "-m", "repro.adapters.run"]
    vllm = start_vllm(out_dir / "logs" / "vllm.log")
    try:
        for cost in human_costs.split(","):
            evals = out_dir / "eval" / f"human_cost_{cost}"
            sh(*adapter, "evaluate", "--tasks-dir", tasks, "--out", evals, "--model", MODEL,
               "--base-url", f"http://127.0.0.1:{PORT}/v1", "--workers", workers, "--max-repairs", max_repairs,
               "--limit", limit, "--repeats", repeats, *shlex.split(priors),
               "--ask-user", ask_user, "--ask-success", ask_success, "--ask-success-source", ask_success_source,
               "--human-cost", cost, "--policies", *policies.split(","), check=False)
            for run_dir in sorted(evals.glob("*")):
                sh(sys.executable, "src/summarize_real.py", run_dir, check=False)
            res_vol.commit()
    finally:
        vllm.kill()
        res_vol.commit()
