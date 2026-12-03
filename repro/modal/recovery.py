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
