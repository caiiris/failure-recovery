"""LCB-medium baseline on Modal: same pipeline as the FarmShare job (repro/run/lcb_pipeline.sh).

Volumes: fr-hf-cache (HF_HOME: model weights + LCB), fr-results (run outputs).
If a Modal secret named `wandb` (WANDB_API_KEY) exists, the run logs to wandb project
"failure-recovery"; otherwise it runs without wandb.

  modal run repro/modal/lcb_baseline.py::download          # CPU only, once
  modal run --detach repro/modal/lcb_baseline.py::run      # 1x A100-80GB, 207 problems
  modal run --detach repro/modal/lcb_baseline.py::run --n 103 --difficulty all \
      --released-after 2024-11-12 --out /results/lcb_post_32b_modal   # post-release LeetCode set
  modal run --detach repro/modal/lcb_baseline.py::run --n 235 --difficulty all \
      --lcb-version v2 --out /results/lcb_v2_32b_modal   # S*'s LCB v2, LeetCode only
  modal volume get fr-results lcb_medium_32b_modal repro/experiments/YYYY-MM-DD_<name>/   # see repro/AGENTS.md
"""
import os
import subprocess
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent.parent  # inside the container this resolves to /, unused there
MODEL = "Qwen/Qwen2.5-Coder-32B-Instruct"
MODEL_REVISION = "381fc969f78efac66bc87ff7ddeadb7e73c218a7"  # same snapshot as FarmShare
LCB_REVISION = "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"    # paper's CACHED_LCB snapshot

hf_vol = modal.Volume.from_name("fr-hf-cache", create_if_missing=True)
res_vol = modal.Volume.from_name("fr-results", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl")
    .uv_pip_install("vllm==0.34.0", "numpy", "scipy", "pandas", "datasets", "huggingface-hub",
                    "openai", "requests", "tqdm", "pyyaml", "matplotlib", "pytest", "wandb")
    .env({"HF_HOME": "/hf"})
    .add_local_dir(ROOT / "repro", "/proj/repro", ignore=["data", "**/__pycache__"])
)
app = modal.App("fr-lcb-baseline", image=image)


def wandb_secrets() -> list:
    try:
        s = modal.Secret.from_name("wandb")
        s.hydrate()
        return [s]
    except Exception:
        return []


@app.function(volumes={"/hf": hf_vol}, cpu=4, memory=8192, timeout=3 * 3600, retries=0)
def download():
    from huggingface_hub import snapshot_download
    path = snapshot_download(MODEL, revision=MODEL_REVISION)
    snapshot_download(MODEL)  # writes refs/main so offline lookup by name works
    lcb = snapshot_download("livecodebench/code_generation_lite", repo_type="dataset",
                            revision=LCB_REVISION, allow_patterns=["test*.jsonl"])
    hf_vol.commit()
    print("model", path)
    print("lcb", lcb, sorted(os.listdir(lcb)))
    print(subprocess.run(["du", "-sh", "/hf"], capture_output=True, text=True).stdout)


@app.function(gpu="A100-80GB", cpu=8, memory=32768, timeout=2 * 3600, retries=0,
              volumes={"/hf": hf_vol, "/results": res_vol},
              secrets=wandb_secrets())
def run(n: int = 207, key: str = "qwen25_32b", out: str = "/results/lcb_medium_32b_modal",
        difficulty: str = "medium", released_after: str = "", lcb_version: str = "all"):
    env = {**os.environ, "MODEL": MODEL, "KEY": key, "N": str(n), "TP": "1", "OUT": out,
           "PORT": "8000", "HF_HUB_OFFLINE": "1", "WORKERS": "16", "GPU_UTIL": "0.95",
           "DIFFICULTY": difficulty, "RELEASED_AFTER": released_after, "LCB_VERSION": lcb_version}
    if os.environ.get("WANDB_API_KEY"):
        env.update(WANDB_PROJECT="failure-recovery", WANDB_NAME=f"{key}-n{n}-modal-a100")
    else:
        print("no wandb secret; running without wandb")
    try:
        subprocess.run(["bash", "repro/run/lcb_pipeline.sh"], cwd="/proj", env=env, check=True)
    finally:
        res_vol.commit()


@app.function(cpu=1, memory=2048, timeout=600, retries=0, secrets=wandb_secrets())
def summary(gen_dir: str, run_id: str, note: str = ""):
    """Re-attach local results (mounted from repro/) to an existing wandb run, e.g. after a regrade:
    modal run repro/modal/lcb_baseline.py::summary --gen-dir repro/experiments/<run>/qwen25_32b --run-id <id>"""
    if not os.environ.get("WANDB_API_KEY"):
        raise SystemExit("no wandb secret")
    env = {**os.environ, "WANDB_PROJECT": "failure-recovery", "WANDB_RUN_ID": run_id, "SUMMARY_NOTE": note}
    subprocess.run(["python", "-m", "repro.run.wandb_summary", f"/proj/{gen_dir}"], cwd="/proj", env=env, check=True)
