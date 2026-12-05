"""ASK experiments on Modal with Qwen2.5-Coder-32B (vLLM), which also plays the simulated
user / evaluator.

  run    hint pilot (repro/ask/hint_pilot.py): repairs F1's failed first attempts on the
         post-release problems under each condition.
  comm   HumanEvalComm protocol (repro/ask/humanevalcomm.py) on HumanEval, HumanEvalComm and
         the post-release LCB problems (original and with words removed).
  hec    Q8 (repro/ask/hec_pilot.py, spec repro/ask/HEC_SPEC.md): Tara's agent on the
         HumanEvalComm train split, repair with / without the simulated user's answer.
         Task files are built locally (`repro.adapters.run prepare --dataset humanevalcomm`)
         and sent gzipped by the local entrypoint.

Same volumes, model snapshot and vLLM settings as repro/modal/recovery.py. The pool file
is built locally (`hint_pilot pool`); the local entrypoint sends its contents, since the
image leaves out repro/experiments/.

  modal run --detach repro/modal/ask_pilot.py \\
      --pool repro/experiments/2026-12-02_Q1_hint_pilot_smoke_7b/eval/pool.jsonl --out /results/ask_hint_pilot_32b
  modal run --detach repro/modal/ask_pilot.py::comm_main --out /results/ask_hec_32b
  modal run --detach repro/modal/ask_pilot.py::hec_main --tasks repro/data/humanevalcomm_tasks --out /results/ask_hec_pilot_32b
  modal volume get fr-results ask_hint_pilot_32b repro/experiments/YYYY-MM-DD_<name>/   # see repro/AGENTS.md

HumanEvalComm's data comes from the local clone (external/human-eval-comm, gitignored).
"""
import subprocess
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent.parent  # inside the container this resolves to /, unused there
MODEL = "Qwen/Qwen2.5-Coder-32B-Instruct"
PORT = 8000
HEC_DATA = "external/human-eval-comm/Benchmark"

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
    .add_local_file(ROOT / HEC_DATA / "HumanEvalComm.jsonl", f"/proj/{HEC_DATA}/HumanEvalComm.jsonl")
    .add_local_file(ROOT / HEC_DATA / "HumanEval_new.jsonl", f"/proj/{HEC_DATA}/HumanEval_new.jsonl")
)
app = modal.App("fr-ask-pilot", image=image)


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


@app.local_entrypoint()
def main(pool: str, out: str = "/results/ask_hint_pilot_32b", samples: int = 2, workers: int = 16,
         conditions: str = "none,test_hint,clarify,clarify_hec", limit: int = 0):
    run.remote(Path(pool).read_text(), out, samples, workers, conditions, limit)


@app.function(gpu="A100-80GB", cpu=16, memory=65536, timeout=6 * 3600, retries=0,
              volumes={"/hf": hf_vol, "/results": res_vol})
def run(pool_text: str, out: str, samples: int, workers: int, conditions: str, limit: int):
    out_dir = Path(out)
    for sub in ("eval", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    pool_path = out_dir / "eval" / "pool.jsonl"
    pool_path.write_text(pool_text)
    trajectories = out_dir / "eval" / "trajectories.jsonl"
    pilot = [sys.executable, "-m", "repro.ask.hint_pilot"]
    vllm = start_vllm(out_dir / "logs" / "vllm.log")
    try:
        cmd = [*pilot, "run", "--pool", pool_path, "--out", trajectories, "--model", MODEL,
               "--base-url", f"http://127.0.0.1:{PORT}/v1", "--samples", samples, "--workers", workers,
               "--limit", limit, "--conditions", *conditions.split(",")]
        sh(*cmd, check=False)
        res_vol.commit()
        sh(*cmd, check=False)  # retry pass: redoes only failed requests
        sh(*pilot, "summarize", trajectories, "--out", out_dir / "eval" / "summary.json", check=False)
    finally:
        vllm.kill()
        res_vol.commit()


@app.local_entrypoint()
def comm_main(out: str = "/results/ask_hec_32b", workers: int = 32, limit: int = 0,
              benchmarks: str = "humaneval,humanevalcomm,lcb,lcb_remove30,lcb_remove50,lcb_remove90"):
    comm.remote(out, workers, limit, benchmarks)


@app.function(gpu="A100-80GB", cpu=16, memory=65536, timeout=6 * 3600, retries=0,
              volumes={"/hf": hf_vol, "/results": res_vol})
def comm(out: str, workers: int, limit: int, benchmarks: str):
    out_dir = Path(out)
    for sub in ("eval", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    trajectories = out_dir / "eval" / "trajectories.jsonl"
    hec = [sys.executable, "-m", "repro.ask.humanevalcomm"]
    vllm = start_vllm(out_dir / "logs" / "vllm.log")
    try:
        cmd = [*hec, "run", "--benchmarks", *benchmarks.split(","), "--out", trajectories, "--model", MODEL,
               "--base-url", f"http://127.0.0.1:{PORT}/v1", "--workers", workers, "--limit", limit]
        sh(*cmd, check=False)
        res_vol.commit()
        sh(*cmd, check=False)  # retry pass: redoes only failed items
        sh(*hec, "summarize", trajectories, "--out", out_dir / "eval" / "summary.json", check=False)
    finally:
        vllm.kill()
        res_vol.commit()


TASK_FILES = ("public_tasks.jsonl", "hidden_tests.jsonl", "split_manifest.json")


@app.local_entrypoint()
def hec_main(tasks: str = "repro/data/humanevalcomm_tasks", out: str = "/results/ask_hec_pilot_32b",
             samples: int = 3, workers: int = 32, limit: int = 0):
    import gzip
    files = {name: gzip.compress((Path(tasks) / name).read_bytes()) for name in TASK_FILES}
    hec.remote(files, out, samples, workers, limit)


@app.function(gpu="A100-80GB", cpu=16, memory=65536, timeout=6 * 3600, retries=0,
              volumes={"/hf": hf_vol, "/results": res_vol})
def hec(files: dict, out: str, samples: int, workers: int, limit: int):
    import gzip
    out_dir = Path(out)
    for sub in ("eval", "logs", "tasks"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (out_dir / "tasks" / name).write_bytes(gzip.decompress(data))
    trajectories = out_dir / "eval" / "trajectories.jsonl"
    pilot = [sys.executable, "-m", "repro.ask.hec_pilot"]
    vllm = start_vllm(out_dir / "logs" / "vllm.log")
    try:
        cmd = [*pilot, "run", "--tasks-dir", out_dir / "tasks", "--out", trajectories, "--model", MODEL,
               "--base-url", f"http://127.0.0.1:{PORT}/v1", "--samples", samples, "--workers", workers,
               "--limit", limit]
        sh(*cmd, check=False)
        res_vol.commit()
        sh(*cmd, check=False)  # retry pass: redoes only failed requests
        sh(*pilot, "summarize", trajectories, "--out", out_dir / "eval" / "summary.json", check=False)
    finally:
        vllm.kill()
        res_vol.commit()


@app.local_entrypoint()
def rounds_main(q9: str = "repro/experiments/2026-12-04_Q9_hec_ask_train_t07_32b/eval/trajectories.jsonl",
                tasks: str = "repro/data/humanevalcomm_tasks", out: str = "/results/ask_hec_q10_rounds_32b",
                workers: int = 32, limit: int = 0):
    """Q10 (repro/ask/hec_rounds.py): later rounds for Q9's failed attempts."""
    import gzip
    import json
    rows = [l for l in Path(q9).read_text().splitlines()
            if l.strip() and json.loads(l).get("status") == "ok" and json.loads(l)["repairs"]]
    files = {name: gzip.compress((Path(tasks) / name).read_bytes()) for name in TASK_FILES}
    files["q9_failed.jsonl"] = gzip.compress(("\n".join(rows) + "\n").encode())
    rounds.remote(files, out, workers, limit)


@app.function(gpu="A100-80GB", cpu=16, memory=65536, timeout=6 * 3600, retries=0,
              volumes={"/hf": hf_vol, "/results": res_vol})
def rounds(files: dict, out: str, workers: int, limit: int):
    import gzip
    out_dir = Path(out)
    for sub in ("eval", "logs", "tasks"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (out_dir / ("eval" if name == "q9_failed.jsonl" else "tasks") / name).write_bytes(gzip.decompress(data))
    q9 = out_dir / "eval" / "q9_failed.jsonl"
    common = ["--q9", q9, "--tasks-dir", out_dir / "tasks", "--limit", limit]
    pilot = [sys.executable, "-m", "repro.ask.hec_rounds"]
    sh(*pilot, "verify", *common, "--out", out_dir / "eval" / "verify_container.json", "--workers", 16, check=False)
    res_vol.commit()
    vllm = start_vllm(out_dir / "logs" / "vllm.log")
    try:
        cmd = [*pilot, "run", *common, "--out", out_dir / "eval" / "rounds.jsonl", "--model", MODEL,
               "--base-url", f"http://127.0.0.1:{PORT}/v1", "--workers", workers]
        sh(*cmd, check=False)
        res_vol.commit()
        sh(*cmd, check=False)  # retry pass: redoes only failed rows
    finally:
        vllm.kill()
        res_vol.commit()
