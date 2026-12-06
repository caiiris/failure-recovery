"""R5 driver: the E1 stages of one task set on Modal, in order, stopping at the first failure.

  <modal client python> driver.py --name hec --tasks repro/data/e1/hec --shards "0,1,2,3,4"

rules (one GPU call per shard) -> fit (CPU) -> plan (same shards) -> export (CPU) -> download.
Every stage is spawned through repro/modal/e1.py; call ids go to logs/calls_<stage>_<name>.json and
progress to logs/driver_<name>.log. A stage that failed is resumed by running the driver again with
--from <stage>: finished calls are on the tape and finished episodes are skipped.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import modal

RUN = Path(__file__).resolve().parent
ROOT = RUN.parent.parent.parent
APP = "fr-e1"
STAGES = ["rules", "fit", "plan", "export"]
SETTINGS = "--give-up 0 25 50 --human-costs 1.3"
STAGE_ARGS = {"rules": "--repeats 3 --workers 32", "fit": "", "plan": f"--repeats 3 --workers 32 {SETTINGS}",
              "export": SETTINGS}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--shards", default="")
    ap.add_argument("--from", dest="start", default="rules", choices=STAGES)
    ap.add_argument("--extra", default="", help='further arguments for rules and plan, e.g. "--timeout 1200"')
    ap.add_argument("--attach", action="store_true", help="do not spawn the first stage again; wait for its recorded calls")
    args = ap.parse_args()
    out = f"/results/e1_full_{args.name}"
    log_path = RUN / "logs" / f"driver_{args.name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(text: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}"
        print(line, flush=True)
        with open(log_path, "a") as handle:
            handle.write(line + "\n")

    for stage in STAGES[STAGES.index(args.start):]:
        calls_file = RUN / "logs" / f"calls_{stage}_{args.name}.json"
        attach = args.attach and stage == args.start and calls_file.exists()  # the driver stopped, the calls did not
        if calls_file.exists() and not attach:  # keep the ids of an earlier attempt
            calls_file.rename(calls_file.with_name(f"{calls_file.stem}.{int(time.time())}.json"))
        command = [sys.executable, str(ROOT / "repro" / "modal" / "e1.py"), "--app", APP, "--stage", stage,
                   "--tasks", str(args.tasks), "--out", out, "--calls-out", str(calls_file)]
        if stage in ("rules", "plan") and args.shards:
            command += ["--shards", args.shards]
        stage_args = (STAGE_ARGS[stage] + (" " + args.extra if stage in ("rules", "plan") else "")).strip()
        if stage_args:
            command += [f"--args={stage_args}"]
        if attach:
            log(f"{stage}: waiting for the calls already spawned")
        else:
            log(f"{stage}: spawn")
            subprocess.run(command, check=True, cwd=ROOT)
        pending = {name: c["call_id"] for name, c in json.loads(calls_file.read_text())["calls"].items()}
        failed = {}
        while pending:
            for name, call_id in list(pending.items()):
                try:
                    code = modal.FunctionCall.from_id(call_id).get(timeout=5)
                except modal.exception.FunctionTimeoutError as error:  # the container hit its 12 h limit
                    code = f"FunctionTimeoutError: {error}"
                except (TimeoutError, modal.exception.TimeoutError):  # not finished yet
                    continue
                except (modal.exception.ConnectionError, ConnectionError, OSError) as error:
                    log(f"{stage} {name}: connection problem, will retry ({type(error).__name__})")
                    continue
                except Exception as error:  # the call itself failed (crash, timeout, credits)
                    code = f"{type(error).__name__}: {error}"
                del pending[name]
                log(f"{stage} {name}: finished with {code!r} ({call_id})")
                if code != 0:
                    failed[name] = code
            if pending:
                time.sleep(60)
        if failed:
            log(f"{stage}: FAILED {failed}; stopping. Resume with --from {stage}")
            sys.exit(1)
    target = RUN / "eval"
    target.mkdir(exist_ok=True)
    modal_cli = str(Path(sys.executable).with_name("modal"))
    for remote, local in ((f"{out.removeprefix('/results/')}/e1/episodes.jsonl.gz", target / f"episodes_{args.name}.jsonl.gz"),
                          (f"{out.removeprefix('/results/')}/e1/fit", RUN / f"fit_{args.name}"),
                          (f"{out.removeprefix('/results/')}/e1/manifests", RUN / f"manifests_{args.name}")):
        if not remote.endswith(".gz"):  # a folder: `volume get` puts it inside the target folder
            local.mkdir(exist_ok=True)
            remote = remote + "/"
        done = subprocess.run([modal_cli, "volume", "get", "--force", "fr-results", remote, str(local)])
        log(f"download {remote}: exit {done.returncode}")
    log("DONE")


if __name__ == "__main__":
    main()
