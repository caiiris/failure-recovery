"""Start the E6 live evaluation (repro/modal/recovery.py::e6) on a deployed app, one call per
human cost, without keeping this machine connected.

`modal run --detach ...::e6_main` was cancelled when the launching laptop lost its connection
(Q12, 2026-12-04). A deployed function that is spawned keeps running. Each human cost gets its
own call, so its own GPU and vLLM server, and its own output folder <out>/cost_<c>/ on the
`fr-results` volume; the costs run in parallel.

  modal deploy repro/modal/recovery.py --name fr-e6-q13
  python repro/modal/e6_spawn.py --app fr-e6-q13 --out /results/e6_hec_eval_q13_32b \
      --measured-priors <run>/fit/measured_priors.json --ask-rates <run>/fit/ask_rates.json \
      --policies fixed_retry,fixed_escalation,always_ask,one_step_voi,pomdp,one_step_voi_rounds,pomdp_rounds \
      --calls-out <run>/logs/modal_calls.json
  modal app stop -y fr-e6-q13        # when every call has finished

Needs Modal client 1.7 or later. Call status: modal.FunctionCall.from_id(<id>).get(timeout=1).
"""
import argparse
import gzip
import json
from pathlib import Path

import modal

TASK_FILES = ("public_tasks.jsonl", "hidden_tests.jsonl", "split_manifest.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--app", required=True, help="name the app was deployed under")
    ap.add_argument("--out", required=True, help="output folder on the volume, e.g. /results/e6_hec_eval_q13_32b")
    ap.add_argument("--tasks", type=Path, default=Path("repro/data/humanevalcomm_tasks"))
    ap.add_argument("--measured-priors", type=Path, required=True)
    ap.add_argument("--ask-rates", type=Path, default=None, help="for the *_rounds policies")
    ap.add_argument("--human-costs", default="0.5,1.3,3,5")
    ap.add_argument("--policies", default="fixed_retry,fixed_escalation,always_ask,one_step_voi,pomdp")
    ap.add_argument("--ask-user", default="realistic")
    ap.add_argument("--ask-success", type=float, default=0.354)
    ap.add_argument("--ask-success-source", default="Q9 train ask_q")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-repairs", type=int, default=3)
    ap.add_argument("--calls-out", type=Path, default=None, help="write the call ids here (JSON)")
    args = ap.parse_args()
    files = {name: gzip.compress((args.tasks / name).read_bytes()) for name in TASK_FILES}
    measured = args.measured_priors.read_bytes()
    rates = args.ask_rates.read_bytes() if args.ask_rates else None
    e6 = modal.Function.from_name(args.app, "e6")
    calls = {}
    for cost in args.human_costs.split(","):
        out = f"{args.out}/cost_{cost}"
        call = e6.spawn(files, "", out, args.ask_user, args.ask_success, args.ask_success_source, cost,
                        args.policies, args.repeats, args.workers, args.limit, args.max_repairs, measured, rates)
        calls[cost] = {"call_id": call.object_id, "out": out}
        print(f"human cost {cost}: {call.object_id} -> {out}")
    if args.calls_out:
        args.calls_out.parent.mkdir(parents=True, exist_ok=True)
        args.calls_out.write_text(json.dumps({"app": args.app, "calls": calls}, indent=1) + "\n")


if __name__ == "__main__":
    main()
