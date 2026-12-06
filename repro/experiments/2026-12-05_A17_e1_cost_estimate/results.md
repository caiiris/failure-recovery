# A17: E1 cost estimate from measured GPU time per call

| | |
|---|---|
| Date | 2026-12-05 |
| Owner | iris |
| Component | analysis |
| Status | pilot (budget estimate, not a measurement of E1) |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 4, entry "2026-12-05 15:00" |
| Code | `9e13d1e` plus uncommitted changes in `code.diff` |

**Superseded (12-05):** E1 was built with a tape that shares model calls across policies and give-up
prices, which this estimate does not assume. R4 put the full run at about $15 to $50, and R5 used about
8 A100-hours (thread 4, 12-05 16:16 and 21:10). Kept for its method and measured seconds per request.

## What and why

What would E1 (redefined 12-05: both datasets, every action, 5-fold cross-fitting, give-up at
G = 0, 25, 50, one human cost, 3 repeats) cost on Modal? Nothing was run on a GPU. Every input is
read from finished runs' files; the remaining design choices are given as low / mid / high
scenarios.

Method: cost = requests × container seconds per request × dollars per container second, plus
container startup.

- **Price:** Q13's bill, $12.42 (`modal billing summary`, Q13 `results.md`), over its four
  containers' logged time (startup + serving, 10,512 s): **$4.25 per container-hour**
  (A100-80GB, 16 CPUs, 64 GB). The new workspace may be priced differently.
- **Seconds per request**, from each run's vLLM log (`repro/analysis/vllm_usage.py`: serving
  window from the 10-second throughput lines, requests from the access log):
  - HumanEvalComm (Q12, Q13; 32 workers): 0.59 to 0.94.
  - LCB (16 workers): Q6 2.29 (pre-release repairs), R3 3.89 (her collect on post-release; the
    E1 pipeline), Q2 4.52 (post-release repairs). Q4 (1.55) and Q5 (4.49, long reasoning
    prompts) are not used: their prompts are not E1's.
- **Live requests**, from Q13's episodes: one first attempt per task, repeat and run (shared by
  the policies), plus recovery calls per episode by policy (a repair is one call, an ask two: the
  question and the user). Recovery calls happen only after a failed first visible test (given a
  failure: fixed retry 2.53, fixed escalation 3.86, always ask 4.09, one-step VoI 3.91, POMDP
  4.36, POMDP by round 2.87; 0 after a pass). HumanEvalComm's failure share is 0.204 (Q13).
- **Collection requests**, from Q9 + Q10 on HumanEvalComm's train split: 2,040 first attempts,
  557 visible failures, 15.6 recovery requests per failure for the whole tree, 12.4 without the
  whole-description branches (`C*`), which LCB has no counterpart for.
- **E1 size:** HumanEvalComm 899 tasks (680 already collected in Q9/Q10, so collection covers
  the 219 eval tasks); LCB 444 problems, 3 first samples each; 6 policies (fixed retry, fixed
  escalation, always ask, one-step VoI, POMDP, POMDP by round); 3 repeats; 3 values of G; 12
  containers.

Scenarios (design assumptions, not measured):

| | low | mid | high |
|---|---|---|---|
| LCB first-attempt visible-failure share | 0.30 | 0.45 | 0.60 |
| LCB seconds per request | 2.29 (Q6) | 3.89 (R3) | 4.52 (Q2) |
| HumanEvalComm seconds per request | 0.59 | 0.73 | 0.94 |
| Rollback probes (one repair per visibly passing first attempt) | none | yes | yes |
| LCB collection per failure | 12.4 | 12.4 | 15.6 |

LCB failure share: F1 (medium, 621 attempts) 0.435, Q7 (LCB v2 with easy problems, 705) 0.22;
hard problems are not measured, and post-release medium is about 0.8 (prior 0.117).

## Command

```bash
.venv/bin/python -m repro.analysis.vllm_usage repro/experiments/*/logs/vllm*.log \
    --out repro/experiments/2026-12-05_A17_e1_cost_estimate/eval/vllm_usage.json
.venv/bin/python -m repro.analysis.e1_cost --out repro/experiments/2026-12-05_A17_e1_cost_estimate/eval
```

## Results

From `eval/e1_cost.json`. Dollars at $4.25 per container-hour.

| Part | low | mid | high |
|---|---|---|---|
| HumanEvalComm collection (eval tasks; rollback probes on all) | $2 | $5 | $6 |
| HumanEvalComm live (43,762 requests) | $31 | $38 | $48 |
| LCB collection (6,300 to 14,300 requests) | $17 | $44 | $76 |
| LCB live (29,900 to 55,800 requests) | $81 | $197 | $298 |
| Startup (12 containers) | $3 | $3 | $3 |
| **Total** | **$134** (31 GPU-h) | **$286** (67 GPU-h) | **$432** (101 GPU-h) |
| Total if the fixed rules run once instead of at each G | $109 | $227 | $340 |

- LCB live is 60 to 70% of the total, and LCB's seconds per request is the largest uncertainty
  (2.0× between low and high).
- Running the fixed rules once instead of at each G saves about 20%. It is valid if they never
  give up and their episodes are seeded identically across G (same first attempts and repairs).
- For scale: Q13, one HumanEvalComm run at 4 human costs on 219 tasks, cost $12.42.

## Checks

- Price and time: Q13's logs give 43.8 min per container, against the 44 min recorded; Q5's give
  101.6 min, against the 1 h 41 min recorded.
- Call model: Q13's first attempts plus recovery calls predict 14,474 requests, against 14,674
  logged (1.4% fewer; the difference is unfinished episodes and the smoke check). Scaled to one
  human cost on 219 tasks with E1's 6 policies it gives about 3,550 requests, against
  3,347 to 4,132 logged per cost in Q13.
- `repro/tests/test_e1_cost.py` (2 pass): the log parser's counts, tokens and times on a
  synthetic log; an ask counts as two calls.

## Caveats

- **LCB seconds per request were measured at 16 workers.** HumanEvalComm ran at 32. If LCB at 32
  workers is close to twice as fast (GPU not saturated), LCB live roughly halves. Hard problems
  write longer code than the medium-only runs measured here, which pushes the other way.
  A 30-minute LCB smoke with the E1 runner at the planned worker count measures it (about $2).
- **Planners with give-up at G = 0 or 25 quit earlier** and make fewer calls than Q13 (no
  give-up), so the planners' share is an upper bound.
- LCB calls per failure are transferred from HumanEvalComm's policies; LCB's ask user (sees the
  hidden tests) has a longer prompt than Q9's.
- The collection protocol for E1 (which probes, how many samples) is not decided; the scenarios
  bracket it. Rollback probes are an assumption about how rollback's rate is measured.
- No margin for reruns. Q12 had to rerun one cost after a cancellation; plan for about 1.3×.
- Price from one bill on the old workspace.

## Files

| Path | What |
|---|---|
| `config.json` | setup |
| `eval/vllm_usage.json` | requests, tokens, serving and startup time of every run with a vLLM log |
| `eval/e1_cost.json` | price, seconds per request, call models, scenario estimates |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|
