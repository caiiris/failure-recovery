#!/bin/bash
# Shared LCB baseline pipeline, run from the project root with `python` = an env
# that has vllm + our deps and HF_HOME pointing at a cache with the model and LCB.
# Used by repro/slurm/lcb_baseline.sbatch (FarmShare) and repro/modal/lcb_baseline.py (Modal).
#
# Starts a local vLLM server, generates 3 candidates per problem (second pass
# retries failed requests), then:
#   - regrades with 8 workers and no GPU load, to check timeout stability
#   - regrades with the paper's unmodified harness (--harness repo)
#   - runs heuristics on both gradings (hidden-only and strict labels, all problems and the
#     post-release subset), plots for the prelude grading
set -euo pipefail
: "${MODEL:?}" "${KEY:?}" "${N:?}" "${TP:?}" "${OUT:?}" "${PORT:?}"
WORKERS=${WORKERS:-32}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-16384}
GPU_UTIL=${GPU_UTIL:-0.90}
DIFFICULTY=${DIFFICULTY:-medium}            # medium = the paper's LCB-medium (207); all = easy+medium+hard
RELEASED_AFTER=${RELEASED_AFTER:-}          # e.g. 2024-11-12: only problems dated after Qwen2.5-Coder-32B's release
POST_RELEASE=${POST_RELEASE:-2024-11-12}    # extra heuristics reports on this post-release subset
LCB_VERSION=${LCB_VERSION:-all}             # v2 = S*'s LiveCodeBench release (2023-05..2024-05)
SEL=(--difficulty "$DIFFICULTY" --lcb-version "$LCB_VERSION")
if [ -n "$RELEASED_AFTER" ]; then SEL+=(--released-after "$RELEASED_AFTER"); fi
if [ -n "${WANDB_PROJECT:-}" ]; then
  export WANDB_RUN_ID=${WANDB_RUN_ID:-${KEY}-n${N}-$(date +%Y%m%d-%H%M%S)} WANDB_NAME=${WANDB_NAME:-$KEY-n$N}
  echo "wandb project=$WANDB_PROJECT run=$WANDB_RUN_ID"
fi

echo "host $(hostname) model=$MODEL n=$N tp=$TP workers=$WORKERS $(date)"
nvidia-smi
python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda ok', torch.cuda.is_available(), 'gpus', torch.cuda.device_count())"

mkdir -p "$OUT"
vllm serve "$MODEL" --host 127.0.0.1 --port "$PORT" --tensor-parallel-size "$TP" \
  --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization "$GPU_UTIL" --dtype bfloat16 \
  > "$OUT/vllm.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT

for i in $(seq 1 120); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then echo "vllm up after $((i*10))s"; break; fi
  if ! kill -0 $VLLM_PID 2>/dev/null; then echo "vllm died"; tail -50 "$OUT/vllm.log"; exit 1; fi
  sleep 10
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "vllm not up after 20 min"; tail -50 "$OUT/vllm.log"; exit 1; }

GEN=(python -m repro.lcb.generate --backend vllm --base-url "http://127.0.0.1:$PORT/v1"
     --model "$MODEL" --generator-key "$KEY" --n-instances "$N" --workers "$WORKERS" --out "$OUT" "${SEL[@]}")
"${GEN[@]}" 2>&1 | tee -a "$OUT/run.log"
echo "retry pass $(date)" | tee -a "$OUT/run.log"
"${GEN[@]}" 2>&1 | tee -a "$OUT/run.log"

kill $VLLM_PID || true
echo "generation done $(date)"

D="$OUT/$KEY"
REC="$D/critic_results.jsonl"
python -m repro.lcb.generate --generator-key "$KEY" --n-instances "$N" --workers 8 "${SEL[@]}" \
  --out "$OUT" --regrade > "$OUT/regrade.log" 2>&1
python -m repro.lcb.generate --generator-key "$KEY" --n-instances "$N" --workers 8 "${SEL[@]}" \
  --out "$OUT" --regrade --harness repo --regrade-out critic_results.repo_harness.jsonl \
  > "$OUT/regrade_repo_harness.log" 2>&1

python - "$D" "$N" <<'EOF'
import json, sys
from collections import Counter
d, n = sys.argv[1], int(sys.argv[2])
F = ['Y', 'L0_syntax', 'L2_public_tests']
key = lambda r: (r['instance_id'], r['patch_id'])
load = lambda f: {key(r): r for r in map(json.loads, open(f'{d}/{f}'))}
a, b, c = load('critic_results.jsonl'), load('critic_results.regraded.jsonl'), load('critic_results.repo_harness.jsonl')
per = Counter(k[0] for k in a)
print(f'records {len(a)} / expected {3 * n}; problems {len(per)}; problems with <3 candidates {sum(v < 3 for v in per.values())}')
print('finish_reason', Counter(r.get('finish_reason') for r in a.values()))
d_ab = [k for k in a if k in b and any(a[k][f] != b[k][f] for f in F)]
print(f'regrade (8 workers, no GPU load) vs original: {len(d_ab)} records differ', d_ab[:20])
print(f'Y=1: prelude harness {sum(r["Y"] for r in a.values())}, paper harness {sum(r["Y"] for r in c.values())}')
EOF

python -m repro.baselines.heuristics "$REC"
python -m repro.baselines.heuristics "$REC" --label strict --out "$D/heuristics_strict.json"
for label in hidden strict; do
  python -m repro.baselines.heuristics "$REC" --label $label --released-after "$POST_RELEASE" \
    --out "$D/heuristics_post_release_$label.json" > "$D/heuristics_post_release_$label.log"
done
python -m repro.baselines.heuristics "$D/critic_results.repo_harness.jsonl" --out "$D/heuristics_repo_harness.json"
python -m repro.analysis.plot_heuristics "$REC" --title "LCB $DIFFICULTY${RELEASED_AFTER:+ after $RELEASED_AFTER}, $KEY, n=$N"
python -m repro.run.wandb_summary "$D" || echo "wandb summary failed (results are on disk)"
echo "JOB_DONE $(date)"
