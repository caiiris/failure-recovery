import json
import sys
from pathlib import Path

import pytest

from repro.baselines.heuristics import paper_split

PAPER = (Path(__file__).resolve().parents[2]
         / "external/bayesian_control_for_coding_agents/experiments/orchestration_hypothesis_testing")
sys.path.insert(0, str(PAPER / "scripts"))
if not PAPER.exists():
    pytest.skip("paper repo not cloned into external/ (see repro/README.md)", allow_module_level=True)


@pytest.mark.parametrize("n_problems", [20, 207])
def test_split_matches_paper_script(tmp_path, n_problems):
    from synthesis_train_test_split import split_one_generator
    ids = [str(2000 + 7 * k) for k in range(n_problems)]
    gen_dir = tmp_path / "gen"
    gen_dir.mkdir()
    with open(gen_dir / "critic_results.jsonl", "w") as f:
        for i in ids:
            for pid in range(3):
                f.write(json.dumps({"instance_id": i, "patch_id": pid, "Y": pid % 2,
                                    "L0_syntax": True, "L2_public_tests": bool(pid)}) + "\n")
    train, test = paper_split(ids, 0.75, 42)
    split_one_generator(tmp_path, "gen", len(train), 42, 1.0, 1.0)
    theirs = json.loads((gen_dir / "split.json").read_text())
    assert train == theirs["train_ids"]
    assert test == theirs["test_ids"]
