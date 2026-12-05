"""Proposed cost patch for Tara's controller (repro/patches/0001-cost-vector-and-give-up.patch)
and the adapter's cost columns (INTEGRATION.md section 3, "Decision")."""
import importlib.util
import itertools
import shutil
import subprocess
from pathlib import Path

import pytest

from repro.adapters import SRC  # noqa: F401  (puts src/ on sys.path)
from repro.adapters.run import COST_COLUMNS, cost_priors, paper_utility
import real_policies as original

ROOT = Path(__file__).resolve().parents[2]
PATCH = ROOT / "repro/patches/0001-cost-vector-and-give-up.patch"
KINDS = ("fixed_retry", "one_step_voi", "pomdp")


@pytest.fixture(scope="module")
def patched(tmp_path_factory):
    d = tmp_path_factory.mktemp("patched")
    (d / "src").mkdir()
    for name in ("real_policies.py", "run_real.py"):
        shutil.copy(ROOT / "src" / name, d / "src" / name)
    subprocess.run(["patch", "-p1", "-s", "-i", str(PATCH)], cwd=d, check=True)
    spec = importlib.util.spec_from_file_location("real_policies_patched", d / "src/real_policies.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def decisions(module, priors):
    """Every controller's choice over a grid of beliefs and episode states."""
    out = []
    for kind, p0 in itertools.product(KINDS, (0.05, 0.12, 0.3, 0.6, 0.9)):
        ctrl = module.Controller(kind, module.Priors(**{**priors, "initial_correct": p0}))
        for remaining, tested, changed, rolled_back, n_debug, passed in itertools.product(
                range(6), (False, True), (False, True), (False, True), range(4), (False, True)):
            if rolled_back and not changed:
                continue
            belief = module.initial_belief(ctrl.priors)
            if tested:
                belief = module.test_belief(belief, passed, ctrl.priors)
            feedback = {"passed": passed} if tested else None
            history = [{"action": "debug"}] * n_debug
            out.append(ctrl.choose(belief, remaining, tested, changed, rolled_back, False, tested,
                                   feedback, history))
    return out


def test_patch_with_defaults_changes_no_decision(patched):
    defaults = {"allow_human": False}
    assert decisions(patched, defaults) == decisions(original, defaults)


def test_scaling_all_costs_and_reward_by_5_changes_no_decision(patched):
    scaled = {"allow_human": False, "test_cost": 2.0, "debug_cost": 4.5, "rollback_cost": 2.75,
              "reward": 100.0, "verify_cost": 50.0}
    assert decisions(patched, scaled) == decisions(patched, {"allow_human": False})


def test_give_up_in_the_slow_column(patched):
    slow = {"allow_human": False, "reward": 100.0, "verify_cost": 90.0, "test_cost": 2.0,
            "debug_cost": 10.0, "rollback_cost": 0.0, "allow_give_up": True}
    choices = decisions(patched, slow)
    assert "give_up" in choices
    ctrl = patched.Controller("fixed_retry", patched.Priors(**slow, initial_correct=0.12))
    failed = patched.test_belief(patched.initial_belief(ctrl.priors), False, ctrl.priors)
    assert ctrl.choose(failed, 3, True, True, False, False, True, {"passed": False},
                       [{"action": "debug"}] * 3) == "give_up"
    pomdp = patched.Controller("pomdp", patched.Priors(**slow, initial_correct=0.12))
    assert pomdp.choose(failed, 0, True, False, False, False, True, {"passed": False}, []) == "give_up"


def test_paper_columns_build_with_the_wrapper_priors():
    from repro.adapters.costs import PaperPriors
    from repro.adapters.run import priors_class
    assert cost_priors("tara") == {} and priors_class("tara") is original.Priors
    for column in ("fast", "slow"):
        priors = priors_class(column)(**cost_priors(column))
        assert isinstance(priors, PaperPriors) and priors.allow_give_up and priors.reward == 100.0


def trace(actions, gave_up=False):
    return {"events": [{"action": "generate", "version": 0}]
            + [{"action": a, "status": "completed"} for a in actions] + [{"action": "submit"}],
            "gave_up": gave_up}


def test_paper_utility():
    assert paper_utility(trace(["test"]), True, "fast")["utility"] == 100 - 5 - 1
    assert paper_utility(trace(["test", "debug", "test"]), False, "slow")["utility"] == -90 - 2 - 10 - 2
    assert paper_utility(trace(["test", "debug", "rollback"], gave_up=True), False, "slow")["utility"] == -2 - 10
    assert paper_utility(trace(["test", "debug", "rollback"]), True, "tara")["utility"] == 100 - 50 - 2 - 4.5 - 2.75
    tara = COST_COLUMNS["tara"]
    native = {"test": 0.4, "debug": 0.9, "rollback": 0.55}
    assert all(abs(tara[k] - 5 * native[a]) < 1e-12 for k, a in (("test", "test"), ("model_call", "debug"),
                                                                  ("rollback", "rollback")))


def test_fixed_policies_keep_their_gate_when_the_actions_run_out(patched):
    """A public pass on the last action is submitted, a failure is given up, as one action earlier."""
    slow = {"allow_human": False, "reward": 100.0, "verify_cost": 90.0, "test_cost": 2.0,
            "debug_cost": 10.0, "rollback_cost": 0.0, "allow_give_up": True}
    ctrl = patched.Controller("fixed_retry", patched.Priors(**slow, initial_correct=0.3, repair_success=0.05))
    low = patched.test_belief(patched.initial_belief(ctrl.priors), False, ctrl.priors)
    history = [{"action": "test"}, {"action": "debug"}] * 3 + [{"action": "test"}]
    for remaining in (0, 1):
        assert ctrl.choose(low, remaining, True, True, False, False, True, {"passed": True}, history) == "submit"
        assert ctrl.choose(low, remaining, True, True, False, False, True, {"passed": False}, history) == "give_up"
