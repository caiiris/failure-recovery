"""Checks of how Tara's controller (src/real_policies.py, unchanged) behaves at measured rates.

Simulates episodes under the controller's own model and reports: start-state action values
(test vs submit vs give-up), how often rollback is chosen at rollback cost 0.55, 0 and 0.01,
the action values in the state "original failed, repair failed", what it does after a repair
passes the visible tests, and how often the POMDP and one-step VoI would choose differently.
No model calls.

  python repro/analysis/controller_checks.py src
  # give-up and paper cost columns: apply repro/patches/0001-cost-vector-and-give-up.patch
  # to a scratch copy of src/ and pass that directory instead
"""
import sys, random, collections
SRC = sys.argv[1]
sys.path.insert(0, SRC)
from real_policies import Priors, Controller, initial_belief, repair_belief, rollback_belief, test_belief, value

PATCHED = "reward" in Priors.__dataclass_fields__

RATES = {
    "R3": dict(initial_correct=0.318, repair_success=0.05, preserve_correct=0.714, false_pass=0.161),
    "F1post": dict(initial_correct=0.117, repair_success=0.048, preserve_correct=0.95, false_pass=0.161),
    "HEC": dict(initial_correct=0.558, repair_success=0.177, preserve_correct=0.95, false_pass=0.280),
    "tara_default": dict(),
}


def episode(priors, kind, rng, has_hints=False, budget=7, other=None):
    """Simulate one episode under the controller's own model. Returns actions and disagreements with `other`."""
    ctrl = Controller(kind, priors, has_hints)
    alt = Controller(other, priors, has_hints) if other else None
    orig_good = rng.random() < priors.initial_correct
    cur_good = orig_good
    belief = initial_belief(priors)
    tested = changed = rolled_back = asked = original_tested = False
    feedback = None
    orig_feedback = None
    history, acts, disagree = [], [], 0
    for step in range(budget + 1):
        rem = budget - step
        a = ctrl.choose(belief, rem, tested, changed, rolled_back, asked, original_tested, feedback, history)
        if alt is not None:
            b = alt.choose(belief, rem, tested, changed, rolled_back, asked, original_tested, feedback, history)
            disagree += a != b
        acts.append(a)
        if a in ("submit", "give_up"):
            return acts, cur_good, disagree
        if a == "test":
            p = priors.true_pass if cur_good else priors.false_pass
            passed = rng.random() < p
            feedback = {"passed": passed}
            if not changed:
                original_tested, orig_feedback = True, feedback
            belief = test_belief(belief, passed, priors)
            tested = True
        elif a == "debug":
            r = priors.preserve_correct if cur_good else (
                (priors.human_reliability * priors.helpful_repair + (1 - priors.human_reliability) * priors.misleading_repair)
                if asked else priors.repair_success)
            cur_good = rng.random() < r
            belief = repair_belief(belief, priors, asked)
            changed, tested, feedback = True, False, None
        elif a == "rollback":
            cur_good = orig_good
            belief = rollback_belief(belief)
            changed, rolled_back = False, True
            tested, feedback = original_tested, orig_feedback
        elif a == "ask":
            asked = True
        history.append({"action": a})
    return acts, cur_good, disagree


def make(name, **kw):
    return Priors(**{**RATES[name], **kw})


def start_values(priors):
    c = Controller("pomdp", priors)
    b = initial_belief(priors)
    opts = c.actions(5, False, False, False, False, priors.max_repairs)
    return {a: round(c.action_value(a, b, 5, False, False, False, False, False, priors.max_repairs), 3) for a in opts}


print("PATCHED" if PATCHED else "ORIGINAL", SRC)
print("\n== C1 start-state action values (pomdp, horizon 5) ==")
for name in ("R3", "F1post", "HEC", "tara_default"):
    p = make(name)
    print(name, start_values(p), "-> pomdp", Controller("pomdp", p).choose(initial_belief(p), 7, False, False, False, False, False, None, []),
          "one_step", Controller("one_step_voi", p).choose(initial_belief(p), 7, False, False, False, False, False, None, []))
    if PATCHED:
        pg = make(name, allow_give_up=True)
        print("   +give_up", start_values(pg))
        for col, kw in {"fast": dict(reward=100, verify_cost=5, test_cost=1, debug_cost=10, rollback_cost=0, allow_give_up=True),
                        "slow": dict(reward=100, verify_cost=90, test_cost=2, debug_cost=10, rollback_cost=0, allow_give_up=True)}.items():
            pc = make(name, **kw)
            print("   ", col, start_values(pc))

if not PATCHED:
    print("\n== C1b smallest repair_success at which pomdp tests first (R3 otherwise, no give-up) ==")
    for r in [x / 100 for x in range(1, 41)]:
        p = make("R3", repair_success=r)
        if Controller("pomdp", p).choose(initial_belief(p), 7, False, False, False, False, False, None, []) == "test":
            print("tests first from repair_success =", r); break
    for ic in (0.117, 0.318, 0.5):
        for r in [x / 100 for x in range(1, 41)]:
            p = make("R3", repair_success=r, initial_correct=ic)
            if Controller("pomdp", p).choose(initial_belief(p), 7, False, False, False, False, False, None, []) == "test":
                print(f"  initial {ic}: tests first from repair_success = {r}"); break

print("\n== C2/C3 rollback frequency, 4000 simulated episodes each ==")
for name in ("R3", "F1post", "HEC", "tara_default"):
    for rc in (0.55, 0.0, 0.01):
        for kind in ("pomdp", "one_step_voi"):
            p = make(name, rollback_cost=rc)
            rng = random.Random(1)
            n_rb = n = 0
            for _ in range(4000):
                acts, _, _ = episode(p, kind, rng)
                n += 1; n_rb += "rollback" in acts
            print(f"{name:13s} rollback_cost {rc:<5} {kind:13s} episodes with rollback {100*n_rb/n:5.1f}%")

print("\n== C3 exact state: original failed, repair, repaired code failed ==")
for name in ("R3", "HEC", "F1post"):
    for rc in (0.0, 0.01):
        p = make(name, rollback_cost=rc)
        c = Controller("pomdp", p)
        b = test_belief(initial_belief(p), False, p)
        b = repair_belief(b, p, False)
        b = test_belief(b, False, p)
        rem = 4
        vals = {a: c.action_value(a, b, rem, True, True, False, False, True, p.max_repairs - 1)
                for a in c.actions(rem, True, True, False, False, p.max_repairs - 1)}
        print(name, "rollback_cost", rc, {k: round(v, 6) for k, v in vals.items()},
              "choose:", c.choose(b, rem, True, True, False, False, True, {"passed": False}, [{"action": "test"}, {"action": "debug"}, {"action": "test"}]))

print("\n== C4 after: original failed, repair, repaired code PASSED ==")
for name in ("HEC", "R3", "F1post"):
    for pc in (0.95, 0.9, 0.714):
        p = make(name, preserve_correct=pc)
        b = test_belief(initial_belief(p), False, p)
        b = repair_belief(b, p, False)
        b = test_belief(b, True, p)
        hist = [{"action": "test"}, {"action": "debug"}, {"action": "test"}]
        print(f"{name} preserve {pc}: belief {b[1]+b[3]:.3f}, submit {value(b) if not PATCHED else value(b, p):.2f},",
              "pomdp:", Controller("pomdp", p).choose(b, 4, True, True, False, False, True, {"passed": True}, hist),
              "one_step:", Controller("one_step_voi", p).choose(b, 4, True, True, False, False, True, {"passed": True}, hist))

print("\n== C5 pomdp vs one_step: episodes (pomdp trajectory) where they would pick differently ==")
for name in ("R3", "F1post", "HEC", "tara_default"):
    for hints in (False, True):
        kw = dict(helpful_repair=0.354, misleading_repair=0.354, human_reliability=0.5) if name == "HEC" else {}
        if hints and name != "HEC" and name != "tara_default":
            continue
        p = make(name, **kw)
        rng = random.Random(2)
        d = 0; correct = {"pomdp": 0, "one_step_voi": 0}
        for _ in range(3000):
            _, _, dis = episode(p, "pomdp", rng, has_hints=hints, other="one_step_voi")
            d += dis > 0
        for kind in correct:
            rng = random.Random(3)
            correct[kind] = sum(episode(p, kind, rng, has_hints=hints)[1] for _ in range(3000)) / 30
        print(f"{name:13s} hints={hints}: episodes with a differing choice {100*d/3000:5.1f}%, correct pomdp {correct['pomdp']:.1f}% one_step {correct['one_step_voi']:.1f}%")
