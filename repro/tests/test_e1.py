"""E1 (repro/E1_SPEC.md): the tape, the all-actions controller and runner, folds and rates, and
the stages end to end. No model calls."""
import gzip
import itertools
import json
import shutil
import sys
from pathlib import Path

import pytest

from repro.adapters import SRC
from repro.adapters import all_actions as aa
from repro.adapters import e1
from repro.adapters.ask_rates import AskRateController
from repro.adapters.tape import Tape, digest

from real_policies import initial_belief  # noqa: E402
from real_policies import test_belief as belief_after_test  # noqa: E402

RATES = {"initial_correct": 0.5, "false_pass": 0.3, "preserve_correct": 0.95, "plain": (0.2, 0.06, 0.03),
         "ask_first": 0.35, "ask_later": 0.05, "false_pass_repaired": 0.07, "resample_success": 0.05,
         "repair_after_pass": 0.02, "false_pass_after_pass": 0.95, "constant_repair": 0.1, "constant_ask": 0.2}
PROBLEM = {"task_id": "t/0", "prompt": "p", "visible_tests": ["assert f(1) == 2"], "human_hint": "the answer"}


class Agent:
    """Scripted coder: each generate / repair call returns the next code in its list."""
    def __init__(self, first=("bad0",), repairs=(), fresh=()):
        self.first, self.repairs, self.fresh = list(first), list(repairs), list(fresh)
        self.calls, self.hints, self.generated = 0, [], 0

    def generate_solution(self, problem, seed=None):
        self.calls += 1
        self.generated += 1
        code = self.first[0] if self.generated == 1 else self.fresh.pop(0)
        return {"code": code, "raw_response": code, "messages": [{"role": "user", "content": "secret task text"}]}

    def repair_solution(self, problem, code, visible_feedback, seed=None):
        self.calls += 1
        self.hints.append(visible_feedback["simulated_human_hint"])
        new = self.repairs.pop(0) if self.repairs else code + "+r"
        return {"code": new, "raw_response": new}

    def complete(self, messages, seed=None, max_tokens=None):
        self.calls += 1
        return {"raw_response": "What should it return?"}


class User:
    def complete(self, messages, seed=None, max_tokens=None):
        return {"raw_response": "QUALITY=3 ANSWERS=```Twice x.```"}


class Sandbox:
    def preflight(self):
        return {"sandbox": "fake"}

    def run(self, code, tests):
        return {"passed": code.startswith(("good", "pass")), "feedback": "failed", "status": "completed"}


def controller(policy, penalty=50.0, hints=True, rates=RATES):
    return aa.AllActionsController(policy, aa.make_priors(rates, penalty, 1.3, hints), hints, rates)


def episode(policy, tape, agent, repeat=0, **kw):
    return aa.run_episode(PROBLEM, repeat, controller(policy, **kw), tape, agent, Sandbox(), User())


def actions(ep):
    return [e["action"] for e in ep["events"]]


# ---------------------------------------------------------------- rules

def test_rules_take_their_fixed_sequences(tmp_path):
    tape = Tape(tmp_path, "rules")
    agent = Agent()
    assert actions(episode("submit_untested", tape, agent)) == ["submit"]
    assert actions(episode("test_only", tape, agent)) == ["test", "give_up"]
    assert actions(episode("fixed_retry", tape, agent)) == ["test", "debug", "test", "debug", "test", "debug", "test", "give_up"]
    assert actions(episode("fixed_escalation", tape, agent)) == ["test", "debug", "test", "ask", "debug", "test", "debug", "submit"]
    assert actions(episode("always_ask", tape, agent)) == ["test", "ask", "debug", "test", "debug", "test", "debug", "submit"]
    agent.fresh = ["bad1", "bad2", "good"]
    ep = episode("fixed_resample", tape, agent)
    assert actions(ep) == ["test", "resample", "test", "resample", "test", "resample", "test", "submit"]
    assert [v["kind"] for v in ep["versions"]] == ["generate", "fresh", "fresh", "fresh"]


def test_rules_without_a_user_never_ask(tmp_path):
    ep = aa.run_episode(PROBLEM, 0, controller("always_ask", hints=False), Tape(tmp_path, "rules"), Agent(), Sandbox())
    assert "ask" not in actions(ep)


def test_probe_repairs_a_passing_first_attempt_once(tmp_path):
    ep = episode("probe_repair_pass", Tape(tmp_path, "rules"), Agent(first=("pass0",), repairs=["bad1"]))
    assert actions(ep) == ["test", "debug", "test", "give_up"]
    assert actions(episode("probe_repair_pass", Tape(tmp_path / "b", "rules"), Agent())) == ["test", "give_up"]


# ---------------------------------------------------------------- tape

def test_policies_share_calls_and_a_rerun_makes_none(tmp_path):
    tape, agent = Tape(tmp_path, "rules"), Agent()
    retry = episode("fixed_retry", tape, agent)
    made = agent.calls
    escalation = episode("fixed_escalation", tape, agent)
    # same first attempt and same first repair; they part at the ask
    assert [v["key"] for v in escalation["versions"][:2]] == [v["key"] for v in retry["versions"][:2]]
    assert escalation["versions"][2]["key"] != retry["versions"][2]["key"]
    assert agent.calls == made + 1 + 2  # the question, and two repairs with the answer
    before = agent.calls
    assert episode("fixed_retry", Tape(tmp_path, "plan"), agent) == retry
    assert agent.calls == before


def test_repeats_and_repeated_repairs_of_the_same_code_are_separate_draws(tmp_path):
    tape = Tape(tmp_path, "rules")
    same = episode("fixed_retry", tape, Agent(repairs=["bad0", "bad0", "bad0"]))  # every repair returns its input
    assert len({v["key"] for v in same["versions"]}) == 4
    other = episode("fixed_retry", tape, Agent(repairs=["x", "y", "z"]), repeat=1)
    assert not {v["key"] for v in same["versions"]} & {v["key"] for v in other["versions"]}


def test_tape_keeps_no_prompt_text(tmp_path):
    episode("always_ask", Tape(tmp_path, "rules"), Agent())
    text = "".join(p.read_text() for p in tmp_path.rglob("*.json"))
    assert "secret task text" not in text and "messages_sha256" in text


def test_answer_reaches_later_repairs_but_not_a_fresh_attempt(tmp_path):
    agent = Agent()
    episode("always_ask", Tape(tmp_path, "rules"), agent)
    assert all("Twice x." in h for h in agent.hints) and len(agent.hints) == 3


# ---------------------------------------------------------------- revisits

@pytest.mark.parametrize("policy", ["fixed_retry", "pomdp"])
def test_a_repair_that_returns_an_earlier_version_continues(tmp_path, policy):
    rates = dict(RATES, plain=(0.6, 0.6, 0.6), constant_repair=0.6)  # so the planner keeps repairing
    ep = aa.run_episode(PROBLEM, 0, controller(policy, rates=rates), Tape(tmp_path, "rules"),
                        Agent(repairs=["bad1", "bad2", "bad1"]), Sandbox(), User())
    revisits = [e["revisited_version"] for e in ep["events"] if "revisited_version" in e]
    assert revisits == [1]
    if policy == "pomdp":  # the belief is the one held when bad1 was last current (after its failed test)
        beliefs = [e["belief_correct"] for e in ep["events"]]
        last = [i for i, e in enumerate(ep["events"]) if "revisited_version" in e][0]
        assert beliefs[last + 1] == pytest.approx(0.0)


def test_a_fresh_attempt_that_repeats_an_earlier_version_continues(tmp_path):
    ep = episode("fixed_resample", Tape(tmp_path, "rules"), Agent(fresh=["bad1", "bad1", "bad0"]))
    assert actions(ep).count("resample") == 3 and ep["events"][-1]["action"] in ("submit", "give_up")


# ---------------------------------------------------------------- planner

def states():
    belief = initial_belief(aa.make_priors(RATES, 25.0, 1.3, True))
    failed = belief_after_test(belief, False, aa.make_priors(RATES, 25.0, 1.3, True))
    passed = belief_after_test(belief, True, aa.make_priors(RATES, 25.0, 1.3, True))
    yield belief, False, None, []
    yield failed, True, {"passed": False}, [{"action": "test"}]
    yield passed, True, {"passed": True}, [{"action": "test"}]
    yield failed, True, {"passed": False}, [{"action": "test"}, {"action": "ask"}]


@pytest.mark.parametrize("penalty", [0.0, 25.0, 50.0])
@pytest.mark.parametrize("kind", ["one_step_voi", "pomdp"])
def test_without_the_fresh_attempt_it_is_the_round_rate_controller(penalty, kind):
    """What it adds to repro.adapters.ask_rates is the fresh attempt and the repair of passing code:
    with a fresh attempt that is never worth its call and a passing parent treated like a first
    attempt, every first decision equals AskRateController's."""
    rates = dict(RATES, resample_success=1e-9, plain=(0.2, 0.2, 0.2), repair_after_pass=0.2,
                 false_pass_after_pass=RATES["false_pass"])
    priors = aa.make_priors(rates, penalty, 1.3, True)
    ours = aa.AllActionsController(kind, priors, True, rates)
    theirs = AskRateController(kind, priors, True, True, plain=rates["plain"], ask_first=rates["ask_first"],
                               ask_later=rates["ask_later"], false_pass_repaired=rates["false_pass_repaired"])
    for belief, tested, feedback, history in states():
        asked = any(e["action"] == "ask" for e in history)
        args = (belief, 7 - len(history), tested, False, False, asked, tested, feedback, history)
        assert ours.choose(*args) == theirs.choose(*args)


def test_planner_writes_a_fresh_attempt_when_that_is_what_works():
    rates = dict(RATES, resample_success=0.9, plain=(0.01, 0.01, 0.01), ask_first=0.01, ask_later=0.01)
    priors = aa.make_priors(rates, 50.0, 1.3, True)
    failed = belief_after_test(initial_belief(priors), False, priors)
    args = (failed, 6, True, False, False, False, True, {"passed": False}, [{"action": "test"}])
    assert aa.AllActionsController("pomdp", priors, True, rates).choose(*args) == "resample"
    assert aa.AllActionsController("one_step_voi", priors, True, rates).choose(*args) == "resample"
    assert aa.AllActionsController("pomdp_no_resample", priors, True, rates).choose(*args) != "resample"


def test_give_up_price_moves_the_planner_from_quitting_to_trying():
    rates = dict(RATES, plain=(0.12, 0.05, 0.02), ask_first=0.13, ask_later=0.05, resample_success=0.02)
    choice = {}
    for penalty in (0.0, 50.0):
        priors = aa.make_priors(rates, penalty, 1.3, True)
        failed = belief_after_test(initial_belief(priors), False, priors)
        choice[penalty] = aa.AllActionsController("pomdp", priors, True, rates).choose(
            failed, 6, True, False, False, False, True, {"passed": False}, [{"action": "test"}])
    assert choice[0.0] == "give_up" and choice[50.0] in ("debug", "ask", "resample")


def test_planner_does_not_repair_a_first_attempt_that_passes():
    """Her model reads the test of a repair of passing code as new evidence, so with a free
    give-up it repairs every passing first attempt (A15). With the measured rates for that case
    (a wrong repair of passing code passes again) the planner submits."""
    args = lambda b: (b, 6, True, False, False, False, True, {"passed": True}, [{"action": "test"}])
    for penalty in (0.0, 25.0, 50.0):
        priors = aa.make_priors(RATES, penalty, 1.3, True)
        passed = belief_after_test(initial_belief(priors), True, priors)
        for policy in ("one_step_voi", "pomdp", "pomdp_no_ask", "pomdp_no_resample", "pomdp_no_rollback"):
            assert aa.AllActionsController(policy, priors, True, RATES).choose(*args(passed)) == "submit"
    priors = aa.make_priors(RATES, 0.0, 1.3, True)
    passed = belief_after_test(initial_belief(priors), True, priors)
    assert aa.AllActionsController("pomdp_constant", priors, True, RATES).choose(*args(passed)) == "debug"


@pytest.mark.parametrize("policy", ["pomdp", "one_step_voi", "pomdp_constant"])
def test_planner_does_not_repair_again_code_whose_repair_came_back_unchanged(tmp_path, policy):
    eager = dict(RATES, plain=(0.9, 0.9, 0.9), constant_repair=0.9, resample_success=0.01)
    agent = Agent(repairs=["bad0"], fresh=["bad1", "bad2"])  # the repair returns its input
    ep = aa.run_episode(dict(PROBLEM, human_hint=""), 0, controller(policy, hints=False, rates=eager),
                        Tape(tmp_path, "plan"), agent, Sandbox())
    assert actions(ep)[:2] == ["test", "debug"]
    assert actions(ep)[2] != "debug"  # not the same code and prompt again; new code may be repaired
    # the rule keeps trying: it is a fixed rule
    rule = aa.run_episode(dict(PROBLEM, human_hint=""), 0, controller("fixed_retry", hints=False, rates=eager),
                          Tape(tmp_path / "r", "rules"), Agent(repairs=["bad0", "bad0", "bad0"]), Sandbox())
    assert actions(rule).count("debug") == 3


def test_an_ask_lifts_the_block_on_repairing_unchanged_code():
    c = controller("pomdp", rates=dict(RATES, ask_first=0.9))
    belief = belief_after_test(initial_belief(c.priors), False, c.priors)
    feedback = {"passed": False}
    history = [{"action": "test"}, {"action": "debug"}]
    c.repair_blocked = True
    assert c.choose(belief, 5, True, False, False, False, True, feedback, history) != "debug"
    c.repair_blocked = False  # the runner clears it once the answer is in the prompt
    assert c.choose(belief, 4, True, False, False, True, True, feedback, history + [{"action": "ask"}]) == "debug"


def test_round_counts_restart_at_a_fresh_attempt():
    h = [{"action": a} for a in ("test", "debug", "test", "ask", "resample", "test", "debug")]
    assert aa.round_counts(h[:4]) == (1, 1)      # the answer is new at the next repair
    assert aa.round_counts(h[:5]) == (0, 0)      # still new after a fresh attempt
    assert aa.round_counts(h) == (1, 0)          # used once
    used = [{"action": a} for a in ("ask", "debug", "resample")]
    assert aa.round_counts(used) == (0, -1)      # used before the fresh attempt: never new again


def test_utility_in_paper_units():
    ep = {"events": [{"action": a} for a in ("test", "ask", "debug", "test", "resample", "rollback", "submit")], "gave_up": False}
    u = aa.utility(ep, True, 25.0, 1.3)
    assert u["action_cost"] == pytest.approx(2 * 2 + 2 * 4.5 + 2.75 + (5 * 1.3 + 4.5))
    assert u["utility"] == pytest.approx(100 - 50 - u["action_cost"])
    quit_ = {"events": [{"action": "test"}, {"action": "give_up"}], "gave_up": True}
    assert aa.utility(quit_, False, 25.0, 1.3)["utility"] == pytest.approx(-25 - 2)
    assert aa.utility(quit_, False, 50.0, 1.3)["utility"] == aa.utility(
        {"events": [{"action": "test"}, {"action": "submit"}], "gave_up": False}, False, 50.0, 1.3)["utility"]


# ---------------------------------------------------------------- folds and rates

def test_folds_are_balanced_within_strata_and_reproducible():
    strata = {f"p{i}": "pre_easy" if i < 23 else "post_hard" for i in range(40)}
    folds = e1.assign_folds(strata, 5, 238)
    assert folds == e1.assign_folds(dict(reversed(strata.items())), 5, 238)
    assert folds != e1.assign_folds(strata, 5, 239)
    assert sorted(sum(f == i for f in folds.values()) for i in range(5)) == [8] * 5
    for stratum in ("pre_easy", "post_hard"):
        sizes = [sum(folds[p] == i for p, s in strata.items() if s == stratum) for i in range(5)]
        assert max(sizes) - min(sizes) <= 1


def test_the_lcb_user_knows_only_tests_that_are_never_graded_or_visible():
    case = lambda i, n=1: {"input": f"[{i}]" * n, "output": "1"}
    private = [case(i) for i in range(12)] + [case(3), case(50, 300), case(20, 3), case(21), case(22, 2)]
    #          graded: 0..11                  same input as a graded test; too long; then three usable
    assert e1.user_tests([case(21)], private) == [14, 16]      # 15's input is a visible test's
    assert e1.user_tests([], private) == [14, 15, 16]
    assert e1.user_tests([], private[:12]) == []               # nothing beyond the graded tests: no user
    many = private[:12] + [case(100 + i, 1 + i) for i in range(9)]
    assert e1.user_tests([], many) == [12, 13, 14, 15, 16]     # the five shortest


def test_the_lcb_user_answers_from_its_examples_through_the_same_protocol(tmp_path):
    from repro.adapters.realistic_user import user_knowledge
    hint = e1.USER_KNOWS.format(problem="p", examples=e1.USER_EXAMPLE.format(input="[1]", expected="2"))
    assert user_knowledge(hint) == hint                        # not a HumanEvalComm description: used as is
    seen = []

    class Recorder(User):
        def complete(self, messages, seed=None, max_tokens=None):
            seen.append(messages[0]["content"])
            return super().complete(messages, seed, max_tokens)

    ep = aa.run_episode(dict(PROBLEM, human_hint=hint), 0, controller("always_ask"), Tape(tmp_path, "rules"),
                        Agent(), Sandbox(), Recorder())
    assert "ask" in actions(ep) and "expected output: 2" in seen[0]


def test_rates_count_distinct_rule_calls_by_what_they_are(tmp_path):
    tape = Tape(tmp_path, "rules")
    agent = Agent(repairs=["bad1", "pass2", "good3"])
    episode("fixed_retry", tape, agent)      # bad0 -> bad1 -> pass2 (wrong, passes) : stops
    episode("fixed_escalation", tape, Agent(repairs=["good9"]))  # shares bad0 -> bad1, then asks -> good9
    resampler = Agent(fresh=["good5"])
    resampler.generated = 1  # the first attempt is already on the tape
    episode("fixed_resample", tape, resampler)
    Tape(tmp_path, "plan").call("t/0", 0, "fresh", (), 7, lambda seed: {"code": "good7"}, {"first_attempt_passed": False})
    for entry in list(tape.calls("t/0")):
        if entry["kind"] != "ask":
            code = entry["call"]["code"]
            tape.grade("t/0", digest(code), lambda: {"passed": code.startswith("good"),
                                                      "visible_passed": code.startswith(("good", "pass")),
                                                      "hidden_passed": code.startswith("good")})
    counts = e1.count_rates(tape, ["t/0"])
    assert counts["initial_correct"] == [0, 1] and counts["false_pass"] == [0, 1]
    assert counts["plain_1"] == [0, 1] and counts["plain_2"] == [0, 1] and counts["plain_3"] == [0, 0]
    assert counts["ask_first"] == [1, 1] and counts["ask_later"] == [0, 0]
    assert counts["false_pass_repaired"] == [1, 2]       # bad1 fails, pass2 passes wrongly
    assert counts["resample_success"] == [1, 1]          # the planner-stage fresh call is not counted
    rates = e1.rates_from_counts(counts, True)
    assert rates["plain"][0] == pytest.approx(1 / 3) and rates["constant_repair"] == pytest.approx(1 / 4)


def test_a_retry_of_unchanged_code_is_not_a_repair_rate(tmp_path):
    tape = Tape(tmp_path, "rules")
    episode("fixed_retry", tape, Agent(repairs=["bad0", "good1"]))  # unchanged, then the retry fixes it
    for entry in list(tape.calls("t/0")):
        code = entry["call"]["code"]
        tape.grade("t/0", digest(code), lambda: {"passed": code.startswith("good"), "visible_passed":
                                                  code.startswith("good"), "hidden_passed": code.startswith("good")})
    counts = e1.count_rates(tape, ["t/0"])
    assert counts["plain_1"] == [0, 1] and counts["plain_2"] == [0, 0] and counts["retry_unchanged"] == [1, 1]
    assert counts["false_pass_repaired"] == [0, 1]
    assert "retry_unchanged" not in e1.rates_from_counts(counts, True)


def test_thin_later_rounds_share_a_rate_by_a_rule_fixed_beforehand():
    counts = {name: [0, 0] for name in e1.NEEDED + e1.NEEDED_ASK + e1.INFO_ONLY}
    counts.update(plain_1=[20, 100], plain_2=[4, 40], plain_3=[1, 10])
    assert e1.rates_from_counts(counts, False, 5)["plain"] == pytest.approx((21 / 102, 5 / 42, 2 / 12))
    pooled = e1.rates_from_counts(counts, False, 30)["plain"]       # round 3 is thin: rounds 2 and 3 share
    assert pooled == pytest.approx((21 / 102, 6 / 52, 6 / 52))
    assert len(set(e1.rates_from_counts(counts, False, 60)["plain"])) == 1  # still thin: one rate


# ---------------------------------------------------------------- the stages end to end

def run_cli(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["e1", *map(str, argv)])
    try:
        e1.main()
    except SystemExit as stop:
        return stop.code or 0
    return 0


class TaskAgent(Agent):
    """First attempts: wrong for odd task numbers; repairs fix them on the second try."""
    temperature, max_tokens, model = 0.7, 4000, "fake"

    def __init__(self):
        super().__init__()

    def generate_solution(self, problem, seed=None):
        n = int(problem["task_id"].split("/")[1])
        return {"code": "good" if n % 2 == 0 else f"bad{seed % 7}", "raw_response": "x"}

    def repair_solution(self, problem, code, visible_feedback, seed=None):
        if code.startswith("good"):
            return {"code": "good!" if seed % 5 else "bad-broken", "raw_response": "x"}
        return {"code": "good-fixed" if seed % 3 == 0 else code + "+r", "raw_response": "x"}


@pytest.fixture
def stages(tmp_path, monkeypatch):
    tasks = tmp_path / "tasks"
    shutil.copytree(SRC.parent / "data/fixtures", tasks)
    public = [json.loads(line) for line in (tasks / "public_tasks.jsonl").read_text().splitlines() if line.strip()]
    problem_of = {t["task_id"]: t["task_id"] for t in public}
    strata = {p: "all" for p in problem_of}
    (tasks / e1.FOLDS_FILE).write_text(json.dumps({
        "k": 5, "fold_of_problem": e1.assign_folds(strata, 5, 238), "stratum_of_problem": strata,
        "problem_of_task": problem_of, "public_sha256": e1.sha256_file(tasks / "public_tasks.jsonl")}))
    monkeypatch.setattr(e1.adapter, "make_agent", lambda *a, **k: TaskAgent())
    monkeypatch.setattr(e1.adapter, "make_user", lambda *a, **k: User())
    monkeypatch.setattr(e1.adapter, "make_sandbox", lambda *a, **k: Sandbox())
    monkeypatch.setattr(e1, "HEC_BENCHMARK", "original_smoke_fixture_NOT_HUMANEVAL")  # so the fixtures have a user
    monkeypatch.setattr(e1, "grade_available_tests", lambda task, code, withheld, sandbox: {
        "passed": code.startswith("good"), "visible_result": {"passed": code.startswith("good")},
        "withheld_result": {"passed": code.startswith("good")}})
    return tasks, tmp_path / "out"


def test_stages_end_to_end(stages, monkeypatch):
    tasks, out = stages
    common = ("--tasks-dir", tasks, "--out", out)
    assert run_cli(monkeypatch, "plan", *common, "--model", "fake") != 0          # no rates yet
    assert run_cli(monkeypatch, "rules", *common, "--model", "fake", "--repeats", "2") == 0
    made = json.loads(sorted((out / "manifests").glob("rules_*"))[-1].read_text())["tape"]
    assert made["calls_made"] > 0
    assert run_cli(monkeypatch, "rules", *common, "--model", "fake", "--repeats", "2") == 0   # resumes: nothing to do
    assert run_cli(monkeypatch, "fit", *common) != 0                                # thin support is refused
    assert run_cli(monkeypatch, "fit", *common, "--allow-thin") == 0
    folds = json.loads((tasks / e1.FOLDS_FILE).read_text())
    for fold in range(5):
        fit = json.loads((out / "fit" / f"fold_{fold}.json").read_text())
        held = {p for p, f in folds["fold_of_problem"].items() if f == fold}
        assert set(fit["held_out_problems"]) == held and not held & set(fit["train_problems"])
    assert run_cli(monkeypatch, "plan", *common, "--model", "fake", "--repeats", "2") != 0   # thin fits need the flag
    assert run_cli(monkeypatch, "plan", *common, "--model", "fake", "--repeats", "2", "--allow-thin",
                   "--give-up", "0", "50") == 0
    assert run_cli(monkeypatch, "export", *common, "--give-up", "0", "50") == 0
    rows = [json.loads(line) for line in gzip.open(out / "episodes.jsonl.gz", "rt")]
    by = {}
    for r in rows:
        by.setdefault((r["kind"], r["policy"], r["give_up_penalty"]), []).append(r)
    assert {k[1] for k in by if k[0] == "plan"} == set(aa.PLANNERS)
    assert {k[1] for k in by if k[0] == "rules"} == set(aa.RULES) | set(aa.PROBES)
    n = 5 * 2
    assert all(len(v) == n for k, v in by.items() if k[1] != "probe_repair_pass")
    # a rule's actions are the same at every give-up price; only its utility changes
    for policy in aa.RULES:
        for a, b in zip(by[("rules", policy, 0.0)], by[("rules", policy, 50.0)]):
            assert a["actions"] == b["actions"] and a["utility"] >= b["utility"]
    # every policy starts from the same first attempt of a (task, repeat)
    first = {}
    for r in rows:
        first.setdefault((r["task_id"], r["repeat"]), set()).add(r["initial_correct"])
    assert all(len(v) == 1 for v in first.values())
    assert "prompt" not in json.dumps(rows) and all("def " not in json.dumps(r) for r in rows)
    # rules cannot be run after the planners on the same (task, repeat): the rates would miss calls
    sorted((out / "episodes" / "rules").glob("*.r0.json"))[0].unlink()
    assert run_cli(monkeypatch, "rules", *common, "--model", "fake", "--repeats", "2", "--no-grade") != 0
    assert run_cli(monkeypatch, "fit", *common) != 0   # and a fit with unfinished training tasks is refused
