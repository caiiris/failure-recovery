"""A controller that tells problems apart: a hidden problem type, inferred from the episode's own tests.

Tara's controllers (and the attempt-rate wrapper) use one set of rates for every problem, so after a
visible failure they take the same action everywhere. A9 found that repair success depends on the
problem (first-repair success 5% / 22% / 62% on pre-release LCB when 0 / 1 / 2 of the problem's other
first attempts pass their visible tests). Here the problem has a hidden type z in {0, ..., n-1}, and

  P(z)                                  type shares w
  P(fresh solution correct | z)         pi_z      (first attempt and every RESAMPLE)
  P(k-th repair correct | z, wrong)     r_z,k     (k counted since the last fresh solution; the last
                                                    rate is used for every later repair)
  P(visible pass | wrong)               phi       (shared; P(visible pass | correct) = 1, the strict label)

Given z, every draw and repair is independent. The type is never observed: the controller's belief
over it comes only from the visible-test results of the versions it has made in this episode (a
fresh draw that fails makes "hard" more likely, and so on). No hidden-test result, recording label
or sibling outcome enters the controller.

Fitting: EM over problems on training data (maximum a posteriori with Beta(1, 1) on every rate and
Dirichlet(1, ..., 1) on w, several starts, best log-likelihood). Correctness labels are observed in
training, so z is the only latent variable; phi does not depend on z and is fitted directly.
Types are sorted by pi, highest first. With n_types = 1 the model is the pooled attempt-indexed one.

Planning: exact expectimax over TEST / DEBUG / RESAMPLE / SUBMIT / GIVE_UP to the end of the budget,
in paper units (repro.adapters.run.COST_COLUMNS: R, C_ver, test and call prices, give-up allowed or
not). DEBUG needs a visible failure of the current code (as in Tara's runner); repairing code that
passed is not offered. RESAMPLE is offered while `fresh_limit` fresh draws remain (a replay has only
the recorded ones). The controller plugs into repro.adapters.resample.run_trajectory; it ignores the
runner's (original, current) belief and recomputes its own from the history at every step.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from repro.adapters.costs import pick
from repro.adapters.run import COST_COLUMNS


@dataclass(frozen=True)
class LatentModel:
    w: tuple[float, ...]
    pi: tuple[float, ...]
    r: tuple[tuple[float, ...], ...]  # r[z][k]: repair k+1 since the last fresh solution
    phi: float

    def __post_init__(self):
        n = len(self.w)
        if not n or len(self.pi) != n or len(self.r) != n or len({len(x) for x in self.r}) != 1 or not self.r[0]:
            raise ValueError("w, pi and r need one entry per type and r the same number of rates per type")
        if abs(sum(self.w) - 1) > 1e-9 or min(self.w) <= 0:
            raise ValueError("w must be positive and sum to one")
        for p in (*self.pi, *(x for row in self.r for x in row), self.phi):
            if not math.isfinite(p) or not 0 < p < 1:
                raise ValueError("every probability must lie strictly between zero and one")

    @property
    def n_types(self) -> int:
        return len(self.w)

    def repair(self, z: int, k: int) -> float:
        return self.r[z][min(k, len(self.r[z]) - 1)]


# ---------------------------------------------------------------- fitting

@dataclass
class Unit:
    """One problem's training data: fresh-draw labels and (k, label) for repairs of wrong code."""
    fresh: list[bool] = field(default_factory=list)
    repairs: list[tuple[int, bool]] = field(default_factory=list)


def _counts(units, n_rates):
    f = np.array([[sum(u.fresh), len(u.fresh) - sum(u.fresh)] for u in units], dtype=float)
    r = np.zeros((len(units), n_rates, 2))
    for i, u in enumerate(units):
        for k, ok in u.repairs:
            r[i, min(k, n_rates - 1), 0 if ok else 1] += 1
    return f, r


def _loglik(f, r, w, pi, rates):
    """(units, types) log-likelihood of each unit under each type, plus log w."""
    ll = f[:, :1] * np.log(pi) + f[:, 1:] * np.log1p(-pi)
    ll = ll + np.einsum("ik,zk->iz", r[:, :, 0], np.log(rates)) + np.einsum("ik,zk->iz", r[:, :, 1], np.log1p(-rates))
    return ll + np.log(w)


def fit_em(units: list[Unit], phi: float, n_types: int = 2, n_rates: int = 2, starts: int = 20,
           iters: int = 500, seed: int = 0, tol: float = 1e-10) -> tuple[LatentModel, dict]:
    if not units:
        raise ValueError("no training units")
    f, r = _counts(units, n_rates)
    rng = np.random.default_rng(seed)
    best = None
    for s in range(starts if n_types > 1 else 1):
        q = rng.dirichlet(np.ones(n_types), len(units)) if n_types > 1 else np.ones((len(units), 1))
        prev = -np.inf
        for _ in range(iters):
            w = (q.sum(0) + 1) / (len(units) + n_types)
            pi = (q.T @ f[:, 0] + 1) / (q.T @ f.sum(1) + 2)
            rates = (np.einsum("iz,ik->zk", q, r[:, :, 0]) + 1) / (np.einsum("iz,ik->zk", q, r.sum(2)) + 2)
            ll = _loglik(f, r, w, pi, rates)
            m = ll.max(1, keepdims=True)
            total = float((m[:, 0] + np.log(np.exp(ll - m).sum(1))).sum())
            q = np.exp(ll - m)
            q /= q.sum(1, keepdims=True)
            if total - prev < tol:
                break
            prev = total
        penalty = float(np.log(pi).sum() + np.log1p(-pi).sum() + np.log(rates).sum() + np.log1p(-rates).sum()
                        + np.log(w).sum())
        if best is None or total + penalty > best[0]:
            best = (total + penalty, total, w, pi, rates)
    _, total, w, pi, rates = best
    order = np.argsort(-pi, kind="stable")
    model = LatentModel(w=tuple(float(x) for x in w[order] / w.sum()), pi=tuple(float(x) for x in pi[order]),
                        r=tuple(tuple(float(x) for x in rates[z]) for z in order), phi=phi)
    return model, {"log_likelihood": total, "units": len(units), "fresh_draws": int(f.sum()),
                   "repairs_by_round": [int(x) for x in r.sum((0, 2))]}


# ---------------------------------------------------------------- belief

def version_likelihood(c: float, outcome, phi: float) -> float:
    if outcome is None:
        return 1.0
    return c + (1 - c) * phi if outcome else (1 - c) * (1 - phi)


def current_correct(c: float, outcome, phi: float) -> float:
    if outcome is None:
        return c
    return c / (c + (1 - c) * phi) if outcome else 0.0


def versions_from_history(history: list[dict], tested: bool, feedback) -> list[list]:
    """[[origin, outcome]] per version, in order; origin ("fresh",) or ("repair", k) with k repairs
    before it since the last fresh solution; outcome True / False (visible pass / fail) or None."""
    versions = [[("fresh",), None]]
    k = 0
    for e in history:
        a = e["action"]
        if a == "test":
            versions[-1][1] = bool(e["observation"]["passed"])
        elif a == "debug":
            if e.get("same_code"):
                k += 1  # the same failing code again: a failed repair, already known to fail
                continue
            versions.append([("repair", k), None])
            k += 1
        elif a == "resample":
            versions.append([("fresh",), None])
            k = 0
        elif a != "give_up":
            raise ValueError("latent-type controller cannot interpret action " + a)
    if tested and versions[-1][1] is None and feedback is not None:
        versions[-1][1] = bool(feedback["passed"])  # a repair or draw that returned already-tested code
    return versions


def belief(model: LatentModel, versions: list[list], same_code_repairs: list[int] = ()) -> tuple:
    """(P(z), P(current correct | z), current outcome, repairs since the last fresh solution)."""
    logp = [math.log(x) for x in model.w]
    cs = []
    for z in range(model.n_types):
        for origin, outcome in versions:
            c = model.pi[z] if origin[0] == "fresh" else model.repair(z, origin[1])
            logp[z] += math.log(version_likelihood(c, outcome, model.phi))
        for k in same_code_repairs:
            logp[z] += math.log(1 - model.repair(z, k))
        origin, outcome = versions[-1]
        c = model.pi[z] if origin[0] == "fresh" else model.repair(z, origin[1])
        cs.append(current_correct(c, outcome, model.phi))
    m = max(logp)
    p = [math.exp(x - m) for x in logp]
    total = sum(p)
    return tuple(x / total for x in p), tuple(cs), versions[-1][1]


def repairs_since_fresh(history) -> int:
    k = 0
    for e in reversed(history):
        if e["action"] == "resample":
            break
        k += e["action"] == "debug"
    return k


def same_code_repairs(history) -> list[int]:
    out, k = [], 0
    for e in history:
        if e["action"] == "resample":
            k = 0
        elif e["action"] == "debug":
            if e.get("same_code"):
                out.append(k)
            k += 1
    return out


# ---------------------------------------------------------------- controller

class LatentTypeController:
    """Exact expectimax on the latent-type model, in paper units for one cost column."""

    def __init__(self, model: LatentModel, column: str, max_calls: int, fresh_limit: int, prior_fresh=()):
        """prior_fresh: visible results (True / False) of other fresh solutions to the same problem,
        known before the episode starts; they enter the type belief only."""
        self.model, self.column, self.max_calls, self.fresh_limit = model, column, max_calls, fresh_limit
        self.prior_fresh = tuple(bool(x) for x in prior_fresh)
        c = COST_COLUMNS[column]
        self.R, self.V, self.test_cost, self.call_cost, self.allow_give_up = (
            c["reward"], c["verify"], c["test"], c["model_call"], c["give_up"])
        self.resample_success = 0.5  # the runner's own (unused) belief needs a rate; decisions ignore it
        self.resample_cost = self.call_cost
        self.value = lru_cache(maxsize=200000)(self._value)
        self.last = None

    def _stop(self, pz, cz):
        submit = self.R * sum(p * c for p, c in zip(pz, cz)) - self.V
        options = [(submit, "submit")] + ([(0.0, "give_up")] if self.allow_give_up else [])
        return options

    def _options(self, pz, cz, outcome, k, calls, steps, fresh):
        m = self.model
        options = self._stop(pz, cz)
        if steps <= 0:
            return options
        if outcome is None:
            v = -self.test_cost
            for passed in (True, False):
                joint = [p * version_likelihood(c, passed, m.phi) for p, c in zip(pz, cz)]
                total = sum(joint)
                if total > 1e-12:
                    post = tuple(x / total for x in joint)
                    cpost = tuple(current_correct(c, passed, m.phi) for c in cz)
                    v += total * self.value(_key(post), _key(cpost), passed, k, calls, steps - 1, fresh)
            options.append((v, "test"))
        if calls > 0 and outcome is False:
            c2 = tuple(m.repair(z, k) for z in range(m.n_types))
            options.append((-self.call_cost + self.value(_key(pz), _key(c2), None, k + 1, calls - 1, steps - 1, fresh),
                            "debug"))
        if calls > 0 and fresh > 0:
            options.append((-self.call_cost + self.value(_key(pz), _key(m.pi), None, 0, calls - 1, steps - 1, fresh - 1),
                            "resample"))
        return options

    def _value(self, pz, cz, outcome, k, calls, steps, fresh):
        return max(v for v, _ in self._options(pz, cz, outcome, k, calls, steps, fresh))

    def state(self, remaining, tested, feedback, history):
        versions = [[("fresh",), x] for x in self.prior_fresh] + versions_from_history(history, tested, feedback)
        pz, cz, outcome = belief(self.model, versions, same_code_repairs(history))
        calls = max(0, self.max_calls - sum(e["action"] in ("debug", "resample") for e in history))
        fresh = max(0, self.fresh_limit - sum(e["action"] == "resample" for e in history))
        return pz, cz, outcome, repairs_since_fresh(history), calls, remaining, fresh

    def choose(self, belief_, remaining, tested, changed, rolled_back, asked, original_tested, feedback, history):
        pz, cz, outcome, k, calls, steps, fresh = self.state(remaining, tested, feedback, history)
        options = self._options(_key(pz), _key(cz), outcome, k, calls, steps, fresh)
        self.last = {"p_type": pz, "p_correct": sum(p * c for p, c in zip(pz, cz)), "options": options}
        return pick(options)


def _key(xs, digits: int = 12) -> tuple:
    return tuple(round(float(x), digits) for x in xs)
