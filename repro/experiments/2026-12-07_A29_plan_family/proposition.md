# Fixed plans in E1's model: statements and proofs

These are the statements behind A29. They are about E1's planner model (`repro/adapters/all_actions.py`, used as an environment in `repro/rl/e1_env.py`), not about real repair. Numerical checks are in `results.md`.

## Setting

An episode starts with a first attempt, which is correct with probability $\pi_0$. The actions are:
- test, at cost $c_t$;
- repair, at cost $c_g$;
- fresh attempt, at cost $c_g$;
- ask, at cost $c_h$ (in E1 this includes the question call);
- rollback, at cost $c_{rb}$;
- submit, which pays $R\cdot\mathbb 1[\text{correct}] - C_{\text{ver}}$ and ends the episode;
- give up, which pays $-G$ and ends the episode.

The budget is 7 actions besides the ending, 3 model calls (repairs and fresh attempts), one ask and one rollback.

- **Tests.** A test of a correct version always passes ($\text{true\_pass}=1$). A wrong version passes with a false-pass rate $\varphi$ that depends on how the version was made (first or fresh attempt; repair of failing code; repair of passing code). One test per version.
- **Repairs.** A repair of a failing version is correct with a probability that depends only on:
  - $k$, the number of repairs since the last fresh attempt;
  - whether, and when, the ask was made: the first repair after the answer uses $a_1$, later repairs use $a_2$, and otherwise the rate is $p_k$.
- **Fresh attempts.** A fresh attempt is correct with probability $r$ and restarts $k$.
- **Observations.** The agent observes only the visible test results; every other action's result is known in advance. In the model a repair always returns new code.

A policy maps the history of actions and test results to an action.

**Definition (stop-on-pass).** A policy is *stop-on-pass* if it submits right after every passing test.

**Definition (plan).** A *plan* is a word $w$ over {test, repair, fresh, ask, rollback} and an ending $e\in\{\text{submit},\text{give up}\}$. Its policy runs $w$ in order. It submits at the first passing test, and it takes $e$ if $w$ (or the budget) runs out first.

## Proposition 1 (stop-on-pass policies are plans)

Every deterministic stop-on-pass policy acts as some plan. Hence the best stop-on-pass policy is the best plan. Within E1's budget, and after removing plans that are dominated in every instance of the model, there are 1,587 plans, or 405 without rollback.

*Proof.* A stop-on-pass policy continues only from histories in which every test so far has failed. On such histories, the observations are a function of the actions taken: every test result is "fail", and nothing else is observed. Induction on the step then gives the result:
- the first action $a_1$ is fixed;
- if $a_1,\dots,a_t$ are fixed along the all-fail branch, the history before step $t+1$ on that branch is fixed, and so is $a_{t+1}$;
- the episode leaves this branch only at a pass, where the policy submits, or at an ending.

So the policy is the plan $(a_1a_2\cdots, e)$.

The horizon is finite, so there is an optimal deterministic stop-on-pass policy. A randomized one is a mixture of deterministic ones, so it is worth no more than the best of them.

Pruning (costs nonnegative):
1. **Giving up right after an action other than a test.** Giving up does not depend on the code. Drop the last action: the outcome is the same and its cost is saved.
2. **Submitting right after a test.** The plan submits the same code whether the test passes or fails. Drop the test.
3. **Submitting right after an ask.** The ask does not change the code. Drop the ask.

Counting the remaining words is mechanical (`plans()` in `repro/analysis/plan_family.py`). $\square$

*Remarks.*
- $\text{true\_pass}=1$ is not needed for Proposition 1. It makes the failure branch more informative (after a failure the current version is known to be wrong), but the reduction to plans comes from stop-on-pass alone.
- The proposition says nothing about policies that act after a pass, for example giving up on a pass they distrust, or repairing passing code. Those policies are trees that branch at passes.

## Proposition 2 (tests, repairs and one ask)

Suppose plans use no fresh attempt and no rollback. Then every non-dominated plan is one of:
- submit at once;
- give up at once;
- test once (give up on a failure);
- for $n\in\{1,2,3\}$: test; on each failure repair, up to $n$ times; ask once, right after the $(j+1)$-th failing test, for some $j<n$, or never; test every repair except possibly the last; end by giving up on a failed final test, or by submitting the last repair untested.

These are the non-fresh members of A27's 35-rule family. No assumption on the rates is needed.

*Proof.* A repair needs a test result of the current code, so after the first test the word alternates test, repair, test, repair, and so on. At the end of the word the final test can be left out, and then the ending must be submit (Proposition 1, prune 1).

Now place the one ask. It does not change the code, the next test's outcome or $k$. The rates depend only on which repairs come after the ask, so two plans that differ only by where the ask sits between the same two repairs reach the same state on the failure branch.

- **Ask just before a test, or at the start.** Compare it with the plan that moves the ask to just after that test. On a pass the moved plan submits without paying $c_h$; on a failure the two plans are in the same state. So the moved plan is at least as good.
- **Ask just before an ending.** Dominated by prune 1 or prune 3.

Hence the ask sits right after a failing test and before a repair. The budget of 7 actions forces the last repair of $n=3$ with an ask to go untested. $\square$

This is why the 35 rules tie the planner wherever fresh attempts and rollback do not pay. Over 300 random instances of the model, the best of the 35 rules equals the best plan without fresh attempts or rollback exactly in all 300, with falling or arbitrary rates. With 3 calls, the family is small because the budget is small, not because the rates fall.

One caveat from the model: a fresh attempt restarts $k$ even when it is useless ($r=0$). So "fresh attempt, test, repair" buys a second chance at $p_1$, and when $p_1$ is high that can beat the plans of Proposition 2. Removing fresh attempts from the model therefore means removing the action, not just setting $r=0$.

## Proposition 3 (falling repair rates: a threshold rule, any budget)

Take plans with tested repairs only (no ask, fresh attempt or rollback), any number of calls, and any budget. Assume:
- repair rates fall: $p_1\ge p_2\ge\cdots$;
- one false-pass rate $\varphi$ for repaired code;
- $c=c_g+c_t$;
- $D:=R-C_{\text{ver}}+G-\varphi(G-C_{\text{ver}})>0$.

Let

$$p^*=\frac{c-\varphi\,(G-C_{\text{ver}})}{D}.$$

Then an optimal plan repairs exactly while $p_{k+1}>p^*$: it makes $n^*=\#\{k: p_k>p^*\}$ repairs, capped by the budget, and then gives up.

*Proof.* On the failure branch, the state after $k$ failed repairs is $k$. Stopping is worth $-G$. Compare one more tested repair, then stopping, with stopping now:

$$\Delta_k = p_{k+1}(R-C_{\text{ver}}) - (1-p_{k+1})\varphi\,C_{\text{ver}} - (1-p_{k+1})(1-\varphi)G - c + G = p_{k+1}D - c + \varphi(G-C_{\text{ver}}).$$

- $\Delta_k$ is affine in $p_{k+1}$ with slope $D>0$. So it does not increase in $k$, and once $\Delta_k\le0$ it stays $\le0$.
- The stopping problem is therefore monotone, and for monotone problems with a finite horizon the one-step look-ahead rule is optimal (Chow, Robbins and Siegmund 1971). Directly: let $k_0$ be the first $k$ with $\Delta_k\le0$ and $V_k$ the optimal value after $k$ failed repairs. Continuing from $k$ is worth $-c+p_{k+1}(R-C_{\text{ver}})-(1-p_{k+1})\varphi C_{\text{ver}}+(1-p_{k+1})(1-\varphi)V_{k+1}$.
- For $k\ge k_0$, backward induction from the horizon gives $V_k=-G$: if $V_{k+1}=-G$, continuing is worth $-G+\Delta_k\le-G$.
- For $k<k_0$, $V_{k+1}\ge-G$, so continuing is worth at least $-G+\Delta_k>-G$.

So the optimal plan stops exactly at $k_0$.
- That rule stops at the first $k$ with $\Delta_k\le0$, that is, $p_{k+1}\le p^*$. $\square$

*Check at R5's HumanEvalComm rates* (fold 0: $p=(0.184,0.061,0.045)$, $\varphi=0.078$; $R=100$, $C_{\text{ver}}=50$, $c=6.5$):
- $G=0$: $p^*=0.193$, so no repair, i.e. test once. This is the POMDP's policy at $G=0$.
- $G=25$: $p^*=0.110$, one repair.
- $G=50$: $p^*=0.065$, one repair.

With the ask available, the POMDP at $G=25$ plays the Proposition 2 plan "repair, ask, repair".

*Remarks.*
- Without falling rates, one-step look-ahead can stop too early (a low $p_2$ followed by a high $p_3$).
- **Submitting the last repair untested** is the case where an item may be taken without being inspected ("Pandora's box with nonobligatory inspection"; Doval 2018). There the optimal policy is not given by indices alone. In our data this is the rule that took the POMDP's wins at the paper's costs (A27, 35 rules).
- **Fresh attempts** restart $k$ and so open a new chain $p_1,p_2,\dots$. With them, the best plan mixes repairs and fresh attempts. The 35 rules cannot do this; plans can.

## What follows, and what does not

- **The planner is, in effect, choosing a plan.** In E1's model the POMDP's value equals the best plan's within 0.01:
  - on HumanEvalComm, at 99% of R5's fold rates × cost points × G;
  - on LCB, at 91%.
- **Cross-fitting a fixed plan matches it.** On R5's tape, the cross-fitted best plan (405 plans, no rollback) ties the POMDP in every cell of E2 and E5 on both task sets.
- **A planner can gain only by leaving the theorem's conditions.** There are three ways:
  1. *Acting after a pass.* In the model this is worth up to 1.5 points at R5's LCB rates, with $C_{\text{ver}}\ge70$ and $C_{\text{gen}}=1$, and up to 29 points in random instances with high false-pass rates and dear submission.
  2. *Observations that differ between failures*, such as error type, the number of failing tests, or code that came back unchanged. Then the failure branch splits and policies are trees. The one such observation E1 has, an unchanged repair, was worth about nothing (A27, 83 rules).
  3. *A deeper search.* Not a gain over plans, but the POMDP's depth-5 search is up to 3.4 points below the best plan in random instances.
- **Nothing here is about real repair.** A fixed plan chosen on data ties the planner because both act in, or are scored by, worlds where Proposition 1 applies. Whether real repair has structure that breaks it, for example problem-level difficulty (A9, A25), is a question about the model, not about the planner.

## References (to check before citing)

- Y. S. Chow, H. Robbins and D. Siegmund, *Great Expectations: The Theory of Optimal Stopping*, 1971 (monotone stopping problems).
- M. L. Weitzman, "Optimal search for the best alternative", *Econometrica* 47, 1979 (Pandora's box).
- L. Doval, "Whether or not to open Pandora's box", *Journal of Economic Theory* 175, 2018 (nonobligatory inspection).
- J. C. Gittins, "Bandit processes and dynamic allocation indices", *JRSS B* 41, 1979 (index policies; deteriorating arms).
- J. B. Kadane and H. A. Simon, "Optimal strategies for a class of constrained sequential problems", *Annals of Statistics* 5, 1977 (search ordered by success-to-cost ratio).
