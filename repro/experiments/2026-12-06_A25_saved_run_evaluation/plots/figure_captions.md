# Figure captions

**Correctness and action cost (G = 25).** R5 complete cohorts, human cost 1.3.
Each point is a policy's mean over problems; bars show the saved 95% bootstrap intervals
over problems. Correctness counts correct submissions among all episodes, including those
that give up. Action cost excludes the shared first attempt and terminal submit/give-up
charges. Coordinates are not jittered: policies with identical outcomes can overlap.
Displayed policies: Submit untested, Test only, Fixed retry, Fixed fresh attempt, Fixed escalation, Always ask, One-step VoI, POMDP.

**Planner advantage.** Paired POMDP utility minus the best fixed rule chosen on other
folds, at each give-up penalty. Bars are saved paired problem-bootstrap intervals.
Thin grey bars also show the saved Bonferroni percentile-bootstrap 95% family intervals across 6 primary comparisons; thick black bars are marginal 95% intervals. An interval containing zero does not establish an advantage or equivalence.

**Recovery actions.** Mean repairs, fresh attempts, and help requests per episode by
give-up penalty on the same R5 complete cohorts. Bars show saved 95% problem-bootstrap
intervals. Connecting lines link evaluated cost settings; they do not interpolate
unobserved trajectories. Overlapping lines can represent identical policies.

The figures read only the normalized saved summary; they make no model calls, regrade
code, or estimate unobserved policy outcomes. All policy rows, including undisplayed
ablations, are retained in `figure_data.csv`. Source hashes and limitations remain in
the input summary metadata.
