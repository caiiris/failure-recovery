from repro.analysis import efficacy_sweep as es


def test_scaling_touches_repair_and_ask_only_and_caps():
    base = es.scaled_spec("hec", 0, 1.0, 25.0).rates
    big = es.scaled_spec("hec", 0, 4.0, 25.0).rates
    assert big["plain"][0] == min(0.95, 4 * base["plain"][0])
    assert big["ask_first"] == 0.95
    for unchanged in ("resample_success", "initial_correct", "false_pass", "preserve_correct"):
        assert big[unchanged] == base[unchanged]


def test_one_job_runs():
    r = es.run(("lcb_user", 0, 1.0, 0.0, 50, False))
    assert r["best_rule"] in {"f_test_once", "give_up_now", "f_submit_untested"} or r["best_rule"].startswith("f_")
    assert r["pomdp_minus_best_rule"]["lo"] <= r["pomdp_minus_best_rule"]["mean"] <= r["pomdp_minus_best_rule"]["hi"]
