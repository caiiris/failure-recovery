"""Check that cost panels compare the same grid on one honest color scale."""
import copy

import pytest

from repro.analysis.measured_cost_figures import cell_edges, panel_data


def report(dataset, offset=0):
    return {"kind":"recorded_fixed_rule_cost_sweep_v1", "dataset":dataset, "n_problems":2,
            "fixed_costs":{"reward":100,"human_cost":6.5},"cost_units":"points",
            "grid":[{"verify_cost":v,"model_cost":m,"give_up_penalty":g,
                     "crossfit_best":{"mean_utility":v-m+offset},
                     "policies":{"test_only":{"mean_utility":0}}}
                    for v in (5,50) for m in (1,10) for g in (0,25,50)]}


def test_difference_and_shared_zero_centered_color_range_use_all_panels():
    data = panel_data([report("humanevalcomm"),report("lcb_user",10)])
    assert data["verify_costs"] == [5,50] and data["model_costs"] == [1,10]
    assert data["penalties"] == [0,25,50]
    assert data["panels"][0]["matrices"][0].tolist() == [[4,49],[-5,40]]
    assert data["color_limit"] == 59
    assert cell_edges([1,4.5,10]).tolist() == [-.75,2.75,7.25,12.75]


def test_missing_duplicate_or_inconsistent_grid_is_rejected():
    first,second = report("humanevalcomm"),report("lcb_user")
    missing = copy.deepcopy(second)
    missing["grid"].pop()
    with pytest.raises(ValueError,match="missing"):
        panel_data([first,missing])
    duplicate = copy.deepcopy(second)
    duplicate["grid"].append(duplicate["grid"][0])
    with pytest.raises(ValueError,match="Duplicate"):
        panel_data([first,duplicate])
    different = copy.deepcopy(second)
    different["fixed_costs"]["human_cost"] = 1
    with pytest.raises(ValueError,match="identical"):
        panel_data([first,different])
