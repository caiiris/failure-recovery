from repro.new_experiment import check


def test_run_folders_follow_best_practices():
    folders, problems = check()
    assert folders
    assert not problems, "\n".join(problems)
