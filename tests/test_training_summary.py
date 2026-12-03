"""Manufactured in-memory accounting examples; no real figures are produced."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from summarize_training import known_total, summarize_loaded, main


def example():
    manifest = {"requested_model":"qwen-schema-only", "decoding":{"temperature":.2,"max_tokens":512},
                "collection_status":"complete","primary_target_count":2,"max_repairs":3,
                "selected_checkpoints":[{}],"branch_continuations":1,
                "split_manifest":{"benchmark":"MANUFACTURED_TEST_RECORDS"}}

    def call(identifier, cost=None):
        return {"model":"qwen-schema-only", "response_id":identifier,
                "usage":{"prompt_tokens":10,"completion_tokens":5},
                "latency_seconds":.1,"cost_usd":cost}

    def version(number, source_call, visible, action="generate", parent=None):
        return {"version":number,"action":action,"call":source_call,"code_sha256":f"hash-{number}",
                "parent_version":parent,"parent_code_sha256":"parent-hash" if parent is not None else None,
                "visible_result":{"passed":visible,"status":"completed","seconds":.01},
                "repair_context":"standard" if action == "debug" else None,"seed":number}

    def entry(task, kind, versions, labels, relative):
        trace = {"task_id":task,"trajectory_kind":kind,"versions":versions,
                 "final_version":len(versions)-1,"calibration_probe":False}
        if kind == "checkpoint_branch":
            trace["parent_checkpoint"] = {"trajectory":"trajectory000/trajectory.json","version":0,"task_id":task}
        return {"trace":trace,"path":Path("/temporary-schema-records")/relative/"trajectory.json",
                "labels":{i:{"result":{"passed":correct,"passes_all_available_assertions":correct,
                                        "status":"completed","seconds":.02,
                                        "visible_result":dict(versions[i]['visible_result']),
                                        "withheld_result":{"passed":correct or not versions[i]['visible_result']['passed'],
                                                           "status":"completed"}}}
                          for i,correct in enumerate(labels)}}

    first = entry("train/0","independent",[version(0,call("initial0",.01),False),
                                            version(1,call("repair0",.02),True,"debug",0)],
                  [False,True],"trajectory000")
    second = entry("train/1","independent",[version(0,call("initial1",.01),True)],
                   [True],"trajectory001")
    branch = entry("train/0","checkpoint_branch",[version(0,None,False,"restore_checkpoint"),
                                                   version(1,call("probe0"),False,"debug",0)],
                   [False,False],"branches/checkpoint000-branch0")
    return manifest,[first,second,branch],{}, {}, {"actual_model_calls":4}


class TrainingSummaryTests(unittest.TestCase):
    def test_primary_accuracy_excludes_branch_probes_and_uses_wrong_start_denominator(self):
        report,rows = summarize_loaded(*example())
        self.assertEqual(report["primary"]["n_independent_tasks"],2)
        self.assertEqual(report["primary"]["initial_correctness"],.5)
        self.assertEqual(report["primary"]["final_correctness"],1)
        self.assertEqual(report["primary"]["initially_incorrect_count"],1)
        self.assertEqual(report["primary"]["recovery_success"],1)
        self.assertEqual(report["trajectory_counts"],{"independent":2,"checkpoint_branch":1})
        self.assertEqual(len(rows),5)
        self.assertEqual([point["correctness"] for point in report["primary"]["correctness_progression"]],[.5,1,1,1])

    def test_inherited_root_is_not_an_api_call_or_another_visible_test(self):
        report,rows = summarize_loaded(*example())
        inherited = [row for row in rows if row["visible_result_inherited"]]
        self.assertEqual(len(inherited),1)
        self.assertFalse(inherited[0]["api_call_counted"])
        self.assertIsNone(inherited[0]["visible_test_seconds"])
        self.assertEqual(report["actual_api_calls"],4)
        self.assertEqual(report["calls_and_costs_by_kind"]["independent"]["actual_api_calls"],3)
        self.assertEqual(report["calls_and_costs_by_kind"]["checkpoint_branch"]["actual_api_calls"],1)

    def test_unknown_prices_stay_unknown_with_known_subtotals_separate(self):
        report,_ = summarize_loaded(*example())
        primary = report["calls_and_costs_by_kind"]["independent"]
        branch = report["calls_and_costs_by_kind"]["checkpoint_branch"]
        self.assertAlmostEqual(primary["estimated_usd"]["total"],.04)
        self.assertIsNone(branch["estimated_usd"]["total"])
        self.assertEqual(branch["estimated_usd"]["unknown_calls"],1)
        self.assertEqual(branch["completion_tokens"]["total"],5)
        self.assertEqual(known_total([])["total"],0)
        for bad in (-1,float("nan"),float("inf")):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                known_total([bad])

    def test_no_wrong_primary_starts_means_recovery_is_undefined(self):
        data = example()
        result = data[1][0]["labels"][0]["result"]
        result.update(passed=True, passes_all_available_assertions=True)
        result['visible_result']['passed'] = True
        result['withheld_result']['passed'] = True
        report,_ = summarize_loaded(*data)
        self.assertIsNone(report["primary"]["recovery_success"])
        self.assertEqual(report["primary"]["initially_incorrect_count"],0)

    def test_duplicate_response_accounting_and_branch_attrition_are_checked(self):
        data = example()
        data[1][2]["trace"]["versions"][1]["call"] = data[1][0]["trace"]["versions"][1]["call"]
        with self.assertRaisesRegex(ValueError,"actual-call accounting"):
            summarize_loaded(*data)
        data = example()
        data[0]["branch_continuations"] = 2
        with self.assertRaisesRegex(ValueError,"Incomplete checkpoint"):
            summarize_loaded(*data)

    def test_mock_or_partial_collection_creates_no_performance_outputs(self):
        for manifest in ({"experiment_type":"MOCK_QWEN_TRAINING_COLLECTION"},
                         {"experiment_type":"REAL_QWEN_TRAINING_COLLECTION","status":"collection_error"}):
            with self.subTest(manifest=manifest),tempfile.TemporaryDirectory() as temporary:
                run_dir = Path(temporary)
                (run_dir/"manifest.json").write_text(json.dumps(manifest))
                with patch.object(sys,"argv",["summarize_training.py",str(run_dir)]),patch("summarize_training.plot_training") as plot:
                    with self.assertRaises(SystemExit) as caught:
                        main()
                self.assertEqual(caught.exception.code,2)
                plot.assert_not_called()
                self.assertFalse((run_dir/"analysis_training").exists())

    def test_csv_export_preserves_parent_labels_and_does_not_make_test_figures(self):
        report,rows = summarize_loaded(*example())
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary)
            with patch.object(sys,"argv",["summarize_training.py",str(run_dir),"--no-plots"]),patch("summarize_training.summarize_training",return_value=(report,rows)),patch("summarize_training.plot_training") as plot:
                main()
            output = run_dir/"analysis_training"
            csv = (output/"versions.csv").read_text()
            self.assertIn("parent_code_sha256",csv)
            self.assertIn("offline_all_assertions_pass",csv)
            self.assertIn("offline_withheld_pass_secondary",csv)
            self.assertIn("MANUFACTURED_TEST_RECORDS",csv)
            self.assertFalse(list(output.glob("*.png")))
            plot.assert_not_called()


if __name__ == "__main__":
    unittest.main()
