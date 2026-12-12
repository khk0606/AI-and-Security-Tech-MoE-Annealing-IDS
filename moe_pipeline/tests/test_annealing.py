"""Controlled evaluator tests: no real dataset training and no final-test access."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from annealing import AnnealingConfig, AnnealingSelector, run_annealing
from ranking_io import RANKING_COLUMNS, save_feature_ranking


def ranking(names):
    return pd.DataFrame([
        [i + 1, name, "example", .5 - .1 * i]
        for i, name in enumerate(names)
    ], columns=RANKING_COLUMNS)


def metrics(recall=.99, fpr=.001, node_count=5):
    return dict(recall=recall, fpr=fpr, precision=.98, f1=.985,
                ap=.995, threshold=.3, node_count=node_count)


class AnnealingTests(unittest.TestCase):
    def test_finds_low_rank_feature_and_changes_feature_count(self):
        # The useful feature is outside the initial top-2 list and even has a
        # negative permutation score. It must not be permanently excluded.
        r=ranking(["noise1","noise2","noise3","signal"])
        r.loc[3,"AP 감소량"]=-.1
        calls=[]
        def evaluator(features):
            calls.append(tuple(features))
            return metrics(recall=.99 if "signal" in features else .2,
                           node_count=2 * len(features) + 1)
        cfg=AnnealingConfig(initial_k=2,max_evaluations=30,max_proposals_multiplier=100,random_state=42)
        result=run_annealing(r,evaluator,cfg)
        self.assertEqual(result.status,"feasible_subset_found")
        self.assertEqual(result.selected_features,["signal"])
        self.assertEqual(result.summary["selected_k"],1)
        self.assertEqual(len(calls),len(set(calls)))
        self.assertLessEqual(len(calls),cfg.max_evaluations)
        self.assertEqual(result.history[0]["reason"],"full_baseline")
        self.assertEqual(result.history[1]["features"],["noise1","noise2"])
        self.assertTrue(result.history[-1]["sigma"]<=cfg.sigma_start)
        self.assertFalse(result.summary["test_evaluated"])

    def test_determinism_and_unique_evaluation_budget(self):
        r=ranking([f"f{i}" for i in range(8)])
        cfg=AnnealingConfig(initial_k=3,max_evaluations=7,batch_size=4,random_state=9)
        def run():
            calls=[]
            def evaluator(features):
                calls.append(tuple(features));return metrics(node_count=len(features))
            return run_annealing(r,evaluator,cfg),calls
        a,ca=run();b,cb=run()
        self.assertEqual(a.to_dict(),b.to_dict())
        self.assertEqual(ca,cb)
        self.assertEqual(a.summary["unique_evaluations"],len(ca))
        self.assertEqual(len(ca),7)
        self.assertEqual(a.summary["stop_reason"],"evaluation_budget")

    def test_infeasible_candidates_are_not_returned_as_selection(self):
        result=run_annealing(ranking(["a","b","c"]),lambda f:metrics(fpr=.5),
                             AnnealingConfig(initial_k=2,max_evaluations=30,max_fpr=.1))
        self.assertEqual(result.status,"no_feasible_subset")
        self.assertIsNone(result.selected_features)
        self.assertIsNone(result.selected_metrics)
        self.assertTrue(all(not row["feasible"] for row in result.history))

    def test_full_reference_outside_bounds_cannot_win(self):
        def evaluator(f):return metrics(recall=.99 if len(f)==3 else .1)
        result=run_annealing(ranking(["a","b","c"]),evaluator,
                             AnnealingConfig(initial_k=1,max_features=2,max_evaluations=20))
        self.assertEqual(result.status,"no_feasible_subset")
        baseline=result.history[0]
        self.assertTrue(baseline["performance_feasible"])
        self.assertFalse(baseline["within_feature_bounds"])
        self.assertFalse(baseline["feasible"])
        for row in result.history[1:]:self.assertLessEqual(row["n_features"],2)

    def test_full_only_and_reference_only_budget(self):
        result=run_annealing(ranking(["a","b"]),lambda f:metrics(),
                             AnnealingConfig(initial_k=1,max_evaluations=1))
        self.assertEqual(result.status,"full_features_only")
        self.assertEqual(result.selected_features,["a","b"])
        self.assertEqual(len(result.history),1)

    def test_single_feature_and_fixed_size_space_terminate(self):
        one=run_annealing(ranking(["a"]),lambda f:metrics(),AnnealingConfig(initial_k=1,max_evaluations=100))
        self.assertEqual(one.summary["unique_evaluations"],1)
        self.assertEqual(one.summary["stop_reason"],"search_space_exhausted")
        fixed=run_annealing(ranking(["a","b","c"]),lambda f:metrics(),
                            AnnealingConfig(initial_k=2,min_features=2,max_features=2,max_evaluations=100))
        self.assertEqual(len(fixed.selected_features),2)
        self.assertLessEqual(fixed.summary["actual_proposals"],fixed.summary["proposal_limit"])
        self.assertTrue(all(row["n_features"]==2 for row in fixed.history[1:]))

    def test_cache_and_proposal_cap_on_duplicate_dominated_search(self):
        r=ranking(["a","b","c","d","e","f"])
        calls=[]
        def evaluator(features):calls.append(tuple(features));return metrics()
        result=run_annealing(r,evaluator,AnnealingConfig(
            initial_k=1,max_evaluations=100,sigma_start=.001,sigma_end=.001,
            probability_floor=1e-6,max_proposals_multiplier=1))
        self.assertGreater(result.summary["cache_hits"],0)
        self.assertEqual(len(calls),len(set(calls)))
        self.assertLessEqual(result.summary["actual_proposals"],100)
        self.assertIn(result.summary["stop_reason"],["proposal_limit","search_space_exhausted","evaluation_budget"])

    def test_absolute_recall_floor_is_enforced(self):
        result=run_annealing(ranking(["a","b"]),lambda f:metrics(recall=.5),
                             AnnealingConfig(initial_k=1,min_recall=.9,max_evaluations=8))
        self.assertEqual(result.required_recall,.9)
        self.assertEqual(result.status,"no_feasible_subset")

    def test_bad_metrics_and_config_fail_loudly(self):
        for cfg in [{}, {"initial_k":True}, {"initial_k":0},
                    {"initial_k":1,"sigma_end":2}, {"initial_k":1,"max_fpr":float("nan")},
                    {"initial_k":1,"learning_rate":0}, {"initial_k":1,"probability_floor":.5},
                    {"initial_k":1,"unknown":3}]:
            with self.assertRaises((ValueError,TypeError)):AnnealingConfig.from_dict(cfg)
        for bad in [{"ap":.99},metrics(recall=float("nan")),metrics(fpr=-.1),
                    dict(metrics(),threshold=float("inf")),dict(metrics(),diagnostic=float("nan"))]:
            with self.assertRaises(ValueError):
                run_annealing(ranking(["a","b"]),lambda f:bad,AnnealingConfig(initial_k=1))
        with self.assertRaises(ValueError):
            run_annealing(ranking(["a","b"]),lambda f:metrics(),AnnealingConfig(initial_k=3))

    def test_csv_input_and_result_exports_are_unambiguous(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            source=save_feature_ranking(ranking(["a","b"]),root/"ranking.csv")
            result=run_annealing(source,lambda f:metrics(fpr=.9),AnnealingConfig(initial_k=1,max_evaluations=8))
            output=root/"result";result.save(output)
            payload=json.loads((output/"annealing_result.json").read_text())
            self.assertEqual(payload["status"],"no_feasible_subset")
            selected=pd.read_csv(output/"selected_features.csv",encoding="utf-8-sig")
            self.assertTrue(selected.empty)
            self.assertEqual(list(selected),["변수","MoE 순위"])
            history=pd.read_csv(output/"search_history.csv",encoding="utf-8-sig")
            self.assertEqual(len(history),len(result.history))
            self.assertIsInstance(json.loads(history.iloc[0]["features"]),list)
            with self.assertRaises(FileExistsError):result.save(output)
            stale=root/"stale";stale.mkdir();(stale/"selected_model.joblib").write_bytes(b"old")
            with self.assertRaises(FileExistsError):result.save(stale)


if __name__=="__main__":unittest.main()
