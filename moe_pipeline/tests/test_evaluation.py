"""Small synthetic tests for held-out candidate evaluation, never real traffic."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from MoE import MoEConfig
from evaluation import (
    EvaluationConfig, SubsetEvaluator, dataset_fingerprint,
    load_split_indices, select_threshold,
)


def sample_data(n=600):
    rng = np.random.default_rng(23)
    signal = rng.normal(size=n)
    frame = pd.DataFrame({
        "amount": signal,
        "latency_ms": [f"{x} ms" for x in rng.random(n)],
        "protocol": rng.choice(["tcp", "udp"], n),
        "address": rng.choice(["A", "B", "C"], n),
        "is_attack": np.where(signal > 0, "attack", "normal"),
        "row_id": np.arange(n),
    })
    return pd.concat([frame, frame.iloc[:20]], ignore_index=True)


def schema():
    return MoEConfig(
        target="is_attack", positive_label="attack", exclude_columns=["row_id"],
        frequency_columns=["address"], categorical_columns=["protocol"],
        numeric_columns=["amount", "latency_ms"],
    )


class ThresholdTests(unittest.TestCase):
    def test_binary_scores_cannot_force_exact_fpr(self):
        y=np.array([0,0,1,1])
        scores=np.array([0.,1.,1.,1.])
        threshold=select_threshold(y,scores,.1)
        self.assertTrue(np.isfinite(threshold))
        self.assertGreater(threshold,1)
        self.assertFalse((scores>=threshold).any())

    def test_maximum_recall_under_bound_and_tie_higher_threshold(self):
        y=np.array([0,0,1,1])
        scores=np.array([.1,.2,.8,.9])
        self.assertEqual(select_threshold(y,scores,0),.8)
        # Lower thresholds can add normals without adding attacks. Keep .8.
        self.assertEqual(select_threshold(y,scores,1),.8)

    def test_equal_scores_are_not_split_at_boundary(self):
        y=np.array([0,1,0,1])
        scores=np.array([.8,.8,.2,.9])
        threshold=select_threshold(y,scores,0)
        self.assertEqual(threshold,.9)
        self.assertEqual(int(np.sum((scores>=threshold)&(y==1))),1)


class EvaluatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=sample_data()

    def evaluator(self, **settings):
        values=dict(max_fpr=.25,model_params={"max_depth":4,"min_samples_leaf":2})
        values.update(settings)
        return SubsetEvaluator(self.data,schema(),EvaluationConfig(**values))

    def test_candidate_metrics_and_no_moe_training_or_test_scoring(self):
        with patch("MoE.GenericMoE.fit",side_effect=AssertionError("MoE fit is forbidden")):
            evaluator=self.evaluator()
            original=evaluator._metrics
            calls=[]
            def guard(model,indices):
                self.assertTrue(np.array_equal(indices,evaluator.split_indices_["rank"]))
                calls.append(indices)
                return original(model,indices)
            with patch.object(evaluator,"_metrics",side_effect=guard):
                metrics=evaluator(["amount"])
            self.assertEqual(len(calls),1)
        self.assertGreater(metrics["recall"],.8)
        self.assertLessEqual(metrics["fpr"],.25)
        self.assertEqual(metrics["tp"]+metrics["fn"]+metrics["tn"]+metrics["fp"],metrics["n_evaluated"])
        self.assertFalse(evaluator.metadata_["test_evaluated"])
        json.dumps(metrics,allow_nan=False)

    def test_fixed_train_subset_and_training_only_frequency_maps(self):
        evaluator=self.evaluator(max_train_rows=80)
        before=evaluator.train_indices_.copy()
        self.assertEqual(len(before),80)
        first=evaluator(["address","amount"])
        second=evaluator(["amount","address"])
        self.assertEqual(first,second)
        np.testing.assert_array_equal(before,evaluator.train_indices_)
        model=evaluator._fit_subset(["address","amount"])
        expected=evaluator.X_.iloc[before]["address"].astype("string").value_counts(normalize=True).to_dict()
        self.assertEqual(model.frequency_maps["address"],expected)
        self.assertTrue(set(before)<=set(evaluator.split_indices_["train"]))

    def test_selected_checkpoint_needs_only_selected_columns(self):
        evaluator=self.evaluator()
        with tempfile.TemporaryDirectory() as folder:
            metadata=evaluator.save_selected(["address","protocol","latency_ms"],folder)
            self.assertFalse(metadata["test_evaluated"])
            self.assertIsNone(metadata["test_metrics"])
            model=joblib.load(Path(folder)/"selected_model.joblib")
            selected=self.data[["address","protocol","latency_ms"]].iloc[:6].copy()
            selected["address"]="new_address"
            selected["protocol"]="new_protocol"
            selected["latency_ms"]="infinite ms"
            scores=model.predict_proba(selected)
            self.assertEqual(scores.shape,(6,2))
            self.assertTrue(np.isfinite(scores).all())
            np.testing.assert_allclose(scores.sum(axis=1),1)
            self.assertFalse(any(isinstance(value,pd.DataFrame) for value in vars(model).values()))
            with self.assertRaisesRegex(ValueError,"Missing selected"):
                model.predict_proba(selected.drop(columns="address"))
            saved=json.loads((Path(folder)/"selected_model_metadata.json").read_text())
            self.assertEqual(saved["n_features"],3)

    def test_test_only_on_explicit_request_then_freezes(self):
        evaluator=self.evaluator()
        with tempfile.TemporaryDirectory() as folder:
            metadata=evaluator.save_selected(["amount"],folder,evaluate_test=True)
            self.assertTrue(metadata["test_evaluated"])
            self.assertIsNotNone(metadata["test_metrics"])
            self.assertTrue(evaluator.metadata_["test_evaluated"])
            with self.assertRaisesRegex(ValueError,"frozen"):
                evaluator(["amount"])
            with self.assertRaisesRegex(ValueError,"frozen"):
                evaluator.save_selected(["amount"],folder,evaluate_test=True)

    def test_reproduced_splits_match_provided_splits_and_reject_bad_indices(self):
        evaluator=self.evaluator()
        good=evaluator.split_indices_
        provided=SubsetEvaluator(self.data,schema(),EvaluationConfig(max_fpr=.25),good)
        for name in good:np.testing.assert_array_equal(good[name],provided.split_indices_[name])
        bad={name:idx.copy() for name,idx in good.items()}
        bad["gate"][0]=bad["train"][0]
        with self.assertRaisesRegex(ValueError,"overlapping"):
            SubsetEvaluator(self.data,schema(),split_indices=bad)
        bad={name:idx.copy() for name,idx in good.items()};bad["train"]=bad["train"].astype(float)
        with self.assertRaisesRegex(ValueError,"integer"):
            SubsetEvaluator(self.data,schema(),split_indices=bad)
        bad={name:idx.copy() for name,idx in good.items()};bad["test"]=bad["test"][:-1]
        with self.assertRaisesRegex(ValueError,"cover every"):
            SubsetEvaluator(self.data,schema(),split_indices=bad)

    def test_duplicate_groups_may_not_cross_provided_splits(self):
        evaluator=self.evaluator();good={name:idx.copy() for name,idx in evaluator.split_indices_.items()}
        # Swap one duplicate with an unrelated row in another partition while
        # retaining exact index coverage and both classes in each learning split.
        for original in range(20):
            duplicate=600+original
            owner=next(k for k,idx in good.items() if duplicate in idx)
            other=next(k for k in good if k!=owner)
            destination=good[other][0]
            altered={k:idx.copy() for k,idx in good.items()}
            altered[owner][np.flatnonzero(altered[owner]==duplicate)[0]]=destination
            altered[other][0]=duplicate
            with self.assertRaisesRegex(ValueError,"Identical full-input"):
                SubsetEvaluator(self.data,schema(),split_indices=altered)
            break

    def test_invalid_subsets_and_configs(self):
        evaluator=self.evaluator()
        for subset in [[],["amount","amount"],["is_attack"],["missing"]]:
            with self.assertRaises(ValueError):evaluator(subset)
        for settings in [{"max_train_rows":1},{"max_fpr":1.1},{"random_state":True},{"unknown":1}]:
            with self.assertRaises(ValueError):EvaluationConfig.from_dict(settings)

    def test_fingerprint_records_order_labels_and_columns(self):
        evaluator=self.evaluator()
        X,y=evaluator.X_,evaluator.y_
        original=dataset_fingerprint(X,y)
        self.assertEqual(original,evaluator.metadata_["data_fingerprint"])
        self.assertNotEqual(original,dataset_fingerprint(X.iloc[::-1],y[::-1]))
        self.assertNotEqual(original,dataset_fingerprint(X,1-y))
        self.assertNotEqual(original,dataset_fingerprint(X[X.columns[::-1]],y))

    def test_load_split_indices_rejects_objects_and_wrong_keys(self):
        evaluator=self.evaluator()
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"splits.npz"
            np.savez_compressed(path,**evaluator.split_indices_)
            saved=load_split_indices(path)
            for k,idx in saved.items():np.testing.assert_array_equal(idx,evaluator.split_indices_[k])
            np.savez_compressed(path,unexpected=[1,2])
            with self.assertRaisesRegex(ValueError,"exactly"):
                load_split_indices(path)


if __name__ == "__main__":
    unittest.main()
