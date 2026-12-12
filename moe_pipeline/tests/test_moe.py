"""Small synthetic checks only; no real-company data or full notebook training."""
from pathlib import Path
import sys
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from MoE import GenericMoE, MoEConfig, RANKING_COLUMNS, _positive_probability


def sample_data(n=600):
    rng = np.random.default_rng(10)
    signal = rng.normal(size=n)
    df = pd.DataFrame({
        "different_bytes": signal,
        "noise_value": rng.normal(size=n),
        "company_protocol": rng.choice(["tcp", "udp", "other"], n),
        "company_src": rng.choice(["host_a", "host_b", "host_c"], n),
        "is_attack": np.where(signal + .15 * rng.normal(size=n) > 0, "attack", "normal"),
        "do_not_use": "metadata",
    })
    # Repeated full input rows must never cross splits.
    return pd.concat([df, df.iloc[:20]], ignore_index=True)


def config(**extra):
    values = dict(
        target="is_attack", positive_label="attack", exclude_columns=["do_not_use"],
        frequency_columns=["company_src"], categorical_columns=["company_protocol"],
        expert_params={"max_depth": 4},
        gate_params={"max_iter": 8, "max_leaf_nodes": 7, "min_samples_leaf": 3, "early_stopping": False},
    )
    values.update(extra)
    return MoEConfig(**values)


class MoETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = sample_data()
        cls.model = GenericMoE(config(n_repeats=2)).fit(cls.data)
        cls.ranking = cls.model.rank_features()

    def test_generic_schema_and_legacy_ranking_format(self):
        self.assertEqual(self.model.features_, list(self.data.columns[:4]))
        self.assertEqual(list(self.ranking), RANKING_COLUMNS)
        self.assertEqual(self.ranking["순위"].tolist(), [1, 2, 3, 4])
        self.assertEqual(set(self.ranking["변수"]), set(self.model.features_))
        self.assertTrue(np.isfinite(self.ranking["AP 감소량"]).all())
        self.assertEqual(self.ranking.iloc[0]["변수"], "different_bytes")
        self.assertEqual(self.model.metadata_["permutation_repeats"], 2)
        self.assertFalse(self.model.metadata_["test_evaluated"])

    def test_duplicate_rows_and_indices_are_disjoint(self):
        indices = self.model.split_indices_
        self.assertEqual(set(indices), {"train", "gate", "rank", "test"})
        for i, (name, idx) in enumerate(indices.items()):
            for name2, idx2 in list(indices.items())[i+1:]:
                self.assertFalse(set(idx) & set(idx2), (name, name2))
                self.assertFalse(set(self.model.row_groups_[idx]) & set(self.model.row_groups_[idx2]))
        self.assertEqual(sum(map(len, indices.values())), len(self.data))

    def test_encodings_use_only_training_rows(self):
        train = self.model.split_indices_["train"]
        expected = self.data.iloc[train]["company_src"].astype("string").value_counts(normalize=True).to_dict()
        self.assertEqual(self.model.frequency_maps_["company_src"], expected)
        new = self.data.iloc[:5].copy()
        new["company_src"] = "previously_unseen_host"
        new["company_protocol"] = "previously_unseen_protocol"
        new["noise_value"] = np.inf
        encoded = self.model.encode_frame(new)
        self.assertTrue(encoded["company_src"].eq(0).all())
        self.assertTrue(encoded["noise_value"].isna().all())
        pred = self.model.predict_proba(new)
        self.assertEqual(pred.shape, (5, 2))
        np.testing.assert_allclose(pred.sum(axis=1), 1)

    def test_save_load_keeps_inference_but_not_training_rows(self):
        before = self.model.predict_proba(self.data.iloc[:15])
        with tempfile.TemporaryDirectory() as tmp:
            self.model.save(tmp)
            loaded = joblib.load(Path(tmp) / "model.joblib")
            np.testing.assert_allclose(loaded.predict_proba(self.data.iloc[:15]), before)
            self.assertFalse(hasattr(loaded, "X_raw_"))
            self.assertFalse(hasattr(loaded, "y_"))
            self.assertTrue((Path(tmp) / "metadata.json").exists())
            with np.load(Path(tmp) / "split_indices.npz") as splits:
                for name, idx in self.model.split_indices_.items():
                    np.testing.assert_array_equal(splits[name], idx)
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                loaded.rank_features()

    def test_group_configuration_is_explicit(self):
        groups = {"volume": ["different_bytes", "noise_value"], "protocol": ["company_protocol"], "address": ["company_src"]}
        model = GenericMoE(config(feature_groups=groups)).fit(self.data)
        self.assertEqual(model.feature_groups_, groups)
        self.assertEqual(len(model.experts_), 3)
        for groups in [
            {"missing": ["different_bytes"]},
            {"duplicate1": list(self.data.columns[:4]), "duplicate2": ["company_src"]},
            {"unknown": list(self.data.columns[:4]) + ["not_a_column"]},
        ]:
            with self.assertRaisesRegex(ValueError, "cover every"):
                GenericMoE(config(feature_groups=groups)).fit(self.data)

    def test_invalid_config_is_not_silently_accepted(self):
        for values in [
            {"target": "is_attack", "unknown_option": True},
            {"target": "is_attack", "n_repeats": 0},
            {"target": "is_attack", "n_repeats": True},
            {"target": "is_attack", "exclude_columns": "not a list"},
            {"target": "is_attack", "frequency_columns": ["x"], "numeric_columns": ["x"]},
        ]:
            with self.assertRaises(ValueError):
                MoEConfig.from_dict(values)

    def test_target_and_feature_validation(self):
        for data, cfg, message in [
            (self.data.drop(columns="is_attack"), config(), "target"),
            (self.data.assign(is_attack="normal"), config(), "two target classes"),
            (self.data, config(positive_label="not_present"), "positive_label"),
            (self.data, config(feature_columns=["is_attack", "different_bytes"]), "cannot be features"),
            (self.data, config(feature_columns=["do_not_use", "different_bytes"]), "cannot be features"),
            (self.data, config(feature_columns=["nonexistent"]), "Missing configured"),
        ]:
            with self.assertRaisesRegex(ValueError, message):
                GenericMoE(cfg).fit(data)
        nan_data = self.data.copy()
        nan_data.loc[0, "is_attack"] = None
        with self.assertRaisesRegex(ValueError, "missing"):
            GenericMoE(config()).fit(nan_data)
        duplicate = self.data.copy()
        duplicate.columns = ["same"] * len(duplicate.columns)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            GenericMoE(config()).fit(duplicate)

    def test_class_probability_order_uses_classes(self):
        class ReversedClassifier:
            classes_ = np.array([1, 0])
            def predict_proba(self, data):
                return np.array([[.8, .2], [.4, .6]])
        np.testing.assert_allclose(_positive_probability(ReversedClassifier(), None), [.8, .4])

    def test_minimum_groups_checked(self):
        few = self.data.iloc[:2].copy()
        few["is_attack"] = ["normal", "attack"]
        with self.assertRaisesRegex(ValueError, "10 distinct"):
            GenericMoE(config()).fit(few)

    def test_another_feature_count_and_zero_positive_label(self):
        rng = np.random.default_rng(25)
        data = pd.DataFrame(rng.normal(size=(600, 7)), columns=[f"sensor_{i}" for i in range(7)])
        data["business_target"] = np.where(data["sensor_0"] > 0, 0, 1)
        model = GenericMoE(MoEConfig(
            target="business_target", positive_label=0,
            expert_params={"max_depth": 4},
            gate_params={"max_iter": 8, "max_leaf_nodes": 7, "min_samples_leaf": 3, "early_stopping": False},
        )).fit(data)
        ranking = model.rank_features()
        self.assertEqual(len(ranking), 7)
        self.assertEqual(len(model.experts_), 1)
        self.assertTrue(np.array_equal(model.y_, data["business_target"].eq(0).astype("int8")))
        self.assertEqual(ranking.iloc[0]["변수"], "sensor_0")

    def test_ranking_is_reproducible_without_mutating_input(self):
        before = self.data.copy(deep=True)
        result = self.model.rank_features()
        pd.testing.assert_frame_equal(result, self.ranking)
        pd.testing.assert_frame_equal(self.data, before)


if __name__ == "__main__":
    unittest.main()
