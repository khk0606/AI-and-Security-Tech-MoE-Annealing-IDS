import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ranking_io import (
    RANKING_COLUMNS, load_feature_ranking, prepare_annealing_input,
    save_feature_ranking, validate_ranking,
)


class RankingContractTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame([
            [1, "feature_a", "numeric", .3],
            [2, "NA", "categorical", 0],
            [3, "feature_c", "numeric", -.01],
        ], columns=RANKING_COLUMNS)

    def test_csv_roundtrip_keeps_names_zero_and_negative(self):
        with tempfile.TemporaryDirectory() as folder:
            path = save_feature_ranking(self.frame(), Path(folder)/"ranking.csv")
            self.assertTrue(path.read_bytes().startswith(b"\xef\xbb\xbf"))
            actual = load_feature_ranking(path)
            pd.testing.assert_frame_equal(actual, self.frame(), check_dtype=False)

    def test_initial_k_is_explicit_not_implicitly_15(self):
        out = prepare_annealing_input(self.frame())
        self.assertIsNone(out["initial_k"])
        self.assertIsNone(out["initial_features"])
        out = prepare_annealing_input(self.frame(), 2)
        self.assertEqual(out["initial_features"], ["feature_a", "NA"])
        self.assertEqual(out["remaining_features"], ["feature_c"])
        self.assertIn("not_run", out["status"])
        for k in (0,4,-1):
            with self.assertRaises(ValueError):prepare_annealing_input(self.frame(), k)

    def test_shared_precision_is_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"precise.csv"
            path.write_text("순위,변수,전문가 그룹,AP 감소량\n1,a,g,0.24935841706375828\n",encoding="utf-8-sig")
            value=load_feature_ranking(path).iloc[0]["AP 감소량"]
            self.assertEqual(value,float("0.24935841706375828"))

    def test_rejects_bad_rankings(self):
        bads=[]
        f=self.frame();f.loc[1,"순위"]=1;bads.append(f)
        f=self.frame();f["순위"]=f["순위"].astype(float);f.loc[1,"순위"]=1.5;bads.append(f)
        f=self.frame();f.loc[1,"변수"]="feature_a";bads.append(f)
        f=self.frame();f.loc[1,"AP 감소량"]=float("nan");bads.append(f)
        f=self.frame();f.loc[2,"AP 감소량"]=1;bads.append(f)
        f=self.frame().drop(columns="전문가 그룹");bads.append(f)
        for f in bads:
            with self.assertRaises((ValueError,TypeError)):validate_ranking(f)
        with self.assertRaises(ValueError):validate_ranking(self.frame(), ["other"])

    def test_order_follows_rank_not_file_order(self):
        result=validate_ranking(self.frame().iloc[::-1])
        self.assertEqual(result["순위"].tolist(),[1,2,3])

    def test_import_main_does_not_read_data_or_train(self):
        module=importlib.import_module("main")
        self.assertTrue(callable(module.main))

    def test_existing_csv_cli_has_no_training_requirement(self):
        with tempfile.TemporaryDirectory() as folder:
            source=save_feature_ranking(self.frame(),Path(folder)/"source.csv")
            dest=Path(folder)/"out"
            proc=subprocess.run([
                sys.executable,str(ROOT/"main.py"),"use-ranking",
                "--ranking-csv",str(source),"--output",str(dest),"--initial-k","2",
            ],capture_output=True,text=True)
            self.assertEqual(proc.returncode,0,proc.stderr)
            pd.testing.assert_frame_equal(load_feature_ranking(dest/"moe_feature_importance_37.csv"),self.frame(),check_dtype=False)
            manifest=json.loads((dest/"annealing_input.json").read_text())
            self.assertEqual(manifest["initial_features"],["feature_a","NA"])
            self.assertFalse((dest/"model.joblib").exists())


if __name__ == "__main__":
    unittest.main()
