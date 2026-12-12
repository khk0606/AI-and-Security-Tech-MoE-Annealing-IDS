"""Integration checks for the single entry point; all training data is synthetic."""
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ranking_io import load_feature_ranking


class MainIntegrationTests(unittest.TestCase):
    def run_cli(self, args, cwd=None):
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        proc = subprocess.run([sys.executable, str(ROOT/"main.py"), *args],
                              cwd=cwd, env=env, text=True, capture_output=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return proc

    def test_company_schema_train_and_reload(self):
        rng=np.random.default_rng(33)
        n=500
        df=pd.DataFrame({
            "row_id":np.arange(n), "bytes_sent":rng.normal(size=n),
            "packet_count":rng.integers(1,50,n), "session_seconds":rng.random(n),
            "protocol_name":rng.choice(["tcp","udp"],n),
            "client_ip":rng.choice(["hostA","hostB","hostC"],n),
        })
        df["is_attack"]=np.where(df["bytes_sent"]>0,"attack","normal")
        config=json.loads((ROOT/"configs/company_example.json").read_text())
        config["n_repeats"]=1
        config["gate_params"].update(max_iter=8,min_samples_leaf=3,early_stopping=False)
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);df.to_csv(p/"input.csv",index=False)
            (p/"config.json").write_text(json.dumps(config))
            self.run_cli(["train-moe","--data",str(p/"input.csv"),
                          "--config",str(p/"config.json"),"--output",str(p/"out")])
            out=p/"out"
            ranking=load_feature_ranking(out/"moe_feature_importance_37.csv")
            self.assertEqual(len(ranking),5)
            self.assertNotIn("row_id",ranking["변수"].tolist())
            self.assertNotIn("is_attack",ranking["변수"].tolist())
            manifest=json.loads((out/"annealing_input.json").read_text())
            self.assertIsNone(manifest["initial_k"])
            self.assertEqual(manifest["n_features"],5)
            self.assertIn("not_run",manifest["status"])
            metadata=json.loads((out/"metadata.json").read_text())
            self.assertFalse(metadata["test_evaluated"])
            self.assertEqual(len(metadata["feature_groups"]),3)
            # A fresh interpreter can load the script-mode checkpoint when the
            # MoE module's directory is on sys.path, as documented.
            code="import joblib,pandas as pd; m=joblib.load('out/model.joblib'); d=pd.read_csv('input.csv'); assert m.predict_proba(d.head()).shape==(5,2)"
            env=dict(os.environ,PYTHONPATH=str(ROOT),OMP_NUM_THREADS="1")
            proc=subprocess.run([sys.executable,"-c",code],cwd=p,env=env,capture_output=True,text=True)
            self.assertEqual(proc.returncode,0,proc.stderr)

    def test_legacy_37_schema_retains_all_groups(self):
        from MoE import GenericMoE,MoEConfig
        config=json.loads((ROOT/"configs/nf_unsw37.json").read_text())
        config["gate_params"].update(max_iter=8,min_samples_leaf=3,early_stopping=False)
        rng=np.random.default_rng(3);n=500
        df=pd.DataFrame({c:rng.random(n) for c in config["feature_columns"]})
        for c in config["frequency_columns"]:df[c]=rng.choice(["sourceA","sourceB","sourceC"],n)
        for c in config["categorical_columns"]:df[c]=rng.choice([0,1,2],n)
        df["FLOW_DURATION_MILLISECONDS"]=df["FLOW_DURATION_MILLISECONDS"].map(lambda x:f"{x} ms")
        df["Label"]=(df["OUT_BYTES"]>.5).astype(int)
        df["Attack"]=np.where(df["Label"],"some_attack","Benign")
        # Extra raw feature is ignored only because the legacy preset explicitly
        # declares its 37-feature universe, not because generic code hardcodes it.
        df["excluded_original_feature"]=rng.normal(size=n)
        model=GenericMoE(MoEConfig.from_dict(config)).fit(df)
        ranking=model.rank_features()
        self.assertEqual(len(ranking),37)
        self.assertEqual(len(model.experts_),9)
        self.assertEqual(set(ranking["변수"]),set(config["feature_columns"]))
        self.assertNotIn("Attack",model.features_)
        self.assertNotIn("excluded_original_feature",model.features_)
        self.assertTrue(np.isfinite(ranking["AP 감소량"]).all())

    def test_package_import_main_without_training(self):
        env=dict(os.environ,PYTHONPATH=str(ROOT.parent))
        code="import moe_pipeline.main; from moe_pipeline.MoE import GenericMoE; assert callable(moe_pipeline.main.main)"
        proc=subprocess.run([sys.executable,"-c",code],cwd=ROOT.parent,env=env,capture_output=True,text=True)
        self.assertEqual(proc.returncode,0,proc.stderr)


if __name__ == "__main__":
    unittest.main()
