"""Exercise old-ranking and new-MoE paths through the single entry point."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ranking_io import RANKING_COLUMNS


def fixture(folder):
    rng=np.random.default_rng(33);n=600
    df=pd.DataFrame({
        "row_id":np.arange(n),"bytes_sent":rng.normal(size=n),
        "packet_count":rng.integers(1,50,n),"session_seconds":rng.random(n),
        "protocol_name":rng.choice(["tcp","udp"],n),
        "client_ip":rng.choice(["hostA","hostB","hostC"],n),
    })
    df["is_attack"]=np.where(df["bytes_sent"]>0,"attack","normal")
    df.to_csv(folder/"input.csv",index=False)
    config=json.loads((ROOT/"configs/company_example.json").read_text())
    config["n_repeats"]=1
    config["gate_params"].update(max_iter=8,min_samples_leaf=3,early_stopping=False)
    (folder/"config.json").write_text(json.dumps(config))
    names=["bytes_sent","packet_count","session_seconds","protocol_name","client_ip"]
    pd.DataFrame([[i+1,n,"group",.5-i*.1] for i,n in enumerate(names)],columns=RANKING_COLUMNS).to_csv(folder/"ranking.csv",index=False,encoding="utf-8-sig")
    search={"max_fpr":.3,"max_recall_drop":.2,"min_recall":.5,"batch_size":4}
    (folder/"search.json").write_text(json.dumps(search))
    return df


class AnnealingCLITests(unittest.TestCase):
    def command(self,args,expected=0):
        env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
        p=subprocess.run([sys.executable,str(ROOT/"main.py"),*args],env=env,capture_output=True,text=True)
        self.assertEqual(p.returncode,expected,p.stdout+"\n"+p.stderr)
        return p

    def common(self,p):
        return ["--data",str(p/"input.csv"),"--config",str(p/"config.json"),
                "--initial-k","3","--budget","12","--max-train-rows","200",
                "--annealing-config",str(p/"search.json")]

    def test_existing_ranking_search_and_frozen_test(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);fixture(p);out=p/"out"
            args=["anneal",*self.common(p),"--ranking-csv",str(p/"ranking.csv"),"--output",str(out),"--evaluate-test"]
            self.command(args)
            result=json.loads((out/"annealing_result.json").read_text())
            info=json.loads((out/"run_metadata.json").read_text())
            self.assertIsNotNone(result["selected_features"])
            self.assertLessEqual(result["summary"]["unique_evaluations"],12)
            self.assertEqual(info["total_candidate_fits_including_selected_refit"],result["summary"]["unique_evaluations"]+1)
            self.assertFalse(info["test_used_during_search"])
            self.assertTrue(info["selected_model"]["test_evaluated"])
            self.assertEqual(info["selected_model"]["validation_metrics"],result["selected_metrics"])
            self.assertTrue((out/"selected_features.csv").exists())
            # A repeated command cannot mix a new failure with a stale old model.
            self.command(args,expected=2)

    def test_new_moe_then_search_has_verified_data_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);fixture(p);out=p/"out"
            args=["train-moe",*self.common(p),"--output",str(out),"--run-annealing"]
            self.command(args)
            info=json.loads((out/"annealing/run_metadata.json").read_text())
            self.assertIn("identity_verified",info["provenance"])
            self.assertFalse(info["selected_model"]["test_evaluated"])
            self.assertTrue((out/"metadata.json").exists())
            # Reuse the same new MoE CSV/splits without refitting MoE.
            self.command(["anneal",*self.common(p),"--output",str(p/"reuse"),
                          "--ranking-csv",str(out/"moe_feature_importance_37.csv"),
                          "--split-indices",str(out/"split_indices.npz")])
            reused=json.loads((p/"reuse/run_metadata.json").read_text())
            self.assertEqual(reused["evaluation"]["data_fingerprint"],info["evaluation"]["data_fingerprint"])
            # Different data in identical shape must not reuse verified split identity.
            df=pd.read_csv(p/"input.csv");df.loc[0,"packet_count"]+=1;df.to_csv(p/"input.csv",index=False)
            self.command(["anneal",*self.common(p),"--output",str(p/"changed"),
                          "--ranking-csv",str(out/"moe_feature_importance_37.csv"),
                          "--split-indices",str(out/"split_indices.npz")],expected=2)


if __name__=="__main__":unittest.main()
