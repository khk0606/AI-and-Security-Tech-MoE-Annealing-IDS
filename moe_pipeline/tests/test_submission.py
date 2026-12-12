"""Check threshold boundaries, the released feature sets and the v3 loader."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from moe_pipeline.selective_detector import SelectiveDetector
from run_moe_top20_reduction import read_frame


class Scores:
    def __init__(self, field):
        self.features = [field]

    def predict_proba(self, frame):
        p = frame[self.features[0]].to_numpy()
        return np.column_stack((1 - p, p))


class SubmissionTests(unittest.TestCase):
    def test_interval_includes_only_lower_bound(self):
        flows = pd.DataFrame({"s": [.1, .2, .4, .8], "detail": [1., .6, .3, 0.]})
        detector = SelectiveDetector(Scores("s"), Scores("detail"), .2, .8, .5)
        predicted, routed = detector.predict_with_route(flows)
        np.testing.assert_array_equal(predicted, [False, True, False, True])
        np.testing.assert_array_equal(routed, [False, True, True, False])

    def test_zip_skips_feature_dictionary_and_bad_timestamps(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.zip"
            with ZipFile(path, "w") as archive:
                archive.writestr("data/NetFlow_v3_Features.csv", "name,description")
                archive.writestr("data/sample.csv",
                    "IN_BYTES,IPV4_SRC_ADDR,IPV4_DST_ADDR,Label,FLOW_START_MILLISECONDS,FLOW_END_MILLISECONDS\n"
                    "1,src,dst,1,1000000000000,1000000000020\n"
                    "2,src,dst,0,1000000000000,0\n")
            frame = read_frame(path, ["IN_BYTES"], 1.)
            self.assertEqual(frame["IN_BYTES"].tolist(), [1])

    def test_saved_choices_match_search(self):
        for version, rank, selection, history, k in [
            ("v2", "fold_3_ranking", "fold_3_selected", "fold_3_search", 12),
            ("v3", "moe_ranking", "selected", "search_start_4", 4),
        ]:
            folder = ROOT / "results" / version
            pool = pd.read_csv(folder / (rank + ".csv"))["변수"].head(20)
            chosen = json.loads((folder / (selection + ".json")).read_text())
            trace = pd.read_csv(folder / (history + ".csv"))
            row = trace.loc[trace.evaluation == chosen["evaluation"]].iloc[0]
            self.assertTrue(chosen["feasible"])
            self.assertEqual(len(chosen["features"]), k)
            self.assertTrue(set(chosen["features"]).issubset(pool))
            self.assertEqual(json.loads(row.features), chosen["features"])
