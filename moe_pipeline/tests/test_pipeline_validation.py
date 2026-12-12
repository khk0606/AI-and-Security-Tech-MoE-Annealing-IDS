"""End-to-end frozen scoring and explicit infeasibility on host rotations."""
from dataclasses import asdict
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import pandas as pd
from test_adaptive_moe import data,config
import main


class FullValidationTests(unittest.TestCase):
    def run_case(self,constant=False):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);frame=data(20)
            if constant:
                frame[['signal','noise']]=0;frame['category']='tcp'
            frame.to_csv(root/'data.csv',index=False)
            (root/'config.json').write_text(json.dumps(asdict(config(n_repeats=1))))
            out=root/'out'
            with contextlib.redirect_stdout(io.StringIO()):
                result=main.main(['validate-pipeline','--data',str(root/'data.csv'),
                    '--config',str(root/'config.json'),'--output',str(out),
                    '--initial-k','2','--budget','4'])
            self.assertEqual(result,0)
            report=json.loads((out/'validation_report.json').read_text())
            self.assertEqual(report['evaluated_rows_once'],len(frame))
            metrics=pd.read_csv(out/'fold_test_metrics.csv')
            self.assertEqual(len(metrics),12)
            self.assertEqual(set(metrics.model),{'all_features_dt','subset_dt','cascade'})
            for model in metrics.model.unique():
                self.assertEqual(metrics[metrics.model==model].n_rows.sum(),len(frame))
            events=[json.loads(line) for line in (out/'progress.jsonl').read_text().splitlines()]
            for fold in range(4):
                stages=[event['stage'] for event in events if event.get('fold')==fold]
                self.assertLess(stages.index('fold_frozen'),stages.index('test_scored'))
                locked=json.loads((out/f'fold_{fold}/locked_config.json').read_text())
                self.assertEqual(len(locked['model_sha256']),3)
                if constant:self.assertFalse(locked['annealing_constraints_passed'])
            if constant:
                self.assertEqual(report['accepted_annealing_folds'],0)
                self.assertEqual(report['accepted_cascade_development_folds'],0)
            else:self.assertGreater(report['accepted_annealing_folds'],0)

    def test_four_rotations_score_each_row_once(self):self.run_case()
    def test_failed_selection_remains_diagnostic(self):self.run_case(constant=True)


if __name__=='__main__':unittest.main()
