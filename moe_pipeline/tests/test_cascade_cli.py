"""Small two-feature end-to-end cascade; not the benchmark test dataset."""
from dataclasses import asdict
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import joblib
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from MoE import MoEConfig
from annealing import AnnealingConfig,run_annealing
from evaluation import SubsetEvaluator,EvaluationConfig,FittedSubsetModel
import main


class CascadeCliTests(unittest.TestCase):
    def test_full_saved_pipeline_test_lock_serialization_and_fingerprint_guard(self):
        rng=np.random.default_rng(55);n=600
        y=np.tile([0,1],n//2)
        frame=pd.DataFrame({'signal':np.where(y==1,rng.uniform(1,2,n),rng.uniform(-2,-1,n)),
                            'noise':rng.normal(size=n),'Label':y,'Attack':np.where(y==1,'example','normal')})
        schema=MoEConfig(target='Label',feature_columns=['signal','noise'],
                         numeric_columns=['signal','noise'],exclude_columns=['Attack'])
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);source=root/'annealing';source.mkdir()
            data=root/'data.csv';frame.to_csv(data,index=False)
            # Construct source on CSV-read values so exact fingerprint survives round trip.
            evaluator=SubsetEvaluator(pd.read_csv(data),schema,EvaluationConfig(max_fpr=0))
            ranking=pd.DataFrame({'순위':[1,2],'변수':['signal','noise'],'전문가 그룹':['signal','noise'],'AP 감소량':[.5,0]})
            result=run_annealing(ranking,evaluator,AnnealingConfig(initial_k=1,max_evaluations=2,max_fpr=0))
            result.save(source);evaluator.save_selected(result.selected_features,source)
            full=evaluator._fit_subset(evaluator.features_);joblib.dump(full,source/'reference.joblib')
            np.savez_compressed(source/'search_split_indices.npz',**evaluator.split_indices_)
            (source/'run_metadata.json').write_text(json.dumps({'evaluation':evaluator.metadata_}))
            config=root/'schema.json';config.write_text(json.dumps(asdict(schema)))
            cascade_config=root/'cascade.json';cascade_config.write_text(json.dumps(dict(max_fpr=0,min_recall=1,min_route_recall=1,calibration_route_recall=1)))
            out=root/'result'
            argv=['cascade','--data',str(data),'--config',str(config),'--annealing-output',str(source),
                  '--detailed-model',str(source/'reference.joblib'),'--cascade-config',str(cascade_config),'--output',str(out),'--evaluate-test']
            self.assertEqual(main.main(argv),0)
            metadata=json.loads((out/'run_metadata.json').read_text())
            self.assertTrue(metadata['test_evaluated'])
            self.assertEqual(metadata['additional_weight_fits'],0)
            tests=pd.read_csv(out/'final_test_metrics.csv')
            self.assertEqual(set(tests['model']),{'full2','selected1','cascade'})
            self.assertTrue((tests.recall==1).all())
            loaded=joblib.load(out/'cascade_model.joblib')
            np.testing.assert_array_equal(loaded.predict(pd.read_csv(data)),y)
            # The follow-up study must never score even one row of the old test.
            study_out=root/'study'
            study_argv=['routing-study','--data',str(data),'--config',str(config),
                '--annealing-output',str(source),'--detailed-model',str(source/'reference.joblib'),
                '--output',str(study_out)]
            heldout=set(evaluator.split_indices_['test'])
            original=FittedSubsetModel.predict_proba
            def guard(model,rows):
                self.assertFalse(set(rows.index)&heldout,'Old test scored during routing study')
                return original(model,rows)
            with patch.object(FittedSubsetModel,'predict_proba',new=guard):
                self.assertEqual(main.main(study_argv),0)
            study=json.loads((study_out/'run_metadata.json').read_text())
            self.assertFalse(study['test_scored'])
            self.assertEqual(study['additional_weight_fits'],1)
            for name in ['full2','selected1','dt_router_quality','lr_router_quality']:
                self.assertTrue((study_out/f'frozen_{name}.joblib').exists())
            with self.assertRaises(SystemExit) as ctx:main.main(argv)
            self.assertEqual(ctx.exception.code,2)
            altered=frame.copy();altered.loc[0,'noise']+=3;altered.to_csv(data,index=False)
            changed=list(argv);changed[changed.index('--output')+1]=str(root/'changed')
            with self.assertRaises(SystemExit) as ctx:main.main(changed)
            self.assertEqual(ctx.exception.code,2)
            self.assertFalse((root/'changed'/'locked_config.json').exists())


if __name__=='__main__':unittest.main()
