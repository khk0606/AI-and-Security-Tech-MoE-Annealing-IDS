"""Full sweep and train-only LR preprocessing contracts."""
from pathlib import Path
import sys
import tempfile
import unittest
import joblib
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cascade import CascadeConfig,select_cascade_thresholds
from evaluation import SubsetEvaluator,EvaluationConfig
from MoE import MoEConfig
from routing_study import fit_linear_router


class FullSweepTests(unittest.TestCase):
    def test_collect_all_keeps_default_choice_and_reports_other_operating_points(self):
        y=[0,0,0,1,1];basic=[0,.1,.3,.8,.9];detail=[0,.1,.3,.8,.9]
        config=CascadeConfig(max_fpr=.5,min_recall=.5,min_route_recall=0,calibration_route_recall=0)
        first=select_cascade_thresholds(y,basic,detail,config,.5)
        all_points=select_cascade_thresholds(y,basic,detail,config,.5,collect_all=True)
        self.assertEqual(first['route_threshold'],all_points['route_threshold'])
        self.assertEqual(first['detailed_threshold'],all_points['detailed_threshold'])
        self.assertGreater(len(all_points['history']),len(first['history']))
        self.assertEqual(all_points['history'][-1]['route_threshold'],0)
        self.assertTrue(all_points['history'][-1]['feasible'])

    def test_infeasible_full_sweep_never_invents_choice(self):
        c=CascadeConfig(max_fpr=0,min_recall=1,min_route_recall=0,calibration_route_recall=0)
        r=select_cascade_thresholds([0,1],[1,1],[.5,.5],c,1,collect_all=True)
        self.assertEqual(r['status'],'no_feasible_router')


class LinearRouterTests(unittest.TestCase):
    def test_training_only_scaler_maps_unchanged_and_unseen_categories_supported(self):
        rng=np.random.default_rng(88);n=800
        frame=pd.DataFrame({'amount':rng.normal(size=n),'address':rng.choice(['A','B','C'],n),
                            'protocol':rng.choice(['tcp','udp'],n)})
        frame['Label']=(frame.amount>0).astype(int)
        schema=MoEConfig(target='Label',numeric_columns=['amount'],categorical_columns=['protocol'],frequency_columns=['address'])
        evaluator=SubsetEvaluator(frame,schema,EvaluationConfig(max_fpr=.5))
        template=evaluator._fit_subset(['amount','address','protocol'])
        train=evaluator.train_indices_;X=evaluator.X_.iloc[train]
        model=fit_linear_router(template,X,evaluator.y_[train])
        self.assertEqual(model.frequency_maps,template.frequency_maps)
        preprocess=model.pipeline.named_steps['preprocess']
        cols=next(cols for name,trans,cols in preprocess.transformers if name=='numeric')
        encoded=model.encode_frame(X)
        expected=encoded[cols].median().to_numpy()
        filled=encoded[cols].fillna(dict(zip(cols,expected)))
        np.testing.assert_allclose(preprocess.named_transformers_['numeric'].named_steps['scale'].mean_,filled.to_numpy(dtype=np.float64).mean(axis=0))
        self.assertEqual(preprocess.named_transformers_['numeric'].named_steps['scale'].n_samples_seen_,len(train))
        fresh=frame.iloc[:5].copy();fresh['protocol']='new';fresh['address']='unknown'
        scores=model.predict_proba(fresh)
        self.assertTrue(np.isfinite(scores).all())
        np.testing.assert_allclose(scores.sum(axis=1),1)
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'lr.joblib';joblib.dump(model,p)
            np.testing.assert_allclose(joblib.load(p).predict_proba(fresh),scores)


if __name__=='__main__':unittest.main()
