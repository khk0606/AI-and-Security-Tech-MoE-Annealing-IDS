"""Routing invariants and global calibration constraints, not real traffic."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
import joblib
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cascade import CascadeConfig,TwoStageDetector,classification_metrics,select_cascade_thresholds


class DummyModel:
    def __init__(self,feature,features=None):
        self.feature=feature;self.features=features or [feature];self.calls=[]
    def predict_proba(self,frame):
        self.calls.append(frame['row'].tolist() if 'row' in frame else list(range(len(frame))))
        score=frame[self.feature].to_numpy(dtype=float)
        return np.column_stack([1-score,score])


class RoutingTests(unittest.TestCase):
    def models(self):return DummyModel('basic'),DummyModel('detail',['basic','detail'])

    def test_only_routed_rows_call_detailed_model_and_preserve_positions(self):
        a,b=self.models();model=TwoStageDetector(a,b,.5,.7)
        frame=pd.DataFrame({'basic':[.2,.5,.9,.1],'detail':[1,.7,.2,1],'row':[10,20,30,40]},index=[9,9,2,2])
        details=model.predict_details(frame)
        np.testing.assert_array_equal(details['prediction'],[0,1,0,0])
        np.testing.assert_array_equal(details['routed'],[0,1,1,0])
        self.assertEqual(b.calls,[[20,30]])
        self.assertTrue(np.isnan(details['detailed_score'][[0,3]]).all())

    def test_no_routed_rows_do_not_require_detailed_columns_or_invoke_it(self):
        a,b=self.models();model=TwoStageDetector(a,b,.5,.7)
        np.testing.assert_array_equal(model.predict(pd.DataFrame({'basic':[0,.1]})),[0,0])
        self.assertEqual(b.calls,[])
        self.assertEqual(len(model.predict(pd.DataFrame({'basic':[]}))),0)

    def test_required_columns_and_threshold_validation(self):
        a,b=self.models()
        for cutoff in [float('nan'),-.1,2,True]:
            with self.assertRaises(ValueError):TwoStageDetector(a,b,cutoff,.5)
        model=TwoStageDetector(a,b,.5,.7)
        with self.assertRaisesRegex(ValueError,'routed detailed'):model.predict(pd.DataFrame({'basic':[1]}))
        with self.assertRaisesRegex(ValueError,'basic features'):model.predict(pd.DataFrame({'bad':[1]}))

    def test_serialization_preserves_routing(self):
        a,b=self.models();model=TwoStageDetector(a,b,.5,.7)
        frame=pd.DataFrame({'basic':[.2,1],'detail':[1,1]})
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'cascade.joblib';joblib.dump(model,path)
            np.testing.assert_array_equal(joblib.load(path).predict(frame),[0,1])


class CalibrationTests(unittest.TestCase):
    def test_global_fpr_denominator_and_tied_routing_scores(self):
        y=np.array([0]*8+[1]*2)
        basic=np.array([0.]*7+[.8,.8,.9])
        detailed=np.array([0.]*7+[.995,.99,.98])
        result=select_cascade_thresholds(y,basic,detailed,CascadeConfig(max_fpr=.15,min_route_recall=1,min_recall=1),1)
        self.assertEqual(result['status'],'feasible')
        self.assertEqual(result['route_threshold'],.8)
        m=result['calibration_metrics']
        self.assertEqual(m['n_routed'],3)
        self.assertEqual(m['fpr'],1/8)
        self.assertEqual(m['recall'],1)

    def test_infeasible_not_returned_as_success(self):
        result=select_cascade_thresholds([0,0,1,1],[1]*4,[.5]*4,CascadeConfig(max_fpr=0),.95)
        self.assertEqual(result['status'],'no_feasible_router')
        self.assertNotIn('route_threshold',result)

    def test_binary_scores_and_all_normal_rule(self):
        r=select_cascade_thresholds([0,0,1,1],[0,0,1,1],[0,0,1,1],CascadeConfig(max_fpr=0,min_recall=1,min_route_recall=1),1)
        self.assertEqual(r['calibration_metrics']['route_fraction'],.5)
        self.assertEqual(r['route_threshold'],1)
        z=select_cascade_thresholds([0,1],[0,0],[0,0],CascadeConfig(min_recall=0,min_route_recall=0,calibration_route_recall=0),0)
        self.assertEqual(z['calibration_metrics']['route_fraction'],0)

    def test_metrics_include_early_exit_and_detailed_misses(self):
        m=classification_metrics([0,0,1,1,1],[0,1,0,0,1],[0,1,0,1,1])
        self.assertEqual(m['early_exit_attack_count'],1)
        self.assertEqual(m['detailed_missed_attack_count'],1)
        self.assertEqual(m['fn'],2)
        self.assertEqual(m['route_attack_recall'],2/3)

    def test_invalid_configs_and_scores(self):
        for kwargs in [{'max_fpr':2},{'min_route_recall':float('nan')},{'max_route_candidates':1}]:
            with self.assertRaises(ValueError):CascadeConfig(**kwargs)
        for values in [([0,1],[0,float('nan')],[0,1]),([0,0],[0,1],[0,1]),([0,1],[0,2],[0,1])]:
            with self.assertRaises(ValueError):select_cascade_thresholds(*values,CascadeConfig(),.95)

    def test_bounded_grid_still_contains_route_all(self):
        y=np.tile([0,1],100);basic=np.linspace(0,1,200);detail=y.astype(float)
        r=select_cascade_thresholds(y,basic,detail,CascadeConfig(max_fpr=0,max_route_candidates=5,min_route_recall=1,min_recall=1),1)
        self.assertEqual(r['status'],'feasible')
        self.assertLessEqual(len(r['history']),5)
        self.assertEqual(r['route_threshold'],0)

    def test_calibration_safety_target_is_stricter_than_development_target(self):
        r=select_cascade_thresholds([0,0,1,1],[0,0,.5,1],[0,0,1,1],
            CascadeConfig(max_fpr=0,min_recall=.5,min_route_recall=.5,calibration_route_recall=1),.5)
        self.assertEqual(r['route_threshold'],.5)
        self.assertEqual(r['calibration_metrics']['route_attack_recall'],1)


if __name__=='__main__':unittest.main()
