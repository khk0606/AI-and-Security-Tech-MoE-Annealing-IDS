"""Soft-gate math, source-host isolation, compatible ranking and real CLI wiring."""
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
from MoE import MoEConfig,create_moe
from adaptive_moe import AdaptiveMoE,SoftmaxMixtureGate
from evaluation import FittedSubsetModel,SubsetEvaluator,EvaluationConfig
from host_splits import source_host_splits,assert_source_host_disjoint
from ranking_io import save_feature_ranking,load_feature_ranking
import main


def data(n=60):
    rng=np.random.default_rng(123);frames=[]
    for host in range(12):
        y=np.tile([0,1],n//2) if host<4 else np.zeros(n,dtype=int)
        frames.append(pd.DataFrame({'host':f'h{host}','signal':np.where(y==1,rng.uniform(1,2,n),rng.uniform(-2,-1,n)),
            'noise':rng.normal(size=n),'category':rng.choice(['tcp','udp'],n),'service':'shared','Label':y}))
    return pd.concat(frames,ignore_index=True)


def config(**kwargs):
    values=dict(target='Label',exclude_columns=['host'],feature_columns=['signal','noise','category','service'],
        numeric_columns=['signal','noise'],categorical_columns=['category'],frequency_columns=['service'],
        architecture='adaptive',split_strategy='source_host',host_column='host',n_repeats=2,
        adaptive_params={'tree':{'max_depth':4,'min_samples_leaf':2},
                         'extra_trees':{'n_estimators':8,'max_depth':4,'min_samples_leaf':2}})
    values.update(kwargs);return MoEConfig(**values)


class GateTests(unittest.TestCase):
    def test_analytic_gradient_matches_finite_difference(self):
        rng=np.random.default_rng(9);P=rng.uniform(.1,.9,(12,3));y=np.tile([0,1],6)
        gate=SoftmaxMixtureGate(l2=.02);P,Z=gate._design(P);w=rng.normal(scale=.1,size=3*Z.shape[1]);weights=rng.uniform(.5,2,12)
        value,gradient=gate._objective(w,P,Z,y,weights);numeric=[]
        for i in range(len(w)):
            plus=w.copy();minus=w.copy();plus[i]+=1e-6;minus[i]-=1e-6
            numeric.append((gate._objective(plus,P,Z,y,weights)[0]-gate._objective(minus,P,Z,y,weights)[0])/2e-6)
        np.testing.assert_allclose(gradient,numeric,rtol=1e-4,atol=1e-7)

    def test_convex_input_dependent_weights_and_binary_expert_scores(self):
        y=np.tile([0,1],100);confident=np.where(y==1,.95,.05)
        P=np.column_stack([np.r_[confident[:100],np.full(100,.5)],np.r_[np.full(100,.5),confident[100:]]])
        gate=SoftmaxMixtureGate().fit(P,y)
        w=gate.weights(P);score=gate.positive_probability(P)
        np.testing.assert_allclose(w.sum(axis=1),1)
        self.assertTrue((w>=0).all());self.assertGreater(float(w[:,0].std()),.05)
        self.assertTrue(np.all((score>=P.min(axis=1))&(score<=P.max(axis=1))))
        flat=SoftmaxMixtureGate().fit(np.zeros((4,2)),[0,1,0,1])
        self.assertTrue(np.isfinite(flat.coef_).all())


class SourceHostTests(unittest.TestCase):
    def test_all_roles_have_classes_and_rotations_cover_hosts(self):
        frame=data();all_tests=[]
        for fold in range(4):
            splits,meta=source_host_splits(frame,frame.Label.to_numpy(),'host',fold=fold)
            assert_source_host_disjoint(frame,splits,'host')
            self.assertEqual(sum(map(len,splits.values())),len(frame))
            for idx in splits.values():self.assertEqual(set(frame.iloc[idx].Label),{0,1})
            all_tests.extend(splits['test'].tolist())
        self.assertEqual(sorted(all_tests),list(range(len(frame))))

    def test_insufficient_host_coverage_has_no_row_split_fallback(self):
        frame=data();frame=frame[frame.host!='h3']
        with self.assertRaisesRegex(ValueError,'four attack-bearing'):
            source_host_splits(frame,frame.Label.to_numpy(),'host')

    def test_projected_duplicate_features_across_hosts_are_allowed(self):
        frame=data();frame[['signal','noise']]=0;frame['category']='tcp'
        evaluator=SubsetEvaluator(frame,config(),EvaluationConfig())
        self.assertFalse(evaluator.metadata_['source_host_overlap'])
        altered={k:v.copy() for k,v in evaluator.split_indices_.items()}
        a,b=altered['train'][0],altered['gate'][0]
        altered['train'][0]=b;altered['gate'][0]=a
        with self.assertRaises(ValueError):SubsetEvaluator(frame,config(),split_indices=altered)


class AdaptiveTests(unittest.TestCase):
    def test_no_test_scoring_expert_selection_and_legacy_csv_contract(self):
        frame=data();cfg=config();splits,_=source_host_splits(frame,frame.Label.to_numpy(),'host')
        forbidden=set(frame.index[splits['test']]);original=FittedSubsetModel.predict_proba
        def guard(model,rows):
            self.assertFalse(set(rows.index)&forbidden,'Held source hosts scored during fit/rank')
            return original(model,rows)
        with patch.object(FittedSubsetModel,'predict_proba',new=guard):
            model=create_moe(cfg).fit(frame);ranking=model.rank_features()
            second=model.rank_features()
        self.assertIsInstance(model,AdaptiveMoE)
        self.assertEqual(len(model.metadata_['expert_selection']),4)
        self.assertEqual(model.metadata_['expert_weight_fits_including_schema_template'],3)
        self.assertEqual(len(model.experts_),2)
        self.assertEqual(ranking.iloc[0]['변수'],'signal')
        self.assertEqual(float(ranking.set_index('변수').loc['service','AP 감소량']),0)
        pd.testing.assert_frame_equal(ranking,second)
        with tempfile.TemporaryDirectory() as folder:
            save_feature_ranking(ranking,Path(folder)/'ranking.csv')
            pd.testing.assert_frame_equal(load_feature_ranking(Path(folder)/'ranking.csv'),ranking)
            model.save(folder);loaded=joblib.load(Path(folder)/'model.joblib')
            X=frame.iloc[:8][model.features_]
            np.testing.assert_allclose(model.predict_proba(X),loaded.predict_proba(X))
            for name in ['X_raw_','y_','host_values_']:self.assertFalse(hasattr(loaded,name))
            with self.assertRaisesRegex(ValueError,'Checkpoint'):loaded.rank_features()

    def test_cli_adaptive_to_annealing_keeps_host_splits(self):
        frame=data()
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);path=root/'input.csv';frame.to_csv(path,index=False)
            conf=root/'schema.json';conf.write_text(json.dumps(asdict(config(n_repeats=1))))
            search=root/'search.json';search.write_text(json.dumps(dict(max_fpr=.1,max_recall_drop=.1,min_recall=.8)))
            out=root/'output'
            self.assertEqual(main.main(['train-moe','--data',str(path),'--config',str(conf),'--output',str(out),
                '--run-annealing','--initial-k','2','--budget','5','--annealing-config',str(search)]),0)
            upstream=json.loads((out/'metadata.json').read_text())
            downstream=json.loads((out/'annealing/run_metadata.json').read_text())
            self.assertEqual(upstream['host_fingerprint'],downstream['evaluation']['host_fingerprint'])
            self.assertFalse(downstream['test_used_during_search'])
            self.assertFalse(downstream['selected_model']['test_evaluated'])


if __name__=='__main__':unittest.main()
