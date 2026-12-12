"""Frozen four-way source-host rotations: new MoE -> annealing -> detectors.

This is resampled evaluation on an already inspected public benchmark, not
a pristine holdout or new external deployment test. No outcome retuning.
"""
from dataclasses import asdict
import gc
import hashlib
import json
from pathlib import Path
import statistics
import time
import joblib
import numpy as np
import pandas as pd

if __package__:
    from .MoE import MoEConfig,create_moe
    from .annealing import AnnealingConfig,AnnealingSelector
    from .evaluation import SubsetEvaluator,EvaluationConfig
    from .cascade import CascadeConfig,TwoStageDetector,classification_metrics,select_cascade_thresholds
    from .ranking_io import save_feature_ranking
else:
    from MoE import MoEConfig,create_moe
    from annealing import AnnealingConfig,AnnealingSelector
    from evaluation import SubsetEvaluator,EvaluationConfig
    from cascade import CascadeConfig,TwoStageDetector,classification_metrics,select_cascade_thresholds
    from ranking_io import save_feature_ranking


def save_json(path,obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


class RecordingEvaluator(SubsetEvaluator):
    def __init__(self,*args,progress=None,**kwargs):
        super().__init__(*args,**kwargs);self.progress=progress;self.full_reference_=None

    def __call__(self,features):
        if self.progress:self.progress(dict(stage='candidate_start',evaluation=self.fit_count_+1,k=len(features)))
        model=self._fit_subset(features)
        metrics=self._metrics(model,self.split_indices_['rank'])
        if set(features)==set(self.features_) and self.full_reference_ is None:self.full_reference_=model
        if self.progress:self.progress(dict(stage='candidate_done',evaluation=self.fit_count_,k=len(features),metrics=metrics))
        return metrics


def _violation(metrics,required,max_fpr):
    return max(0.,required-metrics['recall'])/.005+max(0.,metrics['fpr']-max_fpr)/max(max_fpr,1e-6)


def run_pipeline_validation(args):
    output=Path(args.output).expanduser().resolve()
    if output.exists() and any(output.iterdir()):raise ValueError('Use a fresh validation folder')
    source=Path(args.data).expanduser().resolve()
    cfg_values=json.loads(Path(args.config).read_text(encoding='utf-8-sig'))
    base_cfg=MoEConfig.from_dict(cfg_values)
    if base_cfg.architecture!='adaptive' or base_cfg.split_strategy!='source_host':
        raise ValueError('This validation requires adaptive/source_host configuration')
    folds=list(args.folds)
    if len(set(folds))!=len(folds) or set(folds)-set(range(4)):raise ValueError('Unique host folds 0..3 required')
    search_base=dict(initial_k=args.initial_k,max_evaluations=args.budget,min_recall=.95,max_fpr=.002,max_recall_drop=.005,random_state=42)
    AnnealingConfig(**search_base)
    if args.initial_k>len(base_cfg.feature_columns or []):raise ValueError('initial_k exceeds configured feature count')
    output.mkdir(parents=True,exist_ok=True)
    protocol=dict(data_source=str(source),config=cfg_values,folds=folds,annealing=search_base,
        cascade=dict(extra_routing_recall_floor=0,extra_calibration_routing_floor=0,cutoff_limit=256,
                     selection='highest rank recall among gate+rank feasible points; tie lower FPR then route fraction'),
        failure_policy='retain no-feasible status; choose least-violating development candidate for explicitly diagnostic evaluation only',
        test_policy='freeze all fold model weights/subsets/thresholds before scoring that fold test; no outcome retuning',
        scope='source-host rotations on the already-inspected NF-UNSW benchmark; not pristine or external confirmation',
        limitations=['Only source hosts are disjoint. Destination hosts may be shared.',
                    'Role rotation changes data proportions and attack-host composition.',
                    'One attack-bearing source per role in this dataset; attack families and hosts may be confounded.'])
    save_json(output/'protocol.json',protocol)
    started=time.perf_counter()
    def log(event):
        event=dict(elapsed_seconds=round(time.perf_counter()-started,3),**event)
        encoded=json.dumps(event,ensure_ascii=False,allow_nan=False)
        print(encoded,flush=True)
        with (output/'progress.jsonl').open('a',encoding='utf-8') as stream:stream.write(encoded+'\n')
    data=pd.read_csv(source,encoding='utf-8-sig');log(dict(stage='data_loaded',rows=len(data)))
    all_metrics=[];all_resources=[];all_attack=[];fold_summaries=[];test_rows=[]
    for fold in folds:
        folder=output/f'fold_{fold}';folder.mkdir()
        progress=lambda event:log(dict(fold=fold,**event))
        cfg=MoEConfig.from_dict({**cfg_values,'host_fold':fold})
        progress(dict(stage='moe_start'))
        moe=create_moe(cfg).fit(data,progress=progress)
        ranking=moe.rank_features(progress=progress)
        moe.save(folder/'moe');save_feature_ranking(ranking,folder/'moe/moe_feature_importance_37.csv')
        splits=moe.split_indices_;moe_metadata=moe.metadata_
        selected_experts=list(moe.expert_names_)
        del moe;gc.collect()
        evaluator=RecordingEvaluator(data,cfg,EvaluationConfig(),split_indices=splits,progress=progress)
        result=AnnealingSelector(AnnealingConfig(**search_base)).fit(ranking,evaluator)
        result.save(folder/'annealing')
        accepted=result.selected_features is not None
        if accepted:
            features=result.selected_features;expected=result.selected_metrics
        else:
            candidate=min((h for h in result.history if h['within_feature_bounds']),
                key=lambda h:(h['violation'],h['n_features'],-h['metrics']['recall'],h['metrics']['fpr']))
            features=candidate['features'];expected=candidate['metrics']
            pd.DataFrame({'feature':features}).to_csv(folder/'diagnostic_features.csv',index=False)
        baseline=evaluator.full_reference_
        basic=evaluator._fit_subset(features)
        actual=evaluator._metrics(basic,splits['rank'])
        if actual!=expected:raise ValueError('Refitted subset did not reproduce search metrics')
        gate=splits['gate'];rank=splits['rank'];test=splits['test']
        Xg=evaluator.X_.iloc[gate];Xv=evaluator.X_.iloc[rank]
        yg=evaluator.y_[gate];yv=evaluator.y_[rank]
        bg=basic.predict_proba(Xg)[:,1];dg=baseline.predict_proba(Xg)[:,1]
        bv=basic.predict_proba(Xv)[:,1];dv=baseline.predict_proba(Xv)[:,1]
        calibration_full=classification_metrics(yg,dg>=baseline.threshold)
        need_gate=max(.95,calibration_full['recall']-.005)
        need_rank=result.required_recall
        cc=CascadeConfig(min_route_recall=0,calibration_route_recall=0)
        curve=select_cascade_thresholds(yg,bg,dg,cc,need_gate,collect_all=True)
        save_json(folder/'cascade_calibration.json',curve)
        points=[]
        for item in curve['history']:
            if 'detailed_threshold' not in item:continue
            mask=bv>=item['route_threshold'];pred=mask&(dv>=item['detailed_threshold'])
            metrics=classification_metrics(yv,pred,mask)
            feasible=item['feasible'] and metrics['recall']>=need_rank and metrics['fpr']<=.002
            points.append(dict(route_threshold=item['route_threshold'],detailed_threshold=item['detailed_threshold'],
                development_feasible=bool(feasible),violation=_violation(metrics,need_rank,.002)+_violation(item['metrics'],need_gate,.002),**metrics))
        if not points:raise ValueError('Calibration did not produce a diagnostic route-all point')
        feasible=[p for p in points if p['development_feasible']]
        point=min(feasible,key=lambda p:(-p['recall'],p['fpr'],p['route_fraction'])) if feasible else min(points,key=lambda p:(p['violation'],-p['recall'],p['fpr']))
        cascade=TwoStageDetector(basic,baseline,point['route_threshold'],point['detailed_threshold'])
        pd.DataFrame(points).to_csv(folder/'cascade_development_curve.csv',index=False,encoding='utf-8-sig')
        models={'all_features_dt':baseline,'subset_dt':basic,'cascade':cascade}
        for name,model in models.items():joblib.dump(model,folder/f'{name}.joblib')
        locked=dict(fold=fold,features=features,expert_names=selected_experts,
            annealing_status=result.status,annealing_constraints_passed=accepted,
            cascade_development_constraints_passed=point['development_feasible'],
            route_threshold=cascade.route_threshold,detailed_threshold=cascade.detailed_threshold,
            full_threshold=baseline.threshold,subset_threshold=basic.threshold,
            data_fingerprint=evaluator.metadata_['data_fingerprint'],host_fingerprint=evaluator.metadata_['host_fingerprint'],
            required_recall=need_rank,max_fpr=.002,
            model_sha256={n:hashlib.sha256((folder/f'{n}.joblib').read_bytes()).hexdigest() for n in models})
        save_json(folder/'locked_config.json',locked)
        locked_hash=hashlib.sha256((folder/'locked_config.json').read_bytes()).hexdigest()
        progress(dict(stage='fold_frozen',annealing_status=result.status,k=len(features),cascade_feasible=point['development_feasible']))
        # Costs are measured before test results can affect any decision.
        idx=np.random.default_rng(9001).choice(rank,size=min(50000,len(rank)),replace=False)
        batch=evaluator.X_.iloc[idx]
        for model in models.values():model.predict(batch)
        timing={n:[] for n in models};names=list(models)
        for repeat in range(7):
            shift=repeat%3
            for name in names[shift:]+names[:shift]:
                before=time.perf_counter();models[name].predict(batch);timing[name].append(time.perf_counter()-before)
        resources=[dict(fold=fold,model=n,batch_rows=len(batch),median_batch_seconds=statistics.median(t),
            model_bytes=(folder/f'{n}.joblib').stat().st_size) for n,t in timing.items()]
        all_resources.extend(resources)
        save_json(folder/'timing.json',dict(repeats=timing,includes='encoding/preprocessing/routing/actually invoked DTs',
            excludes='packet capture, original variable extraction, loading, peak RAM'))
        if locked_hash!=hashlib.sha256((folder/'locked_config.json').read_bytes()).hexdigest():raise ValueError('Frozen settings changed')
        save_json(folder/'test_evaluation_started.json',dict(locked_sha256=locked_hash,retuning_permitted=False))
        Xt=evaluator.X_.iloc[test];yt=evaluator.y_[test]
        # One evaluation protocol per fold; failed selections stay diagnostic.
        for name,model in models.items():
            if name=='cascade':
                detail=model.predict_details(Xt);pred=detail['prediction'];metrics=classification_metrics(yt,pred,detail['routed'])
            else:
                pred=model.predict(Xt);metrics=classification_metrics(yt,pred)
            row=dict(fold=fold,model=name,**metrics)
            all_metrics.append(row);progress(dict(stage='test_scored',model=name,metrics=metrics))
            if 'Attack' in data:
                kinds=data.iloc[test]['Attack'].astype(str).to_numpy()
                train_kinds=set(data.iloc[splits['train']].loc[lambda f:f[cfg.target].eq(cfg.positive_label),'Attack'].astype(str))
                for kind in sorted(set(kinds[yt==1])):
                    mask=(yt==1)&(kinds==kind)
                    all_attack.append(dict(fold=fold,model=name,attack_type=kind,seen_in_weight_training=kind in train_kinds,
                        n_attack=int(mask.sum()),detected=int(pred[mask].sum()),recall=float(pred[mask].mean())))
        test_rows.extend(test.tolist())
        fold_summaries.append(dict(fold=fold,experts=selected_experts,n_experts=len(selected_experts),k=len(features),
            annealing_status=result.status,cascade_development_constraints_passed=point['development_feasible'],
            tests=moe_metadata['source_host_split']['hosts']['test'],split_counts=moe_metadata['split_counts'],
            candidate_evaluations=result.summary['unique_evaluations'],fit_count=evaluator.fit_count_))
        pd.DataFrame(all_metrics).to_csv(output/'fold_test_metrics.csv',index=False,encoding='utf-8-sig')
        pd.DataFrame(all_resources).to_csv(output/'resource_comparison.csv',index=False,encoding='utf-8-sig')
        save_json(folder/'fold_summary.json',fold_summaries[-1])
        del evaluator,baseline,basic,cascade,models,Xg,Xv,Xt,bg,dg,bv,dv;gc.collect()
    if len(test_rows)!=len(set(test_rows)):raise ValueError('Test rows overlap across role rotations')
    if set(folds)==set(range(4)) and sorted(test_rows)!=list(range(len(data))):raise ValueError('Four rotations do not cover the dataset exactly once')
    aggregated=[]
    frame=pd.DataFrame(all_metrics)
    for name,group in frame.groupby('model'):
        counts={k:int(group[k].sum()) for k in ['tp','fp','tn','fn','n_rows']}
        recall=counts['tp']/(counts['tp']+counts['fn']);fpr=counts['fp']/(counts['fp']+counts['tn'])
        precision=counts['tp']/(counts['tp']+counts['fp']) if counts['tp']+counts['fp'] else 0.
        row=dict(model=name,**counts,recall=recall,fpr=fpr,precision=precision,
            f1=2*recall*precision/(recall+precision) if recall+precision else 0.,
            mean_fold_recall=float(group.recall.mean()),worst_fold_recall=float(group.recall.min()))
        if name=='cascade':
            row.update(n_routed=int(group.n_routed.sum()),route_fraction=float(group.n_routed.sum()/counts['n_rows']),
                early_exit_attack_count=int(group.early_exit_attack_count.sum()),detailed_missed_attack_count=int(group.detailed_missed_attack_count.sum()))
        aggregated.append(row)
    pd.DataFrame(aggregated).to_csv(output/'aggregate_test_metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(all_attack).to_csv(output/'attack_type_recall.csv',index=False,encoding='utf-8-sig')
    report=dict(status='validation_complete',rows=len(data),folds=folds,fold_summaries=fold_summaries,
        accepted_annealing_folds=sum(s['annealing_status']!='no_feasible_subset' for s in fold_summaries),
        accepted_cascade_development_folds=sum(s['cascade_development_constraints_passed'] for s in fold_summaries),
        evaluated_rows_once=len(test_rows),aggregate=aggregated,seconds=time.perf_counter()-started,
        final_test_retuning=False,external_data_used=False,
        caveats=protocol['limitations']+[protocol['scope'],'Failed-selection detectors are diagnostic candidates, not validated final selections.'])
    save_json(output/'validation_report.json',report);log(dict(stage='complete',report=report))
    return 0
