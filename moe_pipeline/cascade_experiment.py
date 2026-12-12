"""Validate a cascade using fixed (a) checkpoints; optional frozen final test."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import statistics
import time
import joblib
import numpy as np
import pandas as pd
import sklearn

if __package__:
    from .cascade import CascadeConfig,TwoStageDetector,classification_metrics,select_cascade_thresholds
    from .evaluation import SubsetEvaluator,EvaluationConfig,load_split_indices
    from .MoE import MoEConfig
else:
    from cascade import CascadeConfig,TwoStageDetector,classification_metrics,select_cascade_thresholds
    from evaluation import SubsetEvaluator,EvaluationConfig,load_split_indices
    from MoE import MoEConfig


def _read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def _write(path,obj):Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def _sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_cascade(args):
    source=Path(args.annealing_output).expanduser().resolve()
    out=Path(args.output).expanduser().resolve()
    if out.exists() and any(out.iterdir()):raise ValueError('Cascade output must be a fresh or empty directory')
    run=_read(source/'run_metadata.json'); chosen=_read(source/'annealing_result.json')
    if chosen['selected_features'] is None:raise ValueError('A feasible selected feature set is required')
    config_values=_read(args.cascade_config) if args.cascade_config else {}
    cfg=CascadeConfig(**config_values)
    data_path=Path(args.data).expanduser().resolve()
    frame=pd.read_csv(data_path,encoding='utf-8-sig')
    schema=MoEConfig.from_dict(_read(args.config))
    evaluator=SubsetEvaluator(frame,schema,EvaluationConfig(max_fpr=cfg.max_fpr),
                              load_split_indices(source/'search_split_indices.npz'))
    if evaluator.metadata_['data_fingerprint']!=run['evaluation']['data_fingerprint']:
        raise ValueError('Data fingerprint differs from annealing input')
    basic_path=source/'selected_model.joblib'
    detailed_path=Path(args.detailed_model).expanduser().resolve()
    basic=joblib.load(basic_path);detail=joblib.load(detailed_path)
    if set(basic.features)!=set(chosen['selected_features']) or detail.features!=evaluator.features_:
        raise ValueError('Checkpoint feature sets differ from saved selection/full schema')
    print('Loaded fixed basic/full37 DTs; no weights are retrained.',flush=True)
    out.mkdir(parents=True,exist_ok=True)
    gate=evaluator.split_indices_['gate'];rank=evaluator.split_indices_['rank']
    gate_frame=evaluator.X_.iloc[gate];y_gate=evaluator.y_[gate]
    basic_gate=basic.predict_proba(gate_frame)[:,1]; detail_gate=detail.predict_proba(gate_frame)[:,1]
    reference_gate=classification_metrics(y_gate,detail_gate>=detail.threshold)
    required_gate=max(cfg.min_recall,reference_gate['recall']-cfg.max_recall_drop)
    selected=select_cascade_thresholds(y_gate,basic_gate,detail_gate,cfg,required_gate)
    _write(out/'calibration.json',selected)
    if selected['status']!='feasible':
        _write(out/'run_metadata.json',dict(status='no_feasible_router',test_evaluated=False,config=asdict(cfg)))
        return 3
    cascade=TwoStageDetector(basic,detail,selected['route_threshold'],selected['detailed_threshold'])
    # Lock thresholds and model identities BEFORE rank validation and any test.
    locked=dict(config=asdict(cfg),route_threshold=cascade.route_threshold,
                detailed_threshold=cascade.detailed_threshold,
                basic_detection_threshold=basic.threshold,full37_detection_threshold=detail.threshold,
                calibration_source='gate',selection_source='previous annealing rank',
                basic_features=basic.features,detailed_features=detail.features,
                data_fingerprint=evaluator.metadata_['data_fingerprint'],
                basic_model_sha256=_sha(basic_path),detailed_model_sha256=_sha(detailed_path))
    _write(out/'locked_config.json',locked)
    locked_hash=_sha(out/'locked_config.json')
    candidate_path=out/'cascade_candidate.joblib'
    joblib.dump(cascade,candidate_path)
    full_name=f'full{len(detail.features)}';basic_name=f'selected{len(basic.features)}'
    models={full_name:detail,basic_name:basic,'cascade':cascade}
    attack_rows=[]

    def evaluate_split(name,indices):
        X=evaluator.X_.iloc[indices];y=evaluator.y_[indices]
        predictions={};rows=[]
        for model_name,model in models.items():
            if model_name=='cascade':
                details=model.predict_details(X);pred=details['prediction']
                metrics=classification_metrics(y,pred,details['routed'])
                # Conditional execution must equal the algebraic rule.
                offline=(basic.predict_proba(X)[:,1]>=cascade.route_threshold)&(detail.predict_proba(X)[:,1]>=cascade.detailed_threshold)
                if not np.array_equal(pred,offline):raise ValueError('Conditional inference mismatch')
            else:
                pred=model.predict(X);metrics=classification_metrics(y,pred)
            predictions[model_name]=pred
            rows.append(dict(split=name,model=model_name,**metrics))
            print(f'{name} {model_name}: {metrics}',flush=True)
            if 'Attack' in frame:
                types=frame.iloc[indices]['Attack'].astype(str).to_numpy()
                for kind in sorted(set(types[y==1])):
                    mask=(types==kind)&(y==1)
                    attack_rows.append(dict(split=name,model=model_name,attack_type=kind,
                        n_attack=int(mask.sum()),detected=int(np.sum(pred[mask])),recall=float(np.mean(pred[mask]))))
        if name=='development':
            a=predictions[basic_name].astype(bool);b=predictions[full_name].astype(bool)
            _write(out/'error_complementarity.json',dict(
                full37_recovers_selected_misses=int(np.sum((y==1)&~a&b)),
                selected_recovers_full37_misses=int(np.sum((y==1)&a&~b)),
                both_miss=int(np.sum((y==1)&~a&~b))))
        return rows

    rows=evaluate_split('development',rank)
    pd.DataFrame(rows).to_csv(out/'development_metrics.csv',index=False,encoding='utf-8-sig')
    refs={r['model']:r for r in rows}
    # Check the correct existing checkpoints were loaded, not merely their schemas.
    for key,old in [(full_name,chosen['baseline_metrics']),(basic_name,chosen['selected_metrics'])]:
        if any(refs[key][m]!=old[m] for m in ['tp','tn','fp','fn']):
            raise ValueError('Fixed checkpoint does not reproduce annealing validation')
    required_dev=max(cfg.min_recall,refs[full_name]['recall']-cfg.max_recall_drop)
    dev=refs['cascade']
    dev_pass=dev['recall']>=required_dev and dev['fpr']<=cfg.max_fpr and dev['route_attack_recall']>=cfg.min_route_recall
    if dev_pass:
        candidate_path.replace(out/'cascade_model.joblib')
    checkpoint=out/('cascade_model.joblib' if dev_pass else 'cascade_candidate.joblib')
    # Benchmark identical warm development batches, rotating method order.
    idx=np.random.default_rng(9001).choice(rank,size=min(50000,len(rank)),replace=False)
    batch=evaluator.X_.iloc[idx]
    for model in models.values():model.predict(batch)
    timing={k:[] for k in models}
    names=list(models)
    for repeat in range(7):
        for name in names[repeat%3:]+names[:repeat%3]:
            start=time.perf_counter();models[name].predict(batch)
            timing[name].append(time.perf_counter()-start)
    sizes={full_name:detailed_path.stat().st_size,basic_name:basic_path.stat().st_size,
           'cascade':checkpoint.stat().st_size}
    resources=[dict(model=k,batch_rows=len(idx),repeats=7,
                    median_batch_seconds=statistics.median(v),saved_model_bytes=sizes[k]) for k,v in timing.items()]
    medians={r['model']:r['median_batch_seconds'] for r in resources}
    efficiency=dict(early_exit_active=dev['route_fraction']<1,
                    faster_than_full_input=medians['cascade']<medians[full_name],
                    faster_than_selected_only=medians['cascade']<medians[basic_name])
    efficiency['passed_vs_full_input']=efficiency['early_exit_active'] and efficiency['faster_than_full_input']
    pd.DataFrame(resources).to_csv(out/'resource_comparison.csv',index=False,encoding='utf-8-sig')
    _write(out/'timing_details.json',dict(seconds_by_repeat=timing,
        includes='input selection, encoding, preprocessing, routing and actual invoked DT predictions',
        excludes='packet capture, original feature extraction, model load, peak RAM; local batch benchmark'))
    test_evaluated=False
    if args.evaluate_test and dev_pass:
        if locked_hash!=_sha(out/'locked_config.json'):raise ValueError('Locked settings changed')
        _write(out/'test_evaluation_started.json',dict(locked_config_sha256=locked_hash,retuning_permitted=False))
        test_rows=evaluate_split('test',evaluator.split_indices_['test'])
        pd.DataFrame(test_rows).to_csv(out/'final_test_metrics.csv',index=False,encoding='utf-8-sig')
        test_evaluated=True
    pd.DataFrame(attack_rows).to_csv(out/'attack_type_recall.csv',index=False,encoding='utf-8-sig')
    metadata=dict(status='development_constraints_passed' if dev_pass else 'development_constraints_failed',
        data_source=str(data_path),annealing_output=str(source),data_fingerprint=evaluator.metadata_['data_fingerprint'],
        detailed_model='fixed full-input DT reference, not an assumed superior classifier',
        calibration_metrics=selected['calibration_metrics'],required_development_recall=required_dev,
        development_metrics=rows,resource_comparison=resources,
        development_efficiency=efficiency,
        model_artifact=checkpoint.name,
        deployment_recommendation='additional_validation_required' if dev_pass and efficiency['passed_vs_full_input'] else 'do_not_claim_efficiency_improvement',
        n_train_rows=evaluator.metadata_['n_train_used'],additional_weight_fits=0,
        split_counts=evaluator.metadata_['split_counts'],test_requested=args.evaluate_test,test_evaluated=test_evaluated,
        locked_config_sha256=locked_hash,versions=dict(sklearn=sklearn.__version__,pandas=pd.__version__,numpy=np.__version__),
        notes=['All gate/rank scores are development results, not independent confirmation.',
               'Detailed inference executes on routed rows only; input CSV already contains all features.',
               'Normal early exit is fallible; early-exit attack counts are reported.',
               'Standalone detailed model superiority, live capture, and feature-collection savings are not established.',
               'Prior history may have used benchmark test rows; no pristine holdout claim.',
               'No configuration is changed after optional test evaluation.'])
    _write(out/'run_metadata.json',metadata)
    print(f'Cascade complete: {metadata["status"]}; test evaluated={test_evaluated}; {out}',flush=True)
    return 0 if dev_pass else 3
