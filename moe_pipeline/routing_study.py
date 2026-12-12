"""Development-only operating curves and a separately fitted linear router.

No previous test split is scored. Development selection is not independent
confirmation; frozen models may subsequently be evaluated on external data.
"""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import statistics
import time
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

if __package__:
    from .cascade import CascadeConfig,TwoStageDetector,classification_metrics,select_cascade_thresholds
    from .evaluation import SubsetEvaluator,EvaluationConfig,FittedSubsetModel,load_split_indices
    from .MoE import MoEConfig
else:
    from cascade import CascadeConfig,TwoStageDetector,classification_metrics,select_cascade_thresholds
    from evaluation import SubsetEvaluator,EvaluationConfig,FittedSubsetModel,load_split_indices
    from MoE import MoEConfig


def write_json(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def fit_linear_router(template,train_frame,y):
    """Fit imputation, numeric scaling, OHE, and LR on training rows only.

    Frequency maps are reused from the fixed DT trained on the same train rows.
    Score threshold is calibrated later on development data, not training.
    """
    preprocess=clone(template.pipeline.named_steps['preprocess'])
    transformers=[]
    for name,transformer,cols in preprocess.transformers:
        if name=='numeric':
            transformer=Pipeline([('imputer',clone(transformer.named_steps['imputer'])),
                                  ('scale',StandardScaler())])
        transformers.append((name,transformer,cols))
    preprocess.set_params(transformers=transformers)
    pipeline=Pipeline([('preprocess',preprocess),('model',LogisticRegression(
        C=1.,penalty='l2',solver='liblinear',class_weight='balanced',max_iter=500,random_state=42))])
    router=FittedSubsetModel(list(template.features),list(template.frequency_columns),
        list(template.categorical_columns),list(template.numeric_columns),dict(template.frequency_maps),pipeline)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning)
        pipeline.fit(router.encode_frame(train_frame),y)
    if any(issubclass(w.category,ConvergenceWarning) for w in caught):
        raise ValueError('LR did not converge within the preregistered iteration budget')
    return router


def run_routing_study(args):
    out=Path(args.output).expanduser().resolve()
    if out.exists() and any(out.iterdir()):raise ValueError('Choose a fresh study output folder')
    out.mkdir(parents=True,exist_ok=True)
    source=Path(args.annealing_output).expanduser().resolve()
    old=json.loads((source/'run_metadata.json').read_text())
    # Save the targets BEFORE reading labels or evaluating candidates.
    protocol=dict(max_fpr=.002,max_recall_drop=.005,min_recall=.95,
        extra_early_exit_attack_cap=None,route_candidate_limit=256,
        weight_training='original train only',threshold_fitting='gate',operating_point_selection='rank/development',
        old_test_scoring=False,external_scoring='only after models and operating points are frozen',
        router_candidates=['fixed selected-feature DT','one LR: L2 C=1 balanced liblinear max_iter=500'],
        operating_points=['minimum routed fraction within global constraints',
                          'highest development recall within global constraints'],
        latency_gate='median warm 50000-row preprocess+routing+prediction time below the full-input model',
        independent_confirmation=False,
        notes=['Early-exit missed attacks are reported explicitly, not hidden.',
               'Existing feature selection already used rank. All rank results remain development results.',
               'No previously seen test scores enter model or threshold selection.'])
    write_json(out/'protocol.json',protocol)
    print('Protocol saved; old test will not be scored.',flush=True)
    data=pd.read_csv(args.data,encoding='utf-8-sig')
    schema=MoEConfig.from_dict(json.loads(Path(args.config).read_text()))
    evaluator=SubsetEvaluator(data,schema,EvaluationConfig(),load_split_indices(source/'search_split_indices.npz'))
    if evaluator.metadata_['data_fingerprint']!=old['evaluation']['data_fingerprint']:
        raise ValueError('Dataset fingerprint mismatch')
    basic=joblib.load(source/'selected_model.joblib');detail=joblib.load(args.detailed_model)
    full_name=f'full{len(detail.features)}';selected_name=f'selected{len(basic.features)}'
    chosen=json.loads((source/'annealing_result.json').read_text())
    if set(basic.features)!=set(chosen['selected_features']) or detail.features!=evaluator.features_:
        raise ValueError('Checkpoint feature mismatch')
    train=evaluator.train_indices_;gate=evaluator.split_indices_['gate'];rank=evaluator.split_indices_['rank']
    Xg=evaluator.X_.iloc[gate];Xv=evaluator.X_.iloc[rank]
    yg=evaluator.y_[gate];yv=evaluator.y_[rank]
    dg=detail.predict_proba(Xg)[:,1];dv=detail.predict_proba(Xv)[:,1]
    baseline=classification_metrics(yv,dv>=detail.threshold)
    if any(baseline[k]!=chosen['baseline_metrics'][k] for k in ['tp','tn','fp','fn']):
        raise ValueError('Reference mismatch')
    reference_gate=classification_metrics(yg,dg>=detail.threshold)
    required_gate=max(protocol['min_recall'],reference_gate['recall']-protocol['max_recall_drop'])
    required_rank=max(protocol['min_recall'],baseline['recall']-protocol['max_recall_drop'])
    cfg=CascadeConfig(max_fpr=protocol['max_fpr'],max_recall_drop=protocol['max_recall_drop'],
        min_recall=protocol['min_recall'],min_route_recall=0,calibration_route_recall=0,
        max_route_candidates=protocol['route_candidate_limit'])
    idx=np.random.default_rng(9001).choice(rank,size=min(50000,len(rank)),replace=False)
    batch=evaluator.X_.iloc[idx]
    candidate_models={};curve_rows=[];chosen_points={};all_metrics=[];fit_seconds={}
    for name in ['dt_router','lr_router']:
        start=time.perf_counter()
        router=basic if name=='dt_router' else fit_linear_router(basic,evaluator.X_.iloc[train],evaluator.y_[train])
        fit_seconds[name]=time.perf_counter()-start if name=='lr_router' else 0.
        print(f'{name} ready; additional fit seconds={fit_seconds[name]:.3f}',flush=True)
        bg=router.predict_proba(Xg)[:,1];bv=router.predict_proba(Xv)[:,1]
        sweep=select_cascade_thresholds(yg,bg,dg,cfg,required_gate,collect_all=True)
        write_json(out/f'{name}_calibration_curve.json',sweep)
        feasible=[]
        for position,item in enumerate(sweep['history']):
            if 'detailed_threshold' not in item:continue
            route=bv>=item['route_threshold'];prediction=route&(dv>=item['detailed_threshold'])
            metrics=classification_metrics(yv,prediction,route)
            passes=item['feasible'] and metrics['recall']>=required_rank and metrics['fpr']<=cfg.max_fpr
            row=dict(router=name,candidate=position,route_threshold=item['route_threshold'],
                     detailed_threshold=item['detailed_threshold'],calibration_pass=item['feasible'],
                     development_pass=bool(passes),**metrics)
            curve_rows.append(row)
            if passes:feasible.append(row)
        # Select the smallest routed fraction among gate+rank-feasible points.
        # Rank is explicitly a selection/development split, not a new holdout.
        if not feasible:
            print(f'{name}: no feasible development point',flush=True);continue
        points={'speed':min(feasible,key=lambda r:(r['route_fraction'],-r['recall'],r['fpr'],-r['route_threshold'])),
                'quality':min(feasible,key=lambda r:(-r['recall'],r['fpr'],r['route_fraction']))}
        for intent,point in points.items():
            variant=f'{name}_{intent}'
            cascade=TwoStageDetector(router,detail,point['route_threshold'],point['detailed_threshold'])
            actual=cascade.predict_details(Xv)
            metrics=classification_metrics(yv,actual['prediction'],actual['routed'])
            if metrics!={k:point[k] for k in metrics}:raise ValueError('Cached curve and conditional inference differ')
            candidate_models[variant]=cascade;chosen_points[variant]=point
            joblib.dump(cascade,out/f'{variant}_candidate.joblib')
            all_metrics.append(dict(model=variant,**metrics))
            print(f'{variant}: selected operating point {point}',flush=True)
    pd.DataFrame(curve_rows).to_csv(out/'development_operating_curve.csv',index=False,encoding='utf-8-sig')
    base_metrics=classification_metrics(yv,basic.predict(Xv))
    all_metrics=[dict(model=full_name,**baseline),dict(model=selected_name,**base_metrics)]+all_metrics
    pd.DataFrame(all_metrics).to_csv(out/'development_metrics.csv',index=False,encoding='utf-8-sig')
    models={full_name:detail,selected_name:basic,**candidate_models}
    for model in models.values():model.predict(batch)
    timing={k:[] for k in models};names=list(models)
    for repeat in range(9):
        shift=repeat%len(names)
        for name in names[shift:]+names[:shift]:
            start=time.perf_counter();models[name].predict(batch)
            timing[name].append(time.perf_counter()-start)
    sizes={full_name:Path(args.detailed_model).stat().st_size,
           selected_name:(source/'selected_model.joblib').stat().st_size,
           **{k:(out/f'{k}_candidate.joblib').stat().st_size for k in candidate_models}}
    resources=[dict(model=k,batch_rows=len(batch),repeats=9,median_batch_seconds=statistics.median(v),
                    model_bytes=sizes[k],additional_fit_seconds=fit_seconds.get(k.rsplit('_',1)[0],0.)) for k,v in timing.items()]
    pd.DataFrame(resources).to_csv(out/'resource_comparison.csv',index=False,encoding='utf-8-sig')
    write_json(out/'timing_details.json',dict(seconds=timing,includes='preprocessing, routing and invoked inference',
        excludes='packet capture, original feature extraction, loading; local warm batch benchmark'))
    times={r['model']:r['median_batch_seconds'] for r in resources}
    # Keep the reference single model in the decision set; a cascade is not forced.
    valid=[r for r in all_metrics if r['recall']>=required_rank and r['fpr']<=cfg.max_fpr]
    best=min(valid,key=lambda r:(times[r['model']],-r['recall'],r['fpr']))
    eligible_cascades=[r for r in valid if r['model'] in candidate_models and times[r['model']]<times[full_name]
                      and 0<candidate_models[r['model']].detailed_threshold<=1]
    preferred=min(eligible_cascades,key=lambda r:(-r['recall'],r['fpr'],times[r['model']])) if eligible_cascades else None
    freeze=dict(protocol_sha256=hashlib.sha256((out/'protocol.json').read_bytes()).hexdigest(),
        data_fingerprint=evaluator.metadata_['data_fingerprint'],required_rank_recall=required_rank,
        chosen_points=chosen_points,fastest_feasible_model=best['model'],
        preferred_cascade=preferred['model'] if preferred else None,
        preferred_cascade_rule='highest development recall among globally feasible nondegenerate cascades faster than the full-input model',
        old_test_used=False,independent_validation_complete=False,
        notes=['All candidate and threshold choices are frozen for external evaluation.',
               'Selection used rank/development; these are not independent final scores.',
               'File sizes are not process peak RAM.'])
    write_json(out/'frozen_study.json',freeze)
    # All variants can be externally compared without selecting on external outcomes.
    for name,model in models.items():joblib.dump(model,out/f'frozen_{name}.joblib')
    attack_rows=[]
    if 'Attack' in data:
        types=data.iloc[rank]['Attack'].astype(str).to_numpy()
        for name,model in models.items():
            prediction=model.predict(Xv)
            for kind in sorted(set(types[yv==1])):
                mask=(types==kind)&(yv==1)
                attack_rows.append(dict(model=name,attack_type=kind,n_attack=int(mask.sum()),
                    detected=int(prediction[mask].sum()),recall=float(prediction[mask].mean())))
    pd.DataFrame(attack_rows).to_csv(out/'attack_type_recall.csv',index=False,encoding='utf-8-sig')
    write_json(out/'run_metadata.json',dict(status='development_study_complete',freeze=freeze,
        train_rows=len(train),gate_rows=len(gate),rank_rows=len(rank),test_scored=False,
        additional_weight_fits=1,resource_comparison=resources,development_metrics=all_metrics))
    print(f'Frozen: best overall={best["model"]}; preferred cascade={freeze["preferred_cascade"]}',flush=True)
    return 0
