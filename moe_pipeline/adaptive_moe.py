"""Heterogeneous dense soft-gated MoE for development feature ranking.

Candidate experts share all selected inputs. This is not a sparse MoE: every
selected expert executes. Gate/count selection and permutation ranks use only
development partitions; there is no claim of optimal expert count or transfer.
"""
from dataclasses import asdict
from itertools import combinations
from pathlib import Path
import json
import warnings
import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.exceptions import ConvergenceWarning,NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

if __package__:
    from .MoE import GenericMoE,MoEConfig,RANKING_COLUMNS,_jsonable
    from .evaluation import SubsetEvaluator,EvaluationConfig,FittedSubsetModel
    from .host_splits import source_host_splits
    from .data_contract import dataset_fingerprint
else:
    from MoE import GenericMoE,MoEConfig,RANKING_COLUMNS,_jsonable
    from evaluation import SubsetEvaluator,EvaluationConfig,FittedSubsetModel
    from host_splits import source_host_splits
    from data_contract import dataset_fingerprint


def host_weights(hosts):
    hosts=np.asarray(hosts,dtype=str)
    _,inverse,counts=np.unique(hosts,return_inverse=True,return_counts=True)
    weights=1/counts[inverse].astype(float)
    return weights/weights.mean()


class SoftmaxMixtureGate:
    """Input-dependent convex weights over expert probabilities."""
    def __init__(self,l2=.01,max_iter=250):
        if not np.isfinite(l2) or l2<0 or isinstance(max_iter,bool) or not isinstance(max_iter,int) or max_iter<1:
            raise ValueError('Invalid gate regularization/iteration budget')
        self.l2=float(l2);self.max_iter=max_iter

    @staticmethod
    def _design(P):
        P=np.asarray(P,dtype=float)
        if P.ndim!=2 or P.shape[1]<1 or not np.isfinite(P).all() or np.any((P<0)|(P>1)):
            raise ValueError('Expert probabilities must be a finite [0,1] matrix')
        clipped=np.clip(P,1e-5,1-1e-5)
        return P,np.column_stack([np.ones(len(P)),np.log(clipped/(1-clipped)),2*np.abs(P-.5)])

    def _objective(self,flat,P,Z,y,weights):
        W=flat.reshape(P.shape[1],Z.shape[1]);mix=softmax(Z@W.T,axis=1)
        raw_q=np.sum(mix*P,axis=1)
        q=np.clip(raw_q,1e-12,1-1e-12)
        loss=float(np.mean(weights*(-y*np.log(q)-(1-y)*np.log1p(-q)))+.5*self.l2*np.sum(W*W))
        # dq/dlogit_e = weight_e * (expert_probability_e - mixture_probability).
        coefficient=weights*(q-y)/(q*(1-q))/len(y)
        coefficient[(raw_q<=1e-12)|(raw_q>=1-1e-12)]=0
        grad=(coefficient[:,None]*mix*(P-raw_q[:,None])).T@Z+self.l2*W
        return loss,grad.ravel()

    def fit(self,P,y,sample_weight=None):
        P,Z=self._design(P);y=np.asarray(y,dtype=float)
        if y.shape!=(len(P),) or set(np.unique(y))!={0,1}:raise ValueError('Both gate classes required')
        weights=np.ones(len(P)) if sample_weight is None else np.asarray(sample_weight,dtype=float)
        if weights.shape!=y.shape or not np.isfinite(weights).all() or np.any(weights<=0):raise ValueError('Invalid gate weights')
        weights=weights/weights.mean()
        result=minimize(self._objective,np.zeros(P.shape[1]*Z.shape[1]),args=(P,Z,y,weights),
            method='L-BFGS-B',jac=True,options={'maxiter':self.max_iter,'ftol':1e-10,'gtol':1e-6})
        if not result.success:raise ValueError(f'Soft gate failed to converge: {result.message}')
        self.coef_=result.x.reshape(P.shape[1],Z.shape[1]);self.n_experts_=P.shape[1]
        self.optimization_=dict(success=True,iterations=int(result.nit),objective=float(result.fun))
        return self

    def weights(self,P):
        P,Z=self._design(P)
        if not hasattr(self,'coef_'):raise NotFittedError('Fit the soft gate first')
        if P.shape[1]!=self.n_experts_:raise ValueError('Expert count differs from fitted gate')
        return softmax(Z@self.coef_.T,axis=1)

    def positive_probability(self,P):
        return np.sum(self.weights(P)*np.asarray(P),axis=1)


class AdaptiveMoE:
    def __init__(self,config):
        self.config=MoEConfig.from_dict(config) if isinstance(config,dict) else config
        self.config.__post_init__()
        if self.config.architecture!='adaptive':raise ValueError('AdaptiveMoE requires architecture=adaptive')
        if self.config.split_strategy!='source_host':raise ValueError('AdaptiveMoE requires explicit source-host evaluation')
        if self.config.feature_groups is not None:raise ValueError('Adaptive experts share inputs; feature_groups must be null')
        known={'linear','tree','extra_trees','gate_l2','gate_max_iter'}
        if set(self.config.adaptive_params)-known:raise ValueError('Unknown adaptive parameters')

    def fit(self,data,*,progress=None):
        for name in list(vars(self)):
            if name.endswith('_'):delattr(self,name)
        cfg=self.config;schema=GenericMoE(cfg)
        X,y=schema._validate_data(data)
        if cfg.host_column in X:raise ValueError('Host metadata must be excluded from adaptive inputs')
        splits,split_metadata=source_host_splits(data,y,cfg.host_column,cfg.random_state,cfg.host_fold)
        if progress:progress(dict(stage='host_split_ready',counts=split_metadata['counts']))
        # Reuse a single training-only schema/encoder for the three families.
        tree_params={'max_depth':12,'min_samples_leaf':4,'class_weight':'balanced',
            **cfg.adaptive_params.get('tree',{})}
        evaluator=SubsetEvaluator(data,cfg,EvaluationConfig(random_state=cfg.random_state,model_params=tree_params),split_indices=splits)
        template=evaluator._fit_subset(list(X))
        if progress:progress(dict(stage='tree_expert_fitted'))
        # Reuse this fitted DT as the tree expert; it also supplies train-only maps.
        self.features_=list(X);self.frequency_columns_=list(template.frequency_columns)
        self.categorical_columns_=list(template.categorical_columns);self.numeric_columns_=list(template.numeric_columns)
        train=splits['train'];gate=splits['gate'];rank=splits['rank']
        pool={};fit_counts=1
        for name in cfg.adaptive_experts:
            params=dict(cfg.adaptive_params.get(name,{}))
            if 'random_state' in params and params['random_state']!=cfg.random_state:raise ValueError('Use config.random_state for all experts')
            if name=='tree':
                pool[name]=template
                continue
            preprocess=clone(template.pipeline.named_steps['preprocess'])
            if name=='linear':
                transformers=[]
                for key,transformer,cols in preprocess.transformers:
                    if key=='numeric':transformer=Pipeline([('imputer',clone(transformer.named_steps['imputer'])),('scale',StandardScaler())])
                    transformers.append((key,transformer,cols))
                preprocess.set_params(transformers=transformers)
                model=LogisticRegression(**{'C':1.,'solver':'liblinear','class_weight':'balanced','max_iter':500,**params,'random_state':cfg.random_state})
            else:
                model=ExtraTreesClassifier(**{'n_estimators':32,'max_depth':12,'min_samples_leaf':4,
                    'class_weight':'balanced','n_jobs':1,**params,'random_state':cfg.random_state})
            expert=FittedSubsetModel(list(X),list(template.frequency_columns),list(template.categorical_columns),
                list(template.numeric_columns),dict(template.frequency_maps),Pipeline([('preprocess',preprocess),('model',model)]))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always',ConvergenceWarning)
                expert.pipeline.fit(expert.encode_frame(X.iloc[train]),y[train])
            if any(issubclass(w.category,ConvergenceWarning) for w in caught):raise ValueError(f'{name} expert did not converge')
            pool[name]=expert;fit_counts+=1
            if progress:progress(dict(stage='expert_fitted',expert=name))
        hosts=data[cfg.host_column].astype(str).to_numpy()
        Pg=np.column_stack([pool[n].predict_proba(X.iloc[gate])[:,1] for n in cfg.adaptive_experts])
        Pr=np.column_stack([pool[n].predict_proba(X.iloc[rank])[:,1] for n in cfg.adaptive_experts])
        wg=host_weights(hosts[gate])*compute_sample_weight('balanced',y[gate])
        wr=host_weights(hosts[rank]);trials=[];gates={}
        for count in range(cfg.min_experts,cfg.max_experts+1):
            for subset in combinations(range(len(pool)),count):
                g=SoftmaxMixtureGate(cfg.adaptive_params.get('gate_l2',.01),cfg.adaptive_params.get('gate_max_iter',250))
                g.fit(Pg[:,subset],y[gate],wg)
                probability=g.positive_probability(Pr[:,subset])
                ap=float(average_precision_score(y[rank],probability,sample_weight=wr))
                names=[cfg.adaptive_experts[i] for i in subset]
                key=tuple(names);gates[key]=g
                trials.append(dict(experts=names,n_experts=count,host_balanced_rank_ap=ap,
                    optimization=g.optimization_))
                if progress:progress(dict(stage='gate_fitted',experts=names,rank_ap=ap))
        best=max(t['host_balanced_rank_ap'] for t in trials)
        candidates=[t for t in trials if t['host_balanced_rank_ap']>=best-cfg.expert_selection_ap_tolerance]
        selected=min(candidates,key=lambda t:(t['n_experts'],-t['host_balanced_rank_ap'],tuple(t['experts'])))
        self.expert_names_=selected['experts'];self.experts_={n:pool[n] for n in self.expert_names_}
        self.gate_=gates[tuple(self.expert_names_)]
        self.split_indices_=splits;self.X_raw_=X;self.y_=y;self.host_values_=hosts
        score=self.predict_proba(X.iloc[rank])[:,1]
        self.baseline_ap_=float(average_precision_score(y[rank],score,sample_weight=wr))
        self.metadata_=dict(architecture='heterogeneous dense experts + input-dependent softmax convex mixture',
            config=_jsonable(asdict(cfg)),n_rows=len(X),features=list(X),n_features=len(X),
            data_fingerprint=dataset_fingerprint(X,y),host_fingerprint=dataset_fingerprint(data[[cfg.host_column]],y),
            split_counts={n:len(v) for n,v in splits.items()},split_strategy='source_host',source_host_split=split_metadata,
            candidate_experts=cfg.adaptive_experts,selected_experts=self.expert_names_,n_experts=len(self.expert_names_),
            expert_selection=trials,expert_selection_ap_tolerance=cfg.expert_selection_ap_tolerance,
            baseline_rank_ap=self.baseline_ap_,unweighted_rank_ap=float(average_precision_score(y[rank],score)),
            baseline_rank_ap_definition='AP with inverse-source-host-size sample weights',
            mean_rank_gate_weights=self.gate_.weights(np.column_stack([self.experts_[n].predict_proba(X.iloc[rank])[:,1] for n in self.expert_names_])).mean(axis=0).tolist(),
            expert_weight_fits_including_schema_template=fit_counts,gate_weight_fits=len(trials),test_evaluated=False,
            sklearn_version=sklearn.__version__,
            limitations=['Dense gating executes every selected expert; not sparse routing.',
                        'Rank is used for expert selection and importance, not independent confirmation.',
                        'A single host-fold is not four-fold stability verification.',
                        'Minimum expert count within a finite candidate pool is not globally optimal MoE design.'])
        return self

    def predict_proba(self,frame):
        if not hasattr(self,'gate_'):raise NotFittedError('Fit AdaptiveMoE first')
        P=np.column_stack([self.experts_[n].predict_proba(frame)[:,1] for n in self.expert_names_])
        score=self.gate_.positive_probability(P)
        return np.column_stack([1-score,score])

    def rank_features(self,*,progress=None):
        if not hasattr(self,'X_raw_'):raise ValueError('Checkpoint has no training rows; fit again to rank')
        idx=self.split_indices_['rank'];X=self.X_raw_.iloc[idx];y=self.y_[idx];hosts=self.host_values_[idx]
        weights=host_weights(hosts);base=self.predict_proba(X)[:,1]
        baseline=float(average_precision_score(y,base,sample_weight=weights))
        rng=np.random.default_rng(self.config.random_state);rows=[];details=[];byhost={}
        positions={h:np.flatnonzero(hosts==h) for h in sorted(set(hosts))}
        for col in self.features_:
            decreases=[];brier={h:[] for h in positions}
            for repeat in range(self.config.n_repeats):
                altered=X.copy();values=altered[col].to_numpy(copy=True)
                # Preserve per-host distributions; do not reward host identity.
                for local in positions.values():values[local]=rng.permutation(values[local])
                altered[col]=values
                score=self.predict_proba(altered)[:,1]
                decreases.append(baseline-float(average_precision_score(y,score,sample_weight=weights)))
                for h,local in positions.items():brier[h].append(float(np.mean((y[local]-score[local])**2-(y[local]-base[local])**2)))
            mean=float(np.mean(decreases));std=float(np.std(decreases))
            rows.append({'변수':col,'전문가 그룹':'+'.join(self.expert_names_),'AP 감소량':mean})
            details.append(dict(feature=col,host_balanced_ap_drop=mean,permutation_std=std,
                positive_repeat_fraction=float(np.mean(np.array(decreases)>0))))
            byhost[col]={h:float(np.mean(v)) for h,v in brier.items()}
            if progress:progress(dict(stage='feature_ranked',feature=col,ap_drop=mean))
        ranking=pd.DataFrame(rows).sort_values('AP 감소량',ascending=False,kind='stable').reset_index(drop=True)
        ranking.insert(0,'순위',np.arange(1,len(ranking)+1));self.ranking_=ranking[RANKING_COLUMNS]
        self.importance_diagnostics_=pd.DataFrame(details)
        self.metadata_.update(permutation_mode='within-source-host',permutation_repeats=self.config.n_repeats,
            per_host_brier_deterioration=byhost,ranking_columns=RANKING_COLUMNS,
            ranking_score_definition='mean within-host permutation decrease of host-balanced AP; descending')
        return self.ranking_.copy()

    def __getstate__(self):
        result=vars(self).copy()
        for n in ['X_raw_','y_','host_values_']:result.pop(n,None)
        return result

    def save(self,output_dir):
        if not hasattr(self,'metadata_'):raise NotFittedError('Fit first')
        path=Path(output_dir);path.mkdir(parents=True,exist_ok=True)
        joblib.dump(self,path/'model.joblib')
        np.savez_compressed(path/'split_indices.npz',**self.split_indices_)
        (path/'metadata.json').write_text(json.dumps(_jsonable(self.metadata_),ensure_ascii=False,indent=2,allow_nan=False))
        if hasattr(self,'importance_diagnostics_'):
            self.importance_diagnostics_.to_csv(path/'importance_diagnostics.csv',index=False,encoding='utf-8-sig')
