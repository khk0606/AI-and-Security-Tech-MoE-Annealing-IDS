"""Normal early exit with conditional detailed inference, not live packet capture."""
from dataclasses import dataclass
import numbers
import numpy as np
import pandas as pd


@dataclass
class CascadeConfig:
    max_fpr: float = .002
    max_recall_drop: float = .005
    min_recall: float = .95
    min_route_recall: float = .995
    calibration_route_recall: float = .999
    max_route_candidates: int = 256

    def __post_init__(self):
        for name in ('max_fpr','max_recall_drop','min_recall','min_route_recall','calibration_route_recall'):
            v=getattr(self,name)
            if isinstance(v,bool) or not isinstance(v,numbers.Real) or not np.isfinite(v) or not 0<=v<=1:
                raise ValueError(f'{name} must be in [0,1]')
        if isinstance(self.max_route_candidates,bool) or not isinstance(self.max_route_candidates,numbers.Integral) or self.max_route_candidates<2:
            raise ValueError('max_route_candidates must be an integer >= 2')


def _vectors(y,basic,detailed):
    y=np.asarray(y)
    basic=np.asarray(basic,dtype=float); detailed=np.asarray(detailed,dtype=float)
    if any(v.ndim!=1 for v in [y,basic,detailed]) or not len(y) or not (len(y)==len(basic)==len(detailed)):
        raise ValueError('Matching nonempty 1D vectors required')
    if set(np.unique(y))!={0,1}:
        raise ValueError('Both binary classes required')
    if any(not np.isfinite(v).all() or np.any((v<0)|(v>1)) for v in [basic,detailed]):
        raise ValueError('Scores must be finite values in [0,1]')
    return y,basic,detailed


def classification_metrics(y,predicted,routed=None):
    y=np.asarray(y); predicted=np.asarray(predicted)
    if y.ndim!=1 or predicted.ndim!=1 or len(y)!=len(predicted) or not len(y):
        raise ValueError('Matching nonempty 1D labels required')
    if not set(np.unique(y))<={0,1} or not set(np.unique(predicted))<={0,1}:
        raise ValueError('Binary labels required')
    if set(np.unique(y))!={0,1}:
        raise ValueError('Both classes required for recall and FPR')
    pos=predicted.astype(bool); attack=y==1
    tp=int(np.sum(pos&attack)); fp=int(np.sum(pos&~attack))
    fn=int(np.sum(~pos&attack)); tn=int(np.sum(~pos&~attack))
    precision=tp/(tp+fp) if tp+fp else 0.
    recall=tp/(tp+fn)
    result=dict(recall=recall,fpr=fp/(fp+tn),precision=precision,
                f1=2*precision*recall/(precision+recall) if precision+recall else 0.,
                tp=tp,fp=fp,fn=fn,tn=tn,n_rows=len(y))
    if routed is not None:
        routed=np.asarray(routed,dtype=bool)
        if routed.shape!=y.shape: raise ValueError('Routing mask shape mismatch')
        result.update(n_routed=int(routed.sum()),route_fraction=float(routed.mean()),
                      route_attack_recall=float(np.mean(routed[attack])),
                      early_exit_attack_count=int(np.sum(~routed&attack)),
                      detailed_missed_attack_count=int(np.sum(routed&attack&~pos)))
    return result


def select_cascade_thresholds(y,basic_scores,detailed_scores,config,required_recall,*,collect_all=False):
    """Gate/calibration data only. Joint constraints use ALL normal/attack rows.

    Minimize routed fraction over a bounded grid of unique basic score cutoffs.
    For each cutoff choose maximal calibration recall under the GLOBAL FPR cap.
    Equal-score groups are never split. Route >= cutoff; detailed attack >= cutoff.
    """
    if not isinstance(config,CascadeConfig): raise TypeError('CascadeConfig required')
    config.__post_init__()
    if not np.isfinite(required_recall) or not 0<=required_recall<=1: raise ValueError('Invalid recall bound')
    required_recall=max(float(required_recall),config.min_recall)
    y,basic,detailed=_vectors(y,basic_scores,detailed_scores)
    cutoffs=np.unique(np.r_[0.,basic,np.nextafter(1.,np.inf)])
    if len(cutoffs)>config.max_route_candidates:
        idx=np.unique(np.rint(np.linspace(0,len(cutoffs)-1,config.max_route_candidates)).astype(int))
        cutoffs=cutoffs[idx]
    n_attack=int(np.sum(y==1)); n_normal=len(y)-n_attack
    history=[];selected_result=None
    for cutoff in cutoffs[::-1]:
        routed=basic>=cutoff
        route_recall=float(np.sum(routed&(y==1))/n_attack)
        row={'route_threshold':float(cutoff),'route_fraction':float(routed.mean()),
             'route_attack_recall':route_recall,'feasible':False}
        if route_recall<max(config.min_route_recall,config.calibration_route_recall,required_recall):
            row['reason']='routing_would_discard_too_many_attacks';history.append(row);continue
        if not routed.any():
            metrics=classification_metrics(y,np.zeros(len(y),dtype=np.int8),routed)
            row.update(detailed_threshold=float(np.nextafter(1.,np.inf)),metrics=metrics,feasible=True,reason='feasible')
            history.append(row)
            candidate=dict(status='feasible',route_threshold=float(cutoff),detailed_threshold=row['detailed_threshold'],
                        required_recall=required_recall,calibration_metrics=metrics,history=history,
                        objective='minimum route fraction on bounded calibration cutoff grid')
            if not collect_all:return candidate
            if selected_result is None:selected_result=candidate
            continue
        scores=detailed[routed]; labels=y[routed]
        order=np.argsort(-scores,kind='stable');scores=scores[order];labels=labels[order]
        ends=np.flatnonzero(np.r_[scores[:-1]!=scores[1:],True])
        tp=np.cumsum(labels==1);fp=np.cumsum(labels==0)
        valid=ends[fp[ends]/n_normal<=config.max_fpr]
        threshold=float(np.nextafter(1.,np.inf))
        if len(valid) and tp[valid].max()>0:
            best=valid[np.flatnonzero(tp[valid]==tp[valid].max())[0]]
            threshold=float(scores[best])
        pred=routed&(detailed>=threshold)
        metrics=classification_metrics(y,pred,routed)
        feasible=metrics['recall']>=required_recall and metrics['fpr']<=config.max_fpr
        row.update(detailed_threshold=threshold,metrics=metrics,feasible=bool(feasible),
                   reason='feasible' if feasible else 'classification_constraints_failed')
        history.append(row)
        if feasible:
            candidate=dict(status='feasible',route_threshold=float(cutoff),
                        detailed_threshold=threshold,required_recall=required_recall,
                        calibration_metrics=metrics,history=history,
                        objective='minimum route fraction on bounded calibration cutoff grid')
            if not collect_all:return candidate
            if selected_result is None:selected_result=candidate
    return selected_result or dict(status='no_feasible_router',required_recall=required_recall,history=history)


@dataclass
class TwoStageDetector:
    basic_model: object
    detailed_model: object
    route_threshold: float
    detailed_threshold: float

    def __post_init__(self):
        for value in [self.route_threshold,self.detailed_threshold]:
            if isinstance(value,bool) or not isinstance(value,numbers.Real) or not np.isfinite(value) or not 0<=value<=np.nextafter(1.,np.inf):
                raise ValueError('Invalid threshold')
        if not set(self.basic_model.features)<=set(self.detailed_model.features):
            raise ValueError('Detailed inputs must include the basic feature set')

    def predict_details(self,frame):
        """Only routed rows invoke the detailed preprocessor and model.

        Frame has precomputed original features; it does not capture packets or
        implement lazy network feature extraction. Row positions are preserved.
        """
        if not isinstance(frame,pd.DataFrame) or frame.columns.has_duplicates:
            raise ValueError('Unique DataFrame columns required')
        missing=set(self.basic_model.features)-set(frame.columns)
        if missing: raise ValueError(f'Missing basic features: {sorted(missing)}')
        n=len(frame);pred=np.zeros(n,dtype=np.int8)
        if n==0:
            return dict(prediction=pred,routed=np.zeros(0,dtype=bool),basic_score=np.zeros(0),detailed_score=np.zeros(0))
        scores=np.asarray(self.basic_model.predict_proba(frame)[:,1])
        if scores.shape!=(n,) or not np.isfinite(scores).all() or np.any((scores<0)|(scores>1)):
            raise ValueError('Invalid basic scores')
        routed=scores>=self.route_threshold
        detail=np.full(n,np.nan)
        if routed.any():
            missing=set(self.detailed_model.features)-set(frame.columns)
            if missing: raise ValueError(f'Missing routed detailed features: {sorted(missing)}')
            idx=np.flatnonzero(routed)
            values=np.asarray(self.detailed_model.predict_proba(frame.iloc[idx])[:,1])
            if values.shape!=(len(idx),) or not np.isfinite(values).all() or np.any((values<0)|(values>1)):
                raise ValueError('Invalid detailed scores')
            detail[idx]=values;pred[idx]=(values>=self.detailed_threshold).astype(np.int8)
        return dict(prediction=pred,routed=routed,basic_score=scores,detailed_score=detail)

    def predict(self,frame):
        return self.predict_details(frame)['prediction']
