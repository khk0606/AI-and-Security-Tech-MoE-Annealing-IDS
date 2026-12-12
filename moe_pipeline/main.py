"""Single entry point for training a MoE or using a compatible existing ranking.

No dataset is loaded and no model is trained merely by importing this module.
Annealing is optional and explicit. The two-stage detector is a separate stage.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

if __package__:
    from .ranking_io import (
        load_feature_ranking, prepare_annealing_input,
        save_annealing_input, save_feature_ranking,
    )
else:
    from ranking_io import (
        load_feature_ranking, prepare_annealing_input,
        save_annealing_input, save_feature_ranking,
    )


def read_dataset(path: str | Path):
    import pandas as pd

    path = Path(path).expanduser().resolve()
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        names = next(csv.reader(stream), None)
    if not names or len(names) != len(set(names)):
        raise ValueError("데이터 CSV 헤더가 없거나 중복 열 이름이 있습니다.")
    # Match the shared notebook's ordinary pd.read_csv behavior. Type overrides
    # in MoEConfig decide how raw columns are encoded after splitting.
    return pd.read_csv(path, encoding="utf-8-sig"), path


def train_moe(args) -> int:
    # Lazy import keeps the existing-ranking path independent of model training.
    if __package__:
        from .MoE import create_moe, MoEConfig
    else:
        from MoE import create_moe, MoEConfig

    config_path = Path(args.config).expanduser().resolve()
    config_values=json.loads(config_path.read_text(encoding="utf-8-sig"))
    if getattr(args,'host_fold',None) is not None:config_values['host_fold']=args.host_fold
    config = MoEConfig.from_dict(config_values)
    if args.run_annealing:
        if args.initial_k is None:
            raise ValueError("--run-annealing에는 --initial-k가 필요합니다.")
        _load_search_configs(args)
        _ensure_fresh_search_output(Path(args.output).expanduser().resolve()/"annealing")
    frame, data_path = read_dataset(args.data)
    if args.initial_k is not None:
        possible = config.feature_columns
        if possible is None:
            possible = [c for c in frame.columns if c not in {config.target, *config.exclude_columns}]
        if not 1 <= args.initial_k <= len(possible):
            raise ValueError(f"initial-k는 1~{len(possible)} 범위여야 합니다.")
    print(f"MoE 학습 시작: {len(frame):,}행. 정답 열={config.target}", flush=True)
    model = create_moe(config).fit(frame)
    ranking = model.rank_features()
    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    model.save(output)
    ranking_path = save_feature_ranking(ranking, output / "moe_feature_importance_37.csv")
    # The historical filename is intentionally kept for downstream compatibility.
    # Actual n_features may differ from 37 and is recorded in the manifest.
    manifest = prepare_annealing_input(
        ranking, args.initial_k, ranking_source=str(ranking_path),
        data_source=str(data_path), split_source=str(output / "split_indices.npz"),
    )
    manifest["config_source"] = str(config_path)
    save_annealing_input(manifest, output / "annealing_input.json")
    print(ranking.to_string(index=False))
    print(f"전체 변수 수: {len(ranking)} | 순위표 저장: {ranking_path}")
    if args.run_annealing:
        splits, upstream = model.split_indices_, model.metadata_
        del model
        return _run_search(
            args, frame, data_path, config, ranking,
            output=output/"annealing", split_indices=splits,
            upstream_metadata=upstream, ranking_source=ranking_path,
        )
    print("MoE 순위 생성 완료. Annealing은 --run-annealing 또는 anneal 명령으로 실행하세요.")
    return 0


def use_ranking(args) -> int:
    ranking_path = Path(args.ranking_csv).expanduser().resolve()
    expected_features = None
    data_source = None
    if args.data is not None:
        if args.config is None:
            raise ValueError("데이터와 순위를 대조하려면 --config도 지정하세요.")
        if __package__:
            from .MoE import MoEConfig
        else:
            from MoE import MoEConfig
        config = MoEConfig.from_dict(
            json.loads(Path(args.config).expanduser().read_text(encoding="utf-8-sig"))
        )
        frame, data_path = read_dataset(args.data)
        if config.target not in frame.columns:
            raise ValueError(f"정답 열이 없습니다: {config.target}")
        excluded = {config.target, *config.exclude_columns}
        expected_features = config.feature_columns
        if expected_features is None:
            expected_features = [c for c in frame.columns if c not in excluded]
        if any(c in excluded for c in expected_features):
            raise ValueError("입력 목록에 정답 또는 제외할 열이 포함돼 있습니다.")
        if set(expected_features) - set(frame.columns):
            raise ValueError("설정한 입력 변수가 데이터 CSV에 없습니다.")
        data_source = str(data_path)
    elif args.config is not None:
        raise ValueError("--config는 --data와 함께 지정하세요.")
    ranking = load_feature_ranking(ranking_path, expected_features)
    output = Path(args.output).expanduser().resolve()
    dest = output / "moe_feature_importance_37.csv"
    if dest.resolve() == ranking_path:
        raise ValueError("원본 순위 CSV와 다른 출력 폴더를 지정하세요.")
    # Validate all requested options before creating output files.
    manifest = prepare_annealing_input(
        ranking, args.initial_k, ranking_source=str(ranking_path),
        data_source=data_source,
    )
    save_feature_ranking(ranking, dest)
    save_annealing_input(manifest, output / "annealing_input.json")
    print(f"기존 순위 CSV 확인 완료: {len(ranking)}개 변수")
    if args.initial_k is not None:
        print(f"사용자가 설정한 초기 개수: {args.initial_k} (최적 개수가 아닙니다.)")
    else:
        print("초기 개수는 아직 설정하지 않았습니다.")
    print(f"입력 명세 저장: {output / 'annealing_input.json'}")
    print("이 명령은 MoE 재학습이나 annealing 탐색을 실행하지 않습니다.")
    return 0


def _search_modules():
    if __package__:
        from .annealing import AnnealingConfig, AnnealingSelector
        from .evaluation import EvaluationConfig, SubsetEvaluator, load_split_indices
    else:
        from annealing import AnnealingConfig, AnnealingSelector
        from evaluation import EvaluationConfig, SubsetEvaluator, load_split_indices
    return AnnealingConfig, AnnealingSelector, EvaluationConfig, SubsetEvaluator, load_split_indices


def _json_config(path) -> dict:
    if path is None:
        return {}
    value=json.loads(Path(path).expanduser().read_text(encoding="utf-8-sig"))
    if not isinstance(value,dict):
        raise ValueError("설정 파일은 JSON 객체여야 합니다.")
    return value


def _load_search_configs(args):
    AnnealingConfig, _, EvaluationConfig, _, _ = _search_modules()
    search_values=_json_config(args.annealing_config)
    if args.initial_k is not None:
        search_values["initial_k"]=args.initial_k
    if args.budget is not None:
        search_values["max_evaluations"]=args.budget
    search=AnnealingConfig.from_dict(search_values)
    eval_values=_json_config(args.evaluation_config)
    if "max_fpr" in eval_values and eval_values["max_fpr"] != search.max_fpr:
        raise ValueError("평가 설정과 탐색 설정의 max_fpr가 달라서는 안 됩니다.")
    eval_values["max_fpr"]=search.max_fpr
    if args.max_train_rows is not None:
        eval_values["max_train_rows"]=args.max_train_rows
    evaluation=EvaluationConfig.from_dict(eval_values)
    return search,evaluation


def _ensure_fresh_search_output(output):
    prior=[p for p in ["annealing_result.json","search_history.csv","selected_features.csv",
                       "selected_model.joblib","run_metadata.json"] if (Path(output)/p).exists()]
    if prior:
        raise ValueError(f"이전 탐색 결과가 있는 폴더입니다. 새 출력 폴더를 지정하세요: {prior}")


def _run_search(args,frame,data_path,moe_config,ranking,*,output,split_indices=None,
                upstream_metadata=None,ranking_source=None):
    _,AnnealingSelector,_,SubsetEvaluator,_ = _search_modules()
    search_config,eval_config=_load_search_configs(args)
    output=Path(output).expanduser().resolve()
    # Do not mix prior successful models with a failed or different new search.
    _ensure_fresh_search_output(output)
    started=time.perf_counter()
    evaluator=SubsetEvaluator(frame,moe_config,eval_config,split_indices=split_indices)
    if __package__:
        from .ranking_io import validate_ranking
    else:
        from ranking_io import validate_ranking
    ranking=validate_ranking(ranking,expected_features=evaluator.features_)
    provenance="external_ranking_unverified"
    if upstream_metadata is not None:
        if upstream_metadata.get("n_rows") != len(frame):
            raise ValueError("저장된 MoE 분할의 행 수가 현재 데이터와 다릅니다.")
        if upstream_metadata.get("features") != evaluator.features_:
            raise ValueError("저장된 MoE 입력 열 또는 열 순서가 현재 데이터와 다릅니다.")
        fingerprint=upstream_metadata.get("data_fingerprint")
        if fingerprint is not None:
            if fingerprint != evaluator.metadata_["data_fingerprint"]:
                raise ValueError("저장된 MoE와 데이터 내용·자료형·행 순서가 다릅니다.")
            provenance="data_and_split_identity_verified_ranking_source_recorded"
        else:
            provenance="legacy_split_metadata_without_data_fingerprint"
        host_fingerprint=upstream_metadata.get('host_fingerprint')
        if host_fingerprint is not None and host_fingerprint!=evaluator.metadata_.get('host_fingerprint'):
            raise ValueError('저장된 MoE와 현재 데이터의 발신 호스트 정보가 다릅니다.')
    print(f"Annealing 시작: 변수 {len(ranking)}개, 초기 {search_config.initial_k}개, "
          f"고유 평가 예산 {search_config.max_evaluations}회",flush=True)
    print("후보별 DT를 학습합니다. 최종 테스트는 탐색에 사용하지 않습니다.",flush=True)
    result=AnnealingSelector(search_config).fit(ranking,evaluator)
    for warning in result.summary.get("warnings",[]):
        print(f"주의: {warning}",flush=True)
    output.mkdir(parents=True,exist_ok=True)
    result.save(output)
    selected_artifact=None
    if result.selected_features is not None:
        selected_artifact=evaluator.save_selected(
            result.selected_features,output,evaluate_test=args.evaluate_test,
        )
    import numpy as np
    np.savez_compressed(output/"search_split_indices.npz",**evaluator.split_indices_)
    run_info={
        "status":result.status,"data_source":str(data_path),
        "ranking_source":str(ranking_source) if ranking_source else None,
        "provenance":provenance,"evaluation":evaluator.metadata_,
        "selected_model":selected_artifact,
        "selected_model_refit_count":int(result.selected_features is not None),
        "total_candidate_fits_including_selected_refit":evaluator.fit_count_,
        "elapsed_seconds":time.perf_counter()-started,
        "test_used_during_search":False,
        "test_requested":args.evaluate_test,
        "notes":[
            "평가 예산은 기준 전체 입력과 초기 조합을 포함합니다.",
            "선택 모델 저장을 위한 동일 학습/보정 데이터 재학습 1회는 탐색 평가 예산 밖입니다.",
            "MoE의 gate/rank 구간을 재사용하면 순위 산출에도 사용된 개발 구간입니다.",
            "외부 순위 CSV가 같은 데이터로 생성됐는지는 CSV 형식만으로 증명할 수 없습니다.",
            "전체 입력 모델보다 더 좋은 성능 또는 전역 최적 변수 조합을 보장하지 않습니다.",
            "정밀 탐지 모델 및 실시간 라우팅은 이 명령에서 학습하지 않습니다.",
        ],
    }
    (output/"run_metadata.json").write_text(
        json.dumps(run_info,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8",
    )
    print(f"탐색 결과: {result.status}")
    if result.selected_features is not None:
        print(f"선택 변수 {len(result.selected_features)}개: {result.selected_features}")
    else:
        print("조건을 만족한 조합이 없습니다. 실패 결과와 탐색 기록을 저장했습니다.")
    print(f"결과 폴더: {output}")
    return 0 if result.selected_features is not None else 3


def anneal(args) -> int:
    if __package__:
        from .MoE import MoEConfig
    else:
        from MoE import MoEConfig
    _,_,_,_,load_splits=_search_modules()
    _load_search_configs(args)
    _ensure_fresh_search_output(Path(args.output).expanduser().resolve())
    config=MoEConfig.from_dict(_json_config(args.config))
    frame,data_path=read_dataset(args.data)
    ranking_path=Path(args.ranking_csv).expanduser().resolve()
    ranking=load_feature_ranking(ranking_path)
    splits,upstream=None,None
    if args.split_indices is not None:
        split_path=Path(args.split_indices).expanduser().resolve()
        splits=load_splits(split_path)
        metadata_path=split_path.parent/"metadata.json"
        if metadata_path.exists():
            upstream=json.loads(metadata_path.read_text(encoding="utf-8-sig"))
    return _run_search(
        args,frame,data_path,config,ranking,output=args.output,
        split_indices=splits,upstream_metadata=upstream,ranking_source=ranking_path,
    )


def _add_search_options(parser,*,add_initial_k=False):
    if add_initial_k:
        parser.add_argument("--initial-k",type=int,required=True,help="사용자가 정하는 초기 개수")
    parser.add_argument("--annealing-config",default=None,help="선택: 탐색 설정 JSON")
    parser.add_argument("--evaluation-config",default=None,help="선택: 후보 평가 설정 JSON")
    parser.add_argument("--budget",type=int,default=None,help="고유 후보 평가 상한, 기준 모델 포함")
    parser.add_argument("--max-train-rows",type=int,default=None,help="모든 후보에 공통으로 쓸 고정 학습 표본 상한")
    parser.add_argument("--evaluate-test",action="store_true",help="선택 종료 후에만 보관 테스트를 1회 평가")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="범용 MoE와 공유 순위 CSV의 공통 진입점")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train-moe", help="회사별 설정으로 MoE를 학습하고 순위 CSV 저장")
    train.add_argument("--data", required=True, help="입력 데이터 CSV")
    train.add_argument("--config", required=True, help="MoEConfig JSON")
    train.add_argument("--output", required=True, help="결과 폴더")
    train.add_argument("--initial-k", type=int, default=None, help="선택: annealing 출발 개수")
    train.add_argument('--host-fold',type=int,choices=range(4),default=None,help='선택: 발신 호스트 역할 회전 0~3; source_host 설정용')
    train.add_argument("--run-annealing",action="store_true",help="MoE 순위 생성 후 annealing까지 연속 실행")
    _add_search_options(train)
    train.set_defaults(handler=train_moe)
    reuse = commands.add_parser("use-ranking", help="기존 MoE 순위 CSV를 재학습 없이 읽기")
    reuse.add_argument("--ranking-csv", required=True)
    reuse.add_argument("--output", required=True)
    reuse.add_argument("--initial-k", type=int, default=None)
    reuse.add_argument("--data", default=None, help="선택: 순위표와 변수 이름을 대조할 CSV")
    reuse.add_argument("--config", default=None, help="--data와 함께 사용하는 설정")
    reuse.set_defaults(handler=use_ranking)
    search=commands.add_parser("anneal",help="기존 또는 새 MoE 순위로 변수 조합 탐색")
    search.add_argument("--data",required=True)
    search.add_argument("--config",required=True,help="데이터/전처리 MoEConfig JSON")
    search.add_argument("--ranking-csv",required=True)
    search.add_argument("--split-indices",default=None,help="선택: 해당 MoE의 split_indices.npz")
    search.add_argument("--output",required=True)
    _add_search_options(search,add_initial_k=True)
    search.set_defaults(handler=anneal)
    cascade=commands.add_parser('cascade',help='선택 기본 DT와 전체 입력 DT를 조건부 2단계로 연결·검증')
    cascade.add_argument('--data',required=True)
    cascade.add_argument('--config',required=True)
    cascade.add_argument('--annealing-output',required=True)
    cascade.add_argument('--detailed-model',required=True)
    cascade.add_argument('--cascade-config',default=None)
    cascade.add_argument('--output',required=True)
    cascade.add_argument('--evaluate-test',action='store_true',help='설정 고정·개발 조건 통과 후 최종 테스트 평가')
    cascade.set_defaults(handler=cascade_entry)
    study=commands.add_parser('routing-study',help='기존 테스트를 사용하지 않는 DT/LR 라우터 성능·비용 비교')
    study.add_argument('--data',required=True)
    study.add_argument('--config',required=True)
    study.add_argument('--annealing-output',required=True)
    study.add_argument('--detailed-model',required=True)
    study.add_argument('--output',required=True)
    study.set_defaults(handler=routing_study_entry)
    validation=commands.add_parser('validate-pipeline',help='Adaptive MoE→annealing→탐지의 발신 호스트 회전 검증')
    validation.add_argument('--data',required=True)
    validation.add_argument('--config',required=True)
    validation.add_argument('--output',required=True)
    validation.add_argument('--folds',type=int,nargs='+',default=[0,1,2,3])
    validation.add_argument('--initial-k',type=int,default=15)
    validation.add_argument('--budget',type=int,default=50)
    validation.set_defaults(handler=validation_entry)
    return parser


def cascade_entry(args):
    if __package__:
        from .cascade_experiment import run_cascade
    else:
        from cascade_experiment import run_cascade
    return run_cascade(args)


def routing_study_entry(args):
    if __package__:
        from .routing_study import run_routing_study
    else:
        from routing_study import run_routing_study
    return run_routing_study(args)


def validation_entry(args):
    if __package__:
        from .pipeline_validation import run_pipeline_validation
    else:
        from pipeline_validation import run_pipeline_validation
    return run_pipeline_validation(args)


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.exit(2, f"오류: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
