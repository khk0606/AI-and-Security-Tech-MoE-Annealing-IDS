"""Shared ranking contract for the original notebook and configurable MoE.

This module validates rankings and prepares search inputs. It does not select
an optimal subset or implement annealing.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

RANKING_COLUMNS = ["순위", "변수", "전문가 그룹", "AP 감소량"]


def validate_ranking(
    ranking: pd.DataFrame, expected_features: Iterable[str] | None = None
) -> pd.DataFrame:
    """Return a validated, rank-ordered copy; preserve zero/negative scores."""
    if not isinstance(ranking, pd.DataFrame):
        raise TypeError("ranking은 pandas DataFrame이어야 합니다.")
    if list(ranking.columns) != RANKING_COLUMNS:
        raise ValueError(f"순위 CSV 열은 정확히 {RANKING_COLUMNS}이어야 합니다.")
    if ranking.empty:
        raise ValueError("순위표가 비어 있습니다.")
    result = ranking.copy()
    for column in ("변수", "전문가 그룹"):
        if result[column].isna().any() or not result[column].map(
            lambda x: isinstance(x, str) and bool(x.strip())
        ).all():
            raise ValueError(f"'{column}'에는 비어 있지 않은 문자열이 필요합니다.")
    if result["변수"].duplicated().any():
        raise ValueError("순위표에 중복 변수 이름이 있습니다.")
    ranks = pd.to_numeric(result["순위"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(ranks).all() or not np.equal(ranks, np.floor(ranks)).all():
        raise ValueError("순위는 유한한 정수여야 합니다.")
    if sorted(ranks.tolist()) != list(range(1, len(result) + 1)):
        raise ValueError("순위는 중복 없이 1부터 변수 수까지 이어져야 합니다.")
    scores = pd.to_numeric(result["AP 감소량"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError("AP 감소량에는 NaN이나 무한대가 올 수 없습니다.")
    result["순위"] = ranks.astype(int)
    result["AP 감소량"] = scores
    result = result.sort_values("순위", kind="stable").reset_index(drop=True)
    values = result["AP 감소량"].to_numpy()
    if np.any(values[1:] > values[:-1]):
        raise ValueError("AP 감소량은 순위 순서대로 내림차순이어야 합니다.")
    if expected_features is not None:
        expected = list(expected_features)
        if len(expected) != len(set(expected)):
            raise ValueError("expected_features에 중복 이름이 있습니다.")
        actual = set(result["변수"])
        if actual != set(expected):
            missing, extra = sorted(set(expected) - actual), sorted(actual - set(expected))
            raise ValueError(f"데이터와 순위표의 변수 집합이 다릅니다. 누락={missing}, 추가={extra}")
    return result


def load_feature_ranking(
    csv_path: str | Path, expected_features: Iterable[str] | None = None
) -> pd.DataFrame:
    """Read the original UTF-8/BOM CSV without interpreting feature names as NA."""
    path = Path(csv_path)
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), None)
    if header != RANKING_COLUMNS:
        raise ValueError(f"순위 CSV 헤더는 정확히 {RANKING_COLUMNS}이어야 합니다.")
    ranking = pd.read_csv(
        path, encoding="utf-8-sig", keep_default_na=False, float_precision="round_trip",
        dtype={"변수": str, "전문가 그룹": str},
    )
    return validate_ranking(ranking, expected_features)


def save_feature_ranking(ranking: pd.DataFrame, csv_path: str | Path) -> Path:
    ranking = validate_ranking(ranking)
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ranking.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def prepare_annealing_input(
    ranking: pd.DataFrame,
    initial_k: int | None = None,
    *,
    ranking_source: str | None = None,
    data_source: str | None = None,
    split_source: str | None = None,
) -> dict:
    """Create an explicit *initialization* manifest, never an optimization result."""
    ranking = validate_ranking(ranking)
    features = ranking["변수"].tolist()
    if initial_k is not None:
        if isinstance(initial_k, bool) or not isinstance(initial_k, int):
            raise TypeError("initial_k는 정수 또는 None이어야 합니다.")
        if not 1 <= initial_k <= len(features):
            raise ValueError(f"initial_k는 1~{len(features)} 범위여야 합니다.")
    return {
        "format_version": 1,
        "status": "ranking_ready_annealing_not_run",
        "ranking_source": ranking_source,
        "data_source": data_source,
        "split_source": split_source,
        "n_features": len(features),
        "ranked_features": features,
        "initial_k": initial_k,
        "initial_features": features[:initial_k] if initial_k is not None else None,
        "remaining_features": features[initial_k:] if initial_k is not None else None,
        "ranking": ranking.to_dict(orient="records"),
        "notes": [
            "initial_k와 initial_features는 출발점이며 최적화 결과가 아닙니다.",
            "0 또는 음수 AP 감소량 변수도 후보에 남겨둡니다.",
            "순위 CSV만으로 학습 데이터, 정답, 분할, 학습된 MoE를 복원할 수 없습니다.",
            "이 명세는 초기 입력이며 annealing 탐색을 실행한 결과가 아닙니다.",
            "MoE의 rank 분할은 순위 산출에 사용했습니다. 별도의 독립 최종 검증으로 부르지 마세요.",
        ],
    }


def save_annealing_input(manifest: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
