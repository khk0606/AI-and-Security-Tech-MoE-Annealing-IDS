"""Show or reproduce the source-only MoE ranking from the NF-UNSW v3 experiment."""

import argparse

from pathlib import Path

from moe_pipeline.ranking_io import load_feature_ranking

RESULT = Path(__file__).resolve().parent / "results/v3"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top", type=int, default=20, help="Number of ranked features to display")
    parser.add_argument("--refit", type=Path, metavar="SOURCE_ZIP", help="Recompute from NF-UNSW v3")
    args = parser.parse_args()
    if args.top < 1:
        parser.error("--top must be positive")

    path = RESULT / "moe_ranking.csv"
    if args.refit:
        from run_moe_top20_reduction import load_source, rank_source_features
        data, config = load_source(argparse.Namespace(source=args.refit, version="v3", fold=3))
        ranking = rank_source_features(data, config)
        path = Path("runs/moe_ranking_refit.csv")
        path.parent.mkdir(exist_ok=True)
        ranking.to_csv(path, index=False)
    else:
        ranking = load_feature_ranking(path)
    display = ranking.rename(columns={
        "순위": "Rank", "변수": "Feature", "전문가 그룹": "Experts", "AP 감소량": "AP drop",
    })
    print(display.head(args.top).to_string(index=False))
    print(f"\nCSV: {path}")


if __name__ == "__main__":
    main()
