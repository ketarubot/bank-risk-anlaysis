"""실험 9: 알고리즘 x 스케일링 x k 순위표 (군집판 scoreboard). Train/Valid 분기만 읽는다.
순위 기준: Valid 실루엣(공통 공간=원비중). 참고: 최소 군집 크기, 은행 80% 재표본 안정성(ARI)."""
import pandas as pd
from .load import ROOT
from .features import build_features
from .split import get_split
from .cluster import evaluate, KS, ALGOS
from .transforms import KINDS

OUT = ROOT / "results"


def main():
    OUT.mkdir(exist_ok=True)
    f = build_features()
    train, valid = get_split(f, "train"), get_split(f, "valid")
    rows = [evaluate(train, valid, kind, algo, k, stability_rounds=10)
            for kind in KINDS for algo in ALGOS for k in KS]
    df = pd.DataFrame(rows).sort_values("valid_sil_raw", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", df.index + 1)
    df.to_csv(OUT / "cluster_scoreboard.csv", index=False, encoding="utf-8")
    pd.set_option("display.width", 220)
    cols = ["rank", "scaling", "algo", "k", "valid_sil_raw", "valid_sil_own", "train_sil_raw", "min_cluster_train", "stability_ari"]
    print(df.round(3)[cols].head(15).to_string(index=False))
    print("\n알고리즘별 최고(Valid 공통공간 실루엣):")
    print(df.loc[df.groupby("algo")["valid_sil_raw"].idxmax()].round(3)[cols].to_string(index=False))
    print("\n최소 군집 20행 이상 조건:")
    ok = df[df.min_cluster_train >= 20]
    print(ok.groupby("algo")["valid_sil_raw"].max().round(3).to_dict())


if __name__ == "__main__":
    main()
