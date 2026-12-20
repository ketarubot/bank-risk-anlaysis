"""실험 8: 스케일링 전후 비교 (K-Means, k=2..8). Train/Valid 분기만 읽는다."""
import pandas as pd
from .load import ROOT
from .features import build_features
from .split import get_split
from .cluster import evaluate, KS
from .transforms import KINDS

OUT = ROOT / "results"


def main():
    OUT.mkdir(exist_ok=True)
    f = build_features()
    train, valid = get_split(f, "train"), get_split(f, "valid")
    rows = [evaluate(train, valid, kind, "kmeans", k) for kind in KINDS for k in KS]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "scaling_comparison.csv", index=False, encoding="utf-8")
    pd.set_option("display.width", 200)
    print(df.round(3)[["scaling", "k", "train_sil_own", "valid_sil_own", "train_sil_raw", "valid_sil_raw", "min_cluster_train"]].to_string(index=False))


if __name__ == "__main__":
    main()
