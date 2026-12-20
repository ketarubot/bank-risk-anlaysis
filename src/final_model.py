"""최종 모델: 표준화 + K-Means, k=3 (사용자가 선택). Train 에서만 학습하고 Valid 는 배정만 한다.
군집 번호는 기업대출 비중 평균이 큰 순서로 0,1,2 로 다시 붙인다(재현 가능한 번호).
군집 이름은 프로필을 본 뒤 붙였다(CLUSTER_NAMES)."""
import numpy as np
import pandas as pd
from .load import ROOT
from .features import build_features, SHARE_COLS
from .split import get_split
from .transforms import Transformer
from .cluster import Model

OUT = ROOT / "results"
KIND, ALGO, K = "std", "kmeans", 3
# 프로필(results/final_profile.csv)을 본 뒤 붙인 이름: 0=기업 비중 최대, 1=가계신용 비중 36%, 2=가계담보 비중 40%
CLUSTER_NAMES = {0: "기업대출 중심형", 1: "가계신용 병행형", 2: "가계담보 병행형"}


def fit_final(train: pd.DataFrame):
    tr = Transformer(KIND).fit(train)
    m = Model(ALGO, K).fit(tr.transform(train))
    raw_labels = m.labels_
    order = (train.assign(c=raw_labels).groupby("c")["share_corp"].mean().sort_values(ascending=False).index.tolist())
    remap = {old: new for new, old in enumerate(order)}
    return tr, m, remap


def assign(df, tr, m, remap):
    return np.array([remap[c] for c in m.predict(tr.transform(df))])


def main():
    OUT.mkdir(exist_ok=True)
    f = build_features()
    train, valid = get_split(f, "train"), get_split(f, "valid")
    tr, m, remap = fit_final(train)
    train = train.assign(cluster=assign(train, tr, m, remap), split="train")
    valid = valid.assign(cluster=assign(valid, tr, m, remap), split="valid")
    dev = pd.concat([train, valid], ignore_index=True)
    dev["cluster_name"] = dev["cluster"].map(CLUSTER_NAMES)
    dev[["bank", "quarter", "split", "cluster", "cluster_name"]].to_csv(OUT / "final_assignments.csv", index=False, encoding="utf-8")

    def prof(d):
        g = d.groupby("cluster")
        out = pd.DataFrame({
            "name": [CLUSTER_NAMES[c] for c in sorted(d.cluster.unique())],
            "rows": g.size(), "banks": g["bank"].nunique(),
            **{c.replace("share_", "mean_"): g[c].mean() for c in SHARE_COLS},
            "hhi_median": g["hhi"].median(), "hhi_q1": g["hhi"].quantile(.25), "hhi_q3": g["hhi"].quantile(.75),
            "assets_median": g["assets"].median(),
            **{f"{c}_{s}": getattr(g[c], s)() if s == "median" else g[c].quantile(.25 if s == "q1" else .75)
               for c in ("overdue", "npl", "bis") for s in ("q1", "median", "q3")},
        })
        return out.round(3)
    p_tr, p_va = prof(train), prof(valid)
    p_tr.insert(0, "split", "train"); p_va.insert(0, "split", "valid")
    pd.concat([p_tr, p_va]).to_csv(OUT / "final_profile.csv", index_label="cluster", encoding="utf-8")

    # 시간 안정성: Valid 행이 그 은행의 Train 최빈 군집과 같은 군집으로 배정된 비율
    modal = train.groupby("bank")["cluster"].agg(lambda s: s.mode().iloc[0])
    same = (valid["bank"].map(modal) == valid["cluster"]).mean()
    sw = (train.groupby("bank")["cluster"].nunique() > 1).sum()
    pd.DataFrame([{"valid_same_as_train_modal": round(same, 3), "banks_switching_in_train": int(sw), "n_banks": train.bank.nunique()}]
                 ).to_csv(OUT / "final_time_stability.csv", index=False, encoding="utf-8")
    pd.set_option("display.width", 250)
    print(pd.concat([p_tr, p_va]).T.to_string())
    print("Valid 행이 Train 최빈 군집과 같은 비율:", round(same, 3), "| Train 중 군집이 바뀐 은행:", sw, "/", train.bank.nunique())


if __name__ == "__main__":
    main()
