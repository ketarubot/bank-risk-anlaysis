"""위험 특성 탐색 분석 (미래 부실 예측이 아니다). Train+Valid 분기만 읽는다.

1. 군집별 연체율·고정이하여신비율·BIS 분포: 은행 단위(은행의 Train 최빈 군집)로 Kruskal-Wallis
2. HHI 와 건전성 지표의 Spearman 상관: 은행별 평균(n=78) + 분기별(12개) 값, 은행 단위 부트스트랩 신뢰구간
3. 이상치 후보: LOF(novelty) 로 Train 행 기준 두드러진 은행·분기. 후보일 뿐 위험 기관이 아니다.
상관은 인과가 아니며 행을 독립 표본으로 보지 않는다(같은 은행이 분기마다 반복).
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.neighbors import LocalOutlierFactor
from .load import ROOT
from .features import build_features
from .split import get_split
from .transforms import Transformer
from .final_model import fit_final, assign, CLUSTER_NAMES

OUT = ROOT / "results"
METRICS = ["overdue", "npl", "bis"]


def main():
    f = build_features()
    train, valid = get_split(f, "train"), get_split(f, "valid")
    tr, m, remap = fit_final(train)
    train = train.assign(cluster=assign(train, tr, m, remap))
    valid = valid.assign(cluster=assign(valid, tr, m, remap))
    dev = pd.concat([train, valid], ignore_index=True)

    # 1. 은행 단위 군집 비교 (은행의 Train 최빈 군집, 지표는 Train+Valid 은행별 중앙값)
    modal = train.groupby("bank")["cluster"].agg(lambda s: s.mode().iloc[0]).rename("modal_cluster")
    bank = dev.groupby("bank")[METRICS + ["hhi", "assets"]].median().join(modal)
    rows = []
    for met in METRICS:
        groups = [bank.loc[bank.modal_cluster == c, met].to_numpy() for c in sorted(bank.modal_cluster.unique())]
        h, p = stats.kruskal(*groups)
        n = len(bank)
        eps2 = (h - len(groups) + 1) / (n - len(groups))        # epsilon-squared 효과크기
        row = {"metric": met, "kruskal_H": h, "p_value": p, "epsilon_sq": eps2}
        for c, g in zip(sorted(bank.modal_cluster.unique()), groups):
            row[f"n_banks_c{c}"] = len(g)
            row[f"median_c{c}"] = float(np.median(g))
        rows.append(row)
    pd.DataFrame(rows).round(4).to_csv(OUT / "risk_cluster_tests.csv", index=False, encoding="utf-8")

    # 2. HHI 상관
    rng = np.random.default_rng(7)
    banks = bank.index.to_numpy()
    out = []
    for met in METRICS:
        rho, p = stats.spearmanr(bank["hhi"], bank[met])
        boots = []
        for _ in range(2000):
            pick = rng.choice(banks, size=len(banks), replace=True)
            b = bank.loc[pick]
            boots.append(stats.spearmanr(b["hhi"], b[met])[0])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        # 규모(log 총자산)를 통제한 편상관: 두 변수를 log 총자산에 순위회귀한 잔차의 상관
        rk = bank[["hhi", met, "assets"]].rank()
        res = {v: rk[v] - np.polyval(np.polyfit(rk["assets"], rk[v], 1), rk["assets"]) for v in ("hhi", met)}
        partial = stats.pearsonr(res["hhi"], res[met])[0]
        qs = [stats.spearmanr(g["hhi"], g[met])[0] for _, g in dev.groupby("quarter")]
        out.append({"metric": met, "n_banks": len(bank), "spearman_bank_mean": rho, "p_value": p, "ci_low": lo, "ci_high": hi,
                    "partial_spearman_control_size": partial, "quarterly_rho_median": np.median(qs),
                    "quarterly_rho_min": np.min(qs), "quarterly_rho_max": np.max(qs)})
    pd.DataFrame(out).round(4).to_csv(OUT / "risk_hhi_correlation.csv", index=False, encoding="utf-8")

    # 3. 이상치 후보 (LOF)
    X = tr.transform(train)
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(X)
    allx = tr.transform(dev)
    dev["lof_score"] = -lof.score_samples(allx)           # 클수록 동종 대비 두드러짐
    dev["cluster_name"] = dev["cluster"].map(CLUSTER_NAMES)
    cand = dev.sort_values("lof_score", ascending=False).head(15)[
        ["bank", "quarter", "cluster_name", "lof_score", "hhi", "assets", "overdue", "npl", "bis"]].round(3)
    cand.to_csv(OUT / "outlier_candidates.csv", index=False, encoding="utf-8")
    freq = dev.assign(top=dev.lof_score >= dev.lof_score.quantile(0.98)).groupby("bank")["top"].sum().sort_values(ascending=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False)); print()
    print(pd.DataFrame(out).round(3).to_string(index=False)); print()
    print(cand.head(10).to_string(index=False)); print("상위 2% LOF 분기 수가 많은 은행:", freq[freq > 0].head(6).to_dict())


if __name__ == "__main__":
    main()
