"""Test(2026Q1~Q2) 평가. 프로젝트에서 단 한 번만 실행한다.
Train 에서 학습한 최종 모델(표준화 + K-Means k=3)을 Test 행에 배정만 하고, 어떤 값도 다시 학습·조정하지 않는다.
결과는 results/test_result.json 에 남기며 이 파일이 있으면 다시 실행되지 않는다(--force 는 쓰지 않는다)."""
import datetime, hashlib, json, subprocess, sys
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import silhouette_score, davies_bouldin_score
from src.load import ROOT, RAW
from src.features import build_features, SHARE_COLS
from src.split import get_split
from src.final_model import fit_final, assign, CLUSTER_NAMES

LOCK = ROOT / "results" / "test_result.json"


def main():
    if LOCK.exists():
        sys.exit(f"{LOCK} 가 이미 있다. Test 는 한 번만 쓴다.")
    f = build_features()
    train, valid, test = get_split(f, "train"), get_split(f, "valid"), get_split(f, "test")
    tr, m, remap = fit_final(train)
    train = train.assign(cluster=assign(train, tr, m, remap))
    valid = valid.assign(cluster=assign(valid, tr, m, remap))
    test = test.assign(cluster=assign(test, tr, m, remap))
    Xv, Xt = tr.transform(valid), tr.transform(test)

    modal = train.groupby("bank")["cluster"].agg(lambda s: s.mode().iloc[0])
    res = {
        "run_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "test_files_sha256": {q: hashlib.sha256((RAW / f"{q}.csv").read_bytes()).hexdigest() for q in ("20260331", "20260630")},
        "n_rows": len(test), "n_banks": int(test.bank.nunique()),
        "valid_silhouette_std": round(float(silhouette_score(Xv, valid.cluster)), 4),
        "test_silhouette_std": round(float(silhouette_score(Xt, test.cluster)), 4),
        "valid_silhouette_raw": round(float(silhouette_score(valid[SHARE_COLS], valid.cluster)), 4),
        "test_silhouette_raw": round(float(silhouette_score(test[SHARE_COLS], test.cluster)), 4),
        "test_davies_bouldin_std": round(float(davies_bouldin_score(Xt, test.cluster)), 4),
        "test_same_as_train_modal": round(float((test.bank.map(modal) == test.cluster).mean()), 4),
        "valid_same_as_train_modal": round(float((valid.bank.map(modal) == valid.cluster).mean()), 4),
        "test_cluster_rows": {CLUSTER_NAMES[c]: int(n) for c, n in test.cluster.value_counts().sort_index().items()},
        "train_cluster_share": {CLUSTER_NAMES[c]: round(float(n), 3) for c, n in train.cluster.value_counts(normalize=True).sort_index().items()},
        "test_cluster_share": {CLUSTER_NAMES[c]: round(float(n), 3) for c, n in test.cluster.value_counts(normalize=True).sort_index().items()},
    }
    bank = test.groupby("bank")[["hhi", "overdue", "npl", "bis"]].median()
    res["test_spearman_hhi"] = {k: round(float(stats.spearmanr(bank.hhi, bank[k])[0]), 3) for k in ("overdue", "npl", "bis")}
    g = test.groupby("cluster")
    prof = pd.DataFrame({"name": [CLUSTER_NAMES[c] for c in sorted(test.cluster.unique())], "rows": g.size(), "banks": g.bank.nunique(),
                         **{c.replace("share_", "mean_"): g[c].mean() for c in SHARE_COLS},
                         "hhi_median": g.hhi.median(), "overdue_median": g.overdue.median(), "npl_median": g.npl.median(), "bis_median": g.bis.median()}).round(3)
    prof.to_csv(ROOT / "results" / "test_profile.csv", index_label="cluster", encoding="utf-8")
    test[["bank", "quarter", "cluster"]].assign(cluster_name=test.cluster.map(CLUSTER_NAMES)).to_csv(ROOT / "results" / "test_assignments.csv", index=False, encoding="utf-8")
    LOCK.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2)); print(prof.to_string())


if __name__ == "__main__":
    main()
