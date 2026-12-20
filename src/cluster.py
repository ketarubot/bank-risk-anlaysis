"""군집 모델 학습·배정·평가. 모든 모델은 Train 행으로만 학습하고 Valid(나중에 Test)는 배정만 한다.

- kmeans : KMeans(n_init=20)
- ward   : AgglomerativeClustering(ward). predict 가 없으므로 Train 군집 중심에 가장 가까운 군집으로 배정
- gmm    : GaussianMixture(full, n_init=5, reg_covar=1e-4)

실루엣은 변환 공간마다 값이 달라 서로 비교할 수 없다. 그래서 두 가지를 같이 기록한다.
  *_own : 그 모델이 군집을 만든 변환 공간(raw/std/clr)에서 계산
  *_raw : 모든 설정을 같은 공간(대출 비중 4개, 원비중)으로 되돌려 계산 -> 설정 간 비교용
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score
from .features import SHARE_COLS
from .transforms import Transformer

ALGOS = ("kmeans", "ward", "gmm")
KS = tuple(range(2, 9))
SEED = 42


class Model:
    def __init__(self, algo, k, seed=SEED):
        self.algo, self.k, self.seed = algo, k, seed

    def fit(self, X):
        if self.algo == "kmeans":
            self.m_ = KMeans(self.k, n_init=20, random_state=self.seed).fit(X)
            self.labels_ = self.m_.labels_
        elif self.algo == "ward":
            self.labels_ = AgglomerativeClustering(self.k, linkage="ward").fit_predict(X)
            self.centers_ = np.vstack([X[self.labels_ == c].mean(axis=0) for c in range(self.k)])
        elif self.algo == "gmm":
            self.m_ = GaussianMixture(self.k, covariance_type="full", n_init=5,
                                      reg_covar=1e-4, random_state=self.seed).fit(X)
            self.labels_ = self.m_.predict(X)
        else:
            raise ValueError(self.algo)
        return self

    def predict(self, X):
        if self.algo == "ward":
            d = ((X[:, None, :] - self.centers_[None]) ** 2).sum(axis=2)
            return d.argmin(axis=1)
        return self.m_.predict(X)


def _sil(X, y):
    if len(set(y)) < 2 or len(set(y)) >= len(y):
        return np.nan
    return float(silhouette_score(X, y))


def _db(X, y):
    return float(davies_bouldin_score(X, y)) if len(set(y)) >= 2 else np.nan


def evaluate(train: pd.DataFrame, valid: pd.DataFrame, kind: str, algo: str, k: int,
             stability_rounds: int = 0) -> dict:
    tr = Transformer(kind).fit(train)
    Xt, Xv = tr.transform(train), tr.transform(valid)
    Rt, Rv = train[SHARE_COLS].to_numpy(float), valid[SHARE_COLS].to_numpy(float)
    m = Model(algo, k).fit(Xt)
    yt, yv = m.labels_, m.predict(Xv)
    row = {
        "scaling": kind, "algo": algo, "k": k,
        "train_sil_own": _sil(Xt, yt), "valid_sil_own": _sil(Xv, yv),
        "train_sil_raw": _sil(Rt, yt), "valid_sil_raw": _sil(Rv, yv),
        "train_db_own": _db(Xt, yt), "valid_db_own": _db(Xv, yv),
        "min_cluster_train": int(np.bincount(yt, minlength=k).min()),
        "n_valid_clusters": int(len(set(yv))),
    }
    if stability_rounds:
        row["stability_ari"] = stability(train, kind, algo, k, stability_rounds, yt)
    return row


def stability(train, kind, algo, k, rounds, y_full):
    """은행의 80% 를 무작위로 뽑아 다시 학습(다른 random_state)한 뒤 전체 Train 에 배정하고,
    전체 Train 으로 학습한 라벨과의 ARI 평균을 구한다. 같은 은행의 모든 분기는 함께 뽑는다."""
    banks = train["bank"].unique()
    scores = []
    for r in range(rounds):
        rng = np.random.default_rng(1000 + r)
        pick = rng.choice(banks, size=int(round(0.8 * len(banks))), replace=False)
        sub = train[train["bank"].isin(pick)]
        tr = Transformer(kind).fit(sub)
        m = Model(algo, k, seed=SEED + r + 1).fit(tr.transform(sub))
        scores.append(adjusted_rand_score(y_full, m.predict(tr.transform(train))))
    return float(np.mean(scores))
