"""실험 10: k 선택 그래프와 random_state 안정성 (K-Means, raw/std). Train/Valid 분기만 읽는다.

그래프 1 (results/k_selection.png): k 별 실루엣(Train/Valid, 공통 공간), 엘보(관성), 최소 군집 크기, 재표본 안정성
표     (results/seed_stability.csv): 전체 Train 에서 random_state 10개로 학습한 라벨끼리의 평균 ARI
"""
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from .load import ROOT
from .features import build_features
from .split import get_split
from .cluster import KS
from .transforms import Transformer
from .plotting import setup_font

OUT = ROOT / "results"


def main():
    setup_font(); OUT.mkdir(exist_ok=True)
    f = build_features()
    train = get_split(f, "train")
    sb = pd.read_csv(OUT / "cluster_scoreboard.csv")
    sb = sb[sb.algo == "kmeans"]

    # random_state 안정성: 같은 Train 에 시드 10개로 K-Means (n_init=1 로 시드 영향을 드러냄)
    rows = []
    for kind in ("raw", "std"):
        X = Transformer(kind).fit_transform(train)
        for k in KS:
            labs = [KMeans(k, n_init=1, random_state=s).fit_predict(X) for s in range(10)]
            aris = [adjusted_rand_score(a, b) for a, b in itertools.combinations(labs, 2)]
            inert = KMeans(k, n_init=20, random_state=42).fit(X).inertia_
            rows.append({"scaling": kind, "k": k, "seed_ari_mean": np.mean(aris), "seed_ari_min": np.min(aris), "inertia": inert})
    st = pd.DataFrame(rows)
    st.round(6).to_csv(OUT / "seed_stability.csv", index=False, encoding="utf-8")  # 부동소수점 끝자리 차이로 재현 비교가 깨지지 않게 반올림

    fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
    for kind, c in (("raw", "#3b6ea8"), ("std", "#c8553d")):
        s = sb[sb.scaling == kind].sort_values("k")
        ax[0].plot(s.k, s.train_sil_raw, "o-", color=c, label=f"{kind} Train")
        ax[0].plot(s.k, s.valid_sil_raw, "s--", color=c, label=f"{kind} Valid")
        e = st[st.scaling == kind]
        ax[1].plot(e.k, e.inertia / e.inertia.iloc[0], "o-", color=c, label=kind)
        ax[2].plot(s.k, s.stability_ari, "o-", color=c, label=f"{kind} 80% 재표본")
        ax[2].plot(st[st.scaling == kind].k, st[st.scaling == kind].seed_ari_mean, "s--", color=c, label=f"{kind} 시드")
        ax[3].plot(s.k, s.min_cluster_train, "o-", color=c, label=kind)
    ax[0].set_title("실루엣(원비중 공간)"); ax[1].set_title("엘보(관성, k=2 대비)"); ax[2].set_title("안정성(ARI)"); ax[3].set_title("최소 군집 크기(Train 행)")
    ax[3].set_yscale("log")
    for a in ax:
        a.set_xlabel("k"); a.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "k_selection.png"); plt.close(fig)

    pd.set_option("display.width", 200)
    print(st.round(3).to_string(index=False))
    t = sb.groupby("scaling").apply(lambda d: d.loc[d.train_sil_raw.idxmax(), ["k", "train_sil_raw"]]).round(3)
    print("\nTrain 실루엣(공통공간) 최고 k:\n", t)


if __name__ == "__main__":
    main()
