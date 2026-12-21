"""보고서 필수 그림 2개: 알고리즘·스케일링 순위 막대그래프, 군집 산점도(PCA 2차원).
Train/Valid 분기만 읽는다. PCA 도 Train 에서만 학습하고 Valid 는 변환만 한다."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from .load import ROOT
from .features import build_features
from .split import get_split
from .plotting import setup_font
from .final_model import fit_final, assign, CLUSTER_NAMES

OUT = ROOT / "results"
COLORS = {0: "#2f6f9f", 1: "#d98a2b", 2: "#5a9e6f"}


def bar_scoreboard():
    sb = pd.read_csv(OUT / "cluster_scoreboard.csv")
    top = sb.sort_values("valid_sil_raw", ascending=False).head(8)
    gmm = sb[sb.algo == "gmm"].sort_values("valid_sil_raw", ascending=False).head(1)
    d = pd.concat([top, gmm]).drop_duplicates(["scaling", "algo", "k"]).sort_values("valid_sil_raw")
    labels = [f"{r.scaling} + {r.algo} k={int(r.k)}" for r in d.itertuples()]
    cols = ["#b5b5b5" if r.algo == "gmm" else "#2f6f9f" for r in d.itertuples()]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.barh(labels, d.valid_sil_raw, color=cols)
    for i, v in enumerate(d.valid_sil_raw):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8)
    ax.set_xlabel("Valid 실루엣 (원비중 공간, 공통 기준)")
    ax.set_xlim(0, d.valid_sil_raw.max() * 1.15)
    ax.set_title("63개 설정 중 상위 8개와 GMM 최고 (회색)", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "scoreboard_bar.png"); plt.close(fig)


def scatter_pca():
    f = build_features()
    train, valid = get_split(f, "train"), get_split(f, "valid")
    tr, m, remap = fit_final(train)
    Xtr, Xva = tr.transform(train), tr.transform(valid)
    ctr, cva = assign(train, tr, m, remap), assign(valid, tr, m, remap)
    pca = PCA(2, random_state=42).fit(Xtr)
    Ptr, Pva = pca.transform(Xtr), pca.transform(Xva)
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    for c in (0, 1, 2):
        ax.scatter(*Ptr[ctr == c].T, s=10, alpha=.35, color=COLORS[c], label=f"{CLUSTER_NAMES[c]} Train")
        ax.scatter(*Pva[cva == c].T, s=26, facecolors="none", edgecolors=COLORS[c], linewidths=1.1, label=f"{CLUSTER_NAMES[c]} Valid")
    ev = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({ev[0]*100:.0f}%)"); ax.set_ylabel(f"PC2 ({ev[1]*100:.0f}%)")
    ax.set_title("군집 산점도: Train 점, Valid 빈 원", fontsize=10)
    ax.legend(fontsize=7, ncol=2, loc="best")
    fig.tight_layout(); fig.savefig(OUT / "cluster_scatter_pca.png"); plt.close(fig)
    pd.DataFrame({"pc": ["PC1", "PC2"], "explained_variance_ratio": ev.round(6)}).to_csv(OUT / "pca_explained_variance.csv", index=False, encoding="utf-8")


def main():
    setup_font(); OUT.mkdir(exist_ok=True)
    bar_scoreboard(); scatter_pca()


if __name__ == "__main__":
    main()
