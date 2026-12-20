"""탐색 그래프 2개. Train+Valid 분기만 사용한다(Test 는 보지 않는다)."""
import matplotlib.pyplot as plt
from .load import ROOT
from .features import build_features, SHARE_COLS, SHARE_NAMES
from .split import get_split, SPLITS
from .plotting import setup_font

OUT = ROOT / "results"


def main():
    setup_font(); OUT.mkdir(exist_ok=True)
    f = build_features()
    dev = f[f["quarter"].isin(SPLITS["train"] + SPLITS["valid"])]

    # 그래프 1: 마지막 Valid 분기(2025Q4) 은행별 대출 구성
    last = dev[dev["quarter"] == "2025Q4"].sort_values(["share_corp", "share_hh_credit"], ascending=False)
    fig, ax = plt.subplots(figsize=(11, 4.2))
    bottom = None
    colors = ["#3b6ea8", "#e0a030", "#c8553d", "#8f8f8f"]
    import numpy as np
    bottom = np.zeros(len(last))
    for col, c in zip(SHARE_COLS, colors):
        ax.bar(range(len(last)), last[col], bottom=bottom, label=SHARE_NAMES[col], color=c, width=0.9)
        bottom += last[col].values
    ax.set_xticks(range(len(last))); ax.set_xticklabels(last["bank"], rotation=90, fontsize=6)
    ax.set_ylabel("대출 비중"); ax.set_title("은행별 대출 구성 (2025Q4)")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.32), frameon=False)
    fig.savefig(OUT / "eda_composition_2025Q4.png"); plt.close(fig)

    # 그래프 2: 분기별 HHI 분포
    qs = SPLITS["train"] + SPLITS["valid"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.boxplot([dev.loc[dev["quarter"] == q, "hhi"] for q in qs], tick_labels=qs, showfliers=True)
    ax.axhline(0.25, color="gray", ls=":", lw=1)
    ax.set_ylabel("HHI (0.25~1)"); ax.set_title("분기별 대출 유형 HHI 분포")
    plt.setp(ax.get_xticklabels(), rotation=45, fontsize=8)
    fig.savefig(OUT / "eda_hhi_by_quarter.png"); plt.close(fig)

    # 그래프에 쓸 요약 숫자
    s = dev.groupby("quarter")["hhi"].agg(["median", "min", "max"]).round(3)
    s["n"] = dev.groupby("quarter").size()
    s.to_csv(OUT / "eda_hhi_summary.csv", encoding="utf-8")
    top = last.assign(max_share=last[SHARE_COLS].max(axis=1))
    print(s.to_string()); print("2025Q4 최대비중 중앙값:", round(top["max_share"].median(), 3))


if __name__ == "__main__":
    main()
