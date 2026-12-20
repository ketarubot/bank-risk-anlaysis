"""대출 비중과 HHI 계산.

비중 = 각 대출 유형 / (기업 + 가계담보 + 가계신용 + 기타). 원본에 전체 대출 열이 없으므로
분모는 네 항목의 합이다. 합이 0 인 은행(대원)은 비중을 정의할 수 없어 제외한다.
HHI = 네 비중의 제곱합 (0.25 ~ 1).
"""
import pandas as pd
from .load import PROCESSED, LOAN_COLS, load_panel, build_bank_id_map

SHARE_COLS = ["share_corp", "share_hh_secured", "share_hh_credit", "share_other"]
SHARE_NAMES = {"share_corp": "기업대출", "share_hh_secured": "가계담보대출",
               "share_hh_credit": "가계신용대출", "share_other": "기타대출"}


def build_features() -> pd.DataFrame:
    p = load_panel()
    region = build_bank_id_map(p).set_index("bank")["region_mode"]
    p["region"] = p["bank"].map(region)                      # 2024Q2 지역 오류 보정(최빈값)
    p["loan_total"] = p[LOAN_COLS].sum(axis=1)
    p = p[p["loan_total"] > 0].copy()                        # 대원 제외
    for src, dst in zip(LOAN_COLS, SHARE_COLS):
        p[dst] = p[src] / p["loan_total"]
    p["hhi"] = (p[SHARE_COLS] ** 2).sum(axis=1)
    p["loan_to_assets"] = p["loan_total"] / p["assets"]
    return p.reset_index(drop=True)


if __name__ == "__main__":
    f = build_features()
    f.to_csv(PROCESSED / "features.csv", index=False, encoding="utf-8")
    print(f.shape, f["bank"].nunique(), "은행")
