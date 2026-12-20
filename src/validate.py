"""패널 데이터 검증. 결과를 results/data_validation.csv 와 .md 로 남긴다.

원본에는 '전체 대출' 열이 없다. 따라서 네 대출 항목의 합이 전체 대출과 같은지는 검증할 수 없고,
합이 총자산보다 작고(비율 < 1) 0보다 큰지만 점검한다.
"""
import glob
import pandas as pd
from .load import ROOT, load_panel, LOAN_COLS

OUT = ROOT / "results"


def main():
    OUT.mkdir(exist_ok=True)
    p = load_panel()
    p["loan_total"] = p[LOAN_COLS].sum(axis=1)
    p["loan_to_assets"] = p["loan_total"] / p["assets"]
    checks = []

    def add(name, value, note=""):
        checks.append({"check": name, "value": value, "note": note})

    # 1. 크기·균형
    add("행 수", len(p), "79개 은행 x 14개 분기 = 1106 이어야 함")
    add("분기 수", p["quarter"].nunique())
    add("은행 수", p["bank"].nunique())
    add("분기별 은행 수(최소~최대)", f"{p.groupby('quarter').size().min()}~{p.groupby('quarter').size().max()}")
    add("(은행, 분기) 중복 행", int(p.duplicated(["bank", "quarter"]).sum()))
    # 2. 원본 헤더 형식
    heads = {tuple(pd.read_csv(f, encoding="cp949", nrows=0).columns) for f in glob.glob(str(ROOT / "data/raw/2*.csv"))}
    add("원본 컬럼명 형식 수", len(heads), "분기마다 이름이 달라 src/load.py 에서 표준 컬럼으로 매핑")
    # 3. 결측·부호
    core = ["assets"] + LOAN_COLS + ["net_income", "bis", "overdue", "npl"]
    add("핵심 열 결측 수", int(p[core].isna().sum().sum()))
    add("점포수 결측 행(2025Q2 이전 파일에 열 없음)", int(p["branches"].isna().sum()))
    add("음수 대출 잔액 행", int((p[LOAN_COLS] < 0).any(axis=1).sum()))
    add("총자산 <= 0 행", int((p["assets"] <= 0).sum()))
    zero = p[p["loan_total"] == 0]
    add("대출 합계 = 0 행", len(zero), f"은행: {zero.groupby('bank').size().to_dict()} -> 비중 정의 불가, 분석에서 제외")
    small = p.groupby("bank")["loan_total"].median().nsmallest(3)
    add("대출 합계 중앙값 하위 3개 은행(억원)", "; ".join(f"{b} {v:.0f}" for b, v in small.items()),
        "억원 정수 반올림 때문에 소규모 은행은 비중이 거칠다. 대아는 포함하되 보고서에 한계로 적는다")
    # 4. 대출 합계 vs 총자산
    r = p["loan_to_assets"]
    add("대출합계/총자산 최소", round(float(r.min()), 3))
    add("대출합계/총자산 중앙값", round(float(r.median()), 3))
    add("대출합계/총자산 최대", round(float(r.max()), 3))
    add("대출합계/총자산 >= 1 행", int((r >= 1).sum()), "1 이상이면 정의 문제를 의심")
    # 5. 비율 범위
    for c in ["bis", "overdue", "npl"]:
        add(f"{c} 범위", f"{p[c].min()}~{p[c].max()}", "퍼센트 단위로 보임")
    add("연체율 < 0 또는 > 100 행", int(((p.overdue < 0) | (p.overdue > 100)).sum()))
    # 6. 0 잔액
    for c in LOAN_COLS:
        add(f"{c} = 0 인 행", int((p[c] == 0).sum()), "비중 0 -> CLR 에는 pseudocount 필요")
    # 7. 지역
    mode = p.groupby("bank")["region"].agg(lambda s: s.mode().iloc[0])
    bad = p[p["region"] != p["bank"].map(mode)]
    add("지역 값이 은행 최빈값과 다른 행", len(bad), f"분기: {bad.groupby('quarter').size().to_dict()} -> 원천 오류로 보고 지역은 최빈값 사용")
    # 8. 분기 간 급변 (비중 변화)
    sh = p[LOAN_COLS].div(p["loan_total"], axis=0)
    sh.columns = [c.replace("loan_", "share_") for c in LOAN_COLS]
    p2 = pd.concat([p[["bank", "quarter"]], sh], axis=1).sort_values(["bank", "quarter"])
    jump = p2.groupby("bank")[list(sh.columns)].diff().abs().max(axis=1)
    add("분기 간 비중 변화 0.30 이상인 (은행,분기) 수", int((jump >= 0.30).sum()), "정의 변경·합병·실제 변동 여부는 별도 확인 필요")
    top = p2.assign(jump=jump).nlargest(8, "jump")[["bank", "quarter", "jump"]]
    add("비중 변화 상위 8개", "; ".join(f"{b} {q} {j:.2f}" for b, q, j in top.itertuples(index=False)))

    res = pd.DataFrame(checks)
    res.to_csv(OUT / "data_validation.csv", index=False, encoding="utf-8")
    lines = ["# 데이터 검증 결과", "", "| 점검 | 값 | 비고 |", "| --- | --- | --- |"]
    lines += [f"| {c.check} | {c.value} | {c.note} |" for c in res.itertuples()]
    (OUT / "data_validation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
