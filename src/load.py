"""원본 CSV 14개를 하나의 패널(저축은행 x 분기)로 합친다.

- 분기마다 컬럼명이 다르므로(4가지 형식) 이름의 핵심어로 표준 컬럼에 매핑한다.
- 모든 값은 문자열로 읽은 뒤 숫자로 변환하며, 변환 실패 값이 있으면 오류를 낸다.
- 이 모듈은 분할(Train/Valid/Test)을 하지 않는다. 분할은 src/split.py 에서 한다.
"""
from pathlib import Path
import re
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

# 표준 컬럼명 -> 원본 컬럼명에 들어 있어야 하는 핵심어(공백·괄호 안 단위 제거 후)
COLUMN_RULES = [
    ("bank", r"^저축은행명$"),
    ("region", r"^지역$"),
    ("assets", r"^총자산"),
    ("loan_corp", r"^기업대출"),
    ("loan_hh_secured", r"^가계담보대출"),
    ("loan_hh_credit", r"^가계신용대출"),
    ("loan_other", r"^기타대출"),
    ("net_income", r"^당기순이익"),
    ("bis", r"(BIS|자기자본비율)"),
    ("overdue", r"^연체율"),
    ("npl", r"^고정이하여신비율"),
    ("branches", r"^점포수"),
]
NUMERIC = ["assets", "loan_corp", "loan_hh_secured", "loan_hh_credit", "loan_other",
           "net_income", "bis", "overdue", "npl", "branches"]
LOAN_COLS = ["loan_corp", "loan_hh_secured", "loan_hh_credit", "loan_other"]


def _clean(name: str) -> str:
    """공백을 없애고 '(억원)' 같은 단위 꼬리를 떼어 비교하기 쉽게 만든다."""
    return re.sub(r"\(.*?\)", "", name.replace(" ", "")) if not name.startswith("자기자본비율") else name.replace(" ", "")


def _map_columns(columns):
    mapping = {}
    for col in columns:
        c = _clean(col)
        hits = [std for std, pat in COLUMN_RULES if re.search(pat, c)]
        if len(hits) != 1:
            raise ValueError(f"컬럼 '{col}' 을 표준 컬럼 하나로 매핑하지 못했다: {hits}")
        mapping[col] = hits[0]
    if len(set(mapping.values())) != len(mapping):
        raise ValueError(f"표준 컬럼이 겹친다: {mapping}")
    return mapping


def quarter_label(as_of: str) -> str:
    y, m = int(as_of[:4]), int(as_of[4:6])
    return f"{y}Q{(m - 1) // 3 + 1}"


def load_one(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, encoding="cp949", dtype=str)
    df = raw.rename(columns=_map_columns(raw.columns))
    for col in NUMERIC:
        if col not in df.columns:
            df[col] = float("nan")          # 점포수는 2025Q3 이전 파일에 없다
            continue
        s = df[col].str.replace(",", "", regex=False).str.strip()
        num = pd.to_numeric(s, errors="coerce")
        bad = df.loc[num.isna() & df[col].notna(), col]
        if len(bad):
            raise ValueError(f"{path.name} {col}: 숫자로 바꿀 수 없는 값 {bad.tolist()[:5]}")
        df[col] = num
    df["bank"] = df["bank"].str.strip()
    df["region"] = df["region"].str.strip()
    as_of = path.stem
    df.insert(0, "as_of", pd.to_datetime(as_of, format="%Y%m%d"))
    df.insert(1, "quarter", quarter_label(as_of))
    return df[["as_of", "quarter", "bank", "region"] + NUMERIC]


def load_panel() -> pd.DataFrame:
    files = sorted(RAW.glob("2*.csv"))
    if not files:
        raise FileNotFoundError(f"{RAW} 에 CSV가 없다")
    panel = pd.concat([load_one(f) for f in files], ignore_index=True)
    return panel.sort_values(["as_of", "bank"]).reset_index(drop=True)


def build_bank_id_map(panel: pd.DataFrame) -> pd.DataFrame:
    """원본은 모든 분기에서 현재 상호명을 쓴다. 이름이 바뀐 은행은 이름만으로는 알 수 없으므로
    분기 수와 지역 변경 여부를 같이 기록해 식별자 정합성을 점검한다."""
    g = panel.groupby("bank")
    out = pd.DataFrame({
        "n_quarters": g["as_of"].nunique(),
        "first_quarter": g["quarter"].first(),
        "last_quarter": g["quarter"].last(),
        "n_regions": g["region"].nunique(),
        # 2024Q2 파일은 36개 은행의 지역 값이 다른 분기와 어긋난다(원천 오류로 판단).
        # 분기별 지역을 쓰지 않고 가장 자주 나온 값을 은행의 지역으로 쓴다.
        "region_mode": g["region"].agg(lambda s: s.mode().iloc[0]),
        "n_quarters_region_differs": g["region"].agg(lambda s: int((s != s.mode().iloc[0]).sum())),
    }).reset_index()
    out.insert(0, "bank_id", [f"B{i:02d}" for i in range(1, len(out) + 1)])
    return out


if __name__ == "__main__":
    PROCESSED.mkdir(parents=True, exist_ok=True)
    p = load_panel()
    p.to_csv(PROCESSED / "panel.csv", index=False, encoding="utf-8")
    m = build_bank_id_map(p)
    m.to_csv(PROCESSED / "bank_id_map.csv", index=False, encoding="utf-8")
    print(p.shape, p["quarter"].nunique(), "분기", p["bank"].nunique(), "은행")
    bad = p.merge(m[["bank", "region_mode"]], on="bank")
    bad = bad[bad.region != bad.region_mode]
    print("지역 값이 최빈값과 다른 행:", len(bad), bad.groupby("quarter").size().to_dict())
