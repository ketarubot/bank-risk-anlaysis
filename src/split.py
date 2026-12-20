"""시간 기준 분할. 같은 은행이 모든 분기에 나오므로 행 무작위 분할은 누수가 된다.

Train 2023Q1~2025Q2 (10분기), Valid 2025Q3~2025Q4 (2분기), Test 2026Q1~2026Q2 (2분기)
모델링·탐색 코드는 get_split("train"/"valid") 만 쓰고, Test 는 run_test.py 에서만 읽는다.
"""
import pandas as pd

SPLITS = {
    "train": ["2023Q1", "2023Q2", "2023Q3", "2023Q4", "2024Q1", "2024Q2", "2024Q3", "2024Q4", "2025Q1", "2025Q2"],
    "valid": ["2025Q3", "2025Q4"],
    "test": ["2026Q1", "2026Q2"],
}


def get_split(df: pd.DataFrame, name: str) -> pd.DataFrame:
    if name not in SPLITS:
        raise KeyError(name)
    return df[df["quarter"].isin(SPLITS[name])].copy()
