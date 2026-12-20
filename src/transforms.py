"""군집 입력 변환 3종. 기준값(평균·표준편차)은 fit() 에 준 Train 에서만 구한다.

- raw    : 대출 비중 4개를 그대로 사용
- std    : 비중 4개를 StandardScaler 로 표준화 (Train 평균·표준편차)
- clr    : 금액에 PSEUDO(억원)를 더한 뒤 비중을 만들고 centered log-ratio 변환 후 표준화(Train 기준)
           억원 단위 정수로 반올림된 자료라 0 은 0.5억 미만을 뜻하므로 PSEUDO=0.5 로 고정한다
           (데이터에서 구한 값이 아니라 반올림 단위에서 온 상수라 누수 없음).
"""
import numpy as np
import pandas as pd
from .load import LOAN_COLS
from .features import SHARE_COLS

PSEUDO = 0.5
KINDS = ("raw", "std", "clr")


def _clr(df: pd.DataFrame) -> np.ndarray:
    x = df[LOAN_COLS].to_numpy(float) + PSEUDO
    s = x / x.sum(axis=1, keepdims=True)
    lg = np.log(s)
    return lg - lg.mean(axis=1, keepdims=True)


class Transformer:
    def __init__(self, kind: str):
        if kind not in KINDS:
            raise ValueError(kind)
        self.kind = kind

    def _base(self, df):
        return _clr(df) if self.kind == "clr" else df[SHARE_COLS].to_numpy(float)

    def fit(self, train: pd.DataFrame):
        x = self._base(train)
        self.mean_ = x.mean(axis=0)
        self.std_ = x.std(axis=0, ddof=0)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        x = self._base(df)
        if self.kind == "raw":
            return x
        return (x - self.mean_) / self.std_

    def fit_transform(self, train):
        return self.fit(train).transform(train)
