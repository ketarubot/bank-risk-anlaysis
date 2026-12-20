"""누수 점검: Valid/Test 값을 바꿔도 Train 에서 학습한 기준값은 변하지 않아야 한다.
실행: .venv/bin/python tests/test_no_leakage.py"""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.features import build_features
from src.split import get_split, SPLITS
from src.transforms import Transformer, KINDS

f = build_features()
train = get_split(f, "train")
later = f[~f["quarter"].isin(SPLITS["train"])]

# 1. 분할 겹침 없음
qs = [set(SPLITS[k]) for k in ("train", "valid", "test")]
assert not (qs[0] & qs[1] or qs[0] & qs[2] or qs[1] & qs[2]), "분기가 겹친다"
assert max(SPLITS["train"]) < min(SPLITS["valid"]) < min(SPLITS["test"]), "시간 순서 위반"

for kind in KINDS:
    a = Transformer(kind).fit(train)
    # 2. Train 이후 분기 값을 완전히 바꿔도(여기서는 조작) fit 결과는 Train 만의 함수다
    f2 = f.copy()
    m = f2["quarter"].isin(later["quarter"].unique())
    f2.loc[m, "loan_corp"] = f2.loc[m, "loan_corp"] * 7 + 1000
    f2.loc[m, "share_corp"] = 0.99
    b = Transformer(kind).fit(get_split(f2, "train"))
    if kind != "raw":
        assert np.allclose(a.mean_, b.mean_) and np.allclose(a.std_, b.std_), f"{kind}: Train 밖 데이터가 기준값에 영향"
        # 3. 기준값은 전체 데이터 기준값과 달라야 한다(전체로 fit 하면 누수)
        allfit = Transformer(kind).fit(f)
        assert not np.allclose(a.mean_, allfit.mean_), f"{kind}: Train 평균이 전체 평균과 같다(분할이 안 먹힘)"
        # 4. Train 변환 결과는 평균 0, 표준편차 1
        z = a.transform(train)
        assert np.allclose(z.mean(axis=0), 0, atol=1e-9) and np.allclose(z.std(axis=0), 1, atol=1e-9)
    # 5. Valid 변환은 학습된 기준값만 쓴다(Valid 한 행만 넣어도 같은 결과)
    v = get_split(f, "valid")
    assert np.allclose(a.transform(v)[:1], a.transform(v.iloc[:1])), f"{kind}: transform 이 배치에 의존"
print("누수 점검 통과:", ", ".join(KINDS))
