"""V2 검증:
 1) 최종 모델의 실루엣을 numpy 로 직접 구현해 sklearn 값과 비교
 2) 저장소를 임시 폴더에 복사해 run_all.py 를 처음부터 다시 돌려 results/*.csv 가 커밋된 것과 바이트 단위로 같은지 확인(재현성)
 3) Test 분기 원본(2026Q1, 2026Q2 CSV)을 지운 복사본에서 run_all.py 를 돌려도 개발 결과가 그대로인지 확인(Test 비의존)
 4) 누수 점검 테스트 실행, 커밋 작성자 점검
사용: .venv/bin/python verify/v2_check.py [임시폴더 상위경로]"""
import hashlib, os, shutil, subprocess, sys, tempfile
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
ok = True
lines = ["# V2 검증 결과", ""]


def report(name, passed, detail=""):
    global ok
    ok &= bool(passed)
    lines.append(f"- [{'통과' if passed else '실패'}] {name} {detail}")


# 1. numpy 실루엣
from sklearn.metrics import silhouette_score
from src.features import build_features
from src.split import get_split
from src.final_model import fit_final, assign


def np_silhouette(X, y):
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    s = np.zeros(len(X))
    for i in range(len(X)):
        same = (y == y[i]); same[i] = False
        a = D[i, same].mean() if same.any() else 0.0
        b = min(D[i, y == c].mean() for c in set(y) if c != y[i])
        s[i] = 0.0 if not same.any() else (b - a) / max(a, b)
    return s.mean()


f = build_features(); train, valid = get_split(f, "train"), get_split(f, "valid")
tr, m, remap = fit_final(train)
for name, d in (("Train", train), ("Valid", valid)):
    X = tr.transform(d); y = assign(d, tr, m, remap)
    mine, sk = np_silhouette(X, y), silhouette_score(X, y)
    report(f"numpy 실루엣 = sklearn 실루엣 ({name}, 표준화 공간, k=3)", abs(mine - sk) < 1e-9, f"(직접 {mine:.6f}, sklearn {sk:.6f})")

# 2~3. 복사본에서 재실행
EXCLUDE = {"data_validation.csv", "data_validation.md"}


def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()


def run_copy(label, drop_test):
    base = sys.argv[1] if len(sys.argv) > 1 else None
    tmp = tempfile.mkdtemp(prefix=f"v2_{label}_", dir=base)
    dst = os.path.join(tmp, "repo")
    shutil.copytree(ROOT, dst, ignore=shutil.ignore_patterns(".venv", ".git", "__pycache__"))
    shutil.rmtree(os.path.join(dst, "results")); os.makedirs(os.path.join(dst, "results"))
    if drop_test:
        for q in ("20260331", "20260630"):
            os.remove(os.path.join(dst, "data", "raw", f"{q}.csv"))
    r = subprocess.run([sys.executable, "run_all.py"], cwd=dst, capture_output=True, text=True)
    return dst, r


def compare(dst):
    diffs, n = [], 0
    for fn in sorted(os.listdir(os.path.join(ROOT, "results"))):
        if not fn.endswith(".csv") or fn in EXCLUDE or fn.startswith("test_"):  # test_* 는 run_test.py 산출물
            continue
        n += 1
        other = os.path.join(dst, "results", fn)
        if not os.path.exists(other) or sha(other) != sha(os.path.join(ROOT, "results", fn)):
            diffs.append(fn)
    return n, diffs


dst, r = run_copy("full", False)
report("처음부터 run_all.py 재실행 성공", r.returncode == 0, "" if r.returncode == 0 else r.stderr[-300:])
n, diffs = compare(dst)
report(f"재실행 결과 CSV {n}개가 커밋된 결과와 바이트 단위로 동일", not diffs, f"(다른 파일 {diffs})")

dst2, r2 = run_copy("notest", True)
report("Test 원본 2개를 지운 복사본에서도 run_all.py 성공", r2.returncode == 0, "" if r2.returncode == 0 else r2.stderr[-300:])
n2, diffs2 = compare(dst2)
report(f"Test 원본이 없어도 개발 결과 CSV {n2}개가 동일(Test 비의존)", not diffs2, f"(다른 파일 {diffs2})")

# 4. 누수 테스트, 커밋
t = subprocess.run([sys.executable, "tests/test_no_leakage.py"], capture_output=True, text=True)
report("누수 점검 테스트 통과", t.returncode == 0, t.stdout.strip() or t.stderr[-200:])
log = subprocess.run(["git", "log", "--format=%an|%ae|%cn|%ce"], capture_output=True, text=True).stdout.split("\n")
body = subprocess.run(["git", "log", "--format=%B"], capture_output=True, text=True).stdout.lower()
report("커밋 작성자·커미터가 한 계정뿐, co-authored 줄 없음", len({l for l in log if l}) == 1 and "co-authored" not in body)

open(os.path.join(ROOT, "verify", "v2_result.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines)); sys.exit(0 if ok else 1)
