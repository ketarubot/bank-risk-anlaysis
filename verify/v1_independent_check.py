"""V1 독립 검증: pandas·src/ 를 쓰지 않고 csv 모듈과 열 위치만으로 다시 계산해 data/processed 와 맞춰 본다.
(src/load.py 는 열 이름 정규식으로 매핑하지만, 여기서는 모든 파일의 열 순서가 같다는 점을 이용해 위치로 읽는다.)"""
import csv, glob, hashlib, subprocess, sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
ok = True
lines = ["# V1 검증 결과 (독립 계산)", ""]

def report(name, passed, detail=""):
    global ok
    ok &= passed
    lines.append(f"- [{'통과' if passed else '실패'}] {name} {detail}")

# 1. 해시
man = {r["file"]: r for r in csv.DictReader(open("data/raw/MANIFEST.csv", encoding="utf-8"))}
bad = [f for f, r in man.items() if hashlib.sha256(open("data/raw/" + f, "rb").read()).hexdigest() != r["sha256"]]
report("원본 14개 파일 sha256 이 MANIFEST 와 일치", len(man) == 14 and not bad, f"(파일 {len(man)}개, 불일치 {bad})")

# 2. 원본을 위치로 읽어 분기별 합계 계산
raw = {}
for f in sorted(glob.glob("data/raw/2*.csv")):
    rows = list(csv.reader(open(f, encoding="cp949")))
    raw[os.path.basename(f)[:-4]] = rows[1:]
report("분기별 행 수가 모두 79", all(len(v) == 79 for v in raw.values()), f"({sorted({len(v) for v in raw.values()})})")

# 3. panel.csv 와 비교 (분기별 대출 4항목·총자산 합)
panel = list(csv.DictReader(open("data/processed/panel.csv", encoding="utf-8")))
keys = ["assets", "loan_corp", "loan_hh_secured", "loan_hh_credit", "loan_other"]
mism = []
for as_of, rows in raw.items():
    for pos, key in zip([2, 3, 4, 5, 6], keys):
        a = sum(int(r[pos].replace(",", "")) for r in rows)
        b = sum(int(p[key]) for p in panel if p["as_of"].replace("-", "") == as_of)
        if a != b:
            mism.append((as_of, key, a, b))
report("14개 분기 x 5개 열 합계가 panel.csv 와 일치", not mism, f"(불일치 {mism[:3]})")

# 4. HHI 손계산 (분수로 정확히) — 은행·분기 3개
feat = {(r["bank"], r["quarter"]): r for r in csv.DictReader(open("data/processed/features.csv", encoding="utf-8"))}
samples = [("SBI", "20251231", "2025Q4"), ("OK", "20230331", "2023Q1"), ("대아", "20240630", "2024Q2")]
for bank, as_of, q in samples:
    r = next(x for x in raw[as_of] if x[0] == bank)
    loans = [int(r[i]) for i in (3, 4, 5, 6)]
    tot = sum(loans)
    hhi = sum((v / tot) ** 2 for v in loans)
    got = float(feat[(bank, q)]["hhi"])
    report(f"HHI 손계산 {bank} {q}", abs(hhi - got) < 1e-9, f"(손계산 {hhi:.6f}, features.csv {got:.6f}, 대출 {loans})")

# 5. 비중 합 1, 제외 은행, 분모/총자산
rows = list(csv.DictReader(open("data/processed/features.csv", encoding="utf-8")))
s = [sum(float(r[c]) for c in ("share_corp", "share_hh_secured", "share_hh_credit", "share_other")) for r in rows]
report("모든 행에서 네 비중의 합 = 1", max(abs(x - 1) for x in s) < 1e-9, f"(행 {len(rows)})")
report("대원이 features.csv 에 없고 은행 수가 78", "대원" not in {r["bank"] for r in rows} and len({r["bank"] for r in rows}) == 78)
report("모든 행에서 대출합계/총자산 < 1", all(float(r["loan_to_assets"]) < 1 for r in rows))
hh = [float(r["hhi"]) for r in rows]
report("HHI 범위가 0.25 이상 1 이하", min(hh) >= 0.25 - 1e-12 and max(hh) <= 1 + 1e-12, f"(최소 {min(hh):.3f}, 최대 {max(hh):.3f})")

# 6. 분할이 겹치지 않고 14개 분기를 덮는다
sys.path.insert(0, ROOT)
from src.split import SPLITS
allq = SPLITS["train"] + SPLITS["valid"] + SPLITS["test"]
report("분할: 분기 중복 없음, 합쳐서 14개", len(allq) == len(set(allq)) == 14)
report("분할: Train 이 Valid·Test 보다 시간상 앞", max(SPLITS["train"]) < min(SPLITS["valid"]) and max(SPLITS["valid"]) < min(SPLITS["test"]))

# 7. 커밋 기록: 작성자·커미터가 한 사람, 공동 작업자 줄 없음
log = subprocess.run(["git", "log", "--format=%an|%ae|%cn|%ce"], capture_output=True, text=True).stdout.split("\n")
people = {l for l in log if l}
body = subprocess.run(["git", "log", "--format=%B"], capture_output=True, text=True).stdout.lower()
report("커밋 작성자·커미터가 한 계정뿐", len(people) == 1, f"({people})")
report("커밋 메시지에 co-authored 줄 없음", "co-authored" not in body)

open("verify/v1_result.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
sys.exit(0 if ok else 1)
