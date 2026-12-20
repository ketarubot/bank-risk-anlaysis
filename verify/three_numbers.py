"""보고서의 'AI가 낸 값 3개'를 다른 방법으로 다시 계산한다. 결과는 verify/three_numbers.md.
  1) SBI 2025Q4 HHI        : 원본 CSV(csv 모듈)에서 분수로 직접 계산 (계산기로도 확인 가능)
  2) 기업대출 중심형 군집 크기 : 군집 배정 파일(final_assignments.csv)을 csv 모듈로 세기 (엑셀 피벗으로도 확인 가능)
  3) HHI-고정이하여신비율 Spearman : pandas·scipy 없이 순위(동순위는 평균)와 피어슨으로 직접 계산
'''학생이 직접 확인한 방법'''은 보고서 6장 표의 '내가 확인한 방법'에 따로 적는다(이 파일은 AI가 만든 다른 코드 경로의 결과)."""
import csv, json, math, os, statistics
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
out = ["# AI가 낸 숫자 3개의 독립 확인", "", "| # | 숫자 | AI(파이프라인) 값 | 다른 방법으로 계산한 값 | 방법 | 일치 |", "| --- | --- | --- | --- | --- | --- |"]

# 1
raw = list(csv.reader(open("data/raw/20251231.csv", encoding="cp949")))[1:]
r = next(x for x in raw if x[0] == "SBI")
loans = [int(r[i]) for i in (3, 4, 5, 6)]
hhi = sum((v / sum(loans)) ** 2 for v in loans)
feat = {(x["bank"], x["quarter"]): x for x in csv.DictReader(open("data/processed/features.csv", encoding="utf-8"))}
ai = float(feat[("SBI", "2025Q4")]["hhi"])
out.append(f"| 1 | SBI 2025Q4 HHI | {ai:.6f} | {hhi:.6f} | 원본 CSV의 대출 {loans}, 합 {sum(loans)}로 비중 제곱합 | {'일치' if abs(ai-hhi)<1e-9 else '불일치'} |")

# 2
asg = list(csv.DictReader(open("results/final_assignments.csv", encoding="utf-8")))
rows = sum(1 for a in asg if a["split"] == "train" and a["cluster_name"] == "기업대출 중심형")
banks = len({a["bank"] for a in asg if a["split"] == "train" and a["cluster_name"] == "기업대출 중심형"})
prof = [p for p in csv.DictReader(open("results/final_profile.csv", encoding="utf-8")) if p["split"] == "train" and p["name"] == "기업대출 중심형"][0]
out.append(f"| 2 | 기업대출 중심형 Train 행 수 / 은행 수 | {prof['rows']} / {prof['banks']} | {rows} / {banks} | final_assignments.csv 를 csv 모듈로 세기 | {'일치' if (int(prof['rows']), int(prof['banks'])) == (rows, banks) else '불일치'} |")

# 3
def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i]); rk = [0.0] * len(v); i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for t in range(i, j + 1):
            rk[order[t]] = (i + j) / 2 + 1
        i = j + 1
    return rk

dev_q = {"2023Q1","2023Q2","2023Q3","2023Q4","2024Q1","2024Q2","2024Q3","2024Q4","2025Q1","2025Q2","2025Q3","2025Q4"}
by = {}
for x in feat.values():
    if x["quarter"] in dev_q:
        by.setdefault(x["bank"], []).append(x)
bk = sorted(by)
h = [statistics.median(float(y["hhi"]) for y in by[b]) for b in bk]
n = [statistics.median(float(y["npl"]) for y in by[b]) for b in bk]
a, b_ = ranks(h), ranks(n)
ma, mb = sum(a) / len(a), sum(b_) / len(b_)
rho = sum((x - ma) * (y - mb) for x, y in zip(a, b_)) / math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b_))
ai3 = [x for x in csv.DictReader(open("results/risk_hhi_correlation.csv", encoding="utf-8")) if x["metric"] == "npl"][0]["spearman_bank_mean"]
out.append(f"| 3 | HHI-고정이하여신비율 Spearman(은행별 중앙값, n=78) | {float(ai3):.4f} | {rho:.4f} | 순위(동순위 평균)와 피어슨을 직접 구현 | {'일치' if abs(float(ai3)-rho)<5e-4 else '불일치'} |")
open("verify/three_numbers.md", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
