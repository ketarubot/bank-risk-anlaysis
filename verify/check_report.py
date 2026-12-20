"""보고서 점검: PDF 쪽수 5~7, 본문 숫자가 results/*.csv·test_result.json 과 같은지, 부록이 ai_log.md 의 모든 행을 담는지."""
import json, os, re, sys
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
from src.report import pdf_pages
res = []

def chk(name, ok, detail=""):
    res.append((ok, f"- [{'통과' if ok else '실패'}] {name} {detail}"))

pages = pdf_pages(__import__("pathlib").Path("report/report.pdf"))
chk("본문 PDF 쪽수 5~7", 5 <= pages <= 7, f"({pages}쪽)")
h = open("report/report.html", encoding="utf-8").read()
te = json.load(open("results/test_result.json", encoding="utf-8"))
sb = pd.read_csv("results/cluster_scoreboard.csv"); best = sb.iloc[0]
pr = pd.read_csv("results/final_profile.csv"); rc = pd.read_csv("results/risk_hhi_correlation.csv").set_index("metric")
need = {
    "Test 실루엣(표준화)": f"{te['test_silhouette_std']:.3f}", "Valid 실루엣(표준화)": f"{te['valid_silhouette_std']:.3f}",
    "Test 실루엣(원비중)": f"{te['test_silhouette_raw']:.3f}", "1위 안정성 ARI": f"{best.stability_ari:.2f}",
    "1위 Valid 공통 실루엣": f"{best.valid_sil_raw:.3f}", "Train 행 수(기업 중심)": str(int(pr[(pr.split=='train')&(pr.cluster==0)].rows.iloc[0])),
    "HHI-npl 상관": f"{rc.loc['npl','spearman_bank_mean']:+.2f}", "HHI-연체율 상관": f"{rc.loc['overdue','spearman_bank_mean']:+.2f}",
}
for k, v in need.items():
    chk(f"본문에 {k} = {v}", v in h)
log = [l for l in open("ai_log.md", encoding="utf-8") if l.startswith("|") and not l.startswith("| ---") and not l.startswith("| 시각")]
ap = open("report/appendix.html", encoding="utf-8").read()
chk("부록 표 행 수 = ai_log.md 행 수", ap.count("<tr><td>") == len(log), f"(부록 {ap.count('<tr><td>')}, ai_log {len(log)})")
chk("부록에 CLAUDE.md 전문 포함", "학생이 직접 하는 일" in ap)
chk("본문에 '초안' 표시가 남은 절 수", True, f"({h.count('AI가 쓴 초안입니다')}곳 — 제출 전 학생이 고친 뒤 삭제)")
open("verify/check_report_result.md", "w", encoding="utf-8").write("# 보고서 점검\n\n" + "\n".join(r[1] for r in res) + "\n")
print("\n".join(r[1] for r in res)); sys.exit(0 if all(r[0] for r in res) else 1)
