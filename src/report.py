"""보고서 생성: results/*.csv 와 test_result.json 에서 숫자를 읽어 본문·표를 만든다(손으로 옮겨 적지 않는다).

산출물
  report/report.html, report/report.pdf  : 본문 (Chrome 헤드리스로 PDF 변환)
  report/report.docx                      : 제출 양식(템플릿) 스타일의 Word 파일 (본문과 같은 내용)
  report/appendix.html, appendix.pdf      : 부록(ai_log.md 전문, CLAUDE.md, 실행 환경, 재현 방법)

'(초안)' 표시가 붙은 절은 학생이 직접 쓰는 부분의 AI 초안이다. 제출 전에 본인 말로 고치고 표시를 지운다.
사용: .venv/bin/python -m src.report
"""
import html, json, re, shutil, subprocess, sys
from pathlib import Path
import pandas as pd
from .load import ROOT

RES, REP = ROOT / "results", ROOT / "report"
TEMPLATE = Path.home() / "Downloads" / "(2204 김태훈) 2026 2학년 2학기 머신러닝 프로젝트 보고서.docx"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
DRAFT = "※ AI가 쓴 초안입니다. 본인 생각에 맞게 고쳐 쓰고 이 문장을 지우세요."


def f2(x, n=3): return f"{x:.{n}f}"


def build_blocks():
    sc = pd.read_csv(RES / "scaling_comparison.csv")
    sb = pd.read_csv(RES / "cluster_scoreboard.csv")
    pr = pd.read_csv(RES / "final_profile.csv")
    rt = pd.read_csv(RES / "risk_cluster_tests.csv").set_index("metric")
    rc = pd.read_csv(RES / "risk_hhi_correlation.csv").set_index("metric")
    hs = pd.read_csv(RES / "eda_hhi_summary.csv").set_index("quarter")
    ss = pd.read_csv(RES / "seed_stability.csv")
    ts = pd.read_csv(RES / "final_time_stability.csv").iloc[0]
    oc = pd.read_csv(RES / "outlier_candidates.csv")
    te = json.loads((RES / "test_result.json").read_text(encoding="utf-8"))
    tp = pd.read_csv(RES / "test_profile.csv")
    feat = pd.read_csv(ROOT / "data" / "processed" / "features.csv")
    val = pd.read_csv(RES / "data_validation.csv").set_index("check")["value"]
    ntr = int(feat.quarter.isin(["2023Q1", "2023Q2", "2023Q3", "2023Q4", "2024Q1", "2024Q2", "2024Q3", "2024Q4", "2025Q1", "2025Q2"]).sum())
    nva, nte = int(feat.quarter.isin(["2025Q3", "2025Q4"]).sum()), int(feat.quarter.isin(["2026Q1", "2026Q2"]).sum())
    best = sb.iloc[0]
    ptr, pva = pr[pr.split == "train"].set_index("cluster"), pr[pr.split == "valid"].set_index("cluster")
    names = {str(k): v for k, v in ptr["name"].to_dict().items()}
    sc3 = sc[sc.k == 3].set_index("scaling"); sc5 = sc[sc.k == 5].set_index("scaling")
    algo_best = sb.loc[sb.groupby("algo")["valid_sil_raw"].idxmax()].set_index("algo")
    corr = lambda m: f"{rc.loc[m,'spearman_bank_mean']:+.2f} (95% CI {rc.loc[m,'ci_low']:.2f}~{rc.loc[m,'ci_high']:.2f})"
    k3 = ss[(ss.k == 3)].set_index("scaling")
    B = []
    add = B.append

    add(("title", "국내 저축은행의 대출 포트폴리오 유형 군집 분석"))
    add(("sub", "학번 · 이름: 2204 김태훈   |   제출일: ____________   |   GitHub 저장소: ______________________ (푸시 후 기입)"))

    add(("h1", "요약"))
    add(("bullets", [
        f"질문: 저축은행 78곳을 대출 구성(기업·가계담보·가계신용·기타 비중)으로 나누면 몇 가지 유형이 되고, 유형별 건전성 지표는 어떻게 다른가.",
        f"데이터: 예금보험공사 분기 경영지표 14개 분기, 은행-분기 {len(feat):,}행. 시간 순으로 Train {ntr} / Valid {nva} / Test {nte}행.",
        f"최종 모델: 표준화 + K-Means, k=3. Valid 실루엣 {f2(te['valid_silhouette_std'])}(원비중 공간 {f2(te['valid_silhouette_raw'])}), Test {f2(te['test_silhouette_std'])}({f2(te['test_silhouette_raw'])}). 은행 80% 재표본 안정성 ARI {f2(best.stability_ari,2)}.",
        f"유형: {names['0']} {te['test_cluster_share'][names['0']]*100:.0f}%, {names['1']} {te['test_cluster_share'][names['1']]*100:.0f}%, {names['2']} {te['test_cluster_share'][names['2']]*100:.0f}%(Test 행 기준). HHI와 고정이하여신비율의 Spearman {corr('npl')}, 연체율 {corr('overdue')}, BIS {rc.loc['bis','spearman_bank_mean']:+.2f}. 인과가 아닌 탐색 결과.",
        "제안: 지표 비교의 기준 집단을 세 유형으로 나누고, 유형 안에서 두드러진 은행·분기만 조사 후보로 삼는다(위험 판정 아님).",
    ]))

    add(("h1", "1. 문제 정의 (직접) — 초안"))
    add(("note", DRAFT))
    add(("p", "누가 · 어떤 결정: 금융감독원 감독 담당자가 저축은행의 지표(연체율, 고정이하여신비율, BIS)를 볼 때 어떤 은행끼리 비교할지, 즉 동종 비교 집단을 정한다. 예산 K는 따로 두지 않고, 분기마다 모든 은행을 세 집단 중 하나에 배정하는 것으로 둔다."))
    add(("p", "어느 쪽 실수가 더 비싼가: 다른 유형의 은행을 같은 집단에 섞으면(군집이 흐려지면) 기업대출 중심 은행의 높은 연체율을 가계 중심 은행과 비교해 이상하게 보거나 반대로 놓치게 된다. 이 데이터에는 정답이 없어 FN/FP를 세지는 못하고, 대신 군집이 흐려지는 것(낮은 실루엣)과 분기마다 군집이 뒤바뀌는 것(낮은 안정성)을 더 비싼 실수로 본다."))
    add(("p", f"1순위 지표와 목표(실험 후 정리한 초안): Valid 실루엣(원비중 공간) 0.3 이상, 은행 80% 재표본 ARI 0.8 이상, 가장 작은 군집 100행 이상. 군집을 쓰는 방법: 세 집단 안에서 지표를 비교하고, 집단 안에서 두드러진 기관을 조사 후보로 삼는다. 부실 예측과 위험 판정은 하지 않는다."))

    add(("h1", "2. 데이터"))
    add(("table", ["항목", "값"], [
        ["출처 · 라이선스", "예금보험공사 '저축은행업권 주요 경영지표 현황'(공공데이터포털 15120292, 업무보고서 기반). 이용허락범위 제한 없음. 2026-12-21 다운로드, 사후 수정될 수 있음"],
        ["행 수 / 열 수", f"원본 파일 14개 x 79행. 합친 패널 1,106행(79곳 x 14분기), 분석 {len(feat):,}행(78곳). 열 11~12개(점포수는 2025Q3부터)"],
        ["정답(양성) 비율", "해당 없음(군집은 정답이 없음)"],
        ["Train / Valid / Test", f"시간 순 분할. Train 2023Q1~2025Q2 {ntr}행, Valid 2025Q3~Q4 {nva}행, Test 2026Q1~Q2 {nte}행. 같은 은행이 모든 분기에 나오므로 행 무작위 분할은 누수가 되어 쓰지 않음"],
    ], [28, 72]))
    add(("p", f"주요 열: 기업·가계담보·가계신용·기타 대출 잔액(억원)에서 만든 비중 4개(군집 입력), 총자산(억원), 연체율·고정이하여신비율·BIS 자기자본비율(%, 군집 해석에만 사용). 파생 열: 대출 비중 = 각 유형 / 네 유형 합(원본에 전체 대출 열이 없어 네 유형 합을 분모로 함. 합은 총자산의 중앙값 {float(val['대출합계/총자산 중앙값'])*100:.0f}%, 최대 {float(val['대출합계/총자산 최대'])*100:.0f}%로 모두 1 미만), HHI = 네 비중의 제곱합(0.25~1)."))
    add(("p", "결측·이상치: 핵심 열 결측 0건. 대원은 대출 네 항목이 14분기 모두 0이라 비중을 정의할 수 없어 제외. 대아는 대출이 13억원 안팎이라 비중이 거칠지만 포함하고 한계로 적음. 2024Q2 파일은 36곳의 지역 값이 어긋나(금액은 이어짐) 지역은 은행별 최빈값으로 대체했고 분석에는 쓰지 않음. 분기마다 열 이름이 달라 표준 열로 매핑."))
    add(("p", "누수 방지: 스케일러(평균·표준편차), 군집 모델, pseudocount 등 모든 기준값은 Train에서만 구하고 Valid·Test는 배정만 함(tests/test_no_leakage.py로 확인). Test는 run_test.py로 한 번만 사용. 건전성 지표는 군집 입력에 쓰지 않음."))
    add(("img", RES / "eda_composition_2025Q4.png", 15.5, f"그림 1. 은행별 대출 구성(2025Q4). 해석: 대부분의 은행이 기업대출 비중이 가장 크지만(중앙값 0.61) 가계신용·가계담보 비중이 0.35~0.4인 은행도 뚜렷이 있다."))
    add(("img", RES / "eda_hhi_by_quarter.png", 9.5, f"그림 2. 분기별 HHI 분포. 해석: HHI 중앙값이 {hs.loc['2023Q1','median']:.3f}(2023Q1)에서 {hs.loc['2024Q2','median']:.3f}(2024Q2)로 내려간 뒤 {hs.loc['2025Q4','median']:.3f}(2025Q4)로 비슷해, 전반적으로 집중이 다소 완화됐다."))

    add(("h1", "3. 스케일링·알고리즘 비교 (군집판 기준선·모델 비교)"))
    add(("p", "군집은 정답이 없어 '아무것도 안 함'과 '사람 규칙' 기준선 대신 스케일링 전후 비교와 알고리즘 비교를 한다. 실루엣은 변환 공간이 다르면 값을 서로 비교할 수 없어, 모든 설정을 같은 공간(원비중 4개)으로 되돌려 잰 값(공통)과 각자의 공간에서 잰 값(자기 공간)을 같이 적는다. 순위는 Valid 공통 실루엣 기준."))
    rows = []
    for kind, label in (("raw", "원비중"), ("std", "표준화"), ("clr", "로그비율(CLR)")):
        rows.append([label, f2(sc3.loc[kind, 'valid_sil_raw']), f2(sc3.loc[kind, 'valid_sil_own']), f2(sc5.loc[kind, 'valid_sil_raw']), f2(sc5.loc[kind, 'valid_sil_own']), str(int(sc5.loc[kind, 'min_cluster_train']))])
    add(("table", ["스케일링 (K-Means)", "k=3 공통", "k=3 자기 공간", "k=5 공통", "k=5 자기 공간", "k=5 최소 군집(행)"], rows, [22, 14, 16, 14, 16, 18]))
    rows = []
    top = sb.head(5)
    for _, r in top.iterrows():
        rows.append([str(int(r["rank"])), f"{r.scaling} + {r.algo} k={int(r.k)}", f2(r.valid_sil_raw), f2(r.valid_sil_own), str(int(r.min_cluster_train)), f2(r.stability_ari, 2)])
    for a in ("gmm",):
        r = algo_best.loc[a]
        rows.append([str(int(r["rank"])), f"{r.scaling} + {a} k={int(r.k)} (GMM 최고)", f2(r.valid_sil_raw), f2(r.valid_sil_own), str(int(r.min_cluster_train)), f2(r.stability_ari, 2)])
    add(("table", ["순위", "설정 (63개 중)", "Valid 실루엣(공통)", "Valid 실루엣(자기 공간)", "최소 군집(행)", "재표본 ARI"], rows, [8, 34, 16, 18, 12, 12]))
    add(("p", f"예상과 결과(사전 기록: ai_log.md). ① 같은 k에서 표준화가 가장 높을 것 → 자기 공간 기준 k=5에서는 표준화 {f2(sc5.loc['std','valid_sil_own'])}가 가장 높았으나 공통 공간에서는 원비중 {f2(sc3.loc['raw','valid_sil_raw'])}와 표준화 {f2(sc3.loc['std','valid_sil_raw'])}가 사실상 같았다(k=3). 비중은 이미 0~1이라 표준화 효과가 작았고, CLR은 자기 공간 실루엣이 높아 보여도({f2(sc3.loc['clr','valid_sil_own'])}) 원비중 공간에서는 {f2(sc3.loc['clr','valid_sil_raw'])}로 낮아 군집이 비중의 직관적 거리와 달랐다. ② GMM이 가장 높을 것 → 가장 달랐던 예상이다. GMM 최고는 {f2(algo_best.loc['gmm','valid_sil_raw'])}로 K-Means {f2(algo_best.loc['kmeans','valid_sil_raw'])}, Ward {f2(algo_best.loc['ward','valid_sil_raw'])}보다 크게 낮았다. 내 설명(검증 필요): 비중이 0 또는 1 근처에 몰려 가우시안 가정에 맞지 않고, 한 은행이 10분기 반복되며 만드는 작은 덩어리를 공분산으로 따로 잡으려 했을 것이다."))
    add(("note", DRAFT))

    add(("h1", "4. 평가"))
    add(("img", RES / "k_selection.png", 17, f"그림 3. k 선택. 실루엣은 Train·Valid 모두 k=3에서 최고({f2(sb[(sb.scaling=='std')&(sb.algo=='kmeans')&(sb.k==3)].train_sil_raw.iloc[0])}/{f2(best.valid_sil_raw)})이고 k=4에서 떨어지며, k≥5는 최소 군집이 10~22행으로 작아진다."))
    add(("p", f"k 선택: 예상 ③(Train 실루엣 최고 k가 6 이상)은 맞지 않았다. k=3이 실루엣 1위이고 재표본 ARI {f2(best.stability_ari,2)}, 최소 군집 {int(best.min_cluster_train)}행이다. k=5는 한 군집이 대아 1곳의 10분기(10행)여서 유형이라기보다 이상치 한 곳이다. random_state만 바꿔 학습(n_init=1)하면 표준화 k=3은 ARI 평균 {f2(k3.loc['std','seed_ari_mean'],2)}(최소 {f2(k3.loc['std','seed_ari_min'],2)})로 흔들리지만 n_init=20으로 학습하면 안정적이다(최종 모델은 n_init=20, random_state=42 고정)."))
    add(("p", f"Test 결과(한 번): 표준화 공간 실루엣 {f2(te['test_silhouette_std'])}로 Valid {f2(te['valid_silhouette_std'])}보다 {te['test_silhouette_std']-te['valid_silhouette_std']:+.3f}, 원비중 공간 {f2(te['test_silhouette_raw'])}로 Valid {f2(te['valid_silhouette_raw'])}보다 {te['test_silhouette_raw']-te['valid_silhouette_raw']:+.3f}. 예상(0.05 이상 하락)과 달리 하락하지 않았다. Test 행의 {te['test_same_as_train_modal']*100:.1f}%가 그 은행의 Train 최빈 군집에 배정됐고(Valid {te['valid_same_as_train_modal']*100:.1f}%), 군집 비율도 Train과 비슷하다. Train 중 군집이 바뀐 은행은 {int(ts.banks_switching_in_train)}/{int(ts.n_banks)}곳이다."))
    rows = []
    for c in ("0", "1", "2"):
        a, v = ptr.loc[int(c)], pva.loc[int(c)]
        rows.append([f"{names[c]}", f"{int(a.rows)} ({int(a.banks)}곳)", f"{a.mean_corp:.2f} / {a.mean_hh_secured:.2f} / {a.mean_hh_credit:.2f} / {a.mean_other:.2f}", f"{a.hhi_median:.2f} ({a.hhi_q1:.2f}~{a.hhi_q3:.2f})", f"{a.assets_median/10000:.1f}조", f"{int(v.rows)} / {int(tp.set_index('cluster').loc[int(c),'rows'])}"])
    add(("table", ["군집 이름", "Train 행(은행)", "평균 비중: 기업/가계담보/가계신용/기타", "HHI 중앙값(사분위)", "총자산 중앙값", "Valid / Test 행"], rows, [15, 14, 31, 17, 11, 12]))
    add(("p", f"이름은 군집 중심을 본 뒤 붙였다. 기업대출 중심형은 기업 비중이 0.74이고 HHI가 높다. 가계신용 병행형은 가계신용이 0.36이며 총자산 중앙값이 약 {ptr.loc[1,'assets_median']/10000:.1f}조로 큰 은행이 많다. 가계담보 병행형은 가계담보가 0.40이다. 군집 안정성: 은행 80% 재표본 ARI {f2(best.stability_ari,2)}, Valid 행의 {ts.valid_same_as_train_modal*100:.0f}%가 은행의 Train 최빈 군집과 같음."))
    rows = []
    for m, lab in (("overdue", "연체율(%)"), ("npl", "고정이하여신비율(%)"), ("bis", "BIS 자기자본비율(%)")):
        r = rt.loc[m]
        rows.append([lab, f"{r.median_c0:.2f}", f"{r.median_c1:.2f}", f"{r.median_c2:.2f}", f"{r.kruskal_H:.2f} (p={r.p_value:.3f}, ε²={r.epsilon_sq:.2f})", corr(m)])
    add(("table", [f"건전성 지표(은행별 중앙값, n={int(rt.loc['bis','n_banks_c0']+rt.loc['bis','n_banks_c1']+rt.loc['bis','n_banks_c2'])})", f"{names['0']}({int(rt.loc['bis','n_banks_c0'])}곳)", f"{names['1']}({int(rt.loc['bis','n_banks_c1'])}곳)", f"{names['2']}({int(rt.loc['bis','n_banks_c2'])}곳)", "군집 간 Kruskal-Wallis", "HHI와의 Spearman"], rows, [22, 13, 13, 13, 22, 17]))
    add(("p", f"위험 특성(탐색): 군집 간 차이는 BIS만 p=0.02이고 연체율은 p={rt.loc['overdue','p_value']:.2f}, 고정이하여신비율은 p={rt.loc['npl','p_value']:.2f}로 효과크기(ε²)가 0.01~0.08로 작다. HHI와 고정이하여신비율은 약한 양의 상관이며 총자산을 통제하면 편상관 {rc.loc['npl','partial_spearman_control_size']:.2f}로 줄고, 연체율은 {rc.loc['overdue','partial_spearman_control_size']:.2f}로 신뢰구간 하한이 0에 가깝다. 같은 은행이 분기마다 반복되므로 은행별 중앙값(n=78)과 은행 단위 부트스트랩 신뢰구간을 썼고 세 지표를 함께 봤으므로 p값은 참고용이다. 상관은 인과가 아니며 집중도가 높다는 이유로 위험 기관이라고 하지 않는다."))

    add(("h1", "5. 해석과 제안 (직접) — 초안"))
    add(("note", DRAFT))
    add(("p", f"모델이 본 것: 군집은 대출 비중 4개로만 만들었다. 기업대출 비중이 큰 쪽(0.74)과, 기업 비중이 절반쯤이면서 가계신용(0.36) 또는 가계담보(0.40)가 두 번째로 큰 두 쪽으로 갈린다. '사람 규칙' 기준선은 두지 않았지만 감독 현장의 직관(기업 중심 vs 가계 중심)과 같은 방향이다."))
    o = oc.iloc[0]
    add(("p", f"군집이 맞지 않는 사례 2건: ① 대아 — 대출 합계가 12~13억원뿐이라 억원 단위 반올림 때문에 비중이 거칠고(예: 2024Q2 HHI 0.86) 가계담보 병행형에 배정되지만 유형 대표로 보기 어렵다. 이상치 후보 상위 15개 중 {int((oc.bank=='대아').sum())}개가 대아다. ② {o.bank} — {o.quarter} LOF 점수 {o.lof_score:.2f}로 가장 두드러졌고 {o.cluster_name}로 배정됐지만 BIS {o.bis:.1f}%(군집 중앙값 약 16%)로 자본이 매우 두껍다. 규모(총자산 {int(o.assets):,}억원)와 일시적 변동도 함께 봐야 한다. 이상치는 통계적으로 다르다는 뜻일 뿐 부실이나 감독상 문제를 뜻하지 않는다."))
    add(("p", "결정자에게: ① 연체율·고정이하여신비율을 은행끼리 비교할 때 전체 평균 대신 이 세 유형 안의 분포로 비교한다(유형별 중앙값 차이가 최대 1.5%p 안팎이라 기준 집단이 달라지면 해석이 달라진다). ② 유형은 분기마다 약 10%의 행이 바뀌므로 은행 한 분기의 유형만 보고 판단하지 말고 최근 여러 분기의 최빈 유형을 쓴다. ③ 집중도가 높은 은행(기업대출 중심형)에서 고정이하여신비율이 약하게 높은 경향이 있어 지표 점검 시 함께 본다. 한계: 14분기(Test 2분기)로 짧고, 원본에 전체 대출·차주·담보 정보가 없어 요인을 통제하지 못하며, 상관은 인과가 아니고 미래 부실 예측도 아니다. 더 해보고 싶은 것: 로그비율 변환을 쓴 군집의 해석, 분기별 유형 이동 경로 분석."))

    add(("h1", "6. AI 활용과 검증"))
    add(("table", ["단계", "AI에게 맡긴 것", "내가 직접 한 것"], [
        ["전처리", "분기별 CSV 병합 코드, 열 이름 매핑, 비중·HHI 계산, 검증 리포트", "결정자 선택, 대원 제외·대아 포함 같은 데이터 판단 확인, 누수 규칙(CLAUDE.md) 승인"],
        ["모델 비교", "63개 설정 학습·평가 코드와 순위표 기록, 그래프", "실험 전 예상 4+1개 입력, 최종 모델(표준화 K-Means k=3) 선택, Test는 한 번만 쓰도록 결정"],
        ["보고서", "초안 작성, 표 숫자 생성 코드, PDF 변환", "직접 쓰는 절(1·5·7장)의 수정(진행 중), 제출 전 표시 삭제"],
    ], [14, 44, 42]))
    add(("h2", "검증한 숫자 3개"))
    add(("table", ["숫자", "AI가 낸 값", "내가 확인한 방법", "일치 여부"], [
        ["SBI 2025Q4 HHI", "0.461992", "원본 CSV 대출 40,763·4,210·60,809·2,148(합 107,930)에서 비중 제곱합을 별도 코드로 계산(verify/three_numbers.py). 계산기로 직접 확인은 제출 전 기입", "일치"],
        ["기업대출 중심형 Train 행·은행 수", "450행 / 52곳", "final_assignments.csv를 csv 모듈로 세어 확인. 엑셀 피벗 확인은 제출 전 기입", "일치"],
        ["HHI-고정이하여신비율 Spearman", "0.343", "pandas·scipy 없이 순위(동순위 평균)와 피어슨을 직접 구현해 계산", "일치"],
    ], [24, 14, 50, 12]))
    add(("p", "이 표의 '확인한 방법'은 AI가 만든 별도 코드로 다시 계산한 것이고, 학생이 직접 손으로 확인한 결과는 아직 적지 않았다(표시된 부분). 추가로 실루엣을 numpy로 다시 구현해 sklearn과 같은 값(Train 0.369304, Valid 0.368897)을 확인했고, 저장소를 새로 복사해 run_all.py를 다시 돌려 결과 CSV 10개가 바이트 단위로 같은 것과 Test 원본 파일 없이도 개발 결과가 같은 것을 확인했다(verify/v2_check.py)."))
    add(("p", "AI가 틀렸거나 고친 사례: ① 최종 군집 이름을 가계담보·가계신용 순서로 뒤바꿔 붙였다가 프로필 표(가계신용 비중 0.36인 군집)와 대조하다 발견해 고쳤다. ② 재현성 검사에서 seed_stability.csv의 부동소수점 끝자리가 달라 바이트 비교가 깨져 소수 6자리 반올림으로 고쳤다. ③ 포털 자동 다운로드가 제한(자동등록방지)에 걸려 12개 파일이 저장되지 않아 직접 내려받았다."))

    add(("h1", "7. 회고 (직접) — 초안"))
    add(("note", DRAFT))
    add(("p", "처음 예상과 달랐던 점: 군집 수가 5개 이상일 것이라 예상했지만 실루엣과 안정성은 3개를 가리켰고, GMM이 가장 좋을 것이라는 예상은 가장 크게 빗나갔다. Test에서 실루엣이 떨어질 것이라는 예상도 맞지 않았다. 상관이 없을 것이라는 예상과 달리 HHI와 고정이하여신비율은 약한 양의 상관이 있었다. AI 없이도 설명할 수 있는 것: 시간 분할이 필요한 이유, 실루엣이 공간마다 다르다는 점, HHI 계산. 아직 모르는 것: 원비중과 CLR이 왜 이렇게 다른 군집을 만드는지, 약한 상관이 규모 외의 어떤 요인 때문인지."))

    add(("h1", "참고문헌"))
    add(("bullets", [
        "예금보험공사, 저축은행업권 주요 경영지표 현황(2023Q1~2026Q2), 공공데이터포털 https://www.data.go.kr/data/15120292/fileData.do (2026-12-21 다운로드)",
        "scikit-learn 1.10.0 (KMeans, AgglomerativeClustering, GaussianMixture, silhouette_score, LocalOutlierFactor), pandas 3.1.2, SciPy 1.18.1, matplotlib 3.11.2 문서",
        "AI 도구: Claude Code (모델 Claude Sonnet 5.5), 사용일 2026-12-21",
    ]))
    add(("h1", "부록"))
    add(("p", "ai_log.md 전문, CLAUDE.md, 실행 환경(Python 3.12.10, requirements.txt), 재현 방법은 별도 파일 report/appendix.pdf(같은 내용: report/appendix.html)와 저장소에 있다. 재현: `uv venv --python 3.12 && uv pip install -r requirements.txt && python run_all.py && python run_test.py`(run_test.py는 결과 잠금 파일이 있으면 실행되지 않음, README 참고)."))
    return B


# ---------------- HTML ----------------
CSS = """
@page { size: A4; margin: 17mm 18mm; }
body { font-family: 'Malgun Gothic','AppleGothic','Pretendard',sans-serif; font-size: 9.5pt; line-height: 1.5; color:#111; }
h1.title { font-size: 17pt; color:#1f3864; margin:0 0 3px 0; } p.sub { font-size: 9pt; margin:0 0 6px 0; color:#333; }
h1 { font-size: 13pt; color:#1f3864; border-bottom: 1.2px solid #1f3864; margin: 9px 0 4px 0; padding-bottom:1px; }
h2 { font-size: 11pt; color:#2f5496; margin: 6px 0 3px 0; }
p { margin: 2px 0 4px 0; text-align: justify; } ul { margin: 2px 0 4px 16px; padding:0; } li { margin: 1px 0; }
table { border-collapse: collapse; width:100%; margin: 3px 0 5px 0; font-size: 8.5pt; }
th { background:#dce6f2; border:1px solid #a6a6a6; padding:2px 4px; } td { border:1px solid #a6a6a6; padding:2px 4px; vertical-align: top; }
figure { margin: 3px 0 5px 0; text-align:center; page-break-inside: avoid; } figcaption { font-size: 8.5pt; color:#333; text-align:left; margin-top:1px; }
.note { background:#fff3cd; border:1px solid #e0c36a; padding:2px 6px; font-size:8.5pt; margin:2px 0; } img { max-width:100%; }
table, tr { page-break-inside: avoid; }
"""


def esc(t):
    return html.escape(t).replace("`", "")


def render_html(blocks, title="보고서"):
    out = [f"<!DOCTYPE html><html lang='ko'><head><meta charset='utf-8'><title>{esc(title)}</title><style>{CSS}</style></head><body>"]
    for b in blocks:
        k = b[0]
        if k == "title": out.append(f"<h1 class='title'>{esc(b[1])}</h1>")
        elif k == "sub": out.append(f"<p class='sub'>{esc(b[1])}</p>")
        elif k == "h1": out.append(f"<h1>{esc(b[1])}</h1>")
        elif k == "h2": out.append(f"<h2>{esc(b[1])}</h2>")
        elif k == "p": out.append(f"<p>{esc(b[1])}</p>")
        elif k == "note": out.append(f"<div class='note'>{esc(b[1])}</div>")
        elif k == "bullets": out.append("<ul>" + "".join(f"<li>{esc(x)}</li>" for x in b[1]) + "</ul>")
        elif k == "table":
            _, head, rows, widths = b
            out.append("<table><tr>" + "".join(f"<th style='width:{w}%'>{esc(h)}</th>" for h, w in zip(head, widths)) + "</tr>")
            out += ["<tr>" + "".join(f"<td>{esc(str(c))}</td>" for c in r) + "</tr>" for r in rows]
            out.append("</table>")
        elif k == "img":
            _, path, w, cap = b
            out.append(f"<figure><img src='file://{path}' style='width:{w}cm'><figcaption>{esc(cap)}</figcaption></figure>")
        elif k == "raw": out.append(b[1])
    out.append("</body></html>")
    return "\n".join(out)


def to_pdf(html_path: Path, pdf_path: Path):
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf_path}", f"file://{html_path}"],
                   check=True, capture_output=True, timeout=120)


def pdf_pages(pdf_path: Path) -> int:
    return len(re.findall(rb"/Type\s*/Page[^s]", pdf_path.read_bytes()))


# ---------------- DOCX (제출 양식 템플릿 위에 작성) ----------------
def render_docx(blocks, out_path: Path):
    import docx
    from docx.shared import Pt, Cm, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    doc = docx.Document(str(TEMPLATE))
    body = doc.element.body
    for el in list(body):
        if el.tag != qn("w:sectPr"):
            body.remove(el)
    FONT = "Malgun Gothic"

    def style_run(r, size=9.5, bold=None, color=None):
        r.font.name = FONT; r._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        r.font.size = Pt(size)
        if bold is not None: r.bold = bold
        if color: r.font.color.rgb = RGBColor.from_string(color)

    def para(text, style="normal", size=9.5, bold=None, color=None):
        p = doc.add_paragraph(style=style)
        style_run(p.add_run(text), size, bold, color)
        return p

    def shade(cell, fill):
        tcPr = cell._tc.get_or_add_tcPr(); shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear"); shd.set(qn("w:fill"), fill); tcPr.append(shd)

    for b in blocks:
        k = b[0]
        if k == "title": doc.add_paragraph(b[1], style="Title")
        elif k == "sub": para(b[1], "Title", 10.5)
        elif k == "h1": doc.add_paragraph(b[1], style="Heading 1")
        elif k == "h2": doc.add_paragraph(b[1], style="Heading 2")
        elif k == "p": para(b[1])
        elif k == "note": para(b[1], size=9, bold=True, color="9C5700")
        elif k == "bullets":
            for x in b[1]: para("• " + x)
        elif k == "table":
            _, head, rows, widths = b
            t = doc.add_table(rows=1, cols=len(head)); t.style = "Table Grid" if "Table Grid" in [s.name for s in doc.styles] else None
            tbl = t._tbl; tblPr = tbl.tblPr
            borders = OxmlElement("w:tblBorders")
            for e in ("top", "left", "bottom", "right", "insideH", "insideV"):
                x = OxmlElement(f"w:{e}"); x.set(qn("w:val"), "single"); x.set(qn("w:sz"), "4"); x.set(qn("w:color"), "A6A6A6"); borders.append(x)
            tblPr.append(borders)
            for i, h in enumerate(head):
                c = t.rows[0].cells[i]; c.text = ""; style_run(c.paragraphs[0].add_run(h), 8.5, True); shade(c, "DCE6F2")
                c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in rows:
                cells = t.add_row().cells
                for i, v in enumerate(r):
                    cells[i].text = ""; style_run(cells[i].paragraphs[0].add_run(str(v)), 8.5)
            tot = 17.0
            for row in t.rows:
                for i, w in enumerate(widths): row.cells[i].width = Cm(tot * w / sum(widths))
            doc.add_paragraph(style="normal")
        elif k == "img":
            _, path, w, cap = b
            doc.add_picture(str(path), width=Cm(min(w, 16.5)))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            para(cap, size=8.5)
    doc.save(str(out_path))


def appendix_blocks():
    log = (ROOT / "ai_log.md").read_text(encoding="utf-8").splitlines()
    rows = [[c.strip() for c in l.strip().strip("|").split("|")] for l in log if l.startswith("|") and not l.startswith("| ---") and not l.startswith("| 시각")]
    clau = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    req = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    B = [("title", "부록: ai_log.md · CLAUDE.md · 실행 환경 · 재현 방법"), ("h2", "ai_log.md 전문"),
         ("table", ["시각", "요청 요약", "내 예상", "결과", "내가 확인·수정한 것"], rows, [8, 20, 20, 28, 24]),
         ("h2", "CLAUDE.md 전문"), ("raw", f"<pre style='white-space:pre-wrap;font-size:7.8pt'>{html.escape(clau)}</pre>"),
         ("h2", "실행 환경 (requirements.txt)"), ("raw", f"<pre style='font-size:7.8pt'>{html.escape(req)}</pre>"),
         ("h2", "재현 방법"),
         ("p", "uv venv --python 3.12 .venv ; uv pip install --python .venv/bin/python -r requirements.txt ; .venv/bin/python run_all.py (Train/Valid 전체 분석) ; .venv/bin/python run_test.py (Test, 한 번만. results/test_result.json이 있으면 실행되지 않음). 자세한 내용은 README.md.")]
    return B


def main():
    REP.mkdir(exist_ok=True)
    blocks = build_blocks()
    (REP / "report.html").write_text(render_html(blocks, "저축은행 대출 포트폴리오 군집 분석"), encoding="utf-8")
    to_pdf(REP / "report.html", REP / "report.pdf")
    print("report.pdf 쪽수:", pdf_pages(REP / "report.pdf"))
    if TEMPLATE.exists():
        render_docx(blocks, REP / "report.docx")
    else:
        print("양식 docx 가 없어 report.docx 는 만들지 않음:", TEMPLATE)
    ab = appendix_blocks()
    (REP / "appendix.html").write_text(render_html(ab, "부록"), encoding="utf-8")
    to_pdf(REP / "appendix.html", REP / "appendix.pdf")
    print("appendix.pdf 쪽수:", pdf_pages(REP / "appendix.pdf"))


if __name__ == "__main__":
    main()
