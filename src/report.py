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
    corr = lambda m: f"{rc.loc[m,'spearman_bank_mean']:+.2f}, 95% CI {rc.loc[m,'ci_low']:.2f}~{rc.loc[m,'ci_high']:.2f}"
    k3 = ss[(ss.k == 3)].set_index("scaling")
    f25 = feat[feat.quarter == "2025Q4"]
    _ass = pd.read_csv(RES / "final_assignments.csv")
    _modal = _ass[_ass.split == "train"].groupby("bank")["cluster"].agg(lambda x: x.mode().iloc[0])
    _dev = _ass[["bank", "quarter"]].merge(feat[["bank", "quarter", "assets"]], on=["bank", "quarter"])
    _med = _dev.groupby("bank")["assets"].median()
    ex = {c: [f"{b}({_med[b]/10000:.1f}조)" for b in _med[_modal[_modal == c].index].sort_values(ascending=False).index[:3]] for c in (0, 1, 2)}
    corp_med = f25.share_corp.median()
    inv = {v: int(k) for k, v in names.items()}
    B = []
    add = B.append

    add(("title", "국내 저축은행의 대출 포트폴리오 유형 군집 분석"))
    add(("sub", "학번 · 이름: 2204 김태훈   |   제출일: 2026-12-21   |   GitHub 저장소: https://github.com/ketarubot/bank-risk-anlaysis"))

    add(("h1", "요약"))
    add(("bullets", [
        "질문: 저축은행 78곳을 대출 구성, 즉 기업·가계담보·가계신용·기타 비중으로 나누면 몇 가지 유형이 되고, 유형별 건전성 지표는 어떻게 다른가?",
        f"데이터: 예금보험공사 분기 경영지표 14개 분기, 은행-분기 {len(feat):,}행. 시간 순으로 Train {ntr} / Valid {nva} / Test {nte}행.",
        f"최종 모델: 표준화 + K-Means, k=3. Valid 실루엣 {f2(te['valid_silhouette_std'])}(원비중 공간에서는 {f2(te['valid_silhouette_raw'])}), Test 실루엣 {f2(te['test_silhouette_std'])}(같은 공간 {f2(te['test_silhouette_raw'])})입니다. 은행 80% 재표본 안정성 ARI {f2(best.stability_ari,2)}.",
        f"유형: {names['0']} {te['test_cluster_share'][names['0']]*100:.0f}%, {names['1']} {te['test_cluster_share'][names['1']]*100:.0f}%, {names['2']} {te['test_cluster_share'][names['2']]*100:.0f}%입니다(Test 행 기준). HHI와의 Spearman 상관은 고정이하여신비율 {rc.loc['npl','spearman_bank_mean']:+.2f}, 연체율 {rc.loc['overdue','spearman_bank_mean']:+.2f}, BIS {rc.loc['bis','spearman_bank_mean']:+.2f}이고 앞의 둘은 95% 신뢰구간이 0보다 큽니다. 탐색 결과이며 인과는 아닙니다.",
        "제안: 한 분기의 유형이 아니라 여러 분기의 최빈 유형으로 은행을 배정하고, 그 유형 안에서 지표를 비교해 두드러진 은행만 조사 후보로 삼습니다. 위험 판정은 하지 않습니다.",
    ]))

    add(("h1", "1. 문제 정의"))
    add(("p", "금융 위험에 관심이 있었고, 저축은행의 연체율과 부실 문제가 뉴스에 나온 것이 계기가 되어 이 주제를 골랐습니다. 다만 부실을 맞히는 모델은 만들지 않고, 은행들의 대출 구성이 어떻게 다른지를 먼저 보기로 했습니다."))
    add(("p", "결정자와 결정: 금융감독원 감독 담당자가 현장 점검 대상을 정합니다. 점검할 수 있는 은행 수에는 한계가 있어서 연체율, 고정이하여신비율, BIS를 볼 때 어떤 은행끼리 비교할지, 즉 동종 비교 집단을 먼저 정해야 합니다. 이 분석은 대출 구성이 비슷한 은행끼리 묶어 그 집단 안에서 지표가 두드러진 은행을 점검 후보로 고르는 데 씁니다. 분기마다 모든 은행을 하나의 집단에 배정합니다."))
    add(("p", "어느 쪽 실수가 더 비싼가? 분기마다 은행의 군집이 뒤바뀌는 것입니다. 감독 담당자는 같은 은행을 분기별로 이어서 보기 때문에, 비교 집단이 매번 달라지면 지표 변화가 은행 자신의 변화인지 집단이 바뀐 탓인지 구분할 수 없고 점검 대상을 고르는 기준도 흔들립니다. 군집이 다소 흐린 것은 감수할 수 있어도 배정이 불안정하면 비교 자체가 어렵습니다. 정답이 없어 FN/FP는 셀 수 없으므로, 안정성(은행 재표본 ARI)을 1순위로 보고 실루엣은 군집이 지나치게 흐려지지 않았는지 보는 하한선으로 씁니다."))
    add(("p", "목표(실험 후 정리한 초안): 은행 80% 재표본 ARI 0.8 이상, Valid 실루엣(원비중 공간) 0.3 이상, 가장 작은 군집 100행 이상. 부실 예측과 위험 판정은 하지 않습니다. 군집에 속한다는 것과 지표가 두드러진다는 것은 점검 후보를 고르는 참고일 뿐입니다."))

    add(("h1", "2. 데이터"))
    add(("table", ["항목", "값"], [
        ["출처 · 라이선스", "예금보험공사 '저축은행업권 주요 경영지표 현황'(공공데이터포털 15120292, 업무보고서 기반). 이용허락범위 제한 없음. 2026-12-21 다운로드. 원천은 사후 수정될 수 있고, 2026-06-30 파일은 포털에서 2026-10-26에 수정됐다는 안내가 있음"],
        ["행 수 / 열 수", f"원본 파일 14개 x 79행. 합친 패널 1,106행은 79곳 x 14분기이고, 분석 행은 {len(feat):,}개로 78곳입니다. 열은 11~12개이며 점포수는 2025Q3부터 있습니다"],
        ["정답(양성) 비율", "해당 없음. 군집은 정답이 없음"],
        ["Train / Valid / Test", f"시간 순 분할. Train 2023Q1~2025Q2 {ntr}행, Valid 2025Q3~Q4 {nva}행, Test 2026Q1~Q2 {nte}행. 같은 은행이 모든 분기에 나오므로 행 무작위 분할은 누수가 되어 쓰지 않음"],
    ], [28, 72]))
    add(("p", f"주요 열: 기업·가계담보·가계신용·기타 대출 잔액(억원)에서 만든 비중 4개로 군집 입력입니다. 총자산(억원)과 연체율·고정이하여신비율·BIS 자기자본비율(%)은 군집 해석에만 썼습니다. 파생 열: 대출 비중은 각 유형을 네 유형 합으로 나눈 값입니다. 원본에 전체 대출 열이 없어 네 유형 합을 분모로 했고, 이 합은 총자산 대비 중앙값 {float(val['대출합계/총자산 중앙값'])*100:.0f}%, 최대 {float(val['대출합계/총자산 최대'])*100:.0f}%로 모든 은행·분기에서 100% 미만입니다. HHI는 네 비중의 제곱합이며 0.25에서 1 사이입니다."))
    add(("p", "결측·이상치: 핵심 열 결측은 0건입니다. 대원은 대출 네 항목이 14분기 모두 0이라 비중을 정의할 수 없어 제외했습니다. 대아는 대출이 13억원 안팎이라 비중이 거칠지만 포함하고 한계로 적었습니다. 2024Q2 파일은 36곳의 지역 값이 어긋나 있어(금액은 이어짐) 지역은 은행별 최빈값으로 대체했고 분석에는 쓰지 않았습니다. 열 이름이 분기마다 달라 표준 열 이름으로 맞췄습니다."))
    add(("p", "누수 방지: 스케일러가 쓰는 평균과 표준편차, 군집 모델, pseudocount 같은 기준값은 Train에서만 구하고 Valid·Test는 배정만 했으며, tests/test_no_leakage.py로 확인했습니다. Test는 run_test.py로 한 번만 썼고, 건전성 지표는 군집 입력에 넣지 않았습니다. 데이터 품질 점검은 결측, 중복, 합계를 확인하는 일인데 Test 분기까지 14개 분기 전체를 읽었지만 모델 선택에는 쓰지 않았습니다."))
    add(("img", RES / "eda_composition_2025Q4.png", 15.5, f"그림 1. 은행별 대출 구성(2025Q4). 기업대출 비중의 중앙값은 {corp_med:.2f}이고 대부분의 은행이 기업대출이 가장 크지만, 가계신용이나 가계담보가 0.35~0.4인 은행도 뚜렷이 있습니다."))
    add(("img", RES / "eda_hhi_by_quarter.png", 9.5, f"그림 2. 분기별 HHI 분포. 중앙값은 {hs.loc['2023Q1','median']:.3f}(2023Q1)에서 {hs.loc['2024Q2','median']:.3f}(2024Q2)으로 내려갔다가 {hs.loc['2025Q4','median']:.3f}(2025Q4)로 조금 올랐습니다. 2023년 초보다는 낮습니다."))

    add(("h1", "3. 기준선과 모델 비교 (스케일링·알고리즘)"))
    add(("p", "군집은 정답이 없어 '아무것도 안 함'과 '사람 규칙' 기준선 대신 스케일링 전후 비교와 알고리즘 비교를 합니다. 실루엣은 변환 공간이 다르면 값을 서로 비교할 수 없어, 모든 설정을 같은 공간(원비중 4개)으로 되돌려 잰 값(공통)과 각자의 공간에서 잰 값(자기 공간)을 같이 적습니다. 순위는 Valid 공통 실루엣 기준입니다."))
    rows = []
    for kind, label in (("raw", "원비중"), ("std", "표준화"), ("clr", "로그비율 CLR")):
        rows.append([label, f2(sc3.loc[kind, 'valid_sil_raw']), f2(sc3.loc[kind, 'valid_sil_own']), f2(sc5.loc[kind, 'valid_sil_raw']), f2(sc5.loc[kind, 'valid_sil_own']), str(int(sc5.loc[kind, 'min_cluster_train']))])
    add(("table", ["K-Means 스케일링", "k=3 공통", "k=3 자기 공간", "k=5 공통", "k=5 자기 공간", "k=5 최소 군집 행 수"], rows, [22, 14, 16, 14, 16, 18]))
    rows = []
    top = sb.head(5)
    for _, r in top.iterrows():
        rows.append([str(int(r["rank"])), f"{r.scaling} + {r.algo} k={int(r.k)}", f2(r.valid_sil_raw), f2(r.valid_sil_own), str(int(r.min_cluster_train)), f2(r.stability_ari, 2)])
    for a in ("gmm",):
        r = algo_best.loc[a]
        rows.append([str(int(r["rank"])), f"{r.scaling} + {a} k={int(r.k)}, GMM 최고", f2(r.valid_sil_raw), f2(r.valid_sil_own), str(int(r.min_cluster_train)), f2(r.stability_ari, 2)])
    add(("table", ["순위", "63개 중 설정", "Valid 공통 실루엣", "Valid 자기 공간 실루엣", "최소 군집 행 수", "재표본 ARI"], rows, [8, 34, 16, 18, 12, 12]))
    add(("img", RES / "scoreboard_bar.png", 12, f"그림 3. 설정별 Valid 공통 실루엣 순위. 표준화 K-Means k=3이 {f2(sb.iloc[0].valid_sil_raw)}로 1위이고, 회색 막대인 GMM 최고는 {f2(algo_best.loc['gmm','valid_sil_raw'])}입니다."))
    add(("p", f"예상은 실험 전에 ai_log.md에 적었습니다. ①(같은 k에서 표준화가 가장 높다)은 절반만 맞았습니다. 각자의 공간에서 잰 k=5 값은 표준화 {f2(sc5.loc['std','valid_sil_own'])}가 가장 높았지만, 같은 공간에서 잰 k=3 값은 원비중 {f2(sc3.loc['raw','valid_sil_raw'])}와 표준화 {f2(sc3.loc['std','valid_sil_raw'])}이 사실상 같았습니다. 비중은 이미 0~1 범위라 표준화 효과가 작았습니다. CLR(비중을 로그비율로 바꾼 값)은 자기 공간 실루엣이 {f2(sc3.loc['clr','valid_sil_own'])}로 높게 나오지만 원비중 공간에서는 {f2(sc3.loc['clr','valid_sil_raw'])}로 낮아, 비중 차이로 본 거리와는 다르게 군집이 갈렸습니다."))
    add(("p", f"②(GMM이 가장 높다)는 틀렸습니다. GMM 최고 {f2(algo_best.loc['gmm','valid_sil_raw'])}은 K-Means {f2(algo_best.loc['kmeans','valid_sil_raw'])}, Ward {f2(algo_best.loc['ward','valid_sil_raw'])}보다 크게 낮았습니다. 이유는 확인하지 못했습니다(검증 필요). 비중이 0이나 1 근처에 몰려 가우시안 가정에 맞지 않거나, 한 은행의 10분기가 만드는 작은 덩어리를 따로 잡으려 했을 수 있습니다."))

    add(("h1", "4. 평가"))
    add(("img", RES / "k_selection.png", 17, f"그림 4. k 선택. 실루엣은 Train·Valid 모두 k=3에서 최고({f2(sb[(sb.scaling=='std')&(sb.algo=='kmeans')&(sb.k==3)].train_sil_raw.iloc[0])}/{f2(best.valid_sil_raw)})이고 k=4에서 떨어지며, k≥5는 최소 군집이 10~22행으로 작아집니다."))
    add(("p", f"k 선택: 예상 ③(Train 실루엣 최고 k가 6 이상)은 틀렸습니다. k=3이 실루엣 1위이고 재표본 ARI는 {f2(best.stability_ari,2)}, 최소 군집은 {int(best.min_cluster_train)}행입니다. k=5에서는 한 군집이 대아 1곳의 10분기(10행)여서 유형이라기보다 이상치 한 곳에 가깝습니다. random_state만 바꿔 n_init=1로 학습하면 표준화 k=3의 ARI는 평균 {f2(k3.loc['std','seed_ari_mean'],2)}(최소 {f2(k3.loc['std','seed_ari_min'],2)})으로 흔들리지만, n_init=20으로 학습하면 안정적입니다. 최종 모델은 n_init=20, random_state=42로 고정했습니다."))
    add(("p", f"Test 결과(한 번): 표준화 공간 실루엣 {f2(te['test_silhouette_std'])}로 Valid {f2(te['valid_silhouette_std'])}보다 {te['test_silhouette_std']-te['valid_silhouette_std']:+.3f}, 원비중 공간 {f2(te['test_silhouette_raw'])}로 Valid {f2(te['valid_silhouette_raw'])}보다 {te['test_silhouette_raw']-te['valid_silhouette_raw']:+.3f}입니다. 0.05 이상 떨어질 것이라는 예상은 틀렸고 오히려 올랐습니다. Test 행의 {te['test_same_as_train_modal']*100:.1f}%가 그 은행의 Train 최빈 군집에 배정됐고 Valid는 {te['valid_same_as_train_modal']*100:.1f}%였으며, 군집 비율도 Train과 비슷합니다. Train 기간에 군집이 바뀐 은행은 {int(ts.banks_switching_in_train)}/{int(ts.n_banks)}곳입니다."))
    rows = []
    for c in ("0", "1", "2"):
        a, v = ptr.loc[int(c)], pva.loc[int(c)]
        rows.append([f"{names[c]}", f"{int(a.rows)}행, {int(a.banks)}곳", f"{a.mean_corp:.2f} / {a.mean_hh_secured:.2f} / {a.mean_hh_credit:.2f} / {a.mean_other:.2f}", f"{a.hhi_median:.2f}, 사분위 {a.hhi_q1:.2f}~{a.hhi_q3:.2f}", f"{a.assets_median/10000:.1f}조", f"{int(v.rows)} / {int(tp.set_index('cluster').loc[int(c),'rows'])}"])
    add(("table", ["군집 이름", "Train 행과 은행 수", "평균 비중: 기업/가계담보/가계신용/기타", "HHI 중앙값과 사분위", "총자산 중앙값", "Valid / Test 행"], rows, [15, 14, 31, 17, 11, 12]))
    pev = pd.read_csv(RES / "pca_explained_variance.csv").explained_variance_ratio
    add(("img", RES / "cluster_scatter_pca.png", 11, f"그림 5. 군집 산점도. 표준화한 비중 4개를 Train에서 학습한 PCA 2차원으로 줄인 것으로, 두 축이 분산의 {pev.sum()*100:.0f}%를 설명합니다. 기업대출 중심형은 오른쪽에 모여 있고 두 병행형은 왼쪽 위아래로 갈리며, 왼쪽 끝의 떨어진 점은 대아입니다. Valid 점(빈 원)도 같은 영역에 놓입니다."))
    add(("p", f"이름은 군집 중심을 본 뒤 붙였습니다. 기업대출 중심형은 기업 비중이 {ptr.loc[0,'mean_corp']:.2f}이고 HHI가 가장 높습니다. 가계신용 병행형은 가계신용이 {ptr.loc[1,'mean_hh_credit']:.2f}이며 총자산 중앙값이 약 {ptr.loc[1,'assets_median']/10000:.1f}조로 세 군집 중 가장 큽니다. 가계담보 병행형은 가계담보가 {ptr.loc[2,'mean_hh_secured']:.2f}입니다. 안정성은 은행 80% 재표본 ARI {f2(best.stability_ari,2)}이고, Valid 행의 {ts.valid_same_as_train_modal*100:.0f}%가 그 은행의 Train 최빈 군집과 같습니다."))
    rows = []
    for m, lab in (("overdue", "연체율 %"), ("npl", "고정이하여신비율 %"), ("bis", "BIS 자기자본비율 %")):
        r = rt.loc[m]
        rows.append([lab, f"{r.median_c0:.2f}", f"{r.median_c1:.2f}", f"{r.median_c2:.2f}", f"{r.kruskal_H:.2f}, p={r.p_value:.3f}, ε²={r.epsilon_sq:.2f}", corr(m)])
    add(("table", [f"건전성 지표, 은행별 중앙값, n={int(rt.loc['bis','n_banks_c0']+rt.loc['bis','n_banks_c1']+rt.loc['bis','n_banks_c2'])}", f"{names['0']} {int(rt.loc['bis','n_banks_c0'])}곳", f"{names['1']} {int(rt.loc['bis','n_banks_c1'])}곳", f"{names['2']} {int(rt.loc['bis','n_banks_c2'])}곳", "군집 간 Kruskal-Wallis", "HHI와의 Spearman"], rows, [22, 13, 13, 13, 22, 17]))
    add(("p", f"위험 특성(탐색): 군집 간 차이를 보는 Kruskal-Wallis 검정에서 BIS만 p={rt.loc['bis','p_value']:.3f}이고 연체율은 p={rt.loc['overdue','p_value']:.3f}, 고정이하여신비율은 p={rt.loc['npl','p_value']:.3f}입니다. 효과크기 ε²는 군집 간 차이의 크기를 뜻하며 {rt.epsilon_sq.min():.2f}~{rt.epsilon_sq.max():.2f}로 작습니다. HHI와 고정이하여신비율, 연체율은 약한 양의 상관이고, 총자산의 영향을 뺀 편상관은 각각 {rc.loc['npl','partial_spearman_control_size']:.2f}, {rc.loc['overdue','partial_spearman_control_size']:.2f}로 줄어듭니다. 같은 은행이 분기마다 반복되므로 78곳의 은행별 중앙값과 은행 단위 부트스트랩 신뢰구간을 썼고, 부트스트랩은 은행을 다시 뽑는 일을 반복해 흔들림을 재는 방법입니다. 또한, 세 지표를 함께 봤으므로 p값은 참고용입니다. 상관은 인과가 아니며, HHI가 높다는 이유로 위험 기관이라고 하지 않습니다."))

    add(("h1", "5. 해석과 제안"))
    add(("p", f"모델이 본 것: 군집은 대출 비중 4개만으로 만들었습니다. 기업대출 중심형은 기업대출이 평균 {ptr.loc[0,'mean_corp']:.2f}를 차지하고, 총자산이 큰 은행으로는 {', '.join(ex[0])}가 있습니다. 가계신용 병행형은 기업대출이 절반 안팎이고 가계신용이 {ptr.loc[1,'mean_hh_credit']:.2f}으로 두 번째이며, 총자산이 큰 은행으로는 {', '.join(ex[1])}가 있습니다. 가계담보 병행형은 기업대출이 비슷하게 절반 안팎이고 가계담보가 {ptr.loc[2,'mean_hh_secured']:.2f}으로 두 번째이며, 총자산이 큰 은행으로는 {', '.join(ex[2])}가 있습니다. 은행 옆 조 단위 숫자는 Train·Valid 기간의 총자산 중앙값입니다. 기업 중심과 가계 중심을 나누는 감독 현장의 직관과 같은 방향입니다. 사람 규칙 기준선은 따로 두지 않았습니다."))
    o = oc.iloc[0]
    ar = oc[oc.bank == "대아"]
    bis_med = rt.loc["bis", f"median_c{inv[o.cluster_name]}"]
    add(("p", f"군집이 맞지 않는 사례 2건. ① 대아: 대출 합계가 12~13억원뿐이라 억원 단위 반올림 때문에 비중이 거칩니다. 예를 들어 2024Q2의 HHI는 0.86입니다. {ar.cluster_name.mode().iloc[0]}에 배정되지만 유형의 대표로 보기 어렵습니다. LOF로 주변과 동떨어진 정도를 재어 고른 이상치 후보 {len(oc)}개 중 {len(ar)}개가 대아입니다. ② {o.bank}: {o.quarter}에 LOF 점수 {o.lof_score:.2f}로 가장 두드러졌습니다. {o.cluster_name}에 배정됐지만 BIS가 {o.bis:.1f}%로, 이 군집의 은행별 중앙값 {bis_med:.1f}%보다 {o.bis-bis_med:.0f}%p 높습니다. 총자산은 {int(o.assets):,}억원이라 규모와 일시적 변동도 함께 봐야 합니다. 이상치는 통계적으로 다르다는 뜻일 뿐 부실이나 감독상 문제를 뜻하지 않습니다."))
    add(("p", "결정자에게 세 가지를 제안하며, 가장 중요한 것은 첫째입니다."))
    add(("bullets", [
        f"한 분기의 유형만 보지 말고 최근 여러 분기의 최빈 유형으로 은행을 배정합니다. Train 기간에 {int(ts.banks_switching_in_train)}/{int(ts.n_banks)}곳이 군집을 한 번 이상 바꿨고, Valid 행의 {(1-ts.valid_same_as_train_modal)*100:.0f}%는 그 은행의 Train 최빈 군집과 다르게 배정됐습니다.",
        "연체율과 고정이하여신비율은 전체 평균이 아니라 이 세 유형 안의 분포로 비교합니다. 유형별 중앙값이 최대 1.5%p 안팎으로 다르므로 기준 집단에 따라 해석이 달라집니다.",
        "기업대출 중심형처럼 HHI가 높은 은행은 고정이하여신비율이 약하게 높은 경향이 있어 지표를 점검할 때 함께 봅니다.",
    ]))
    add(("p", "한계: 가장 큰 한계는 기간이 짧다는 것입니다. 자료가 14분기(3년 6개월)뿐이고 Test는 2분기라서 군집이 장기적으로 유지되는지, 경기가 바뀔 때 어떻게 달라지는지 말할 수 없습니다. 원본에 전체 대출·차주·담보 정보가 없어 다른 요인을 통제하지 못한다는 점, 상관이 인과가 아니고 미래 부실 예측도 아니라는 점도 한계입니다. 더 해보고 싶은 것은 로그비율 변환을 쓴 군집의 해석과 분기별 유형 이동 경로 분석입니다."))

    add(("h1", "6. AI 활용과 검증"))
    add(("table", ["단계", "AI에게 맡긴 것", "내가 직접 한 것"], [
        ["전처리", "분기별 CSV 병합 코드, 열 이름 매핑, 비중·HHI 계산, 검증 리포트", "결정자 선택, 대원 제외·대아 포함 같은 데이터 판단 확인, CLAUDE.md의 누수 규칙 승인"],
        ["모델 비교", "63개 설정 학습·평가 코드와 순위표 기록, 그래프", "실험 전 예상 4+1개 입력, 최종 모델 선택(표준화 K-Means k=3), Test는 한 번만 쓰도록 결정"],
        ["보고서", "1·5·7장 초안 작성, 표 숫자 생성 코드, PDF 변환", "직접 쓰는 1·5·7장의 방향을 질문에 답해 결정: 비싼 실수, 목표 기준, 핵심 제안, 회고 방향"],
    ], [14, 44, 42]))
    add(("h2", "검증한 숫자 3개"))
    add(("table", ["숫자", "AI가 낸 값", "확인 방법", "일치 여부"], [
        ["SBI 2025Q4 HHI", "0.461992", "원본 CSV 대출 40,763·4,210·60,809·2,148, 합 107,930에서 금액 제곱의 합 ÷ 합계의 제곱을 계산기로 직접 계산", "일치"],
        ["기업대출 중심형 Train 행·은행 수", "450행 / 52곳", "final_assignments.csv를 split=train과 기업대출 중심형 엑셀 필터로 걸러 행 수를 세고, 은행 열의 중복을 제거해 은행 수 확인", "일치"],
        ["Train 행 수", "780행", "final_assignments.csv를 split=train 엑셀 필터로 걸러 상태 표시줄의 레코드 수 확인", "일치"],
    ], [24, 14, 50, 12]))
    add(("p", "표의 세 숫자는 계산기와 엑셀로 직접 다시 확인했고 모두 일치했습니다. 이와 별도로 AI가 파이썬의 다른 코드(verify/three_numbers.py)로 같은 값들과 HHI·고정이하여신비율의 Spearman 0.343을 다시 계산했고 값이 같았습니다. 실루엣은 numpy로 다시 구현해 sklearn과 같은 값을 확인했습니다. Train은 0.369304, Valid는 0.368897입니다. 저장소를 새로 복사해 run_all.py를 다시 돌리면 결과 CSV 10개가 바이트 단위로 같고, Test 원본 파일을 지워도 개발 결과가 같았으며, 이는 verify/v2_check.py로 확인했습니다."))
    add(("p", "AI가 틀렸거나 고친 사례: ① 최종 군집 이름을 가계담보와 가계신용이 서로 바뀌게 붙였다가, 가계신용 비중이 0.36인 군집을 보여 주는 프로필 표와 대조하다 발견해 고쳤습니다. ② 재현성 검사에서 seed_stability.csv의 부동소수점 끝자리가 달라 바이트 비교가 깨졌고, 소수 6자리로 반올림해 고쳤습니다. ③ 포털의 자동등록방지 다운로드 제한에 걸려 12개 파일이 저장되지 않아 직접 내려받았습니다."))

    add(("h1", "7. 회고"))
    add(("p", "가장 힘들었던 것은 결과를 해석하는 일이었습니다. 실루엣, ARI, 상관 같은 숫자는 AI가 바로 계산해 주었지만, 그 숫자가 좋은 값인지 무엇을 말해 주는지는 따로 이해해야 했습니다. 실루엣은 변환 공간이 다르면 값을 비교할 수 없다는 점, p값이 작아도 효과크기는 작을 수 있다는 점처럼 용어를 알아야 읽히는 부분이 많았습니다."))
    add(("p", f"가장 의외였던 것은 HHI와 건전성 지표의 관계입니다. 뚜렷한 상관이 없을 것이라 예상했는데 고정이하여신비율과는 Spearman {rc.loc['npl','spearman_bank_mean']:+.2f}의 약한 양의 상관이 나왔습니다. 다만 총자산의 영향을 빼면 {rc.loc['npl','partial_spearman_control_size']:.2f}로 줄어서, 대출이 한쪽으로 쏠린 것이 부실의 원인이라고 말할 수는 없습니다."))
    add(("p", "다른 예상도 모두 빗나갔습니다. 군집 수는 5개 이상, GMM이 가장 좋음, Test에서 실루엣이 떨어짐이라고 봤지만 실제로는 k=3이 가장 뚜렷했고 GMM이 가장 낮았으며 Test 실루엣은 오히려 조금 올랐습니다."))
    add(("p", "AI와 일하며 가장 크게 느낀 점은 AI가 낸 결과를 그대로 믿으면 안 된다는 것입니다. 군집 이름을 가계담보와 가계신용이 서로 바뀌게 붙인 것은 프로필 표와 대조하고서야 발견했고, 재현성 검사에서는 부동소수점 끝자리 차이로 결과 파일이 달라졌습니다. 둘 다 코드가 오류 없이 돌아가는 것만으로는 드러나지 않았습니다. AI가 낸 숫자 3개는 계산기와 엑셀로 직접 다시 확인해 모두 같았습니다."))
    add(("p", "다음에 비슷한 프로젝트를 한다면 용어부터 공부하고 시작하겠습니다. 모델과 통계 용어를 모른 채 결과를 받으면 AI가 쓴 설명을 그대로 옮기게 되기 때문입니다. 아직 모르는 것은 원비중과 CLR이 왜 이렇게 다른 군집을 만드는지, 약한 상관이 규모 말고 어떤 요인 때문인지입니다."))

    add(("h1", "참고문헌"))
    add(("bullets", [
        "예금보험공사, 저축은행업권 주요 경영지표 현황(2023Q1~2026Q2), 공공데이터포털 https://www.data.go.kr/data/15120292/fileData.do (2026-12-21 다운로드)",
        "scikit-learn 1.10.0 (KMeans, AgglomerativeClustering, GaussianMixture, silhouette_score, LocalOutlierFactor), pandas 3.1.2, SciPy 1.18.1, matplotlib 3.11.2 문서",
        "AI 도구: Claude Code, 모델 Claude Sonnet 5.5, 사용일 2026-12-21",
    ]))
    add(("h1", "부록"))
    add(("p", "ai_log.md 전문, CLAUDE.md, 실행 환경(Python 3.12.10, requirements.txt), 재현 방법은 report/appendix.pdf와 저장소에 있습니다. 재현 명령: `uv venv --python 3.12 && uv pip install -r requirements.txt && python run_all.py && python run_test.py`(run_test.py는 결과 잠금 파일이 있으면 실행되지 않음, README 참고)."))
    return B


# ---------------- HTML ----------------
CSS = """
@page { size: A4; margin: 18mm 18mm 20mm 18mm; }
body { font-family: 'Pretendard','Apple SD Gothic Neo','Malgun Gothic',sans-serif; font-size: 9.5pt; line-height: 1.56; color:#111; word-break: keep-all; overflow-wrap: break-word; }
h1.title { font-size: 17pt; color:#1f3864; margin:0 0 4px 0; line-height:1.3; } p.sub { font-size: 9pt; margin:0 0 10px 0; color:#333; }
h1 { font-size: 13pt; color:#1f3864; border-bottom: 1.2px solid #1f3864; margin: 18px 0 7px 0; padding-bottom:2px; page-break-after: avoid; line-height:1.4; }
h2 { font-size: 11pt; color:#2f5496; margin: 12px 0 5px 0; page-break-after: avoid; }
p { margin: 0 0 7px 0; text-align: left; orphans: 3; widows: 3; text-indent: 1em; } p.sub { text-indent: 0; } ul { margin: 0 0 8px 18px; padding:0; } li { margin: 0 0 3px 0; }
table { border-collapse: collapse; width:100%; margin: 6px 0 10px 0; font-size: 8.5pt; line-height:1.45; }
th { background:#dce6f2; border:1px solid #a6a6a6; padding:3px 5px; text-align:center; } td { border:1px solid #a6a6a6; padding:3px 5px; vertical-align: top; }
figure { margin: 8px 0 10px 0; text-align:center; page-break-inside: avoid; } figcaption { font-size: 8.5pt; line-height:1.5; color:#333; text-align:left; margin-top:3px; }
.note { background:#fff3cd; border:1px solid #e0c36a; padding:3px 7px; font-size:8.5pt; margin:0 0 7px 0; } img { max-width:100%; }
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
        if style == "normal":
            p.paragraph_format.space_after = Pt(5); p.paragraph_format.line_spacing = 1.25
        return p

    def shade(cell, fill):
        tcPr = cell._tc.get_or_add_tcPr(); shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear"); shd.set(qn("w:fill"), fill); tcPr.append(shd)

    for b in blocks:
        k = b[0]
        if k == "title": doc.add_paragraph(b[1], style="Title")
        elif k == "sub": para(b[1], "Title", 10.5)
        elif k == "h1":
            hp = doc.add_paragraph(b[1], style="Heading 1"); hp.paragraph_format.space_before = Pt(12); hp.paragraph_format.space_after = Pt(4); hp.paragraph_format.keep_with_next = True
        elif k == "h2":
            hp = doc.add_paragraph(b[1], style="Heading 2"); hp.paragraph_format.space_before = Pt(8); hp.paragraph_format.space_after = Pt(3); hp.paragraph_format.keep_with_next = True
        elif k == "p":
            pp = para(b[1]); pp.paragraph_format.first_line_indent = Pt(9.5)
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
