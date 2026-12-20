# 국내 저축은행 대출 포트폴리오 구조·집중도 및 위험 특성 분석 (군집)

인공지능 모델링 2학기 프로젝트(유형 B. 군집). 예금보험공사 분기 경영지표(2023Q1~2026Q2, 저축은행 78곳)로 대출 포트폴리오(기업·가계담보·가계신용·기타 비중)를 군집화하고, 군집·집중도(HHI)와 건전성 지표(연체율, 고정이하여신비율, BIS)의 관계를 탐색한다. 미래 부실 예측은 하지 않는다.

## 재현 방법
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python run_all.py      # Train/Valid 전체 분석 -> results/*.csv, *.png
.venv/bin/python run_test.py     # Test 평가(프로젝트에서 한 번만) -> results/test_result.json
.venv/bin/python -m src.report   # 보고서(report/report.pdf 등) 생성. report.docx 는 제출 양식 파일이 ~/Downloads 에 있을 때만 만든다
```
- `run_test.py` 는 `results/test_result.json` 이 있으면 실행되지 않는다(Test 는 한 번만). 다시 보려면 그 파일과 test_* 결과를 지우고 처음부터 실행한다.
- 같은 환경에서 `run_all.py` 를 다시 돌리면 `results/*.csv` 가 바이트 단위로 같다(`verify/v2_check.py`, `verify/v3_check.py`).
- 필요한 도구: uv, Python 3.12, Google Chrome(보고서 PDF 변환, 헤드리스).

## 구성
| 경로 | 내용 |
| --- | --- |
| `CLAUDE.md`, `ai_log.md` | 작업 규칙, AI 활용·예상·확인 기록 |
| `data/raw/` | 공공데이터포털 원본 CSV 14개(CP949)와 `MANIFEST.csv`(sha256, 다운로드 날짜) |
| `data/processed/` | `panel.csv`(합친 패널), `features.csv`(비중·HHI), `bank_id_map.csv` |
| `src/` | `load`(병합) `features`(비중·HHI) `split`(시간 분할) `transforms`(Train 기준 변환) `cluster`(모델·평가) `exp_*`(실험) `final_model` `risk_analysis` `report` |
| `run_all.py`, `run_test.py` | 전체 분석, Test 1회 평가 |
| `tests/`, `verify/` | 누수 테스트, 독립 검증(V1~V3, 숫자 3개 재계산) |
| `results/` | 순위표(`cluster_scoreboard.csv`), 프로필, 상관, 그래프, Test 결과 |
| `report/` | 보고서 HTML·PDF·docx, 부록 |

## 분석 설계 요약
- 입력: 대출 4개 비중(분모는 네 항목의 합. 원본에 전체 대출 열이 없어 전체 대출과의 일치는 검증하지 못함). 건전성 지표는 입력에 쓰지 않음.
- 분할(시간 순): Train 2023Q1~2025Q2, Valid 2025Q3~Q4, Test 2026Q1~Q2. 스케일러·군집은 Train에서만 학습.
- 비교: 스케일링(원비중/표준화/CLR) x 알고리즘(K-Means/Ward/GMM) x k=2~8, 최종은 표준화 + K-Means k=3.
- 제외: 대원(대출 4항목이 14분기 모두 0).

## 데이터 출처·한계
- 예금보험공사, 저축은행업권 주요 경영지표 현황, 공공데이터포털 15120292 (이용허락범위 제한 없음). 원천은 사후 수정될 수 있어 다운로드 날짜를 `MANIFEST.csv` 에 기록.
- 14분기로 짧고, 같은 은행이 반복 관측되며, 차주·담보 정보가 없어 상관을 인과로 해석하지 않는다.
