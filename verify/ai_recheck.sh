#!/bin/sh
# 보고서 6장의 숫자 3개를 파이썬이 아닌 sqlite3(SQL)로 다시 계산한다. 원본 CSV(cp949)와 results/final_assignments.csv 만 읽는다.
# 이 확인은 AI(Claude)가 수행했고, 담당 선생님이 AI가 확인해도 된다고 허락했다. 학생이 손으로 한 확인이 아니다.
# (2025Q3 이전 파일에는 점포수 열이 없어 가져오기 경고가 나오지만 쓰지 않는 열이라 무시한다)
# 사용: sh verify/ai_recheck.sh   (프로젝트 루트에서)
set -e
T=$(mktemp -d); DB="$T/c.db"
for f in data/raw/2023*.csv data/raw/2024*.csv data/raw/2025*.csv; do
  q=$(basename "$f" .csv); y=${q%????}; m=${q#????}; m=${m%??}; qq="${y}Q$(( (10#$m + 2) / 3 ))"
  iconv -f cp949 -t utf-8 "$f" | tail -n +2 | sed "s/^/$qq,/" > "$T/$q.csv"
done
cat "$T"/2*.csv > "$T/all.csv"
sqlite3 "$DB" 2>/dev/null <<SQL
.mode csv
CREATE TABLE r(q,bank,region,assets,corp,sec,cred,oth,ni,bis,od,npl,br);
.import $T/all.csv r
CREATE TABLE a(bank,quarter,split,cluster,cluster_name);
.import --skip 1 results/final_assignments.csv a
.headers off
.mode list
SELECT '① SBI 2025Q4 HHI = ' || printf('%.6f', (corp*corp+sec*sec+cred*cred+oth*oth)*1.0/((corp+sec+cred+oth)*(corp+sec+cred+oth)))
  FROM r WHERE bank='SBI' AND q='2025Q4';
SELECT '② 기업대출 중심형 Train 행 = ' || COUNT(*) || ', 은행 = ' || COUNT(DISTINCT bank) FROM a WHERE split='train' AND cluster_name='기업대출 중심형';
-- ③ 은행별(Train+Valid 12분기) 중앙값 -> 평균순위 -> 피어슨(=Spearman). 대출 합이 0인 은행(대원)은 제외
CREATE TABLE v AS SELECT bank, q, (corp*corp+sec*sec+cred*cred+oth*oth)*1.0/((corp+sec+cred+oth)*(corp+sec+cred+oth)) AS hhi, CAST(npl AS REAL) AS npl
  FROM r WHERE (corp+sec+cred+oth)>0;
CREATE TABLE m AS
 SELECT bank,
  (SELECT AVG(h) FROM (SELECT hhi h, ROW_NUMBER() OVER (ORDER BY hhi) rn, COUNT(*) OVER () n FROM v v2 WHERE v2.bank=v.bank) WHERE rn IN ((n+1)/2,(n+2)/2)) AS mh,
  (SELECT AVG(h) FROM (SELECT npl h, ROW_NUMBER() OVER (ORDER BY npl) rn, COUNT(*) OVER () n FROM v v2 WHERE v2.bank=v.bank) WHERE rn IN ((n+1)/2,(n+2)/2)) AS mn
 FROM v GROUP BY bank;
CREATE TABLE k AS SELECT a.bank,
  (SELECT COUNT(*) FROM m b WHERE b.mh<a.mh) + (SELECT COUNT(*) FROM m b WHERE b.mh=a.mh)/2.0 + 0.5 AS rh,
  (SELECT COUNT(*) FROM m b WHERE b.mn<a.mn) + (SELECT COUNT(*) FROM m b WHERE b.mn=a.mn)/2.0 + 0.5 AS rn FROM m a;
SELECT '③ 은행 수 = ' || COUNT(*) || ', Spearman(HHI, 고정이하여신비율) = ' || printf('%.4f',
  (AVG(rh*rn)-AVG(rh)*AVG(rn)) / sqrt((AVG(rh*rh)-AVG(rh)*AVG(rh))*(AVG(rn*rn)-AVG(rn)*AVG(rn)))) FROM k;
SQL
rm -rf "$T"
