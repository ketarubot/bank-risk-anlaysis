"""data/raw/*.csv 의 출처·행 수·sha256 을 MANIFEST.csv 로 기록한다.
다운로드 날짜는 파일 수정 시각(브라우저 저장 시각) 기준이며, 원본 파일은 수정하지 않는다."""
import csv, hashlib, datetime
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
SRC = "https://www.data.go.kr/data/15120292/fileData.do"  # 예금보험공사 저축은행업권 주요 경영지표 현황

rows = []
for p in sorted(RAW.glob("2*.csv")):
    b = p.read_bytes()
    n_lines = len(b.decode("cp949").splitlines())
    rows.append({
        "file": p.name,
        "as_of": p.stem,
        "data_rows": n_lines - 1,
        "bytes": len(b),
        "sha256": hashlib.sha256(b).hexdigest(),
        "downloaded": datetime.datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d"),
        "encoding": "cp949",
        "source": SRC,
    })
with open(RAW / "MANIFEST.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
print(len(rows), "files")
