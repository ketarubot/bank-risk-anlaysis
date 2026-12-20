"""V3 검증: README 의 재현 명령을 새 폴더·새 가상환경에서 그대로 실행해 results 가 커밋된 것과 같은지 확인한다.
(run_all.py -> run_test.py, 보고서 점검은 verify/check_report.py) 사용: .venv/bin/python verify/v3_check.py [임시폴더 상위경로]"""
import hashlib, json, os, shutil, subprocess, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
lines = ["# V3 검증 결과 (README 재현 절차 그대로)", ""]; ok = True


def rep(name, passed, detail=""):
    global ok
    ok &= bool(passed); lines.append(f"- [{'통과' if passed else '실패'}] {name} {detail}")


def sh(cmd, cwd):
    return subprocess.run(cmd, cwd=cwd, shell=True, capture_output=True, text=True)


tmp = tempfile.mkdtemp(prefix="v3_", dir=sys.argv[1] if len(sys.argv) > 1 else None)
dst = os.path.join(tmp, "repo")
shutil.copytree(ROOT, dst, ignore=shutil.ignore_patterns(".venv", ".git", "__pycache__", "report"))
shutil.rmtree(os.path.join(dst, "results")); os.makedirs(os.path.join(dst, "results"))
shutil.rmtree(os.path.join(dst, "data", "processed"))

for name, cmd in [("uv venv --python 3.12", "uv venv --python 3.12 .venv"),
                  ("requirements.txt 설치", "uv pip install --python .venv/bin/python -r requirements.txt"),
                  ("run_all.py", ".venv/bin/python run_all.py"),
                  ("run_test.py (처음 한 번)", ".venv/bin/python run_test.py"),
                  ]:
    r = sh(cmd, dst); rep(f"새 폴더에서 `{cmd}` 성공", r.returncode == 0, "" if r.returncode == 0 else r.stderr[-300:])
r = sh(".venv/bin/python run_test.py", dst)
rep("run_test.py 를 다시 실행하면 잠금으로 거부됨", r.returncode != 0 and "한 번만" in (r.stderr + r.stdout))

def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
diffs, n = [], 0
for fn in sorted(os.listdir(os.path.join(ROOT, "results"))):
    if not fn.endswith(".csv") or fn in ("data_validation.csv",):
        continue
    n += 1; o = os.path.join(dst, "results", fn)
    if not os.path.exists(o) or sha(o) != sha(os.path.join(ROOT, "results", fn)):
        diffs.append(fn)
rep(f"results CSV {n}개(Test 결과 포함)가 커밋된 파일과 바이트 단위로 동일", not diffs, f"(다른 파일 {diffs})")
dv = sha(os.path.join(dst, "results", "data_validation.csv")) == sha(os.path.join(ROOT, "results", "data_validation.csv"))
rep("data_validation.csv 동일", dv)
a = json.load(open(os.path.join(ROOT, "results", "test_result.json"), encoding="utf-8")); b = json.load(open(os.path.join(dst, "results", "test_result.json"), encoding="utf-8"))
for k in ("run_at", "git_head"): a.pop(k), b.pop(k)
rep("test_result.json (실행 시각·커밋 해시 제외) 동일", a == b)
for q in ("data/processed/panel.csv", "data/processed/features.csv", "data/processed/bank_id_map.csv"):
    rep(f"{q} 동일", sha(os.path.join(dst, q)) == sha(os.path.join(ROOT, q)))
open(os.path.join(ROOT, "verify", "v3_result.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines)); sys.exit(0 if ok else 1)
