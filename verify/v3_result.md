# V3 검증 결과 (README 재현 절차 그대로)

- [통과] 새 폴더에서 `uv venv --python 3.12 .venv` 성공 
- [통과] 새 폴더에서 `uv pip install --python .venv/bin/python -r requirements.txt` 성공 
- [통과] 새 폴더에서 `.venv/bin/python run_all.py` 성공 
- [통과] 새 폴더에서 `.venv/bin/python run_test.py` 성공 
- [통과] run_test.py 를 다시 실행하면 잠금으로 거부됨 
- [통과] results CSV 12개(Test 결과 포함)가 커밋된 파일과 바이트 단위로 동일 (다른 파일 [])
- [통과] data_validation.csv 동일 
- [통과] test_result.json (실행 시각·커밋 해시 제외) 동일 
- [통과] data/processed/panel.csv 동일 
- [통과] data/processed/features.csv 동일 
- [통과] data/processed/bank_id_map.csv 동일 
