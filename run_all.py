"""Train/Valid 분기만 사용하는 전체 분석을 순서대로 실행한다. (Test 는 run_test.py 에서 한 번만)
사용: .venv/bin/python run_all.py"""
from src import load, features, validate, explore, exp_scaling, exp_scoreboard, exp_k_selection, exp_figures, final_model, risk_analysis
from src.load import PROCESSED, load_panel, build_bank_id_map


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    p = load_panel()
    p.to_csv(PROCESSED / "panel.csv", index=False, encoding="utf-8")
    build_bank_id_map(p).to_csv(PROCESSED / "bank_id_map.csv", index=False, encoding="utf-8")
    features.build_features().to_csv(PROCESSED / "features.csv", index=False, encoding="utf-8")
    for step in (validate, explore, exp_scaling, exp_scoreboard, exp_k_selection, exp_figures, final_model, risk_analysis):
        print(f"== {step.__name__}")
        step.main()


if __name__ == "__main__":
    main()
